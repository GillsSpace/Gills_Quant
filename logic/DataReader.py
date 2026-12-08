"""
Gills Quant Engine (@ Gill-01) — DataReader & Vectorized Panel Reader
File: logic/DataReader.py

Provides ergonomic, sub-second columnar access (`db.quotes`, `db.bars_1d`, `db.panel`,
`db.panel_historic`, `db.latest_snapshot`, `db.fetch_daily_live`, `Panel.to_polars()`) across
live 5m staging ticks, self-contained monthly Parquet folders, and the 20-year
daily + 18-year PIT SEC EDGAR history store (`data/historic_daily/`).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import polars as pl

from logic.lib_edgar import ALL_EDGAR_METRIC_COLS
from logic.lib_parquet import (
    BARS_1D_SCHEMA,
    CORPORATE_ACTIONS_SCHEMA,
    DEFAULT_DATA_PATH,
    FUNDAMENTALS_1D_SCHEMA,
    QUOTES_5M_SCHEMA,
    Bar1dVar,
    CorporateVar,
    FundamentalVar,
    QuoteVar,
    get_paths,
    unadjust_schwab_daily_candles,
)
from logic.lib_time import get_nyse_close_map, is_nyse_trading_day, now_et

EdgarVar = Literal[
    'fundamental.filingDate', 'fundamental.periodEndDate',
    'fundamental.revenue', 'fundamental.costOfGoodsSold', 'fundamental.grossProfit',
    'fundamental.operatingExpenses', 'fundamental.researchAndDevelopment', 'fundamental.sellingGeneralAdmin',
    'fundamental.operatingIncome', 'fundamental.interestExpense', 'fundamental.pretaxIncome',
    'fundamental.incomeTaxExpense', 'fundamental.netIncome', 'fundamental.depreciationAmortization',
    'fundamental.epsBasic', 'fundamental.epsDiluted', 'fundamental.sharesDiluted',
    'fundamental.cashAndEquivalents', 'fundamental.shortTermInvestments', 'fundamental.accountsReceivable',
    'fundamental.inventory', 'fundamental.currentAssets', 'fundamental.ppAndENet',
    'fundamental.goodwill', 'fundamental.intangibleAssets', 'fundamental.nonCurrentAssets',
    'fundamental.totalAssets', 'fundamental.accountsPayable', 'fundamental.shortTermDebt',
    'fundamental.currentLiabilities', 'fundamental.longTermDebt', 'fundamental.nonCurrentLiabilities',
    'fundamental.totalLiabilities', 'fundamental.commonStock', 'fundamental.retainedEarnings',
    'fundamental.stockholdersEquity', 'fundamental.operatingCashFlow', 'fundamental.capitalExpenditures',
    'fundamental.investingCashFlow', 'fundamental.financingCashFlow', 'fundamental.dividendsPaid',
    'fundamental.shareRepurchases', 'fundamental.debtIssuance', 'fundamental.debtRepayment',
    'fundamental.netChangeInCash', 'fundamental.ebitda', 'fundamental.netDebt', 'fundamental.freeCashFlow',
    'fundamental.grossMargin', 'fundamental.operatingMargin', 'fundamental.profitMargin',
    'fundamental.roe', 'fundamental.roa', 'fundamental.currentRatio', 'fundamental.quickRatio',
    'fundamental.debtToEquity',
]

PanelVar = QuoteVar | FundamentalVar | EdgarVar | CorporateVar
PanelHistoricVar = Bar1dVar | EdgarVar
Panel1dVar = PanelHistoricVar
AdjustMode = Literal['none', 'split', 'total_return']

PRICE_COLS_5M = {
    'quote.openPrice', 'quote.highPrice', 'quote.lowPrice', 'quote.lastPrice',
    'quote.mark', 'quote.askPrice', 'quote.bidPrice',
    'quote.52WeekHigh', 'quote.52WeekLow',
    'extended.lastPrice', 'extended.mark', 'extended.askPrice', 'extended.bidPrice',
    'regular.regularMarketLastPrice',
    'quote.closePrice',
}

VOLUME_COLS_5M = {
    'quote.totalVolume', 'bar_volume_5m', 'extended.totalVolume',
    'quote.askSize', 'quote.bidSize', 'quote.lastSize',
    'extended.askSize', 'extended.bidSize', 'extended.lastSize',
    'regular.regularMarketLastSize',
}

EDGAR_FVAR_SET = {f'fundamental.{c}' for c in ALL_EDGAR_METRIC_COLS} | {
    'fundamental.filingDate', 'fundamental.periodEndDate'
}

CORP_FVAR_SET = {'corporate.splitRatio', 'corporate.divAmount'}
UNIVERSE_META_COLS = {'sector', 'industry', 'type', 'exchange', 'market_cap_basic', 'average_volume_30d_calc'}


class Panel:
    """
    Aligned multi-variable 2D matrix collection (`p["quote.mark"] -> (T, N) np.ndarray`).
    """

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        ts: np.ndarray,
        idents: list[str],
        days: np.ndarray | None = None,
        times: np.ndarray | None = None,
    ):
        self._arrays = arrays
        self.ts = ts
        self.idents = list(idents)
        self.days = days if days is not None else np.array([str(t)[:10] for t in ts])
        self.times = times

    @property
    def vars(self) -> list[str]:
        return list(self._arrays.keys())

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.ts), len(self.idents))

    def _resolve_var(self, var: str | None = None) -> str:
        if var is not None:
            if var not in self._arrays:
                raise KeyError(f"Variable '{var}' not in Panel (available: {self.vars}).")
            return var
        if len(self._arrays) == 1:
            return next(iter(self._arrays))
        raise ValueError(f"Panel holds multiple variables {self.vars}; specify `var=...`.")

    def __getitem__(self, var: str) -> np.ndarray:
        return self._arrays[var]

    def __contains__(self, var: str) -> bool:
        return var in self._arrays

    def to_numpy(self, var: str | None = None) -> np.ndarray:
        return self._arrays[self._resolve_var(var)]

    def slice_window(self, end_idx: int, lookback: int | None = None, var: str | None = None) -> np.ndarray:
        """Zero-copy NumPy slice `arr[start : end_idx + 1]` strictly enforcing `<= end_idx`."""
        arr = self._arrays[self._resolve_var(var)]
        if end_idx < 0 or arr.shape[0] == 0:
            return arr[:0]
        stop = min(end_idx + 1, arr.shape[0])
        start = max(0, stop - int(lookback)) if lookback is not None else 0
        return arr[start:stop]

    def to_polars(self, var: str | None = None) -> pl.DataFrame:
        arr = self._arrays[self._resolve_var(var)]
        idx_name = 'ts' if self.times is not None else 'day'
        data: dict[str, Any] = {idx_name: self.ts}
        for j, sym in enumerate(self.idents):
            data[sym] = arr[:, j]
        return pl.DataFrame(data)

    def to_pandas(self, var: str | None = None) -> pd.DataFrame:
        return pd.DataFrame(self._arrays[self._resolve_var(var)], index=self.ts, columns=self.idents)

    def to_xarray(self):
        import xarray as xr
        coord_name = 'ts' if self.times is not None else 'day'
        data_vars = {k: ([coord_name, 'ident'], v) for k, v in self._arrays.items()}
        coords: dict[str, Any] = {coord_name: self.ts, 'ident': self.idents}
        if self.times is not None:
            coords['day'] = (coord_name, self.days)
            coords['time'] = (coord_name, self.times)
        return xr.Dataset(data_vars=data_vars, coords=coords)

    def __repr__(self) -> str:
        return f"Panel(T={len(self.ts)}, N={len(self.idents)}, vars={self.vars})"


class DataReader:
    """
    Unified lazy/columnar Parquet Lakehouse reader over staging/, months/YYYY-MM/, and historic_daily/.
    """

    def __init__(self, data_path: str | Path | None = None):
        self._explicit_data_path = Path(data_path) if data_path is not None else None

    @property
    def data_path(self) -> Path:
        if self._explicit_data_path is not None:
            return self._explicit_data_path
        # Follow DataManager.data_path dynamically so unit-test overrides apply automatically
        from logic.DataManager import DataManager
        return Path(DataManager.data_path)

    def paths(self) -> dict[str, Path]:
        return get_paths(self.data_path)

    def has_parquet_data(self) -> bool:
        p = self.paths()
        if (p['staging'] / 'latest.parquet').exists():
            return True
        if p['months'].exists() and any(p['months'].glob('*/*.parquet')):
            return True
        if p['months'].exists() and any(p['months'].glob('*/daily/*.parquet')):
            return True
        return False

    # ------------------------------------------------------------------
    # Discovery Helpers
    # ------------------------------------------------------------------
    def _resolve_5m_sources(
        self,
        start_dt: date | None = None,
        end_dt: date | None = None,
    ) -> list[tuple[str, Path, set[date] | None]]:
        """
        Deterministically resolves 5m Parquet files without duplicate days across tiers:
          Priority per day: live staging/YYYY-MM-DD/ (today) > months/YYYY-MM/daily/YYYY-MM-DD.parquet > months/YYYY-MM/quotes_5m.parquet.
        Returns list of (kind, path, exclude_days_set).
        """
        p = self.paths()
        staging_days: dict[date, Path] = {}
        if p['staging'].exists():
            for d_dir in sorted(p['staging'].iterdir()):
                if d_dir.is_dir() and len(d_dir.name) == 10:
                    try:
                        d_val = date.fromisoformat(d_dir.name)
                    except ValueError:
                        continue
                    if (start_dt and d_val < start_dt) or (end_dt and d_val > end_dt):
                        continue
                    if any(d_dir.glob('*.parquet')):
                        staging_days[d_val] = d_dir

        daily_files: dict[date, Path] = {}
        monthly_files: list[tuple[int, int, Path]] = []

        if p['months'].exists():
            for m_dir in sorted(p['months'].iterdir()):
                if not m_dir.is_dir() or len(m_dir.name) != 7 or '-' not in m_dir.name:
                    continue
                try:
                    yr, mo = int(m_dir.name[:4]), int(m_dir.name[5:7])
                except ValueError:
                    continue
                m_first = date(yr, mo, 1)
                m_last = (m_first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
                if (start_dt and m_last < start_dt) or (end_dt and m_first > end_dt):
                    continue

                d_sub = m_dir / 'daily'
                if d_sub.exists():
                    for df_p in sorted(d_sub.glob('*.parquet')):
                        try:
                            dv = date.fromisoformat(df_p.stem[:10])
                        except ValueError:
                            continue
                        if (start_dt and dv < start_dt) or (end_dt and dv > end_dt):
                            continue
                        if dv not in staging_days:
                            daily_files[dv] = df_p

                q_m = m_dir / 'quotes_5m.parquet'
                if q_m.exists():
                    monthly_files.append((yr, mo, q_m))

        override_days = set(staging_days.keys()) | set(daily_files.keys())
        sources: list[tuple[str, Path, set[date] | None]] = []
        for yr, mo, q_m in monthly_files:
            excl = {d for d in override_days if d.year == yr and d.month == mo}
            sources.append(('monthly', q_m, excl if excl else None))
        for dv in sorted(daily_files.keys()):
            sources.append(('daily', daily_files[dv], None))
        for dv in sorted(staging_days.keys()):
            sources.append(('staging_dir', staging_days[dv], None))
        return sources

    def available_days(
        self,
        freq: Literal['5m', '1d'] = '5m',
        start: str | None = None,
        end: str | None = None,
    ) -> list[str]:
        f_norm = str(freq).lower().strip()
        if f_norm not in ('5m', '1d'):
            raise ValueError(f"Unsupported freq '{freq}' for available_days(). Expected '5m' or '1d'.")
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        p = self.paths()

        if f_norm == '1d':
            bars_file = p['historic_daily'] / 'bars_1d.parquet'
            if not bars_file.exists():
                return []
            lf = pl.scan_parquet(bars_file).select('day').unique()
            if s_dt:
                lf = lf.filter(pl.col('day') >= s_dt)
            if e_dt:
                lf = lf.filter(pl.col('day') <= e_dt)
            return sorted(d.strftime('%Y-%m-%d') for d in lf.collect()['day'].to_list() if d is not None)

        days_found: set[str] = set()
        for kind, path, excl in self._resolve_5m_sources(s_dt, e_dt):
            if kind == 'staging_dir':
                days_found.add(path.name[:10])
            elif kind == 'daily':
                days_found.add(path.stem[:10])
            elif kind == 'monthly':
                lf = pl.scan_parquet(path).select('day').unique()
                if s_dt:
                    lf = lf.filter(pl.col('day') >= s_dt)
                if e_dt:
                    lf = lf.filter(pl.col('day') <= e_dt)
                for d_val in lf.collect()['day'].to_list():
                    if excl and d_val in excl:
                        continue
                    days_found.add(d_val.strftime('%Y-%m-%d'))
        # Also include any days present in fundamentals_1d.parquet
        if p['months'].exists():
            for f_path in sorted(p['months'].glob('*/fundamentals_1d.parquet')):
                lf = pl.scan_parquet(f_path).select('day').unique()
                if s_dt:
                    lf = lf.filter(pl.col('day') >= s_dt)
                if e_dt:
                    lf = lf.filter(pl.col('day') <= e_dt)
                for d_val in lf.collect()['day'].to_list():
                    if d_val is not None:
                        days_found.add(d_val.strftime('%Y-%m-%d'))
        return sorted(days_found)

    @staticmethod
    def _normalize_asset_type(asset_type: str) -> str:
        at_norm = str(asset_type).lower().strip()
        if at_norm == 'all':
            return 'all'
        if at_norm in ('stock', 'stocks'):
            return 'stocks'
        if at_norm in ('fund', 'funds'):
            return 'funds'
        raise ValueError(f"Invalid asset_type '{asset_type}'. Expected 'all', 'stocks', or 'funds'.")

    def available_idents(
        self,
        start: str | None = None,
        end: str | None = None,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
    ) -> list[str]:
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        p = self.paths()

        # Check point-in-time universe_1d.parquet first when filtering by asset_type
        at_norm = self._normalize_asset_type(asset_type)
        if at_norm in ('stocks', 'funds'):
            target_t = 'stock' if at_norm == 'stocks' else 'fund'
            u_files = sorted(p['months'].glob('*/universe_1d.parquet')) if p['months'].exists() else []
            if u_files:
                lf = pl.scan_parquet(u_files)
                if s_dt:
                    lf = lf.filter(pl.col('day') >= s_dt)
                if e_dt:
                    lf = lf.filter(pl.col('day') <= e_dt)
                syms = (
                    lf.filter(pl.col('type').str.to_lowercase() == target_t)
                    .select('ident')
                    .unique()
                    .collect()['ident']
                    .to_list()
                )
                if syms:
                    return sorted(syms)
            # Fallback to universes/u00_long.csv
            u00_long = self.data_path.parent / 'universes' / 'u00_long.csv'
            if u00_long.exists():
                udf = pl.read_csv(u00_long)
                if 'type' in udf.columns and 'name' in udf.columns:
                    return sorted(udf.filter(pl.col('type').str.to_lowercase() == target_t)['name'].to_list())

        idents: set[str] = set()
        for kind, path, _ in self._resolve_5m_sources(s_dt, e_dt):
            if kind == 'staging_dir':
                ticks = sorted(path.glob('*.parquet'))
                if ticks:
                    idents.update(pl.scan_parquet(ticks[-1]).select('ident').collect()['ident'].to_list())
            else:
                idents.update(pl.scan_parquet(path).select('ident').unique().collect()['ident'].to_list())
        if not idents and p['months'].exists():
            for f_path in p['months'].glob('*/fundamentals_1d.parquet'):
                idents.update(pl.scan_parquet(f_path).select('ident').unique().collect()['ident'].to_list())
        return sorted(i for i in idents if i)

    def latest_snapshot(self) -> pl.DataFrame | None:
        p = self.paths()
        latest_p = p['staging'] / 'latest.parquet'
        if latest_p.exists():
            try:
                return pl.read_parquet(latest_p)
            except Exception:
                pass
        days = self.available_days()
        if not days:
            return None
        for d in reversed(days):
            df_d = self.quotes(day=d)
            if not df_d.is_empty() and 'quote.mark' in df_d.columns:
                valid = df_d.filter(pl.col('quote.mark').is_not_null())
                if not valid.is_empty():
                    last_t = valid['time'].max()
                    return valid.filter(pl.col('time') == last_t)
        return None

    def price(self, ident: str, field: str = 'quote.mark') -> float | None:
        """
        1-line helper returning the latest price (`quote.mark`, falling back to `quote.lastPrice`)
        for `ident` from `staging/latest.parquet` in <2 ms. Ideal for quick alerts in `gill_01_master.py`.
        """
        snap = self.latest_snapshot()
        if snap is None or snap.is_empty():
            return None
        row = snap.filter(pl.col('ident') == ident.upper())
        if row.is_empty():
            return None
        for col in (field, 'quote.mark', 'quote.lastPrice', 'regular.regularMarketLastPrice'):
            if col in row.columns:
                val = row[col][0]
                if val is not None and not np.isnan(float(val)) and float(val) > 0:
                    return float(val)
        return None

    @staticmethod
    def _reject_date_as_arg(val: Any, arg_name: str) -> None:
        if val is None:
            return
        items = [val] if isinstance(val, str) else list(val)
        for item in items:
            s = str(item).strip()
            if (
                len(s) == 10
                and s[4:5] == '-'
                and s[7:8] == '-'
                and s[:4].isdigit()
                and s[5:7].isdigit()
                and s[8:10].isdigit()
            ):
                raise ValueError(
                    f"Received date string '{s}' for parameter '{arg_name}'. "
                    "Pass date bounds using keyword arguments start=... / end=... (e.g. start='2026-12-07')."
                )

    @staticmethod
    def _resolve_ident_alias(
        ident: str | Sequence[str] | None,
        idents: str | Sequence[str] | None,
    ) -> list[str] | None:
        if ident is not None and idents is not None:
            raise ValueError("Pass either 'ident' or 'idents', not both.")
        raw = idents if idents is not None else ident
        if raw is None:
            return None
        DataReader._reject_date_as_arg(raw, 'idents' if idents is not None else 'ident')
        return [raw] if isinstance(raw, str) else list(raw)

    @staticmethod
    def _normalize_adjust(adjust: bool | str) -> AdjustMode:
        if isinstance(adjust, bool):
            return 'total_return' if adjust else 'none'
        adj_norm = str(adjust).lower().strip()
        if adj_norm in ('none', 'split', 'total_return'):
            return adj_norm  # type: ignore[return-value]
        raise ValueError(f"Invalid adjust '{adjust}'. Expected bool or 'none' | 'split' | 'total_return'.")

    @staticmethod
    def _parse_intraday_freq_minutes(freq: str) -> int:
        f_norm = str(freq).lower().strip()
        if f_norm == '5m':
            return 5
        m = re.fullmatch(r'(\d+)(m|h)', f_norm)
        if not m:
            raise ValueError(
                f"Unsupported intraday frequency '{freq}' for 5m store. "
                "Use Polars intraday durations ('5m', '10m', '15m', '30m', '1h', '2h', '4h'), "
                "use start_time='16:00', end_time='16:00' for 16:00 ET intraday snapshots, "
                "or call bars_1d() / panel_historic() for historic daily data."
            )
        step_m = int(m.group(1)) * (60 if m.group(2) == 'h' else 1)
        if step_m < 5 or step_m % 5 != 0:
            raise ValueError(
                f"Intraday freq '{freq}' must be a multiple of 5m (e.g. '5m', '15m', '30m', '1h')."
            )
        return step_m

    @staticmethod
    def _apply_rth_calendar_filter(df: pl.DataFrame, apply_close_cap: bool) -> pl.DataFrame:
        if df.is_empty():
            return df
        unique_days = [d for d in df['day'].unique().to_list() if d is not None]
        trading_days = [d for d in unique_days if is_nyse_trading_day(d)]
        if not trading_days:
            return df.head(0)
        if len(trading_days) < len(unique_days):
            df = df.filter(pl.col('day').is_in(trading_days))
        if apply_close_cap and not df.is_empty():
            day_strs = [d.strftime('%Y-%m-%d') for d in trading_days]
            close_map = get_nyse_close_map(day_strs)
            early_closes = {d: c for d, c in zip(trading_days, (close_map[s] for s in day_strs)) if c != '16:00'}
            if early_closes:
                cond = pl.lit(True)
                for d_val, c_str in early_closes.items():
                    cond = cond & ((pl.col('day') != d_val) | (pl.col('time') <= c_str))
                df = df.filter(cond)
        return df

    # ------------------------------------------------------------------
    # Core 5-Minute & Daily Readers
    # ------------------------------------------------------------------
    def quotes(
        self,
        vars: QuoteVar | Sequence[QuoteVar] | None = None,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        day: str | None = None,
        rth: bool = False,
        start_time: str | None = None,
        end_time: str | None = None,
        freq: str = '5m',
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        step_m = self._parse_intraday_freq_minutes(freq)

        if day is not None:
            start = day[:10]
            end = day[:10]
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None

        t_start = start_time if start_time is not None else ('09:30' if rth else None)
        t_end = end_time if end_time is not None else ('16:00' if rth else None)

        req_vars: list[str] | None = None
        if vars is not None:
            self._reject_date_as_arg(vars, 'vars')
            req_vars = [vars] if isinstance(vars, str) else list(vars)
        req_idents = self._resolve_ident_alias(ident, idents)

        base_keys = ['day', 'time', 'ts', 'ident']
        read_cols = None
        if req_vars is not None:
            read_cols = list(dict.fromkeys(base_keys + [v for v in req_vars if v in QUOTES_5M_SCHEMA]))

        scan_opts = pl.ScanCastOptions(
            datetime_cast=['millisecond-upcast', 'microsecond-downcast', 'nanosecond-downcast']
        )
        frames: list[pl.DataFrame] = []
        for kind, path, excl in self._resolve_5m_sources(s_dt, e_dt):
            if kind == 'staging_dir':
                ticks = sorted(path.glob('*.parquet'))
                if not ticks:
                    continue
                lf = pl.scan_parquet(ticks, cast_options=scan_opts)
            else:
                lf = pl.scan_parquet(path, cast_options=scan_opts)

            if s_dt:
                lf = lf.filter(pl.col('day') >= s_dt)
            if e_dt:
                lf = lf.filter(pl.col('day') <= e_dt)
            if excl:
                lf = lf.filter(~pl.col('day').is_in(list(excl)))
            if req_idents is not None:
                lf = lf.filter(pl.col('ident').is_in(req_idents))
            if rth:
                lf = lf.filter(pl.col('day').dt.weekday() <= 5)
            if t_start is not None:
                lf = lf.filter(pl.col('time') >= t_start)
            if t_end is not None:
                lf = lf.filter(pl.col('time') <= t_end)
            if step_m != 5:
                mins_col = pl.col('time').str.slice(0, 2).cast(pl.Int32) * 60 + pl.col('time').str.slice(3, 2).cast(pl.Int32)
                lf = lf.filter((mins_col % step_m) == 0)

            schema_names = set(lf.collect_schema().names())
            if read_cols is not None:
                present = [c for c in read_cols if c in schema_names]
                missing = [c for c in read_cols if c not in schema_names]
                lf = lf.select(present)
                if missing:
                    lf = lf.with_columns([pl.lit(None, dtype=QUOTES_5M_SCHEMA.get(m, pl.Float64)).alias(m) for m in missing])
                    lf = lf.select(read_cols)

            sub = lf.collect()
            if 'ts' in sub.columns:
                sub = sub.with_columns(pl.col('ts').cast(pl.Datetime('ms')))
            if kind == 'staging_dir' and not sub.is_empty():
                sub = sub.unique(subset=['ident', 'day', 'time'], keep='last')
            if rth and not sub.is_empty():
                sub = self._apply_rth_calendar_filter(sub, apply_close_cap=(end_time is None))
            if not sub.is_empty():
                frames.append(sub)

        if not frames:
            out_schema = {k: QUOTES_5M_SCHEMA[k] for k in read_cols} if read_cols else QUOTES_5M_SCHEMA
            return pl.DataFrame(schema=out_schema)

        return pl.concat(frames, how='diagonal_relaxed').sort(['ts', 'ident'])

    def fundamentals(
        self,
        vars: FundamentalVar | Sequence[FundamentalVar] | None = None,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        p = self.paths()
        f_files = sorted(p['months'].glob('*/fundamentals_1d.parquet')) if p['months'].exists() else []
        if not f_files:
            return pl.DataFrame(schema=FUNDAMENTALS_1D_SCHEMA)

        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        req_idents = self._resolve_ident_alias(ident, idents)

        lf = pl.scan_parquet(f_files)
        if s_dt:
            lf = lf.filter(pl.col('day') >= s_dt)
        if e_dt:
            lf = lf.filter(pl.col('day') <= e_dt)
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))

        if vars is not None:
            self._reject_date_as_arg(vars, 'vars')
            v_list = [vars] if isinstance(vars, str) else list(vars)
            schema_names = set(lf.collect_schema().names())
            want = list(dict.fromkeys(['day', 'ident'] + [v for v in v_list if v in schema_names]))
            lf = lf.select(want)

        return lf.collect().sort(['day', 'ident'])

    def corporate_actions(
        self,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        use_all_history: bool = False,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        p = self.paths()
        all_ca = p['historic_daily'] / 'corporate_actions_all.parquet'
        if use_all_history and all_ca.exists():
            ca_files = [all_ca]
        else:
            ca_files = sorted(p['months'].glob('*/corporate_actions.parquet')) if p['months'].exists() else []
            if not ca_files and all_ca.exists():
                ca_files = [all_ca]
        if not ca_files:
            return pl.DataFrame(schema=CORPORATE_ACTIONS_SCHEMA)

        req_idents = self._resolve_ident_alias(ident, idents)
        lf = pl.scan_parquet(ca_files)
        if start:
            lf = lf.filter(pl.col('ex_date') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('ex_date') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        return lf.collect().unique(subset=['ex_date', 'ident', 'action_type'], keep='last').sort(['ex_date', 'ident'])

    def edgar_filings(
        self,
        idents: str | Sequence[str] | None = None,
        as_of_end: str | None = None,
        period_type: str = 'Q',
        use_all_history: bool = False,
        latest_period_only: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        p = self.paths()
        req_idents = self._resolve_ident_alias(ident, idents)
        all_ed = p['historic_daily'] / 'edgar_filings_all.parquet'
        if use_all_history and all_ed.exists():
            files = [all_ed]
        else:
            files = sorted(p['months'].glob('*/edgar_filings.parquet')) if p['months'].exists() else []
            if not files and all_ed.exists():
                files = [all_ed]

        if files:
            lf = pl.scan_parquet(files)
            if period_type in ('Q', 'FY'):
                lf = lf.filter(pl.col('period_type') == period_type)
            if as_of_end:
                lf = lf.filter(pl.col('filed_date') <= date.fromisoformat(as_of_end[:10]))
            if req_idents is not None:
                lf = lf.filter(pl.col('ident').is_in(req_idents))
            df_ed = (
                lf.collect()
                .unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
                .sort(['ident', 'filed_date', 'period_end'])
            )
            if latest_period_only and not df_ed.is_empty():
                dedup_keys = ['ident', 'accn', 'period_type'] if 'accn' in df_ed.columns else ['ident', 'filed_date', 'period_type']
                df_ed = df_ed.unique(subset=dedup_keys, keep='last').sort(['ident', 'filed_date', 'period_end'])
            return df_ed

        # Fallback to snapshot in data/reference/current_edgar_data.parquet if monthly/all not built yet
        ref_cur = self.data_path / 'reference' / 'current_edgar_data.parquet'
        if ref_cur.exists():
            df = pl.read_parquet(ref_cur)
            if req_idents is not None and 'ident' in df.columns:
                df = df.filter(pl.col('ident').is_in(req_idents))
            rename_map = {c: f'fundamental.{c}' for c in ALL_EDGAR_METRIC_COLS if c in df.columns}
            if rename_map:
                df = df.rename(rename_map)
            if 'filed_date' not in df.columns:
                df = df.with_columns(pl.lit(date(2000, 1, 1), dtype=pl.Date).alias('filed_date'))
            return df
        return pl.DataFrame()

    def bars_1d(
        self,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """
        Reads raw 20-year ACTUAL (unadjusted as-traded) daily OHLCV rows from
        `data/historic_daily/bars_1d.parquet` with predicate pushdown.
        """
        req_idents = self._resolve_ident_alias(ident, idents)
        bars_file = self.paths()['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return pl.DataFrame(schema=BARS_1D_SCHEMA)
        lf = pl.scan_parquet(bars_file)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        return lf.collect().sort(['day', 'ident'])

    def universe_1d(
        self,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """
        Reads daily point-in-time `u00` universe snapshots (`sector`, `industry`, `type`,
        `exchange`, `market_cap_basic`, `average_volume_30d_calc`) across `data/months/*/universe_1d.parquet`.
        """
        req_idents = self._resolve_ident_alias(ident, idents)
        p = self.paths()
        u_files = sorted(p['months'].glob('*/universe_1d.parquet')) if p['months'].exists() else []
        if not u_files:
            return pl.DataFrame()
        lf = pl.scan_parquet(u_files)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        at_norm = self._normalize_asset_type(asset_type)
        if at_norm in ('stocks', 'funds'):
            target_t = 'stock' if at_norm == 'stocks' else 'fund'
            lf = lf.filter(pl.col('type').str.to_lowercase() == target_t)
        return lf.collect().sort(['day', 'ident'])

    # ------------------------------------------------------------------
    # Point-in-Time Corporate Action Adjustment Engine (< 5 ms sparse)
    # ------------------------------------------------------------------
    def compute_pit_factors(
        self,
        days: list[str],
        idents: list[str],
        as_of_day: str | None = None,
        mode: Literal['none', 'split', 'total_return'] = 'total_return',
        close_lookup: dict[tuple[str, str], float] | None = None,
        use_all_history: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes (D, N) price adjustment multipliers and (D, N) volume multipliers
        strictly anchored at as_of_day (default days[-1]) — zero future lookahead!
        """
        n_d, n_s = len(days), len(idents)
        price_mult = np.ones((n_d, n_s), dtype=np.float64)
        vol_mult = np.ones((n_d, n_s), dtype=np.float64)
        if mode == 'none' or n_d == 0 or n_s == 0:
            return price_mult, vol_mult

        anchor = (as_of_day or days[-1])[:10]
        ca_df = self.corporate_actions(ident=idents, start=days[0], end=anchor, use_all_history=use_all_history)
        if ca_df.is_empty():
            return price_mult, vol_mult

        sym_to_j = {s: j for j, s in enumerate(idents)}
        day_to_i = {d: i for i, d in enumerate(days)}

        # Group sparse events by symbol
        for sym, grp in ca_df.group_by('ident'):
            s_name = sym[0] if isinstance(sym, tuple) else str(sym)
            if s_name not in sym_to_j:
                continue
            j = sym_to_j[s_name]
            split_by_day: dict[str, float] = {}
            div_by_day: dict[str, float] = {}
            for r in grp.iter_rows(named=True):
                ex_s = r['ex_date'].strftime('%Y-%m-%d')
                if ex_s > anchor:
                    continue
                sp = r.get('corporate.splitRatio')
                if sp is not None and not np.isnan(sp) and sp > 0 and abs(sp - 1.0) > 1e-6:
                    split_by_day[ex_s] = split_by_day.get(ex_s, 1.0) * float(sp)
                if mode == 'total_return':
                    dv = r.get('corporate.divAmount')
                    if dv is not None and not np.isnan(dv) and dv > 0:
                        div_by_day[ex_s] = div_by_day.get(ex_s, 0.0) + float(dv)

            if not split_by_day and not div_by_day:
                continue

            # Backward cumulative sweep across days <= anchor
            cum_p = 1.0
            cum_v = 1.0
            for i in range(n_d - 1, -1, -1):
                d_s = days[i]
                price_mult[i, j] = cum_p
                vol_mult[i, j] = cum_v
                if d_s > anchor:
                    continue
                if d_s in split_by_day:
                    ratio = split_by_day[d_s]
                    cum_p /= ratio
                    cum_v *= ratio
                if d_s in div_by_day and i > 0 and close_lookup is not None:
                    prev_c = close_lookup.get((days[i - 1], s_name))
                    if prev_c is not None and not np.isnan(prev_c) and prev_c > 0:
                        m = 1.0 - (div_by_day[d_s] / prev_c)
                        if m > 0:
                            cum_p *= m

        return price_mult, vol_mult

    # ------------------------------------------------------------------
    # High-Level Research Syntax: db.panel() & db.panel_historic()
    # ------------------------------------------------------------------
    def panel(
        self,
        vars: PanelVar | Sequence[PanelVar],
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        freq: str = '5m',
        rth: bool = True,
        start_time: str | None = None,
        end_time: str | None = None,
        adjust: bool | AdjustMode = True,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        as_of_day: str | None = None,
        clean: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> Panel:
        self._reject_date_as_arg(vars, 'vars')
        var_list = [vars] if isinstance(vars, str) else list(vars)
        at_norm = self._normalize_asset_type(asset_type)
        adj_mode = self._normalize_adjust(adjust)
        resolved_arg = self._resolve_ident_alias(ident, idents)
        target_idents = sorted(resolved_arg) if resolved_arg is not None else self.available_idents(start=start, end=end, asset_type=at_norm)
        if not target_idents:
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        q_vars = [v for v in var_list if v in QUOTES_5M_SCHEMA and v not in ('day', 'time', 'ts', 'ident')]
        need_mark_for_div = (adj_mode == 'total_return') and any(v in PRICE_COLS_5M for v in var_list)
        fetch_q = list(dict.fromkeys(q_vars + (['quote.mark'] if need_mark_for_div else [])))

        q_df = self.quotes(
            vars=fetch_q if fetch_q else ['quote.mark'],
            idents=target_idents,
            start=start,
            end=end,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )

        if q_df.is_empty():
            return Panel({v: np.empty((0, len(target_idents))) for v in var_list}, np.array([]), target_idents)

        grid_ts_df = q_df.select(['ts', 'day', 'time']).unique().sort('ts')
        ts_vals = grid_ts_df['ts'].to_numpy()
        day_strs = [d.strftime('%Y-%m-%d') for d in grid_ts_df['day'].to_list()]
        time_strs = grid_ts_df['time'].to_numpy()
        unique_days = sorted(set(day_strs))
        d_to_di = {d: idx for idx, d in enumerate(unique_days)}
        day_idx_for_t = np.array([d_to_di[d] for d in day_strs], dtype=np.int64)

        n_t = len(ts_vals)
        n_s = len(target_idents)
        sym_to_j = {s: j for j, s in enumerate(target_idents)}
        ts_to_i = {t: i for i, t in enumerate(grid_ts_df['ts'].to_list())}

        # Precompute PIT adjustments if requested
        price_mult_d = np.ones((len(unique_days), n_s), dtype=np.float64)
        vol_mult_d = np.ones((len(unique_days), n_s), dtype=np.float64)
        if adj_mode != 'none':
            close_lookup: dict[tuple[str, str], float] | None = None
            if adj_mode == 'total_return' and 'quote.mark' in q_df.columns:
                close_lookup = {}
                eod_m = (
                    q_df.filter(pl.col('quote.mark').is_not_null())
                    .sort('ts')
                    .group_by(['day', 'ident'], maintain_order=True)
                    .tail(1)
                )
                for r in eod_m.iter_rows(named=True):
                    close_lookup[(r['day'].strftime('%Y-%m-%d'), r['ident'])] = float(r['quote.mark'])
            price_mult_d, vol_mult_d = self.compute_pit_factors(
                days=unique_days,
                idents=target_idents,
                as_of_day=as_of_day or unique_days[-1],
                mode=adj_mode,
                close_lookup=close_lookup,
            )

        out_arrays: dict[str, np.ndarray] = {}

        # 1. Populate 5m quote variables via fast vectorized integer indexing
        if q_vars:
            row_i = np.array([ts_to_i[t] for t in q_df['ts'].to_list()], dtype=np.int64)
            col_j = np.array([sym_to_j[s] for s in q_df['ident'].to_list()], dtype=np.int64)
            for v in q_vars:
                col_series = q_df[v]
                if col_series.dtype in (pl.Utf8, pl.Boolean):
                    arr = np.full((n_t, n_s), None, dtype=object)
                    arr[row_i, col_j] = col_series.to_list()
                else:
                    arr = np.full((n_t, n_s), np.nan, dtype=np.float64)
                    arr[row_i, col_j] = col_series.cast(pl.Float64, strict=False).to_numpy()
                    if adj_mode != 'none':
                        if v in PRICE_COLS_5M:
                            arr *= price_mult_d[day_idx_for_t]
                        elif v in VOLUME_COLS_5M:
                            arr *= vol_mult_d[day_idx_for_t]
                    if clean and v in PRICE_COLS_5M:
                        arr[arr <= 0] = np.nan
                out_arrays[v] = arr

        # 2. Populate daily Schwab fundamentals if requested
        f_vars = [v for v in var_list if v in FUNDAMENTALS_1D_SCHEMA and v not in ('day', 'ident') and v not in out_arrays]
        if f_vars:
            f_df = self.fundamentals(vars=f_vars, idents=target_idents, start=unique_days[0], end=unique_days[-1])
            for v in f_vars:
                if v not in f_df.columns:
                    out_arrays[v] = np.full((n_t, n_s), np.nan, dtype=np.float64)
                    continue
                is_obj = f_df[v].dtype in (pl.Utf8, pl.Boolean, pl.Date)
                d_mat = np.full((len(unique_days), n_s), None if is_obj else np.nan, dtype=object if is_obj else np.float64)
                if not f_df.is_empty():
                    valid_f = f_df.filter(pl.col('day').dt.to_string('%Y-%m-%d').is_in(unique_days))
                    f_di = np.array([d_to_di[d.strftime('%Y-%m-%d')] for d in valid_f['day'].to_list()], dtype=np.int64)
                    f_sj = np.array([sym_to_j[s] for s in valid_f['ident'].to_list()], dtype=np.int64)
                    vals = valid_f[v].to_list() if is_obj else valid_f[v].cast(pl.Float64, strict=False).to_numpy()
                    d_mat[f_di, f_sj] = vals
                if adj_mode != 'none' and not is_obj and v in PRICE_COLS_5M:
                    d_mat *= price_mult_d
                out_arrays[v] = d_mat[day_idx_for_t]

        # 3. Populate point-in-time SEC EDGAR fundamentals via backward join_asof (filed_date <= day)
        ed_vars = [v for v in var_list if v in EDGAR_FVAR_SET and v not in out_arrays]
        if ed_vars:
            ed_df = self.edgar_filings(idents=target_idents, as_of_end=as_of_day or unique_days[-1], period_type='Q')
            if ed_df.is_empty():
                for v in ed_vars:
                    out_arrays[v] = np.full((n_t, n_s), np.nan, dtype=np.float64)
            else:
                grid_sorted = (
                    pl.DataFrame({'day': [date.fromisoformat(d) for d in unique_days]})
                    .join(pl.DataFrame({'ident': target_idents}), how='cross')
                    .sort('day')
                )
                joined = grid_sorted.join_asof(
                    ed_df.sort('filed_date'),
                    left_on='day',
                    right_on='filed_date',
                    by='ident',
                    strategy='backward',
                )
                j_di = np.array([d_to_di[d.strftime('%Y-%m-%d')] for d in joined['day'].to_list()], dtype=np.int64)
                j_sj = np.array([sym_to_j[s] for s in joined['ident'].to_list()], dtype=np.int64)
                for v in ed_vars:
                    if v not in joined.columns:
                        out_arrays[v] = np.full((n_t, n_s), np.nan, dtype=np.float64)
                        continue
                    is_dt = joined[v].dtype == pl.Date
                    d_mat = np.full((len(unique_days), n_s), None if is_dt else np.nan, dtype=object if is_dt else np.float64)
                    d_mat[j_di, j_sj] = joined[v].dt.to_string('%Y-%m-%d').to_list() if is_dt else joined[v].cast(pl.Float64, strict=False).to_numpy()
                    out_arrays[v] = d_mat[day_idx_for_t]

        # 4. Populate sparse corporate action columns if explicitly requested
        ca_vars = [v for v in var_list if v in CORP_FVAR_SET and v not in out_arrays]
        if ca_vars:
            ca_df = self.corporate_actions(idents=target_idents, start=unique_days[0], end=unique_days[-1])
            for v in ca_vars:
                d_mat = np.full((len(unique_days), n_s), np.nan, dtype=np.float64)
                if not ca_df.is_empty() and v in ca_df.columns:
                    sub_ca = ca_df.filter(pl.col(v).is_not_null())
                    for r in sub_ca.iter_rows(named=True):
                        ds_k = r['ex_date'].strftime('%Y-%m-%d')
                        if ds_k in d_to_di and r['ident'] in sym_to_j:
                            d_mat[d_to_di[ds_k], sym_to_j[r['ident']]] = float(r[v])
                out_arrays[v] = d_mat[day_idx_for_t]

        return Panel(out_arrays, ts=ts_vals, idents=target_idents, days=np.array(day_strs), times=time_strs)

    def panel_historic(
        self,
        vars: PanelHistoricVar | Sequence[PanelHistoricVar] = ('close', 'volume'),
        start: str = '2006-01-01',
        end: str | None = None,
        idents: Sequence[str] | None = None,
        adjust: bool | AdjustMode = 'total_return',
        edgar_period: Literal['Q', 'FY'] = 'Q',
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        as_of_day: str | None = None,
        clean: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> Panel:
        """
        Loads 20-year daily actual-price OHLCV (`data/historic_daily/bars_1d.parquet`) paired seamlessly
        with 18-year point-in-time SEC EDGAR fundamentals (`edgar_filings_all.parquet`) and
        20-year splits & cash dividends (`corporate_actions_all.parquet`).
        """
        self._reject_date_as_arg(vars, 'vars')
        var_list = [vars] if isinstance(vars, str) else list(vars)
        at_norm = self._normalize_asset_type(asset_type)
        adj_mode = self._normalize_adjust(adjust)
        p = self.paths()
        bars_file = p['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        resolved_idents = self._resolve_ident_alias(ident, idents)
        if resolved_idents is None and at_norm != 'all':
            resolved_idents = self.available_idents(start=start, end=end, asset_type=at_norm)
        elif resolved_idents is not None and at_norm != 'all':
            allowed = set(self.available_idents(start=start, end=end, asset_type=at_norm))
            resolved_idents = [s for s in resolved_idents if s in allowed]

        s_dt = date.fromisoformat(start[:10])
        e_dt = date.fromisoformat(end[:10]) if end else now_et().date()
        lf = pl.scan_parquet(bars_file).filter((pl.col('day') >= s_dt) & (pl.col('day') <= e_dt))
        if resolved_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(resolved_idents))

        bars_df = lf.collect().sort(['day', 'ident'])
        if bars_df.is_empty():
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), list(resolved_idents or []))

        unique_days = sorted({d.strftime('%Y-%m-%d') for d in bars_df['day'].to_list()})
        target_idents = sorted(resolved_idents) if resolved_idents is not None else sorted(set(bars_df['ident'].to_list()))
        n_d, n_s = len(unique_days), len(target_idents)
        d_to_i = {d: i for i, d in enumerate(unique_days)}
        s_to_j = {s: j for j, s in enumerate(target_idents)}

        row_i = np.array([d_to_i[d.strftime('%Y-%m-%d')] for d in bars_df['day'].to_list()], dtype=np.int64)
        col_j = np.array([s_to_j[s] for s in bars_df['ident'].to_list()], dtype=np.int64)

        close_lookup: dict[tuple[str, str], float] | None = None
        if adj_mode == 'total_return':
            close_lookup = {
                (d.strftime('%Y-%m-%d'), s): float(c)
                for d, s, c in zip(bars_df['day'].to_list(), bars_df['ident'].to_list(), bars_df['close'].to_list())
                if c is not None
            }
        p_mult, v_mult = self.compute_pit_factors(
            days=unique_days,
            idents=target_idents,
            as_of_day=as_of_day or unique_days[-1],
            mode=adj_mode,
            close_lookup=close_lookup,
            use_all_history=True,
        )

        out_arrays: dict[str, np.ndarray] = {}
        bar_price_cols = {'open', 'high', 'low', 'close'}
        for v in var_list:
            if v in bar_price_cols or v == 'volume':
                arr = np.full((n_d, n_s), np.nan, dtype=np.float64)
                arr[row_i, col_j] = bars_df[v].cast(pl.Float64).to_numpy()
                if adj_mode != 'none':
                    arr *= (v_mult if v == 'volume' else p_mult)
                if clean and v in bar_price_cols:
                    arr[arr <= 0] = np.nan
                out_arrays[v] = arr

        ed_vars = [v for v in var_list if v in EDGAR_FVAR_SET and v not in out_arrays]
        if ed_vars:
            ed_df = self.edgar_filings(idents=target_idents, as_of_end=as_of_day or unique_days[-1], period_type=edgar_period, use_all_history=True)
            if ed_df.is_empty():
                for v in ed_vars:
                    out_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)
            else:
                grid_1d = (
                    pl.DataFrame({'day': [date.fromisoformat(d) for d in unique_days]})
                    .join(pl.DataFrame({'ident': target_idents}), how='cross')
                    .sort('day')
                )
                joined = grid_1d.join_asof(
                    ed_df.sort('filed_date'),
                    left_on='day',
                    right_on='filed_date',
                    by='ident',
                    strategy='backward',
                )
                j_di = np.array([d_to_i[d.strftime('%Y-%m-%d')] for d in joined['day'].to_list()], dtype=np.int64)
                j_sj = np.array([s_to_j[s] for s in joined['ident'].to_list()], dtype=np.int64)
                for v in ed_vars:
                    arr = np.full((n_d, n_s), np.nan, dtype=np.float64)
                    if v in joined.columns and joined[v].dtype != pl.Date:
                        arr[j_di, j_sj] = joined[v].cast(pl.Float64, strict=False).to_numpy()
                    out_arrays[v] = arr

        return Panel(out_arrays, ts=np.array(unique_days), idents=target_idents, days=np.array(unique_days), times=None)

    def fetch_daily_live(
        self,
        symbol: str,
        years: int = 20,
        adjust: Literal['none', 'split'] = 'none',
    ) -> pl.DataFrame:
        """
        On-demand helper to pull up to 20+ years of daily OHLCV directly from Schwab
        for any ad-hoc ticker (even outside u00), optionally un-adjusting splits via Polygon.
        """
        from logic.lib_clients import create_client_schwab, fetch_polygon_dividends, fetch_polygon_splits
        c = create_client_schwab()
        try:
            resp = c.price_history(symbol, periodType='year', period=years, frequencyType='daily', frequency=1).json()
            candles = resp.get('candles') or []
        finally:
            if hasattr(c, 'tokens'):
                try:
                    c.tokens._close()
                except Exception:
                    pass
        if not candles:
            return pl.DataFrame()
        if adjust == 'split':
            return unadjust_schwab_daily_candles(candles, symbol=symbol, splits=[])
        start_y = (now_et().date() - timedelta(days=366 * years)).strftime('%Y-%m-%d')
        end_y = now_et().strftime('%Y-%m-%d')
        raw_splits = fetch_polygon_splits(start_y, end_y, ticker=symbol)
        splits = [
            {'date': s['execution_date'], 'ratio': float(s['split_to']) / float(s['split_from'])}
            for s in raw_splits
            if float(s.get('split_from') or 0) > 0
        ]
        raw_divs = fetch_polygon_dividends(start_y, end_y, ticker=symbol)
        special_divs = [
            {
                'date': dv['ex_dividend_date'],
                'amount': float(dv['cash_amount']),
                'type': str(dv.get('dividend_type') or 'CD'),
            }
            for dv in raw_divs
            if dv.get('ex_dividend_date')
            and float(dv.get('cash_amount') or 0) > 0
            and (str(dv.get('dividend_type') or 'CD') == 'SC' or float(dv.get('cash_amount') or 0) >= 5.0)
        ]
        return unadjust_schwab_daily_candles(candles, symbol=symbol, splits=splits, special_divs=special_divs)


# Singleton ergonomic entry point: `from logic.DataReader import db`
db = DataReader()
