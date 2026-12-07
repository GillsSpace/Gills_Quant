"""
Gills Quant Engine (@ Gill-01) — DataCatalog & Vectorized Panel Reader
File: logic/DataCatalog.py

Provides ergonomic, sub-second columnar access (`db.quotes`, `db.wide`, `db.panel`,
`db.panel_1d`, `db.latest_snapshot`, `db.fetch_daily_live`, `p.to_xarray()`) across
live 5m staging ticks, self-contained monthly Parquet folders, and the 20-year
daily + 18-year PIT SEC EDGAR history store.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from logic.lib_parquet import (
    DEFAULT_DATA_PATH,
    FUNDAMENTALS_1D_SCHEMA,
    QUOTES_5M_SCHEMA,
    get_paths,
    unadjust_schwab_daily_candles,
)
from logic.lib_edgar import ALL_EDGAR_METRIC_COLS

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


class WideMatrix:
    """
    2D Wide Matrix wrapper (`timestamps x symbols`) combining Polars speed with `.values` NumPy ergonomics.
    """

    def __init__(self, df: pl.DataFrame, index_col: str = 'ts'):
        self.df = df
        self.index_col = index_col

    @property
    def idents(self) -> list[str]:
        return [c for c in self.df.columns if c != self.index_col]

    @property
    def ts(self) -> np.ndarray:
        return self.df[self.index_col].to_numpy() if self.index_col in self.df.columns else np.array([])

    @property
    def index(self) -> pl.Series:
        return self.df[self.index_col] if self.index_col in self.df.columns else pl.Series(self.index_col, [])

    @property
    def values(self) -> np.ndarray:
        cols = self.idents
        if not cols:
            return np.empty((len(self.df), 0), dtype=np.float64)
        return self.df.select(cols).to_numpy()

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.df), len(self.idents))

    def to_numpy(self) -> np.ndarray:
        return self.values

    def to_polars(self) -> pl.DataFrame:
        return self.df

    def to_pandas(self) -> pd.DataFrame:
        pdf = self.df.to_pandas()
        if self.index_col in pdf.columns:
            pdf = pdf.set_index(self.index_col)
        return pdf

    def __repr__(self) -> str:
        return f"WideMatrix(shape={self.shape}, index='{self.index_col}', DataFrame=\n{self.df})"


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

    def __getitem__(self, var: str) -> np.ndarray:
        return self._arrays[var]

    def __contains__(self, var: str) -> bool:
        return var in self._arrays

    def to_polars(self, var: str) -> pl.DataFrame:
        arr = self._arrays[var]
        idx_name = 'ts' if self.times is not None else 'day'
        data: dict[str, Any] = {idx_name: self.ts}
        for j, sym in enumerate(self.idents):
            data[sym] = arr[:, j]
        return pl.DataFrame(data)

    def to_pandas(self, var: str) -> pd.DataFrame:
        return pd.DataFrame(self._arrays[var], index=self.ts, columns=self.idents)

    def to_xarray(self) -> xr.Dataset:
        coord_name = 'ts' if self.times is not None else 'day'
        data_vars = {k: ([coord_name, 'ident'], v) for k, v in self._arrays.items()}
        coords: dict[str, Any] = {coord_name: self.ts, 'ident': self.idents}
        if self.times is not None:
            coords['day'] = (coord_name, self.days)
            coords['time'] = (coord_name, self.times)
        return xr.Dataset(data_vars=data_vars, coords=coords)

    def __repr__(self) -> str:
        return f"Panel(T={len(self.ts)}, N={len(self.idents)}, vars={self.vars})"


class DataCatalog:
    """
    Unified lazy/columnar reader over staging/, months/YYYY-MM/, and historic_daily/.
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

    def available_days(self, start: str | None = None, end: str | None = None) -> list[str]:
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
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
        p = self.paths()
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

    # ------------------------------------------------------------------
    # Core 5-Minute & Daily Readers
    # ------------------------------------------------------------------
    def quotes(
        self,
        vars: str | Sequence[str] | None = None,
        ident: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        day: str | None = None,
        rth: bool = False,
        start_time: str | None = None,
        end_time: str | None = None,
        freq: str = '5m',
    ) -> pl.DataFrame:
        import re as _re
        f_norm = str(freq).lower().strip()
        if f_norm != '5m':
            m = _re.fullmatch(r'(\d+)(m|h)', f_norm)
            if not m:
                raise ValueError(
                    f"Unsupported intraday frequency '{freq}' for 5m store. "
                    "Use Polars intraday durations ('5m', '10m', '15m', '30m', '1h', '2h', '4h'), "
                    "use start_time='16:00', end_time='16:00' for 16:00 ET intraday snapshots, "
                    "or call bars_1d() / panel_1d() for historic daily data."
                )
            step_m = int(m.group(1)) * (60 if m.group(2) == 'h' else 1)
            if step_m < 5 or step_m % 5 != 0:
                raise ValueError(
                    f"Intraday freq '{freq}' must be a multiple of 5m (e.g. '5m', '15m', '30m', '1h')."
                )

        if day is not None:
            start = day[:10]
            end = day[:10]
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None

        t_start = start_time if start_time is not None else ('09:30' if rth else None)
        t_end = end_time if end_time is not None else ('16:00' if rth else None)

        req_vars: list[str] | None = None
        if vars is not None:
            req_vars = [vars] if isinstance(vars, str) else list(vars)
        req_idents: list[str] | None = None
        if ident is not None:
            req_idents = [ident] if isinstance(ident, str) else list(ident)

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
            if f_norm != '5m':
                lf = self._apply_freq_filter(lf, f_norm)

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
            if not sub.is_empty():
                frames.append(sub)

        if not frames:
            out_schema = {k: QUOTES_5M_SCHEMA[k] for k in read_cols} if read_cols else QUOTES_5M_SCHEMA
            return pl.DataFrame(schema=out_schema)

        return pl.concat(frames, how='diagonal_relaxed').sort(['ts', 'ident'])

    @staticmethod
    def _apply_freq_filter(lf: pl.LazyFrame, freq: str) -> pl.LazyFrame:
        import re as _re
        f = str(freq).lower().strip()
        if f == '5m':
            return lf
        m = _re.fullmatch(r'(\d+)(m|h)', f)
        if not m:
            raise ValueError(
                f"Unsupported intraday frequency '{freq}' for 5m store. "
                "Use Polars intraday durations ('5m', '10m', '15m', '30m', '1h', '2h', '4h'), "
                "use start_time='16:00', end_time='16:00' for 16:00 ET intraday snapshots, "
                "or call bars_1d() / panel_1d() for historic daily data."
            )
        step = int(m.group(1)) * (60 if m.group(2) == 'h' else 1)
        if step < 5 or step % 5 != 0:
            raise ValueError(
                f"Intraday freq '{freq}' must be a multiple of 5m (e.g. '5m', '15m', '30m', '1h')."
            )
        mins_col = pl.col('time').str.slice(0, 2).cast(pl.Int32) * 60 + pl.col('time').str.slice(3, 2).cast(pl.Int32)
        return lf.filter((mins_col % step) == 0)

    def fundamentals(
        self,
        vars: str | Sequence[str] | None = None,
        ident: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> pl.DataFrame:
        p = self.paths()
        f_files = sorted(p['months'].glob('*/fundamentals_1d.parquet')) if p['months'].exists() else []
        if not f_files:
            return pl.DataFrame(schema=FUNDAMENTALS_1D_SCHEMA)

        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        req_idents = ([ident] if isinstance(ident, str) else list(ident)) if ident is not None else None

        lf = pl.scan_parquet(f_files)
        if s_dt:
            lf = lf.filter(pl.col('day') >= s_dt)
        if e_dt:
            lf = lf.filter(pl.col('day') <= e_dt)
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))

        if vars is not None:
            v_list = [vars] if isinstance(vars, str) else list(vars)
            schema_names = set(lf.collect_schema().names())
            want = list(dict.fromkeys(['day', 'ident'] + [v for v in v_list if v in schema_names]))
            lf = lf.select(want)

        return lf.collect().sort(['day', 'ident'])

    def corporate_actions(
        self,
        ident: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        use_all_history: bool = False,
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
            from logic.lib_parquet import CORPORATE_ACTIONS_SCHEMA
            return pl.DataFrame(schema=CORPORATE_ACTIONS_SCHEMA)

        lf = pl.scan_parquet(ca_files)
        if start:
            lf = lf.filter(pl.col('ex_date') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('ex_date') <= date.fromisoformat(end[:10]))
        if ident is not None:
            req_idents = [ident] if isinstance(ident, str) else list(ident)
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        return lf.collect().unique(subset=['ex_date', 'ident', 'action_type'], keep='last').sort(['ex_date', 'ident'])

    def edgar_filings(
        self,
        ident: str | Sequence[str] | None = None,
        as_of_end: str | None = None,
        period_type: str = 'Q',
        use_all_history: bool = False,
    ) -> pl.DataFrame:
        p = self.paths()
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
            if ident is not None:
                req_idents = [ident] if isinstance(ident, str) else list(ident)
                lf = lf.filter(pl.col('ident').is_in(req_idents))
            return (
                lf.collect()
                .unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
                .sort(['ident', 'filed_date', 'period_end'])
            )

        # Fallback to legacy data/current/current_edgar_data.parquet snapshot if monthly/all not built yet
        legacy_cur = self.data_path / 'current' / 'current_edgar_data.parquet'
        if legacy_cur.exists():
            df = pl.read_parquet(legacy_cur)
            if ident is not None and 'ident' in df.columns:
                req_idents = [ident] if isinstance(ident, str) else list(ident)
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
        ident: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> pl.DataFrame:
        """
        Reads raw 20-year ACTUAL (unadjusted as-traded) daily OHLCV rows from
        `data/historic_daily/bars_1d.parquet` with predicate pushdown.
        """
        from logic.lib_parquet import BARS_1D_SCHEMA
        bars_file = self.paths()['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return pl.DataFrame(schema=BARS_1D_SCHEMA)
        lf = pl.scan_parquet(bars_file)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if ident is not None:
            req_idents = [ident] if isinstance(ident, str) else list(ident)
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        return lf.collect().sort(['day', 'ident'])

    def universe_1d(
        self,
        ident: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
    ) -> pl.DataFrame:
        """
        Reads daily point-in-time `u00` universe snapshots (`sector`, `industry`, `type`,
        `exchange`, `market_cap_basic`, `average_volume_30d_calc`) across `data/months/*/universe_1d.parquet`.
        """
        p = self.paths()
        u_files = sorted(p['months'].glob('*/universe_1d.parquet')) if p['months'].exists() else []
        if not u_files:
            return pl.DataFrame()
        lf = pl.scan_parquet(u_files)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if ident is not None:
            req_idents = [ident] if isinstance(ident, str) else list(ident)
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
    # High-Level Research Syntax: db.wide() & db.panel() & db.panel_1d()
    # ------------------------------------------------------------------
    def wide(
        self,
        var: str,
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        freq: str = '5m',
        rth: bool = True,
        start_time: str | None = None,
        end_time: str | None = None,
        adjust: bool = True,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        as_of_day: str | None = None,
    ) -> WideMatrix:
        p = self.panel(
            vars=[var],
            start=start,
            end=end,
            idents=idents,
            freq=freq,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            adjust=adjust,
            asset_type=asset_type,
            as_of_day=as_of_day,
        )
        idx_col = 'ts' if p.times is not None else 'day'
        return WideMatrix(p.to_polars(var), index_col=idx_col)

    def panel(
        self,
        vars: str | Sequence[str],
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        freq: str = '5m',
        rth: bool = True,
        start_time: str | None = None,
        end_time: str | None = None,
        adjust: bool = True,
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        as_of_day: str | None = None,
    ) -> Panel:
        var_list = [vars] if isinstance(vars, str) else list(vars)
        at_norm = self._normalize_asset_type(asset_type)
        target_idents = sorted(idents) if idents is not None else self.available_idents(start=start, end=end, asset_type=at_norm)
        if not target_idents:
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        q_vars = [v for v in var_list if v in QUOTES_5M_SCHEMA and v not in ('day', 'time', 'ts', 'ident')]
        need_mark_for_div = adjust and any(v in PRICE_COLS_5M for v in var_list)
        fetch_q = list(dict.fromkeys(q_vars + (['quote.mark'] if need_mark_for_div else [])))

        q_df = self.quotes(
            vars=fetch_q if fetch_q else ['quote.mark'],
            ident=target_idents,
            start=start,
            end=end,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )
        if rth and not q_df.is_empty():
            # Exclude Saturdays & Sundays
            q_df = q_df.filter(pl.col('day').dt.weekday() <= 5)

        if q_df.is_empty():
            return Panel({v: np.empty((0, len(target_idents))) for v in var_list}, np.array([]), target_idents)

        grid_ts_df = q_df.select(['ts', 'day', 'time']).unique().sort('ts')
        ts_vals = grid_ts_df['ts'].to_numpy()
        day_strs = [d.strftime('%Y-%m-%d') for d in grid_ts_df['day'].to_list()]
        time_strs = grid_ts_df['time'].to_numpy()
        unique_days = sorted(set(day_strs))
        day_idx_for_t = np.array([unique_days.index(d) for d in day_strs], dtype=np.int64)

        n_t = len(ts_vals)
        n_s = len(target_idents)
        sym_to_j = {s: j for j, s in enumerate(target_idents)}
        ts_to_i = {t: i for i, t in enumerate(grid_ts_df['ts'].to_list())}

        # Precompute PIT adjustments if requested
        price_mult_d = np.ones((len(unique_days), n_s), dtype=np.float64)
        vol_mult_d = np.ones((len(unique_days), n_s), dtype=np.float64)
        if adjust:
            close_lookup: dict[tuple[str, str], float] = {}
            if 'quote.mark' in q_df.columns:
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
                mode='total_return',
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
                    if adjust:
                        if v in PRICE_COLS_5M:
                            arr *= price_mult_d[day_idx_for_t]
                        elif v in VOLUME_COLS_5M:
                            arr *= vol_mult_d[day_idx_for_t]
                out_arrays[v] = arr

        # 2. Populate daily Schwab fundamentals if requested
        f_vars = [v for v in var_list if v in FUNDAMENTALS_1D_SCHEMA and v not in ('day', 'ident') and v not in out_arrays]
        if f_vars:
            f_df = self.fundamentals(vars=f_vars, ident=target_idents, start=unique_days[0], end=unique_days[-1])
            d_to_di = {d: idx for idx, d in enumerate(unique_days)}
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
                if adjust and not is_obj and v in PRICE_COLS_5M:
                    d_mat *= price_mult_d
                out_arrays[v] = d_mat[day_idx_for_t]

        # 3. Populate point-in-time SEC EDGAR fundamentals via backward join_asof (filed_date <= day)
        ed_vars = [v for v in var_list if v in EDGAR_FVAR_SET and v not in out_arrays]
        if ed_vars:
            ed_df = self.edgar_filings(ident=target_idents, as_of_end=as_of_day or unique_days[-1], period_type='Q')
            if ed_df.is_empty():
                for v in ed_vars:
                    out_arrays[v] = np.full((n_t, n_s), np.nan, dtype=np.float64)
            else:
                grid_1d = pl.DataFrame({
                    'day': [date.fromisoformat(d) for d in unique_days for _ in target_idents],
                    'ident': target_idents * len(unique_days),
                }).sort(['ident', 'day'])
                ed_sorted = ed_df.sort(['ident', 'filed_date']).sort('filed_date')
                grid_sorted = grid_1d.sort('day')
                joined = grid_sorted.join_asof(
                    ed_sorted,
                    left_on='day',
                    right_on='filed_date',
                    by='ident',
                    strategy='backward',
                )
                d_to_di = {d: idx for idx, d in enumerate(unique_days)}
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
            ca_df = self.corporate_actions(ident=target_idents, start=unique_days[0], end=unique_days[-1])
            d_to_di = {d: idx for idx, d in enumerate(unique_days)}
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

    def panel_1d(
        self,
        vars: str | Sequence[str] = ('close', 'volume'),
        start: str = '2006-01-01',
        end: str | None = None,
        idents: Sequence[str] | None = None,
        adjust: Literal['none', 'split', 'total_return'] = 'total_return',
        edgar_period: Literal['Q', 'FY'] = 'Q',
        asset_type: Literal['all', 'stocks', 'funds'] = 'all',
        as_of_day: str | None = None,
    ) -> Panel:
        """
        Loads 20-year daily actual-price OHLCV (`data/historic_daily/bars_1d.parquet`) paired seamlessly
        with 18-year point-in-time SEC EDGAR fundamentals (`edgar_filings_all.parquet`) and
        20-year splits & cash dividends (`corporate_actions_all.parquet`).
        """
        var_list = [vars] if isinstance(vars, str) else list(vars)
        at_norm = self._normalize_asset_type(asset_type)
        p = self.paths()
        bars_file = p['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        resolved_idents = list(idents) if idents is not None else None
        if resolved_idents is None and at_norm != 'all':
            resolved_idents = self.available_idents(start=start, end=end, asset_type=at_norm)
        elif resolved_idents is not None and at_norm != 'all':
            allowed = set(self.available_idents(start=start, end=end, asset_type=at_norm))
            resolved_idents = [s for s in resolved_idents if s in allowed]

        s_dt = date.fromisoformat(start[:10])
        e_dt = date.fromisoformat(end[:10]) if end else date.today()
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
        if adjust == 'total_return':
            close_lookup = {
                (d.strftime('%Y-%m-%d'), s): float(c)
                for d, s, c in zip(bars_df['day'].to_list(), bars_df['ident'].to_list(), bars_df['close'].to_list())
                if c is not None
            }
        p_mult, v_mult = self.compute_pit_factors(
            days=unique_days,
            idents=target_idents,
            as_of_day=as_of_day or unique_days[-1],
            mode=adjust,
            close_lookup=close_lookup,
            use_all_history=True,
        )

        out_arrays: dict[str, np.ndarray] = {}
        bar_price_cols = {'open', 'high', 'low', 'close'}
        for v in var_list:
            if v in bar_price_cols or v == 'volume':
                arr = np.full((n_d, n_s), np.nan, dtype=np.float64)
                arr[row_i, col_j] = bars_df[v].cast(pl.Float64).to_numpy()
                if adjust != 'none':
                    arr *= (v_mult if v == 'volume' else p_mult)
                out_arrays[v] = arr

        ed_vars = [v for v in var_list if v in EDGAR_FVAR_SET and v not in out_arrays]
        if ed_vars:
            ed_df = self.edgar_filings(ident=target_idents, as_of_end=as_of_day or unique_days[-1], period_type=edgar_period, use_all_history=True)
            if ed_df.is_empty():
                for v in ed_vars:
                    out_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)
            else:
                grid_1d = pl.DataFrame({
                    'day': [date.fromisoformat(d) for d in unique_days for _ in target_idents],
                    'ident': target_idents * n_d,
                }).sort('day')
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
        from logic.lib_clients import create_client_schwab, fetch_polygon_splits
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
        start_y = (datetime.now().date() - timedelta(days=366 * years)).strftime('%Y-%m-%d')
        raw_splits = fetch_polygon_splits(start_y, datetime.now().strftime('%Y-%m-%d'), ticker=symbol)
        splits = [
            {'date': s['execution_date'], 'ratio': float(s['split_to']) / float(s['split_from'])}
            for s in raw_splits
            if float(s.get('split_from') or 0) > 0
        ]
        return unadjust_schwab_daily_candles(candles, symbol=symbol, splits=splits)

    def to_legacy_xarray(
        self,
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        qvars: Sequence[str] | None = None,
        fvars: Sequence[str] | None = None,
    ) -> xr.Dataset | None:
        """
        Builds an xarray.Dataset with legacy ('day', 'time', 'ident', 'qVar') and ('day', 'ident', 'fVar')
        layout directly from column-pruned Parquet files for backward compatibility with DataWindow / plots.
        """
        from logic.DataManager import DataManager
        from logic.lib_time import return_time_str_range

        days = self.available_days(start=start, end=end)
        if not days:
            return None
        target_idents = sorted(idents) if idents is not None else self.available_idents(start=days[0], end=days[-1])
        if not target_idents:
            return None

        q_list = list(qvars) if qvars is not None else list(DataManager.quote_fields)
        f_list = list(fvars) if fvars is not None else list(DataManager.fundamental_fields)
        times = return_time_str_range('00:00', '23:55')

        n_d, n_t, n_i, n_q, n_f = len(days), len(times), len(target_idents), len(q_list), len(f_list)
        arr_1d = np.full((n_d, n_i, n_f), np.nan, dtype=np.float64)

        d_to_i = {d: idx for idx, d in enumerate(days)}
        t_to_i = {t: idx for idx, t in enumerate(times)}
        s_to_i = {s: idx for idx, s in enumerate(target_idents)}
        status_cats = list(DataManager.quote_securityStatus_dtype.categories)
        status_map = {cat: float(idx) for idx, cat in enumerate(status_cats)}

        def _fill_day_5m(day_str: str) -> np.ndarray:
            out_day = np.full((n_t, n_i, n_q), np.nan, dtype=np.float64)
            dq = self.quotes(vars=q_list, ident=target_idents, start=day_str, end=day_str)
            if dq.is_empty():
                return out_day
            dq = dq.filter(pl.col('time').is_in(times) & pl.col('ident').is_in(target_idents))
            if dq.is_empty():
                return out_day
            ti_d = np.array([t_to_i[t] for t in dq['time'].to_list()], dtype=np.int64)
            si_d = np.array([s_to_i[s] for s in dq['ident'].to_list()], dtype=np.int64)
            for qi_d, qname_d in enumerate(q_list):
                if qname_d not in dq.columns:
                    continue
                if qname_d == 'quote.securityStatus' and dq[qname_d].dtype == pl.Utf8:
                    vals_d = dq[qname_d].replace_strict(status_map, default=np.nan).to_numpy()
                else:
                    vals_d = dq[qname_d].cast(pl.Float64, strict=False).to_numpy()
                out_day[ti_d, si_d, qi_d] = vals_d
            return out_day

        if n_d * n_t * n_i * n_q > 12_000_000:
            import dask.array as da
            from dask import delayed
            day_blocks = [
                da.from_delayed(delayed(_fill_day_5m)(d_str), shape=(n_t, n_i, n_q), dtype=np.float64)
                for d_str in days
            ]
            arr_5m: Any = da.stack(day_blocks, axis=0)
        else:
            arr_5m = np.full((n_d, n_t, n_i, n_q), np.nan, dtype=np.float64)
            q_df = self.quotes(vars=q_list, ident=target_idents, start=days[0], end=days[-1])
            if not q_df.is_empty():
                q_df = q_df.filter(
                    pl.col('day').dt.to_string('%Y-%m-%d').is_in(days)
                    & pl.col('time').is_in(times)
                    & pl.col('ident').is_in(target_idents)
                )
                if not q_df.is_empty():
                    di = np.array([d_to_i[d.strftime('%Y-%m-%d')] for d in q_df['day'].to_list()], dtype=np.int64)
                    ti = np.array([t_to_i[t] for t in q_df['time'].to_list()], dtype=np.int64)
                    si = np.array([s_to_i[s] for s in q_df['ident'].to_list()], dtype=np.int64)
                    for qi, qname in enumerate(q_list):
                        if qname not in q_df.columns:
                            continue
                        if qname == 'quote.securityStatus' and q_df[qname].dtype == pl.Utf8:
                            vals = q_df[qname].replace_strict(status_map, default=np.nan).to_numpy()
                        else:
                            vals = q_df[qname].cast(pl.Float64, strict=False).to_numpy()
                        arr_5m[di, ti, si, qi] = vals

        # Populate 1d Schwab fundamentals
        f_schwab_cols = [f for f in f_list if f in FUNDAMENTALS_1D_SCHEMA]
        if f_schwab_cols:
            f_df = self.fundamentals(vars=f_schwab_cols, ident=target_idents, start=days[0], end=days[-1])
            f_df = f_df.filter(pl.col('day').dt.to_string('%Y-%m-%d').is_in(days) & pl.col('ident').is_in(target_idents))
            if not f_df.is_empty():
                f_di = np.array([d_to_i[d.strftime('%Y-%m-%d')] for d in f_df['day'].to_list()], dtype=np.int64)
                f_si = np.array([s_to_i[s] for s in f_df['ident'].to_list()], dtype=np.int64)
                sub_map = {cat: float(idx) for idx, cat in enumerate(DataManager.fundamental_assetSubType_dtype.categories)}
                ex_map = {cat: float(idx) for idx, cat in enumerate(DataManager.fundamental_exchange_dtype.categories)}
                for fname in f_schwab_cols:
                    if fname not in f_df.columns:
                        continue
                    fi = f_list.index(fname)
                    col_s = f_df[fname]
                    if fname == 'assetSubType' and col_s.dtype == pl.Utf8:
                        vals = col_s.replace_strict(sub_map, default=np.nan).to_numpy()
                    elif fname == 'reference.exchange' and col_s.dtype == pl.Utf8:
                        vals = col_s.replace_strict(ex_map, default=np.nan).to_numpy()
                    elif col_s.dtype == pl.Date:
                        vals = col_s.dt.to_string('%Y%m%d').cast(pl.Float64, strict=False).to_numpy()
                    else:
                        vals = col_s.cast(pl.Float64, strict=False).to_numpy()
                    arr_1d[f_di, f_si, fi] = vals

        # Populate corporate actions in 1d
        if 'corporate.splitRatio' in f_list or 'corporate.divAmount' in f_list:
            ca_df = self.corporate_actions(ident=target_idents, start=days[0], end=days[-1])
            if not ca_df.is_empty():
                sp_fi = f_list.index('corporate.splitRatio') if 'corporate.splitRatio' in f_list else -1
                dv_fi = f_list.index('corporate.divAmount') if 'corporate.divAmount' in f_list else -1
                for r in ca_df.iter_rows(named=True):
                    ds_k = r['ex_date'].strftime('%Y-%m-%d')
                    if ds_k in d_to_i and r['ident'] in s_to_i:
                        di_v, si_v = d_to_i[ds_k], s_to_i[r['ident']]
                        if sp_fi >= 0 and r.get('corporate.splitRatio') is not None:
                            arr_1d[di_v, si_v, sp_fi] = float(r['corporate.splitRatio'])
                        if dv_fi >= 0 and r.get('corporate.divAmount') is not None:
                            arr_1d[di_v, si_v, dv_fi] = float(r['corporate.divAmount'])

        # Populate PIT SEC EDGAR columns in 1d if requested
        ed_cols = [f for f in f_list if f in EDGAR_FVAR_SET]
        if ed_cols:
            ed_df = self.edgar_filings(ident=target_idents, as_of_end=days[-1], period_type='Q')
            if not ed_df.is_empty():
                grid_1d = pl.DataFrame({
                    'day': [date.fromisoformat(d) for d in days for _ in target_idents],
                    'ident': target_idents * n_d,
                }).sort('day')
                joined = grid_1d.join_asof(
                    ed_df.sort('filed_date'),
                    left_on='day',
                    right_on='filed_date',
                    by='ident',
                    strategy='backward',
                )
                j_di = np.array([d_to_i[d.strftime('%Y-%m-%d')] for d in joined['day'].to_list()], dtype=np.int64)
                j_si = np.array([s_to_i[s] for s in joined['ident'].to_list()], dtype=np.int64)
                for fname in ed_cols:
                    if fname not in joined.columns:
                        continue
                    fi = f_list.index(fname)
                    col_s = joined[fname]
                    if col_s.dtype == pl.Date:
                        vals = col_s.dt.to_string('%Y%m%d').cast(pl.Float64, strict=False).to_numpy()
                    else:
                        vals = col_s.cast(pl.Float64, strict=False).to_numpy()
                    arr_1d[j_di, j_si, fi] = vals

        return xr.Dataset(
            data_vars={
                '5m': (['day', 'time', 'ident', 'qVar'], arr_5m),
                '1d': (['day', 'ident', 'fVar'], arr_1d),
            },
            coords={
                'day': days,
                'time': times,
                'ident': target_idents,
                'qVar': q_list,
                'fVar': f_list,
            },
        )


# Singleton ergonomic entry point: `from logic.DataCatalog import db`
db = DataCatalog()
