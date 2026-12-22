"""
Gills Quant Engine (@ Gill-01) — DataReader (`DR`) & Vectorized Panel Reader
File: logic/DataReader.py

Provides pure static columnar/lazy access (`DR.return_schwab_5m`, `DR.return_schwab_1d`,
`DR.return_schwab_1d_historic`, `DR.return_tradingview_1d`, `DR.return_edgar`,
`DR.return_actions`, `DR.return_latest_schwab_5m`) and resolution-tiered matrix builders
(`DR.build_panel_5m`, `DR.build_panel_1d`, `DR.build_panel_1d_historic`) across live 5m staging
ticks, monthly Parquet stores, and 20-year daily + 18-year PIT SEC EDGAR history (`data/historic_daily/`).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl

from logic.lib_parquet import (
    DEFAULT_DATA_PATH,
    get_paths,
    unadjust_schwab_daily_candles,
)
from logic.lib_schemas import (
    ALL_EDGAR_METRIC_COLS,
    BAR_1D_VAR_SET,
    BARS_1D_SCHEMA,
    CORP_FVAR_SET,
    CORPORATE_ACTIONS_SCHEMA,
    EDGAR_FVAR_SET,
    FUNDAMENTALS_1D_SCHEMA,
    PRICE_COLS_5M,
    QUOTES_5M_ONLY_VARS,
    QUOTES_5M_SCHEMA,
    TV_1D_SCHEMA,
    TV_META_VAR_SET,
    UNIVERSE_META_COLS,
    VOLUME_COLS_5M,
    AdjustMode,
    AssetType,
    Bar1dVar,
    CorporateVar,
    DataFreq,
    EdgarPeriod,
    EdgarVar,
    FundamentalVar,
    Panel1dHistoricVar,
    Panel1dVar,
    Panel5mVar,
    PanelHistoricVar,
    PanelVar,
    QuoteVar,
    ReturnFmt,
    SplitAdjustMode,
    TradingViewVar,
)
from logic.lib_time import get_nyse_close_map, get_nyse_trading_days, is_nyse_trading_day, now_et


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
        """Initialize an aligned 2D ``(T, N)`` multi-variable panel container.

        Parameters
        ----------
        arrays : dict[str, np.ndarray]
            Mapping of variable names to 2D NumPy matrices shaped ``(T, N)``.
        ts : np.ndarray
            Time axis array of length ``T`` (datetimes or date strings).
        idents : list[str]
            Ordered list of ``N`` ticker symbols matching matrix columns.
        days : np.ndarray or None, optional
            Optional date string array aligned with ``ts``; derived from ``ts`` when ``None``.
        times : np.ndarray or None, optional
            Optional ``HH:MM`` time string array for intraday panels.

        Returns
        -------
        None
            Stores panel arrays and coordinate axes on the instance.

        Notes
        -----
        [AI written]
        """
        self._arrays = arrays
        self.ts = ts
        self.idents = list(idents)
        self.days = days if days is not None else np.array([str(t)[:10] for t in ts])
        self.times = times

    @property
    def vars(self) -> list[str]:
        """Return the list of variable names stored in this panel.

        Returns
        -------
        list[str]
            Variable keys present in ``self._arrays``.

        Notes
        -----
        [AI written]
        """
        return list(self._arrays.keys())

    @property
    def shape(self) -> tuple[int, int]:
        """Return the ``(T, N)`` dimensions of this panel.

        Returns
        -------
        tuple[int, int]
            Tuple of ``(num_timestamps, num_symbols)``.

        Notes
        -----
        [AI written]
        """
        return (len(self.ts), len(self.idents))

    def _resolve_var(self, var: str | None = None) -> str:
        """Resolve an explicit variable name or default when the panel holds a single variable.

        Parameters
        ----------
        var : str or None, optional
            Requested variable name; required if the panel contains multiple variables.

        Returns
        -------
        str
            Validated variable key present in ``self._arrays``.

        Notes
        -----
        [AI written]
        """
        if var is not None:
            if var not in self._arrays:
                raise KeyError(f"Variable '{var}' not in Panel (available: {self.vars}).")
            return var
        if len(self._arrays) == 1:
            return next(iter(self._arrays))
        raise ValueError(f"Panel holds multiple variables {self.vars}; specify `var=...`.")

    def __getitem__(self, var: str) -> np.ndarray:
        """Return the 2D NumPy matrix for the requested variable.

        Parameters
        ----------
        var : str
            Variable key stored in the panel.

        Returns
        -------
        np.ndarray
            2D array shaped ``(T, N)`` for ``var``.

        Notes
        -----
        [AI written]
        """
        return self._arrays[var]

    def __contains__(self, var: str) -> bool:
        """Check whether a variable name is present in the panel.

        Parameters
        ----------
        var : str
            Variable name to test for membership.

        Returns
        -------
        bool
            ``True`` if ``var`` exists in the panel.

        Notes
        -----
        [AI written]
        """
        return var in self._arrays

    def to_numpy(self, var: str | None = None) -> np.ndarray:
        """Return the 2D NumPy matrix for ``var`` (or the sole panel variable).

        Parameters
        ----------
        var : str or None, optional
            Variable name to extract; optional only for single-variable panels.

        Returns
        -------
        np.ndarray
            2D array shaped ``(T, N)``.

        Notes
        -----
        [AI written]
        """
        return self._arrays[self._resolve_var(var)]

    def slice_window(self, end_idx: int, lookback: int | None = None, var: str | None = None) -> np.ndarray:
        """Return a zero-copy NumPy slice ending strictly at ``end_idx``.

        Parameters
        ----------
        end_idx : int
            Inclusive row index upper bound enforcing no future lookahead.
        lookback : int or None, optional
            Maximum number of trailing rows to include; uses all rows from index 0 if ``None``.
        var : str or None, optional
            Variable name to slice; optional only for single-variable panels.

        Returns
        -------
        np.ndarray
            View ``arr[start : end_idx + 1]`` of the underlying matrix.

        Notes
        -----
        [AI written]
        """
        arr = self._arrays[self._resolve_var(var)]
        if end_idx < 0 or arr.shape[0] == 0:
            return arr[:0]
        stop = min(end_idx + 1, arr.shape[0])
        start = max(0, stop - int(lookback)) if lookback is not None else 0
        return arr[start:stop]

    def to_polars(self, var: str | None = None) -> pl.DataFrame:
        """Convert a single panel variable into a wide Polars DataFrame.

        Parameters
        ----------
        var : str or None, optional
            Variable name to export; optional only for single-variable panels.

        Returns
        -------
        pl.DataFrame
            Wide DataFrame indexed by ``ts`` (intraday) or ``day`` (daily) with one column per symbol.

        Notes
        -----
        [AI written]
        """
        arr = self._arrays[self._resolve_var(var)]
        idx_name = 'ts' if self.times is not None else 'day'
        data: dict[str, Any] = {idx_name: self.ts}
        for j, sym in enumerate(self.idents):
            data[sym] = arr[:, j]
        return pl.DataFrame(data)

    def to_pandas(self, var: str | None = None) -> pd.DataFrame:
        """Convert a single panel variable into a wide pandas DataFrame.

        Parameters
        ----------
        var : str or None, optional
            Variable name to export; optional only for single-variable panels.

        Returns
        -------
        pd.DataFrame
            Wide DataFrame indexed by ``self.ts`` with ticker symbols as columns.

        Notes
        -----
        [AI written]
        """
        return pd.DataFrame(self._arrays[self._resolve_var(var)], index=self.ts, columns=self.idents)

    def to_xarray(self):
        """Convert all panel variables into an ``xarray.Dataset``.

        Returns
        -------
        xarray.Dataset
            Dataset with dimensions ``('ts'|'day', 'ident')`` and optional ``day``/``time`` coordinates.

        Notes
        -----
        [AI written]
        """
        import xarray as xr
        coord_name = 'ts' if self.times is not None else 'day'
        data_vars = {k: ([coord_name, 'ident'], v) for k, v in self._arrays.items()}
        coords: dict[str, Any] = {coord_name: self.ts, 'ident': self.idents}
        if self.times is not None:
            coords['day'] = (coord_name, self.days)
            coords['time'] = (coord_name, self.times)
        return xr.Dataset(data_vars=data_vars, coords=coords)

    def __repr__(self) -> str:
        """Return a concise string summary of the panel dimensions and variables.

        Returns
        -------
        str
            Representation in the form ``Panel(T=..., N=..., vars=[...])``.

        Notes
        -----
        [AI written]
        """
        return f"Panel(T={len(self.ts)}, N={len(self.idents)}, vars={self.vars})"


class DataReader:
    """
    Pure static lazy/columnar Parquet Lakehouse reader over `staging/`, `months/YYYY-MM/`,
    and `historic_daily/` (`DR = DataReader`).
    """

    data_path: Path = DEFAULT_DATA_PATH

    @staticmethod
    def _get_data_path() -> Path:
        """Resolve the active Lakehouse root data directory.

        Returns
        -------
        Path
            Explicit ``DataReader.data_path`` if overridden, otherwise ``DataManager.data_path``.

        Notes
        -----
        [AI written]
        """
        if Path(DataReader.data_path) != Path(DEFAULT_DATA_PATH):
            return Path(DataReader.data_path)
        from logic.DataManager import DataManager
        return Path(DataManager.data_path)

    @staticmethod
    def paths() -> dict[str, Path]:
        """Return canonical Lakehouse subdirectory paths for the active root directory.

        Returns
        -------
        dict[str, Path]
            Directory mapping returned by ``lib_parquet.get_paths``.

        Notes
        -----
        [AI written]
        """
        return get_paths(DataReader._get_data_path())

    @staticmethod
    def has_parquet_data() -> bool:
        """Check whether any staging or monthly Parquet files exist in the Lakehouse.

        Returns
        -------
        bool
            ``True`` if at least one Parquet data file is present.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
        if (p['staging'] / 'latest.parquet').exists():
            return True
        if p['months'].exists() and any(p['months'].glob('*/*.parquet')):
            return True
        if p['months'].exists() and any(p['months'].glob('*/daily/*.parquet')):
            return True
        return False

    @staticmethod
    def _should_sort(sort: bool | None, fmt: ReturnFmt) -> bool:
        """Determine whether a query should sort its output rows.

        Parameters
        ----------
        sort : bool or None
            Explicit sort flag override, or ``None`` to use format-based default.
        fmt : ReturnFmt
            Output format (``'lazy'``, ``'polars'``, or ``'pandas'``).

        Returns
        -------
        bool
            ``True`` if sorting should be applied (default ``False`` for lazy queries).

        Notes
        -----
        [AI written]
        """
        if sort is not None:
            return bool(sort)
        return str(fmt).lower().strip() != 'lazy'

    @staticmethod
    def _format_output(
        lf: pl.LazyFrame,
        fmt: ReturnFmt = 'lazy',
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Materialize or pass through a Polars ``LazyFrame`` in the requested format.

        Parameters
        ----------
        lf : pl.LazyFrame
            Query result lazy frame.
        fmt : ReturnFmt, optional
            Desired return format: ``'lazy'``, ``'polars'``, or ``'pandas'``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Output frame in the requested format.

        Notes
        -----
        [AI written]
        """
        f_norm = str(fmt).lower().strip()
        if f_norm == 'lazy':
            return lf
        if f_norm == 'polars':
            return lf.collect()
        if f_norm == 'pandas':
            return lf.collect().to_pandas()
        raise ValueError(f"Invalid fmt '{fmt}'. Expected 'lazy', 'polars', or 'pandas'.")

    @staticmethod
    def _reject_5m_vars(var_list: Sequence[str], caller: str) -> None:
        """Raise ``ValueError`` if any 5-minute-only quote variables are requested from a daily builder.

        Parameters
        ----------
        var_list : Sequence[str]
            Variable names requested by the caller.
        caller : str
            Name of the calling method included in the error message.

        Returns
        -------
        None
            Raises ``ValueError`` if disallowed 5m-only variables are present.

        Notes
        -----
        [AI written]
        """
        bad = [v for v in var_list if v in QUOTES_5M_ONLY_VARS]
        if bad:
            raise ValueError(
                f"{caller}() operates at 1d resolution or coarser and cannot load 5m-only quote variables {bad}. "
                "Use DR.build_panel_5m() for 5m intraday quote variables."
            )

    # ------------------------------------------------------------------
    # Discovery Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_5m_sources(
        start_dt: date | None = None,
        end_dt: date | None = None,
    ) -> list[tuple[str, Path, set[date] | None]]:
        """Resolve non-overlapping 5-minute Parquet sources across staging, daily, and monthly tiers.

        Parameters
        ----------
        start_dt : date or None, optional
            Optional inclusive lower date bound for pruning files.
        end_dt : date or None, optional
            Optional inclusive upper date bound for pruning files.

        Returns
        -------
        list[tuple[str, Path, set[date] or None]]
            Tuples of ``(kind, path, exclude_days_set)`` prioritizing staging > daily > monthly.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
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

    @staticmethod
    def available_days(
        freq: DataFreq = '5m',
        start: str | None = None,
        end: str | None = None,
    ) -> list[str]:
        """Return sorted available trading dates for the ``'5m'`` or ``'1d'`` Lakehouse store.

        Parameters
        ----------
        freq : DataFreq, optional
            Target store resolution (``'5m'`` or ``'1d'``).
        start : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` start bound.
        end : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` end bound.

        Returns
        -------
        list[str]
            Sorted list of available ``YYYY-MM-DD`` date strings.

        Notes
        -----
        [AI written]
        """
        f_norm = str(freq).lower().strip()
        if f_norm not in ('5m', '1d'):
            raise ValueError(f"Unsupported freq '{freq}' for available_days(). Expected '5m' or '1d'.")
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        p = DataReader.paths()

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
        for kind, path, excl in DataReader._resolve_5m_sources(s_dt, e_dt):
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
        """Normalize an ``asset_type`` filter string into canonical lowercase form.

        Parameters
        ----------
        asset_type : str
            Raw asset-type label (e.g., ``'stock'``, ``'etf'``, ``'all'``).

        Returns
        -------
        str
            Canonical asset-type filter string.

        Notes
        -----
        [AI written]
        """
        at_norm = str(asset_type).lower().strip()
        if at_norm == 'all':
            return 'all'
        if at_norm in ('stock', 'stocks'):
            return 'stocks'
        if at_norm in ('fund', 'funds'):
            return 'funds'
        raise ValueError(f"Invalid asset_type '{asset_type}'. Expected 'all', 'stocks', or 'funds'.")

    @staticmethod
    def available_idents(
        start: str | None = None,
        end: str | None = None,
        asset_type: AssetType = 'all',
    ) -> list[str]:
        """Return sorted ticker symbols available in the Lakehouse within optional filters.

        Parameters
        ----------
        start : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` end date bound.
        asset_type : AssetType, optional
            Asset-type filter (default ``'all'``).

        Returns
        -------
        list[str]
            Sorted list of matching ticker symbols.

        Notes
        -----
        [AI written]
        """
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        p = DataReader.paths()

        # Check point-in-time universe_1d.parquet first when filtering by asset_type
        at_norm = DataReader._normalize_asset_type(asset_type)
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
            u00_long = DataReader._get_data_path().parent / 'universes' / 'u00_long.csv'
            if u00_long.exists():
                udf = pl.read_csv(u00_long)
                if 'type' in udf.columns and 'name' in udf.columns:
                    return sorted(udf.filter(pl.col('type').str.to_lowercase() == target_t)['name'].to_list())

        idents: set[str] = set()
        for kind, path, _ in DataReader._resolve_5m_sources(s_dt, e_dt):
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

    @staticmethod
    def return_latest_schwab_5m(
        fmt: ReturnFmt = 'lazy',
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Return the most recent 5-minute quote snapshot across the universe.

        Parameters
        ----------
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Snapshot from ``staging/latest.parquet``, falling back to the latest populated 5m slot.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
        latest_p = p['staging'] / 'latest.parquet'
        if latest_p.exists():
            try:
                lf = pl.scan_parquet(latest_p)
                return DataReader._format_output(lf, fmt)
            except Exception:
                pass
        days = DataReader.available_days()
        if days:
            for d in reversed(days):
                df_d = DataReader.return_schwab_5m(day=d, fmt='polars')
                if not df_d.is_empty() and 'quote.mark' in df_d.columns:
                    valid = df_d.filter(pl.col('quote.mark').is_not_null())
                    if not valid.is_empty():
                        last_t = valid['time'].max()
                        return DataReader._format_output(valid.filter(pl.col('time') == last_t).lazy(), fmt)
        return DataReader._format_output(pl.DataFrame(schema=QUOTES_5M_SCHEMA).lazy(), fmt)

    @staticmethod
    def price(ident: str, field: str = 'quote.mark') -> float | None:
        """Return the latest scalar quote price for a single symbol from ``staging/latest.parquet``.

        Parameters
        ----------
        ident : str
            Ticker symbol to look up.
        field : str, optional
            Primary quote field to read (default ``'quote.mark'``; falls back to ``'quote.lastPrice'``).

        Returns
        -------
        float or None
            Latest finite price value, or ``None`` if unavailable.

        Notes
        -----
        [AI written]
        """
        snap = DataReader.return_latest_schwab_5m(fmt='polars')
        if snap.is_empty():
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
        """Raise ``ValueError`` if a ``YYYY-MM-DD`` date string is passed in a symbol/var argument.

        Parameters
        ----------
        val : Any
            Value or sequence of values passed to ``arg_name``.
        arg_name : str
            Parameter name reported in the error message.

        Returns
        -------
        None
            Raises ``ValueError`` when a date-formatted string is detected.

        Notes
        -----
        [AI written]
        """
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
        """Normalize mutually exclusive ``ident`` and ``idents`` arguments into a symbol list.

        Parameters
        ----------
        ident : str or Sequence[str] or None
            Legacy singular alias for ``idents``.
        idents : str or Sequence[str] or None
            Preferred symbol or sequence of symbols.

        Returns
        -------
        list[str] or None
            List of ticker symbols, or ``None`` when neither argument is supplied.

        Notes
        -----
        [AI written]
        """
        if ident is not None and idents is not None:
            raise ValueError("Pass either 'ident' or 'idents', not both.")
        raw = idents if idents is not None else ident
        if raw is None:
            return None
        DataReader._reject_date_as_arg(raw, 'idents' if idents is not None else 'ident')
        return [raw] if isinstance(raw, str) else list(raw)

    @staticmethod
    def _normalize_adjust(adjust: bool | str) -> AdjustMode:
        """Normalize a boolean or string adjustment setting into a canonical ``AdjustMode``.

        Parameters
        ----------
        adjust : bool or str
            Adjustment flag (``True`` -> ``'total_return'``, ``False`` -> ``'none'``) or mode string.

        Returns
        -------
        AdjustMode
            One of ``'none'``, ``'split'``, or ``'total_return'``.

        Notes
        -----
        [AI written]
        """
        if isinstance(adjust, bool):
            return 'total_return' if adjust else 'none'
        adj_norm = str(adjust).lower().strip()
        if adj_norm in ('none', 'split', 'total_return'):
            return adj_norm  # type: ignore[return-value]
        raise ValueError(f"Invalid adjust '{adjust}'. Expected bool or 'none' | 'split' | 'total_return'.")

    @staticmethod
    def _parse_intraday_freq_minutes(freq: str) -> int:
        """Parse an intraday Polars duration string into a multiple of 5 minutes.

        Parameters
        ----------
        freq : str
            Frequency label such as ``'5m'``, ``'15m'``, ``'30m'``, or ``'1h'``.

        Returns
        -------
        int
            Interval length in minutes (positive multiple of 5).

        Notes
        -----
        [AI written]
        """
        f_norm = str(freq).lower().strip()
        if f_norm == '5m':
            return 5
        m = re.fullmatch(r'(\d+)(m|h)', f_norm)
        if not m:
            raise ValueError(
                f"Unsupported intraday frequency '{freq}' for 5m store. "
                "Use Polars intraday durations ('5m', '10m', '15m', '30m', '1h', '2h', '4h'), "
                "use start_time='16:00', end_time='16:00' for 16:00 ET intraday snapshots, "
                "or call DR.return_schwab_1d_historic() / DR.build_panel_1d_historic() for historic daily data."
            )
        step_m = int(m.group(1)) * (60 if m.group(2) == 'h' else 1)
        if step_m < 5 or step_m % 5 != 0:
            raise ValueError(
                f"Intraday freq '{freq}' must be a multiple of 5m (e.g. '5m', '15m', '30m', '1h')."
            )
        return step_m

    @staticmethod
    def _apply_rth_calendar_filter_lazy(
        lf: pl.LazyFrame,
        cal_start: date,
        cal_end: date,
        apply_close_cap: bool,
    ) -> pl.LazyFrame:
        """Filter a lazy intraday frame to open NYSE sessions and optional early-close caps.

        Parameters
        ----------
        lf : pl.LazyFrame
            Lazy frame containing ``day`` and ``time`` columns.
        cal_start : date
            Inclusive calendar start date.
        cal_end : date
            Inclusive calendar end date.
        apply_close_cap : bool
            If ``True``, cap timestamps on early-close sessions at the NYSE half-day close time.

        Returns
        -------
        pl.LazyFrame
            Filtered lazy frame restricted to valid NYSE sessions.

        Notes
        -----
        [AI written]
        """
        if cal_start > cal_end:
            return lf.filter(pl.lit(False))
        day_strs = get_nyse_trading_days(cal_start.isoformat(), cal_end.isoformat())
        trading_days = [date.fromisoformat(s) for s in day_strs]
        if not trading_days:
            return lf.filter(pl.lit(False))
        lf = lf.filter(pl.col('day').is_in(trading_days))
        if apply_close_cap:
            close_map = get_nyse_close_map(day_strs)
            early_closes = {d: c for d, c in zip(trading_days, (close_map[s] for s in day_strs)) if c != '16:00'}
            if early_closes:
                cond = pl.lit(True)
                for d_val, c_str in early_closes.items():
                    cond = cond & ((pl.col('day') != d_val) | (pl.col('time') <= c_str))
                lf = lf.filter(cond)
        return lf

    # ------------------------------------------------------------------
    # Core 5-Minute & Daily Readers (Lazy by default)
    # ------------------------------------------------------------------
    @staticmethod
    def return_schwab_5m(
        vars: QuoteVar | Sequence[QuoteVar] | None = None,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        day: str | None = None,
        rth: bool = False,
        start_time: str | None = None,
        end_time: str | None = None,
        freq: str = '5m',
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read 5-minute Schwab quotes across staging and monthly Parquet tiers.

        Parameters
        ----------
        vars : QuoteVar or Sequence[QuoteVar] or None, optional
            Subset of quote columns to project; returns all columns when ``None``.
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        day : str or None, optional
            Shorthand for a single ``YYYY-MM-DD`` trading day.
        rth : bool, optional
            If ``True``, filter rows to NYSE regular trading hours.
        start_time : str or None, optional
            Optional inclusive ``HH:MM`` ET start time filter.
        end_time : str or None, optional
            Optional inclusive ``HH:MM`` ET end time filter.
        freq : str, optional
            Intraday sampling frequency (default ``'5m'``).
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Filtered 5-minute quotes frame with predicate and column pushdown.

        Notes
        -----
        [AI written]
        """
        step_m = DataReader._parse_intraday_freq_minutes(freq)

        if day is not None:
            start = day[:10]
            end = day[:10]
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None

        t_start = start_time if start_time is not None else ('09:30' if rth else None)
        t_end = end_time if end_time is not None else ('16:00' if rth else None)

        req_vars: list[str] | None = None
        if vars is not None:
            DataReader._reject_date_as_arg(vars, 'vars')
            req_vars = [vars] if isinstance(vars, str) else list(vars)
        req_idents = DataReader._resolve_ident_alias(ident, idents)

        base_keys = ['day', 'time', 'ts', 'ident']
        read_cols = None
        if req_vars is not None:
            read_cols = list(dict.fromkeys(base_keys + [v for v in req_vars if v in QUOTES_5M_SCHEMA]))

        scan_opts = pl.ScanCastOptions(
            datetime_cast=['millisecond-upcast', 'microsecond-downcast', 'nanosecond-downcast']
        )
        lazy_frames: list[pl.LazyFrame] = []
        cal_min_d: date | None = None
        cal_max_d: date | None = None

        for kind, path, excl in DataReader._resolve_5m_sources(s_dt, e_dt):
            if kind == 'staging_dir':
                ticks = sorted(path.glob('*.parquet'))
                if not ticks:
                    continue
                lf = pl.scan_parquet(ticks, cast_options=scan_opts)
                src_min = src_max = date.fromisoformat(path.name[:10])
            elif kind == 'daily':
                lf = pl.scan_parquet(path, cast_options=scan_opts)
                src_min = src_max = date.fromisoformat(path.stem[:10])
            else:
                lf = pl.scan_parquet(path, cast_options=scan_opts)
                yr, mo = int(path.parent.name[:4]), int(path.parent.name[5:7])
                src_min = date(yr, mo, 1)
                src_max = (src_min.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)

            cal_min_d = src_min if cal_min_d is None else min(cal_min_d, src_min)
            cal_max_d = src_max if cal_max_d is None else max(cal_max_d, src_max)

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

            if 'ts' in (read_cols or schema_names):
                lf = lf.with_columns(pl.col('ts').cast(pl.Datetime('ms')))
            if kind == 'staging_dir':
                lf = lf.unique(subset=['ident', 'day', 'time'], keep='last')
            lazy_frames.append(lf)

        if not lazy_frames:
            out_schema = {k: QUOTES_5M_SCHEMA[k] for k in read_cols} if read_cols else QUOTES_5M_SCHEMA
            return DataReader._format_output(pl.DataFrame(schema=out_schema).lazy(), fmt)

        out_lf = lazy_frames[0] if len(lazy_frames) == 1 else pl.concat(lazy_frames, how='diagonal_relaxed')
        if rth and cal_min_d is not None and cal_max_d is not None:
            c_s = max(cal_min_d, s_dt) if s_dt else cal_min_d
            c_e = min(cal_max_d, e_dt) if e_dt else cal_max_d
            out_lf = DataReader._apply_rth_calendar_filter_lazy(out_lf, c_s, c_e, apply_close_cap=(end_time is None))
        if DataReader._should_sort(sort, fmt):
            out_lf = out_lf.sort(['ts', 'ident'])
        return DataReader._format_output(out_lf, fmt)

    @staticmethod
    def return_schwab_1d(
        vars: FundamentalVar | Sequence[FundamentalVar] | None = None,
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read daily Schwab fundamental and reference fields from monthly Parquet archives.

        Parameters
        ----------
        vars : FundamentalVar or Sequence[FundamentalVar] or None, optional
            Subset of fundamental columns to project; returns all columns when ``None``.
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Daily Schwab fundamentals frame from ``data/months/*/fundamentals_1d.parquet``.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
        f_files = sorted(p['months'].glob('*/fundamentals_1d.parquet')) if p['months'].exists() else []
        s_dt = date.fromisoformat(start[:10]) if start else None
        e_dt = date.fromisoformat(end[:10]) if end else None
        req_idents = DataReader._resolve_ident_alias(ident, idents)

        req_vars: list[str] | None = None
        if vars is not None:
            DataReader._reject_date_as_arg(vars, 'vars')
            req_vars = [vars] if isinstance(vars, str) else list(vars)

        if not f_files:
            out_schema = (
                {k: FUNDAMENTALS_1D_SCHEMA.get(k, pl.Float64) for k in dict.fromkeys(['day', 'ident'] + req_vars)}
                if req_vars is not None
                else FUNDAMENTALS_1D_SCHEMA
            )
            return DataReader._format_output(pl.DataFrame(schema=out_schema).lazy(), fmt)

        lf = pl.scan_parquet(f_files)
        if s_dt:
            lf = lf.filter(pl.col('day') >= s_dt)
        if e_dt:
            lf = lf.filter(pl.col('day') <= e_dt)
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))

        if req_vars is not None:
            schema_names = set(lf.collect_schema().names())
            want = list(dict.fromkeys(['day', 'ident'] + [v for v in req_vars if v in schema_names]))
            lf = lf.select(want)

        if DataReader._should_sort(sort, fmt):
            lf = lf.sort(['day', 'ident'])
        return DataReader._format_output(lf, fmt)

    @staticmethod
    def return_actions(
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        use_all_history: bool = False,
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read stock splits and cash dividends from Lakehouse corporate-actions stores.

        Parameters
        ----------
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start ex-date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end ex-date bound.
        use_all_history : bool, optional
            If ``True``, read 20-year ``corporate_actions_all.parquet`` instead of monthly files.
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Corporate-actions frame indexed by ex-date and symbol.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
        all_ca = p['historic_daily'] / 'corporate_actions_all.parquet'
        if use_all_history and all_ca.exists():
            ca_files = [all_ca]
        else:
            ca_files = sorted(p['months'].glob('*/corporate_actions.parquet')) if p['months'].exists() else []
            if not ca_files and all_ca.exists():
                ca_files = [all_ca]
        req_idents = DataReader._resolve_ident_alias(ident, idents)
        if not ca_files:
            return DataReader._format_output(pl.DataFrame(schema=CORPORATE_ACTIONS_SCHEMA).lazy(), fmt)

        lf = pl.scan_parquet(ca_files)
        if start:
            lf = lf.filter(pl.col('ex_date') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('ex_date') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        lf = lf.unique(subset=['ex_date', 'ident', 'action_type'], keep='last')
        if DataReader._should_sort(sort, fmt):
            lf = lf.sort(['ex_date', 'ident'])
        return DataReader._format_output(lf, fmt)

    @staticmethod
    def return_edgar(
        idents: str | Sequence[str] | None = None,
        as_of_end: str | None = None,
        period_type: str = 'Q',
        use_all_history: bool = False,
        latest_period_only: bool = True,
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read point-in-time SEC EDGAR XBRL filings indexed by ``filed_date`` and ``period_end``.

        Parameters
        ----------
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        as_of_end : str or None, optional
            Inclusive ``YYYY-MM-DD`` upper bound on ``filed_date`` to prevent lookahead.
        period_type : str, optional
            Filing period classification (``'Q'`` for quarterly or ``'FY'`` for annual).
        use_all_history : bool, optional
            If ``True``, read ``edgar_filings_all.parquet`` rather than monthly archives.
        latest_period_only : bool, optional
            If ``True``, retain only the latest reported filing per period.
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Point-in-time SEC EDGAR filings frame.

        Notes
        -----
        [AI written]
        """
        p = DataReader.paths()
        req_idents = DataReader._resolve_ident_alias(ident, idents)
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
            lf = lf.unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
            if latest_period_only:
                schema_names = set(lf.collect_schema().names())
                dedup_keys = ['ident', 'accn', 'period_type'] if 'accn' in schema_names else ['ident', 'filed_date', 'period_type']
                lf = lf.sort(['ident', 'filed_date', 'period_end']).unique(subset=dedup_keys, keep='last')
            if DataReader._should_sort(sort, fmt):
                lf = lf.sort(['ident', 'filed_date', 'period_end'])
            return DataReader._format_output(lf, fmt)

        # Fallback to snapshot in data/reference/current_edgar_data.parquet if monthly/all not built yet
        ref_cur = DataReader._get_data_path() / 'reference' / 'current_edgar_data.parquet'
        if ref_cur.exists():
            lf = pl.scan_parquet(ref_cur)
            schema_names = set(lf.collect_schema().names())
            if req_idents is not None and 'ident' in schema_names:
                lf = lf.filter(pl.col('ident').is_in(req_idents))
            rename_map = {c: f'fundamental.{c}' for c in ALL_EDGAR_METRIC_COLS if c in schema_names}
            if rename_map:
                lf = lf.rename(rename_map)
            if 'filed_date' not in schema_names:
                lf = lf.with_columns(pl.lit(date(2000, 1, 1), dtype=pl.Date).alias('filed_date'))
            return DataReader._format_output(lf, fmt)
        return DataReader._format_output(pl.DataFrame().lazy(), fmt)

    @staticmethod
    def return_schwab_1d_historic(
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read unadjusted 20-year daily OHLCV bars from ``historic_daily/bars_1d.parquet``.

        Parameters
        ----------
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Unadjusted actual-price daily OHLCV frame with predicate pushdown.

        Notes
        -----
        [AI written]
        """
        req_idents = DataReader._resolve_ident_alias(ident, idents)
        bars_file = DataReader.paths()['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return DataReader._format_output(pl.DataFrame(schema=BARS_1D_SCHEMA).lazy(), fmt)
        lf = pl.scan_parquet(bars_file)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        if DataReader._should_sort(sort, fmt):
            lf = lf.sort(['day', 'ident'])
        return DataReader._format_output(lf, fmt)

    @staticmethod
    def return_tradingview_1d(
        idents: str | Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        asset_type: AssetType = 'all',
        fmt: ReturnFmt = 'lazy',
        sort: bool | None = None,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame | pd.DataFrame:
        """Read daily point-in-time TradingView ``u00`` screener snapshots across months.

        Parameters
        ----------
        idents : str or Sequence[str] or None, optional
            Optional ticker symbol or sequence of symbols to filter.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        asset_type : AssetType, optional
            Asset-type filter (default ``'all'``).
        fmt : ReturnFmt, optional
            Output format: ``'lazy'`` (default), ``'polars'``, or ``'pandas'``.
        sort : bool or None, optional
            Whether to sort output rows; defaults to ``False`` for lazy frames.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        pl.LazyFrame or pl.DataFrame or pd.DataFrame
            Point-in-time TradingView universe snapshot frame from ``universe_1d.parquet``.

        Notes
        -----
        Handles schema evolution seamlessly across older 10-column monthly files.
        [AI written]
        """
        req_idents = DataReader._resolve_ident_alias(ident, idents)
        at_norm = DataReader._normalize_asset_type(asset_type)
        p = DataReader.paths()
        u_files = sorted(p['months'].glob('*/universe_1d.parquet')) if p['months'].exists() else []
        if not u_files:
            return DataReader._format_output(pl.DataFrame(schema=TV_1D_SCHEMA).lazy(), fmt)
        lf = (
            pl.scan_parquet(u_files[0])
            if len(u_files) == 1
            else pl.concat([pl.scan_parquet(f) for f in u_files], how='diagonal_relaxed')
        )
        existing_cols = set(lf.collect_schema().names())
        missing_exprs = [
            pl.lit(None, dtype=dt).alias(c)
            for c, dt in TV_1D_SCHEMA.items()
            if c not in existing_cols
        ]
        if missing_exprs:
            lf = lf.with_columns(missing_exprs)
        if start:
            lf = lf.filter(pl.col('day') >= date.fromisoformat(start[:10]))
        if end:
            lf = lf.filter(pl.col('day') <= date.fromisoformat(end[:10]))
        if req_idents is not None:
            lf = lf.filter(pl.col('ident').is_in(req_idents))
        if at_norm in ('stocks', 'funds'):
            target_t = 'stock' if at_norm == 'stocks' else 'fund'
            lf = lf.filter(pl.col('type').str.to_lowercase() == target_t)
        if DataReader._should_sort(sort, fmt):
            lf = lf.sort(['day', 'ident'])
        return DataReader._format_output(lf, fmt)

    # ------------------------------------------------------------------
    # Point-in-Time Corporate Action Adjustment Engine (< 5 ms sparse)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_pit_factors(
        days: list[str],
        idents: list[str],
        as_of_day: str | None = None,
        mode: AdjustMode = 'total_return',
        close_lookup: dict[tuple[str, str], float] | None = None,
        use_all_history: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute point-in-time price and volume adjustment multiplier matrices.

        Parameters
        ----------
        days : list[str]
            Ordered list of ``D`` trading dates (``YYYY-MM-DD``).
        idents : list[str]
            Ordered list of ``N`` ticker symbols.
        as_of_day : str or None, optional
            Anchor date preventing future lookahead; defaults to ``days[-1]``.
        mode : AdjustMode, optional
            Adjustment mode: ``'none'``, ``'split'``, or ``'total_return'``.
        close_lookup : dict[tuple[str, str], float] or None, optional
            Optional precomputed ``(day, ident) -> close`` lookup for dividend factor calculation.
        use_all_history : bool, optional
            If ``True``, read splits/dividends from 20-year ``corporate_actions_all.parquet``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Pair of ``(price_multipliers, volume_multipliers)`` arrays shaped ``(D, N)``.

        Notes
        -----
        [AI written]
        """
        n_d, n_s = len(days), len(idents)
        price_mult = np.ones((n_d, n_s), dtype=np.float64)
        vol_mult = np.ones((n_d, n_s), dtype=np.float64)
        if mode == 'none' or n_d == 0 or n_s == 0:
            return price_mult, vol_mult

        anchor = (as_of_day or days[-1])[:10]
        ca_df = DataReader.return_actions(
            ident=idents, start=days[0], end=anchor, use_all_history=use_all_history, fmt='polars',
        )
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
    # Resolution-Tiered Matrix Builders (`build_panel_*`)
    # ------------------------------------------------------------------
    @staticmethod
    def _populate_daily_overlays(
        var_list: Sequence[str],
        already_populated: set[str],
        unique_days: list[str],
        target_idents: list[str],
        d_to_di: dict[str, int],
        sym_to_j: dict[str, int],
        price_mult_d: np.ndarray,
        vol_mult_d: np.ndarray,
        adj_mode: AdjustMode,
        clean: bool,
        as_of_day: str | None,
        edgar_period: str,
        use_all_history: bool,
    ) -> dict[str, np.ndarray]:
        """Populate ``(D, N)`` matrices for requested daily-or-coarser overlay variables.

        Parameters
        ----------
        var_list : Sequence[str]
            Full list of requested variable names.
        already_populated : set[str]
            Variables already built by the caller and skipped here.
        unique_days : list[str]
            Ordered list of ``D`` unique date strings (``YYYY-MM-DD``).
        target_idents : list[str]
            Ordered list of ``N`` ticker symbols.
        d_to_di : dict[str, int]
            Mapping from date string to row index in ``0..D-1``.
        sym_to_j : dict[str, int]
            Mapping from ticker symbol to column index in ``0..N-1``.
        price_mult_d : np.ndarray
            ``(D, N)`` price adjustment multiplier matrix.
        vol_mult_d : np.ndarray
            ``(D, N)`` volume adjustment multiplier matrix.
        adj_mode : AdjustMode
            Active adjustment mode (``'none'``, ``'split'``, or ``'total_return'``).
        clean : bool
            If ``True``, apply sanitization/clamping rules to loaded overlays.
        as_of_day : str or None
            Point-in-time cutoff date for EDGAR filings.
        edgar_period : str
            EDGAR period type (``'Q'`` or ``'FY'``).
        use_all_history : bool
            If ``True``, source overlays from ``historic_daily/`` full-history stores.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping of newly populated overlay variable names to ``(D, N)`` matrices.

        Notes
        -----
        [AI written]
        """
        n_d, n_s = len(unique_days), len(target_idents)
        daily_arrays: dict[str, np.ndarray] = {}
        day_start, day_end = unique_days[0], unique_days[-1]

        def _scatter_daily(df: pl.DataFrame, col_src: str, out_key: str, price_scale: bool = False, vol_scale: bool = False) -> None:
            """Scatter a long-format daily Polars column into a ``(D, N)`` NumPy matrix.

            Parameters
            ----------
            df : pl.DataFrame
                Source long-format DataFrame containing ``day``, ``ident``, and ``col_src``.
            col_src : str
                Column name to extract from ``df``.
            out_key : str
                Destination key stored inside ``daily_arrays``.
            price_scale : bool, optional
                If ``True``, multiply values by ``price_mult_d`` when scaling.
            vol_scale : bool, optional
                If ``True``, multiply values by ``vol_mult_d`` when scaling.

            Returns
            -------
            None
                Writes the populated ``(D, N)`` matrix into ``daily_arrays[out_key]``.

            Notes
            -----
            [AI written]
            """
            if col_src not in df.columns:
                return
            is_obj = df[col_src].dtype in (pl.Utf8, pl.Boolean, pl.Date)
            d_mat = np.full((n_d, n_s), None if is_obj else np.nan, dtype=object if is_obj else np.float64)
            if not df.is_empty():
                valid_df = df.filter(
                    pl.col('day').dt.to_string('%Y-%m-%d').is_in(unique_days)
                    & pl.col('ident').is_in(target_idents)
                )
                if not valid_df.is_empty():
                    f_di = np.array([d_to_di[d.strftime('%Y-%m-%d')] for d in valid_df['day'].to_list()], dtype=np.int64)
                    f_sj = np.array([sym_to_j[s] for s in valid_df['ident'].to_list()], dtype=np.int64)
                    if df[col_src].dtype == pl.Date:
                        vals = valid_df[col_src].dt.to_string('%Y-%m-%d').to_list()
                    elif is_obj:
                        vals = valid_df[col_src].to_list()
                    else:
                        vals = valid_df[col_src].cast(pl.Float64, strict=False).to_numpy()
                    d_mat[f_di, f_sj] = vals
            if not is_obj:
                if adj_mode != 'none':
                    if price_scale:
                        d_mat *= price_mult_d
                    elif vol_scale:
                        d_mat *= vol_mult_d
                if clean and price_scale:
                    d_mat[d_mat <= 0] = np.nan
            daily_arrays[out_key] = d_mat

        # 1. Historic / EOD daily OHLCV bars (`open`, `high`, `low`, `close`, `volume`)
        b_vars = [v for v in var_list if v in BAR_1D_VAR_SET and v not in already_populated and v not in daily_arrays]
        if b_vars:
            bars_df = DataReader.return_schwab_1d_historic(
                idents=target_idents, start=day_start, end=day_end, fmt='polars',
            )
            for v in b_vars:
                if v in bars_df.columns:
                    _scatter_daily(bars_df, v, v, price_scale=(v != 'volume'), vol_scale=(v == 'volume'))
                else:
                    daily_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)

        # 2. Daily Schwab fundamentals & reference variables
        f_vars = [
            v for v in var_list
            if v in FUNDAMENTALS_1D_SCHEMA and v not in ('day', 'ident')
            and v not in already_populated and v not in daily_arrays
        ]
        if f_vars:
            f_df = DataReader.return_schwab_1d(
                vars=f_vars, idents=target_idents, start=day_start, end=day_end, fmt='polars',
            )
            for v in f_vars:
                if v in f_df.columns:
                    _scatter_daily(f_df, v, v, price_scale=(v in PRICE_COLS_5M))
                else:
                    daily_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)

        # 3. Point-in-time TradingView daily screener variables (supports tv.close + future TV columns)
        known_non_tv = (
            set(QUOTES_5M_SCHEMA)
            | set(FUNDAMENTALS_1D_SCHEMA)
            | BAR_1D_VAR_SET
            | EDGAR_FVAR_SET
            | CORP_FVAR_SET
        )
        tv_vars = [
            v for v in var_list
            if (v in TV_META_VAR_SET or v == 'tv.close' or v not in known_non_tv)
            and v not in already_populated and v not in daily_arrays
        ]
        if tv_vars:
            tv_df = DataReader.return_tradingview_1d(
                idents=target_idents, start=day_start, end=day_end, fmt='polars',
            )
            for v in tv_vars:
                src_col = 'close' if v == 'tv.close' else v
                if src_col in tv_df.columns:
                    _scatter_daily(tv_df, src_col, v, price_scale=(v == 'tv.close'))

        # 4. Point-in-time SEC EDGAR fundamentals via backward join_asof (filed_date <= day)
        ed_vars = [v for v in var_list if v in EDGAR_FVAR_SET and v not in already_populated and v not in daily_arrays]
        if ed_vars:
            ed_df = DataReader.return_edgar(
                idents=target_idents,
                as_of_end=as_of_day or day_end,
                period_type=edgar_period,
                use_all_history=use_all_history,
                fmt='polars',
            )
            if ed_df.is_empty():
                for v in ed_vars:
                    daily_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)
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
                        daily_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)
                        continue
                    is_dt = joined[v].dtype == pl.Date
                    d_mat = np.full((n_d, n_s), None if is_dt else np.nan, dtype=object if is_dt else np.float64)
                    d_mat[j_di, j_sj] = (
                        joined[v].dt.to_string('%Y-%m-%d').to_list()
                        if is_dt
                        else joined[v].cast(pl.Float64, strict=False).to_numpy()
                    )
                    daily_arrays[v] = d_mat

        # 5. Sparse corporate actions if requested
        ca_vars = [v for v in var_list if v in CORP_FVAR_SET and v not in already_populated and v not in daily_arrays]
        if ca_vars:
            ca_df = DataReader.return_actions(
                idents=target_idents, start=day_start, end=day_end, use_all_history=use_all_history, fmt='polars',
            )
            for v in ca_vars:
                d_mat = np.full((n_d, n_s), np.nan, dtype=np.float64)
                if not ca_df.is_empty() and v in ca_df.columns:
                    sub_ca = ca_df.filter(pl.col(v).is_not_null())
                    for r in sub_ca.iter_rows(named=True):
                        ds_k = r['ex_date'].strftime('%Y-%m-%d')
                        if ds_k in d_to_di and r['ident'] in sym_to_j:
                            d_mat[d_to_di[ds_k], sym_to_j[r['ident']]] = float(r[v])
                daily_arrays[v] = d_mat

        return daily_arrays

    @staticmethod
    def build_panel_5m(
        vars: Panel5mVar | Sequence[Panel5mVar],
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        freq: str = '5m',
        rth: bool = True,
        start_time: str | None = None,
        end_time: str | None = None,
        adjust: bool | AdjustMode = True,
        edgar_period: EdgarPeriod = 'Q',
        asset_type: AssetType = 'all',
        as_of_day: str | None = None,
        clean: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> Panel:
        """Build an aligned intraday ``(T, N)`` ``Panel`` supporting 5m and coarser variables.

        Parameters
        ----------
        vars : Panel5mVar or Sequence[Panel5mVar]
            Variable name or sequence of variable names to include.
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        idents : Sequence[str] or None, optional
            Optional list of ticker symbols; includes all available symbols when ``None``.
        freq : str, optional
            Intraday bar frequency (default ``'5m'``).
        rth : bool, optional
            If ``True``, restrict rows to NYSE regular trading hours.
        start_time : str or None, optional
            Optional inclusive ``HH:MM`` ET start time filter.
        end_time : str or None, optional
            Optional inclusive ``HH:MM`` ET end time filter.
        adjust : bool or AdjustMode, optional
            Corporate-action adjustment mode (default ``True`` / ``'total_return'``).
        edgar_period : EdgarPeriod, optional
            EDGAR filing period type (``'Q'`` or ``'FY'``).
        asset_type : AssetType, optional
            Asset-type filter (default ``'all'``).
        as_of_day : str or None, optional
            Point-in-time anchor date preventing lookahead in adjustments and filings.
        clean : bool, optional
            If ``True``, sanitize outliers and apply schema cleaning rules.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        Panel
            Aligned intraday ``Panel`` of shape ``(T, N)``.

        Notes
        -----
        [AI written]
        """
        DataReader._reject_date_as_arg(vars, 'vars')
        var_list = [vars] if isinstance(vars, str) else list(vars)
        at_norm = DataReader._normalize_asset_type(asset_type)
        adj_mode = DataReader._normalize_adjust(adjust)
        resolved_arg = DataReader._resolve_ident_alias(ident, idents)
        target_idents = sorted(resolved_arg) if resolved_arg is not None else DataReader.available_idents(start=start, end=end, asset_type=at_norm)
        if not target_idents:
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        q_vars = [v for v in var_list if v in QUOTES_5M_SCHEMA and v not in ('day', 'time', 'ts', 'ident')]
        need_mark_for_div = (adj_mode == 'total_return') and any(
            (v in PRICE_COLS_5M) or (v in {'open', 'high', 'low', 'close', 'tv.close'}) for v in var_list
        )
        fetch_q = list(dict.fromkeys(q_vars + (['quote.mark'] if need_mark_for_div else [])))

        q_df = DataReader.return_schwab_5m(
            vars=fetch_q if fetch_q else ['quote.mark'],
            idents=target_idents,
            start=start,
            end=end,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            fmt='polars',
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
            price_mult_d, vol_mult_d = DataReader.compute_pit_factors(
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

        # 2. Broadcast all requested 1d/coarser variables onto the 5m grid
        daily_overlays = DataReader._populate_daily_overlays(
            var_list=var_list,
            already_populated=set(out_arrays.keys()),
            unique_days=unique_days,
            target_idents=target_idents,
            d_to_di=d_to_di,
            sym_to_j=sym_to_j,
            price_mult_d=price_mult_d,
            vol_mult_d=vol_mult_d,
            adj_mode=adj_mode,
            clean=clean,
            as_of_day=as_of_day,
            edgar_period=edgar_period,
            use_all_history=False,
        )
        for v, arr_d in daily_overlays.items():
            out_arrays[v] = arr_d[day_idx_for_t]
        for v in var_list:
            if v not in out_arrays:
                out_arrays[v] = np.full((n_t, n_s), np.nan, dtype=np.float64)

        return Panel(out_arrays, ts=ts_vals, idents=target_idents, days=np.array(day_strs), times=time_strs)

    @staticmethod
    def build_panel_1d(
        vars: Panel1dVar | Sequence[Panel1dVar],
        start: str | None = None,
        end: str | None = None,
        idents: Sequence[str] | None = None,
        adjust: bool | AdjustMode = 'total_return',
        edgar_period: EdgarPeriod = 'Q',
        asset_type: AssetType = 'all',
        as_of_day: str | None = None,
        clean: bool = True,
        trading_days_only: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> Panel:
        """Build a daily-resolution ``(D, N)`` ``Panel`` over recent Lakehouse stores.

        Parameters
        ----------
        vars : Panel1dVar or Sequence[Panel1dVar]
            Daily-or-coarser variable name(s) to load (rejects 5m-only quote variables).
        start : str or None, optional
            Inclusive ``YYYY-MM-DD`` start date bound.
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date bound.
        idents : Sequence[str] or None, optional
            Optional list of ticker symbols; includes all available symbols when ``None``.
        adjust : bool or AdjustMode, optional
            Corporate-action adjustment mode (default ``'total_return'``).
        edgar_period : EdgarPeriod, optional
            EDGAR filing period type (``'Q'`` or ``'FY'``).
        asset_type : AssetType, optional
            Asset-type filter (default ``'all'``).
        as_of_day : str or None, optional
            Point-in-time anchor date preventing future lookahead.
        clean : bool, optional
            If ``True``, sanitize outliers and apply cleaning rules.
        trading_days_only : bool, optional
            If ``True``, filter the date axis to open NYSE trading days (``XNYS``).
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        Panel
            Aligned daily ``Panel`` of shape ``(D, N)``.

        Notes
        -----
        Includes ``bars_1d`` trading days in the query window even if ``fundamentals_1d`` or ``universe_1d`` missed a session.
        [AI written]
        """
        DataReader._reject_date_as_arg(vars, 'vars')
        var_list = [vars] if isinstance(vars, str) else list(vars)
        DataReader._reject_5m_vars(var_list, 'build_panel_1d')

        at_norm = DataReader._normalize_asset_type(asset_type)
        adj_mode = DataReader._normalize_adjust(adjust)
        resolved_idents = DataReader._resolve_ident_alias(ident, idents)
        allowed_set: set[str] | None = None
        if at_norm != 'all':
            allowed_set = set(DataReader.available_idents(start=start, end=end, asset_type=at_norm))
            if resolved_idents is not None:
                resolved_idents = [s for s in resolved_idents if s in allowed_set]

        s1d_base = DataReader.return_schwab_1d(vars=[], idents=resolved_idents, start=start, end=end, fmt='polars')
        tv_base = DataReader.return_tradingview_1d(
            idents=resolved_idents, start=start, end=end, asset_type=at_norm, fmt='polars',
        )

        day_set: set[str] = set()
        ident_set: set[str] = set()
        if not s1d_base.is_empty():
            s1d_use = s1d_base.filter(pl.col('ident').is_in(list(allowed_set))) if allowed_set is not None else s1d_base
            if not s1d_use.is_empty():
                day_set.update(d.strftime('%Y-%m-%d') for d in s1d_use['day'].to_list() if d is not None)
                ident_set.update(s1d_use['ident'].to_list())
        if not tv_base.is_empty():
            day_set.update(d.strftime('%Y-%m-%d') for d in tv_base['day'].to_list() if d is not None)
            ident_set.update(tv_base['ident'].to_list())

        bars_start = start or (min(day_set) if day_set else None)
        bars_end = end or (max(day_set) if day_set else None)
        if bars_start is not None or bars_end is not None or not day_set:
            bars_fb = DataReader.return_schwab_1d_historic(
                idents=resolved_idents, start=bars_start, end=bars_end, fmt='polars',
            )
            if allowed_set is not None and not bars_fb.is_empty():
                bars_fb = bars_fb.filter(pl.col('ident').is_in(list(allowed_set)))
            if not bars_fb.is_empty():
                day_set.update(d.strftime('%Y-%m-%d') for d in bars_fb['day'].to_list() if d is not None)
                ident_set.update(bars_fb['ident'].to_list())

        unique_days = (
            [d for d in sorted(day_set) if is_nyse_trading_day(d)]
            if trading_days_only
            else sorted(day_set)
        )
        target_idents = sorted(resolved_idents) if resolved_idents is not None else sorted(i for i in ident_set if i)
        if not unique_days or not target_idents:
            return Panel({v: np.empty((0, len(target_idents))) for v in var_list}, np.array([]), target_idents)

        d_to_di = {d: i for i, d in enumerate(unique_days)}
        sym_to_j = {s: j for j, s in enumerate(target_idents)}
        use_all = unique_days[0] < '2025-09-01'

        close_lookup: dict[tuple[str, str], float] | None = None
        if adj_mode == 'total_return':
            close_lookup = {}
            f_cls = DataReader.return_schwab_1d(
                vars=['quote.closePrice'], idents=target_idents, start=unique_days[0], end=unique_days[-1], fmt='polars',
            )
            if not f_cls.is_empty() and 'quote.closePrice' in f_cls.columns:
                for r in f_cls.filter(pl.col('quote.closePrice').is_not_null()).iter_rows(named=True):
                    v_px = float(r['quote.closePrice'])
                    if v_px > 0:
                        close_lookup[(r['day'].strftime('%Y-%m-%d'), r['ident'])] = v_px
            b_cls = DataReader.return_schwab_1d_historic(
                idents=target_idents, start=unique_days[0], end=unique_days[-1], fmt='polars',
            )
            if not b_cls.is_empty():
                for r in b_cls.filter(pl.col('close').is_not_null()).iter_rows(named=True):
                    v_px = float(r['close'])
                    if v_px > 0:
                        close_lookup[(r['day'].strftime('%Y-%m-%d'), r['ident'])] = v_px

        p_mult, v_mult = DataReader.compute_pit_factors(
            days=unique_days,
            idents=target_idents,
            as_of_day=as_of_day or unique_days[-1],
            mode=adj_mode,
            close_lookup=close_lookup,
            use_all_history=use_all,
        )

        out_arrays = DataReader._populate_daily_overlays(
            var_list=var_list,
            already_populated=set(),
            unique_days=unique_days,
            target_idents=target_idents,
            d_to_di=d_to_di,
            sym_to_j=sym_to_j,
            price_mult_d=p_mult,
            vol_mult_d=v_mult,
            adj_mode=adj_mode,
            clean=clean,
            as_of_day=as_of_day,
            edgar_period=edgar_period,
            use_all_history=use_all,
        )
        n_d, n_s = len(unique_days), len(target_idents)
        for v in var_list:
            if v not in out_arrays:
                out_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)

        return Panel(out_arrays, ts=np.array(unique_days), idents=target_idents, days=np.array(unique_days), times=None)

    @staticmethod
    def build_panel_1d_historic(
        vars: Panel1dHistoricVar | Sequence[Panel1dHistoricVar] = ('close', 'volume'),
        start: str = '2006-01-01',
        end: str | None = None,
        idents: Sequence[str] | None = None,
        adjust: bool | AdjustMode = 'total_return',
        edgar_period: EdgarPeriod = 'Q',
        asset_type: AssetType = 'all',
        as_of_day: str | None = None,
        clean: bool = True,
        *,
        ident: str | Sequence[str] | None = None,
    ) -> Panel:
        """Build a 20-year daily ``(D, N)`` ``Panel`` paired with point-in-time EDGAR and actions.

        Parameters
        ----------
        vars : Panel1dHistoricVar or Sequence[Panel1dHistoricVar], optional
            Daily-or-coarser variable name(s) to load (default ``('close', 'volume')``).
        start : str, optional
            Inclusive ``YYYY-MM-DD`` start date (default ``'2006-01-01'``).
        end : str or None, optional
            Inclusive ``YYYY-MM-DD`` end date; defaults to latest available day.
        idents : Sequence[str] or None, optional
            Optional list of ticker symbols; includes all available symbols when ``None``.
        adjust : bool or AdjustMode, optional
            Corporate-action adjustment mode (default ``'total_return'``).
        edgar_period : EdgarPeriod, optional
            EDGAR filing period type (``'Q'`` or ``'FY'``).
        asset_type : AssetType, optional
            Asset-type filter (default ``'all'``).
        as_of_day : str or None, optional
            Point-in-time anchor date preventing future lookahead.
        clean : bool, optional
            If ``True``, sanitize outliers and apply cleaning rules.
        ident : str or Sequence[str] or None, optional
            Legacy singular alias for ``idents``.

        Returns
        -------
        Panel
            Aligned historic daily ``Panel`` of shape ``(D, N)``.

        Notes
        -----
        Rejects 5m-only quote variables.
        [AI written]
        """
        DataReader._reject_date_as_arg(vars, 'vars')
        var_list = [vars] if isinstance(vars, str) else list(vars)
        DataReader._reject_5m_vars(var_list, 'build_panel_1d_historic')

        at_norm = DataReader._normalize_asset_type(asset_type)
        adj_mode = DataReader._normalize_adjust(adjust)
        p = DataReader.paths()
        bars_file = p['historic_daily'] / 'bars_1d.parquet'
        if not bars_file.exists():
            return Panel({v: np.empty((0, 0)) for v in var_list}, np.array([]), [])

        resolved_idents = DataReader._resolve_ident_alias(ident, idents)
        if resolved_idents is None and at_norm != 'all':
            resolved_idents = DataReader.available_idents(start=start, end=end, asset_type=at_norm)
        elif resolved_idents is not None and at_norm != 'all':
            allowed = set(DataReader.available_idents(start=start, end=end, asset_type=at_norm))
            resolved_idents = [s for s in resolved_idents if s in allowed]

        end_str = (end[:10] if end else now_et().date().strftime('%Y-%m-%d'))
        bars_df = DataReader.return_schwab_1d_historic(
            idents=resolved_idents, start=start, end=end_str, fmt='polars',
        )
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
        p_mult, v_mult = DataReader.compute_pit_factors(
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

        daily_overlays = DataReader._populate_daily_overlays(
            var_list=var_list,
            already_populated=set(out_arrays.keys()),
            unique_days=unique_days,
            target_idents=target_idents,
            d_to_di=d_to_i,
            sym_to_j=s_to_j,
            price_mult_d=p_mult,
            vol_mult_d=v_mult,
            adj_mode=adj_mode,
            clean=clean,
            as_of_day=as_of_day,
            edgar_period=edgar_period,
            use_all_history=True,
        )
        out_arrays.update(daily_overlays)
        for v in var_list:
            if v not in out_arrays:
                out_arrays[v] = np.full((n_d, n_s), np.nan, dtype=np.float64)

        return Panel(out_arrays, ts=np.array(unique_days), idents=target_idents, days=np.array(unique_days), times=None)

    @staticmethod
    def fetch_daily_live(
        symbol: str,
        years: int = 20,
        adjust: SplitAdjustMode = 'none',
    ) -> pl.DataFrame:
        """Pull multi-year daily OHLCV bars live from Schwab for an arbitrary ticker.

        Parameters
        ----------
        symbol : str
            Ticker symbol to fetch (need not belong to ``u00``).
        years : int, optional
            Number of trailing years of daily history to request (default ``20``).
        adjust : SplitAdjustMode, optional
            Split-adjustment handling mode (default ``'none'`` for actual as-traded prices).

        Returns
        -------
        pl.DataFrame
            Daily OHLCV DataFrame for ``symbol``.

        Notes
        -----
        Optionally un-adjusts Schwab split adjustments using Polygon split history.
        [AI written]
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


# Ergonomic class alias: `from logic.DataReader import DR`
DR = DataReader
