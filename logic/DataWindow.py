"""
Gills Quant Engine (@ Gill-01) - Windowed Backtest & Analysis Data Store
File: logic/DataWindow.py

Provides the DataWindow class for multi-month cold & hot Zarr store stitching,
lazy loading, point-in-time backward corporate action adjustments, dynamic universe
filtering, sector/industry metadata attachment, and high-performance pane extraction
(get_pane, iter_panes) for quantitative research, indicator calculation, and backtesting.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from logic.DataManager import DataManager
from logic.lib_adjustments import calculate_adjustment_factors, extract_db_corporate_actions
from logic.lib_dynamic_filters import DynamicFilter, UniverseMask, compile_dynamic_filter
from logic.lib_time import return_day_str_range

warnings.filterwarnings("ignore", message=".*Zarr format 3.*")
warnings.filterwarnings("ignore", message=".*does not have a Zarr V3 specification.*")
warnings.filterwarnings("ignore", message=".*Increasing number of chunks.*")


class DataWindow:
    """
    Unified, high-performance, lazy-loading data store for quantitative research and backtesting.
    
    Mounts historical monthly cold stores and active hot master DB across `[start_day, end_day]`,
    filters requested symbols/variables/asset types to conserve RAM, applies point-in-time backward price adjustments,
    attaches sector/industry metadata from `universes/u00_long.csv`, supports weekend filtering,
    regular trading hours gating, configurable sampling frequencies (`5m`, `15m`, `30m`, `1h`, `1d`),
    dynamic universe filtering via `lib_dynamic_filters`, disk caching in top-level `cache/`,
    and exposes sub-millisecond point-in-time window extraction (`get_pane`) and simulation iterators (`iter_panes`).

    ### Examples
    ```python
    from logic.DataWindow import DataWindow, DW
    from logic.lib_dynamic_filters import DynamicFilter as DF, F

    # 1. Filter only common stocks (excluding ETFs/funds) with sector & industry metadata
    with DataWindow(asset_type="stocks", include_metadata=True) as dw:
        pane = dw.get_pane(window_length=5, frequency="1d")
        # DataFrame includes 'sector' and 'industry' columns
        print(pane)

    # 2. Extract a 2D Wide return/price matrix (Timestamps x Symbols)
    with DataWindow(idents=["AAPL", "NVDA", "AMZN"]) as dw:
        price_matrix = dw.get_pane(window_length=20, frequency="1d", var="quote.closePrice", return_format="wide")

    # 3. Dynamic Universe Filtering (Liquid momentum stock screen)
    filt = (
        DF.daily()
        .where(F('quote.closePrice') >= 5.0)
        .where(F('fundamental.avg10DaysVolume') >= 500_000)
        .top_n(by=F('quote.closePrice') * F('fundamental.avg10DaysVolume'), n=50)
        .intraday(lag='5m')
        .where(F('quote.askPrice') - F('quote.bidPrice') <= 0.08)
    )
    with DataWindow(dynamic_filters=filt) as dw:
        for timestamp, step_pane in dw.iter_panes(window_length="5d", frequency="30m", return_format="wide"):
            # Compute point-in-time signals with zero lookahead bias
            pass
    ```
    """

    PRICE_FIELDS = {
        'quote.openPrice', 'quote.highPrice', 'quote.lowPrice', 'quote.lastPrice',
        'quote.mark', 'quote.closePrice', 'quote.askPrice', 'quote.bidPrice',
        'extended.lastPrice', 'extended.mark', 'extended.askPrice', 'extended.bidPrice'
    }

    VOLUME_FIELDS = {
        'quote.totalVolume', 'extended.totalVolume', 'quote.askSize', 'quote.bidSize',
        'quote.lastSize', 'extended.askSize', 'extended.bidSize', 'extended.lastSize'
    }

    DEFAULT_Q_VARS = [
        'quote.openPrice', 'quote.highPrice', 'quote.lowPrice',
        'quote.lastPrice', 'quote.mark', 'quote.totalVolume', 'quote.askPrice', 'quote.bidPrice'
    ]

    DEFAULT_F_VARS = [
        'quote.closePrice', 'corporate.splitRatio', 'corporate.divAmount',
        'fundamental.peRatio', 'fundamental.eps', 'fundamental.avg10DaysVolume'
    ]

    VALID_CADENCE_MINUTES = {
        "5m": 5, "5min": 5,
        "10m": 10, "10min": 10,
        "15m": 15, "15min": 15,
        "30m": 30, "30min": 30,
        "1h": 60, "60m": 60, "one_hour": 60,
        "2h": 120, "120m": 120,
        "4h": 240, "240m": 240,
        "1d": 1440, "day": 1440, "daily": 1440,
    }

    _cached_u00_long: Optional[pl.DataFrame] = None

    @classmethod
    def _get_u00_long_df(cls) -> Optional[pl.DataFrame]:
        """Loads and caches the u00_long.csv universe metadata file."""
        if cls._cached_u00_long is not None:
            return cls._cached_u00_long
        u00_path = Path(__file__).resolve().parent.parent / "universes" / "u00_long.csv"
        if u00_path.exists():
            try:
                cls._cached_u00_long = pl.read_csv(u00_path)
                return cls._cached_u00_long
            except Exception:
                return None
        return None

    def __init__(
        self,
        start_day: Optional[str] = None,
        end_day: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        exclude_weekends: bool = True,
        exclude_non_trading_hours: bool = True,
        set_times: Optional[List[str]] = None,
        adjust_prices: bool = True,
        asset_type: Literal["all", "stock", "stocks", "fund", "funds"] = "all",
        include_metadata: bool = False,
        idents: Optional[Union[str, List[str]]] = None,
        qVars: Optional[Union[str, List[str]]] = None,
        fVars: Optional[Union[str, List[str]]] = None,
        frequency: str = "5m",
        dynamic_filters: Optional[Union[DynamicFilter, Dict[str, Any]]] = None,
        extend_fVar_lookback: bool = False,
        preload_into_memory: bool = False,
        use_cache: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initializes a DataWindow research and backtesting data store.

        Parameters:
        - `start_day` (`str`, optional): Earliest date string (`YYYY-MM-DD`) to mount. If omitted, defaults to the earliest date in the hot DB (~180d ago). Pass an explicit earlier date (e.g. `'2024-01-01'`) to mount monthly cold archives.
        - `end_day` (`str`, optional): Latest date string (`YYYY-MM-DD`) to mount. Defaults to yesterday (`today - 1d`) to avoid partial daily cron writes.
        - `start_time` (`str`): Daily start time slot (`HH:MM`). Defaults to `'00:00'`. Gated when `exclude_non_trading_hours` is True.
        - `end_time` (`str`): Daily end time slot (`HH:MM`). Defaults to `'23:55'`. Gated when `exclude_non_trading_hours` is True.
        - `exclude_weekends` (`bool`): If True, excludes Saturday and Sunday dates. Defaults to `True`.
        - `exclude_non_trading_hours` (`bool`): If True, restricts intraday time slots strictly to regular market hours (`09:30` to `16:00`, 78 bars). Defaults to `True`.
        - `set_times` (`list[str]`, optional): Explicit whitelist of time strings (e.g. `['09:30', '12:00', '15:55']`) to retain for each trading day.
        - `adjust_prices` (`bool`): If True, calculates and applies point-in-time backward split and dividend adjustment factors. Defaults to `True`.
        - `asset_type` (`'all'`, `'stocks'`, `'funds'`): Filter universe by asset class. Pass `'stocks'` to include only equities, or `'funds'` to include only ETFs and funds. Defaults to `'all'`.
        - `include_metadata` (`bool`): If True, automatically attaches `'sector'` and `'industry'` columns from `u00_long.csv` to output DataFrames. Defaults to `False`.
        - `idents` (`str` or `list[str]`, optional): Target ticker symbol or list of symbols to mount. If None, mounts the full active universe (~10,500 symbols).
        - `qVars` (`str` or `list[str]`, optional): Quote variables to load. Defaults to core 8 fields. Pass `'all'` to load all 36 quote variables.
        - `fVars` (`str` or `list[str]`, optional): Fundamental variables to load. Defaults to core 6 fields. Pass `'all'` to load all 76 fundamental variables.
        - `frequency` (`str`): Base bar sampling frequency (`'5m'`, `'10m'`, `'15m'`, `'30m'`, `'1h'`, `'2h'`, `'4h'`, `'1d'`). Defaults to `'5m'`.
        - `dynamic_filters` (`DynamicFilter` or `dict`, optional): DynamicFilter fluent builder instance or dictionary AST defining point-in-time universe selection rules.
        - `extend_fVar_lookback` (`bool`): If True, shifts fundamental lookups backward by 1 day for pre-04:00 AM extended hours research. Defaults to `False`.
        - `preload_into_memory` (`bool`): If True, eagerly loads all mounted Zarr arrays into RAM buffers upon initialization. Defaults to `False`.
        - `use_cache` (`bool`): If True, enables Parquet disk caching for heavy pane queries. Defaults to `True`.
        - `cache_dir` (`str` or `Path`, optional): Custom filesystem directory for persistent caching. Defaults to top-level `cache/`.
        """
        self.exclude_weekends = exclude_weekends
        self.include_weekends = not exclude_weekends
        self.exclude_non_trading_hours = exclude_non_trading_hours
        self._custom_start_time = start_time
        self._custom_end_time = end_time
        self.start_time = start_time or "00:00"
        self.end_time = end_time or "23:55"
        self.set_times = set_times
        self.frequency = frequency
        self.sampling_frequency = frequency
        self.adjust_prices = adjust_prices
        self.asset_type = asset_type.lower() if isinstance(asset_type, str) else "all"
        self.include_metadata = include_metadata
        self.extend_fVar_lookback = extend_fVar_lookback
        self.preload_into_memory = preload_into_memory
        self.use_cache = use_cache

        # Cache directory (top-level cache/)
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(__file__).resolve().parent.parent / 'cache'
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / 'panes').mkdir(parents=True, exist_ok=True)
        (self.cache_dir / 'meta').mkdir(parents=True, exist_ok=True)
        (self.cache_dir / 'locks').mkdir(parents=True, exist_ok=True)

        # Symbols / idents resolution
        if isinstance(idents, str):
            raw_idents = [idents.upper()]
        elif isinstance(idents, (list, tuple, set)):
            raw_idents = [str(s).upper() for s in idents]
        else:
            raw_idents = None

        # Asset type filtering ('stocks' vs 'funds')
        if self.asset_type in ("stock", "stocks", "fund", "funds"):
            df_long = self._get_u00_long_df()
            if df_long is not None and "name" in df_long.columns and "type" in df_long.columns:
                target_type = "stock" if self.asset_type in ("stock", "stocks") else "fund"
                type_syms = set(df_long.filter(pl.col("type") == target_type)["name"].to_list())
                if raw_idents is None:
                    self.idents = sorted(list(type_syms))
                else:
                    self.idents = sorted([s for s in raw_idents if s in type_syms])
            else:
                self.idents = raw_idents
        else:
            self.idents = raw_idents
        self.symbols = self.idents

        # Variables resolution
        if qVars == 'all' or qVars == ['all']:
            self.qvars = list(DataManager.quote_fields)
        elif isinstance(qVars, (list, tuple)):
            self.qvars = list(qVars)
        elif isinstance(qVars, str):
            self.qvars = [qVars]
        else:
            self.qvars = list(self.DEFAULT_Q_VARS)
        self.qVars = self.qvars

        if fVars == 'all' or fVars == ['all']:
            self.fvars = list(DataManager.fundamental_fields)
        elif isinstance(fVars, (list, tuple)):
            self.fvars = list(fVars)
        elif isinstance(fVars, str):
            self.fvars = [fVars]
        else:
            self.fvars = list(self.DEFAULT_F_VARS)
        self.fVars = self.fvars

        # Date Bounds Resolution (start_day, end_day)
        if end_day is None:
            self.end_day = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            self.end_day = str(end_day)

        # Mount stores and build store route index
        self._stores: List[xr.Dataset] = []
        self._day_to_store_idx: Dict[str, int] = {}
        self._ds = self._mount_stores(start_day=start_day, end_day=self.end_day)

        if start_day is None:
            available_raw_days = sorted([str(d) for d in self._ds.day.values])
            self.start_day = available_raw_days[0] if available_raw_days else self.end_day
        else:
            self.start_day = str(start_day)

        self._store_ident_sets = [set(str(s) for s in st.ident.values) for st in self._stores]
        self._store_ident_lists = [[str(s) for s in st.ident.values] for st in self._stores]

        # Available coordinates
        all_raw_days = sorted([str(d) for d in self._ds.day.values])
        if self.exclude_weekends:
            self.available_days = [d for d in all_raw_days if datetime.strptime(d, "%Y-%m-%d").weekday() < 5]
        else:
            self.available_days = all_raw_days

        self.available_symbols = sorted([str(s) for s in self._ds.ident.values])
        self.available_idents = self.available_symbols

        raw_times = sorted([str(t) for t in self._ds['5m'].time.values]) if '5m' in self._ds else []
        self.available_times = self._resolve_cadence_times(
            raw_times,
            cadence=self.frequency,
            exclude_non_trading_hours=self.exclude_non_trading_hours,
            set_times=self.set_times,
            start_time=self._custom_start_time,
            end_time=self._custom_end_time,
        )

        # Point-in-time Corporate Action Factor Maps: symbol -> {day: factor}
        self._adj_factors: Dict[str, Dict[str, float]] = {}
        if self.adjust_prices and '1d' in self._ds:
            self._compute_backward_adjustment_factors()

        # Dynamic universe filters compilation
        self.dynamic_filters = dynamic_filters
        self._universe_mask: Optional[UniverseMask] = None
        if self.dynamic_filters is not None:
            self._universe_mask = compile_dynamic_filter(self.dynamic_filters, self)

        # Optional in-memory preloading
        if self.preload_into_memory:
            self._ds.load()
            for st in self._stores:
                st.load()

    def _resolve_cadence_times(
        self,
        time_slots: Sequence[str],
        cadence: Optional[str] = None,
        exclude_non_trading_hours: Optional[bool] = None,
        set_times: Optional[Sequence[str]] = None,
        as_of_time: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> List[str]:
        """
        Filters and downsamples daily time slots based on trading hours, custom lists, and bar cadence.

        Parameters:
        - `time_slots` (`Sequence[str]`): Sequence of available 5-minute time strings (e.g. `['00:00', '00:05', ..., '23:55']`).
        - `cadence` (`str`, optional): Target sampling cadence (e.g. `'5m'`, `'15m'`, `'30m'`, `'1h'`, `'4h'`).
        - `exclude_non_trading_hours` (`bool`, optional): If True, clamps times to `'09:30' <= t <= '16:00'`.
        - `set_times` (`Sequence[str]`, optional): Whitelist of specific time slots.
        - `as_of_time` (`str`, optional): Point-in-time intraday cutoff string (`HH:MM`). Retains only times `<= as_of_time`.
        - `start_time` (`str`, optional): Minimum start time when not in trading hours mode.
        - `end_time` (`str`, optional): Maximum end time when not in trading hours mode.

        Returns:
        - `list[str]`: Filtered and ordered list of time slot strings.
        """
        if not time_slots:
            return []

        use_trading_hours = self.exclude_non_trading_hours if exclude_non_trading_hours is None else exclude_non_trading_hours
        use_cadence = cadence or self.frequency or "5m"
        use_custom_times = set_times if set_times is not None else self.set_times

        if use_custom_times is not None:
            valid = [t for t in time_slots if t in use_custom_times]
        else:
            s_t = start_time if start_time is not None else (
                self._custom_start_time if self._custom_start_time is not None else ("09:30" if use_trading_hours else self.start_time)
            )
            e_t = end_time if end_time is not None else (
                self._custom_end_time if self._custom_end_time is not None else ("16:00" if use_trading_hours else self.end_time)
            )
            valid = [t for t in time_slots if s_t <= t <= e_t]

        if as_of_time:
            valid = [t for t in valid if t <= as_of_time]

        c = str(use_cadence).lower().strip()
        if c in ("10m", "10min"):
            valid = [t for t in valid if int(t.split(':')[1]) % 10 == 0]
        elif c in ("15m", "15min", "15_min"):
            valid = [t for t in valid if int(t.split(':')[1]) % 15 == 0]
        elif c in ("30m", "30min", "30_min"):
            valid = [t for t in valid if int(t.split(':')[1]) % 30 == 0]
        elif c in ("1h", "60m", "one_hour"):
            if use_trading_hours:
                valid = [t for t in valid if t in ("09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00")]
            else:
                valid = [t for t in valid if int(t.split(':')[1]) == 0]
        elif c in ("2h", "120m"):
            valid = [t for t in valid if int(t.split(':')[0]) % 2 == 0 and int(t.split(':')[1]) == 0]
        elif c in ("4h", "240m", "four_hour"):
            valid = [t for t in valid if int(t.split(':')[0]) % 4 == 0 and int(t.split(':')[1]) == 0]

        return valid

    def _mount_stores(self, start_day: Optional[str], end_day: str) -> xr.Dataset:
        """Mounts Parquet Lakehouse stores across [start_day, end_day] via DataCatalog."""
        from logic.DataCatalog import DataCatalog
        cat = DataCatalog(DataManager.data_path)
        if cat.has_parquet_data():
            pq_days = cat.available_days(start=start_day, end=end_day)
            if not pq_days and start_day is None:
                pq_days = cat.available_days()
            if pq_days:
                s_use = pq_days[0] if start_day is not None else pq_days[max(0, len(pq_days) - 180)]
                e_use = pq_days[-1]
                need_fvars = list(dict.fromkeys((self.fvars or []) + ['quote.closePrice', 'corporate.splitRatio', 'corporate.divAmount']))
                ds_pq = cat.to_legacy_xarray(
                    start=s_use,
                    end=e_use,
                    idents=self.idents,
                    qvars=self.qvars,
                    fvars=need_fvars,
                )
                if ds_pq is not None:
                    self._stores.append(ds_pq)
                    for d in ds_pq.day.values:
                        self._day_to_store_idx[str(d)] = 0
                    return ds_pq
        raise FileNotFoundError(f"No Parquet Lakehouse data found covering up to {end_day}.")

    def _compute_backward_adjustment_factors(self):
        """Pre-computes cumulative split & dividend adjustment factors per symbol using vectorized matrix scanning."""
        if '1d' not in self._ds or not self.available_symbols:
            return

        fvars = set(self._ds['1d'].fVar.values)
        has_splits_var = 'corporate.splitRatio' in fvars
        has_divs_var = 'corporate.divAmount' in fvars

        if not has_splits_var and not has_divs_var:
            return

        days = [str(d) for d in self._ds['1d'].day.values]
        symbols = self.available_symbols

        split_arr = self._ds['1d'].sel(fVar='corporate.splitRatio').values if has_splits_var else np.full((len(days), len(symbols)), np.nan)
        div_arr = self._ds['1d'].sel(fVar='corporate.divAmount').values if has_divs_var else np.full((len(days), len(symbols)), np.nan)

        split_mask = ~np.isnan(split_arr) & (split_arr > 0) & (np.abs(split_arr - 1.0) > 1e-4)
        div_mask = ~np.isnan(div_arr) & (div_arr > 0)
        has_actions = np.any(split_mask, axis=0) | np.any(div_mask, axis=0)

        action_sym_indices = np.where(has_actions)[0]
        if len(action_sym_indices) == 0:
            return

        action_symbols = [symbols[i] for i in action_sym_indices]
        has_close = 'quote.closePrice' in fvars
        close_matrix = self._ds['1d'].sel(ident=action_symbols, fVar='quote.closePrice').values if has_close else None

        for idx_pos, sym_idx in enumerate(action_sym_indices):
            sym = symbols[sym_idx]
            day_split_indices = np.where(split_mask[:, sym_idx])[0]
            day_div_indices = np.where(div_mask[:, sym_idx])[0]

            splits = [{'date': days[d_i], 'ratio': float(split_arr[d_i, sym_idx])} for d_i in day_split_indices]
            divs = [{'date': days[d_i], 'amount': float(div_arr[d_i, sym_idx])} for d_i in day_div_indices]

            if (splits or divs) and close_matrix is not None:
                df_close = pl.DataFrame({
                    'day': days,
                    'close': close_matrix[:, idx_pos]
                })
                df_factors = calculate_adjustment_factors(df_close, splits, divs)
                self._adj_factors[sym] = {row['day']: row['factor'] for row in df_factors.iter_rows(named=True)}

    def _parse_window_length(self, window_spec: Union[int, str], target_cadence: str) -> Tuple[str, int]:
        """
        Parses window_length into ('days' | 'bars', count).

        Parameters:
        - `window_spec` (`int` or `str`): Window length specification (e.g. `10`, `'10d'`, `'500b'`, `'2w'`).
        - `target_cadence` (`str`): Target sampling cadence string (`'1d'`, `'5m'`, `'30m'`, etc.).

        Returns:
        - `tuple[str, int]`: Tuple of `(unit, count)` where unit is `'days'` or `'bars'`.
        """
        if isinstance(window_spec, int):
            return ("days" if target_cadence in ("1d", "day", "daily") else "bars", int(window_spec))

        s = str(window_spec).strip().lower()
        m_bars = re.match(r"^(\d+)\s*(b|bars?|periods?)$", s)
        if m_bars:
            return ("bars", int(m_bars.group(1)))

        m_days = re.match(r"^(\d+)\s*(d|days?|trading_days?)$", s)
        if m_days:
            return ("days", int(m_days.group(1)))

        m_weeks = re.match(r"^(\d+)\s*(w|weeks?)$", s)
        if m_weeks:
            return ("days", int(m_weeks.group(1)) * 5)

        if s.isdigit():
            return ("days" if target_cadence in ("1d", "day", "daily") else "bars", int(s))

        raise ValueError(f"Unrecognized window_length format: '{window_spec}'. Use '10d', '500b', '2w', or an integer.")

    def compute_universe_mask(
        self,
        dynamic_filter: Optional[Union[DynamicFilter, Dict[str, Any]]] = None,
    ) -> UniverseMask:
        """
        Compiles and returns a point-in-time boolean UniverseMask for the active DataWindow.

        Parameters:
        - `dynamic_filter` (`DynamicFilter` or `dict`, optional): DynamicFilter builder or AST. If None, uses `self.dynamic_filters`.

        Returns:
        - `UniverseMask`: Pre-computed UniverseMask containing 2D or 3D boolean selection tensors.
        """
        target_filter = dynamic_filter if dynamic_filter is not None else self.dynamic_filters
        if target_filter is None:
            mask_2d = np.ones((len(self.available_days), len(self.available_symbols)), dtype=bool)
            return UniverseMask(days=self.available_days, symbols=self.available_symbols, mask=mask_2d)
        return compile_dynamic_filter(target_filter, self)

    def get_pane(
        self,
        window_length: Union[int, str],
        as_of_day: Optional[str] = None,
        as_of_time: Optional[str] = None,
        start_day: Optional[str] = None,
        idents: Optional[Union[str, List[str]]] = None,
        frequency: Optional[str] = None,
        cadence: Optional[str] = None,
        vars: Optional[Union[str, List[str]]] = None,
        var: Optional[str] = None,
        include_as_of_bar: bool = True,
        adjust_prices: Optional[bool] = None,
        include_metadata: Optional[bool] = None,
        exclude_non_trading_hours: Optional[bool] = None,
        set_times: Optional[List[str]] = None,
        exclude_weekends: Optional[bool] = None,
        on_invalid_window: Literal["nan", "error"] = "nan",
        return_format: Literal["polars", "polars_lazy", "lazy", "pandas", "xarray", "numpy", "wide", "matrix", "tensor"] = "polars",
    ) -> Union[pl.DataFrame, pl.LazyFrame, pd.DataFrame, xr.Dataset, np.ndarray]:
        """
        Retrieves a historical data pane anchored backward by `as_of_day`/`as_of_time`
        or forward by `start_day` with zero lookahead bias.

        Parameters:
        - `window_length` (`int` or `str`): Window depth (e.g. `10`, `'10d'`, `'500b'`, `'2w'`).
        - `as_of_day` (`str`, optional): Anchor date string (`YYYY-MM-DD`) for point-in-time historical retrieval.
        - `as_of_time` (`str`, optional): Point-in-time intraday cutoff string (`HH:MM`). Retains only ticks `<= as_of_time` on the anchor day.
        - `start_day` (`str`, optional): Alternative start date anchor (`YYYY-MM-DD`) for forward-looking slices.
        - `idents` (`str` or `list[str]`, optional): Ticker symbol or list of symbols to extract. Defaults to all mounted symbols.
        - `frequency` (`str`, optional): Target sampling resolution (`'1d'`, `'5m'`, `'10m'`, `'15m'`, `'30m'`, `'1h'`, `'2h'`, `'4h'`).
        - `cadence` (`str`, optional): Alias for `frequency`.
        - `vars` (`str` or `list[str]`, optional): Target variable name or list of variables to extract.
        - `var` (`str`, optional): Single target variable when extracting wide format 2D matrices (e.g. `'quote.mark'`).
        - `include_as_of_bar` (`bool`): If True, includes the bar ending exactly at `as_of_time`. Defaults to `True`.
        - `adjust_prices` (`bool`, optional): If True, applies point-in-time split and dividend adjustments anchored at `as_of_day`.
        - `include_metadata` (`bool`, optional): If True, attaches `'sector'` and `'industry'` columns to the returned long DataFrame. Defaults to instance setting.
        - `exclude_non_trading_hours` (`bool`, optional): If True, restricts bars to regular market session (`09:30` - `16:00`).
        - `set_times` (`list[str]`, optional): Whitelist of daily time slots to retain.
        - `exclude_weekends` (`bool`, optional): If True, excludes weekend dates. Defaults to instance setting.
        - `on_invalid_window` (`'nan'` or `'error'`): Policy when requested window exceeds available history. Defaults to `'nan'`.
        - `return_format` (`str`): Output layout (`'polars'`, `'polars_lazy'`, `'wide'`, `'pandas'`, `'numpy'`, `'xarray'`). Defaults to `'polars'`.

        Returns:
        - `pl.DataFrame` | `pl.LazyFrame` | `pd.DataFrame` | `xr.Dataset` | `np.ndarray`: The extracted data pane in the requested format.

        ### Examples
        ```python
        # Extract 10-day 5m Polars DataFrame with sector & industry
        pane = dw.get_pane(window_length="10d", as_of_day="2026-08-15", frequency="5m", include_metadata=True)

        # Extract 2D Wide return matrix for daily close prices
        price_matrix = dw.get_pane(window_length="30d", as_of_day="2026-08-15", frequency="1d", var="quote.closePrice", return_format="wide")
        ```
        """
        target_cadence = frequency or cadence or ("1d" if var in self.fvars else self.frequency)
        use_trading_hours = self.exclude_non_trading_hours if exclude_non_trading_hours is None else exclude_non_trading_hours
        use_exclude_weekends = self.exclude_weekends if exclude_weekends is None else exclude_weekends
        use_adjust = self.adjust_prices if adjust_prices is None else adjust_prices
        use_meta = self.include_metadata if include_metadata is None else include_metadata

        # Symbols resolution
        requested_syms = [idents] if isinstance(idents, str) else (idents or self.available_symbols)
        target_syms = [s.upper() for s in requested_syms if s.upper() in self.available_symbols]
        if not target_syms:
            raise KeyError(f"None of the requested symbols {requested_syms} exist in the mounted DataWindow.")

        # Pool of available days
        if not use_exclude_weekends:
            days_pool = sorted([str(d) for d in self._ds.day.values])
        else:
            days_pool = [d for d in self.available_days if datetime.strptime(d, "%Y-%m-%d").weekday() < 5]

        # Parse window spec
        win_unit, win_count = self._parse_window_length(window_length, target_cadence)

        # Resolve days window
        if as_of_day is not None:
            matching_days = [d for d in days_pool if d <= as_of_day]
            if not matching_days:
                raise ValueError(f"No valid trading days prior to as_of_day={as_of_day}.")

            if win_unit == "days":
                if len(matching_days) < win_count:
                    if on_invalid_window == "error":
                        raise ValueError(f"Insufficient history for as_of_day={as_of_day}. Requested {win_count} days, available {len(matching_days)}.")
                    selected_days = matching_days
                else:
                    selected_days = matching_days[-win_count:]
            else:
                bars_per_day = 78 if use_trading_hours else 288
                needed_days = max(1, (win_count // bars_per_day) + 3)
                if len(matching_days) * bars_per_day < win_count and on_invalid_window == "error":
                    raise ValueError(f"Insufficient history for as_of_day={as_of_day}. Requested {win_count} bars, available ~{len(matching_days)*bars_per_day}.")
                selected_days = matching_days[-needed_days:] if len(matching_days) >= needed_days else matching_days

        elif start_day is not None:
            matching_days = [d for d in days_pool if d >= start_day]
            if not matching_days:
                raise ValueError(f"No valid trading days after start_day={start_day}.")
            if win_unit == "days":
                if len(matching_days) < win_count:
                    if on_invalid_window == "error":
                        raise ValueError(f"Insufficient future data for start_day={start_day}. Requested {win_count} days, available {len(matching_days)}.")
                    selected_days = matching_days
                else:
                    selected_days = matching_days[:win_count]
            else:
                bars_per_day = 78 if use_trading_hours else 288
                needed_days = max(1, (win_count // bars_per_day) + 3)
                if len(matching_days) * bars_per_day < win_count and on_invalid_window == "error":
                    raise ValueError(f"Insufficient future data for start_day={start_day}. Requested {win_count} bars, available ~{len(matching_days)*bars_per_day}.")
                selected_days = matching_days[:needed_days]
        else:
            selected_days = days_pool[-win_count:] if len(days_pool) >= win_count else days_pool

        # Slicing for Daily Cadence
        if target_cadence in ("1d", "day", "daily"):
            return self._extract_daily_pane(
                selected_days=selected_days,
                target_syms=target_syms,
                var=var or vars,
                adjust_prices=use_adjust,
                include_metadata=use_meta,
                return_format=return_format,
            )

        # Slicing for Intraday Cadences
        return self._extract_intraday_pane(
            selected_days=selected_days,
            target_syms=target_syms,
            cadence=target_cadence,
            as_of_time=as_of_time,
            include_as_of_bar=include_as_of_bar,
            use_trading_hours=use_trading_hours,
            set_times=set_times or self.set_times,
            win_unit=win_unit,
            win_count=win_count,
            var=var or vars,
            adjust_prices=use_adjust,
            include_metadata=use_meta,
            return_format=return_format,
        )

    def _extract_daily_pane(
        self,
        selected_days: List[str],
        target_syms: List[str],
        var: Optional[Union[str, List[str]]],
        adjust_prices: bool,
        include_metadata: bool,
        return_format: str,
    ) -> Any:
        """Direct store-routed daily fundamental/price pane extraction."""
        if return_format in ("xarray", "numpy", "tensor") or not self._stores:
            sub_da = self._ds['1d'].sel(day=selected_days, ident=target_syms)
            if return_format == "xarray":
                return sub_da
            return sub_da.values

        store_to_days: Dict[int, List[str]] = {}
        for d in selected_days:
            if d in self._day_to_store_idx:
                s_idx = self._day_to_store_idx[d]
                if s_idx not in store_to_days:
                    store_to_days[s_idx] = []
                store_to_days[s_idx].append(d)

        is_full_universe = (len(target_syms) == len(self.available_symbols))
        target_var = (var if isinstance(var, str) else (var[0] if var else None)) or (self.fvars[0] if self.fvars else 'quote.closePrice')

        if return_format in ("wide", "matrix"):
            wide_frames = []
            for s_idx, s_days in store_to_days.items():
                st = self._stores[s_idx]
                if '1d' not in st or target_var not in st.fVar.values:
                    continue
                if is_full_universe:
                    st_syms = self._store_ident_lists[s_idx]
                    vals_2d = st['1d'].sel(day=s_days, fVar=target_var).values.copy()
                else:
                    st_syms = [s for s in target_syms if s in self._store_ident_sets[s_idx]]
                    vals_2d = st['1d'].sel(day=s_days, ident=st_syms, fVar=target_var).values.copy()

                # Vectorized in-place adjustments
                if adjust_prices and target_var in self.PRICE_FIELDS and self._adj_factors:
                    for pos, sym in enumerate(st_syms):
                        if sym in self._adj_factors:
                            f_dict = self._adj_factors[sym]
                            for d_i, d in enumerate(s_days):
                                f_val = f_dict.get(d, 1.0)
                                if f_val != 1.0:
                                    vals_2d[d_i, pos] *= f_val

                df_w = pl.DataFrame(vals_2d, schema=st_syms)
                df_w = df_w.insert_column(0, pl.Series("day", s_days))
                wide_frames.append(df_w)

            if len(wide_frames) == 1:
                return wide_frames[0]
            elif len(wide_frames) > 1:
                return pl.concat(wide_frames, how="diagonal")
            return pl.DataFrame()

        long_frames = []
        for s_idx, s_days in store_to_days.items():
            st = self._stores[s_idx]
            if '1d' not in st:
                continue
            if is_full_universe:
                st_syms = self._store_ident_lists[s_idx]
                sub_da = st['1d'].sel(day=s_days)
            else:
                st_syms = [s for s in target_syms if s in self._store_ident_sets[s_idx]]
                sub_da = st['1d'].sel(day=s_days, ident=st_syms)

            vals = sub_da.values.copy()
            D, S, F = vals.shape
            fvar_names = [str(f) for f in sub_da.fVar.values]

            # Vectorized In-Place Adjustments on vals matrix (D, S, F)
            price_fvar_idx = [i for i, f in enumerate(fvar_names) if f in self.PRICE_FIELDS]
            if adjust_prices and price_fvar_idx and self._adj_factors:
                for s_i, sym in enumerate(st_syms):
                    if sym in self._adj_factors:
                        f_dict = self._adj_factors[sym]
                        for d_i, d in enumerate(s_days):
                            f_val = f_dict.get(d, 1.0)
                            if f_val != 1.0:
                                vals[d_i, s_i, price_fvar_idx] *= f_val

            day_idx = np.repeat(np.arange(D, dtype=np.int32), S)
            sym_idx = np.tile(np.arange(S, dtype=np.int32), D)

            cols = {
                "day": pl.Series("day", s_days).gather(day_idx),
                "ident": pl.Series("ident", st_syms).gather(sym_idx),
            }
            flat_vals = vals.reshape(D * S, F)
            for i, col_name in enumerate(fvar_names):
                cols[col_name] = flat_vals[:, i]

            long_frames.append(pl.DataFrame(cols))

        if len(long_frames) == 1:
            df_res = long_frames[0]
        elif len(long_frames) > 1:
            df_res = pl.concat(long_frames, how="diagonal")
        else:
            df_res = pl.DataFrame()

        # Attach sector and industry metadata if requested
        if include_metadata and not df_res.is_empty():
            df_long = self._get_u00_long_df()
            if df_long is not None and "name" in df_long.columns:
                meta_cols = ["name"]
                if "sector" in df_long.columns:
                    meta_cols.append("sector")
                if "industry" in df_long.columns:
                    meta_cols.append("industry")
                sub_meta = df_long.select(meta_cols).rename({"name": "ident"})
                df_res = df_res.join(sub_meta, on="ident", how="left")

        if return_format in ("polars_lazy", "lazy"):
            return df_res.lazy()
        elif return_format == "pandas":
            return df_res.to_pandas()
        return df_res

    def _extract_intraday_pane(
        self,
        selected_days: List[str],
        target_syms: List[str],
        cadence: str,
        as_of_time: Optional[str],
        include_as_of_bar: bool,
        use_trading_hours: bool,
        set_times: Optional[List[str]],
        win_unit: str,
        win_count: int,
        var: Optional[Union[str, List[str]]],
        adjust_prices: bool,
        include_metadata: bool,
        return_format: str,
    ) -> Any:
        """Direct store-routed intraday quote pane extraction with ragged session gating."""
        if return_format in ("xarray", "numpy", "tensor") or not self._stores:
            raw_times = [str(t) for t in self._ds['5m'].time.values]
            valid_times = self._resolve_cadence_times(
                raw_times,
                cadence=cadence,
                exclude_non_trading_hours=use_trading_hours,
                set_times=set_times,
                as_of_time=as_of_time
            )
            sub_da = self._ds['5m'].sel(day=selected_days, time=valid_times, ident=target_syms)
            if return_format == "xarray":
                return sub_da
            return sub_da.values

        store_to_days: Dict[int, List[str]] = {}
        for d in selected_days:
            if d in self._day_to_store_idx:
                s_idx = self._day_to_store_idx[d]
                if s_idx not in store_to_days:
                    store_to_days[s_idx] = []
                store_to_days[s_idx].append(d)

        is_full_universe = (len(target_syms) == len(self.available_symbols))
        target_var = (var if isinstance(var, str) else (var[0] if var else None)) or (self.qvars[0] if self.qvars else 'quote.mark')

        long_frames_5m = []
        wide_frames_5m = []
        anchor_day = selected_days[-1]

        for s_idx, s_days in store_to_days.items():
            st = self._stores[s_idx]
            if '5m' not in st:
                continue

            for d in s_days:
                is_anchor = (d == anchor_day)
                cur_cutoff = as_of_time if is_anchor else None

                raw_times = [str(t) for t in st['5m'].time.values]
                valid_times = self._resolve_cadence_times(
                    raw_times,
                    cadence=cadence,
                    exclude_non_trading_hours=use_trading_hours,
                    set_times=set_times,
                    as_of_time=cur_cutoff
                )
                if not valid_times:
                    continue

                if is_anchor and not include_as_of_bar and valid_times:
                    if as_of_time and valid_times[-1] == as_of_time:
                        valid_times = valid_times[:-1]
                if not valid_times:
                    continue

                if is_full_universe:
                    st_syms = self._store_ident_lists[s_idx]
                    sub_da = st['5m'].sel(day=[d], time=valid_times)
                else:
                    st_syms = [s for s in target_syms if s in self._store_ident_sets[s_idx]]
                    sub_da = st['5m'].sel(day=[d], time=valid_times, ident=st_syms)

                if return_format in ("wide", "matrix"):
                    sub_var = sub_da.sel(qVar=target_var)
                    _, T, S = sub_var.shape
                    vals_2d = sub_var.values.reshape(T, S).copy()

                    # Vectorized In-Place Adjustment on 2D Matrix
                    if adjust_prices and target_var in self.PRICE_FIELDS and self._adj_factors:
                        for s_i, sym in enumerate(st_syms):
                            if sym in self._adj_factors:
                                f_val = self._adj_factors[sym].get(d, 1.0)
                                if f_val != 1.0:
                                    vals_2d[:, s_i] *= f_val

                    timestamps = [f"{d} {t}" for t in valid_times]
                    df_w = pl.DataFrame(vals_2d, schema=st_syms)
                    df_w = df_w.insert_column(0, pl.Series("timestamp", timestamps))
                    wide_frames_5m.append(df_w)
                else:
                    vals_5m = sub_da.values.copy()
                    _, T, S, Q = vals_5m.shape
                    qvar_names = [str(q) for q in sub_da.qVar.values]

                    # Vectorized In-Place Price Adjustments on vals_5m tensor (1, T, S, Q)
                    price_qvar_idx = [i for i, q in enumerate(qvar_names) if q in self.PRICE_FIELDS]
                    if adjust_prices and price_qvar_idx and self._adj_factors:
                        for s_i, sym in enumerate(st_syms):
                            if sym in self._adj_factors:
                                f_val = self._adj_factors[sym].get(d, 1.0)
                                if f_val != 1.0:
                                    vals_5m[:, :, s_i, price_qvar_idx] *= f_val

                    day_idx = np.repeat(np.int32(0), T * S)
                    time_idx = np.tile(np.repeat(np.arange(T, dtype=np.int16), S), 1)
                    sym_idx = np.tile(np.arange(S, dtype=np.int32), T)

                    cols_5m = {
                        "day": pl.Series("day", [d]).gather(day_idx),
                        "time": pl.Series("time", valid_times).gather(time_idx),
                        "ident": pl.Series("ident", st_syms).gather(sym_idx),
                    }
                    flat_vals = vals_5m.reshape(T * S, Q)
                    for i, col_name in enumerate(qvar_names):
                        cols_5m[col_name] = flat_vals[:, i]

                    long_frames_5m.append(pl.DataFrame(cols_5m))

        if return_format in ("wide", "matrix"):
            if not wide_frames_5m:
                return pl.DataFrame()
            df_wide = pl.concat(wide_frames_5m, how="vertical_relaxed")
            if win_unit == "bars" and len(df_wide) > win_count:
                df_wide = df_wide.tail(win_count)
            return df_wide

        if not long_frames_5m:
            return pl.DataFrame()
        df_res = pl.concat(long_frames_5m, how="vertical_relaxed")

        # Attach sector and industry metadata if requested
        if include_metadata and not df_res.is_empty():
            df_long = self._get_u00_long_df()
            if df_long is not None and "name" in df_long.columns:
                meta_cols = ["name"]
                if "sector" in df_long.columns:
                    meta_cols.append("sector")
                if "industry" in df_long.columns:
                    meta_cols.append("industry")
                sub_meta = df_long.select(meta_cols).rename({"name": "ident"})
                df_res = df_res.join(sub_meta, on="ident", how="left")

        if return_format in ("polars_lazy", "lazy"):
            return df_res.lazy()
        elif return_format == "pandas":
            return df_res.to_pandas()
        return df_res

    def iter_panes(
        self,
        window_length: Union[int, str] = 20,
        step_freq: str = "5m",
        frequency: Optional[str] = None,
        cadence: Optional[str] = None,
        start_day: Optional[str] = None,
        end_day: Optional[str] = None,
        idents: Optional[Union[str, List[str]]] = None,
        vars: Optional[Union[str, List[str]]] = None,
        adjust_prices: Optional[bool] = None,
        include_metadata: Optional[bool] = None,
        return_format: Literal["polars", "wide", "numpy"] = "polars",
    ) -> Generator[Tuple[str, Any], None, None]:
        """
        High-throughput zero-lookahead sliding pane generator for quantitative backtesting.

        Parameters:
        - `window_length` (`int` or `str`): Lookback window depth for each yielded pane (e.g. `20`, `'10d'`, `'500b'`).
        - `step_freq` (`str`): Step size between successive iterations (e.g. `'5m'`, `'15m'`, `'30m'`, `'1h'`, `'1d'`). Defaults to `'5m'`.
        - `frequency` (`str`, optional): Target sampling cadence for each yielded pane. Defaults to `self.frequency`.
        - `cadence` (`str`, optional): Alias for `frequency`.
        - `start_day` (`str`, optional): Simulation start date (`YYYY-MM-DD`).
        - `end_day` (`str`, optional): Simulation end date (`YYYY-MM-DD`).
        - `idents` (`str` or `list[str]`, optional): Target symbol subset. Defaults to all mounted symbols.
        - `vars` (`str` or `list[str]`, optional): Target variables to include in each yielded pane.
        - `adjust_prices` (`bool`, optional): If True, applies point-in-time corporate action factor adjustments.
        - `include_metadata` (`bool`, optional): If True, attaches `'sector'` and `'industry'` columns to yielded DataFrames.
        - `return_format` (`str`): Output format (`'polars'`, `'wide'`, `'numpy'`). Defaults to `'polars'`.

        Yields:
        - `tuple[str, Any]`: Tuple of `(timestamp_str, pane_data)` representing the point-in-time market state at each step.

        ### Examples
        ```python
        # Step through past 5 days at 30-minute intervals
        for timestamp, pane in dw.iter_panes(window_length="5d", step_freq="30m", return_format="wide"):
            # Compute trade signals on pane with zero forward bias
            pass
        ```
        """
        target_syms = idents or self.available_symbols
        target_cadence = frequency or cadence or self.frequency or "5m"
        use_adjust = self.adjust_prices if adjust_prices is None else adjust_prices
        use_meta = self.include_metadata if include_metadata is None else include_metadata

        active_days = [
            d for d in self.available_days
            if (start_day is None or d >= start_day) and (end_day is None or d <= end_day)
        ]
        if not active_days:
            return

        if target_cadence in ("1d", "day", "daily"):
            for d in active_days:
                pane = self.get_pane(
                    window_length=window_length,
                    as_of_day=d,
                    frequency="1d",
                    idents=target_syms,
                    vars=vars,
                    adjust_prices=use_adjust,
                    include_metadata=use_meta,
                    return_format=return_format,
                )
                yield d, pane
        else:
            for d in active_days:
                raw_times = [str(t) for t in self._ds['5m'].time.values] if '5m' in self._ds else []
                day_times = self._resolve_cadence_times(
                    raw_times,
                    cadence=step_freq,
                    exclude_non_trading_hours=self.exclude_non_trading_hours,
                    set_times=self.set_times,
                )
                for t in day_times:
                    pane = self.get_pane(
                        window_length=window_length,
                        as_of_day=d,
                        as_of_time=t,
                        frequency=target_cadence,
                        idents=target_syms,
                        vars=vars,
                        include_as_of_bar=True,
                        adjust_prices=use_adjust,
                        include_metadata=use_meta,
                        return_format=return_format,
                    )
                    yield f"{d} {t}", pane

    def export_all(
        self,
        export_format: Literal["polars", "polars_lazy", "pandas", "xarray", "parquet", "wide"] = "polars",
        destination_path: Optional[Union[str, Path]] = None,
        var: Optional[str] = None,
        include_metadata: Optional[bool] = None,
    ) -> Optional[Union[pl.DataFrame, pl.LazyFrame, pd.DataFrame, xr.Dataset]]:
        """
        Exports the entire mounted dataset across all active days and idents.

        Parameters:
        - `export_format` (`str`): Output format (`'polars'`, `'polars_lazy'`, `'pandas'`, `'xarray'`, `'parquet'`, `'wide'`). Defaults to `'polars'`.
        - `destination_path` (`str` or `Path`, optional): Target filesystem path (e.g. `'cache/panes/export.parquet'`). If provided, writes directly to disk and returns None.
        - `var` (`str`, optional): Specific variable name when exporting wide format.
        - `include_metadata` (`bool`, optional): If True, attaches `'sector'` and `'industry'` columns.

        Returns:
        - `pl.DataFrame` | `pl.LazyFrame` | `pd.DataFrame` | `xr.Dataset` | `None`: Exported dataset or None if written directly to disk.
        """
        if export_format == "xarray":
            return self._ds

        use_meta = self.include_metadata if include_metadata is None else include_metadata

        df_all = self.get_pane(
            window_length=len(self.available_days),
            as_of_day=self.available_days[-1],
            frequency=self.frequency,
            var=var,
            include_metadata=use_meta,
            return_format="polars"
        )

        if destination_path:
            dest = Path(destination_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix == ".parquet":
                df_all.write_parquet(dest, compression="zstd")
            elif dest.suffix in (".ipc", ".arrow", ".feather"):
                df_all.write_ipc(dest)
            elif dest.suffix == ".csv":
                df_all.write_csv(dest)
            return None

        if export_format in ("polars_lazy", "lazy"):
            return df_all.lazy()
        elif export_format == "pandas":
            return df_all.to_pandas()
        return df_all

    def close(self):
        """Closes all underlying Zarr and Xarray dataset handles and frees allocated memory buffers."""
        if hasattr(self, '_ds') and self._ds is not None:
            try:
                self._ds.close()
            except Exception:
                pass
            self._ds = None

        if hasattr(self, '_stores') and self._stores:
            for st in self._stores:
                try:
                    st.close()
                except Exception:
                    pass
            self._stores.clear()

        if hasattr(self, '_adj_factors'):
            self._adj_factors.clear()

        gc.collect()

    def __enter__(self):
        """Enters context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exits context manager and closes open dataset handles."""
        self.close()

    def __del__(self):
        """Destructor fallback ensuring all handles are released."""
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        """Plain-text summary for console/terminal."""
        sym_preview = ", ".join(self.available_symbols[:5])
        if len(self.available_symbols) > 5:
            sym_preview += f", ... ({len(self.available_symbols)} total)"

        day_preview = f"{self.available_days[0]} ... {self.available_days[-1]}" if self.available_days else "None"
        hours_str = "Regular (09:30 - 16:00)" if self.exclude_non_trading_hours else f"Full 24h ({len(self.available_times)} slots)"
        weekends_str = "Included" if self.include_weekends else "Excluded"

        lines = [
            f"<DataWindow [{self.start_day} -> {self.end_day}]>",
            f"  • Days ({len(self.available_days)} active | Weekends {weekends_str}): {day_preview}",
            f"  • Universe ({len(self.available_symbols)} idents | Type: {self.asset_type.upper()}): [{sym_preview}]",
            f"  • Cadence: {self.frequency} | Hours: {hours_str}",
        ]
        if '5m' in self._ds:
            lines.append(f"  • 5m Quotes: shape={self._ds['5m'].shape} | qVars={len(self.qvars)} {self.qvars[:4]}")
        if '1d' in self._ds:
            lines.append(f"  • 1d Fundamentals: shape={self._ds['1d'].shape} | fVars={len(self.fvars)} {self.fvars[:4]}")

        adj = "Enabled" if self.adjust_prices else "Disabled"
        meta = "Attached" if self.include_metadata else "None"
        mode = "In-Memory Preloaded" if self.preload_into_memory else "Lazy (Chunked Zarr Disk Mount)"
        lines.append(f"  • Storage: {mode} | Adjustments: {adj} | Sector/Industry Meta: {meta}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Rich HTML card styled with the Gills Quant interface aesthetic."""
        n_days = len(self.available_days)
        n_syms = len(self.available_symbols)
        day_range = f"{self.available_days[0]} &rarr; {self.available_days[-1]}" if self.available_days else "None"

        sym_preview = ", ".join(self.available_symbols[:6])
        if n_syms > 6:
            sym_preview += f", +{n_syms - 6} more"

        s_5m_str = str(self._ds['5m'].shape) if '5m' in self._ds else "None"
        s_1d_str = str(self._ds['1d'].shape) if '1d' in self._ds else "None"
        mode_tag = "PRELOADED" if self.preload_into_memory else "LAZY ZARR"
        adj_tag = "ON" if self.adjust_prices else "OFF"
        meta_tag = "YES" if self.include_metadata else "NO"
        hours_tag = "REGULAR (09:30-16:00)" if self.exclude_non_trading_hours else f"24H ({len(self.available_times)} SLOTS)"
        weekends_tag = "INCLUDED" if self.include_weekends else "EXCLUDED"

        html = f"""
        <div style="font-family: 'Archivo', system-ui, -apple-system, sans-serif; background: #12243d; border: 1px solid #1e293b; border-top: 3px solid #2f5fa6; border-radius: 0; box-shadow: 0 4px 12px rgba(0,0,0,0.25); max-width: 640px; margin: 12px 0; color: #94a3b8; font-size: 13px; line-height: 1.5;">
            <div style="display: flex; justify-content: space-between; align-items: baseline; padding: 0.75rem 1rem; border-bottom: 1px solid rgba(255,255,255,0.08);">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-weight: 700; font-size: 0.85rem; letter-spacing: 0.1em; text-transform: uppercase; color: #f8fafc;">DATAWINDOW <em style="font-style: normal; color: #c9a227;">DW</em></span>
                    <span style="font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase; color: #94a3b8; background: rgba(255,255,255,0.05); padding: 2px 6px; border: 1px solid rgba(255,255,255,0.08);">{mode_tag}</span>
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #cbd5e1;">{self.start_day} &rarr; {self.end_day}</div>
            </div>

            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px; background: rgba(255,255,255,0.08); border-bottom: 1px solid rgba(255,255,255,0.08);">
                <div style="background: #12243d; padding: 0.6rem 0.8rem;">
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8;">Trading Days</div>
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.25rem; font-weight: 700; color: #f8fafc;">{n_days}</div>
                </div>
                <div style="background: #12243d; padding: 0.6rem 0.8rem;">
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8;">Universe</div>
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.25rem; font-weight: 700; color: #f8fafc;">{n_syms} <span style="font-size: 0.75rem; font-weight: 400; color: #94a3b8;">({self.asset_type.upper()})</span></div>
                </div>
                <div style="background: #12243d; padding: 0.6rem 0.8rem;">
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8;">Cadence</div>
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.25rem; font-weight: 700; color: #38bdf8;">{self.frequency}</div>
                </div>
                <div style="background: #12243d; padding: 0.6rem 0.8rem;">
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8;">Adjustments</div>
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.25rem; font-weight: 700; color: {'#10b981' if self.adjust_prices else '#94a3b8'};">{adj_tag}</div>
                </div>
            </div>

            <div style="padding: 0.75rem 1rem; display: flex; flex-direction: column; gap: 0.4rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">Hours &amp; Weekends</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #f8fafc; font-size: 0.8rem;">{hours_tag} | WKND: {weekends_tag}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">Sector &amp; Industry Meta</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #38bdf8; font-size: 0.8rem;">{meta_tag}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">5m Array Shape</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #38bdf8; font-weight: 600; font-size: 0.8rem;">{s_5m_str}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">1d Array Shape</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #38bdf8; font-weight: 600; font-size: 0.8rem;">{s_1d_str}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">Active Range</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #f8fafc; font-size: 0.8rem;">{day_range}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px dashed rgba(255,255,255,0.08); padding-bottom: 0.3rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">Universe Preview</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #f8fafc; font-size: 0.8rem;">{sym_preview}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; padding-top: 0.1rem;">
                    <span style="color: #cbd5e1; font-size: 0.8rem;">Quote &amp; Fund Vars</span>
                    <span style="font-family: 'IBM Plex Mono', monospace; color: #94a3b8; font-size: 0.75rem;">{len(self.qvars)} qVars | {len(self.fvars)} fVars</span>
                </div>
            </div>

            <div style="background: rgba(0,0,0,0.2); border-top: 1px solid rgba(255,255,255,0.08); padding: 0.5rem 1rem; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #94a3b8; display: flex; justify-content: space-between;">
                <span>pane = win.get_pane(30, frequency="{self.frequency}")</span>
                <span style="color: #64748b;">polars / wide / pandas / numpy</span>
            </div>
        </div>
        """
        return html


# Short alias
DW = DataWindow
