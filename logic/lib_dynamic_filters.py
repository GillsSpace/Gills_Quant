"""
Gills Quant Engine (@ Gill-01) - Dynamic Universe Filter & Selection DSL
File: logic/lib_dynamic_filters.py

Provides the Fluent Builder API (DynamicFilter / DF, F / FieldExpr), Rule AST, and
vectorized UniverseMask compilation engine for zero-lookahead, point-in-time
universe screening across daily and intraday market resolutions.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union
import numpy as np
import polars as pl
import xarray as xr


class FieldExpr:
    """
    Represents a variable or mathematical expression on a variable for universe filtering.
    
    Supports arithmetic expressions, temporal lag specifications, rolling transforms,
    and comparison operators that produce atomic Rule nodes.

    ### Examples
    ```python
    from logic.lib_dynamic_filters import F

    # 1. Simple price and volume expressions
    close_rule = F('quote.closePrice') >= 5.0
    vol_rule = F('fundamental.avg10DaysVolume') >= 500_000

    # 2. Arithmetic expressions (e.g. bid-ask spread or dollar volume)
    spread_rule = (F('quote.askPrice') - F('quote.bidPrice')) <= 0.08
    dollar_vol = F('quote.closePrice') * F('fundamental.avg10DaysVolume')

    # 3. Rolling transforms (5-day return and 20-day moving average)
    mom_rule = F('quote.closePrice').pct_change(window=5) >= 0.02
    sma_rule = F('quote.closePrice') >= F('quote.closePrice').rolling_mean(window=20)

    # 4. Range membership
    pe_range = F('fundamental.peRatio').is_between(5.0, 30.0)
    ```
    """

    def __init__(
        self,
        name: str,
        lag: Optional[str] = None,
        transform: Optional[str] = None,
        window: int = 1,
    ):
        """
        Initializes a field expression.

        Parameters:
        - `name` (`str`): Target coordinate variable name (e.g. `'quote.closePrice'`, `'fundamental.avg10DaysVolume'`)
          or arithmetic expression string.
        - `lag` (`str`, optional): Temporal lag resolution (e.g. `'0d'`, `'1d'`, `'5m'`, `'15m'`). If `None`, inherits
          the default lag from the active builder mode (`daily` vs `intraday`).
        - `transform` (`str`, optional): Rolling transform operator (`'pct_change'` or `'rolling_mean'`).
        - `window` (`int`): Period lookback count for the rolling transform (e.g. `5` for 5-period return). Defaults to `1`.
        """
        self.name = name
        self.lag = lag
        self.transform = transform
        self.window = window

    def __ge__(self, val: Union[float, int]) -> Rule:
        """Constructs a greater-than-or-equal-to Rule (>= val)."""
        return Rule(self, ">=", float(val))

    def __le__(self, val: Union[float, int]) -> Rule:
        """Constructs a less-than-or-equal-to Rule (<= val)."""
        return Rule(self, "<=", float(val))

    def __gt__(self, val: Union[float, int]) -> Rule:
        """Constructs a strictly-greater-than Rule (> val)."""
        return Rule(self, ">", float(val))

    def __lt__(self, val: Union[float, int]) -> Rule:
        """Constructs a strictly-less-than Rule (< val)."""
        return Rule(self, "<", float(val))

    def __eq__(self, val: Any) -> Rule:
        """Constructs an equality Rule (== val)."""
        return Rule(self, "==", val)

    def __sub__(self, other: Union[FieldExpr, str, float, int]) -> FieldExpr:
        """Constructs a difference expression (e.g. `F('quote.askPrice') - F('quote.bidPrice')`)."""
        other_name = other.name if isinstance(other, FieldExpr) else str(other)
        return FieldExpr(f"{self.name} - {other_name}", lag=self.lag, transform=self.transform, window=self.window)

    def __add__(self, other: Union[FieldExpr, str, float, int]) -> FieldExpr:
        """Constructs an addition expression."""
        other_name = other.name if isinstance(other, FieldExpr) else str(other)
        return FieldExpr(f"{self.name} + {other_name}", lag=self.lag, transform=self.transform, window=self.window)

    def __mul__(self, other: Union[FieldExpr, str, float, int]) -> FieldExpr:
        """Constructs a multiplication expression (e.g. `F('quote.closePrice') * F('fundamental.avg10DaysVolume')`)."""
        other_name = other.name if isinstance(other, FieldExpr) else str(other)
        return FieldExpr(f"{self.name} * {other_name}", lag=self.lag, transform=self.transform, window=self.window)

    def is_between(self, low: float, high: float) -> Rule:
        """
        Constructs a range bounded Rule evaluating whether values fall within `[low, high]` inclusive.

        Parameters:
        - `low` (`float`): Minimum inclusive threshold.
        - `high` (`float`): Maximum inclusive threshold.

        Returns:
        - `Rule`: Rule instance representing range membership.
        """
        return Rule(self, "between", (float(low), float(high)))

    def pct_change(self, window: int = 1) -> FieldExpr:
        """
        Applies percentage change calculation over N periods: `(X[t] - X[t-N]) / X[t-N]`.

        Parameters:
        - `window` (`int`): Number of historical periods over which to compute percentage change. Defaults to `1`.

        Returns:
        - `FieldExpr`: New `FieldExpr` configured with percentage change metadata.
        """
        return FieldExpr(self.name, lag=self.lag, transform="pct_change", window=window)

    def rolling_mean(self, window: int = 5) -> FieldExpr:
        """
        Applies rolling moving average calculation over N periods: `mean(X[t-N+1 : t+1])`.

        Parameters:
        - `window` (`int`): Number of historical periods for the rolling average. Defaults to `5`.

        Returns:
        - `FieldExpr`: New `FieldExpr` configured with rolling mean metadata.
        """
        return FieldExpr(self.name, lag=self.lag, transform="rolling_mean", window=window)

    def __repr__(self) -> str:
        s = self.name
        if self.transform:
            s += f".{self.transform}({self.window})"
        if self.lag:
            s += f"[lag={self.lag}]"
        return f"F({s})"


# Convenient short alias
F = FieldExpr


class Rule:
    """
    Represents an atomic conditional rule compiled into vectorized boolean universe masks.
    """

    def __init__(self, field: FieldExpr, op: str, val: Any):
        """
        Initializes an atomic conditional rule.

        Parameters:
        - `field` (`FieldExpr`): The underlying FieldExpr containing variable name, lag, and transforms.
        - `op` (`str`): Comparison operator (`'>='`, `'<='`, `'>'`, `'<'`, `'=='`, `'between'`).
        - `val` (`Any`): Numeric threshold, range tuple, or categorical value.
        """
        self.field = field
        self.op = op
        self.val = val

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the rule to a JSON-compatible dictionary AST schema.

        Returns:
        - `dict`: Dictionary containing `'var'`, `'lag'`, `'transform'`, `'window'`, `'op'`, and `'val'`.
        """
        return {
            "var": self.field.name,
            "lag": self.field.lag or "0d",
            "transform": self.field.transform,
            "window": self.field.window,
            "op": self.op,
            "val": self.val,
        }

    def __repr__(self) -> str:
        return f"Rule({self.field} {self.op} {self.val})"


class UniverseMask:
    """
    High-performance boolean universe mask container.
    
    Stores pre-computed 2D `(Days x Symbols)` or 3D `(Days x Times x Symbols)` boolean arrays
    for sub-microsecond $O(1)$ active universe slicing during quantitative backtesting.

    ### Examples
    ```python
    # 1. Query active symbols on a specific trading day
    active_tickers = mask.get_active_symbols("2026-08-15")

    # 2. Get 1D boolean array aligned with symbols
    bool_arr = mask.get_symbol_mask("2026-08-15")

    # 3. Check membership via set
    ident_set = mask.get_active_ident_set("2026-08-15")
    if "AAPL" in ident_set:
        pass
    ```
    """

    def __init__(
        self,
        days: Sequence[str],
        symbols: Sequence[str],
        mask: np.ndarray,
        times: Optional[Sequence[str]] = None,
    ):
        """
        Initializes a UniverseMask.

        Parameters:
        - `days` (`Sequence[str]`): Chronological list of date strings (`YYYY-MM-DD`) aligned along axis 0.
        - `symbols` (`Sequence[str]`): List of ticker symbol strings aligned along the symbols axis.
        - `mask` (`np.ndarray`): 2D `(Days x Symbols)` or 3D `(Days x Times x Symbols)` boolean NumPy array.
        - `times` (`Sequence[str]`, optional): List of intraday time slot strings (`HH:MM`) aligned along axis 1 for 3D masks.
        """
        self.days = list(days)
        self.symbols = np.array(symbols, dtype=object)
        self.times = list(times) if times else None
        self.mask = np.asarray(mask, dtype=bool)
        self._day_to_idx = {d: i for i, d in enumerate(self.days)}
        self._time_to_idx = {t: i for i, t in enumerate(self.times)} if self.times else {}

    def get_active_symbols(self, day: str, time: Optional[str] = None) -> List[str]:
        """
        Retrieves the list of active ticker symbols matching all filter criteria on a specific day/time.

        Parameters:
        - `day` (`str`): Target date string (`YYYY-MM-DD`).
        - `time` (`str`, optional): Intraday time slot string (`HH:MM`). If omitted on 3D masks, returns symbols active at any time during the day.

        Returns:
        - `list[str]`: List of uppercase ticker symbol strings meeting the criteria.
        """
        if day not in self._day_to_idx:
            return []
        d_idx = self._day_to_idx[day]
        if self.mask.ndim == 2:
            active_bool = self.mask[d_idx, :]
        elif time is not None and time in self._time_to_idx:
            t_idx = self._time_to_idx[time]
            active_bool = self.mask[d_idx, t_idx, :]
        else:
            active_bool = np.any(self.mask[d_idx, :, :], axis=0)
        return self.symbols[active_bool].tolist()

    def get_symbol_mask(self, day: str, time: Optional[str] = None) -> np.ndarray:
        """
        Retrieves a 1D boolean mask array aligned with `self.symbols` indicating inclusion.

        Parameters:
        - `day` (`str`): Target date string (`YYYY-MM-DD`).
        - `time` (`str`, optional): Intraday time slot string (`HH:MM`). If omitted on 3D masks, returns mask of symbols active at any time during the day.

        Returns:
        - `np.ndarray`: 1D boolean NumPy array of shape `(N_symbols,)`.
        """
        if day not in self._day_to_idx:
            return np.zeros(len(self.symbols), dtype=bool)
        d_idx = self._day_to_idx[day]
        if self.mask.ndim == 2:
            return self.mask[d_idx, :]
        elif time is not None and time in self._time_to_idx:
            t_idx = self._time_to_idx[time]
            return self.mask[d_idx, t_idx, :]
        else:
            return np.any(self.mask[d_idx, :, :], axis=0)

    def get_active_ident_set(self, day: str, time: Optional[str] = None) -> Set[str]:
        """
        Retrieves active symbols as a Python set for fast $O(1)$ membership testing.

        Parameters:
        - `day` (`str`): Target date string (`YYYY-MM-DD`).
        - `time` (`str`, optional): Intraday time slot string (`HH:MM`).

        Returns:
        - `set[str]`: Python set of active ticker symbol strings.
        """
        return set(self.get_active_symbols(day, time))

    def __repr__(self) -> str:
        shape_str = f"shape={self.mask.shape}"
        active_pct = (np.count_nonzero(self.mask) / self.mask.size * 100.0) if self.mask.size > 0 else 0.0
        return f"<UniverseMask {shape_str} | Active Universe Avg: {active_pct:.1f}%>"


class DynamicFilter:
    """
    Fluent Builder and Rule Compiler for Dynamic Universe Selection.
    
    Allows defining point-in-time daily and intraday rules, top-N cross-sectional filters,
    and custom filtering lambdas with automatic vectorized SIMD mask compilation.

    ### Examples
    ```python
    from logic.lib_dynamic_filters import DynamicFilter as DF, F
    from logic.DataWindow import DataWindow

    # 1. Build a multi-tier dynamic filter
    filt = (
        DF.daily()
        .where(F('quote.closePrice') >= 5.0)
        .where(F('fundamental.avg10DaysVolume') >= 500_000)
        .where(F('fundamental.peRatio').is_between(5.0, 35.0))
        .top_n(by=F('quote.closePrice') * F('fundamental.avg10DaysVolume'), n=50)
        .intraday(lag='5m')
        .where(F('quote.askPrice') - F('quote.bidPrice') <= 0.08)
    )

    # 2. Mount with DataWindow
    with DataWindow(dynamic_filters=filt) as dw:
        mask = dw.compute_universe_mask()
        active_today = mask.get_active_symbols("2026-08-15")
    ```
    """

    def __init__(self):
        """Initializes an empty DynamicFilter builder with default daily mode."""
        self.daily_rules: List[Rule] = []
        self.intraday_rules: List[Rule] = []
        self.intraday_lag: str = "5m"
        self._current_mode: Literal["daily", "intraday"] = "daily"
        self.top_n_rule: Optional[Dict[str, Any]] = None
        self.custom_callables: List[Callable] = []

    @classmethod
    def daily(cls) -> DynamicFilter:
        """
        Entry point for building daily-level dynamic filter rules.

        Returns:
        - `DynamicFilter`: A new DynamicFilter builder instance configured in daily mode.
        """
        inst = cls()
        inst._current_mode = "daily"
        return inst

    def intraday(self, lag: str = "5m") -> DynamicFilter:
        """
        Switches builder mode to intraday rules and sets the default intraday lag resolution.

        Parameters:
        - `lag` (`str`): Intraday bar lag resolution (e.g. `'5m'`, `'15m'`, `'30m'`). Defaults to `'5m'`.

        Returns:
        - `DynamicFilter`: The DynamicFilter builder instance (fluent chaining).
        """
        self._current_mode = "intraday"
        self.intraday_lag = lag
        return self

    def where(self, rule: Rule) -> DynamicFilter:
        """
        Appends a conditional filtering rule to the active builder mode.

        Parameters:
        - `rule` (`Rule`): Rule node constructed via FieldExpr comparisons (e.g. `F('closePrice') >= 5.0`).

        Returns:
        - `DynamicFilter`: The DynamicFilter builder instance (fluent chaining).
        """
        if self._current_mode == "intraday":
            if rule.field.lag is None:
                rule.field.lag = self.intraday_lag
            self.intraday_rules.append(rule)
        else:
            if rule.field.lag is None:
                rule.field.lag = "0d"
            if rule.field.lag in ("5m", "10m", "15m", "30m", "1h", "4h"):
                self.intraday_rules.append(rule)
            else:
                self.daily_rules.append(rule)
        return self

    def top_n(self, by: Union[FieldExpr, str], n: int) -> DynamicFilter:
        """
        Restricts the filtered universe to the top N symbols ranked cross-sectionally by a metric.

        Parameters:
        - `by` (`FieldExpr` or `str`): The ranking metric (e.g. `'dollar_volume'`,
          `F('quote.closePrice') * F('fundamental.avg10DaysVolume')`).
        - `n` (`int`): Number of top symbols to retain on each date.

        Returns:
        - `DynamicFilter`: The DynamicFilter builder instance (fluent chaining).
        """
        by_name = by.name if isinstance(by, FieldExpr) else str(by)
        by_lag = (by.lag or "0d") if isinstance(by, FieldExpr) else "0d"
        self.top_n_rule = {"by": by_name, "n": int(n), "lag": by_lag}
        return self

    def custom(self, fn: Callable) -> DynamicFilter:
        """
        Appends a custom user-defined filter callable.

        Parameters:
        - `fn` (`Callable`): Function receiving historical data slices and returning active symbol lists.

        Returns:
        - `DynamicFilter`: The DynamicFilter builder instance (fluent chaining).
        """
        self.custom_callables.append(fn)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes all configured rules and ranking parameters to a dictionary AST schema.

        Returns:
        - `dict`: Dictionary containing `'daily'`, `'intraday'`, `'top_n'`, and `'intraday_lag'`.
        """
        return {
            "daily": [r.to_dict() for r in self.daily_rules],
            "intraday": [r.to_dict() for r in self.intraday_rules],
            "top_n": self.top_n_rule,
            "intraday_lag": self.intraday_lag,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> DynamicFilter:
        """
        Reconstructs a DynamicFilter builder from a serialized dictionary AST.

        Parameters:
        - `d` (`dict`): Dictionary matching the schema exported by `.to_dict()`.

        Returns:
        - `DynamicFilter`: Reconstructed DynamicFilter instance.
        """
        df = cls()
        for r in d.get("daily", []):
            field = FieldExpr(
                r["var"],
                lag=r.get("lag", "0d"),
                transform=r.get("transform"),
                window=r.get("window", 1),
            )
            df.daily_rules.append(Rule(field, r["op"], r["val"]))
        for r in d.get("intraday", []):
            field = FieldExpr(
                r["var"],
                lag=r.get("lag", "5m"),
                transform=r.get("transform"),
                window=r.get("window", 1),
            )
            df.intraday_rules.append(Rule(field, r["op"], r["val"]))
        df.top_n_rule = d.get("top_n")
        df.intraday_lag = d.get("intraday_lag", "5m")
        return df

    def compile(self, data_window: Any) -> UniverseMask:
        """
        Compiles the filter rules into a vectorized UniverseMask against a mounted DataWindow.

        Parameters:
        - `data_window` (`DataWindow`): Target DataWindow providing coordinates and underlying Zarr datasets.

        Returns:
        - `UniverseMask`: Pre-computed UniverseMask containing 2D or 3D boolean arrays.
        """
        return compile_dynamic_filter(self, data_window)


# Convenient short alias
DF = DynamicFilter


def compile_dynamic_filter(filt: Union[DynamicFilter, Dict[str, Any]], dw: Any) -> UniverseMask:
    """
    Compiles a DynamicFilter or dictionary AST into a vectorized 2D or 3D boolean UniverseMask.
    
    Applies SIMD tensor evaluations, handles percentage change and moving average transforms,
    enforces temporal lag shifts (e.g. `lag='1d'` or pre-04:00 AM fundamental lookups), and evaluates
    cross-sectional top-N rankings.

    Parameters:
    - `filt` (`DynamicFilter` or `dict`): DynamicFilter instance or JSON-compatible dictionary AST.
    - `dw` (`DataWindow`): Target DataWindow instance.

    Returns:
    - `UniverseMask`: Vectorized boolean UniverseMask container.
    """
    if isinstance(filt, dict):
        filt = DynamicFilter.from_dict(filt)

    ds = dw._ds
    days = dw.available_days
    symbols = dw.available_symbols
    n_days = len(days)
    n_syms = len(symbols)

    if n_days == 0 or n_syms == 0:
        return UniverseMask(days=days, symbols=symbols, mask=np.zeros((n_days, n_syms), dtype=bool))

    daily_mask = np.ones((n_days, n_syms), dtype=bool)

    if '1d' in ds and filt.daily_rules:
        fvar_list = [str(f) for f in ds['1d'].fVar.values]
        fvar_idx = {name: i for i, name in enumerate(fvar_list)}
        
        sub_1d = ds['1d'].sel(day=days, ident=symbols)
        vals_1d = sub_1d.values

        for rule in filt.daily_rules:
            var = rule.field.name
            if var not in fvar_idx:
                continue

            v_i = fvar_idx[var]
            raw_matrix = vals_1d[:, :, v_i].copy()

            if rule.field.transform == "pct_change":
                w = rule.field.window
                calc_matrix = np.full_like(raw_matrix, np.nan)
                calc_matrix[w:, :] = (raw_matrix[w:, :] - raw_matrix[:-w, :]) / np.where(raw_matrix[:-w, :] != 0, raw_matrix[:-w, :], np.nan)
            elif rule.field.transform == "rolling_mean":
                w = rule.field.window
                calc_matrix = np.full_like(raw_matrix, np.nan)
                for d_i in range(w - 1, n_days):
                    calc_matrix[d_i, :] = np.nanmean(raw_matrix[d_i - w + 1 : d_i + 1, :], axis=0)
            else:
                calc_matrix = raw_matrix

            if rule.field.lag in ("1d", "1_day", "yesterday") or getattr(dw, "extend_fVar_lookback", False):
                lagged_matrix = np.full_like(calc_matrix, np.nan)
                lagged_matrix[1:, :] = calc_matrix[:-1, :]
            else:
                lagged_matrix = calc_matrix

            if rule.op == ">=":
                rule_mask = (lagged_matrix >= rule.val)
            elif rule.op == "<=":
                rule_mask = (lagged_matrix <= rule.val)
            elif rule.op == ">":
                rule_mask = (lagged_matrix > rule.val)
            elif rule.op == "<":
                rule_mask = (lagged_matrix < rule.val)
            elif rule.op == "==":
                rule_mask = (lagged_matrix == rule.val)
            elif rule.op == "between":
                low, high = rule.val
                rule_mask = (lagged_matrix >= low) & (lagged_matrix <= high)
            else:
                rule_mask = np.ones((n_days, n_syms), dtype=bool)

            rule_mask = np.nan_to_num(rule_mask, nan=False)
            daily_mask &= rule_mask

    if filt.top_n_rule and '1d' in ds:
        n = filt.top_n_rule["n"]
        by_var = filt.top_n_rule["by"]
        
        fvar_list = [str(f) for f in ds['1d'].fVar.values]
        if by_var == "dollar_volume" or ("*" in by_var and "closePrice" in by_var and "avg10DaysVolume" in by_var):
            if 'quote.closePrice' in fvar_list and 'fundamental.avg10DaysVolume' in fvar_list:
                c_arr = ds['1d'].sel(day=days, ident=symbols, fVar='quote.closePrice').values
                v_arr = ds['1d'].sel(day=days, ident=symbols, fVar='fundamental.avg10DaysVolume').values
                metric_matrix = c_arr * v_arr
            else:
                metric_matrix = None
        elif by_var in fvar_list:
            metric_matrix = ds['1d'].sel(day=days, ident=symbols, fVar=by_var).values
        else:
            metric_matrix = None

        if metric_matrix is not None:
            if filt.top_n_rule.get("lag") in ("1d", "1_day") or getattr(dw, "extend_fVar_lookback", False):
                lagged_metric = np.full_like(metric_matrix, np.nan)
                lagged_metric[1:, :] = metric_matrix[:-1, :]
            else:
                lagged_metric = metric_matrix

            for d in range(n_days):
                row = lagged_metric[d, :]
                valid_idx = np.where(daily_mask[d, :] & ~np.isnan(row))[0]
                if len(valid_idx) > n:
                    sorted_valid = valid_idx[np.argsort(-row[valid_idx])]
                    daily_mask[d, :] = False
                    daily_mask[d, sorted_valid[:n]] = True

    if filt.intraday_rules and '5m' in ds:
        times = dw.available_times
        n_times = len(times)
        intraday_mask = np.repeat(daily_mask[:, np.newaxis, :], n_times, axis=1)

        sub_5m = ds['5m'].sel(day=days, time=times, ident=symbols)
        qvar_list = [str(q) for q in sub_5m.qVar.values]
        qvar_idx = {name: i for i, name in enumerate(qvar_list)}
        vals_5m = sub_5m.values

        for rule in filt.intraday_rules:
            expr_name = rule.field.name
            if "-" in expr_name:
                parts = [p.strip() for p in expr_name.split("-")]
                if len(parts) == 2 and parts[0] in qvar_idx and parts[1] in qvar_idx:
                    arr1 = vals_5m[:, :, :, qvar_idx[parts[0]]]
                    arr2 = vals_5m[:, :, :, qvar_idx[parts[1]]]
                    calc_arr = arr1 - arr2
                else:
                    continue
            elif expr_name in qvar_idx:
                calc_arr = vals_5m[:, :, :, qvar_idx[expr_name]]
            else:
                continue

            lagged_arr = np.full_like(calc_arr, np.nan)
            lagged_arr[:, 1:, :] = calc_arr[:, :-1, :]
            lagged_arr[1:, 0, :] = calc_arr[:-1, -1, :]

            if rule.op == "<=":
                i_rule_mask = (lagged_arr <= rule.val)
            elif rule.op == ">=":
                i_rule_mask = (lagged_arr >= rule.val)
            elif rule.op == "<":
                i_rule_mask = (lagged_arr < rule.val)
            elif rule.op == ">":
                i_rule_mask = (lagged_arr > rule.val)
            elif rule.op == "==":
                i_rule_mask = (lagged_arr == rule.val)
            else:
                i_rule_mask = np.ones_like(lagged_arr, dtype=bool)

            i_rule_mask = np.nan_to_num(i_rule_mask, nan=False)
            intraday_mask &= i_rule_mask

        return UniverseMask(days=days, symbols=symbols, mask=intraday_mask, times=times)

    return UniverseMask(days=days, symbols=symbols, mask=daily_mask)
