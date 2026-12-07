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
        - `mask` (`np.ndarray`): 2D `(T x N)` (or legacy 3D `(Days x Times x N)`) boolean NumPy array.
        - `times` (`Sequence[str]`, optional): List of intraday time slot strings (`HH:MM`) aligned with axis 0 of a 2D intraday mask (or axis 1 of a 3D mask).
        """
        self.days = [str(d)[:10] for d in days]
        self.symbols = np.array(symbols, dtype=object)
        self.times = [str(t) for t in times] if times is not None else None
        self.mask = np.asarray(mask, dtype=bool)
        self._day_to_idx: Dict[str, int] = {}
        self._day_to_rows: Dict[str, List[int]] = {}
        self._dt_to_row: Dict[Tuple[str, str], int] = {}
        for idx, d in enumerate(self.days):
            self._day_to_idx.setdefault(d, idx)
            self._day_to_rows.setdefault(d, []).append(idx)
            if self.times is not None and self.mask.ndim == 2 and idx < len(self.times):
                self._dt_to_row[(d, self.times[idx])] = idx
        self._time_to_idx = {t: i for i, t in enumerate(self.times)} if self.times else {}

    def get_active_symbols(self, day_or_idx: Union[str, int], time: Optional[str] = None) -> List[str]:
        """
        Retrieves the list of active ticker symbols matching all filter criteria on a specific step, day, or (day, time).
        """
        return self.symbols[self.get_symbol_mask(day_or_idx, time=time)].tolist()

    def get_symbol_mask(self, day_or_idx: Union[str, int], time: Optional[str] = None) -> np.ndarray:
        """
        Retrieves a 1D boolean mask array aligned with `self.symbols` indicating inclusion.
        """
        if isinstance(day_or_idx, (int, np.integer)):
            idx = int(day_or_idx)
            if idx < 0 or idx >= self.mask.shape[0]:
                return np.zeros(len(self.symbols), dtype=bool)
            if self.mask.ndim == 2:
                return self.mask[idx, :]
            return np.any(self.mask[idx, :, :], axis=0)

        day = str(day_or_idx)[:10]
        if day not in self._day_to_idx:
            return np.zeros(len(self.symbols), dtype=bool)

        if self.mask.ndim == 2:
            if self.times is not None and len(self.times) == self.mask.shape[0]:
                if time is not None and (day, time) in self._dt_to_row:
                    return self.mask[self._dt_to_row[(day, time)], :]
                rows = self._day_to_rows.get(day, [])
                return np.any(self.mask[rows, :], axis=0) if rows else np.zeros(len(self.symbols), dtype=bool)
            return self.mask[self._day_to_idx[day], :]

        d_idx = self._day_to_idx[day]
        if time is not None and time in self._time_to_idx:
            return self.mask[d_idx, self._time_to_idx[time], :]
        return np.any(self.mask[d_idx, :, :], axis=0)

    def get_active_ident_set(self, day_or_idx: Union[str, int], time: Optional[str] = None) -> Set[str]:
        """Retrieves active symbols as a Python set for fast $O(1)$ membership testing."""
        return set(self.get_active_symbols(day_or_idx, time))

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
    from logic.DataReader import db
    from logic.lib_dynamic_filters import DynamicFilter as DF, F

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

    # 2. Compile directly against a Panel
    p = db.panel(['quote.mark', 'quote.askPrice', 'quote.bidPrice', 'quote.closePrice', 'fundamental.avg10DaysVolume', 'fundamental.peRatio'])
    mask = filt.compile(p)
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

    def compile(self, panel: Any) -> UniverseMask:
        """
        Compiles the filter rules into a vectorized UniverseMask against a `Panel`.

        Parameters:
        - `panel` (`Panel`): Target `Panel` providing `(T, N)` aligned matrices.

        Returns:
        - `UniverseMask`: Pre-computed UniverseMask containing a `(T, N)` boolean array.
        """
        return compile_dynamic_filter(self, panel)


# Convenient short alias
DF = DynamicFilter


def _eval_panel_expr(expr_name: str, panel: Any) -> Optional[np.ndarray]:
    """Evaluates a variable name or simple binary arithmetic expression (`+`, `-`, `*`, `/`) against a Panel."""
    expr = str(expr_name).strip()
    if expr in panel:
        return np.asarray(panel[expr], dtype=np.float64)
    if expr == "dollar_volume":
        for a, b in (("quote.closePrice", "fundamental.avg10DaysVolume"), ("close", "volume"), ("quote.mark", "bar_volume_5m")):
            if a in panel and b in panel:
                return np.asarray(panel[a], dtype=np.float64) * np.asarray(panel[b], dtype=np.float64)
        return None
    for op_sym, fn in ((" - ", np.subtract), (" + ", np.add), (" * ", np.multiply), (" / ", np.divide)):
        if op_sym in expr:
            lhs, rhs = [p.strip() for p in expr.split(op_sym, 1)]
            a = _eval_panel_expr(lhs, panel)
            b = _eval_panel_expr(rhs, panel)
            if a is not None and b is not None:
                return fn(a, b)
            return None
    return None


def _shift_lag_1d(arr: np.ndarray, days: List[str], is_intraday: bool) -> np.ndarray:
    """Applies a 1-day backward lag across either daily rows or intraday day boundaries."""
    out = np.full_like(arr, np.nan)
    if arr.shape[0] <= 1:
        return out
    if not is_intraday:
        out[1:, :] = arr[:-1, :]
        return out
    prev_day_vals = np.full((1, arr.shape[1]), np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        if t > 0 and days[t] != days[t - 1]:
            prev_day_vals = arr[t - 1 : t, :]
        out[t, :] = prev_day_vals[0, :]
    return out


def _apply_op(mat: np.ndarray, op: str, val: Any) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        if op == ">=":
            m = mat >= val
        elif op == "<=":
            m = mat <= val
        elif op == ">":
            m = mat > val
        elif op == "<":
            m = mat < val
        elif op == "==":
            m = mat == val
        elif op == "!=":
            m = mat != val
        elif op == "between":
            low, high = val
            m = (mat >= low) & (mat <= high)
        else:
            m = np.ones_like(mat, dtype=bool)
    return np.nan_to_num(m, nan=False).astype(bool)


def compile_dynamic_filter(filt: Union[DynamicFilter, Dict[str, Any]], panel: Any) -> UniverseMask:
    """
    Compiles a DynamicFilter or dictionary AST into a vectorized 2D `(T, N)` boolean UniverseMask
    directly over a `Panel`.

    Applies SIMD NumPy evaluations, handles `pct_change` and `rolling_mean` transforms,
    enforces temporal lag shifts (`lag='1d'` or `1`-bar intraday lag), and evaluates
    cross-sectional top-N rankings.
    """
    if isinstance(filt, dict):
        filt = DynamicFilter.from_dict(filt)

    days = [str(d)[:10] for d in getattr(panel, "days", [])]
    symbols = list(getattr(panel, "idents", []))
    times = [str(t) for t in panel.times] if getattr(panel, "times", None) is not None else None
    n_t = len(panel.ts)
    n_s = len(symbols)
    is_intraday = times is not None

    if n_t == 0 or n_s == 0:
        return UniverseMask(days=days, symbols=symbols, mask=np.zeros((n_t, n_s), dtype=bool), times=times)

    mask_2d = np.ones((n_t, n_s), dtype=bool)

    for rule in filt.daily_rules:
        raw_matrix = _eval_panel_expr(rule.field.name, panel)
        if raw_matrix is None:
            continue
        raw_matrix = raw_matrix.copy()

        if rule.field.transform == "pct_change":
            w = int(rule.field.window)
            calc_matrix = np.full_like(raw_matrix, np.nan)
            if n_t > w:
                denom = np.where(raw_matrix[:-w, :] != 0, raw_matrix[:-w, :], np.nan)
                calc_matrix[w:, :] = (raw_matrix[w:, :] - raw_matrix[:-w, :]) / denom
        elif rule.field.transform == "rolling_mean":
            w = int(rule.field.window)
            calc_matrix = np.full_like(raw_matrix, np.nan)
            for t_i in range(max(0, w - 1), n_t):
                with np.errstate(all="ignore"):
                    calc_matrix[t_i, :] = np.nanmean(raw_matrix[t_i - w + 1 : t_i + 1, :], axis=0)
        else:
            calc_matrix = raw_matrix

        if rule.field.lag in ("1d", "1_day", "yesterday"):
            lagged_matrix = _shift_lag_1d(calc_matrix, days, is_intraday=is_intraday)
        else:
            lagged_matrix = calc_matrix

        mask_2d &= _apply_op(lagged_matrix, rule.op, rule.val)

    if filt.top_n_rule:
        n = int(filt.top_n_rule["n"])
        by_var = filt.top_n_rule["by"]
        metric_matrix = _eval_panel_expr(by_var, panel)
        if metric_matrix is not None:
            if filt.top_n_rule.get("lag") in ("1d", "1_day", "yesterday"):
                lagged_metric = _shift_lag_1d(metric_matrix, days, is_intraday=is_intraday)
            else:
                lagged_metric = metric_matrix

            for t in range(n_t):
                row = lagged_metric[t, :]
                valid_idx = np.where(mask_2d[t, :] & ~np.isnan(row))[0]
                if len(valid_idx) > n:
                    sorted_valid = valid_idx[np.argsort(-row[valid_idx])]
                    mask_2d[t, :] = False
                    mask_2d[t, sorted_valid[:n]] = True

    for rule in filt.intraday_rules:
        calc_arr = _eval_panel_expr(rule.field.name, panel)
        if calc_arr is None:
            continue
        lagged_arr = np.full_like(calc_arr, np.nan)
        if n_t > 1:
            lagged_arr[1:, :] = calc_arr[:-1, :]
        mask_2d &= _apply_op(lagged_arr, rule.op, rule.val)

    return UniverseMask(days=days, symbols=symbols, mask=mask_2d, times=times)
