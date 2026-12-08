"""
Gills Quant Engine (@ Gill-01) - Dynamic Universe Filter & Selection DSL
File: logic/lib_dynamic_filters.py

Provides the Fluent Builder API (DynamicFilter / DF, F / FieldExpr), Rule AST, and
vectorized UniverseMask compilation engine for zero-lookahead, point-in-time
universe screening across daily and intraday market resolutions.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Literal, Sequence

import numpy as np


class FieldExpr:
    """
    Represents a variable or mathematical expression on a variable for universe filtering.

    Supports arithmetic expressions (`+`, `-`, `*`, `/`), temporal lag specifications,
    rolling transforms, and comparison operators against scalars or other `FieldExpr` nodes.
    """

    def __init__(
        self,
        name: str,
        lag: str | None = None,
        transform: str | None = None,
        window: int = 1,
        op: str | None = None,
        left: FieldExpr | float | int | None = None,
        right: FieldExpr | float | int | None = None,
    ):
        self.name = name
        self.lag = lag
        self.transform = transform
        self.window = window
        self.op = op
        self.left = left
        self.right = right

    def _cmp(self, op: str, val: Any) -> Rule:
        if isinstance(val, (FieldExpr, bool, str, list, tuple)):
            return Rule(self, op, val)
        if isinstance(val, (int, float, np.number)):
            return Rule(self, op, float(val))
        return Rule(self, op, val)

    def __ge__(self, val: Any) -> Rule:
        return self._cmp(">=", val)

    def __le__(self, val: Any) -> Rule:
        return self._cmp("<=", val)

    def __gt__(self, val: Any) -> Rule:
        return self._cmp(">", val)

    def __lt__(self, val: Any) -> Rule:
        return self._cmp("<", val)

    def __eq__(self, val: Any) -> Rule:  # type: ignore[override]
        return self._cmp("==", val)

    def __ne__(self, val: Any) -> Rule:  # type: ignore[override]
        return self._cmp("!=", val)

    def _binop(self, op: str, other: FieldExpr | str | float | int) -> FieldExpr:
        rhs = FieldExpr(other) if isinstance(other, str) else other
        rhs_label = rhs.name if isinstance(rhs, FieldExpr) else str(rhs)
        lhs_label = f"({self.name})" if self.op else self.name
        rhs_str = f"({rhs_label})" if isinstance(rhs, FieldExpr) and rhs.op else rhs_label
        return FieldExpr(f"{lhs_label} {op} {rhs_str}", op=op, left=self, right=rhs)

    def __sub__(self, other: FieldExpr | str | float | int) -> FieldExpr:
        return self._binop("-", other)

    def __add__(self, other: FieldExpr | str | float | int) -> FieldExpr:
        return self._binop("+", other)

    def __mul__(self, other: FieldExpr | str | float | int) -> FieldExpr:
        return self._binop("*", other)

    def __truediv__(self, other: FieldExpr | str | float | int) -> FieldExpr:
        return self._binop("/", other)

    def is_between(self, low: float, high: float) -> Rule:
        """Constructs a range bounded Rule evaluating whether values fall within `[low, high]` inclusive."""
        return Rule(self, "between", (float(low), float(high)))

    def pct_change(self, window: int = 1) -> FieldExpr:
        """Applies percentage change calculation over N periods: `(X[t] - X[t-N]) / X[t-N]`."""
        return FieldExpr(
            self.name, lag=self.lag, transform="pct_change", window=window,
            op=self.op, left=self.left, right=self.right,
        )

    def rolling_mean(self, window: int = 5) -> FieldExpr:
        """Applies rolling moving average calculation over N periods: `mean(X[t-N+1 : t+1])`."""
        return FieldExpr(
            self.name, lag=self.lag, transform="rolling_mean", window=window,
            op=self.op, left=self.left, right=self.right,
        )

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
    """Represents an atomic conditional rule compiled into vectorized boolean universe masks."""

    def __init__(self, field: FieldExpr, op: str, val: Any):
        self.field = field
        self.op = op
        self.val = val

    def to_dict(self) -> dict[str, Any]:
        val_ser = (
            {
                "expr": self.val.name,
                "lag": self.val.lag,
                "transform": self.val.transform,
                "window": self.val.window,
            }
            if isinstance(self.val, FieldExpr)
            else self.val
        )
        return {
            "var": self.field.name,
            "lag": self.field.lag or "0d",
            "transform": self.field.transform,
            "window": self.field.window,
            "op": self.op,
            "val": val_ser,
        }

    def __repr__(self) -> str:
        return f"Rule({self.field} {self.op} {self.val})"


class UniverseMask:
    """
    High-performance boolean universe mask container.

    Stores pre-computed 2D `(T x N)` (or legacy 3D `(Days x Times x N)`) boolean arrays
    for sub-microsecond active universe slicing during quantitative backtesting.
    """

    def __init__(
        self,
        days: Sequence[str],
        symbols: Sequence[str],
        mask: np.ndarray,
        times: Sequence[str] | None = None,
    ):
        self.days = [str(d)[:10] for d in days]
        self.symbols = np.array(symbols, dtype=object)
        self.times = [str(t) for t in times] if times is not None else None
        self.mask = np.asarray(mask, dtype=bool)
        self._day_to_idx: dict[str, int] = {}
        self._day_to_rows: dict[str, list[int]] = {}
        self._dt_to_row: dict[tuple[str, str], int] = {}
        for idx, d in enumerate(self.days):
            self._day_to_idx.setdefault(d, idx)
            self._day_to_rows.setdefault(d, []).append(idx)
            if self.times is not None and self.mask.ndim == 2 and idx < len(self.times):
                self._dt_to_row[(d, self.times[idx])] = idx
        self._time_to_idx = {t: i for i, t in enumerate(self.times)} if self.times else {}

    @property
    def idents(self) -> np.ndarray:
        return self.symbols

    def get_active_symbols(self, day_or_idx: str | int, time: str | None = None) -> list[str]:
        return self.symbols[self.get_symbol_mask(day_or_idx, time=time)].tolist()

    def get_symbol_mask(self, day_or_idx: str | int, time: str | None = None) -> np.ndarray:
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

    def get_active_ident_set(self, day_or_idx: str | int, time: str | None = None) -> set[str]:
        """Retrieves active symbols as a Python set for fast membership testing."""
        return set(self.get_active_symbols(day_or_idx, time))

    def __repr__(self) -> str:
        shape_str = f"shape={self.mask.shape}"
        active_pct = (np.count_nonzero(self.mask) / self.mask.size * 100.0) if self.mask.size > 0 else 0.0
        return f"<UniverseMask {shape_str} | Active Universe Avg: {active_pct:.1f}%>"


class DynamicFilter:
    """
    Fluent Builder and Rule Compiler for Dynamic Universe Selection.

    Allows defining point-in-time daily and intraday rules, top-N cross-sectional filters,
    and custom filtering callables with vectorized NumPy mask compilation.
    """

    def __init__(self):
        self.daily_rules: list[Rule] = []
        self.intraday_rules: list[Rule] = []
        self.intraday_lag: str = "5m"
        self._current_mode: Literal["daily", "intraday"] = "daily"
        self.top_n_rule: dict[str, Any] | None = None
        self.custom_callables: list[Callable] = []

    @classmethod
    def daily(cls) -> DynamicFilter:
        inst = cls()
        inst._current_mode = "daily"
        return inst

    def intraday(self, lag: str = "5m") -> DynamicFilter:
        self._current_mode = "intraday"
        self.intraday_lag = lag
        return self

    def where(self, rule: Rule) -> DynamicFilter:
        if self._current_mode == "intraday":
            if rule.field.lag is None:
                rule.field.lag = self.intraday_lag
            self.intraday_rules.append(rule)
        else:
            if rule.field.lag is None:
                rule.field.lag = "0d"
            if re.fullmatch(r"\d+(m|h)", str(rule.field.lag).lower().strip()):
                self.intraday_rules.append(rule)
            else:
                self.daily_rules.append(rule)
        return self

    def top_n(self, by: FieldExpr | str, n: int) -> DynamicFilter:
        by_expr = by if isinstance(by, FieldExpr) else FieldExpr(str(by))
        self.top_n_rule = {
            "by": by_expr.name,
            "by_expr": by_expr,
            "n": int(n),
            "lag": by_expr.lag or "0d",
        }
        return self

    def custom(self, fn: Callable) -> DynamicFilter:
        """Appends a custom filter callable `fn(panel, current_mask) -> 2D bool ndarray`."""
        self.custom_callables.append(fn)
        return self

    def to_dict(self) -> dict[str, Any]:
        top_n_ser = None
        if self.top_n_rule is not None:
            top_n_ser = {
                "by": self.top_n_rule["by"],
                "n": self.top_n_rule["n"],
                "lag": self.top_n_rule.get("lag", "0d"),
            }
        return {
            "daily": [r.to_dict() for r in self.daily_rules],
            "intraday": [r.to_dict() for r in self.intraday_rules],
            "top_n": top_n_ser,
            "intraday_lag": self.intraday_lag,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DynamicFilter:
        df = cls()
        for key, target in (("daily", df.daily_rules), ("intraday", df.intraday_rules)):
            default_lag = "0d" if key == "daily" else "5m"
            for r in d.get(key, []):
                field = FieldExpr(
                    r["var"],
                    lag=r.get("lag", default_lag),
                    transform=r.get("transform"),
                    window=r.get("window", 1),
                )
                raw_val = r["val"]
                if isinstance(raw_val, dict) and "expr" in raw_val:
                    raw_val = FieldExpr(
                        raw_val["expr"],
                        lag=raw_val.get("lag"),
                        transform=raw_val.get("transform"),
                        window=raw_val.get("window", 1),
                    )
                target.append(Rule(field, r["op"], raw_val))
        df.top_n_rule = d.get("top_n")
        df.intraday_lag = d.get("intraday_lag", "5m")
        return df

    def compile(self, panel: Any) -> UniverseMask:
        return compile_dynamic_filter(self, panel)


# Convenient short alias
DF = DynamicFilter


def _eval_panel_expr(expr_name: str, panel: Any) -> np.ndarray | None:
    """Evaluates a variable name or simple binary arithmetic expression (`+`, `-`, `*`, `/`) against a Panel."""
    expr = str(expr_name).strip()
    if expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1].strip()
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
                if op_sym == " / ":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return np.where(b != 0, a / b, np.nan)
                return fn(a, b)
            return None
    return None


def _shift_lag_1d(arr: np.ndarray, days: list[str], is_intraday: bool, n_days: int = 1) -> np.ndarray:
    """Applies an N-day backward lag across either daily rows or intraday day boundaries."""
    out = np.full_like(arr, np.nan)
    if arr.shape[0] <= 1 or n_days <= 0:
        return arr if n_days == 0 else out
    if not is_intraday:
        if arr.shape[0] > n_days:
            out[n_days:, :] = arr[:-n_days, :]
        return out
    day_end_vals: list[np.ndarray] = []
    seen_days: list[str] = []
    for t in range(arr.shape[0]):
        if t > 0 and days[t] != days[t - 1]:
            seen_days.append(days[t - 1])
            day_end_vals.append(arr[t - 1, :])
        if len(seen_days) >= n_days:
            out[t, :] = day_end_vals[-n_days]
    return out


def _infer_bar_minutes(days: list[str], times: list[str] | None) -> int:
    if times is None or len(times) < 2:
        return 5
    for i in range(1, len(times)):
        if days[i] == days[i - 1]:
            try:
                h1, m1 = map(int, times[i - 1][:5].split(":"))
                h2, m2 = map(int, times[i][:5].split(":"))
                diff = (h2 * 60 + m2) - (h1 * 60 + m1)
                if diff > 0:
                    return diff
            except Exception:
                pass
    return 5


def _apply_transform(arr: np.ndarray, transform: str | None, window: int) -> np.ndarray:
    n_t = arr.shape[0]
    w = int(window)
    if transform == "pct_change":
        out = np.full_like(arr, np.nan)
        if n_t > w:
            denom = np.where(arr[:-w, :] != 0, arr[:-w, :], np.nan)
            out[w:, :] = (arr[w:, :] - arr[:-w, :]) / denom
        return out
    if transform == "rolling_mean":
        out = np.full_like(arr, np.nan)
        for t_i in range(max(0, w - 1), n_t):
            with np.errstate(all="ignore"):
                out[t_i, :] = np.nanmean(arr[t_i - w + 1 : t_i + 1, :], axis=0)
        return out
    return arr


def _apply_lag(arr: np.ndarray, lag: str | None, days: list[str], is_intraday: bool, bar_minutes: int) -> np.ndarray:
    if not lag or lag in ("0d", "0m"):
        return arr
    lag_s = str(lag).lower().strip()
    if lag_s in ("1d", "1_day", "yesterday"):
        return _shift_lag_1d(arr, days, is_intraday=is_intraday, n_days=1)
    m_d = re.fullmatch(r"(\d+)d", lag_s)
    if m_d:
        return _shift_lag_1d(arr, days, is_intraday=is_intraday, n_days=int(m_d.group(1)))
    m_i = re.fullmatch(r"(\d+)(m|h)", lag_s)
    if m_i:
        lag_mins = int(m_i.group(1)) * (60 if m_i.group(2) == "h" else 1)
        bars_shift = max(1, round(lag_mins / max(1, bar_minutes)))
        out = np.full_like(arr, np.nan)
        if arr.shape[0] > bars_shift:
            out[bars_shift:, :] = arr[:-bars_shift, :]
        return out
    return arr


def _eval_field_expr(
    expr: FieldExpr,
    panel: Any,
    days: list[str],
    is_intraday: bool,
    bar_minutes: int,
) -> np.ndarray | None:
    if expr.op is not None and expr.left is not None and expr.right is not None:
        lhs = (
            _eval_field_expr(expr.left, panel, days, is_intraday, bar_minutes)
            if isinstance(expr.left, FieldExpr)
            else float(expr.left)
        )
        rhs = (
            _eval_field_expr(expr.right, panel, days, is_intraday, bar_minutes)
            if isinstance(expr.right, FieldExpr)
            else float(expr.right)
        )
        if lhs is None or rhs is None:
            return None
        if expr.op == "+":
            raw = lhs + rhs
        elif expr.op == "-":
            raw = lhs - rhs
        elif expr.op == "*":
            raw = lhs * rhs
        elif expr.op == "/":
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = np.where(rhs != 0, lhs / rhs, np.nan)
        else:
            raw = None
        if raw is None:
            return None
        base = np.asarray(raw, dtype=np.float64)
    else:
        found = _eval_panel_expr(expr.name, panel)
        if found is None:
            return None
        base = found.copy()

    transformed = _apply_transform(base, expr.transform, expr.window)
    return _apply_lag(transformed, expr.lag, days, is_intraday=is_intraday, bar_minutes=bar_minutes)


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


def compile_dynamic_filter(filt: DynamicFilter | dict[str, Any], panel: Any) -> UniverseMask:
    """
    Compiles a DynamicFilter or dictionary AST into a vectorized 2D `(T, N)` boolean UniverseMask
    directly over a `Panel`.
    """
    if isinstance(filt, dict):
        filt = DynamicFilter.from_dict(filt)

    days = [str(d)[:10] for d in getattr(panel, "days", [])]
    symbols = list(getattr(panel, "idents", []))
    times = [str(t) for t in panel.times] if getattr(panel, "times", None) is not None else None
    n_t = len(panel.ts)
    n_s = len(symbols)
    is_intraday = times is not None
    bar_minutes = _infer_bar_minutes(days, times)

    if n_t == 0 or n_s == 0:
        return UniverseMask(days=days, symbols=symbols, mask=np.zeros((n_t, n_s), dtype=bool), times=times)

    mask_2d = np.ones((n_t, n_s), dtype=bool)

    for rule in (*filt.daily_rules, *filt.intraday_rules):
        lhs_arr = _eval_field_expr(rule.field, panel, days, is_intraday=is_intraday, bar_minutes=bar_minutes)
        if lhs_arr is None:
            continue
        if isinstance(rule.val, FieldExpr):
            rhs_val = _eval_field_expr(rule.val, panel, days, is_intraday=is_intraday, bar_minutes=bar_minutes)
            if rhs_val is None:
                continue
        else:
            rhs_val = rule.val
        mask_2d &= _apply_op(lhs_arr, rule.op, rhs_val)

    if filt.top_n_rule:
        n = int(filt.top_n_rule["n"])
        by_expr = filt.top_n_rule.get("by_expr")
        if isinstance(by_expr, FieldExpr):
            lagged_metric = _eval_field_expr(by_expr, panel, days, is_intraday=is_intraday, bar_minutes=bar_minutes)
        else:
            metric_matrix = _eval_panel_expr(filt.top_n_rule["by"], panel)
            lagged_metric = (
                _apply_lag(metric_matrix, filt.top_n_rule.get("lag"), days, is_intraday=is_intraday, bar_minutes=bar_minutes)
                if metric_matrix is not None
                else None
            )
        if lagged_metric is not None:
            for t in range(n_t):
                row = lagged_metric[t, :]
                valid_idx = np.where(mask_2d[t, :] & ~np.isnan(row))[0]
                if len(valid_idx) > n:
                    sorted_valid = valid_idx[np.argsort(-row[valid_idx])]
                    mask_2d[t, :] = False
                    mask_2d[t, sorted_valid[:n]] = True

    for fn in filt.custom_callables:
        custom_mask = fn(panel, mask_2d)
        if custom_mask is not None:
            custom_arr = np.asarray(custom_mask, dtype=bool)
            if custom_arr.shape == mask_2d.shape:
                mask_2d &= custom_arr

    return UniverseMask(days=days, symbols=symbols, mask=mask_2d, times=times)
