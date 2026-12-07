"""
Gills Quant Engine (@ Gill-01) - Time-Series Visualization Library
File: logic/lib_plots.py

Provides Matplotlib plotting utilities for the Unified Parquet Lakehouse
(`plot_day`, `plot_range` via `DataReader`).
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import polars as pl


def plot_day(
    day: str,
    var: str = 'quote.mark',
    ident: str | Sequence[str] = 'AAPL',
    rth: bool = True,
    start_time: str | None = None,
    end_time: str | None = None,
    adjust: bool = True,
    connect_gaps: bool = False,
    catalog=None,
    show: bool = True,
):
    """
    Plots 5-minute intraday curves from the Parquet Lakehouse (`DataReader`)
    for one or more symbols on a single trading day.

    Parameters
    ----------
    day : str
        Target date formatted as `'YYYY-MM-DD'`.
    var : str, default `'quote.mark'`
        Quote variable (`qVar`) to plot (e.g. `'quote.mark'`, `'bar_volume_5m'`, `'extended.mark'`).
    ident : str or Sequence[str], default `'AAPL'`
        Single ticker symbol or list of ticker symbols.
    rth : bool, default True
        If True, restricts intraday bars to regular trading hours (`09:30`–`16:00`).
    start_time : str, optional
        Optional daily start time (`HH:MM` ET), overriding `09:30` when set.
    end_time : str, optional
        Optional daily end time (`HH:MM` ET), overriding `16:00` when set.
    adjust : bool, default True
        If True, applies point-in-time split & dividend adjustments.
    connect_gaps : bool, default False
        If True, overlays a translucent line bridging NaN intervals.
    catalog : DataReader, optional
        Custom `DataReader` instance; defaults to singleton `logic.DataReader.db`.
    show : bool, default True
        Whether to call `plt.show()` immediately.
    """
    from logic.DataReader import db as default_db

    reader = catalog or default_db
    idents = [ident] if isinstance(ident, str) else list(ident)
    p = reader.panel(
        vars=[var],
        start=day,
        end=day,
        idents=idents,
        rth=rth,
        start_time=start_time,
        end_time=end_time,
        adjust=adjust,
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    x_dates = list(p.ts)
    mat = p[var]

    for j, sym in enumerate(p.idents):
        vals = mat[:, j] if mat.size else np.array([])
        line = ax.plot(x_dates, vals, label=sym, linewidth=1.5)
        if connect_gaps and len(vals) > 0:
            valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
            if valid:
                x_clean, v_clean = zip(*valid)
                ax.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=1.5)

    ax.xaxis.set_major_locator(ticker.MaxNLocator(12))
    plt.xticks(rotation=45, ha='right')
    ax.set_title(f"{', '.join(idents)}: {var} ({day})", loc='left', fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_range(
    start_day: str,
    end_day: str,
    var: str = 'quote.mark',
    ident: str | Sequence[str] = 'AAPL',
    freq: str = '5m',
    rth: bool = True,
    start_time: str | None = None,
    end_time: str | None = None,
    adjust: str | bool = True,
    connect_gaps: bool = False,
    catalog=None,
    show: bool = True,
):
    """
    Plots a multi-day range from the Parquet Lakehouse (`DataReader`) at either
    intraday (`'5m'`, `'15m'`, `'30m'`, `'1h'`) or daily (`'1d'`) resolution.

    Parameters
    ----------
    start_day : str
        Inclusive start date `'YYYY-MM-DD'`.
    end_day : str
        Inclusive end date `'YYYY-MM-DD'`.
    var : str, default `'quote.mark'`
        Any `qVar`, `fVar`, or 20-year daily bar column (`'close'`, `'fundamental.peRatio'`, etc.).
    ident : str or Sequence[str], default `'AAPL'`
        Single ticker symbol or list of ticker symbols.
    freq : str, default `'5m'`
        Sampling frequency (`'5m'`, `'15m'`, `'30m'`, `'1h'`, or `'1d'`).
    rth : bool, default True
        For intraday frequencies, restricts bars to `09:30`–`16:00` on trading days.
    start_time : str, optional
        Optional daily start time (`HH:MM` ET), overriding `09:30` when set.
    end_time : str, optional
        Optional daily end time (`HH:MM` ET), overriding `16:00` when set.
    adjust : bool or str, default True
        For intraday: `True`/`False`. For `'1d'`: `'none'`, `'split'`, or `'total_return'`.
    connect_gaps : bool, default False
        If True, overlays a translucent line bridging NaN intervals.
    catalog : DataReader, optional
        Custom `DataReader` instance; defaults to singleton `logic.DataReader.db`.
    show : bool, default True
        Whether to call `plt.show()` immediately.
    """
    from logic.DataReader import db as default_db

    reader = catalog or default_db
    idents = [ident] if isinstance(ident, str) else list(ident)

    if freq == '1d':
        adj_mode = ('total_return' if adjust else 'none') if isinstance(adjust, bool) else str(adjust)
        p = reader.panel_1d(vars=[var], start=start_day, end=end_day, idents=idents, adjust=adj_mode)
        x_dates = [datetime.strptime(str(d)[:10], '%Y-%m-%d') for d in p.days]
        mat = p[var]
        sym_list = p.idents
    else:
        p = reader.panel(
            vars=[var],
            start=start_day,
            end=end_day,
            idents=idents,
            freq=freq,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            adjust=bool(adjust),
        )
        x_dates = list(p.ts)
        mat = p[var]
        sym_list = p.idents

    fig, ax = plt.subplots(figsize=(14, 6))
    for j, sym in enumerate(sym_list):
        vals = mat[:, j] if mat.size else np.array([])
        line = ax.plot(x_dates, vals, label=sym, linewidth=1.2)
        if connect_gaps and len(vals) > 0:
            valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
            if valid:
                x_clean, v_clean = zip(*valid)
                ax.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=1.2)

    ax.xaxis.set_major_locator(ticker.MaxNLocator(10))
    ax.set_title(f"{', '.join(idents)}: {var} ({start_day} to {end_day}, {freq})", loc='left', fontsize=13)
    plt.xticks(rotation=30, ha='right')
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
