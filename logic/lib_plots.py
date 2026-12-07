"""
Gills Quant Engine (@ Gill-01) - Time-Series Visualization Library
File: logic/lib_plots.py

Provides Matplotlib plotting utilities for both the Unified Parquet Lakehouse
(`plot_day`, `plot_range` via `DataCatalog`) and legacy Zarr stores
(`plot_zarr_day`, `plot_zarr_range`).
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
    Plots 5-minute intraday curves from the Parquet Lakehouse (`DataCatalog`)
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
    catalog : DataCatalog, optional
        Custom `DataCatalog` instance; defaults to singleton `logic.DataCatalog.db`.
    show : bool, default True
        Whether to call `plt.show()` immediately.
    """
    from logic.DataCatalog import db as default_db

    cat = catalog or default_db
    idents = [ident] if isinstance(ident, str) else list(ident)
    w = cat.wide(
        var=var,
        start=day,
        end=day,
        idents=idents,
        rth=rth,
        start_time=start_time,
        end_time=end_time,
        adjust=adjust,
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    x_dates = w.index.to_list()
    mat = w.values

    for j, sym in enumerate(w.idents):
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
    Plots a multi-day range from the Parquet Lakehouse (`DataCatalog`) at either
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
    catalog : DataCatalog, optional
        Custom `DataCatalog` instance; defaults to singleton `logic.DataCatalog.db`.
    show : bool, default True
        Whether to call `plt.show()` immediately.
    """
    from logic.DataCatalog import db as default_db

    cat = catalog or default_db
    idents = [ident] if isinstance(ident, str) else list(ident)

    if freq == '1d':
        adj_mode = ('total_return' if adjust else 'none') if isinstance(adjust, bool) else str(adjust)
        p = cat.panel_1d(vars=[var], start=start_day, end=end_day, idents=idents, adjust=adj_mode)
        x_dates = [datetime.strptime(str(d)[:10], '%Y-%m-%d') for d in p.days]
        mat = p[var]
        sym_list = p.idents
    else:
        w = cat.wide(
            var=var,
            start=start_day,
            end=end_day,
            idents=idents,
            freq=freq,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            adjust=bool(adjust),
        )
        x_dates = w.index.to_list()
        mat = w.values
        sym_list = w.idents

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


def plot_zarr_day(zarr_store, day, qVar='quote.mark', ident='AAPL', connect_gaps=False):
    """Legacy helper: extracts 5m Zarr data and plots a single day for one or more idents."""
    idents = [ident] if isinstance(ident, str) else ident

    plt.figure(figsize=(12, 5))
    for i in idents:
        da_5m = zarr_store['5m'].sel(day=day, qVar=qVar, ident=i)
        times = [str(t) for t in da_5m.time.values]
        vals = da_5m.values
        x_dates = [datetime.strptime(f"{day} {t}", "%Y-%m-%d %H:%M") for t in times]
        line = plt.plot(x_dates, vals, label=i, linewidth=1.5)
        if connect_gaps:
            valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
            if valid:
                x_clean, v_clean = zip(*valid)
                plt.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=1.5)

    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(12))
    plt.xticks(rotation=45, ha='right')
    plt.title(f"{', '.join(idents)}: {qVar} ({day})", loc='left', fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_zarr_range(zarr_store, start_day, end_day, qVar='', fVar='', ident='AAPL', connect_gaps=False):
    """Legacy helper: plots a range of days from a Zarr store for one or more idents."""
    idents = [ident] if isinstance(ident, str) else ident

    if (qVar == '' and fVar == '') or qVar != '':
        if qVar == '':
            qVar = 'quote.mark'
        plt.figure(figsize=(14, 6))
        for i in idents:
            da_5m = zarr_store['5m'].sel(day=slice(start_day, end_day), qVar=qVar, ident=i)
            days = [str(d) for d in da_5m.day.values]
            times = [str(t) for t in da_5m.time.values]
            matrix = da_5m.values
            x_dates = [datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M") for d in days for t in times]
            vals = matrix.ravel()
            line = plt.plot(x_dates, vals, label=i, linewidth=1)
            if connect_gaps:
                valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
                if valid:
                    x_clean, v_clean = zip(*valid)
                    plt.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=1)

        ax = plt.gca()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(10))
        plt.title(f"{', '.join(idents)}: {qVar} ({start_day} to {end_day})", loc='left', fontsize=14)
        plt.xticks(rotation=30, ha='right')
        plt.legend()
        plt.grid(True, axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()

    elif fVar != '':
        plt.figure(figsize=(14, 6))
        for i in idents:
            da_1d = zarr_store['1d'].sel(day=slice(start_day, end_day), fVar=fVar, ident=i)
            days = [str(d) for d in da_1d.day.values]
            vals = da_1d.values
            x_dates = [datetime.strptime(d, "%Y-%m-%d") for d in days]
            line = plt.plot(x_dates, vals, label=i, linewidth=1)
            if connect_gaps:
                valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
                if valid:
                    x_clean, v_clean = zip(*valid)
                    plt.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=1)

        ax = plt.gca()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(10))
        plt.title(f"{', '.join(idents)}: {fVar} ({start_day} to {end_day})", loc='left', fontsize=14)
        plt.xticks(rotation=30, ha='right')
        plt.legend()
        plt.grid(True, axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()
