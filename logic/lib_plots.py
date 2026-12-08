"""
Gills Quant Engine (@ Gill-01) - Time-Series Visualization Library
File: logic/lib_plots.py

Provides Matplotlib plotting utilities for the Unified Parquet Lakehouse
(`plot_day`, `plot_range` via `DataReader`).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def _plot_panel_series(
    x_dates: list,
    mat: np.ndarray,
    sym_list: list[str],
    title: str,
    figsize: tuple[int, int],
    locator_nbins: int,
    xtick_rotation: int,
    line_width: float,
    grid_kwargs: dict,
    connect_gaps: bool,
    show: bool,
):
    fig, ax = plt.subplots(figsize=figsize)
    for j, sym in enumerate(sym_list):
        vals = mat[:, j] if mat.size else np.array([])
        line = ax.plot(x_dates, vals, label=sym, linewidth=line_width)
        if connect_gaps and len(vals) > 0:
            valid = [(x, v) for x, v in zip(x_dates, vals) if not np.isnan(v)]
            if valid:
                x_clean, v_clean = zip(*valid)
                ax.plot(x_clean, v_clean, color=line[0].get_color(), alpha=0.3, linewidth=line_width)

    ax.xaxis.set_major_locator(ticker.MaxNLocator(locator_nbins))
    plt.xticks(rotation=xtick_rotation, ha='right')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.legend()
    ax.grid(True, **grid_kwargs)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_day(
    day: str,
    var: str = 'quote.mark',
    idents: str | Sequence[str] = 'AAPL',
    rth: bool = True,
    start_time: str | None = None,
    end_time: str | None = None,
    adjust: bool | Literal['none', 'split', 'total_return'] = True,
    connect_gaps: bool = False,
    reader=None,
    show: bool = True,
    *,
    ident: str | Sequence[str] | None = None,
    catalog=None,
):
    """
    Plots 5-minute intraday curves from the Parquet Lakehouse (`DataReader`)
    for one or more symbols on a single trading day.
    """
    return plot_range(
        start_day=day,
        end_day=day,
        var=var,
        idents=idents,
        freq='5m',
        rth=rth,
        start_time=start_time,
        end_time=end_time,
        adjust=adjust,
        connect_gaps=connect_gaps,
        reader=reader,
        show=show,
        ident=ident,
        catalog=catalog,
        _single_day=True,
    )


def plot_range(
    start_day: str,
    end_day: str,
    var: str = 'quote.mark',
    idents: str | Sequence[str] = 'AAPL',
    freq: str = '5m',
    rth: bool = True,
    start_time: str | None = None,
    end_time: str | None = None,
    adjust: bool | Literal['none', 'split', 'total_return'] = True,
    connect_gaps: bool = False,
    reader=None,
    show: bool = True,
    *,
    ident: str | Sequence[str] | None = None,
    catalog=None,
    _single_day: bool = False,
):
    """
    Plots a multi-day range from the Parquet Lakehouse (`DataReader`) at either
    intraday (`'5m'`, `'15m'`, `'30m'`, `'1h'`) or daily (`'1d'`) resolution.
    """
    from logic.DataReader import BAR_1D_VAR_SET, DataReader

    dr = reader or catalog or DataReader
    target_arg = ident if ident is not None else idents
    target_idents = [target_arg] if isinstance(target_arg, str) else list(target_arg)

    if freq == '1d':
        if var in BAR_1D_VAR_SET:
            p = dr.build_panel_1d_historic(vars=[var], start=start_day, end=end_day, idents=target_idents, adjust=adjust)
        else:
            p = dr.build_panel_1d(vars=[var], start=start_day, end=end_day, idents=target_idents, adjust=adjust)
        x_dates = [datetime.strptime(str(d)[:10], '%Y-%m-%d') for d in p.days]
    else:
        p = dr.build_panel_5m(
            vars=[var],
            start=start_day,
            end=end_day,
            idents=target_idents,
            freq=freq,
            rth=rth,
            start_time=start_time,
            end_time=end_time,
            adjust=adjust,
        )
        x_dates = list(p.ts)

    if _single_day:
        return _plot_panel_series(
            x_dates=x_dates,
            mat=p[var],
            sym_list=p.idents,
            title=f"{', '.join(target_idents)}: {var} ({start_day})",
            figsize=(12, 5),
            locator_nbins=12,
            xtick_rotation=45,
            line_width=1.5,
            grid_kwargs={'linestyle': ':', 'alpha': 0.6},
            connect_gaps=connect_gaps,
            show=show,
        )

    return _plot_panel_series(
        x_dates=x_dates,
        mat=p[var],
        sym_list=p.idents,
        title=f"{', '.join(target_idents)}: {var} ({start_day} to {end_day}, {freq})",
        figsize=(14, 6),
        locator_nbins=10,
        xtick_rotation=30,
        line_width=1.2,
        grid_kwargs={'axis': 'y', 'linestyle': '--', 'alpha': 0.5},
        connect_gaps=connect_gaps,
        show=show,
    )
