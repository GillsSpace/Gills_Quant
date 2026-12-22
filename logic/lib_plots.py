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

from logic.lib_schemas import AdjustMode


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
    """Render one or more aligned time series on a Matplotlib figure.

    Parameters
    ----------
    x_dates : list
        X-axis datetime or date labels matching the rows of ``mat``.
    mat : np.ndarray
        Two-dimensional value matrix shaped ``(n_points, n_symbols)``.
    sym_list : list[str]
        Ticker symbols corresponding to the columns of ``mat``.
    title : str
        Title displayed on the axes.
    figsize : tuple[int, int]
        Matplotlib figure size as ``(width, height)`` in inches.
    locator_nbins : int
        Maximum number of major x-axis tick bins.
    xtick_rotation : int
        Rotation angle in degrees for x-axis tick labels.
    line_width : float
        Line width for plotted series.
    grid_kwargs : dict
        Keyword arguments forwarded to ``ax.grid(True, **grid_kwargs)``.
    connect_gaps : bool
        If ``True``, overlay a translucent line connecting non-NaN observations.
    show : bool
        If ``True``, call ``plt.show()`` before returning.

    Returns
    -------
    tuple[Figure, Axes]
        Created Matplotlib ``(fig, ax)`` pair.

    Notes
    -----
    [AI written]
    """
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
    adjust: bool | AdjustMode = True,
    connect_gaps: bool = False,
    reader=None,
    show: bool = True,
    *,
    ident: str | Sequence[str] | None = None,
    catalog=None,
):
    """Plot 5-minute intraday curves for one or more symbols on a single trading day.

    Parameters
    ----------
    day : str
        Trading day in ``YYYY-MM-DD`` format.
    var : str, optional
        Lakehouse variable name to plot (default ``'quote.mark'``).
    idents : str or Sequence[str], optional
        Ticker symbol or sequence of symbols to plot.
    rth : bool, optional
        If ``True``, restrict timestamps to NYSE regular trading hours.
    start_time : str or None, optional
        Optional inclusive ``HH:MM`` start time filter.
    end_time : str or None, optional
        Optional inclusive ``HH:MM`` end time filter.
    adjust : bool or AdjustMode, optional
        Corporate-action price adjustment mode passed to ``DataReader``.
    connect_gaps : bool, optional
        If ``True``, bridge missing observations with a translucent line.
    reader : object, optional
        Custom reader class/instance implementing panel builders.
    show : bool, optional
        If ``True``, display the plot via ``plt.show()``.
    ident : str or Sequence[str] or None, optional
        Legacy alias overriding ``idents`` when provided.
    catalog : object, optional
        Legacy alias for ``reader``.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib ``(fig, ax)`` tuple returned by ``plot_range``.

    Notes
    -----
    [AI re-factored]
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
    adjust: bool | AdjustMode = True,
    connect_gaps: bool = False,
    reader=None,
    show: bool = True,
    *,
    ident: str | Sequence[str] | None = None,
    catalog=None,
    _single_day: bool = False,
):
    """Plot a multi-day series from the Parquet Lakehouse at intraday or daily resolution.

    Parameters
    ----------
    start_day : str
        Inclusive start date in ``YYYY-MM-DD`` format.
    end_day : str
        Inclusive end date in ``YYYY-MM-DD`` format.
    var : str, optional
        Lakehouse variable name to plot (default ``'quote.mark'``).
    idents : str or Sequence[str], optional
        Ticker symbol or sequence of symbols to plot.
    freq : str, optional
        Bar frequency (``'5m'``, ``'15m'``, ``'30m'``, ``'1h'``, or ``'1d'``).
    rth : bool, optional
        If ``True``, restrict intraday plots to NYSE regular trading hours.
    start_time : str or None, optional
        Optional inclusive ``HH:MM`` start time filter for intraday plots.
    end_time : str or None, optional
        Optional inclusive ``HH:MM`` end time filter for intraday plots.
    adjust : bool or AdjustMode, optional
        Corporate-action price adjustment mode passed to ``DataReader``.
    connect_gaps : bool, optional
        If ``True``, bridge missing observations with a translucent line.
    reader : object, optional
        Custom reader class/instance implementing panel builders.
    show : bool, optional
        If ``True``, display the plot via ``plt.show()``.
    ident : str or Sequence[str] or None, optional
        Legacy alias overriding ``idents`` when provided.
    catalog : object, optional
        Legacy alias for ``reader``.
    _single_day : bool, optional
        Internal flag selecting compact single-day layout styling.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib ``(fig, ax)`` tuple for the rendered chart.

    Notes
    -----
    [AI re-factored]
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
