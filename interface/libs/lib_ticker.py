import math
from datetime import date, timedelta

import polars as pl

from logic.DataManager import DataManager
from logic.DataReader import DataReader


def _get_5m_day_coverage(symbol_str: str) -> tuple[int, date | None, date | None]:
    """Count 5-minute coverage days and latest dates with positive ``quote.mark`` for a symbol.

    Parameters
    ----------
    symbol_str : str
        Normalized uppercase ticker symbol to inspect.

    Returns
    -------
    tuple[int, date or None, date or None]
        Tuple of ``(total_days, max_day, max_rth_day)``.

    Notes
    -----
    [AI written]
    """
    days_set: set[date] = set()
    rth_days_set: set[date] = set()
    scan_opts = pl.ScanCastOptions(
        datetime_cast=['millisecond-upcast', 'microsecond-downcast', 'nanosecond-downcast']
    )
    for kind, path, excl in DataReader._resolve_5m_sources():
        try:
            if kind == 'staging_dir':
                ticks = sorted(path.glob('*.parquet'))
                if not ticks:
                    continue
                lf = pl.scan_parquet(ticks, cast_options=scan_opts)
            else:
                lf = pl.scan_parquet(path, cast_options=scan_opts)
            schema_names = set(lf.collect_schema().names())
            if 'ident' not in schema_names or 'day' not in schema_names or 'quote.mark' not in schema_names:
                continue
            lf = lf.filter(
                (pl.col('ident') == symbol_str)
                & pl.col('quote.mark').is_not_null()
                & (pl.col('quote.mark') > 0)
            )
            if excl:
                lf = lf.filter(~pl.col('day').is_in(list(excl)))
            sub_days = lf.select('day').unique().collect()['day'].to_list()
            days_set.update(d for d in sub_days if d is not None)
            if 'time' in schema_names:
                sub_rth = (
                    lf.filter(
                        (pl.col('time') >= '09:30')
                        & (pl.col('time') <= '16:00')
                        & (pl.col('day').dt.weekday() <= 5)
                    )
                    .select('day')
                    .unique()
                    .collect()['day']
                    .to_list()
                )
                rth_days_set.update(d for d in sub_rth if d is not None)
            else:
                rth_days_set.update(d for d in sub_days if d is not None)
        except Exception:
            continue
    return (
        len(days_set),
        max(days_set) if days_set else None,
        max(rth_days_set) if rth_days_set else None,
    )


def _slice_daily_df(df: pl.DataFrame, range_norm: str) -> pl.DataFrame:
    """Slice a day-sorted daily DataFrame according to a UI time-range label.

    Parameters
    ----------
    df : pl.DataFrame
        Daily DataFrame sorted ascending by ``day``.
    range_norm : str
        Normalized range code (``'1D'``, ``'5D'``, ``'1M'``, ``'6M'``, ``'1Y'``, ``'5Y'``, or ``'ALL'``).

    Returns
    -------
    pl.DataFrame
        Filtered DataFrame covering the requested lookback window.

    Notes
    -----
    [AI written]
    """
    if df.is_empty() or range_norm == 'ALL':
        return df
    if range_norm == '1D':
        return df.tail(2)
    if range_norm == '5D':
        return df.tail(5)
    cutoff_map = {'1M': 35, '6M': 183, '1Y': 366, '5Y': 1827}
    if range_norm in cutoff_map:
        last_b_day = df['day'].max()
        c_dt = last_b_day - timedelta(days=cutoff_map[range_norm])
        return df.filter(pl.col('day') >= c_dt)
    return df


def get_ticker_stats_payload(symbol: str, range_param: str = '1Y') -> tuple[dict, int]:
    """Build the JSON payload and HTTP status code for ``/api/ticker/<symbol>``.

    Parameters
    ----------
    symbol : str
        Ticker symbol to inspect (stock, ETF, or fund).
    range_param : str, optional
        Requested chart horizon (default ``'1Y'``).

    Returns
    -------
    tuple[dict, int]
        Pair of ``(payload_dict, http_status_code)`` (200 on success, 404 if not found).

    Notes
    -----
    [AI written]
    """
    symbol_str = str(symbol).upper().strip()
    range_norm = str(range_param or '1Y').upper().strip()
    if range_norm not in ('1D', '5D', '1M', '6M', '1Y', '5Y', 'ALL'):
        range_norm = '1Y'

    p = DataReader.paths()
    f_df = DataReader.return_schwab_1d(idents=symbol_str, fmt='polars')
    u_df = DataReader.return_tradingview_1d(idents=symbol_str, fmt='polars')

    bars_path = p['historic_daily'] / 'bars_1d.parquet'
    all_bars = pl.DataFrame()
    if bars_path.exists():
        all_bars = (
            pl.scan_parquet(bars_path)
            .filter(
                (pl.col('ident') == symbol_str)
                & pl.col('close').is_not_null()
                & (pl.col('close') > 0)
            )
            .select(['day', 'high', 'low', 'close', 'volume'])
            .collect()
            .sort('day')
        )

    days_5m_count, max_5m_day, max_rth_5m_day = _get_5m_day_coverage(symbol_str)

    chart_dates: list[str] = []
    chart_prices: list[float] = []
    data_source = "1d Historic Daily"
    anchor_5m_day = max_rth_5m_day or max_5m_day

    if range_norm in ('1D', '5D', '1M') and anchor_5m_day is not None:
        lookback_days = {'1D': 7, '5D': 14, '1M': 35}[range_norm]
        min_5m_days = {'1D': 1, '5D': 4, '1M': 15}[range_norm]
        s_5m = (anchor_5m_day - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
        e_5m = anchor_5m_day.strftime('%Y-%m-%d')
        q_sub = DataReader.return_schwab_5m(
            vars=['quote.mark'], idents=symbol_str, start=s_5m, end=e_5m, rth=True, fmt='polars',
        )
        if not q_sub.is_empty():
            q_sub = q_sub.filter(pl.col('quote.mark').is_not_null() & (pl.col('quote.mark') > 0))
        if not q_sub.is_empty() and (all_bars.is_empty() or q_sub['day'].n_unique() >= min_5m_days):
            if range_norm == '1D':
                last_5m_day = q_sub['day'].max()
                q_sub = q_sub.filter(pl.col('day') == last_5m_day)
            elif range_norm == '5D':
                uniq_d = sorted(q_sub['day'].unique().to_list())[-5:]
                q_sub = q_sub.filter(pl.col('day').is_in(uniq_d))
            q_sub = q_sub.sort('ts')
            chart_dates = [t.strftime('%Y-%m-%d %H:%M') for t in q_sub['ts'].to_list()]
            chart_prices = [round(float(v), 4) for v in q_sub['quote.mark'].to_list()]
            data_source = "5m Intraday"

    if not chart_dates and not all_bars.is_empty():
        b_sub = _slice_daily_df(all_bars, range_norm)
        chart_dates = [d.strftime('%Y-%m-%d') for d in b_sub['day'].to_list()]
        chart_prices = [round(float(v), 4) for v in b_sub['close'].to_list()]
        data_source = "1d Historic Daily"

    if not chart_dates and not f_df.is_empty() and 'quote.closePrice' in f_df.columns:
        valid_c = f_df.filter(
            pl.col('quote.closePrice').is_not_null() & (pl.col('quote.closePrice') > 0)
        ).sort('day')
        valid_c = _slice_daily_df(valid_c, range_norm)
        chart_dates = [d.strftime('%Y-%m-%d') for d in valid_c['day'].to_list()]
        chart_prices = [round(float(v), 4) for v in valid_c['quote.closePrice'].to_list()]
        data_source = "1d Fundamentals"

    if f_df.is_empty() and all_bars.is_empty() and not chart_dates:
        return {"error": f"Symbol {symbol_str} not found in database"}, 404

    ex_str_map = {
        'N': 'NYSE', 'A': 'AMEX', '9': 'NYSE Arca', 'P': 'NYSE Arca',
        'Q': 'NASDAQ', 'Z': 'Cboe BZX', 'B': 'NASDAQ BX', 'V': 'IEX',
        '3': 'OTC', 'F': 'Foreign / OTC',
    }
    sub_str_map = {
        'ADR': 'ADR', 'COE': 'Common Stock (COE)', 'COMMON': 'Common Stock',
        'EQUITY': 'Equity', 'PRF': 'Preferred Stock', 'UIT': 'UIT',
        'CEF': 'Closed-End Fund', 'ETF': 'ETF', 'ETN': 'ETN',
        'MUTUAL_FUND': 'Mutual Fund', 'MMF': 'Money Market', 'OEF': 'Open-End Fund',
        'INDEX': 'Index',
    }
    freq_map = {1: 'Annual', 2: 'Semi-Annual', 4: 'Quarterly', 12: 'Monthly'}

    def _fmt_vol(val):
        """Format a numeric share volume using ``K`` or ``M`` suffixes.

        Parameters
        ----------
        val : float or None
            Share volume value to format.

        Returns
        -------
        str
            Formatted volume string, or ``'N/A'`` for missing/non-positive values.

        Notes
        -----
        [AI written]
        """
        if val is None or val <= 0:
            return 'N/A'
        if val >= 1e6:
            return f"{val / 1e6:.2f}M"
        if val >= 1e3:
            return f"{val / 1e3:.1f}K"
        return f"{int(val)}"

    def _fmt_cap(val):
        """Format a market capitalization dollar value using ``T``, ``B``, or ``M`` suffixes.

        Parameters
        ----------
        val : float or None
            Market capitalization in USD.

        Returns
        -------
        str
            Formatted currency string, or ``'N/A'`` for missing/non-positive values.

        Notes
        -----
        [AI written]
        """
        if val is None or val <= 0:
            return 'N/A'
        if val >= 1e12:
            return f"${val / 1e12:.2f}T"
        if val >= 1e9:
            return f"${val / 1e9:.2f}B"
        if val >= 1e6:
            return f"${val / 1e6:.1f}M"
        return f"${val:,.0f}"

    f_row = f_df.sort('day').row(-1, named=True) if not f_df.is_empty() else {}
    u_row = u_df.sort('day').row(-1, named=True) if not u_df.is_empty() else {}

    sub_raw = str(f_row.get('assetSubType') or '').upper().strip()
    u_type = str(u_row.get('type') or '').lower().strip()
    is_fund = (sub_raw in {'ETF', 'ETN', 'CEF', 'UIT', 'MUTUAL_FUND', 'MMF', 'OEF'}) or (u_type == 'fund')
    asset_category = 'fund' if is_fund else 'stock'

    ex_raw = f_row.get('reference.exchange') or u_row.get('exchange')
    exchange_label = ex_str_map.get(str(ex_raw), str(ex_raw)) if ex_raw else 'N/A'
    asset_type_label = sub_str_map.get(sub_raw, sub_raw or ('Fund / ETF' if is_fund else 'Common Stock'))
    desc_name = str(f_row.get('reference.description') or '').strip()

    latest_close_num = None
    if not all_bars.is_empty():
        latest_close_num = float(all_bars['close'][-1])
    elif f_row.get('quote.closePrice') is not None and float(f_row['quote.closePrice']) > 0:
        latest_close_num = float(f_row['quote.closePrice'])
    elif chart_prices:
        latest_close_num = float(chart_prices[-1])
    latest_close_str = f"${latest_close_num:,.2f}" if latest_close_num is not None else "N/A"

    div_yield_str = "N/A"
    if f_row.get('fundamental.divYield') is not None:
        dy = round(float(f_row['fundamental.divYield']), 2)
        dfq = f_row.get('fundamental.divFreq')
        fq_lbl = freq_map.get(int(dfq), '') if (dfq is not None and int(dfq) > 0) else ''
        div_yield_str = f"{dy}% ({fq_lbl})" if fq_lbl else f"{dy}%"

    vol_10d = _fmt_vol(f_row.get('fundamental.avg10DaysVolume'))
    vol_1yr = _fmt_vol(f_row.get('fundamental.avg1YearVolume'))
    if vol_10d == 'N/A' and not all_bars.is_empty():
        vol_10d = _fmt_vol(all_bars.tail(10)['volume'].mean())
    if vol_1yr == 'N/A' and not all_bars.is_empty():
        vol_1yr = _fmt_vol(all_bars.tail(252)['volume'].mean())
    vol_str = f"{vol_10d} / {vol_1yr}"

    range_52w_str = "N/A"
    if not all_bars.is_empty():
        b_52w = all_bars.tail(252)
        lo_52 = b_52w['low'].min() or b_52w['close'].min()
        hi_52 = b_52w['high'].max() or b_52w['close'].max()
        if lo_52 is not None and hi_52 is not None:
            range_52w_str = f"${float(lo_52):,.2f} – ${float(hi_52):,.2f}"

    total_1d_days = int(all_bars.height) if not all_bars.is_empty() else 0
    first_1d = all_bars['day'][0].strftime('%Y-%m-%d') if total_1d_days > 0 else (chart_dates[0][:10] if chart_dates else "N/A")
    last_1d = all_bars['day'][-1].strftime('%Y-%m-%d') if total_1d_days > 0 else (chart_dates[-1][:10] if chart_dates else "N/A")
    coverage_str = f"{total_1d_days:,}d (1d) · {days_5m_count}d (5m)"

    if is_fund:
        ret_vol_str = "N/A"
        if total_1d_days >= 20:
            try:
                s_1y = (all_bars['day'][-1] - timedelta(days=365)).strftime('%Y-%m-%d')
                p1d = DataReader.build_panel_1d_historic(['close'], start=s_1y, idents=[symbol_str], adjust='total_return')
                c_arr = p1d['close'][:, 0] if p1d['close'].size else []
                c_arr = [float(x) for x in c_arr if not math.isnan(float(x)) and float(x) > 0]
                if len(c_arr) >= 2:
                    ret_1y = (c_arr[-1] / c_arr[0] - 1.0) * 100.0
                    rets = [(c_arr[i] / c_arr[i - 1] - 1.0) for i in range(1, len(c_arr))]
                    mean_r = sum(rets) / len(rets)
                    vol_ann = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(len(rets) - 1, 1)) * math.sqrt(252) * 100.0
                    ret_vol_str = f"{ret_1y:+.1f}% · {vol_ann:.1f}% σ"
            except Exception:
                pass
        lev = f_row.get('fundamental.fundLeverageFactor')
        lev_mult = (float(lev) / 100.0) if (lev is not None and abs(float(lev)) >= 50.0) else (float(lev) if lev is not None else None)
        sub_disp = f"{asset_type_label} ({lev_mult:g}x)" if lev_mult and abs(lev_mult - 1.0) > 1e-3 else asset_type_label
        metrics = [
            {"label": "Exchange", "value": exchange_label, "accent": False},
            {"label": "Fund Type", "value": sub_disp, "accent": False},
            {"label": "Latest Close", "value": latest_close_str, "accent": True},
            {"label": "52W Range", "value": range_52w_str, "accent": False},
            {"label": "Dist. Yield", "value": div_yield_str, "accent": False},
            {"label": "10D / 1Y Vol", "value": vol_str, "accent": False},
            {"label": "1Y TR / Real. Vol", "value": ret_vol_str, "accent": False},
            {"label": "Data Coverage", "value": coverage_str, "accent": False},
        ]
    else:
        mcap = u_row.get('market_cap_basic')
        if (mcap is None or float(mcap) <= 0) and f_row.get('fundamental.sharesOutstanding') and latest_close_num:
            mcap = float(f_row['fundamental.sharesOutstanding']) * latest_close_num
        sector = str(u_row.get('sector') or '').strip()
        type_sector_str = f"{sector}" if sector else asset_type_label
        pe_val = f_row.get('fundamental.peRatio')
        eps_val = f_row.get('fundamental.eps')
        pe_eps_str = (
            f"{round(float(pe_val), 2) if pe_val is not None else 'N/A'} / "
            f"{f'${round(float(eps_val), 2)}' if eps_val is not None else 'N/A'}"
        )
        metrics = [
            {"label": "Exchange", "value": exchange_label, "accent": False},
            {"label": "Sector / Class" if sector else "Asset Type", "value": type_sector_str, "accent": False},
            {"label": "Latest Close", "value": latest_close_str, "accent": True},
            {"label": "Market Cap", "value": _fmt_cap(mcap), "accent": False},
            {"label": "P/E / EPS", "value": pe_eps_str, "accent": False},
            {"label": "Div Yield", "value": div_yield_str, "accent": False},
            {"label": "10D / 1Y Vol", "value": vol_str, "accent": False},
            {"label": "Data Coverage", "value": f"{range_52w_str} · {total_1d_days:,}d" if range_52w_str != 'N/A' else coverage_str, "accent": False},
        ]

    return {
        "symbol": symbol_str,
        "name": desc_name or asset_type_label,
        "asset_category": asset_category,
        "asset_type": asset_type_label,
        "exchange": exchange_label,
        "range": range_norm,
        "data_source": data_source,
        "first_date": first_1d,
        "last_date": last_1d,
        "total_days": total_1d_days,
        "days_5m": days_5m_count,
        "metrics": metrics,
        "chart_dates": chart_dates,
        "chart_prices": chart_prices,
    }, 200
