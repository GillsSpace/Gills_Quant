import json
import os
from datetime import timedelta
from pathlib import Path
import polars as pl

from logic.DataManager import DataManager
from logic.DataReader import DataReader
from logic.lib_files import read_status
from logic.lib_parquet import atomic_write_parquet
from logic.lib_schemas import QUOTES_5M_SCHEMA
from logic.lib_time import now_et

DAILY_METRICS_CACHE_FILE = Path(__file__).resolve().parent.parent / 'cache' / 'daily_metrics.parquet'
DISPLAY_WINDOW_DAYS = 180  # Telemetry chart display window (all months are retained permanently)


def refresh_daily_metrics_cache(force_days: list[str] | None = None) -> dict[str, dict]:
    """Compute and cache per-day Lakehouse telemetry in ``interface/cache/daily_metrics.parquet``.

    Parameters
    ----------
    force_days : list[str] or None, optional
        Specific ``YYYY-MM-DD`` dates to recompute; defaults to the latest two days.

    Returns
    -------
    dict[str, dict]
        Mapping of date strings to cached completeness and NaN-percentage metrics.

    Notes
    -----
    Stores UI cache strictly in ``interface/cache/`` so ``data/`` remains free of dashboard artifacts.
    [AI written]
    """
    all_days = DataReader.available_days()
    if not all_days:
        return {}

    cutoff = (now_et().date() - timedelta(days=DISPLAY_WINDOW_DAYS)).strftime('%Y-%m-%d')
    chronological_days = [d for d in all_days if d >= cutoff] or all_days[-60:]
    today_str = chronological_days[-1]
    yesterday_str = chronological_days[-2] if len(chronological_days) > 1 else today_str

    DAILY_METRICS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if DAILY_METRICS_CACHE_FILE.exists():
        try:
            cached_df = pl.read_parquet(DAILY_METRICS_CACHE_FILE)
            for r in cached_df.iter_rows(named=True):
                d_k = str(r['day'])[:10]
                cache[d_k] = {
                    'close_prices': int(r['close_prices']),
                    'mark_tickers': int(r['mark_tickers']),
                    'times_collected': int(r['times_collected']),
                    'nan_percent': float(r['nan_percent']),
                    'quote_nan_percent': float(r['quote_nan_percent']),
                    'extended_nan_percent': float(r['extended_nan_percent']),
                    'htb_nan_percent': float(r['htb_nan_percent']),
                }
        except Exception:
            cache = {}

    refresh_set = set(force_days or [today_str, yesterday_str])
    missing_days = [d for d in chronological_days if d not in cache or d in refresh_set]

    if missing_days:
        all_idents = DataReader.available_idents(start=chronological_days[0], end=chronological_days[-1])
        total_tickers = max(len(all_idents), 1)
        f_df = DataReader.return_schwab_1d(
            vars=['quote.closePrice'], start=min(missing_days), end=max(missing_days), fmt='polars',
        )
        close_by_day: dict[str, int] = {}
        if not f_df.is_empty() and 'quote.closePrice' in f_df.columns:
            grp_f = (
                f_df.filter(pl.col('quote.closePrice').is_not_null())
                .group_by('day')
                .agg(pl.col('ident').n_unique().alias('cnt'))
            )
            for r in grp_f.iter_rows(named=True):
                close_by_day[r['day'].strftime('%Y-%m-%d')] = int(r['cnt'])

        for d in missing_days:
            q_day = DataReader.return_schwab_5m(
                vars=['quote.mark', 'extended.mark', 'reference.htbRate'], day=d, fmt='polars',
            )
            if q_day.is_empty():
                cache[d] = {
                    'close_prices': close_by_day.get(d, 0),
                    'mark_tickers': 0,
                    'times_collected': 0,
                    'nan_percent': 100.0,
                    'quote_nan_percent': 100.0,
                    'extended_nan_percent': 100.0,
                    'htb_nan_percent': 100.0,
                }
                continue

            mark_tickers = int(q_day.filter(pl.col('quote.mark').is_not_null())['ident'].n_unique())
            times_collected = int(q_day.filter(pl.col('quote.mark').is_not_null())['time'].n_unique())
            denom = max(288 * total_tickers, 1)
            q_non_null = int(q_day['quote.mark'].drop_nulls().len())
            ext_non_null = int(q_day['extended.mark'].drop_nulls().len()) if 'extended.mark' in q_day.columns else 0
            htb_non_null = int(q_day['reference.htbRate'].drop_nulls().len()) if 'reference.htbRate' in q_day.columns else 0

            q_nan_pct = round(max(0.0, (1.0 - q_non_null / denom) * 100.0), 3)
            ext_nan_pct = round(max(0.0, (1.0 - ext_non_null / denom) * 100.0), 3)
            htb_nan_pct = round(max(0.0, (1.0 - htb_non_null / denom) * 100.0), 3)
            q_w = sum(1 for c in QUOTES_5M_SCHEMA if c.startswith('quote.'))
            ext_w = sum(1 for c in QUOTES_5M_SCHEMA if c.startswith('extended.'))
            htb_w = sum(1 for c in QUOTES_5M_SCHEMA if c.startswith('reference.'))
            overall_nan_pct = round(
                (q_nan_pct * q_w + ext_nan_pct * ext_w + htb_nan_pct * htb_w) / max(q_w + ext_w + htb_w, 1),
                3,
            )

            cache[d] = {
                'close_prices': close_by_day.get(d, 0),
                'mark_tickers': mark_tickers,
                'times_collected': times_collected,
                'nan_percent': overall_nan_pct,
                'quote_nan_percent': q_nan_pct,
                'extended_nan_percent': ext_nan_pct,
                'htb_nan_percent': htb_nan_pct,
            }

        try:
            rows = [{'day': k, **v} for k, v in sorted(cache.items())]
            out_df = pl.DataFrame(rows)
            atomic_write_parquet(out_df, DAILY_METRICS_CACHE_FILE, compression_level=None)
        except Exception:
            pass

    return cache


def get_parquet_database_info() -> dict | None:
    """Build Database Explorer telemetry, disk usage, and schema metadata from cache.

    Returns
    -------
    dict or None
        Structured telemetry payload for ``/database``, or ``None`` if no Parquet data exists.

    Notes
    -----
    [AI written]
    """
    if not DataReader.has_parquet_data():
        return None

    all_days = DataReader.available_days()
    if not all_days:
        return None

    cutoff = (now_et().date() - timedelta(days=DISPLAY_WINDOW_DAYS)).strftime('%Y-%m-%d')
    chronological_days = [d for d in all_days if d >= cutoff] or all_days[-60:]
    today_str = chronological_days[-1]
    yesterday_str = chronological_days[-2] if len(chronological_days) > 1 else today_str

    all_idents = DataReader.available_idents(start=chronological_days[0], end=chronological_days[-1])
    total_tickers = max(len(all_idents), 1)
    cache = refresh_daily_metrics_cache()

    close_prices, mark_tickers, nan_percents = [], [], []
    quote_nans, extended_nans, htb_nans = [], [], []
    day_stats = {}
    for d in chronological_days:
        st = cache.get(d, {})
        mt = int(st.get('mark_tickers', 0))
        npct = float(st.get('nan_percent', 100.0))
        inactive_pct = round(((total_tickers - mt) / total_tickers) * 100.0, 3)
        missed_pct = round(max(0.0, npct - inactive_pct), 3)
        day_stats[d] = {
            'close_prices': int(st.get('close_prices', 0)),
            'mark_tickers': mt,
            'nan_percent': npct,
            'inactive_nan_percent': inactive_pct,
            'missed_nan_percent': missed_pct,
            'quote_nan_percent': float(st.get('quote_nan_percent', 100.0)),
            'extended_nan_percent': float(st.get('extended_nan_percent', 100.0)),
            'htb_nan_percent': float(st.get('htb_nan_percent', 100.0)),
        }
        close_prices.append(day_stats[d]['close_prices'])
        mark_tickers.append(mt)
        nan_percents.append(npct)
        quote_nans.append(day_stats[d]['quote_nan_percent'])
        extended_nans.append(day_stats[d]['extended_nan_percent'])
        htb_nans.append(day_stats[d]['htb_nan_percent'])

    def _build_day_card(d_str: str) -> dict:
        """Assemble daily summary card statistics for a single date.

        Parameters
        ----------
        d_str : str
            Target date in ``YYYY-MM-DD`` format.

        Returns
        -------
        dict
            Card metrics covering tick counts, fill rates, EDGAR filings, and corporate actions.

        Notes
        -----
        [AI written]
        """
        now = now_et()
        is_td = (d_str == today_str) or (d_str == now.strftime('%Y-%m-%d'))
        exp_t = min(288, ((now.hour * 60 + now.minute) // 5) + 1) if is_td else 288
        st = cache.get(d_str, {})
        mt = int(st.get('mark_tickers', 0))
        cp = int(st.get('close_prices', 0))
        ca_df = DataReader.return_actions(start=d_str, end=d_str, fmt='polars')
        div_ev = int(ca_df.filter(pl.col('corporate.divAmount').is_not_null() & (pl.col('corporate.divAmount') > 0)).height) if not ca_df.is_empty() else 0
        spl_ev = int(ca_df.filter(pl.col('corporate.splitRatio').is_not_null() & (pl.col('corporate.splitRatio') != 1.0)).height) if not ca_df.is_empty() else 0

        s = read_status()
        edgar_cnt = s.get('edgar_filings_symbols_today' if is_td else 'edgar_filings_symbols_yesterday', 0)
        f_fill = round((cp / total_tickers) * 100.0, 2) if cp > 0 else 0.0
        return {
            'day': d_str,
            'is_today': is_td,
            'fundamentals_collected': cp > 0,
            'times_collected': int(st.get('times_collected', 0)),
            'expected_times': exp_t,
            'total_times': 288,
            'active_tickers': mt,
            'total_idents': total_tickers,
            'fill_rate': round((mt / total_tickers) * 100.0, 2),
            'quote_nan_pct': round(float(st.get('quote_nan_percent', 100.0)), 2),
            'edgar_filings': edgar_cnt,
            'fund_fill_rate': f_fill,
            'fund_nan_pct': round(100.0 - f_fill, 2),
            'fund_total_cells': total_tickers * (len(DataManager.fundamental_fields) + len(DataManager.extra_fundamental_fields)),
            'div_events': div_ev,
            'split_events': spl_ev,
        }

    p = DataReader.paths()
    months_dirs = sorted([m for m in p['months'].iterdir() if m.is_dir()]) if p['months'].exists() else []
    staging_dirs = [s for s in p['staging'].iterdir() if s.is_dir()] if p['staging'].exists() else []
    months_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for m_dir in months_dirs
        for dp, _, fns in os.walk(m_dir)
        for fn in fns
        if os.path.exists(os.path.join(dp, fn))
    )
    staging_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in (os.walk(p['staging']) if p['staging'].exists() else [])
        for fn in fns
        if os.path.exists(os.path.join(dp, fn))
    )
    hist_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in (os.walk(p['historic_daily']) if p['historic_daily'].exists() else [])
        for fn in fns
        if os.path.exists(os.path.join(dp, fn))
    )

    bars_1d_file = p['historic_daily'] / 'bars_1d.parquet'
    bars_1d_symbols = 0
    bars_1d_span = 'N/A'
    if bars_1d_file.exists():
        try:
            meta_row = pl.scan_parquet(bars_1d_file).select([
                pl.col('day').min().alias('min_d'),
                pl.col('day').max().alias('max_d'),
                pl.col('ident').n_unique().alias('syms'),
            ]).collect().row(0, named=True)
            bars_1d_symbols = int(meta_row['syms'] or 0)
            if meta_row['min_d'] and meta_row['max_d']:
                bars_1d_span = f"{meta_row['min_d'].strftime('%Y-%m-%d')} – {meta_row['max_d'].strftime('%Y-%m-%d')}"
        except Exception:
            pass

    edgar_all_file = p['historic_daily'] / 'edgar_filings_all.parquet'
    ca_all_file = p['historic_daily'] / 'corporate_actions_all.parquet'
    edgar_all_mb = round(edgar_all_file.stat().st_size / (1024 * 1024), 1) if edgar_all_file.exists() else 0.0
    ca_all_mb = round(ca_all_file.stat().st_size / (1024 * 1024), 1) if ca_all_file.exists() else 0.0

    qvars_all = sorted(list(DataManager.quote_fields) + list(DataManager.extra_quote_fields))
    fvars_all = sorted(list(DataManager.fundamental_fields) + list(DataManager.extra_fundamental_fields))

    def _schema_cols(parquet_path: Path | None, exclude: set[str], fallback: list[str], sort_cols: bool = False) -> list[str]:
        """Inspect non-excluded column names from a Parquet file schema with fallback.

        Parameters
        ----------
        parquet_path : Path or None
            Path to the Parquet file to inspect.
        exclude : set[str]
            Key/index column names omitted from the returned variable list.
        fallback : list[str]
            Default column list returned if the file is missing or unreadable.
        sort_cols : bool, optional
            If ``True``, return column names sorted alphabetically.

        Returns
        -------
        list[str]
            List of variable column names.

        Notes
        -----
        [AI written]
        """
        if parquet_path is not None and parquet_path.exists():
            try:
                cols = [c for c in pl.scan_parquet(parquet_path).collect_schema().names() if c not in exclude]
                return sorted(cols) if sort_cols else cols
            except Exception:
                pass
        return sorted(fallback) if sort_cols else list(fallback)

    newest_u_file = None
    for m_dir in reversed(months_dirs):
        candidate = m_dir / 'universe_1d.parquet'
        if candidate.exists():
            newest_u_file = candidate
            break
    if newest_u_file is None:
        u_latest = p['reference'] / 'universe_latest.parquet'
        if u_latest.exists():
            newest_u_file = u_latest

    universe_vars = _schema_cols(
        newest_u_file,
        {'day', 'ident'},
        ['ticker_tv', 'type', 'exchange', 'sector', 'industry', 'close', 'average_volume_30d_calc', 'market_cap_basic'],
    )
    bars_1d_vars = _schema_cols(
        bars_1d_file,
        {'day', 'ident'},
        ['open', 'high', 'low', 'close', 'volume', 'source'],
    )
    edgar_vars = _schema_cols(
        edgar_all_file,
        {'ident', 'cik', 'accn', 'form', 'period_type', 'fy', 'fp', 'filed_date', 'period_end'},
        [],
        sort_cols=True,
    )
    ca_vars = _schema_cols(
        ca_all_file,
        {'ex_date', 'ident'},
        ['payable_date', 'declaration_date', 'action_type', 'corporate.splitRatio', 'corporate.divAmount', 'dividend_type', 'new_symbol', 'source'],
    )

    return {
        'days': sorted(chronological_days, reverse=True),
        'days_json': json.dumps(chronological_days),
        'close_prices_json': json.dumps(close_prices),
        'mark_tickers_json': json.dumps(mark_tickers),
        'nan_percents_json': json.dumps(nan_percents),
        'quote_nan_percents_json': json.dumps(quote_nans),
        'extended_nan_percents_json': json.dumps(extended_nans),
        'htb_nan_percents_json': json.dumps(htb_nans),
        'inactive_nan_percents_json': json.dumps([day_stats[d]['inactive_nan_percent'] for d in chronological_days]),
        'missed_nan_percents_json': json.dumps([day_stats[d]['missed_nan_percent'] for d in chronological_days]),
        'table_data': [{'day': d, **day_stats[d]} for d in reversed(chronological_days)],
        'today_stats': _build_day_card(today_str),
        'yesterday_stats': _build_day_card(yesterday_str),
        'idents': all_idents,
        'qvars': qvars_all,
        'fvars': fvars_all,
        'universe_vars': universe_vars,
        'bars_1d_vars': bars_1d_vars,
        'edgar_vars': edgar_vars,
        'ca_vars': ca_vars,
        'num_days': len(all_days),
        'num_times': 288,
        'num_idents': len(all_idents),
        'num_qvars': len(qvars_all),
        'num_fvars': len(fvars_all),
        'num_universe_vars': len(universe_vars),
        'num_bars_1d_vars': len(bars_1d_vars),
        'num_edgar_vars': len(edgar_vars),
        'num_ca_vars': len(ca_vars),
        'path': str(p['months']),
        'months_count': len(months_dirs),
        'staging_days_count': len(staging_dirs),
        'db_size_gb': round((months_bytes + staging_bytes) / (1024 ** 3), 3),
        'historic_daily_path': str(p['historic_daily']),
        'historic_daily_size_gb': round(hist_bytes / (1024 ** 3), 3),
        'bars_1d_symbols': bars_1d_symbols,
        'bars_1d_span': bars_1d_span,
        'edgar_all_mb': edgar_all_mb,
        'ca_all_mb': ca_all_mb,
        'total_lakehouse_gb': round((months_bytes + staging_bytes + hist_bytes) / (1024 ** 3), 3),
    }
