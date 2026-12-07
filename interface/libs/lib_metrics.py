import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import polars as pl

from logic.DataManager import DataManager
from logic.DataCatalog import DataCatalog

DAILY_METRICS_CACHE_FILE = Path(__file__).resolve().parent.parent / 'cache' / 'daily_metrics.parquet'
DISPLAY_WINDOW_DAYS = 180  # Telemetry chart display window (all months are retained permanently)


def refresh_daily_metrics_cache(force_days: list[str] | None = None) -> dict[str, dict]:
    """
    Computes and caches per-day Lakehouse telemetry strictly inside `interface/cache/daily_metrics.parquet`
    (keeping `data/` 100% free of dashboard cache files).
    """
    cat = DataCatalog(DataManager.data_path)
    all_days = cat.available_days()
    if not all_days:
        return {}

    cutoff = (datetime.now().date() - timedelta(days=DISPLAY_WINDOW_DAYS)).strftime('%Y-%m-%d')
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
        all_idents = cat.available_idents(start=chronological_days[0], end=chronological_days[-1])
        total_tickers = max(len(all_idents), 1)
        f_df = cat.fundamentals(vars=['quote.closePrice'], start=min(missing_days), end=max(missing_days))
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
            q_day = cat.quotes(vars=['quote.mark', 'extended.mark', 'reference.htbRate'], day=d)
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
            overall_nan_pct = round((q_nan_pct * 24 + ext_nan_pct * 10 + htb_nan_pct * 2) / 36.0, 3)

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
            tmp_p = DAILY_METRICS_CACHE_FILE.with_name(f".daily_metrics.{os.getpid()}.tmp.parquet")
            out_df.write_parquet(tmp_p, compression='zstd')
            os.replace(tmp_p, DAILY_METRICS_CACHE_FILE)
        except Exception:
            pass

    return cache


def get_parquet_database_info() -> dict | None:
    """Fast Database Explorer metrics backed by `interface/cache/daily_metrics.parquet`."""
    cat = DataCatalog(DataManager.data_path)
    if not cat.has_parquet_data():
        return None

    all_days = cat.available_days()
    if not all_days:
        return None

    cutoff = (datetime.now().date() - timedelta(days=DISPLAY_WINDOW_DAYS)).strftime('%Y-%m-%d')
    chronological_days = [d for d in all_days if d >= cutoff] or all_days[-60:]
    today_str = chronological_days[-1]
    yesterday_str = chronological_days[-2] if len(chronological_days) > 1 else today_str

    all_idents = cat.available_idents(start=chronological_days[0], end=chronological_days[-1])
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
        now = datetime.now()
        is_td = (d_str == today_str) or (d_str == now.strftime('%Y-%m-%d'))
        exp_t = min(288, ((now.hour * 60 + now.minute) // 5) + 1) if is_td else 288
        st = cache.get(d_str, {})
        mt = int(st.get('mark_tickers', 0))
        cp = int(st.get('close_prices', 0))
        ca_df = cat.corporate_actions(start=d_str, end=d_str)
        div_ev = int(ca_df.filter(pl.col('corporate.divAmount').is_not_null() & (pl.col('corporate.divAmount') > 0)).height) if not ca_df.is_empty() else 0
        spl_ev = int(ca_df.filter(pl.col('corporate.splitRatio').is_not_null() & (pl.col('corporate.splitRatio') != 1.0)).height) if not ca_df.is_empty() else 0

        root_dir = Path(__file__).resolve().parent.parent.parent
        status_file = root_dir / 'status.json'
        edgar_cnt = 0
        if status_file.exists():
            try:
                s = json.loads(status_file.read_text())
                edgar_cnt = s.get('edgar_filings_symbols_today' if is_td else 'edgar_filings_symbols_yesterday', 0)
            except Exception:
                pass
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

    p = cat.paths()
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
        'num_days': len(all_days),
        'num_times': 288,
        'num_idents': len(all_idents),
        'num_qvars': len(qvars_all),
        'num_fvars': len(fvars_all),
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
