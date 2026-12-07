import json
from datetime import datetime
from pathlib import Path
import polars as pl

from logic.DataManager import DataManager
from logic.DataCatalog import DataCatalog


def get_dashboard_stats() -> dict | None:
    """Calculates operational dashboard statistics for the homepage from the Parquet Lakehouse."""
    cat = DataCatalog(DataManager.data_path)
    snap = cat.latest_snapshot()
    days = cat.available_days()
    idents = cat.available_idents()
    if snap is None or snap.is_empty():
        return None

    stats = {
        'num_days': len(days),
        'num_idents': len(idents) if idents else len(snap),
        'num_qVars': len(DataManager.quote_fields) + len(DataManager.extra_quote_fields),
        'num_fVars': len(DataManager.fundamental_fields) + len(DataManager.extra_fundamental_fields),
        'retention_days': DataManager.hot_data_retention_days,
        'db_size_mb': DataManager.get_hot_db_disk_size_mb(),
    }

    latest_day = str(snap['day'][0]) if 'day' in snap.columns else 'N/A'
    latest_time = str(snap['time'][0]) if 'time' in snap.columns else 'N/A'
    valid_tickers_count = int(snap['quote.mark'].drop_nulls().len()) if 'quote.mark' in snap.columns else len(snap)
    meta_cols = {'day', 'time', 'ts', 'ident', 'is_backfilled'}
    data_cols = [c for c in snap.columns if c not in meta_cols]
    valid_vars_count = sum(1 for c in data_cols if snap[c].drop_nulls().len() > 0)

    top_gainer_symbol, top_gainer_val = 'N/A', 0.0
    top_loser_symbol, top_loser_val = 'N/A', 0.0
    most_active_symbol, most_active_vol = 'N/A', '0'

    chg_col = next((c for c in ('quote.markPercentChange', 'quote.netPercentChange') if c in snap.columns), None)
    if chg_col:
        valid_chg = snap.filter(pl.col(chg_col).is_not_null() & ~pl.col(chg_col).is_nan())
        if not valid_chg.is_empty():
            top_row = valid_chg.sort(chg_col, descending=True).row(0, named=True)
            bot_row = valid_chg.sort(chg_col, descending=False).row(0, named=True)
            top_gainer_symbol = str(top_row['ident'])
            top_gainer_val = round(float(top_row[chg_col]), 2)
            top_loser_symbol = str(bot_row['ident'])
            top_loser_val = round(float(bot_row[chg_col]), 2)

    if 'quote.totalVolume' in snap.columns:
        valid_vol = snap.filter(pl.col('quote.totalVolume').is_not_null())
        if not valid_vol.is_empty():
            v_row = valid_vol.sort('quote.totalVolume', descending=True).row(0, named=True)
            most_active_symbol = str(v_row['ident'])
            raw_vol = float(v_row['quote.totalVolume'])
            if raw_vol >= 1_000_000:
                most_active_vol = f"{raw_vol / 1_000_000:.1f}M"
            elif raw_vol >= 1_000:
                most_active_vol = f"{raw_vol / 1_000:.0f}K"
            else:
                most_active_vol = str(int(raw_vol))

    stats.update({
        'last_pull_day': latest_day,
        'last_pull_time': latest_time,
        'last_pull_tickers': valid_tickers_count,
        'last_pull_vars': valid_vars_count,
        'top_gainer_symbol': top_gainer_symbol,
        'top_gainer_val': top_gainer_val,
        'top_loser_symbol': top_loser_symbol,
        'top_loser_val': top_loser_val,
        'most_active_symbol': most_active_symbol,
        'most_active_vol': most_active_vol,
    })

    if latest_day != 'N/A':
        diff = datetime.now() - datetime.strptime(latest_day[:10], '%Y-%m-%d')
        stats['db_health'] = 'Healthy' if diff.days <= 1 else 'Out of Date'
        stats['db_health_color'] = '#10b981' if diff.days <= 1 else '#f59e0b'
    else:
        stats['db_health'] = 'Empty Database'
        stats['db_health_color'] = '#ef4444'

    root_dir = Path(__file__).resolve().parent.parent.parent
    status_file = root_dir / 'status.json'
    status_data = {}
    if status_file.exists() and status_file.stat().st_size > 0:
        try:
            status_data = json.loads(status_file.read_text())
        except Exception:
            status_data = {}
    stats['status_json'] = status_data

    alpaca_status = 'Disconnected'
    keys_file = root_dir / 'secrets' / 'keys.json'
    if keys_file.exists():
        try:
            keys = json.loads(keys_file.read_text())
            if 'alpaca' in keys and keys['alpaca'].get('key'):
                alpaca_status = 'Active (Paper)'
        except Exception:
            pass
    edgar_filings = status_data.get('edgar_filings_symbols_today', status_data.get('edgar_filings_symbols_yesterday', 0))
    stats['api_alpaca_status'] = alpaca_status
    stats['api_edgar_status'] = f"Active ({edgar_filings} Filings)"
    return stats
