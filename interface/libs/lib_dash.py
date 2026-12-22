from datetime import datetime
import polars as pl

from logic.DataManager import DataManager
from logic.DataReader import DataReader
from logic.lib_clients import _load_keys
from logic.lib_files import read_status
from logic.lib_time import now_et


def get_dashboard_stats() -> dict | None:
    """Calculate operational homepage statistics from the latest Lakehouse snapshot.

    Returns
    -------
    dict or None
        Dictionary of storage, freshness, top mover, health, and API status metrics, or ``None`` if empty.

    Notes
    -----
    [AI written]
    """
    snap = DataReader.return_latest_schwab_5m(fmt='polars')
    days = DataReader.available_days()
    idents = DataReader.available_idents()
    if snap.is_empty():
        return None

    stats = {
        'num_days': len(days),
        'num_idents': len(idents) if idents else len(snap),
        'num_qVars': len(DataManager.quote_fields) + len(DataManager.extra_quote_fields),
        'num_fVars': len(DataManager.fundamental_fields) + len(DataManager.extra_fundamental_fields),
        'db_size_mb': DataManager.get_lakehouse_disk_size_mb(),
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
        diff = now_et().date() - datetime.strptime(latest_day[:10], '%Y-%m-%d').date()
        stats['db_health'] = 'Healthy' if diff.days <= 1 else 'Out of Date'
        stats['db_health_color'] = '#10b981' if diff.days <= 1 else '#f59e0b'
    else:
        stats['db_health'] = 'Empty Database'
        stats['db_health_color'] = '#ef4444'

    status_data = read_status()
    stats['status_json'] = status_data

    alpaca_status = 'Disconnected'
    try:
        keys = _load_keys()
        if 'alpaca' in keys and keys['alpaca'].get('key'):
            alpaca_status = 'Active (Corp Actions)'
    except Exception:
        pass
    edgar_filings = status_data.get('edgar_filings_symbols_today', status_data.get('edgar_filings_symbols_yesterday', 0))
    stats['api_alpaca_status'] = alpaca_status
    stats['api_edgar_status'] = f"Active ({edgar_filings} Filings)"
    return stats
