from flask import Flask, Blueprint, render_template, request, jsonify, redirect, send_from_directory, abort
from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import os

from logic.lib_clients import *
from logic.DataManager import DataManager
from interface.libs.lib_dash import get_dashboard_stats

bp = Blueprint('main', __name__)

@bp.route('/')
def home():
    token_str = get_schwab_refresh_token_expiry_display()
    stats = get_dashboard_stats()
    return render_template('pages/home.html', tokens=token_str, stats=stats)
from interface.libs.lib_metrics import get_parquet_database_info


def compute_fundamental_status(day_str, fundamentals_collected):
    if fundamentals_collected:
        return {'label': 'Collected (04:00 AM)', 'color': 'var(--accent-emerald)'}
        
    now = datetime.now()
    try:
        target_date = datetime.strptime(str(day_str), '%Y-%m-%d').date()
        today_date = now.date()
        
        if today_date < target_date:
            return {'label': 'Pending (04:00 AM)', 'color': 'var(--card-sub-color)'}
        elif today_date == target_date:
            cur_m = now.hour * 60 + now.minute
            if cur_m < 4 * 60:
                return {'label': 'Pending (04:00 AM)', 'color': 'var(--card-sub-color)'}
            elif cur_m < 4 * 60 + 30:
                return {'label': 'Retrying (04:30 AM)', 'color': 'var(--accent-gold)'}
            else:
                return {'label': 'Failed / Missing', 'color': '#ef4444'}
        else:
            return {'label': 'Failed / Missing', 'color': '#ef4444'}
    except Exception:
        return {'label': 'Pending (04:00 AM)', 'color': 'var(--card-sub-color)'}

@bp.route('/database')
def database():
    pq_info = get_parquet_database_info()
    if pq_info is not None:
        td_status = compute_fundamental_status(pq_info['today_stats']['day'], pq_info['today_stats']['fundamentals_collected'])
        pq_info['today_stats']['fundamental_label'] = td_status['label']
        pq_info['today_stats']['fundamental_color'] = td_status['color']
        yd_status = compute_fundamental_status(pq_info['yesterday_stats']['day'], pq_info['yesterday_stats']['fundamentals_collected'])
        pq_info['yesterday_stats']['fundamental_label'] = yd_status['label']
        pq_info['yesterday_stats']['fundamental_color'] = yd_status['color']
    return render_template('pages/database.html', db_info=pq_info)


@bp.route('/api/ticker/<path:symbol>')
def get_ticker_stats(symbol):
    import polars as pl
    from logic.DataCatalog import DataCatalog

    symbol_str = str(symbol).upper().strip()
    cat = DataCatalog(DataManager.data_path)
    try:
        f_df = cat.fundamentals(ident=symbol_str)
        bars_path = cat.paths()['history_1d'] / 'bars_1d.parquet'
        chart_dates, chart_prices = [], []
        if bars_path.exists():
            b_df = (
                pl.scan_parquet(bars_path)
                .filter((pl.col('ident') == symbol_str) & pl.col('close').is_not_null())
                .select(['day', 'close'])
                .collect()
                .sort('day')
            )
            if not b_df.is_empty():
                chart_dates = [d.strftime('%Y-%m-%d') for d in b_df['day'].to_list()]
                chart_prices = [round(float(p), 4) for p in b_df['close'].to_list()]

        if not chart_dates and not f_df.is_empty() and 'quote.closePrice' in f_df.columns:
            valid_c = f_df.filter(pl.col('quote.closePrice').is_not_null()).sort('day')
            chart_dates = [d.strftime('%Y-%m-%d') for d in valid_c['day'].to_list()]
            chart_prices = [round(float(p), 4) for p in valid_c['quote.closePrice'].to_list()]

        if f_df.is_empty() and not chart_dates:
            return {"error": f"Symbol {symbol_str} not found in database"}, 404

        ex_str_map = {
            'N': 'NYSE', 'A': 'AMEX', '9': 'NYSE Arca', 'P': 'NYSE Arca',
            'Q': 'NASDAQ', 'Z': 'Cboe BZX', 'B': 'NASDAQ BX', 'V': 'IEX',
            '3': 'OTC', 'F': 'Foreign / OTC',
        }
        sub_str_map = {
            'ADR': 'ADR (American Depositary Receipt)',
            'COE': 'Common Stock (COE)',
            'COMMON': 'Common Stock',
            'EQUITY': 'Equity Security',
            'PRF': 'Preferred Stock',
            'UIT': 'Unit Investment Trust (UIT)',
            'CEF': 'Closed-End Fund (CEF)',
            'ETF': 'Exchange-Traded Fund (ETF)',
            'ETN': 'Exchange-Traded Note (ETN)',
            'MUTUAL_FUND': 'Mutual Fund',
            'MMF': 'Money Market Fund',
            'OEF': 'Open-End Fund (OEF)',
            'INDEX': 'Index / Benchmark',
        }
        freq_map = {1: 'Annual', 2: 'Semi-Annual', 4: 'Quarterly', 12: 'Monthly'}

        stats = {
            "symbol": symbol_str,
            "exchange": "N/A",
            "asset_type": "N/A",
            "latest_close": chart_prices[-1] if chart_prices else "N/A",
            "pe_ratio": "N/A",
            "eps": "N/A",
            "div_yield": "N/A",
            "div_freq": "N/A",
            "volume_10d": "N/A",
            "volume_1yr": "N/A",
            "first_date": chart_dates[0] if chart_dates else "N/A",
            "last_date": chart_dates[-1] if chart_dates else "N/A",
            "total_days": len(chart_dates),
            "chart_dates": chart_dates,
            "chart_prices": chart_prices,
        }
        if not f_df.is_empty():
            row = f_df.sort('day').row(-1, named=True)
            ex_v = row.get('reference.exchange')
            sub_v = row.get('assetSubType')
            stats['exchange'] = ex_str_map.get(str(ex_v), str(ex_v)) if ex_v else 'N/A'
            stats['asset_type'] = sub_str_map.get(str(sub_v), str(sub_v)) if sub_v else 'N/A'
            if row.get('quote.closePrice') is not None:
                stats['latest_close'] = round(float(row['quote.closePrice']), 2)
            if row.get('fundamental.peRatio') is not None:
                stats['pe_ratio'] = round(float(row['fundamental.peRatio']), 2)
            if row.get('fundamental.eps') is not None:
                stats['eps'] = round(float(row['fundamental.eps']), 2)
            if row.get('fundamental.divYield') is not None:
                stats['div_yield'] = f"{round(float(row['fundamental.divYield']), 2)}%"
            if row.get('fundamental.divFreq') is not None and int(row['fundamental.divFreq']) > 0:
                dfq = int(row['fundamental.divFreq'])
                stats['div_freq'] = freq_map.get(dfq, f"Code {dfq}")
            if row.get('fundamental.avg10DaysVolume') is not None:
                stats['volume_10d'] = f"{round(float(row['fundamental.avg10DaysVolume']) / 1e6, 2)}M"
            if row.get('fundamental.avg1YearVolume') is not None:
                stats['volume_1yr'] = f"{round(float(row['fundamental.avg1YearVolume']) / 1e6, 2)}M"
        return stats
    except Exception as e:
        return {"error": str(e)}, 500

from interface.libs.lib_logs import LOGS_DIR, get_cron_pipeline_matrix, get_symbol_change_logs, get_system_error_logs

@bp.route('/dashboard')
def dashboard():
    return render_template('pages/dashboard.html')

@bp.route('/logs')
def logs():
    cron_matrix = get_cron_pipeline_matrix()
    symbol_logs = get_symbol_change_logs(months_limit=6)
    error_logs = get_system_error_logs()
    return render_template('pages/logs.html', cron_matrix=cron_matrix, symbol_logs=symbol_logs, error_logs=error_logs)

@bp.route('/api/logs/clear-cron-log', methods=['POST'])
def clear_cron_log():
    temp_cron_file = os.path.join(LOGS_DIR, 'temp_cron_log.log')
    tmp_clear_file = os.path.join(LOGS_DIR, f'temp_cron_log.{os.getpid()}.tmp')
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(tmp_clear_file, 'wb') as f:
            f.write(b'')
        os.replace(tmp_clear_file, temp_cron_file)
    except Exception as e:
        if os.path.exists(tmp_clear_file):
            try:
                os.remove(tmp_clear_file)
            except Exception:
                pass
        print(f"Error clearing cron log: {e}")
        if 'text/html' not in request.headers.get('Accept', ''):
            return jsonify({'status': 'error', 'message': str(e)}), 500
    if 'text/html' in request.headers.get('Accept', ''):
        return redirect('/logs')
    return jsonify({'status': 'success'})

@bp.route('/api/diagnostics/ping')
def api_diagnostics_ping():
    from logic.lib_clients import ping_all_api_clients
    res = ping_all_api_clients()
    return jsonify(res)

@bp.route('/paper')
def paper():
    from interface.libs.lib_paper import get_paper_trading_summary
    data = get_paper_trading_summary()
    return render_template('pages/paper_trading.html', data=data)


@bp.route('/api/paper/stats')
def api_paper_stats():
    from interface.libs.lib_paper import get_paper_trading_summary
    data = get_paper_trading_summary()
    return jsonify(data)


@bp.route('/api/paper/reset', methods=['POST'])
def api_paper_reset():
    from strategies.gill_01_paper_runner import reset_paper_account
    res = reset_paper_account()
    return jsonify(res)


@bp.route('/api/paper/trigger-tick', methods=['POST'])
def api_paper_trigger_tick():
    from strategies.gill_01_paper_runner import run_paper_tick
    now_dt = datetime.now()
    d_str = now_dt.strftime('%Y-%m-%d')
    t_str = now_dt.strftime('%H:%M')
    res = run_paper_tick(d_str, t_str)
    return jsonify(res)


@bp.route('/settings')
def settings():
    token_status = get_schwab_token_status()
    return render_template('pages/settings.html', token_status=token_status)


@bp.route('/update-token', methods=['POST'])
def update_token_upload():
    """Tailscale-protected atomic tokens.db upload endpoint (replaces obsolete Docker token-hub)."""
    uploaded = request.files.get('file')
    if uploaded is None:
        return jsonify({"status": "error", "message": "Missing 'file' upload"}), 400
    try:
        res = install_tokens_db(uploaded.read())
        return jsonify(res)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


DOCS_SITE_DIR = Path(__file__).resolve().parent / 'cache' / 'docs_site'


@bp.route('/docs')
def docs_root_redirect():
    return redirect('/docs/')


@bp.route('/docs/')
@bp.route('/docs/<path:subpath>')
def docs_site(subpath: str = ''):
    if not DOCS_SITE_DIR.exists():
        abort(404, description="Documentation site not built yet. Run `.venv/bin/mkdocs build`.")
    clean = subpath.strip('/')
    if not clean:
        return send_from_directory(DOCS_SITE_DIR, 'index.html')
    candidate = (DOCS_SITE_DIR / clean).resolve()
    if not str(candidate).startswith(str(DOCS_SITE_DIR.resolve())):
        abort(403)
    if candidate.is_dir():
        idx_rel = f"{clean}/index.html"
        if (DOCS_SITE_DIR / idx_rel).is_file():
            if not subpath.endswith('/'):
                return redirect(f"/docs/{clean}/")
            return send_from_directory(DOCS_SITE_DIR, idx_rel)
    if candidate.is_file():
        return send_from_directory(DOCS_SITE_DIR, clean)
    abort(404)





