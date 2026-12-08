from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, redirect, render_template, send_from_directory

from interface.libs.lib_dash import get_dashboard_stats
from interface.libs.lib_logs import get_cron_pipeline_matrix, get_symbol_change_logs, get_system_error_logs
from interface.libs.lib_metrics import get_parquet_database_info
from interface.libs.lib_paper import get_paper_trading_summary
from logic.lib_clients import get_schwab_refresh_token_expiry_display, get_schwab_token_status
from logic.lib_time import now_et

bp = Blueprint('main', __name__)


@bp.route('/')
def home():
    token_str = get_schwab_refresh_token_expiry_display()
    stats = get_dashboard_stats()
    return render_template('pages/home.html', tokens=token_str, stats=stats)


def compute_fundamental_status(day_str, fundamentals_collected):
    if fundamentals_collected:
        return {'label': 'Collected (04:00 AM)', 'color': 'var(--accent-emerald)'}

    now = now_et()
    try:
        target_date = datetime.strptime(str(day_str), '%Y-%m-%d').date()
        today_date = now.date()

        if today_date < target_date:
            return {'label': 'Pending (04:00 AM)', 'color': 'var(--card-sub-color)'}
        if today_date == target_date:
            if (now.hour * 60 + now.minute) < 4 * 60:
                return {'label': 'Pending (04:00 AM)', 'color': 'var(--card-sub-color)'}
            return {'label': 'Failed / Missing', 'color': '#ef4444'}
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


@bp.route('/dashboard')
def dashboard():
    return redirect('/')


@bp.route('/logs')
def logs():
    cron_matrix = get_cron_pipeline_matrix()
    symbol_logs = get_symbol_change_logs(months_limit=6)
    error_logs = get_system_error_logs()
    return render_template('pages/logs.html', cron_matrix=cron_matrix, symbol_logs=symbol_logs, error_logs=error_logs)


@bp.route('/paper')
def paper():
    data = get_paper_trading_summary()
    return render_template('pages/paper_trading.html', data=data)


@bp.route('/settings')
def settings():
    token_status = get_schwab_token_status()
    return render_template('pages/settings.html', token_status=token_status)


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
    base_dir = DOCS_SITE_DIR.resolve()
    candidate = (DOCS_SITE_DIR / clean).resolve()
    if not candidate.is_relative_to(base_dir):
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
