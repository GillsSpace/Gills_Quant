import os

from flask import Blueprint, jsonify, redirect, request
import polars as pl

from interface.libs.lib_logs import LOGS_DIR
from interface.libs.lib_ticker import get_ticker_stats_payload
from logic.DataManager import DataManager
from logic.DataReader import DataReader
from logic.lib_clients import (
    get_schwab_auth_url,
    get_schwab_token_status,
    install_tokens_db,
    ping_all_api_clients,
    refresh_schwab_tokens,
)

bp = Blueprint('api', __name__, url_prefix='/api')


@bp.route('/get-last-pull', methods=['GET'])
def get_last_pull():
    """Return the latest 5-minute quote snapshot serialized as split-oriented JSON.

    Returns
    -------
    str or tuple[dict, int]
        Split-oriented JSON string on success, or an error dict with HTTP 404/500.

    Notes
    -----
    [AI written]
    """
    try:
        snap = DataReader.return_latest_schwab_5m(fmt='polars')
        if snap.is_empty():
            return {"status": "error", "message": "No data found in Lakehouse"}, 404
        drop_cols = [c for c in ('day', 'time', 'ts', 'is_backfilled') if c in snap.columns]
        pdf = snap.drop(drop_cols).to_pandas().set_index('ident').dropna(how='all')
        return pdf.to_json(orient='split')
    except Exception as e:
        return {"status": "error", "message": str(e)}, 500


@bp.route('/get-filtered-data', methods=['GET', 'POST'])
def get_filtered_data():
    """Query filtered 5-minute Schwab quote slices via query parameters or JSON body.

    Returns
    -------
    str or tuple[dict, int]
        Split-oriented JSON string of the matching rows, or an error dict with HTTP 400/500.

    Notes
    -----
    [AI written]
    """
    try:
        params = (request.get_json(silent=True) or {}) if request.method == 'POST' else request.args

        def _parse(keys):
            """Extract and normalize the first matching list/CSV parameter value.

            Parameters
            ----------
            keys : list[str]
                Candidate query or JSON keys checked in priority order.

            Returns
            -------
            list[str] or None
                Parsed list of non-empty string values, or ``None`` if no key matched.

            Notes
            -----
            [AI written]
            """
            for k in keys:
                val = params.get(k)
                if val is not None:
                    if isinstance(val, list):
                        return val
                    if isinstance(val, str):
                        return [v.strip() for v in val.split(',') if v.strip()]
                    return [str(val)]
            return None

        days = _parse(['day', 'days'])
        times = _parse(['time', 'times'])
        idents = _parse(['ident', 'idents', 'symbol', 'symbols', 'ticker', 'tickers'])
        qvars = _parse(['var', 'vars', 'variable', 'variables', 'qVar', 'qVars'])
        start_d = min(days) if days else None
        end_d = max(days) if days else None

        q_df = DataReader.return_schwab_5m(vars=qvars, ident=idents, start=start_d, end=end_d, fmt='polars')
        if days and not q_df.is_empty():
            q_df = q_df.filter(pl.col('day').dt.to_string('%Y-%m-%d').is_in(days))
        if times and not q_df.is_empty():
            q_df = q_df.filter(pl.col('time').is_in(times))
        if q_df.is_empty():
            return {"status": "error", "message": "Requested slice not found in Lakehouse"}, 400
        if days and len(days) == 1 and times and len(times) == 1:
            drop_c = [c for c in ('day', 'time', 'ts', 'is_backfilled') if c in q_df.columns]
            pdf = q_df.drop(drop_c).to_pandas().set_index('ident').dropna(how='all')
            return pdf.to_json(orient='split')
        return q_df.to_pandas().to_json(orient='split')
    except Exception as e:
        return {"status": "error", "message": str(e)}, 500


# ============================================================================
# SCHWAB TOKEN MANAGEMENT API (Laptop /settings UI & Script Sync)
# ============================================================================

@bp.route('/token/status', methods=['GET'])
def api_token_status():
    """Return read-only Schwab OAuth token validity and expiration metadata as JSON.

    Returns
    -------
    Response
        Flask JSON response containing the dict from ``get_schwab_token_status()``.

    Notes
    -----
    [AI written]
    """
    return jsonify(get_schwab_token_status())


@bp.route('/token/auth-url', methods=['GET'])
def api_token_auth_url():
    """Generate and return the Schwab OAuth2 login URL for the given callback URI.

    Returns
    -------
    Response or tuple[Response, int]
        JSON response containing ``auth_url`` and ``callback_url``, or HTTP 500 error JSON.

    Notes
    -----
    [AI written]
    """
    callback = request.args.get('callback_url', 'https://127.0.0.1')
    try:
        return jsonify(get_schwab_auth_url(callback))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@bp.route('/token/refresh', methods=['POST'])
def api_token_refresh():
    """Exchange a pasted Schwab redirect URL/code or force an access-token refresh.

    Returns
    -------
    Response or tuple[Response, int]
        JSON result from ``refresh_schwab_tokens``, or HTTP 400 error JSON on failure.

    Notes
    -----
    [AI written]
    """
    body = request.get_json(silent=True) or {}
    redirect_url = body.get('redirect_url')
    try:
        res = refresh_schwab_tokens(redirect_url_or_code=redirect_url)
        return jsonify(res)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@bp.route('/token/upload', methods=['POST'])
def api_token_upload():
    """Validate and atomically install an uploaded SQLite ``tokens.db`` file.

    Returns
    -------
    Response or tuple[Response, int]
        JSON install result on success, or HTTP 400 error JSON if missing or invalid.

    Notes
    -----
    [AI written]
    """
    uploaded = request.files.get('file')
    if uploaded is None:
        return jsonify({"status": "error", "message": "Missing 'file' upload"}), 400
    try:
        raw_bytes = uploaded.read()
        res = install_tokens_db(raw_bytes)
        return jsonify(res)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@bp.route('/ticker/<path:symbol>')
def get_ticker_stats(symbol):
    """Return chart series and summary metrics for a single ticker symbol.

    Parameters
    ----------
    symbol : str
        Ticker symbol extracted from the URL path (supports slash preferred/class tickers).

    Returns
    -------
    tuple[dict, int]
        JSON payload and HTTP status code from ``get_ticker_stats_payload``.

    Notes
    -----
    [AI written]
    """
    range_param = request.args.get('range', '1Y')
    try:
        payload, status_code = get_ticker_stats_payload(symbol, range_param=range_param)
        return payload, status_code
    except Exception as e:
        return {"error": str(e)}, 500


@bp.route('/logs/clear-cron-log', methods=['POST'])
def clear_cron_log():
    """Atomically truncate ``logs/temp_cron_log.log`` and redirect or return JSON status.

    Returns
    -------
    Response or tuple[Response, int]
        Redirect to ``/logs`` for HTML clients, or JSON status response for API callers.

    Notes
    -----
    [AI written]
    """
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


@bp.route('/diagnostics/ping')
def api_diagnostics_ping():
    """Ping Schwab, Alpaca, and SEC EDGAR APIs and return combined health JSON.

    Returns
    -------
    Response
        Flask JSON response containing latency and status results from ``ping_all_api_clients()``.

    Notes
    -----
    [AI written]
    """
    return jsonify(ping_all_api_clients())
