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
    import math
    import polars as pl
    from logic.DataCatalog import DataCatalog

    symbol_str = str(symbol).upper().strip()
    range_param = str(request.args.get('range', '1Y')).upper().strip()
    if range_param not in ('1D', '5D', '1M', '6M', '1Y', '5Y', 'ALL'):
        range_param = '1Y'

    cat = DataCatalog(DataManager.data_path)
    try:
        p = cat.paths()
        f_df = cat.fundamentals(ident=symbol_str)
        u_df = cat.universe_1d(ident=symbol_str)

        bars_path = p['historic_daily'] / 'bars_1d.parquet'
        all_bars = pl.DataFrame()
        if bars_path.exists():
            all_bars = (
                pl.scan_parquet(bars_path)
                .filter((pl.col('ident') == symbol_str) & pl.col('close').is_not_null())
                .select(['day', 'high', 'low', 'close', 'volume'])
                .collect()
                .sort('day')
            )

        # Count distinct 5m days available for this ticker (fast monthly/staging check via latest/recent or quotes count)
        days_5m_count = 0
        try:
            q_days = cat.quotes(vars=['quote.mark'], ident=symbol_str, rth=False)
            if not q_days.is_empty():
                days_5m_count = int(q_days.filter(pl.col('quote.mark').is_not_null())['day'].n_unique())
        except Exception:
            q_days = pl.DataFrame()

        chart_dates, chart_prices = [], []
        data_source = "1d Historic Daily"
        today_dt = datetime.now().date()

        if range_param in ('1D', '5D', '1M'):
            lookback_days = {'1D': 7, '5D': 10, '1M': 35}[range_param]
            s_5m = (today_dt - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
            q_sub = (
                q_days.filter((pl.col('day') >= datetime.strptime(s_5m, '%Y-%m-%d').date()) & (pl.col('time') >= '09:30') & (pl.col('time') <= '16:00') & (pl.col('day').dt.weekday() <= 5))
                if not q_days.is_empty() else pl.DataFrame()
            )
            q_sub = q_sub.filter(pl.col('quote.mark').is_not_null()) if not q_sub.is_empty() else q_sub
            if not q_sub.is_empty():
                if range_param == '1D':
                    last_5m_day = q_sub['day'].max()
                    q_sub = q_sub.filter(pl.col('day') == last_5m_day)
                elif range_param == '5D':
                    uniq_d = sorted(q_sub['day'].unique().to_list())[-5:]
                    q_sub = q_sub.filter(pl.col('day').is_in(uniq_d))
                q_sub = q_sub.sort('ts')
                chart_dates = [t.strftime('%Y-%m-%d %H:%M') for t in q_sub['ts'].to_list()]
                chart_prices = [round(float(v), 4) for v in q_sub['quote.mark'].to_list()]
                data_source = "5m Intraday"

        if not chart_dates and not all_bars.is_empty():
            b_sub = all_bars
            cutoff_map = {'1D': 7, '5D': 10, '1M': 35, '6M': 183, '1Y': 366, '5Y': 1827}
            if range_param in cutoff_map:
                last_b_day = all_bars['day'].max()
                c_dt = last_b_day - timedelta(days=cutoff_map[range_param])
                b_sub = all_bars.filter(pl.col('day') >= c_dt)
            chart_dates = [d.strftime('%Y-%m-%d') for d in b_sub['day'].to_list()]
            chart_prices = [round(float(v), 4) for v in b_sub['close'].to_list()]
            data_source = "1d Historic Daily"

        if not chart_dates and not f_df.is_empty() and 'quote.closePrice' in f_df.columns:
            valid_c = f_df.filter(pl.col('quote.closePrice').is_not_null()).sort('day')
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
            if val is None or val <= 0:
                return 'N/A'
            if val >= 1e6:
                return f"{val / 1e6:.2f}M"
            if val >= 1e3:
                return f"{val / 1e3:.1f}K"
            return f"{int(val)}"

        def _fmt_cap(val):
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
        elif f_row.get('quote.closePrice') is not None:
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
                    p1d = cat.panel_1d(['close'], start=s_1y, idents=[symbol_str], adjust='total_return')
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
            "range": range_param,
            "data_source": data_source,
            "first_date": first_1d,
            "last_date": last_1d,
            "total_days": total_1d_days,
            "days_5m": days_5m_count,
            "metrics": metrics,
            "chart_dates": chart_dates,
            "chart_prices": chart_prices,
        }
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





