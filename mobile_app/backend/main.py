import math
import re
import sys
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import polars as pl
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from logic.DataReader import DataReader
from logic.lib_clients import install_tokens_db, ping_all_api_clients
from logic.lib_files import get_config, read_status
from logic.lib_time import ET_TZ, now_et
from token_service import (
    get_auth_url,
    get_token_status,
    perform_token_update,
)

cfg = get_config(ROOT_DIR)
ts_host = cfg.get("tailscale_hostname", "localhost")
pwa_port = cfg.get("mobile_pwa_port", 8001)
allowed_origins = [
    f"https://{ts_host}:{pwa_port}",
    f"https://{ts_host}",
    f"http://127.0.0.1:{pwa_port}",
    f"http://localhost:{pwa_port}",
]

app = FastAPI(
    title="Gills Schwab Token Update Mobile API",
    description="Mobile backend API for updating Charles Schwab OAuth tokens.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class UpdateTokenRequest(BaseModel):
    redirect_url: Optional[str] = None


@app.get("/api/status")
def status_endpoint():
    """Return current Schwab OAuth token status metadata for the mobile PWA.

    Returns
    -------
    dict
        Token validity, countdowns, and preview strings from ``get_token_status()``.

    Notes
    -----
    [AI written]
    """
    return get_token_status()


@app.get("/api/auth-url")
def auth_url_endpoint(callback_url: str = "https://127.0.0.1"):
    """Generate and return the Schwab OAuth2 authorization URL.

    Parameters
    ----------
    callback_url : str, optional
        Redirect URI encoded into the OAuth authorization URL.

    Returns
    -------
    dict
        Dictionary containing ``auth_url`` and ``callback_url``.

    Notes
    -----
    [AI written]
    """
    try:
        return get_auth_url(callback_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/update-tokens")
def update_tokens_endpoint(req: UpdateTokenRequest = UpdateTokenRequest()):
    """Exchange a pasted redirect URL/code or force an access-token refresh.

    Parameters
    ----------
    req : UpdateTokenRequest, optional
        Request body carrying optional ``redirect_url`` for full OAuth exchange.

    Returns
    -------
    dict
        Update status payload returned by ``perform_token_update``.

    Notes
    -----
    [AI written]
    """
    try:
        return perform_token_update(req.redirect_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/update-token")
async def update_token(file: UploadFile = File(...)):
    """Validate and atomically install an uploaded SQLite ``tokens.db`` file.

    Parameters
    ----------
    file : UploadFile
        Multipart upload containing the replacement ``tokens.db`` SQLite binary.

    Returns
    -------
    dict
        Install confirmation and refreshed token status from ``install_tokens_db``.

    Notes
    -----
    [AI written]
    """
    try:
        raw_bytes = await file.read()
        return install_tokens_db(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


_ROUTINE_TICK_RE = re.compile(
    r"^Running Gill Master Service for \d{4}-\d{2}-\d{2} at \d{2}:\d{2} ET \(\d+\.\d+ seconds\)$"
)


def _clean_val(val: Any) -> Any:
    """Convert non-JSON-finite floats and date/datetime objects to JSON-safe values.

    Parameters
    ----------
    val : Any
        Scalar value extracted from status JSON or Polars query results.

    Returns
    -------
    Any
        JSON-serializable value, with ``NaN``/``Inf`` mapped to ``None`` and dates ISO-formatted.

    Notes
    -----
    [AI written]
    """
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return val


def _tail_lines(path: Path, n: int) -> list[str]:
    """Read up to the last ``n`` non-empty stripped lines from a text log file.

    Parameters
    ----------
    path : Path
        Path to the log file to read.
    n : int
        Maximum number of trailing non-empty lines to return.

    Returns
    -------
    list[str]
        Trailing stripped lines from ``path``, or an empty list if missing or unreadable.

    Notes
    -----
    [AI written]
    """
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.strip() for ln in deque(f, maxlen=n) if ln.strip()]
    except Exception:
        return []


def _collect_recent_events() -> list[dict[str, str]]:
    """Aggregate recent symbol error, universe change, and non-routine cron log events.

    Returns
    -------
    list[dict[str, str]]
        Newest-first list of event dicts containing ``source``, ``level``, and ``text``.

    Notes
    -----
    [AI written]
    """
    logs_dir = ROOT_DIR / "logs"
    events: list[dict[str, str]] = []
    cur_month = now_et().strftime("%m_%Y")

    for ln in _tail_lines(logs_dir / f"symbol_errors__{cur_month}.log", 3):
        events.append({"source": "SYMBOLS", "level": "warn", "text": ln})

    for ln in _tail_lines(logs_dir / f"universe_change__{cur_month}.log", 3):
        events.append({"source": "UNIVERSE", "level": "info", "text": ln})

    cron_lines = [ln for ln in _tail_lines(logs_dir / "temp_cron_log.log", 300) if not _ROUTINE_TICK_RE.match(ln)]
    for ln in cron_lines[-12:]:
        lvl = "error" if any(k in ln.lower() for k in ("error", "fail", "traceback", "exception")) else "info"
        if "completed" in ln.lower() or "updated" in ln.lower():
            lvl = "success" if lvl == "info" else lvl
        events.append({"source": "CRON", "level": lvl, "text": ln})

    return list(reversed(events))


@app.get("/api/system-health")
def system_health_endpoint():
    """Return read-only lakehouse status, cron pipeline state, and recent server events.

    Returns
    -------
    dict
        Health classification, freshness lag, universe/disk metrics, cron states, and recent events.

    Notes
    -----
    [AI written]
    """
    st = read_status() or {}
    last_pull_str = st.get("last_qvar_pull_time")
    minutes_ago: int | None = None
    health = "Unknown"

    if last_pull_str:
        try:
            dt_pull = datetime.strptime(str(last_pull_str)[:16], "%Y-%m-%d %H:%M").replace(tzinfo=ET_TZ)
            minutes_ago = max(0, int((now_et() - dt_pull).total_seconds() // 60))
            if minutes_ago <= 15:
                health = "Healthy"
            elif minutes_ago <= 60:
                health = "Out of Date"
            else:
                health = "Stale"
        except Exception:
            health = "Unknown"

    return {
        "health": health,
        "minutes_ago": minutes_ago,
        "last_qvar_pull_time": last_pull_str,
        "status_date": st.get("status_date"),
        "last_updated_at": st.get("last_updated_at"),
        "u00_symbols_count": st.get("u00_symbols_count", 0),
        "u00_asset_breakdown": st.get("u00_asset_breakdown", {}),
        "lakehouse_active_days_count": st.get("lakehouse_active_days_count", 0),
        "lakehouse_disk_size_mb": _clean_val(st.get("lakehouse_disk_size_mb", 0)),
        "edgar_filings_symbols_today": st.get("edgar_filings_symbols_today", 0),
        "edgar_filings_symbols_yesterday": st.get("edgar_filings_symbols_yesterday", 0),
        "cron_status": st.get("cron_status", {}),
        "recent_events": _collect_recent_events(),
    }


@app.get("/api/ping")
def ping_endpoint():
    """Run live latency pings against Schwab, Alpaca, and SEC EDGAR APIs.

    Returns
    -------
    dict
        Combined API status and latency report returned by ``ping_all_api_clients()``.

    Notes
    -----
    [AI written]
    """
    try:
        return ping_all_api_clients()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/quote/{symbol:path}")
def quote_endpoint(symbol: str):
    """Return latest 5m quote snapshot enriched with recent TradingView and Schwab fundamentals.

    Parameters
    ----------
    symbol : str
        Ticker symbol extracted from the URL path (supports slash preferred/class symbols).

    Returns
    -------
    dict
        JSON payload containing ``symbol``, ``ts``, ``description``, ``price``, ``meta``, ``fundamentals``, and ``etf`` fields.

    Notes
    -----
    [AI written]
    """
    sym = symbol.strip().upper()
    if not sym:
        raise HTTPException(status_code=400, detail="Symbol is required")

    snap = DataReader.return_latest_schwab_5m(fmt="polars")
    row_df = snap.filter(pl.col("ident") == sym) if not snap.is_empty() else pl.DataFrame()
    if row_df.is_empty():
        raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not found in latest 5m snapshot")
    q = row_df.row(0, named=True)

    lookback_start = (now_et().date() - timedelta(days=30)).isoformat()
    tv_row: dict[str, Any] = {}
    try:
        tv_df = DataReader.return_tradingview_1d(ident=sym, start=lookback_start, fmt="polars")
        if not tv_df.is_empty():
            tv_row = tv_df.sort("day", descending=True).row(0, named=True)
    except Exception:
        tv_row = {}

    f_row: dict[str, Any] = {}
    try:
        f_df = DataReader.return_schwab_1d(ident=sym, start=lookback_start, fmt="polars")
        if not f_df.is_empty():
            f_row = f_df.sort("day", descending=True).row(0, named=True)
    except Exception:
        f_row = {}

    return {
        "symbol": sym,
        "ts": _clean_val(q.get("ts")),
        "description": _clean_val(f_row.get("reference.description")),
        "price": {
            "mark": _clean_val(q.get("quote.mark")),
            "last": _clean_val(q.get("quote.lastPrice")),
            "net_change": _clean_val(q.get("quote.netChange")),
            "net_pct": _clean_val(q.get("quote.netPercentChange")),
            "bid": _clean_val(q.get("quote.bidPrice")),
            "ask": _clean_val(q.get("quote.askPrice")),
            "open": _clean_val(q.get("quote.openPrice")),
            "high": _clean_val(q.get("quote.highPrice")),
            "low": _clean_val(q.get("quote.lowPrice")),
            "volume": _clean_val(q.get("quote.totalVolume")),
            "extended_mark": _clean_val(q.get("extended.mark")),
            "security_status": _clean_val(q.get("quote.securityStatus")),
        },
        "meta": {
            "type": _clean_val(tv_row.get("type")),
            "subtype": _clean_val(tv_row.get("subtype")),
            "exchange": _clean_val(tv_row.get("exchange") or f_row.get("reference.exchange")),
            "sector": _clean_val(tv_row.get("sector")),
            "industry": _clean_val(tv_row.get("industry")),
            "country": _clean_val(tv_row.get("country")),
            "brand": _clean_val(tv_row.get("brand")),
            "is_primary": _clean_val(tv_row.get("is_primary")),
        },
        "fundamentals": {
            "market_cap": _clean_val(tv_row.get("market_cap_basic")),
            "avg_vol_30d": _clean_val(tv_row.get("average_volume_30d_calc")),
            "float_shares": _clean_val(tv_row.get("float_shares_outstanding")),
            "float_pct": _clean_val(tv_row.get("float_shares_percent_current")),
            "pe_ratio": _clean_val(f_row.get("fundamental.peRatio")),
            "pe_fwd": _clean_val(tv_row.get("price_earnings_fwd")),
            "ev_ebitda_fwd": _clean_val(tv_row.get("enterprise_value_ebitda_fwd")),
            "div_yield": _clean_val(f_row.get("fundamental.divYield")),
            "eps": _clean_val(f_row.get("fundamental.eps")),
            "next_earnings": _clean_val(tv_row.get("earnings_release_next_date")),
            "last_earnings": _clean_val(tv_row.get("earnings_release_date")),
            "price_target_1y": _clean_val(tv_row.get("price_target_1y")),
            "price_target_delta": _clean_val(tv_row.get("price_target_1y_delta")),
            "eps_forecast_fq": _clean_val(tv_row.get("earnings_per_share_forecast_next_fq")),
            "rev_forecast_fq": _clean_val(tv_row.get("revenue_forecast_next_fq")),
        },
        "etf": {
            "aum": _clean_val(tv_row.get("aum")),
            "nav": _clean_val(tv_row.get("nav")),
            "nav_discount_premium": _clean_val(tv_row.get("nav_discount_premium")),
            "expense_ratio": _clean_val(tv_row.get("expense_ratio")),
            "fund_flows_1m": _clean_val(tv_row.get("fund_flows.1M")),
        },
    }


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        """Serve built React PWA static assets with SPA fallback to ``index.html``.

        Parameters
        ----------
        full_path : str
            Requested path relative to ``frontend/dist``.

        Returns
        -------
        FileResponse
            Matching static asset or ``index.html`` for client-side routes.

        Notes
        -----
        [AI written]
        """
        base_dir = FRONTEND_DIST.resolve()
        file_path = (FRONTEND_DIST / full_path).resolve()
        if file_path.is_relative_to(base_dir) and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
