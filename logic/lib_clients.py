import json
import os
import shutil
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import schwabdev as sd
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.requests import CorporateActionsRequest

from logic.lib_files import DEFAULT_CONFIG, get_config
from logic.lib_time import now_et


DEFAULT_TOKENS_DB = Path(__file__).resolve().parent.parent / 'secrets' / 'tokens.db'
DEFAULT_KEYS_FILE = Path(__file__).resolve().parent.parent / 'secrets' / 'keys.json'
SCHWAB_REFRESH_TOKEN_LIFETIME_SECONDS = 7 * 24 * 60 * 60
SCHWAB_REFRESH_THRESHOLD_SECONDS = 3630  # Matches schwabdev's 60.5-minute threshold


class SchwabTokenUnavailableError(RuntimeError):
    """Raised when the Schwab refresh token is missing, unreadable, or expired."""


def _load_keys(creds_file: str | Path | None = None) -> dict:
    """Load API credentials JSON from ``secrets/keys.json`` or an explicit path.

    Parameters
    ----------
    creds_file : str or Path or None, optional
        Path to the JSON credentials file; defaults to ``DEFAULT_KEYS_FILE``.

    Returns
    -------
    dict
        Parsed API credentials mapping.

    Notes
    -----
    [AI written]
    """
    c_path = Path(creds_file) if creds_file is not None else DEFAULT_KEYS_FILE
    with open(c_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _parse_utc_iso(val: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime.

    Parameters
    ----------
    val : str or None
        ISO-8601 timestamp string to parse.

    Returns
    -------
    datetime or None
        Parsed UTC-aware datetime, or ``None`` if empty or unparseable.

    Notes
    -----
    [AI written]
    """
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(val)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
    except Exception:
        return None


def _read_schwab_token_row(tokens_db: str | Path | None = None) -> dict:
    """Read Schwab OAuth token metadata from SQLite in read-only mode.

    Parameters
    ----------
    tokens_db : str or Path or None, optional
        Path to ``tokens.db``; defaults to ``DEFAULT_TOKENS_DB``.

    Returns
    -------
    dict
        Token existence, error diagnostics, raw tokens, and computed validity/countdown fields.

    Notes
    -----
    Never opens a write transaction or triggers interactive authentication.
    [AI written]
    """
    db_path = Path(tokens_db) if tokens_db is not None else DEFAULT_TOKENS_DB
    if not db_path.exists():
        return {"exists": False, "db_path": db_path, "error_kind": "missing", "error": f"Token database not found at {db_path}"}

    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        row = conn.execute(
            "SELECT access_token_issued, refresh_token_issued, access_token, refresh_token, expires_in FROM schwabdev LIMIT 1"
        ).fetchone()
    except Exception as e:
        return {"exists": True, "db_path": db_path, "error_kind": "read_error", "error": str(e)}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if not row or not row[3] or not row[1]:
        return {"exists": True, "db_path": db_path, "error_kind": "empty", "error": "No Schwab refresh token stored in database"}

    at_issued_str, rt_issued_str, at_val, rt_val, expires_in = row
    rt_issued = _parse_utc_iso(rt_issued_str)
    if rt_issued is None:
        return {
            "exists": True,
            "db_path": db_path,
            "error_kind": "invalid_timestamp",
            "error": f"Invalid refresh_token_issued timestamp ({rt_issued_str})",
            "refresh_token_issued": rt_issued_str,
        }

    now = datetime.now(timezone.utc)
    at_issued = _parse_utc_iso(at_issued_str)
    at_lifetime = int(expires_in) if expires_in else 1800
    at_remaining_sec = max(0, int(at_lifetime - (now - at_issued).total_seconds())) if at_issued else 0
    rt_raw_sec = ((rt_issued + timedelta(seconds=SCHWAB_REFRESH_TOKEN_LIFETIME_SECONDS)) - now).total_seconds()

    return {
        "exists": True,
        "db_path": db_path,
        "error_kind": None,
        "error": None,
        "access_token_issued": at_issued_str,
        "refresh_token_issued": rt_issued_str,
        "access_token": at_val,
        "refresh_token": rt_val,
        "at_remaining_sec": at_remaining_sec,
        "at_valid": at_remaining_sec > 60,
        "rt_raw_sec": rt_raw_sec,
        "rt_remaining_sec": max(0, int(rt_raw_sec)),
        "rt_valid": rt_raw_sec >= SCHWAB_REFRESH_THRESHOLD_SECONDS,
    }


def _format_rt_expiry_display(info: dict) -> str:
    """Format a human-readable Schwab refresh-token expiry string for dashboard display.

    Parameters
    ----------
    info : dict
        Token metadata dictionary returned by ``_read_schwab_token_row``.

    Returns
    -------
    str
        Formatted countdown or error status message.

    Notes
    -----
    [AI written]
    """
    if not info.get("exists"):
        return "Refresh token unavailable (tokens.db missing)"
    err_kind = info.get("error_kind")
    if err_kind == "read_error":
        return "Refresh token status unreadable"
    if err_kind == "empty":
        return "Refresh token not found in database"
    if err_kind == "invalid_timestamp":
        return "Refresh token timestamp invalid"

    rt_raw_sec = float(info.get("rt_raw_sec") or 0.0)
    if rt_raw_sec <= 0:
        return "Refresh token expired — re-authentication required"

    total_sec = int(rt_raw_sec)
    days, rem = divmod(total_sec, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    if days > 0:
        return f"Refresh token expires in: {days}d {hours}h {minutes}m"
    return f"Refresh token expires in: {hours}h {minutes}m"


def check_schwab_refresh_token(
    tokens_db: str | Path | None = None,
    min_remaining_seconds: int = SCHWAB_REFRESH_THRESHOLD_SECONDS,
) -> tuple[bool, str]:
    """Verify in read-only mode that a usable Schwab refresh token exists.

    Parameters
    ----------
    tokens_db : str or Path or None, optional
        Path to ``tokens.db``; defaults to ``DEFAULT_TOKENS_DB``.
    min_remaining_seconds : int, optional
        Minimum remaining token lifetime required to be considered valid.

    Returns
    -------
    tuple[bool, str]
        Pair of ``(is_valid, reason_message)``.

    Notes
    -----
    Prevents ``schwabdev`` from blocking on interactive ``input()`` prompts when expired.
    [AI written]
    """
    info = _read_schwab_token_row(tokens_db)
    if not info.get("exists") or info.get("error_kind"):
        if info.get("error_kind") == "read_error":
            return False, f"Failed to read token database: {info['error']}"
        return False, str(info.get("error") or "No Schwab refresh token stored in database")

    remaining_seconds = float(info["rt_raw_sec"])
    rt_issued_str = info["refresh_token_issued"]
    if remaining_seconds <= 0:
        return False, f"Schwab refresh token expired (issued {rt_issued_str})"
    if remaining_seconds < min_remaining_seconds:
        return (
            False,
            f"Schwab refresh token expiring soon ({int(remaining_seconds // 60)}m remaining; issued {rt_issued_str})",
        )

    return True, f"Valid ({remaining_seconds / 3600:.1f}h remaining)"


def get_schwab_refresh_token_expiry_display(tokens_db: str | Path | None = None) -> str:
    """Return a read-only countdown string for Schwab refresh-token expiration.

    Parameters
    ----------
    tokens_db : str or Path or None, optional
        Path to ``tokens.db``; defaults to ``DEFAULT_TOKENS_DB``.

    Returns
    -------
    str
        Human-readable expiration countdown or error status string.

    Notes
    -----
    [AI written]
    """
    return _format_rt_expiry_display(_read_schwab_token_row(tokens_db))


def create_client_schwab():
    """Create and return an authenticated ``schwabdev.Client`` without interactive prompts.

    Returns
    -------
    schwabdev.Client
        Configured Schwab API client backed by ``secrets/tokens.db``.

    Notes
    -----
    Raises ``SchwabTokenUnavailableError`` if the refresh token is missing, unreadable, or expiring.
    [AI re-factored]
    """
    tokens_db = DEFAULT_TOKENS_DB

    token_ok, reason = check_schwab_refresh_token(tokens_db)
    if not token_ok:
        raise SchwabTokenUnavailableError(reason)

    keys = _load_keys()

    def _reject_interactive_auth(_auth_url):
        """Abort interactive OAuth prompts inside headless service calls.

        Parameters
        ----------
        _auth_url : str
            Authorization URL supplied by ``schwabdev`` (unused).

        Returns
        -------
        None
            Always raises ``SchwabTokenUnavailableError``.

        Notes
        -----
        [AI written]
        """
        raise SchwabTokenUnavailableError("Interactive Schwab re-authentication required")

    return sd.Client(
        keys['schwab']['app_key'],
        keys['schwab']['app_secret'],
        tokens_db=str(tokens_db),
        call_on_auth=_reject_interactive_auth,
        open_browser_for_auth=False,
    )

def create_client_alpaca_corporate_actions() -> CorporateActionsClient:
    """Create an Alpaca ``CorporateActionsClient`` using credentials from ``secrets/keys.json``.

    Returns
    -------
    CorporateActionsClient
        Alpaca corporate-actions client configured with ``raw_data=True``.

    Notes
    -----
    [AI written]
    """
    keys = _load_keys()

    return CorporateActionsClient(
        keys['alpaca']['key'],
        keys['alpaca']['secret'],
        raw_data=True
    )

def test_client_schwab():
    """Fetch and print Schwab account details to standard output for manual verification.

    Returns
    -------
    None
        Prints formatted account JSON payloads to stdout.

    Notes
    -----
    [Wills]
    """
    client: sd.Client = create_client_schwab()
    accounts = client.account_details_all().json()
    print("Schwab Account Info:")
    for account in accounts:
        print(json.dumps(account, indent=4))

def ping_schwab_client():
    """Check Schwab API connectivity and measure round-trip latency.

    Returns
    -------
    dict
        Status payload containing ``status``, ``code``, ``latency_ms``, and ``message``.

    Notes
    -----
    [AI written]
    """
    st = time.time()
    try:
        c = create_client_schwab()
        res = c.account_details_all()
        lat = int((time.time() - st) * 1000)
        return {
            'status': 'ok',
            'code': res.status_code,
            'latency_ms': lat,
            'message': f"200 OK ({lat}ms)"
        }
    except Exception as e:
        return {'status': 'error', 'code': 500, 'latency_ms': 0, 'message': str(e)}

def ping_alpaca_client():
    """Check Alpaca corporate-actions API connectivity and measure latency.

    Returns
    -------
    dict
        Status payload containing ``status``, ``code``, ``latency_ms``, and ``message``.

    Notes
    -----
    [AI written]
    """
    st = time.time()
    try:
        ac = create_client_alpaca_corporate_actions()
        end_d = date.today()
        start_d = end_d - timedelta(days=7)
        ac.get_corporate_actions(CorporateActionsRequest(symbols=['AAPL'], start=start_d.isoformat(), end=end_d.isoformat()))
        lat = int((time.time() - st) * 1000)
        return {
            'status': 'ok',
            'code': 200,
            'latency_ms': lat,
            'message': f"Active ({lat}ms)"
        }
    except Exception as e:
        return {'status': 'error', 'code': 500, 'latency_ms': 0, 'message': str(e)}

def ping_edgar_client():
    """Check SEC EDGAR feed reachability and measure round-trip latency.

    Returns
    -------
    dict
        Status payload containing ``status``, ``code``, ``latency_ms``, and ``message``.

    Notes
    -----
    [AI written]
    """
    st = time.time()
    try:
        ua = get_config().get('sec_user_agent') or DEFAULT_CONFIG['sec_user_agent']
        headers = {'User-Agent': ua}
        url = 'https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=10-Q&count=10&output=atom'
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            lat = int((time.time() - st) * 1000)
            return {
                'status': 'ok',
                'code': resp.status,
                'latency_ms': lat,
                'message': f"200 OK ({lat}ms)"
            }
    except Exception as e:
        return {'status': 'error', 'code': 500, 'latency_ms': 0, 'message': str(e)}


def get_schwab_token_status(tokens_db: str | Path | None = None) -> dict:
    """Return detailed read-only access and refresh token status metadata.

    Parameters
    ----------
    tokens_db : str or Path or None, optional
        Path to ``tokens.db``; defaults to ``DEFAULT_TOKENS_DB``.

    Returns
    -------
    dict
        Token validity flags, expiry countdowns, previews, and display text for portal/PWA UIs.

    Notes
    -----
    [AI written]
    """
    info = _read_schwab_token_row(tokens_db)
    db_path = info["db_path"]
    if not info.get("exists"):
        return {"exists": False, "valid": False, "message": f"tokens.db not found at {db_path}"}
    err_kind = info.get("error_kind")
    if err_kind == "read_error":
        return {"exists": True, "valid": False, "error": info["error"]}
    if err_kind == "empty":
        return {"exists": True, "valid": False, "message": "No tokens stored in database"}
    if err_kind == "invalid_timestamp":
        return {"exists": True, "valid": False, "message": info["error"]}

    at_val = info["access_token"]
    rt_val = info["refresh_token"]
    at_valid = bool(info["at_valid"])
    rt_valid = bool(info["rt_valid"])

    return {
        "exists": True,
        "valid": bool(at_valid and rt_valid),
        "access_token_issued": info["access_token_issued"],
        "refresh_token_issued": info["refresh_token_issued"],
        "access_token_valid": at_valid,
        "access_token_expires_in": info["at_remaining_sec"],
        "refresh_token_valid": rt_valid,
        "refresh_token_expires_in": info["rt_remaining_sec"],
        "refresh_token_raw_expires_in": int(info["rt_raw_sec"]),
        "display": _format_rt_expiry_display(info),
        "access_token_preview": f"{at_val[:6]}...{at_val[-4:]}" if at_val and len(at_val) > 12 else "N/A",
        "refresh_token_preview": f"{rt_val[:6]}...{rt_val[-4:]}" if rt_val and len(rt_val) > 12 else "N/A",
    }


def get_schwab_auth_url(callback_url: str = "https://127.0.0.1", creds_file: str | Path | None = None) -> dict:
    """Generate the Schwab OAuth2 authorization URL for re-authentication.

    Parameters
    ----------
    callback_url : str, optional
        OAuth redirect URI registered with Schwab (default ``'https://127.0.0.1'``).
    creds_file : str or Path or None, optional
        Optional path to ``keys.json``; defaults to ``DEFAULT_KEYS_FILE``.

    Returns
    -------
    dict
        Dictionary containing ``auth_url`` and ``callback_url``.

    Notes
    -----
    [AI written]
    """
    keys = _load_keys(creds_file)
    app_key = keys['schwab']['app_key']
    url = f"https://api.schwabapi.com/v1/oauth/authorize?client_id={app_key}&redirect_uri={urllib.parse.quote(callback_url, safe='')}"
    return {"auth_url": url, "callback_url": callback_url}


def validate_tokens_sqlite_file(candidate_path: str | Path) -> tuple[bool, str]:
    """Validate that a candidate SQLite file is healthy and contains Schwab tokens.

    Parameters
    ----------
    candidate_path : str or Path
        Path to the SQLite ``tokens.db`` candidate file.

    Returns
    -------
    tuple[bool, str]
        Pair of ``(is_valid, reason_message)``.

    Notes
    -----
    Runs ``PRAGMA integrity_check`` and verifies a populated ``schwabdev`` refresh token row.
    [AI written]
    """
    p = Path(candidate_path)
    if not p.exists() or p.stat().st_size < 100:
        return False, "Uploaded file is empty or too small to be a valid SQLite database"
    conn = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
        integ = conn.execute("PRAGMA integrity_check").fetchone()
        if not integ or integ[0] != "ok":
            return False, f"SQLite integrity check failed: {integ}"
        row = conn.execute(
            "SELECT refresh_token_issued, access_token, refresh_token FROM schwabdev LIMIT 1"
        ).fetchone()
        if not row or not row[0] or not row[2]:
            return False, "Database missing `schwabdev` refresh_token record"
        return True, "OK"
    except Exception as e:
        return False, f"Invalid tokens.db SQLite file: {e}"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _cleanup_sqlite_sidecars(path: Path, include_main: bool = False) -> None:
    """Remove SQLite WAL/SHM/journal sidecars (and optionally the main file), ignoring errors."""
    targets = [path] if include_main else []
    targets.extend(Path(f"{path}{suffix}") for suffix in ("-wal", "-shm", "-journal"))
    for p in targets:
        try:
            if p.exists():
                p.unlink()
        except Exception:
            pass


def _checkpoint_sqlite_db(path: Path) -> None:
    """Flush WAL frames into the main SQLite file, switch to DELETE journal mode, and drop sidecars."""
    conn = None
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    _cleanup_sqlite_sidecars(path, include_main=False)


def install_tokens_db(
    source: bytes | str | Path,
    tokens_db: str | Path | None = None,
) -> dict:
    """Atomically validate and install a new ``secrets/tokens.db`` file.

    Parameters
    ----------
    source : bytes or str or Path
        Raw SQLite bytes or path to a source ``tokens.db`` file.
    tokens_db : str or Path or None, optional
        Destination path; defaults to ``DEFAULT_TOKENS_DB``.

    Returns
    -------
    dict
        Result payload with ``status`` and updated ``token_status``.

    Notes
    -----
    Validates integrity and checkpoints WAL frames on a sibling temp file, swaps via ``os.replace``, removes any stale ``.db.bak``/WAL sidecars, and clears token alert cooldowns.
    [AI written]
    """
    target = Path(tokens_db) if tokens_db is not None else DEFAULT_TOKENS_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tokens.upload.{os.getpid()}.{int(time.time() * 1000)}.tmp"

    try:
        if isinstance(source, (bytes, bytearray)):
            tmp_path.write_bytes(source)
        else:
            src_p = Path(source)
            if src_p.resolve() == target.resolve():
                ok, reason = validate_tokens_sqlite_file(target)
                if not ok:
                    raise ValueError(reason)
                from logic.lib_notifications import clear_ntfy_cooldown
                clear_ntfy_cooldown("schwab_token", "Gills Quant: Schwab Token Restored", "Schwab OAuth token verified.")
                return {"status": "Success", "token_status": get_schwab_token_status(target)}
            shutil.copy2(src_p, tmp_path)

        ok, reason = validate_tokens_sqlite_file(tmp_path)
        if not ok:
            raise ValueError(reason)

        _checkpoint_sqlite_db(tmp_path)
        os.replace(tmp_path, target)
        _cleanup_sqlite_sidecars(target, include_main=False)

        stale_bak = target.with_suffix(".db.bak")
        if stale_bak.exists():
            try:
                stale_bak.unlink()
            except Exception:
                pass

        from logic.lib_notifications import clear_ntfy_cooldown
        clear_ntfy_cooldown("schwab_token", "Gills Quant: Schwab Token Restored", "New Schwab OAuth token installed and verified.")
        return {"status": "Success", "token_status": get_schwab_token_status(target)}
    finally:
        _cleanup_sqlite_sidecars(tmp_path, include_main=True)


def refresh_schwab_tokens(
    redirect_url_or_code: str | None = None,
    tokens_db: str | Path | None = None,
    creds_file: str | Path | None = None,
) -> dict:
    """Exchange a Schwab OAuth redirect URL/code or refresh existing tokens atomically.

    Parameters
    ----------
    redirect_url_or_code : str or None, optional
        Redirect URL (or authorization code) for a full refresh-token exchange; ``None`` forces access-token refresh.
    tokens_db : str or Path or None, optional
        Destination ``tokens.db`` path; defaults to ``DEFAULT_TOKENS_DB``.
    creds_file : str or Path or None, optional
        Optional path to ``keys.json``; defaults to ``DEFAULT_KEYS_FILE``.

    Returns
    -------
    dict
        Result payload with ``updated``, ``status``, and refreshed ``token_status``.

    Notes
    -----
    Performs the exchange on a temporary SQLite copy before installing via ``install_tokens_db``.
    [AI written]
    """
    target = Path(tokens_db) if tokens_db is not None else DEFAULT_TOKENS_DB
    keys = _load_keys(creds_file)
    app_key = keys['schwab']['app_key']
    app_secret = keys['schwab']['app_secret']

    target.parent.mkdir(parents=True, exist_ok=True)
    work_db = target.parent / f".tokens.refresh.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    if target.exists():
        shutil.copy2(target, work_db)

    client = None
    try:
        if redirect_url_or_code and redirect_url_or_code.strip():
            code_input = redirect_url_or_code.strip()
            client = sd.Client(
                app_key,
                app_secret,
                tokens_db=str(work_db),
                call_on_auth=lambda _url: code_input,
                open_browser_for_auth=False,
            )
            updated = client.tokens.update_tokens(force_refresh_token=True)
        else:
            client = sd.Client(
                app_key,
                app_secret,
                tokens_db=str(work_db),
                call_on_auth=lambda _url: (_ for _ in ()).throw(SchwabTokenUnavailableError("Redirect URL required for expired refresh token")),
                open_browser_for_auth=False,
            )
            updated = client.tokens.update_tokens(force_access_token=True)
        if client is not None and hasattr(client, 'tokens'):
            try:
                client.tokens._close()
            except Exception:
                pass
            client = None

        _checkpoint_sqlite_db(work_db)
        install_res = install_tokens_db(work_db, tokens_db=target)
        return {
            "updated": bool(updated),
            "status": install_res["status"],
            "token_status": install_res["token_status"],
        }
    finally:
        if client is not None and hasattr(client, 'tokens'):
            try:
                client.tokens._close()
            except Exception:
                pass
        _cleanup_sqlite_sidecars(work_db, include_main=True)

def ping_all_api_clients():
    """Ping Schwab, Alpaca, and SEC EDGAR APIs and return combined health results.

    Returns
    -------
    dict
        Dictionary with keys ``schwab``, ``alpaca``, ``edgar``, and ET ``timestamp``.

    Notes
    -----
    [AI written]
    """
    return {
        'schwab': ping_schwab_client(),
        'alpaca': ping_alpaca_client(),
        'edgar': ping_edgar_client(),
        'timestamp': now_et().strftime("%Y-%m-%d %H:%M:%S")
    }


def get_polygon_api_key(creds_file: str | Path | None = None) -> str | None:
    """Read the Polygon/Massive API key from ``secrets/keys.json`` if configured.

    Parameters
    ----------
    creds_file : str or Path or None, optional
        Path to credentials JSON; defaults to ``DEFAULT_KEYS_FILE``.

    Returns
    -------
    str or None
        API key string, or ``None`` if the file is missing, unreadable, or lacks a key.

    Notes
    -----
    [AI written]
    """
    path = Path(creds_file) if creds_file is not None else DEFAULT_KEYS_FILE
    if not path.exists():
        return None
    try:
        keys = _load_keys(path)
        return keys.get('polygon_key') or keys.get('massive_key') or None
    except Exception:
        return None


def _polygon_paginated_get(initial_url: str, api_key: str, pace_seconds: float = 0.25, max_retries: int = 4) -> list[dict]:
    """Fetch all pages from a Polygon v3 reference endpoint with rate-limit backoff.

    Parameters
    ----------
    initial_url : str
        Initial Polygon API endpoint URL.
    api_key : str
        Polygon/Massive API key appended to requests when missing.
    pace_seconds : float, optional
        Delay in seconds between consecutive paginated requests.
    max_retries : int, optional
        Maximum retry attempts per page on HTTP 429 or transient errors.

    Returns
    -------
    list[dict]
        Aggregated ``results`` records across all returned pages.

    Notes
    -----
    Uses linear 13s backoff steps on HTTP 429 to accommodate the 5 req/min free tier.
    [AI written]
    """
    results: list[dict] = []
    url: str | None = initial_url
    headers = {'User-Agent': 'GillsQuant/2.0'}

    while url:
        full_url = url if 'apiKey=' in url else f"{url}{'&' if '?' in url else '?'}apiKey={urllib.parse.quote(api_key)}"
        payload = None
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(full_url, headers=headers)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode('utf-8'))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    # Polygon Free Basic tier allows 5 req/min (~12s/req)
                    time.sleep(13.0 * (attempt + 1))
                    continue
                raise
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise

        if not isinstance(payload, dict):
            break
        batch = payload.get('results') or []
        if isinstance(batch, list):
            results.extend(batch)
        next_url = payload.get('next_url')
        if next_url and pace_seconds > 0:
            time.sleep(pace_seconds)
        url = next_url

    return results


def fetch_polygon_splits(
    start_date: str,
    end_date: str | None = None,
    ticker: str | None = None,
    pace_seconds: float = 0.25,
) -> list[dict]:
    """Fetch stock split events from Polygon/Massive indexed by execution date.

    Parameters
    ----------
    start_date : str
        Inclusive start ``execution_date`` (``YYYY-MM-DD``).
    end_date : str or None, optional
        Inclusive end ``execution_date``; queries only ``start_date`` when ``None``.
    ticker : str or None, optional
        Optional ticker symbol filter; fetches market-wide splits when ``None``.
    pace_seconds : float, optional
        Pause duration in seconds between paginated HTTP requests.

    Returns
    -------
    list[dict]
        List of Polygon split records, or an empty list if no API key is configured.

    Notes
    -----
    [AI written]
    """
    api_key = get_polygon_api_key()
    if not api_key:
        return []
    params: list[tuple[str, str]] = [('limit', '1000'), ('sort', 'execution_date'), ('order', 'asc')]
    if ticker:
        params.append(('ticker', ticker))
    if end_date is None or start_date == end_date:
        params.append(('execution_date', start_date[:10]))
    else:
        params.append(('execution_date.gte', start_date[:10]))
        params.append(('execution_date.lte', end_date[:10]))
    url = f"https://api.polygon.io/v3/reference/splits?{urllib.parse.urlencode(params)}"
    return _polygon_paginated_get(url, api_key=api_key, pace_seconds=pace_seconds)


def fetch_polygon_dividends(
    start_date: str,
    end_date: str | None = None,
    ticker: str | None = None,
    pace_seconds: float = 0.25,
) -> list[dict]:
    """Fetch cash dividend events from Polygon/Massive indexed by ex-dividend date.

    Parameters
    ----------
    start_date : str
        Inclusive start ``ex_dividend_date`` (``YYYY-MM-DD``).
    end_date : str or None, optional
        Inclusive end ``ex_dividend_date``; queries only ``start_date`` when ``None``.
    ticker : str or None, optional
        Optional ticker symbol filter; fetches market-wide dividends when ``None``.
    pace_seconds : float, optional
        Pause duration in seconds between paginated HTTP requests.

    Returns
    -------
    list[dict]
        List of Polygon dividend records, or an empty list if no API key is configured.

    Notes
    -----
    [AI written]
    """
    api_key = get_polygon_api_key()
    if not api_key:
        return []
    params: list[tuple[str, str]] = [('limit', '1000'), ('sort', 'ex_dividend_date'), ('order', 'asc')]
    if ticker:
        params.append(('ticker', ticker))
    if end_date is None or start_date == end_date:
        params.append(('ex_dividend_date', start_date[:10]))
    else:
        params.append(('ex_dividend_date.gte', start_date[:10]))
        params.append(('ex_dividend_date.lte', end_date[:10]))
    url = f"https://api.polygon.io/v3/reference/dividends?{urllib.parse.urlencode(params)}"
    return _polygon_paginated_get(url, api_key=api_key, pace_seconds=pace_seconds)