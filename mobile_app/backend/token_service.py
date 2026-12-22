"""
Mobile PWA Backend Token Service — Thin wrapper around shared `logic/lib_clients.py` helpers.
Eliminates duplicate OAuth code, hardcoded Tailscale URLs, and self-truncating loopback uploads.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from logic.lib_clients import (
    DEFAULT_TOKENS_DB,
    get_schwab_auth_url,
    get_schwab_token_status,
    refresh_schwab_tokens,
)


def get_token_status():
    """Return read-only Schwab OAuth token status from the default token database.

    Returns
    -------
    dict
        Token metadata dictionary from ``lib_clients.get_schwab_token_status``.

    Notes
    -----
    [AI written]
    """
    return get_schwab_token_status(DEFAULT_TOKENS_DB)


def get_auth_url(callback_url: str = "https://127.0.0.1"):
    """Build the Schwab OAuth2 authorization URL for the requested callback URI.

    Parameters
    ----------
    callback_url : str, optional
        OAuth redirect URI registered with Schwab (default ``'https://127.0.0.1'``).

    Returns
    -------
    dict
        Dictionary containing ``auth_url`` and ``callback_url``.

    Notes
    -----
    [AI written]
    """
    return get_schwab_auth_url(callback_url=callback_url)


def perform_token_update(redirect_url_or_code: str | None = None):
    """Refresh or re-authorize Schwab OAuth tokens atomically in ``DEFAULT_TOKENS_DB``.

    Parameters
    ----------
    redirect_url_or_code : str or None, optional
        Redirect URL or authorization code for a full refresh-token exchange; ``None`` refreshes access token only.

    Returns
    -------
    dict
        Result payload with ``updated``, ``upload_result``, and refreshed ``token_status``.

    Notes
    -----
    [AI written]
    """
    res = refresh_schwab_tokens(redirect_url_or_code=redirect_url_or_code, tokens_db=DEFAULT_TOKENS_DB)
    return {
        "updated": res.get("updated", True),
        "upload_result": {"success": True, "mode": "atomic_local"},
        "token_status": res.get("token_status"),
    }
