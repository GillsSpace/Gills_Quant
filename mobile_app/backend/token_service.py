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
    install_tokens_db,
    refresh_schwab_tokens,
)


def get_token_status():
    return get_schwab_token_status(DEFAULT_TOKENS_DB)


def get_auth_url(callback_url: str = "https://127.0.0.1"):
    return get_schwab_auth_url(callback_url=callback_url)


def upload_tokens_db():
    """Validates local `secrets/tokens.db` directly when running on Gill-01 (no self-upload needed)."""
    res = install_tokens_db(DEFAULT_TOKENS_DB, tokens_db=DEFAULT_TOKENS_DB)
    return {"success": True, "status_code": 200, "response": res}


def perform_token_update(redirect_url_or_code: str | None = None):
    res = refresh_schwab_tokens(redirect_url_or_code=redirect_url_or_code, tokens_db=DEFAULT_TOKENS_DB)
    return {
        "updated": res.get("updated", True),
        "upload_result": {"success": True, "mode": "atomic_local"},
        "token_status": res.get("token_status"),
    }
