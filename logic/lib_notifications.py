import sqlite3
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import python_ntfy

from logic.lib_files import get_config, read_status, update_status


def send_ntfy_notification(title: str, message: str, base_path: str | Path | None = None) -> None:
    """Sends a push notification via Ntfy using the secret topic from secrets/config.json."""
    topic = str(get_config(base_path).get("ntfy_topic") or "gills_quant_trading")
    client = python_ntfy.NtfyClient(topic=topic)
    client.send(title=title, message=message)


def send_ntfy_cooldown(
    alert_key: str,
    title: str,
    message: str,
    hours: float = 6.0,
    base_path: str | Path | None = None,
) -> bool:
    """
    Sends an Ntfy push notification at most once per `hours` cooldown window for `alert_key`.
    Persists cooldown timestamps in `status.json['alert_cooldowns']` so even across restarts
    or 5-minute cron runs, alerts never spam repeatedly.
    """
    now_ts = datetime.now(timezone.utc).timestamp()
    st = read_status(base_path)
    cooldowns = st.get("alert_cooldowns") if isinstance(st.get("alert_cooldowns"), dict) else {}
    entry = cooldowns.get(alert_key) if isinstance(cooldowns.get(alert_key), dict) else {}
    last_sent = float(entry.get("last_sent_ts") or 0.0)

    if last_sent > 0 and (now_ts - last_sent) < (hours * 3600.0):
        return False

    try:
        send_ntfy_notification(title, message, base_path=base_path)
    except Exception as e:
        print(f"[Notification Error] Failed sending '{alert_key}': {e}", flush=True)
        return False

    new_cooldowns = dict(cooldowns)
    new_cooldowns[alert_key] = {
        "active": True,
        "last_sent_ts": now_ts,
        "last_title": title,
    }
    update_status({"alert_cooldowns": new_cooldowns}, base_path=base_path)
    return True


def clear_ntfy_cooldown(
    alert_key: str,
    recovery_title: str | None = None,
    recovery_message: str | None = None,
    base_path: str | Path | None = None,
) -> bool:
    """
    Clears an active alert cooldown when the condition recovers, optionally sending a one-time
    recovery notification if the alert was previously active.
    """
    st = read_status(base_path)
    cooldowns = st.get("alert_cooldowns") if isinstance(st.get("alert_cooldowns"), dict) else {}
    entry = cooldowns.get(alert_key) if isinstance(cooldowns.get(alert_key), dict) else {}
    if not entry.get("active"):
        return False

    new_cooldowns = dict(cooldowns)
    new_cooldowns[alert_key] = {"active": False, "last_sent_ts": 0.0}
    update_status({"alert_cooldowns": new_cooldowns}, base_path=base_path)

    if recovery_title and recovery_message:
        try:
            send_ntfy_notification(recovery_title, recovery_message, base_path=base_path)
        except Exception as e:
            print(f"[Notification Error] Failed sending recovery for '{alert_key}': {e}", flush=True)
    return True


def ping_healthcheck(url: str | None = None, base_path: str | Path | None = None) -> bool:
    """Pings the configured Healthchecks.io heartbeat URL (stored in secrets/config.json)."""
    hc_url = url if url is not None else str(get_config(base_path).get("healthchecks_url") or "")
    if not hc_url:
        return False
    try:
        req = urllib.request.Request(hc_url, headers={"User-Agent": "GillsQuant/2.0"})
        with urllib.request.urlopen(req, timeout=10):
            return True
    except Exception:
        return False


def send_daily_notification(token_db_path: str | Path | None = None) -> None:
    """Send a daily reminder based on the Schwab refresh-token issuance date (read-only SQLite)."""
    if token_db_path is None:
        token_db_path = Path(__file__).resolve().parent.parent / "secrets" / "tokens.db"

    token_db_path = Path(token_db_path)
    if not token_db_path.exists():
        send_ntfy_notification("Daily Schwab Token Check", "Schwab tokens.db is missing — re-authenticate on /settings.")
        return

    conn = sqlite3.connect(f"file:{token_db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        row = conn.execute("SELECT refresh_token_issued FROM schwabdev LIMIT 1").fetchone()
    finally:
        conn.close()

    if row is None or not row[0]:
        send_ntfy_notification("Daily Schwab Token Check", "No Schwab refresh token found — re-authenticate on /settings.")
        return

    issue_datetime = datetime.fromisoformat(row[0])
    if issue_datetime.tzinfo is None:
        issue_datetime = issue_datetime.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    time_left = (issue_datetime + timedelta(days=7) - now).total_seconds()
    if time_left <= 0:
        message = f"Schwab refresh token EXPIRED ({abs(int(time_left // 3600))}h ago). Re-authenticate on /settings or mobile PWA."
    else:
        message = f"Schwab refresh token expires in {int(time_left // 3600)} hours."
    send_ntfy_notification("Daily Schwab Token Check", message)
