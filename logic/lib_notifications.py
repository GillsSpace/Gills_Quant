import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import python_ntfy

from logic.lib_clients import get_schwab_token_status
from logic.lib_files import get_config, read_status, update_status


def send_ntfy_notification(title: str, message: str, base_path: str | Path | None = None) -> None:
    """Send a push notification via Ntfy using the configured topic.

    Parameters
    ----------
    title : str
        Notification title displayed to the recipient.
    message : str
        Notification body text.
    base_path : str or Path or None, optional
        Project root directory used to locate ``secrets/config.json``.

    Returns
    -------
    None
        Dispatches the Ntfy notification as a side effect.

    Notes
    -----
    [AI re-factored]
    """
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
    """Send an Ntfy push notification subject to a persistent cooldown window.

    Parameters
    ----------
    alert_key : str
        Unique identifier for the alert stored under ``status.json['alert_cooldowns']``.
    title : str
        Notification title.
    message : str
        Notification body text.
    hours : float, optional
        Minimum cooldown interval in hours between repeated sends for ``alert_key``.
    base_path : str or Path or None, optional
        Project root directory used to locate ``status.json`` and config.

    Returns
    -------
    bool
        ``True`` if the notification was sent and recorded, ``False`` if suppressed or failed.

    Notes
    -----
    Persists timestamps in ``status.json['alert_cooldowns']`` to suppress spam across restarts.
    [AI written]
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
    """Clear an active alert cooldown and optionally send a recovery notification.

    Parameters
    ----------
    alert_key : str
        Identifier of the alert cooldown entry to clear.
    recovery_title : str or None, optional
        Optional title for a one-time recovery notification.
    recovery_message : str or None, optional
        Optional body message for a one-time recovery notification.
    base_path : str or Path or None, optional
        Project root directory used to locate ``status.json`` and config.

    Returns
    -------
    bool
        ``True`` if an active cooldown was cleared, ``False`` if it was not active.

    Notes
    -----
    [AI written]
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
    """Ping the configured Healthchecks.io heartbeat URL.

    Parameters
    ----------
    url : str or None, optional
        Explicit heartbeat URL; if ``None``, reads ``healthchecks_url`` from config.
    base_path : str or Path or None, optional
        Project root directory used to locate ``secrets/config.json``.

    Returns
    -------
    bool
        ``True`` if the HTTP request succeeded, ``False`` if unconfigured or failed.

    Notes
    -----
    [AI written]
    """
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
    """Send a daily Ntfy reminder reporting Schwab refresh-token expiration status.

    Parameters
    ----------
    token_db_path : str or Path or None, optional
        Optional path to ``secrets/tokens.db``; uses the default path when ``None``.

    Returns
    -------
    None
        Sends the status reminder notification via ``send_ntfy_notification``.

    Notes
    -----
    [AI re-factored]
    """
    st = get_schwab_token_status(token_db_path)
    if not st.get("exists"):
        send_ntfy_notification("Daily Schwab Token Check", "Schwab tokens.db is missing — re-authenticate on /settings.")
        return
    if not st.get("refresh_token_issued") or "refresh_token_raw_expires_in" not in st:
        send_ntfy_notification("Daily Schwab Token Check", "No Schwab refresh token found — re-authenticate on /settings.")
        return

    time_left = int(st["refresh_token_raw_expires_in"])
    if time_left <= 0:
        message = f"Schwab refresh token EXPIRED ({abs(time_left // 3600)}h ago). Re-authenticate on /settings or mobile PWA."
    else:
        message = f"Schwab refresh token expires in {time_left // 3600} hours."
    send_ntfy_notification("Daily Schwab Token Check", message)
