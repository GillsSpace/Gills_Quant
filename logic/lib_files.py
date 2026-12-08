import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

DEFAULT_CRON_STATUS = {
    "daily_status_reset": "Scheduled",
    "sec_ticker_cik_map": "Scheduled",
    "sec_rss_filings": "Scheduled",
    "sec_xbrl_facts": "Scheduled",
    "daily_fundamentals": "Scheduled",
    "universe_regeneration": "Scheduled",
    "staging_compaction": "Scheduled",
    "monthly_compaction": "Scheduled",
    "daily_notification": "Scheduled",
}

LEGACY_CRON_KEYS = {"fundamental_retry", "retention_trim", "monthly_cold_backup"}
LEGACY_STATUS_KEYS = {"hot_db_symbols_count", "hot_db_disk_size_mb", "hot_db_active_days_count"}

DEFAULT_CONFIG = {
    "zip_code_of_user": "00000",
    "timezone": "America/New_York",
    "portal_host": "127.0.0.1",
    "portal_port": 5000,
    "mobile_pwa_host": "127.0.0.1",
    "mobile_pwa_port": 8001,
    "tailscale_hostname": "localhost",
    "ntfy_topic": "gills_quant_trading",
    "healthchecks_url": "",
    "sec_user_agent": "GillsQuantResearch contact@gillsquant.local",
    "paper_base_capital": 2500.0,
}

_STATUS_FILE_LOCK = threading.Lock()
_BG_LOCK = threading.Lock()
_ACTIVE_BG_JOBS: set[str] = set()
_PENDING_FUTURES: list[Future] = []
_BG_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gills_bg")


def get_config(base_path: str | Path | None = None) -> dict[str, Any]:
    """
    Loads secret runtime configuration from `secrets/config.json` merged over safe defaults.
    Never exposes machine IPs or notification URLs in git-tracked files.
    """
    root = Path(base_path) if base_path is not None else Path(__file__).resolve().parent.parent
    cfg = DEFAULT_CONFIG.copy()
    secret_cfg = root / "secrets" / "config.json"
    if secret_cfg.exists():
        try:
            with open(secret_cfg, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception as e:
            print(f"Warning: Failed reading {secret_cfg}: {e}")
    return cfg


def read_status(base_path: str | Path | None = None) -> dict[str, Any]:
    """Safely reads status.json and returns a dictionary (empty dict if missing/corrupt)."""
    root = Path(base_path) if base_path is not None else Path(__file__).resolve().parent.parent
    status_file = root / "status.json"
    if status_file.exists() and status_file.stat().st_size > 0:
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def update_status(updates: dict, base_path: str | Path | None = None):
    """
    Atomically updates status.json with the provided dictionary of key-value pairs.
    Performs nested dictionary merging for keys like 'cron_status', 'u00_asset_breakdown',
    and 'alert_cooldowns'. Thread-safe across main loop and background jobs.
    """
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent
    root = Path(base_path)
    status_file = root / "status.json"
    tmp_file = root / f"status.{os.getpid()}.{threading.get_ident()}.json.tmp"
    with _STATUS_FILE_LOCK:
        try:
            data = read_status(root)
            for k, v in updates.items():
                if isinstance(v, dict) and isinstance(data.get(k), dict):
                    data[k].update(v)
                else:
                    data[k] = v

            data["last_updated_at"] = datetime.now().isoformat()
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            tmp_file.replace(status_file)
        except Exception as e:
            print(f"Error updating status.json: {e}")
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except Exception:
                    pass


def update_cron_status(job_key: str, status: str = "Completed", base_path: str | Path | None = None):
    """Updates the execution status for a specific scheduled job in status.json."""
    update_status({"cron_status": {job_key: status}}, base_path=base_path)


def reset_daily_status(base_path: str | Path | None = None):
    """
    Executes daily at 00:00 to reset cron pipeline operational statuses and cycle EDGAR filing counters.
    Preserves any custom dynamic keys previously registered in `cron_status` by resetting them to 'Scheduled'.
    """
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent
    root = Path(base_path)
    status_file = root / "status.json"
    tmp_file = root / f"status.{os.getpid()}.{threading.get_ident()}.json.tmp"
    with _STATUS_FILE_LOCK:
        try:
            data = read_status(root)
            current_today_filings = data.get("edgar_filings_symbols_today", 0)
            if current_today_filings == 0 and "edgar_filings_symbols_today" not in data:
                current_today_filings = data.get("edgar_filings_symbols_yesterday", 0)

            data["edgar_filings_symbols_yesterday"] = current_today_filings
            data["edgar_filings_symbols_today"] = 0
            data["fundamental_data_pulled_today"] = False

            for legacy_k in LEGACY_STATUS_KEYS:
                data.pop(legacy_k, None)

            new_cron = DEFAULT_CRON_STATUS.copy()
            prev_cron = data.get("cron_status")
            if isinstance(prev_cron, dict):
                for k in prev_cron:
                    if k not in new_cron and k not in LEGACY_CRON_KEYS:
                        new_cron[k] = "Scheduled"
            data["cron_status"] = new_cron
            data["last_updated_at"] = datetime.now().isoformat()

            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            tmp_file.replace(status_file)

            todays_filings_file = root / "universes" / "todays_filing_symbols.json"
            if todays_filings_file.exists():
                with open(todays_filings_file, "w", encoding="utf-8") as f:
                    json.dump([], f)
        except Exception as e:
            print(f"Error executing reset_daily_status: {e}")


def run_bg(job_key: str, fn: Callable, *args, **kwargs) -> bool:
    """
    Dispatches `fn(*args, **kwargs)` onto the background worker pool if `job_key` is not already running.
    Guarantees slow jobs or paper-trading order chases never block 5-minute quote ingestion.
    """
    with _BG_LOCK:
        if job_key in _ACTIVE_BG_JOBS:
            return False
        _ACTIVE_BG_JOBS.add(job_key)

    def _wrapped():
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"\t[Background Error: {job_key}] {e}", flush=True)
        finally:
            with _BG_LOCK:
                _ACTIVE_BG_JOBS.discard(job_key)

    fut = _BG_EXECUTOR.submit(_wrapped)
    with _BG_LOCK:
        _PENDING_FUTURES[:] = [f for f in _PENDING_FUTURES if not f.done()]
        _PENDING_FUTURES.append(fut)
    return True


def wait_bg_jobs(timeout: float | None = None) -> None:
    """Waits for any active background jobs to finish (used in one-shot CLI mode before process exit)."""
    with _BG_LOCK:
        futs = list(_PENDING_FUTURES)
    for fut in futs:
        try:
            fut.result(timeout=timeout)
        except Exception:
            pass


def run_daily(
    job_key: str,
    after: str,
    fn: Callable[[], Any],
    now_time_str: str | None = None,
    retries: int = 1,
    retry_delay_sec: float = 10.0,
    background: bool = True,
    base_path: str | Path | None = None,
) -> bool:
    """
    Runs a daily job once per calendar day as soon as `now_time_str >= after` and its status in
    `status.json['cron_status'][job_key]` is not yet `'Completed'` or `'Running'`.

    Automatically catches up missed jobs after server reboots or Schwab token refreshes,
    dynamically registers custom job keys in `status.json`, and supports automatic retries.
    """
    t_now = now_time_str or datetime.now().strftime("%H:%M")
    st_data = read_status(base_path)
    cron_map = st_data.get("cron_status") if isinstance(st_data.get("cron_status"), dict) else {}

    if job_key not in cron_map:
        update_cron_status(job_key, "Scheduled", base_path=base_path)
        cur_state = "Scheduled"
    else:
        cur_state = str(cron_map.get(job_key, "Scheduled"))

    if t_now < after or cur_state in ("Completed", "Running") or cur_state.startswith("Failed"):
        return False

    def _exec():
        update_cron_status(job_key, "Running", base_path=base_path)
        attempts = max(1, int(retries))
        last_err = None
        for attempt in range(1, attempts + 1):
            try:
                t0 = time.time()
                fn()
                dur = time.time() - t0
                update_cron_status(job_key, "Completed", base_path=base_path)
                print(f"\t[Daily Job: {job_key}] Completed in {dur:.2f}s", flush=True)
                return
            except Exception as e:
                last_err = e
                print(f"\t[Daily Job: {job_key}] Attempt {attempt}/{attempts} failed: {e}", flush=True)
                if attempt < attempts and retry_delay_sec > 0:
                    time.sleep(retry_delay_sec)
        update_cron_status(job_key, f"Failed ({type(last_err).__name__})", base_path=base_path)

    if background:
        return run_bg(f"daily:{job_key}", _exec)
    _exec()
    return True


def setup_dir_structure():
    """Sets up the directory structure for this project not found in Github."""
    base_path = Path(__file__).resolve().parent.parent
    dirs = ["data", "data/paper", "logs", "secrets", "universes", "tests", "interface/cache"]
    for dir_name in dirs:
        dir_path = Path(base_path) / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"    Created directory: {dir_path}")

    file_path = Path(base_path) / "status.json"
    if not file_path.exists():
        file_path.write_text("{}", encoding="utf-8")

    print(f"    Updated file: {file_path}")
