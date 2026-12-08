import fcntl
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from logic.lib_time import now_et

DEFAULT_CRON_STATUS = {
    "daily_status_reset": "Scheduled",
    "sec_edgar_pipeline": "Scheduled",
    "daily_fundamentals": "Scheduled",
    "universe_regeneration": "Scheduled",
    "nightly_compaction": "Scheduled",
    "daily_notification": "Scheduled",
}

LEGACY_CRON_KEYS = {
    "fundamental_retry",
    "retention_trim",
    "monthly_cold_backup",
    "sec_ticker_cik_map",
    "sec_rss_filings",
    "sec_xbrl_facts",
    "staging_compaction",
    "monthly_compaction",
}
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
_RAN_TODAY: dict[str, str] = {}
_BG_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gills_bg")


@contextmanager
def _status_lock(root: Path):
    """Thread + cross-process advisory lock around status.json mutations."""
    lock_path = root / ".status.lock"
    root.mkdir(parents=True, exist_ok=True)
    with _STATUS_FILE_LOCK:
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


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
    and 'alert_cooldowns'. Safe across threads and processes.
    """
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent
    root = Path(base_path)
    status_file = root / "status.json"
    tmp_file = root / f"status.{os.getpid()}.{threading.get_ident()}.json.tmp"
    with _status_lock(root):
        try:
            data = read_status(root)
            for k, v in updates.items():
                if isinstance(v, dict) and isinstance(data.get(k), dict):
                    data[k].update(v)
                else:
                    data[k] = v

            data["last_updated_at"] = now_et().isoformat()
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


def reset_daily_status(base_path: str | Path | None = None, status_date: str | None = None):
    """
    Executes daily at 00:00 ET (or automatically on the first tick of a new calendar date)
    to reset highlighted cron statuses, stamp `status_date`, and cycle EDGAR filing counters.
    """
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent
    root = Path(base_path)
    status_file = root / "status.json"
    tmp_file = root / f"status.{os.getpid()}.{threading.get_ident()}.json.tmp"
    target_date = status_date or now_et().strftime("%Y-%m-%d")
    with _status_lock(root):
        try:
            data = read_status(root)
            current_today_filings = data.get("edgar_filings_symbols_today", 0)
            if current_today_filings == 0 and "edgar_filings_symbols_today" not in data:
                current_today_filings = data.get("edgar_filings_symbols_yesterday", 0)

            data["status_date"] = target_date
            data["edgar_filings_symbols_yesterday"] = current_today_filings
            data["edgar_filings_symbols_today"] = 0
            data["fundamental_data_pulled_today"] = False

            for legacy_k in LEGACY_STATUS_KEYS:
                data.pop(legacy_k, None)

            data["cron_status"] = DEFAULT_CRON_STATUS.copy()
            data["last_updated_at"] = now_et().isoformat()

            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            tmp_file.replace(status_file)

            for todays_filings_file in (
                root / "data" / "reference" / "todays_filing_symbols.json",
                root / "universes" / "todays_filing_symbols.json",
            ):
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
    track_status: bool = True,
) -> bool:
    """
    Runs a daily job once per calendar day as soon as `now_time_str >= after`.
    When `track_status=True` (highlighted pipeline jobs), status is persisted in
    `status.json['cron_status'][job_key]` so missed jobs catch up across restarts.
    When `track_status=False` (custom ad-hoc tasks), runs once per day without
    cluttering `status.json` or `/logs`.
    """
    cur_dt = now_et()
    t_now = now_time_str or cur_dt.strftime("%H:%M")
    today_str = cur_dt.strftime("%Y-%m-%d")
    root = Path(base_path) if base_path is not None else Path(__file__).resolve().parent.parent
    mem_key = f"{root.resolve()}:{job_key}"

    if track_status:
        st_data = read_status(base_path)
        cron_map = st_data.get("cron_status") if isinstance(st_data.get("cron_status"), dict) else {}
        if job_key not in cron_map:
            update_cron_status(job_key, "Scheduled", base_path=base_path)
            cur_state = "Scheduled"
        else:
            cur_state = str(cron_map.get(job_key, "Scheduled"))

        if t_now < after or cur_state in ("Completed", "Running") or cur_state.startswith("Failed"):
            return False
    else:
        with _BG_LOCK:
            if t_now < after or _RAN_TODAY.get(mem_key) == today_str or f"daily:{job_key}" in _ACTIVE_BG_JOBS:
                return False

    def _exec():
        if track_status:
            update_cron_status(job_key, "Running", base_path=base_path)
        attempts = max(1, int(retries))
        last_err = None
        for attempt in range(1, attempts + 1):
            try:
                t0 = time.time()
                fn()
                dur = time.time() - t0
                if track_status:
                    update_cron_status(job_key, "Completed", base_path=base_path)
                else:
                    with _BG_LOCK:
                        _RAN_TODAY[mem_key] = today_str
                print(f"\t[Daily Job: {job_key}] Completed in {dur:.2f}s", flush=True)
                return
            except Exception as e:
                last_err = e
                print(f"\t[Daily Job: {job_key}] Attempt {attempt}/{attempts} failed: {e}", flush=True)
                if attempt < attempts and retry_delay_sec > 0:
                    time.sleep(retry_delay_sec)
        if track_status:
            update_cron_status(job_key, f"Failed ({type(last_err).__name__})", base_path=base_path)
        else:
            with _BG_LOCK:
                _RAN_TODAY[mem_key] = today_str

    if background:
        return run_bg(f"daily:{job_key}", _exec)
    _exec()
    return True


def setup_dir_structure():
    """Sets up the directory structure for this project not found in GitHub."""
    base_path = Path(__file__).resolve().parent.parent
    dirs = [
        "data/staging",
        "data/months",
        "data/historic_daily",
        "data/reference",
        "data/paper",
        "logs",
        "secrets",
        "universes",
        "interface/cache",
    ]
    for dir_name in dirs:
        dir_path = Path(base_path) / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"    Created directory: {dir_path}")

    file_path = Path(base_path) / "status.json"
    if not file_path.exists():
        file_path.write_text("{}", encoding="utf-8")

    print(f"    Updated file: {file_path}")
