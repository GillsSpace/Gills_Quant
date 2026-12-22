"""
Gills Quant Engine (@ Gill-01) — Master Control Service
File: scripts/gill_01_master.py

Runs continuously as a systemd service (`python -m scripts.gill_01_master`).

Design Rule:
  - Keep all scheduled jobs, custom rules, and price alerts right here in plain Python.
  - Use `run_daily(..., track_status=False)` for custom ad-hoc tasks that don't need
    status tracking on `/logs`.
"""

import sys
import time as tm
from datetime import datetime
from pathlib import Path

root_path = Path.cwd().parent if "__file__" not in globals() else Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.DataManager import DataManager as DM
from logic.DataReader import DataReader as DR  # noqa: F401 (kept for inline price alerts)
from logic.UniverseManager import UniverseManager as UM
from logic.lib_clients import check_schwab_refresh_token
from logic.lib_edgar import (
    detect_todays_filing_symbols,
    update_current_edgar_data_file,
    update_ticker_cik_map,
)
from logic.lib_files import (
    read_status,
    reset_daily_status,
    run_bg,
    run_daily,
    update_cron_status,
    update_status,
)
from logic.lib_notifications import (
    clear_ntfy_cooldown,
    ping_healthcheck,
    send_daily_notification,
    send_ntfy_cooldown,
)
from logic.lib_time import now_et, round_to_nearest_5m


# ==============================================================================
# DAILY PIPELINE STEPS (Sequential groups called by run_daily below)
# ==============================================================================

def step_sec_edgar_pipeline():
    """Run the nightly SEC EDGAR pipeline to refresh CIK mappings, filings, and XBRL store.

    Returns
    -------
    None
        Updates ``sec_ticker_cik.parquet``, ``status.json``, and EDGAR Parquet stores.

    Notes
    -----
    [AI written]
    """
    update_ticker_cik_map(max_retries=5)

    filing_symbols = detect_todays_filing_symbols(max_retries=5)
    filings_count = len(filing_symbols) if filing_symbols else 0
    print(f"\tDetected {filings_count} universe filings (yesterday..today)", flush=True)
    update_status({"edgar_filings_symbols_today": filings_count})

    edgar_df = update_current_edgar_data_file(symbols_to_update=filing_symbols, max_retries=5)
    total_syms = len(edgar_df) if edgar_df is not None and hasattr(edgar_df, "__len__") else 0
    print(f"\tUpdated SEC EDGAR filings store (Total Rows: {total_syms})", flush=True)


def step_daily_fundamentals(date_str: str):
    """Ingest daily Schwab fundamentals and corporate actions for ``date_str``.

    Parameters
    ----------
    date_str : str
        Target date in ``YYYY-MM-DD`` format.

    Returns
    -------
    None
        Writes daily fundamentals/actions and marks ``fundamental_data_pulled_today`` in ``status.json``.

    Notes
    -----
    [AI written]
    """
    DM.save_fVar_data(date_str)
    DM.save_corporate_actions_for_day(date_str)
    update_status({"fundamental_data_pulled_today": True})


def step_universe_regeneration(token_ok: bool):
    """Regenerate the master ``u00`` universe and run gap/new-symbol backfills when authorized.

    Parameters
    ----------
    token_ok : bool
        Whether a valid Schwab refresh token is currently available for backfills.

    Returns
    -------
    None
        Updates universe CSVs, optional backfills, and ``status.json`` breakdown metrics.

    Notes
    -----
    [AI written]
    """
    u_stats = UM.regen_csv("u00") or {}
    if token_ok:
        DM.backfill_missing_days_and_corporate_actions()
        if u_stats.get("added"):
            DM.backfill_new_symbols_daily_history(u_stats["added"])
    update_status({
        "u00_symbols_count": u_stats.get("symbols_count", u_stats.get("new_size", 0)),
        "u00_asset_breakdown": u_stats.get("asset_breakdown", {}),
    })


def step_nightly_compaction(date_str: str):
    """Compact staging ticks, run weekly/prior-month consolidation, and refresh UI telemetry cache.

    Parameters
    ----------
    date_str : str
        Current date string in ``YYYY-MM-DD`` format.

    Returns
    -------
    None
        Compacts Lakehouse archives, updates ``status.json`` size metrics, and refreshes ``daily_metrics.parquet``.

    Notes
    -----
    [AI written]
    """
    trim_stats = DM.compact_staging_days() or {}
    update_status({
        "lakehouse_active_days_count": trim_stats.get("num_days_after", 0),
        "lakehouse_disk_size_mb": DM.get_lakehouse_disk_size_mb(),
    })

    month, year = int(date_str[5:7]), int(date_str[0:4])
    # Compact the active month's quotes_5m.parquet once weekly (Sundays); DataReader reads daily/ directly Mon-Sat
    if datetime.strptime(date_str[:10], "%Y-%m-%d").weekday() == 6:
        DM.compact_month(month=month, year=year, overwrite_existing=True)

    prev_month = 12 if month == 1 else (month - 1)
    prev_year = year - 1 if month == 1 else year
    if DM.month_needs_compaction(prev_year, prev_month):
        DM.compact_month(month=prev_month, year=prev_year, overwrite_existing=True)

    # Refresh UI /database metrics cache in interface/cache/daily_metrics.parquet
    try:
        from interface.libs.lib_metrics import refresh_daily_metrics_cache
        refresh_daily_metrics_cache()
    except Exception:
        pass


# ==============================================================================
# MAIN 5-MINUTE TICK EXECUTION
# ==============================================================================

def run_tick():
    """Execute one 5-minute master service cycle including quotes, daily jobs, and heartbeat.

    Returns
    -------
    None
        Performs midnight resets, 5m quote pulls, daily job scheduling, and Healthchecks ping.

    Notes
    -----
    [AI written]
    """
    st = tm.time()
    dt_et = round_to_nearest_5m(now_et())
    date_str = dt_et.strftime("%Y-%m-%d")
    time_str = dt_et.strftime("%H:%M")

    print(f"Running Gill Master Service for {date_str} at {time_str} ET", end="", flush=True)

    # 1. Midnight / First-Tick-of-Day Status Reset (catches missed 00:00 restarts)
    if time_str == "00:00" or read_status().get("status_date") != date_str:
        reset_daily_status(status_date=date_str)
        update_cron_status("daily_status_reset", "Completed")
        print("\n\t[Daily Reset] Reset operational statuses and cycled EDGAR filings", end="", flush=True)

    # 2. Always Run 24/7: 5-Minute Quote Snapshot (only Schwab jobs depend on token_ok!)
    token_ok, token_reason = check_schwab_refresh_token()
    if token_ok:
        clear_ntfy_cooldown(
            "schwab_token",
            recovery_title="Gills Quant: Data Ingestion Restored",
            recovery_message=f"Schwab OAuth token verified at {date_str} {time_str} ET.",
        )
        q_res = DM.save_qVar_data(date_str, time_str)
        if q_res and q_res.get("success"):
            update_status({"last_qvar_pull_time": f"{date_str} {time_str}"})
    else:
        print(f" [Schwab Paused: {token_reason}]", end="", flush=True)
        send_ntfy_cooldown(
            "schwab_token",
            title="Gills Quant: Schwab Token Expired",
            message=f"Quote ingestion paused ({date_str} {time_str} ET): {token_reason}",
            hours=6.0,
        )

    # 3. Custom Snippets & Price Alerts (use track_status=False for untracked ad-hoc jobs!)
    # Example:
    # aapl = DR.price("AAPL")
    # if aapl and aapl >= 250.0:
    #     send_ntfy_cooldown("aapl_250", "Price Alert", f"AAPL hit ${aapl:.2f}!", hours=24)

    # 4. Daily Highlighted Pipeline (auto catches up if missed; runs on background thread)
    run_daily("sec_edgar_pipeline", after="03:15", now_time_str=time_str, fn=step_sec_edgar_pipeline)

    if token_ok:
        run_daily(
            "daily_fundamentals",
            after="04:00",
            now_time_str=time_str,
            retries=3,
            retry_delay_sec=15.0,
            fn=lambda: step_daily_fundamentals(date_str),
        )

    run_daily(
        "universe_regeneration",
        after="23:30",
        now_time_str=time_str,
        fn=lambda: step_universe_regeneration(token_ok),
    )
    run_daily(
        "nightly_compaction",
        after="23:40",
        now_time_str=time_str,
        fn=lambda: step_nightly_compaction(date_str),
    )
    run_daily("daily_notification", after="23:55", now_time_str=time_str, fn=send_daily_notification)

    ping_healthcheck()
    print(f" ({tm.time() - st:.2f} seconds)", flush=True)


def run_service_loop():
    """Run the continuous 5-minute systemd service loop aligned to wall-clock slots.

    Returns
    -------
    None
        Loops indefinitely executing ``run_tick()`` shortly after each 5-minute boundary.

    Notes
    -----
    [AI written]
    """
    DM.ensure_dirs()
    print("[Gills Quant Master Service] Started continuous 5-minute loop.", flush=True)
    last_slot = None
    while True:
        cur = now_et()
        slot_dt = cur.replace(minute=(cur.minute // 5) * 5, second=0, microsecond=0)
        slot_key = slot_dt.strftime("%Y-%m-%d %H:%M")
        if slot_key != last_slot and cur.second >= 2:
            last_slot = slot_key
            try:
                run_tick()
            except Exception as e:
                print(f"[Master Loop Error] {e}", flush=True)

        # Sleep precisely until +2s after the next 5-minute wall-clock mark
        now_after = now_et()
        secs_into_5m = (now_after.minute % 5) * 60 + now_after.second + now_after.microsecond / 1_000_000.0
        sleep_s = max(1.0, (300.0 - secs_into_5m) + 2.0)
        tm.sleep(min(sleep_s, 30.0))


def main():
    """Entry point that launches the continuous Gill-01 master service loop.

    Returns
    -------
    None
        Delegates execution to ``run_service_loop()``.

    Notes
    -----
    [AI re-factored]
    """
    run_service_loop()


if __name__ == "__main__":
    main()
