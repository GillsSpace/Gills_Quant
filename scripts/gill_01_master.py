"""
Gills Quant Engine (@ Gill-01) — Single-File Master Control Script
File: scripts/gill_01_master.py

Supports both:
  1. Continuous systemd service mode (`python -m scripts.gill_01_master --daemon`)
  2. Single-tick CLI / cron mode      (`python -m scripts.gill_01_master`)

Design Rule:
  - Keep all scheduled jobs, custom rules, and price alerts right here in plain Python.
  - Background threading, missed-job catch-up, Ntfy cooldowns, and status.json updates
    are handled automatically inside `lib_files` and `lib_notifications`.
"""

import argparse
import sys
import time as tm
from datetime import timedelta
from pathlib import Path

root_path = Path.cwd().parent if "__file__" not in globals() else Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.DataCatalog import db
from logic.DataManager import DataManager as DM
from logic.UniverseManager import UniverseManager as UM
from logic.lib_clients import check_schwab_refresh_token
from logic.lib_edgar import (
    detect_todays_filing_symbols,
    update_current_edgar_data_file,
    update_ticker_cik_map,
)
from logic.lib_files import (
    reset_daily_status,
    run_bg,
    run_daily,
    update_cron_status,
    update_status,
    wait_bg_jobs,
)
from logic.lib_notifications import (
    clear_ntfy_cooldown,
    ping_healthcheck,
    send_daily_notification,
    send_ntfy_cooldown,
)
from logic.lib_time import is_nyse_rth, now_et, round_to_nearest_5m


# ==============================================================================
# DAILY PIPELINE STEPS (Plain functions called by run_daily below)
# ==============================================================================

def step_sec_cik_map():
    ticker_map = update_ticker_cik_map(max_retries=5)
    print(f"\tUpdated SEC Ticker->CIK map ({len(ticker_map) if ticker_map else 0} tickers)", flush=True)


def step_sec_rss_filings():
    filing_symbols = detect_todays_filing_symbols(max_retries=5)
    filings_count = len(filing_symbols) if filing_symbols else 0
    print(f"\tDetected {filings_count} universe filings for today", flush=True)
    update_status({"edgar_filings_symbols_today": filings_count})


def step_sec_xbrl_facts():
    edgar_df = update_current_edgar_data_file(max_retries=5)
    total_syms = len(edgar_df) if edgar_df is not None and hasattr(edgar_df, "__len__") else 0
    print(f"\tUpdated SEC EDGAR filings store (Total Rows: {total_syms})", flush=True)


def step_daily_fundamentals(dm: DM, date_str: str):
    dm.save_fVar_data(date_str)
    dm.save_corporate_actions_for_day(date_str)
    update_status({"fundamental_data_pulled_today": True})
    update_cron_status("fundamental_retry", "Completed")


def step_universe_regeneration(dm: DM, next_day: str, token_ok: bool):
    u_stats = UM.regen_csv("u00") or {}
    dm.add_db_day_shell(next_day)
    if token_ok:
        dm.backfill_missing_days_and_corporate_actions()
        if u_stats.get("added"):
            dm.backfill_new_symbols_daily_history(u_stats["added"])
    update_status({
        "u00_symbols_count": u_stats.get("symbols_count", u_stats.get("new_size", 0)),
        "u00_asset_breakdown": u_stats.get("asset_breakdown", {}),
    })


def step_retention_trim(dm: DM):
    trim_stats = dm.retention_trim_db() or {}
    update_status({
        "hot_db_active_days_count": trim_stats.get("num_days_after", 0),
        "hot_db_disk_size_mb": dm.get_hot_db_disk_size_mb(),
    })


def step_monthly_compaction(dm: DM, date_str: str):
    month, year = int(date_str[5:7]), int(date_str[0:4])
    dm.make_month_cold_backup(month=month, year=year, overwrite_existing=True)
    prev_month = 12 if month == 1 else (month - 1)
    prev_year = year - 1 if month == 1 else year
    dm.make_month_cold_backup(month=prev_month, year=prev_year, overwrite_existing=True)
    # Refresh UI /database metrics cache in interface/cache/daily_metrics.parquet
    try:
        from interface.libs.lib_metrics import refresh_daily_metrics_cache
        refresh_daily_metrics_cache()
    except Exception:
        pass


# ==============================================================================
# MAIN 5-MINUTE TICK EXECUTION
# ==============================================================================

def run_tick(daemon_mode: bool = False):
    st = tm.time()
    dt_et = round_to_nearest_5m(now_et())
    date_str = dt_et.strftime("%Y-%m-%d")
    time_str = dt_et.strftime("%H:%M")

    print(f"Running Gill Master Script for {date_str} at {time_str} ET", end="", flush=True)
    dm = DM()

    # 1. Midnight Status Reset (00:00 ET — runs BEFORE daily catch-up checks)
    if time_str == "00:00":
        reset_daily_status()
        update_cron_status("daily_status_reset", "Completed")
        print("\n\t[00:00 Daily Reset] Reset operational statuses and cycled EDGAR filings", end="", flush=True)

    # 2. Always Run 24/7: 5-Minute Quote Snapshot (only Schwab jobs depend on token_ok!)
    token_ok, token_reason = check_schwab_refresh_token()
    if token_ok:
        clear_ntfy_cooldown(
            "schwab_token",
            recovery_title="Gills Quant: Data Ingestion Restored",
            recovery_message=f"Schwab OAuth token verified at {date_str} {time_str} ET.",
        )
        q_res = dm.save_qVar_data(date_str, time_str)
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

    # 3. Custom Snippets & Price Alerts (plain Python — add any rule right here!)
    # Example:
    # aapl = db.price("AAPL")
    # if aapl and aapl >= 250.0:
    #     send_ntfy_cooldown("aapl_250", "Price Alert", f"AAPL hit ${aapl:.2f}!", hours=24)

    # 4. Paper Trading (NYSE Regular Hours Only — aware of holidays & 13:00 early closes)
    if is_nyse_rth(dt_et):
        from strategies.gill_01_paper_runner import run_paper_tick
        run_bg("paper_tick", run_paper_tick, date_str, time_str)

    # 5. Daily Scheduled Pipeline (auto catches up if missed; runs on background thread)
    run_daily("sec_ticker_cik_map", after="03:15", now_time_str=time_str, fn=step_sec_cik_map)
    run_daily("sec_rss_filings",    after="03:20", now_time_str=time_str, fn=step_sec_rss_filings)
    run_daily("sec_xbrl_facts",     after="03:25", now_time_str=time_str, fn=step_sec_xbrl_facts)

    if token_ok:
        run_daily(
            "daily_fundamentals",
            after="04:00",
            now_time_str=time_str,
            retries=3,
            retry_delay_sec=15.0,
            fn=lambda: step_daily_fundamentals(dm, date_str),
        )

    next_day = (dt_et + timedelta(days=1)).strftime("%Y-%m-%d")
    run_daily(
        "universe_regeneration",
        after="23:30",
        now_time_str=time_str,
        fn=lambda: step_universe_regeneration(dm, next_day, token_ok),
    )
    run_daily("retention_trim",      after="23:40", now_time_str=time_str, fn=lambda: step_retention_trim(dm))
    run_daily("monthly_cold_backup", after="23:45", now_time_str=time_str, fn=lambda: step_monthly_compaction(dm, date_str))
    run_daily("daily_notification",  after="23:55", now_time_str=time_str, fn=send_daily_notification)

    if not daemon_mode:
        wait_bg_jobs()

    ping_healthcheck()
    print(f" ({tm.time() - st:.2f} seconds)", flush=True)


def run_daemon_loop():
    """Continuous 5-minute systemd service loop (`Restart=always`)."""
    print("[Gills Quant Master Service] Started continuous 5-minute loop.", flush=True)
    last_slot = None
    while True:
        cur = now_et()
        slot_dt = cur.replace(minute=(cur.minute // 5) * 5, second=0, microsecond=0)
        slot_key = slot_dt.strftime("%Y-%m-%d %H:%M")
        if slot_key != last_slot and cur.second >= 2:
            last_slot = slot_key
            try:
                run_tick(daemon_mode=True)
            except Exception as e:
                print(f"[Master Loop Error] {e}", flush=True)

        # Sleep precisely until +2s after the next 5-minute wall-clock mark
        now_after = now_et()
        secs_into_5m = (now_after.minute % 5) * 60 + now_after.second + now_after.microsecond / 1_000_000.0
        sleep_s = max(1.0, (300.0 - secs_into_5m) + 2.0)
        tm.sleep(min(sleep_s, 30.0))


def main():
    parser = argparse.ArgumentParser(description="Gills Quant Master Control Script")
    parser.add_argument("--daemon", action="store_true", help="Run continuously as a 5-minute systemd service")
    args = parser.parse_args()
    if args.daemon:
        run_daemon_loop()
    else:
        run_tick(daemon_mode=False)


if __name__ == "__main__":
    main()
