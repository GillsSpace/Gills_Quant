import unittest
import json
import tempfile
import shutil
from pathlib import Path

from logic.lib_files import (
    update_status,
    update_cron_status,
    reset_daily_status,
    DEFAULT_CRON_STATUS,
    setup_dir_structure,
    get_config,
    run_daily,
    wait_bg_jobs,
)
from logic.lib_notifications import send_ntfy_cooldown, clear_ntfy_cooldown
from logic.lib_clients import validate_tokens_sqlite_file, install_tokens_db
import sqlite3
from unittest.mock import patch

class TestLibFiles(unittest.TestCase):

    def setUp(self):
        """Create an isolated temporary directory and status/filings fixture paths.

        Returns
        -------
        None
            Initializes temporary test directory attributes.

        Notes
        -----
        [AI written]
        """
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)
        self.status_file = self.test_path / 'status.json'
        self.universes_dir = self.test_path / 'universes'
        self.universes_dir.mkdir(parents=True, exist_ok=True)
        self.filings_file = self.universes_dir / 'todays_filing_symbols.json'

    def tearDown(self):
        """Delete the temporary test directory after each test case.

        Returns
        -------
        None
            Removes ``self.test_dir`` recursively ignoring errors.

        Notes
        -----
        [AI written]
        """
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_update_status_and_nested_merge(self):
        """Verify ``update_status`` creates ``status.json`` and merges nested dictionaries.

        Returns
        -------
        None
            Asserts nested keys in ``cron_status`` are merged rather than overwritten.

        Notes
        -----
        [AI written]
        """
        # Initial write
        update_status({
            "hot_db_symbols_count": 100,
            "cron_status": {"daily_status_reset": "Completed", "sec_ticker_cik_map": "Scheduled"}
        }, base_path=self.test_path)

        with open(self.status_file, 'r') as f:
            s1 = json.load(f)
        self.assertEqual(s1["hot_db_symbols_count"], 100)
        self.assertEqual(s1["cron_status"]["daily_status_reset"], "Completed")
        self.assertEqual(s1["cron_status"]["sec_ticker_cik_map"], "Scheduled")

        # Nested update to cron_status should merge, not overwrite other entries
        update_status({
            "cron_status": {"sec_ticker_cik_map": "Completed", "sec_rss_filings": "Completed"}
        }, base_path=self.test_path)

        with open(self.status_file, 'r') as f:
            s2 = json.load(f)
        self.assertEqual(s2["hot_db_symbols_count"], 100)
        self.assertEqual(s2["cron_status"]["daily_status_reset"], "Completed")
        self.assertEqual(s2["cron_status"]["sec_ticker_cik_map"], "Completed")
        self.assertEqual(s2["cron_status"]["sec_rss_filings"], "Completed")

    def test_reset_daily_status_logic(self):
        """Verify ``reset_daily_status`` rolls filing counts, prunes legacy keys, and resets jobs.

        Returns
        -------
        None
            Asserts updated counters, cleared filings file, and reset cron matrix.

        Notes
        -----
        [AI written]
        """
        initial_data = {
            "u00_symbols_count": 9800,
            "hot_db_symbols_count": 9800,
            "edgar_filings_symbols_today": 42,
            "edgar_filings_symbols_yesterday": 10,
            "fundamental_data_pulled_today": True,
            "cron_status": {
                "daily_status_reset": "Scheduled",
                "sec_ticker_cik_map": "Completed",
                "sec_rss_filings": "Completed",
                "sec_xbrl_facts": "Completed",
                "daily_fundamentals": "Completed",
                "fundamental_retry": "Completed",
                "retention_trim": "Scheduled",
            }
        }
        with open(self.status_file, 'w') as f:
            json.dump(initial_data, f)

        # Setup test filings file
        with open(self.filings_file, 'w') as f:
            json.dump(["AAPL", "MSFT"], f)

        reset_daily_status(base_path=self.test_path)

        self.assertTrue(self.status_file.exists())
        with open(self.status_file, 'r') as f:
            res = json.load(f)

        # Check that yesterday's filings took today's count (42) and today is 0
        self.assertEqual(res['edgar_filings_symbols_yesterday'], 42)
        self.assertEqual(res['edgar_filings_symbols_today'], 0)

        # Check fundamental flag reset
        self.assertFalse(res['fundamental_data_pulled_today'])

        # Check cron status reset with all highlighted jobs set to Scheduled
        self.assertEqual(res['cron_status']['daily_status_reset'], 'Scheduled')
        self.assertEqual(res['cron_status']['sec_edgar_pipeline'], 'Scheduled')
        self.assertEqual(res['cron_status']['daily_fundamentals'], 'Scheduled')
        self.assertEqual(res['cron_status']['universe_regeneration'], 'Scheduled')
        self.assertEqual(res['cron_status']['nightly_compaction'], 'Scheduled')
        self.assertEqual(res['cron_status']['daily_notification'], 'Scheduled')
        self.assertIn('status_date', res)

        # Check persistent fields preserved & legacy keys pruned
        self.assertEqual(res['u00_symbols_count'], 9800)
        self.assertNotIn('hot_db_symbols_count', res)
        self.assertNotIn('fundamental_retry', res['cron_status'])
        self.assertNotIn('retention_trim', res['cron_status'])
        self.assertNotIn('sec_ticker_cik_map', res['cron_status'])

        # Check filing cache cleared
        with open(self.filings_file, 'r') as f:
            cleared_filings = json.load(f)
        self.assertEqual(cleared_filings, [])

    def test_update_cron_status_individual_job(self):
        """Verify updating a single cron job status preserves sibling job entries.

        Returns
        -------
        None
            Asserts only the targeted key in ``cron_status`` changes.

        Notes
        -----
        [AI written]
        """
        initial_data = {
            "cron_status": DEFAULT_CRON_STATUS.copy()
        }
        with open(self.status_file, 'w') as f:
            json.dump(initial_data, f)

        update_cron_status("sec_edgar_pipeline", "Completed", base_path=self.test_path)

        with open(self.status_file, 'r') as f:
            res = json.load(f)

        self.assertEqual(res['cron_status']['sec_edgar_pipeline'], 'Completed')
        self.assertEqual(res['cron_status']['daily_status_reset'], 'Scheduled')
        self.assertEqual(res['cron_status']['daily_fundamentals'], 'Scheduled')

    def test_corrupted_status_json_recovery(self):
        """Verify ``reset_daily_status`` recovers cleanly from a malformed ``status.json`` file.

        Returns
        -------
        None
            Asserts valid default status keys are rewritten after JSON parse failure.

        Notes
        -----
        [AI written]
        """
        with open(self.status_file, 'w') as f:
            f.write("{invalid json content---")

        reset_daily_status(base_path=self.test_path)

        self.assertTrue(self.status_file.exists())
        with open(self.status_file, 'r') as f:
            res = json.load(f)

        self.assertEqual(res['cron_status']['daily_status_reset'], 'Scheduled')
        self.assertEqual(res['edgar_filings_symbols_today'], 0)
        self.assertFalse(res['fundamental_data_pulled_today'])

    def test_secret_config_and_run_daily_catchup_and_retries(self):
        """Verify secret config loading plus ``run_daily`` catch-up, retry, and untracked modes.

        Returns
        -------
        None
            Asserts config overrides, retry recovery, deduplication, and midnight reset cleanup.

        Notes
        -----
        [AI written]
        """
        secrets_dir = self.test_path / "secrets"
        secrets_dir.mkdir(parents=True, exist_ok=True)
        (secrets_dir / "config.json").write_text(json.dumps({"portal_port": 5555, "ntfy_topic": "priv_topic"}))

        cfg = get_config(base_path=self.test_path)
        self.assertEqual(cfg["portal_port"], 5555)
        self.assertEqual(cfg["ntfy_topic"], "priv_topic")

        calls = {"count": 0}
        def flaky_job():
            """Fail on the first call and succeed on subsequent calls to exercise retry logic.

            Returns
            -------
            None
                Increments ``calls['count']`` and raises ``RuntimeError`` on the first invocation.

            Notes
            -----
            [AI written]
            """
            calls["count"] += 1
            if calls["count"] < 2:
                raise RuntimeError("transient network hiccup")

        # Before scheduled time -> does not run, registers 'Scheduled'
        ran_early = run_daily("custom_alert_job", after="04:00", now_time_str="03:55", fn=flaky_job, background=False, base_path=self.test_path)
        self.assertFalse(ran_early)
        self.assertEqual(calls["count"], 0)

        # Past scheduled time (08:15 catch-up!) -> retries once and marks Completed
        ran_catchup = run_daily(
            "custom_alert_job",
            after="04:00",
            now_time_str="08:15",
            fn=flaky_job,
            retries=2,
            retry_delay_sec=0.01,
            background=False,
            base_path=self.test_path,
        )
        self.assertTrue(ran_catchup)
        self.assertEqual(calls["count"], 2)
        res = json.loads(self.status_file.read_text())
        self.assertEqual(res["cron_status"]["custom_alert_job"], "Completed")

        # Subsequent tick same day -> skipped because already Completed
        ran_again = run_daily("custom_alert_job", after="04:00", now_time_str="08:20", fn=flaky_job, background=False, base_path=self.test_path)
        self.assertFalse(ran_again)
        self.assertEqual(calls["count"], 2)

        # Untracked custom tasks (track_status=False) do not pollute status.json['cron_status']
        untracked_calls = {"count": 0}
        ran_untracked = run_daily(
            "untracked_alert",
            after="04:00",
            now_time_str="08:25",
            fn=lambda: untracked_calls.__setitem__("count", untracked_calls["count"] + 1),
            background=False,
            base_path=self.test_path,
            track_status=False,
        )
        self.assertTrue(ran_untracked)
        self.assertFalse(
            run_daily(
                "untracked_alert",
                after="04:00",
                now_time_str="08:30",
                fn=lambda: untracked_calls.__setitem__("count", untracked_calls["count"] + 1),
                background=False,
                base_path=self.test_path,
                track_status=False,
            )
        )
        self.assertEqual(untracked_calls["count"], 1)
        res_untracked = json.loads(self.status_file.read_text())
        self.assertNotIn("untracked_alert", res_untracked.get("cron_status", {}))

        # Midnight reset restores DEFAULT_CRON_STATUS and drops non-highlight keys
        reset_daily_status(base_path=self.test_path)
        res_after_reset = json.loads(self.status_file.read_text())
        self.assertEqual(set(res_after_reset["cron_status"].keys()), set(DEFAULT_CRON_STATUS.keys()))

    @patch("logic.lib_notifications.send_ntfy_notification")
    def test_ntfy_cooldown_and_recovery(self, mock_send):
        """Verify ``send_ntfy_cooldown`` suppresses duplicates and ``clear_ntfy_cooldown`` notifies once.

        Parameters
        ----------
        mock_send : MagicMock
            Patched ``send_ntfy_notification`` callable.

        Returns
        -------
        None
            Asserts expected send counts and boolean return values.

        Notes
        -----
        [AI written]
        """
        sent1 = send_ntfy_cooldown("schwab_token", "Expired", "Token down", hours=6.0, base_path=self.test_path)
        sent2 = send_ntfy_cooldown("schwab_token", "Expired", "Token still down", hours=6.0, base_path=self.test_path)
        self.assertTrue(sent1)
        self.assertFalse(sent2)
        self.assertEqual(mock_send.call_count, 1)

        recovered = clear_ntfy_cooldown("schwab_token", "Restored", "Token back", base_path=self.test_path)
        self.assertTrue(recovered)
        self.assertEqual(mock_send.call_count, 2)
        # Second clear when not active is a no-op
        self.assertFalse(clear_ntfy_cooldown("schwab_token", "Restored", "Token back", base_path=self.test_path))

    @patch("logic.lib_notifications.send_ntfy_notification")
    def test_atomic_tokens_db_validation_and_install(self, _mock_send):
        """Verify ``install_tokens_db`` rejects corrupt bytes and installs valid SQLite atomically.

        Parameters
        ----------
        _mock_send : MagicMock
            Patched ``send_ntfy_notification`` callable (unused).

        Returns
        -------
        None
            Asserts rejection of invalid payloads and successful installation of valid DB bytes.

        Notes
        -----
        [AI written]
        """
        target_db = self.test_path / "secrets" / "tokens.db"
        target_db.parent.mkdir(parents=True, exist_ok=True)

        with self.assertRaises(ValueError):
            install_tokens_db(b"not a sqlite file at all", tokens_db=target_db)
        self.assertFalse(target_db.exists())

        # Build a valid WAL-mode candidate SQLite tokens.db
        cand = self.test_path / "candidate_tokens.db"
        conn = sqlite3.connect(cand)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE schwabdev (access_token_issued TEXT, refresh_token_issued TEXT, access_token TEXT, refresh_token TEXT, id_token TEXT, expires_in INTEGER, token_type TEXT, scope TEXT)"
        )
        conn.execute(
            "INSERT INTO schwabdev VALUES ('2026-12-07T12:00:00+00:00', '2026-12-07T12:00:00+00:00', 'acc_123456789012345', 'ref_123456789012345', '', 1800, 'Bearer', 'api')"
        )
        conn.commit()
        conn.close()

        ok, msg = validate_tokens_sqlite_file(cand)
        self.assertTrue(ok, msg)

        res = install_tokens_db(cand.read_bytes(), tokens_db=target_db)
        self.assertEqual(res["status"], "Success")
        self.assertTrue(target_db.exists())

        # Re-installing over an existing tokens.db leaves NO .db.bak, .tmp*, -wal, or -shm files
        res2 = install_tokens_db(cand.read_bytes(), tokens_db=target_db)
        self.assertEqual(res2["status"], "Success")
        self.assertEqual([p.name for p in target_db.parent.iterdir()], ["tokens.db"])

if __name__ == '__main__':
    unittest.main()
