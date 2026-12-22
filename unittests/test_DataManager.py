import sys
import os
import json
import shutil
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime, timedelta, date, timezone

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.DataManager import DataManager
from logic.UniverseManager import UniverseManager as UM
from logic import lib_parquet as ps
from logic.DataReader import DataReader
from logic.lib_edgar import (
    extract_all_sec_filings,
    extract_point_in_time_sec_fundamentals,
    lookup_cik,
    rows_to_edgar_df,
    sync_month_edgar_parquet,
)


class TestDataManagerAndParquetLakehouse(unittest.TestCase):

    def setUp(self):
        """Create isolated temporary lakehouse/log directories and patch external dependencies.

        Returns
        -------
        None
            Overrides ``DataManager``, ``DataReader``, and ``UniverseManager`` paths for testing.

        Notes
        -----
        [AI written]
        """
        self.test_dir = Path(tempfile.mkdtemp())

        self.orig_data_path = DataManager.data_path
        self.orig_reader_data_path = DataReader.data_path
        self.orig_staging_path = DataManager.staging_path
        self.orig_months_path = DataManager.months_path
        self.orig_historic_daily_path = DataManager.historic_daily_path
        self.orig_reference_path = DataManager.reference_path
        self.orig_log_path = DataManager.log_path
        self.orig_master_universe = DataManager.master_universe
        self.orig_um_dict = UM.universe_dict.copy()

        DataManager.data_path = self.test_dir / 'data'
        DataManager.staging_path = DataManager.data_path / 'staging'
        DataManager.months_path = DataManager.data_path / 'months'
        DataManager.historic_daily_path = DataManager.data_path / 'historic_daily'
        DataManager.reference_path = DataManager.data_path / 'reference'
        DataManager.log_path = self.test_dir / 'logs'
        DataManager.master_universe = 'u_test'

        UM.universe_dict['u_test'] = {'in': [], 'out': []}

        self.gen_csv_patcher = patch("logic.DataManager.UM.gen_csv")
        self.mock_gen_csv = self.gen_csv_patcher.start()

        self.update_status_patcher = patch("logic.lib_files.update_status")
        self.mock_update_status = self.update_status_patcher.start()

        DataManager.ensure_dirs()
        self.dm = DataManager()
        DataReader.data_path = DataManager.data_path

    def tearDown(self):
        """Stop patches, restore class attributes, and remove the temporary test directory.

        Returns
        -------
        None
            Restores global paths and cleans up ``self.test_dir``.

        Notes
        -----
        [AI written]
        """
        self.gen_csv_patcher.stop()
        self.update_status_patcher.stop()

        DataManager.data_path = self.orig_data_path
        DataReader.data_path = self.orig_reader_data_path
        DataManager.staging_path = self.orig_staging_path
        DataManager.months_path = self.orig_months_path
        DataManager.historic_daily_path = self.orig_historic_daily_path
        DataManager.reference_path = self.orig_reference_path
        DataManager.log_path = self.orig_log_path
        DataManager.master_universe = self.orig_master_universe
        UM.universe_dict = self.orig_um_dict

        shutil.rmtree(self.test_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Directory Setup, Logging & Naming Continuity
    # -------------------------------------------------------------------------
    def test_init_creates_lakehouse_directories_and_preserves_constants(self):
        """Verify lakehouse directories are initialized and core field count constants are preserved.

        Returns
        -------
        None
            Asserts required subdirectories exist and field lists retain expected lengths.

        Notes
        -----
        [AI written]
        """
        self.assertTrue((DataManager.data_path / 'staging').exists())
        self.assertTrue((DataManager.data_path / 'months').exists())
        self.assertTrue((DataManager.data_path / 'historic_daily').exists())
        self.assertTrue((DataManager.data_path / 'reference').exists())
        self.assertTrue(DataManager.log_path.exists())
        self.assertEqual(len(DataManager.quote_fields), 36)
        self.assertEqual(len(DataManager.fundamental_fields), 78)
        self.assertIn('reference.isHardToBorrow', DataManager.extra_quote_fields)
        self.assertIn('fundamental.sharesOutstanding', DataManager.extra_fundamental_fields)

    def test_log_error_helpers(self):
        """Verify symbol and category error logging helpers write to monthly log files.

        Returns
        -------
        None
            Asserts logged tokens appear in the expected monthly error logs.

        Notes
        -----
        [AI written]
        """
        DataManager._log_error_symbols(["BAD1", "BAD2"])
        DataManager._log_error_categories(["F"], "reference.exchange")
        current_month = datetime.now().strftime('%m_%Y')
        self.assertIn("BAD1", (DataManager.log_path / f"symbol_errors__{current_month}.log").read_text())
        self.assertIn("F", (DataManager.log_path / f"category_errors__{current_month}.log").read_text())

    def test_log_error_symbols_deduplicates_same_day(self):
        """Verify identical symbol error sets are deduplicated within the same ET date.

        Returns
        -------
        None
            Asserts duplicate same-day entries are skipped while changed sets and new days append.

        Notes
        -----
        [AI written]
        """
        day1 = datetime(2026, 12, 8, 10, 0, 0)
        day2 = datetime(2026, 12, 9, 10, 0, 0)
        log_file = DataManager.log_path / "symbol_errors__12_2026.log"

        with patch("logic.DataManager.now_et", return_value=day1):
            DataManager._log_error_symbols(["B", "A"])
            DataManager._log_error_symbols(["A", "B"])  # duplicate same day -> skipped
            DataManager._log_error_symbols(["A", "C"])  # changed set -> appended

        with patch("logic.DataManager.now_et", return_value=day2):
            DataManager._log_error_symbols(["A", "C"])  # new ET day -> appended

        lines = [ln for ln in log_file.read_text().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].endswith("Errors for symbols: ['A', 'B']"))
        self.assertTrue(lines[1].endswith("Errors for symbols: ['A', 'C']"))
        self.assertTrue(lines[2].startswith("2026-12-09") and lines[2].endswith("Errors for symbols: ['A', 'C']"))

    # -------------------------------------------------------------------------
    # 2. 5m Quote Ingestion, Edge Cases & Compaction
    # -------------------------------------------------------------------------
    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    @patch("logic.DataManager.UM.return_universe_list", return_value=["AAPL", "TQQQ"])
    def test_save_qvar_non_duplicate_fields_and_zero_sanitization(self, mock_univ, mock_raw):
        """Verify 5m staging, extended ``0.0`` sanitization, ``bar_volume_5m``, compaction, and ``Panel`` APIs.

        Parameters
        ----------
        mock_univ : MagicMock
            Patched ``UniverseManager.return_universe_list``.
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts sanitized values, delta volumes, invalid symbol logs, and panel conversions.

        Notes
        -----
        [AI written]
        """
        tick_1 = pl.DataFrame([
            {
                "ident": "AAPL",
                "quote.mark": 350.0,
                "quote.bidPrice": 349.95,
                "quote.askPrice": 350.05,
                "quote.totalVolume": 1_000_000,
                "quote.securityStatus": "Normal",
                "quote.lastMICId": "XNAS",
                "reference.isHardToBorrow": False,
                "reference.isShortable": True,
                "reference.htbRate": 0.0,
                "regular.regularMarketLastPrice": 350.0,
                "extended.mark": 0.0,
                "extended.askPrice": 0.0,
                "extended.quoteTime": 0,
            },
            {
                "ident": "TQQQ",
                "quote.mark": 52.0,
                "quote.totalVolume": 500_000,
                "quote.securityStatus": "Normal",
                "reference.isHardToBorrow": True,
                "reference.isShortable": True,
                "reference.htbRate": 0.0,
                "regular.regularMarketLastPrice": 52.27,
                "extended.mark": 52.10,
                "extended.quoteTime": 1796201992152,
            },
            {
                "ident": "errors",
                "invalidSymbols": ["FAKE_SYM_99"],
            },
        ])
        mock_raw.return_value = (tick_1, [])
        res1 = DataManager.save_qVar_data("2026-08-14", "09:30")
        self.assertTrue(res1["success"])
        self.assertEqual(res1["symbols_written"], 2)

        # Second tick at 09:35 to verify incremental bar_volume_5m delta
        tick_2 = tick_1.filter(pl.col("ident") != "errors").with_columns(
            (pl.col("quote.totalVolume") + 250_000).alias("quote.totalVolume"),
            (pl.col("quote.mark") + 1.0).alias("quote.mark"),
        )
        mock_raw.return_value = (tick_2, [])
        DataManager.save_qVar_data("2026-08-14", "09:35")

        # Verify invalidSymbols logged cleanly
        current_month = datetime.now().strftime('%m_%Y')
        sym_log = DataManager.log_path / f"symbol_errors__{current_month}.log"
        self.assertTrue(sym_log.exists())
        self.assertIn("FAKE_SYM_99", sym_log.read_text())

        # Verify extended.mark == 0.0 (quoteTime == 0) sanitized to null on AAPL, kept 52.10 on TQQQ
        q_df = DataReader.return_schwab_5m(day="2026-08-14", fmt="polars")
        aapl_0935 = q_df.filter((pl.col("ident") == "AAPL") & (pl.col("time") == "09:35")).row(0, named=True)
        tqqq_0935 = q_df.filter((pl.col("ident") == "TQQQ") & (pl.col("time") == "09:35")).row(0, named=True)
        self.assertIsNone(aapl_0935["extended.mark"])
        self.assertAlmostEqual(tqqq_0935["extended.mark"], 52.10)
        self.assertTrue(tqqq_0935["reference.isHardToBorrow"])
        self.assertEqual(aapl_0935["bar_volume_5m"], 250_000)

        # Verify compact_month produces quotes_5m.parquet + SHA256SUMS
        DataManager.compact_month(8, 2026, overwrite_existing=True)
        m_dir = DataManager.data_path / "months" / "2026-08"
        self.assertTrue((m_dir / "quotes_5m.parquet").exists())
        self.assertTrue((m_dir / "SHA256SUMS").exists())

        # Verify Panel ergonomics (.to_polars(), .to_pandas(), .to_numpy(), .to_xarray(), .slice_window())
        p = DataReader.build_panel_5m(["quote.mark", "bar_volume_5m"], start="2026-08-14", end="2026-08-14", adjust=False)
        self.assertEqual(p["quote.mark"].shape, (2, 2))
        self.assertEqual(p.to_polars("quote.mark").shape, (2, 3))
        self.assertEqual(p.to_pandas("quote.mark").shape, (2, 2))
        self.assertEqual(p.slice_window(end_idx=1, lookback=1, var="quote.mark").shape, (1, 2))
        xr_ds = p.to_xarray()
        self.assertIn("quote.mark", xr_ds.data_vars)
        xr_ds.close()

    # -------------------------------------------------------------------------
    # 3. Lossless Fundamentals, Unseen Categories & Corporate Actions
    # -------------------------------------------------------------------------
    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    @patch("logic.DataManager.UM.return_universe_list", return_value=["AAPL", "FOR_SYM"])
    def test_save_fvar_lossless_categories_and_corporate_actions_fallback(self, mock_univ, mock_raw):
        """Verify lossless fundamental categories, unseen-code logging, and corporate-action fallbacks.

        Parameters
        ----------
        mock_univ : MagicMock
            Patched ``UniverseManager.return_universe_list``.
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts category preservation, error logging, Schwab fallback, and Alpaca stock dividends.

        Notes
        -----
        [AI written]
        """
        df_fund = pl.DataFrame([
            {
                "ident": "AAPL",
                "quote.closePrice": 200.0,
                "fundamental.peRatio": 30.5,
                "fundamental.sharesOutstanding": 15_000_000_000,
                "fundamental.divExDate": "2026-08-15T00:00:00Z",
                "fundamental.divPayAmount": 0.50,
                "assetSubType": "COE",
                "reference.exchange": "Q",
                "reference.cusip": "037833100",
            },
            {
                "ident": "TX_SYM",
                "quote.closePrice": 18.0,
                "assetSubType": "COE",
                "reference.exchange": "F",  # Known NYSE Texas exchange: stored without logging error
            },
            {
                "ident": "FOR_SYM",
                "quote.closePrice": 12.0,
                "assetSubType": "COE",
                "reference.exchange": "X",  # Unseen category: logged AND preserved losslessly!
                "reference.fsiCode": "D",
            },
        ])
        mock_raw.return_value = (df_fund, [])
        self.assertFalse(DataManager.has_fundamental_data("2026-08-15"))
        self.assertTrue(DataManager.save_fVar_data("2026-08-15"))
        self.assertTrue(DataManager.has_fundamental_data("2026-08-15"))

        # Known exchange 'F' preserved without category error; unseen 'X' logged AND preserved as 'X' (not NaN!)
        tx_stored = DataReader.return_schwab_1d(ident="TX_SYM", start="2026-08-15", end="2026-08-15", fmt="polars")
        self.assertEqual(tx_stored["reference.exchange"][0], "F")
        f_stored = DataReader.return_schwab_1d(ident="FOR_SYM", start="2026-08-15", end="2026-08-15", fmt="polars")
        self.assertEqual(f_stored["reference.exchange"][0], "X")
        self.assertEqual(f_stored["reference.fsiCode"][0], "D")
        current_month = datetime.now().strftime('%m_%Y')
        cat_log = DataManager.log_path / f"category_errors__{current_month}.log"
        self.assertTrue(cat_log.exists())
        cat_text = cat_log.read_text()
        self.assertIn("X", cat_text)
        self.assertNotIn("'F'", cat_text)

        # Test Schwab dividend fallback when Alpaca fails
        with patch("logic.lib_clients.create_client_alpaca_corporate_actions", side_effect=Exception("Alpaca down")):
            DataManager.save_corporate_actions_for_day("2026-08-15")

        ca_df = DataReader.return_actions(ident="AAPL", start="2026-08-15", end="2026-08-15", fmt="polars")
        self.assertEqual(len(ca_df), 1)
        self.assertAlmostEqual(ca_df["corporate.divAmount"][0], 0.50)

        # Test Alpaca stock_dividend -> corporate.splitRatio = 1.05
        with patch("logic.lib_clients.create_client_alpaca_corporate_actions") as mock_ac_fn:
            mock_ac = MagicMock()
            mock_ac.get_corporate_actions.return_value = {
                "stock_dividends": [{"symbol": "AAPL", "ex_date": "2026-08-16", "rate": 0.05}]
            }
            mock_ac_fn.return_value = mock_ac
            DataManager.save_corporate_actions_for_day("2026-08-16")

        ca_sp = DataReader.return_actions(ident="AAPL", start="2026-08-16", end="2026-08-16", fmt="polars")
        self.assertAlmostEqual(ca_sp["corporate.splitRatio"][0], 1.05)

    # -------------------------------------------------------------------------
    # 4. 20-Year Actual-Price Un-Adjustment & EOD Daily Append
    # -------------------------------------------------------------------------
    def test_20y_actual_price_unadjustment_and_pit_panel_historic(self):
        """Verify split un-adjustment, EOD bar append, and historic daily panel reads.

        Returns
        -------
        None
            Asserts reconstructed actual-price OHLCV and EOD upsert values.

        Notes
        -----
        [AI written]
        """
        # Simulate AAPL 2006 candle ($3.25428575 split-adjusted by 7x and 4x = 28x -> $91.12 actual)
        ts_2006 = int(datetime(2006, 12, 4, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        ts_2026 = int(datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        candles = [
            {"datetime": ts_2006, "open": 3.2814285, "high": 3.2875, "low": 3.23214275, "close": 3.25428575, "volume": 710282680},
            {"datetime": ts_2026, "open": 350.0, "high": 355.0, "low": 348.0, "close": 352.0, "volume": 30000000},
        ]
        splits = [{"date": "2014-06-09", "ratio": 7.0}, {"date": "2020-08-31", "ratio": 4.0}]
        df_unadj = ps.unadjust_schwab_daily_candles(candles, "AAPL", splits)
        row_2006 = df_unadj.filter(pl.col("day") == date(2006, 12, 4)).row(0, named=True)
        self.assertAlmostEqual(row_2006["close"], 91.12, places=2)
        self.assertEqual(row_2006["volume"], 25367239)

        # Save to historic_daily/bars_1d.parquet and append an EOD quote bar
        ps.atomic_write_parquet(df_unadj, DataManager.data_path / "historic_daily" / "bars_1d.parquet")
        eod_quotes = pl.DataFrame([{
            "ident": "AAPL",
            "quote.openPrice": 352.07,
            "quote.highPrice": 352.305,
            "quote.lowPrice": 349.46,
            "regular.regularMarketLastPrice": 350.95,
            "quote.totalVolume": 30858028,
        }])
        n_appended = ps.append_daily_bars_from_quotes("2026-12-02", eod_quotes, data_path=DataManager.data_path)
        self.assertEqual(n_appended, 1)

        p1d = DataReader.build_panel_1d_historic(["close", "volume"], start="2006-01-01", end="2026-12-03", adjust="none")
        self.assertEqual(p1d["close"].shape, (3, 1))
        self.assertAlmostEqual(float(p1d["close"][0, 0]), 91.12, places=2)
        self.assertAlmostEqual(float(p1d["close"][2, 0]), 350.95, places=2)
        self.assertEqual(DataManager.available_days("1d"), ["2006-12-04", "2026-12-01", "2026-12-02"])

    def test_unadjust_skips_unadjusted_schwab_split(self):
        """Verify ``unadjust_schwab_daily_candles`` avoids double-adjusting raw Schwab splits.

        Returns
        -------
        None
            Asserts reverse/forward unadjusted splits stay untouched while adjusted splits un-adjust.

        Notes
        -----
        [AI written]
        """
        d1 = int(datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        d2 = int(datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

        # Case 1: GDHG-style 1:80 reverse split already unadjusted by Schwab (0.064 -> 4.52)
        df_rev = ps.unadjust_schwab_daily_candles(
            [
                {"datetime": d1, "open": 0.056, "high": 0.064, "low": 0.055, "close": 0.064, "volume": 63925528},
                {"datetime": d2, "open": 5.16, "high": 5.20, "low": 4.40, "close": 4.52, "volume": 161829},
            ],
            "GDHG",
            splits=[{"date": "2026-11-30", "ratio": 0.0125}],
        )
        self.assertAlmostEqual(df_rev.filter(pl.col("day") == date(2026, 11, 27))["close"][0], 0.064, places=4)

        # Case 2: RCBC-style 10:1 forward split already unadjusted by Schwab (424.59 -> 42.55)
        df_fwd = ps.unadjust_schwab_daily_candles(
            [
                {"datetime": d1, "open": 420.0, "high": 426.0, "low": 419.0, "close": 424.59, "volume": 210},
                {"datetime": d2, "open": 42.50, "high": 43.00, "low": 42.00, "close": 42.55, "volume": 2100},
            ],
            "RCBC",
            splits=[{"date": "2026-11-30", "ratio": 10.0}],
        )
        self.assertAlmostEqual(df_fwd.filter(pl.col("day") == date(2026, 11, 27))["close"][0], 424.59, places=4)

        # Case 3: Normal split-adjusted 10:1 forward split (120.0 -> 121.0 => 1200.0 actual)
        df_adj = ps.unadjust_schwab_daily_candles(
            [
                {"datetime": d1, "open": 119.0, "high": 121.0, "low": 118.0, "close": 120.0, "volume": 1000000},
                {"datetime": d2, "open": 120.5, "high": 122.0, "low": 119.5, "close": 121.0, "volume": 100000},
            ],
            "NVDA",
            splits=[{"date": "2026-11-30", "ratio": 10.0}],
        )
        self.assertAlmostEqual(df_adj.filter(pl.col("day") == date(2026, 11, 27))["close"][0], 1200.0, places=2)

    def test_unadjust_special_dividend_self_verifying(self):
        """Verify special-dividend add-back only adjusts continuous Schwab-subtracted events.

        Returns
        -------
        None
            Asserts continuous ``SC`` dividends are added back while unadjusted/outlier events are skipped.

        Notes
        -----
        [AI written]
        """
        t0 = int(datetime(2024, 3, 25, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        t1 = int(datetime(2024, 3, 28, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        t2 = int(datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        t3 = int(datetime(2024, 12, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        t4 = int(datetime(2024, 12, 3, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

        # Pre-split day (2024-03-25) sees 2:1 split on 2024-03-27 + $10 Schwab-subtracted SC on 2024-07-01
        # + $10 unadjusted SC on 2024-12-03 (open drops by $10 -> ignored)
        # + $50 outlier CD on 2024-12-03 (>25% yield -> ignored)
        candles = [
            {"datetime": t0, "open": 95.0, "high": 95.0, "low": 95.0, "close": 95.0, "volume": 2000},
            {"datetime": t1, "open": 95.0, "high": 95.0, "low": 95.0, "close": 95.0, "volume": 1000},
            {"datetime": t2, "open": 96.0, "high": 97.0, "low": 95.0, "close": 96.5, "volume": 1000},
            {"datetime": t3, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000},
            {"datetime": t4, "open": 90.0, "high": 91.0, "low": 89.0, "close": 90.5, "volume": 1000},
        ]
        splits = [{"date": "2024-03-27", "ratio": 2.0}]
        special_divs = [
            {"date": "2024-07-01", "amount": 10.0, "type": "SC"},  # continuous: (95-96)/10 = -0.10 -> add back!
            {"date": "2024-12-03", "amount": 10.0, "type": "SC"},  # dropped by $10: (100-90)/10 = 1.0 -> skip!
            {"date": "2024-12-03", "amount": 50.0, "type": "CD"},  # 55% yield -> skip!
        ]
        df = ps.unadjust_schwab_daily_candles(candles, "SPEC", splits=splits, special_divs=special_divs)
        # 2024-03-28 (post-split): 95.0 + 10.0 = 105.0
        self.assertAlmostEqual(df.filter(pl.col("day") == date(2024, 3, 28))["close"][0], 105.0, places=2)
        # 2024-03-25 (pre 2:1 split): 95.0 * 2.0 + 10.0 * 2.0 = 210.0
        self.assertAlmostEqual(df.filter(pl.col("day") == date(2024, 3, 25))["close"][0], 210.0, places=2)
        # 2024-12-02 (after 2024-07-01 SC, before skipped 2024-12-03 SC): untouched at 100.0
        self.assertAlmostEqual(df.filter(pl.col("day") == date(2024, 12, 2))["close"][0], 100.0, places=2)

    # -------------------------------------------------------------------------
    # 5. SEC EDGAR YTD vs Quarterly Separation & Self-Contained Monthly Slice
    # -------------------------------------------------------------------------
    def test_edgar_ytd_vs_quarterly_separation_and_monthly_self_contained_slice(self):
        """Verify standalone quarterly extraction, monthly baseline sync, and CIK lookup fallbacks.

        Returns
        -------
        None
            Asserts 9m YTD rejection, monthly Parquet baseline inclusion, and slash-ticker CIK resolution.

        Notes
        -----
        [AI written]
        """
        mock_facts = {
            "cik": 320193,
            "facts": {
                "us-gaap": {
                    "RevenueFromContractWithCustomerExcludingAssessedTax": {
                        "units": {
                            "USD": [
                                # 9-month YTD entry (272 days -> must be rejected as 'Q'!)
                                {"start": "2025-09-28", "end": "2026-06-27", "val": 364_357_000_000, "form": "10-Q", "filed": "2026-07-31", "fy": 2026, "fp": "Q3"},
                                # True 3-month standalone quarter (90 days -> must win!)
                                {"start": "2026-03-29", "end": "2026-06-27", "val": 109_417_000_000, "form": "10-Q", "filed": "2026-07-31", "fy": 2026, "fp": "Q3"},
                            ]
                        }
                    },
                    "Assets": {
                        "units": {
                            "USD": [
                                {"end": "2026-06-27", "val": 350_000_000_000, "form": "10-Q", "filed": "2026-07-31"}
                            ]
                        }
                    },
                }
            },
        }
        pit = extract_point_in_time_sec_fundamentals(mock_facts, "2026-08-15")
        self.assertAlmostEqual(pit["revenue"], 109_417_000_000.0)

        rows = extract_all_sec_filings(mock_facts, "AAPL", "0000320193")
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["fundamental.revenue"], 109_417_000_000.0)

        ed_df = rows_to_edgar_df(rows)
        all_ed_path = DataManager.data_path / "historic_daily" / "edgar_filings_all.parquet"
        ps.atomic_write_parquet(ed_df, all_ed_path)

        # July 31 filing must appear inside August's self-contained edgar_filings.parquet baseline!
        aug_ed_path = sync_month_edgar_parquet(2026, 8, ed_df, months_dir=DataManager.data_path / "months", all_filings_path=all_ed_path)
        self.assertIsNotNone(aug_ed_path)
        aug_loaded = pl.read_parquet(aug_ed_path)
        self.assertEqual(len(aug_loaded), 1)
        self.assertEqual(aug_loaded["ident"][0], "AAPL")

        # Verify slash-to-dash & preferred CIK lookup
        cik_map = {"BRK-B": "0001067983", "ABR": "0001253986"}
        self.assertEqual(lookup_cik("BRK/B", cik_map), "0001067983")
        self.assertEqual(lookup_cik("ABR/PRD", cik_map), "0001253986")

    # -------------------------------------------------------------------------
    # 6. Backup, Stats & Legacy Xarray Compatibility
    # -------------------------------------------------------------------------
    @patch("logic.DataManager.UM.return_universe_list", return_value=["SYM00000", "SYM00001"])
    def test_gen_test_db_stats_backup_and_panel_xarray(self, mock_univ):
        """Verify synthetic lakehouse generation, stats, backups, staging compaction, and xarray export.

        Parameters
        ----------
        mock_univ : MagicMock
            Patched ``UniverseManager.return_universe_list``.

        Returns
        -------
        None
            Asserts stats counts, backup directory creation, disk-size check, and xarray conversion.

        Notes
        -----
        [AI written]
        """
        DataManager.gen_test_db(num_days=3, num_idents=2, start_date="2026-11-10", num_full_nan_idents=0, random_day_skips=False)
        stats = DataManager.return_db_stats()
        self.assertEqual(stats["num_days"], 3)
        self.assertEqual(stats["num_idents"], 2)
        self.assertEqual(len(DataManager.available_days("5m")), 3)

        p_5m = DataReader.build_panel_5m(["quote.mark"], start="2026-11-10", end="2026-11-12", rth=False, adjust=False)
        ds_compat = p_5m.to_xarray()
        self.assertIn("quote.mark", ds_compat.data_vars)
        ds_compat.close()

        DataManager.create_backup()
        backup_dir = DataManager.data_path.parent / "data_backup"
        self.assertTrue((backup_dir / "months").exists())
        self.assertGreaterEqual(DataManager.get_lakehouse_disk_size_mb(), 0.0)
        compact_res = DataManager.compact_staging_days()
        self.assertEqual(compact_res["num_days_after"], 3)

    @patch("logic.lib_edgar.urllib.request.urlopen")
    def test_update_ticker_cik_map_isolated(self, mock_urlopen):
        """Verify ``update_ticker_cik_map`` parses SEC JSON and writes isolated cache files.

        Parameters
        ----------
        mock_urlopen : MagicMock
            Patched ``urllib.request.urlopen`` returning mock SEC JSON.

        Returns
        -------
        None
            Asserts ``AAPL`` is present in the returned mapping.

        Notes
        -----
        [AI written]
        """
        from logic.lib_edgar import update_ticker_cik_map
        test_cik_file = self.test_dir / "sec_ticker_cik.json"
        test_cik_pq = self.test_dir / "sec_ticker_cik.parquet"
        mock_urlopen.return_value.__enter__.return_value.read.return_value = b'{"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}'
        with patch("logic.lib_edgar.TICKER_CIK_CACHE_FILE", test_cik_file), \
             patch("logic.lib_edgar.TICKER_CIK_PARQUET_FILE", test_cik_pq):
            res = update_ticker_cik_map(max_retries=1)
        self.assertIn("AAPL", res)

    @patch("logic.lib_edgar.get_ticker_cik_map", return_value={"AAPL": "0000320193"})
    @patch("logic.lib_edgar.urllib.request.urlopen")
    def test_efts_and_rss_filing_persistence(self, mock_urlopen, mock_cik_map):
        """Verify Atom RSS fallback detection and incremental EDGAR store updates.

        Parameters
        ----------
        mock_urlopen : MagicMock
            Patched ``urllib.request.urlopen`` returning mock Atom XML.
        mock_cik_map : MagicMock
            Patched ``get_ticker_cik_map`` returning a minimal ticker map.

        Returns
        -------
        None
            Asserts detected filing symbol and non-null updated EDGAR snapshot.

        Notes
        -----
        [AI written]
        """
        from logic.lib_edgar import detect_todays_filing_symbols, update_current_edgar_data_file
        test_filings_file = self.test_dir / "todays_filing_symbols.json"
        test_parquet = self.test_dir / "current_edgar_data.parquet"
        rss_xml = b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry><title>10-Q - Apple Inc. (0000320193)</title></entry></feed>'
        mock_urlopen.return_value.__enter__.return_value.read.return_value = rss_xml

        with patch("logic.lib_edgar.TODAYS_FILING_SYMBOLS_FILE", test_filings_file), \
             patch("logic.lib_edgar.CURRENT_EDGAR_PARQUET_FILE", test_parquet):
            detected = detect_todays_filing_symbols(universe_symbols=["AAPL", "MSFT"], max_retries=1)
            self.assertEqual(detected, ["AAPL"])
            with patch("logic.lib_edgar.fetch_sec_company_facts", return_value={}):
                df_up = update_current_edgar_data_file(symbols_to_update=None, universe_symbols=["AAPL", "MSFT"], max_retries=1)
                self.assertIsNotNone(df_up)

    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    def test_23h_cross_midnight_sip_reset_and_post_close_eod_snapshot(self, mock_raw):
        """Verify cross-midnight deltas, SIP volume resets, and post-close EOD daily snapshots.

        Parameters
        ----------
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts preserved 00:00 delta, 04:00 SIP reset, regular/half-day EOD bars, and holiday skip.

        Notes
        -----
        [AI written]
        """
        # 1. Prior evening 23:55 tick with 10,000,000 cumulative volume
        mock_raw.return_value = (
            pl.DataFrame([{"ident": "AAPL", "quote.mark": 240.0, "quote.totalVolume": 10_000_000}]),
            [],
        )
        DataManager.save_qVar_data("2026-12-06", "23:55")

        # 2. Cross-midnight 00:00 tick in 23h trading (+1,500 shares -> 10,001,500)
        mock_raw.return_value = (
            pl.DataFrame([{"ident": "AAPL", "quote.mark": 240.25, "quote.totalVolume": 10_001_500}]),
            [],
        )
        DataManager.save_qVar_data("2026-12-07", "00:00")

        # 3. Pre-market SIP reset at 04:00 (totalVolume resets from 10,001,500 down to 4,200)
        mock_raw.return_value = (
            pl.DataFrame([{"ident": "AAPL", "quote.mark": 241.0, "quote.totalVolume": 4_200}]),
            [],
        )
        DataManager.save_qVar_data("2026-12-07", "04:00")

        # 4. Regular close + 15m (16:15 ET on Monday 2026-12-07) triggers EOD bars_1d snapshot
        mock_raw.return_value = (
            pl.DataFrame([{
                "ident": "AAPL",
                "quote.openPrice": 240.5,
                "quote.highPrice": 245.0,
                "quote.lowPrice": 239.8,
                "quote.mark": 244.2,
                "regular.regularMarketLastPrice": 244.0,
                "quote.totalVolume": 35_000_000,
            }]),
            [],
        )
        DataManager.save_qVar_data("2026-12-07", "16:15")

        # Compact day and verify 00:00 kept 1,500 and 04:00 recorded 4,200
        ps.compact_day("2026-12-07", data_path=DataManager.data_path, prune_old_staging=False)
        q_dec7 = DataReader.return_schwab_5m(day="2026-12-07", ident="AAPL", fmt="polars").sort("time")
        vol_by_time = {r["time"]: r["bar_volume_5m"] for r in q_dec7.iter_rows(named=True)}
        self.assertEqual(vol_by_time["00:00"], 1_500)
        self.assertEqual(vol_by_time["04:00"], 4_200)

        # Verify Black Friday half-day (2026-11-27) snapshots at 13:15 ET, while Thanksgiving (2026-11-26) is skipped
        DataManager.save_qVar_data("2026-11-26", "16:15")
        DataManager.save_qVar_data("2026-11-27", "13:15")
        b_df = DataReader.return_schwab_1d_historic(ident="AAPL", fmt="polars")
        days_saved = [d.strftime("%Y-%m-%d") for d in b_df["day"].to_list()]
        self.assertIn("2026-12-07", days_saved)
        self.assertIn("2026-11-27", days_saved)
        self.assertNotIn("2026-11-26", days_saved)

    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    def test_polars_freq_rth_time_overrides_and_asset_type(self, mock_raw):
        """Verify Polars frequency guardrails, RTH time overrides, ``asset_type`` validation, and compaction flags.

        Parameters
        ----------
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts invalid freq/asset_type errors, resampling results, XNYS caps, and compaction state.

        Notes
        -----
        [AI written]
        """
        for t in ("08:00", "09:30", "12:00", "12:15", "13:00", "15:00", "15:30", "17:00"):
            mock_raw.return_value = (pl.DataFrame([{"ident": "AAPL", "quote.mark": 200.0}]), [])
            DataManager.save_qVar_data("2026-08-14", t)

        # Daily / non-intraday freq on 5m quotes must raise ValueError
        with self.assertRaises(ValueError):
            DataReader.return_schwab_5m(day="2026-08-14", freq="1d", fmt="polars")
        with self.assertRaises(ValueError):
            DataReader.return_schwab_5m(day="2026-08-14", freq="1w", fmt="polars")
        with self.assertRaises(ValueError):
            DataReader.return_schwab_5m(day="2026-08-14", freq="7m", fmt="polars")

        # Polars duration resampling ('15m', '1h')
        q_15m = DataReader.return_schwab_5m(day="2026-08-14", rth=True, freq="15m", fmt="polars")
        self.assertEqual(q_15m["time"].to_list(), ["09:30", "12:00", "12:15", "13:00", "15:00", "15:30"])
        q_1h = DataReader.return_schwab_5m(day="2026-08-14", rth=True, freq="1h", fmt="polars")
        self.assertEqual(q_1h["time"].to_list(), ["12:00", "13:00", "15:00"])

        # rth=True with explicit start_time / end_time overrides 09:30..16:00 clock bounds
        q_midday = DataReader.return_schwab_5m(day="2026-08-14", rth=True, start_time="12:00", end_time="15:00", fmt="polars")
        self.assertEqual(q_midday["time"].to_list(), ["12:00", "12:15", "13:00", "15:00"])

        # asset_type validation rejects unknown values
        with self.assertRaises(ValueError):
            DataReader.available_idents(asset_type="crypto")
        with self.assertRaises(ValueError):
            DataReader.build_panel_5m(["quote.mark"], asset_type="bonds")

        # XNYS calendar RTH filtering: excludes Thanksgiving holiday (2026-11-26) & caps Black Friday half-day (2026-11-27) at 13:00
        for d_str in ("2026-11-26", "2026-11-27"):
            for t_str in ("10:00", "13:00", "14:00"):
                mock_raw.return_value = (pl.DataFrame([{"ident": "AAPL", "quote.mark": 220.0}]), [])
                DataManager.save_qVar_data(d_str, t_str)

        q_nov = DataReader.return_schwab_5m(idents="AAPL", start="2026-11-26", end="2026-11-27", rth=True, fmt="polars")
        nov_pairs = [(d.strftime("%Y-%m-%d"), t) for d, t in zip(q_nov["day"].to_list(), q_nov["time"].to_list())]
        self.assertEqual(nov_pairs, [("2026-11-27", "10:00"), ("2026-11-27", "13:00")])

        # build_panel_5m(..., adjust='split') works uniformly alongside bool adjust
        p_split = DataReader.build_panel_5m(["quote.mark"], start="2026-08-14", end="2026-08-14", idents=["AAPL"], adjust="split")
        self.assertEqual(p_split.shape[1], 1)

        # month_needs_compaction detects uncompacted staging/daily and clears once compacted
        self.assertTrue(DataManager.month_needs_compaction(2026, 8))
        DataManager.compact_month(month=8, year=2026, overwrite_existing=True)
        self.assertFalse(DataManager.month_needs_compaction(2026, 8))

    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    def test_lazy_format_and_tiered_panel_resolution_guardrails(self, mock_raw):
        """Verify ``fmt`` modes on all seven readers, tiered panel builders, and default lazy pushdown.

        Parameters
        ----------
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts return types, 5m-only rejections, overlay routing, and sort-skipping query plans.

        Notes
        -----
        [AI written]
        """
        import pandas as pd
        from logic.DataReader import DR

        # Seed minimal data across all 7 tables
        mock_raw.return_value = (pl.DataFrame([{
            "ident": "AAPL",
            "quote.mark": 250.0,
            "quote.closePrice": 248.0,
            "quote.totalVolume": 1_000_000,
            "fundamental.peRatio": 30.0,
            "assetSubType": "COE",
            "reference.exchange": "Q",
        }]), [])
        DataManager.save_qVar_data("2026-08-14", "10:00")
        DataManager.save_fVar_data("2026-08-14")

        tv_dir = DataManager.data_path / "months" / "2026-08"
        tv_dir.mkdir(parents=True, exist_ok=True)
        ps.atomic_write_parquet(
            pl.DataFrame({
                "day": [date(2026, 8, 14)],
                "ident": ["AAPL"],
                "ticker_tv": ["NASDAQ:AAPL"],
                "type": ["stock"],
                "exchange": ["NASDAQ"],
                "sector": ["Electronic Technology"],
                "industry": ["Telecommunications Equipment"],
                "close": [248.5],
                "average_volume_30d_calc": [40_000_000.0],
                "market_cap_basic": [3.5e12],
            }),
            tv_dir / "universe_1d.parquet",
        )
        ps.atomic_write_parquet(
            pl.DataFrame({
                "day": [date(2026, 8, 14)],
                "ident": ["AAPL"],
                "open": [247.0],
                "high": [251.0],
                "low": [246.5],
                "close": [248.0],
                "volume": [35_000_000],
                "source": ["schwab_quotes_eod"],
            }).cast(ps.BARS_1D_SCHEMA),
            DataManager.data_path / "historic_daily" / "bars_1d.parquet",
        )
        ps.atomic_write_parquet(
            pl.DataFrame({
                "ex_date": [date(2026, 8, 14)],
                "payable_date": [None],
                "declaration_date": [None],
                "ident": ["AAPL"],
                "action_type": ["cash_dividend"],
                "corporate.splitRatio": [None],
                "corporate.divAmount": [0.25],
                "dividend_type": ["CD"],
                "new_symbol": [None],
                "source": ["schwab"],
            }).cast(ps.CORPORATE_ACTIONS_SCHEMA),
            tv_dir / "corporate_actions.parquet",
        )
        ed_df = pl.DataFrame({
            "ident": ["AAPL"],
            "cik": ["0000320193"],
            "accn": ["0000320193-26-001"],
            "form": ["10-Q"],
            "period_type": ["Q"],
            "fy": [2026],
            "fp": ["Q3"],
            "filed_date": [date(2026, 8, 1)],
            "period_end": [date(2026, 6, 30)],
            "fundamental.revenue": [9.4e10],
        })
        ps.atomic_write_parquet(ed_df, tv_dir / "edgar_filings.parquet")
        ps.atomic_write_parquet(ed_df, DataManager.data_path / "historic_daily" / "edgar_filings_all.parquet")

        # 1. All 7 return_* methods default to pl.LazyFrame and support 'polars' and 'pandas'
        calls = [
            lambda **kw: DR.return_schwab_5m(day="2026-08-14", **kw),
            lambda **kw: DR.return_schwab_1d(start="2026-08-14", end="2026-08-14", **kw),
            lambda **kw: DR.return_schwab_1d_historic(start="2026-08-14", end="2026-08-14", **kw),
            lambda **kw: DR.return_tradingview_1d(start="2026-08-14", end="2026-08-14", **kw),
            lambda **kw: DR.return_edgar(ident="AAPL", **kw),
            lambda **kw: DR.return_actions(ident="AAPL", **kw),
            lambda **kw: DR.return_latest_schwab_5m(**kw),
        ]
        for fn in calls:
            self.assertIsInstance(fn(), pl.LazyFrame)
            self.assertIsInstance(fn(fmt="polars"), pl.DataFrame)
            self.assertIsInstance(fn(fmt="pandas"), pd.DataFrame)
            with self.assertRaises(ValueError):
                fn(fmt="arrow")

        # 2. build_panel_5m accepts 5m + Schwab 1d + TradingView 1d + bars_1d + EDGAR + actions together
        p5 = DR.build_panel_5m(
            ["quote.mark", "fundamental.peRatio", "sector", "tv.close", "close", "fundamental.revenue", "corporate.divAmount"],
            start="2026-08-14",
            end="2026-08-14",
            idents=["AAPL"],
            adjust=False,
        )
        self.assertEqual(p5.shape, (1, 1))
        self.assertAlmostEqual(float(p5["quote.mark"][0, 0]), 250.0)
        self.assertAlmostEqual(float(p5["fundamental.peRatio"][0, 0]), 30.0)
        self.assertEqual(p5["sector"][0, 0], "Electronic Technology")
        self.assertAlmostEqual(float(p5["tv.close"][0, 0]), 248.5)
        self.assertAlmostEqual(float(p5["close"][0, 0]), 248.0)
        self.assertAlmostEqual(float(p5["fundamental.revenue"][0, 0]), 9.4e10)
        self.assertAlmostEqual(float(p5["corporate.divAmount"][0, 0]), 0.25)

        # 3. build_panel_1d combines daily-or-coarser sources and rejects 5m-only variables
        p1 = DR.build_panel_1d(
            ["fundamental.peRatio", "sector", "market_cap_basic", "tv.close", "close", "fundamental.revenue", "corporate.divAmount"],
            start="2026-08-14",
            end="2026-08-14",
            idents=["AAPL"],
            adjust=False,
        )
        self.assertEqual(p1.shape, (1, 1))
        self.assertEqual(p1["sector"][0, 0], "Electronic Technology")
        self.assertAlmostEqual(float(p1["market_cap_basic"][0, 0]), 3.5e12)
        self.assertAlmostEqual(float(p1["tv.close"][0, 0]), 248.5)
        self.assertAlmostEqual(float(p1["close"][0, 0]), 248.0)
        self.assertAlmostEqual(float(p1["fundamental.revenue"][0, 0]), 9.4e10)
        with self.assertRaises(ValueError):
            DR.build_panel_1d(["quote.mark"], start="2026-08-14", end="2026-08-14", idents=["AAPL"])
        with self.assertRaises(ValueError):
            DR.build_panel_1d(["bar_volume_5m"], start="2026-08-14", end="2026-08-14", idents=["AAPL"])

        # 4. build_panel_1d_historic accepts bars + EDGAR + actions + TV/Schwab overlays, rejects 5m-only variables
        ph = DR.build_panel_1d_historic(
            ["close", "fundamental.revenue", "sector", "corporate.divAmount"],
            start="2026-08-01",
            end="2026-08-31",
            idents=["AAPL"],
            adjust="none",
        )
        self.assertEqual(ph.shape, (1, 1))
        self.assertEqual(ph["sector"][0, 0], "Electronic Technology")
        self.assertAlmostEqual(float(ph["corporate.divAmount"][0, 0]), 0.25)
        with self.assertRaises(ValueError):
            DR.build_panel_1d_historic(["quote.mark"], start="2026-08-01", end="2026-08-31", idents=["AAPL"])

        # 5. Default lazy queries skip trailing global SORT BY for slice pushdown unless sort=True
        self.assertNotIn("SORT BY", DR.return_schwab_5m().head(5).explain())
        self.assertNotIn("SORT BY", DR.return_schwab_1d_historic().head(5).explain())
        self.assertIsInstance(DR.return_schwab_5m().head(5).collect(), pl.DataFrame)
        self.assertIn("SORT BY", DR.return_schwab_5m(sort=True).head(5).explain())

    @patch("logic.lib_edgar.get_ticker_cik_map", return_value={"AAPL": "0000320193", "MSFT": "0000789019"})
    @patch("logic.lib_edgar.urllib.request.urlopen")
    def test_detect_todays_filing_symbols_defaults_to_yesterday_through_today(self, mock_urlopen, mock_cik_map):
        """Verify ``detect_todays_filing_symbols`` defaults to a ``yesterday..today`` ET query window.

        Parameters
        ----------
        mock_urlopen : MagicMock
            Patched ``urllib.request.urlopen`` returning mock EFTS JSON.
        mock_cik_map : MagicMock
            Patched ``get_ticker_cik_map``.

        Returns
        -------
        None
            Asserts EFTS query parameters cover ``startdt=yesterday`` through ``enddt=today``.

        Notes
        -----
        [AI written]
        """
        import json as _json
        from logic.lib_edgar import detect_todays_filing_symbols

        test_filings_file = self.test_dir / "todays_filing_symbols.json"
        efts_payload = _json.dumps({
            "hits": {"hits": [{"_source": {"ciks": ["0000320193"]}}]}
        }).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value.read.return_value = efts_payload

        fake_now = datetime(2026, 12, 14, 3, 15, 0)
        with patch("logic.lib_edgar.now_et", return_value=fake_now), \
             patch("logic.lib_edgar.TODAYS_FILING_SYMBOLS_FILE", test_filings_file):
            detected = detect_todays_filing_symbols(universe_symbols=["AAPL", "MSFT"], max_retries=1)

        self.assertEqual(detected, ["AAPL"])
        req_arg = mock_urlopen.call_args[0][0]
        req_url = req_arg.full_url if hasattr(req_arg, "full_url") else str(req_arg)
        self.assertIn("startdt=2026-12-13", req_url)
        self.assertIn("enddt=2026-12-14", req_url)

    def test_build_panel_1d_filters_weekends_and_fills_bars_1d_trading_gaps(self):
        """Verify ``build_panel_1d`` excludes weekend rows by default and recovers ``bars_1d`` weekdays.

        Returns
        -------
        None
            Asserts NYSE trading-day filtering and ``trading_days_only=False`` behavior.

        Notes
        -----
        [AI written]
        """
        from logic.DataReader import DR

        # Fundamentals exist on Thu Dec 3 and weekend Sat Dec 5 / Sun Dec 6, but missed Fri Dec 4
        for day_str, px in [("2026-12-03", 346.85), ("2026-12-05", 346.85), ("2026-12-06", 346.85), ("2026-12-07", 349.46)]:
            ps.write_1d_fundamentals(
                pl.DataFrame([{"ident": "AAPL", "quote.closePrice": px, "assetSubType": "COE", "reference.exchange": "Q"}]),
                day_str,
                data_path=DataManager.data_path,
            )

        # bars_1d has Thu Dec 3, Fri Dec 4, Mon Dec 7
        bars_df = pl.DataFrame([
            {"day": date(2026, 12, 3), "ident": "AAPL", "open": 345.0, "high": 348.0, "low": 344.0, "close": 346.85, "volume": 100, "source": "schwab_quotes_eod"},
            {"day": date(2026, 12, 4), "ident": "AAPL", "open": 347.0, "high": 349.0, "low": 345.0, "close": 345.87, "volume": 110, "source": "schwab_quotes_eod"},
            {"day": date(2026, 12, 7), "ident": "AAPL", "open": 348.0, "high": 351.0, "low": 347.0, "close": 349.46, "volume": 120, "source": "schwab_quotes_eod"},
        ])
        ps.safe_write_bars_1d(bars_df, DataManager.data_path / "historic_daily" / "bars_1d.parquet")

        p_tr = DR.build_panel_1d(["close"], start="2026-12-03", end="2026-12-07", idents=["AAPL"], adjust=False)
        self.assertEqual(list(p_tr.days), ["2026-12-03", "2026-12-04", "2026-12-07"])
        self.assertAlmostEqual(float(p_tr["close"][1, 0]), 345.87)

        p_all = DR.build_panel_1d(["close"], start="2026-12-03", end="2026-12-07", idents=["AAPL"], adjust=False, trading_days_only=False)
        self.assertEqual(list(p_all.days), ["2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"])

    def test_update_sha256sum_entry_keeps_manifests_valid_across_daily_writes(self):
        """Verify incremental ``SHA256SUMS`` updates preserve sibling digests across daily writes.

        Returns
        -------
        None
            Asserts every manifest digest matches its on-disk Parquet file and sibling digest is unchanged.

        Notes
        -----
        [AI written]
        """
        import hashlib

        m_dir = DataManager.data_path / "months" / "2026-12"
        h_dir = DataManager.data_path / "historic_daily"

        # Seed a dummy sibling parquet in 2026-12 and initial SHA256SUMS
        q_dummy = m_dir / "quotes_5m.parquet"
        ps.atomic_write_parquet(pl.DataFrame({"ident": ["AAPL"], "val": [1.0]}), q_dummy)
        ps.write_sha256sums(m_dir)
        q_digest_before = hashlib.sha256(q_dummy.read_bytes()).hexdigest()

        # Update fundamentals_1d + corporate_actions + bars_1d
        ps.write_1d_fundamentals(
            pl.DataFrame([{"ident": "AAPL", "quote.closePrice": 200.0, "assetSubType": "COE", "reference.exchange": "Q"}]),
            "2026-12-14",
            data_path=DataManager.data_path,
        )
        ps.safe_write_bars_1d(
            pl.DataFrame([{"day": date(2026, 12, 11), "ident": "AAPL", "open": 200.0, "high": 201.0, "low": 199.0, "close": 200.5, "volume": 1000, "source": "schwab_quotes_eod"}]),
            h_dir / "bars_1d.parquet",
        )

        for folder in (m_dir, h_dir):
            manifest = folder / "SHA256SUMS"
            self.assertTrue(manifest.exists())
            parsed = dict(line.split("  ", 1)[::-1] for line in manifest.read_text().splitlines() if "  " in line)
            for pq in folder.glob("*.parquet"):
                self.assertIn(pq.name, parsed)
                self.assertEqual(parsed[pq.name], hashlib.sha256(pq.read_bytes()).hexdigest())
            if folder == m_dir:
                self.assertEqual(parsed["quotes_5m.parquet"], q_digest_before)

    def test_month_needs_compaction_ignores_gap_month_without_5m_quotes(self):
        """Verify ``month_needs_compaction`` returns ``False`` for closed months lacking 5m quote files.

        Returns
        -------
        None
            Asserts metadata-only months do not trigger endless compaction.

        Notes
        -----
        [AI written]
        """
        gap_dir = DataManager.data_path / "months" / "2026-11"
        gap_dir.mkdir(parents=True, exist_ok=True)
        ps.atomic_write_parquet(pl.DataFrame({"ident": ["AAPL"]}), gap_dir / "corporate_actions.parquet")
        ps.atomic_write_parquet(pl.DataFrame({"ident": ["AAPL"]}), gap_dir / "edgar_filings.parquet")
        self.assertFalse(DataManager.month_needs_compaction(2026, 11))

    @patch("logic.DataManager.UM.return_universe_quotes_raw")
    def test_active_month_compact_removes_merged_past_daily_files(self, mock_raw):
        """Verify compacting the active month removes merged past ``daily/*.parquet`` files losslessly.

        Parameters
        ----------
        mock_raw : MagicMock
            Patched ``UniverseManager.return_universe_quotes_raw``.

        Returns
        -------
        None
            Asserts past daily files are pruned after compaction while rows remain readable.

        Notes
        -----
        [AI written]
        """
        fake_now = datetime(2026, 12, 22, 23, 45, 0)
        with patch("logic.lib_parquet.now_et", return_value=fake_now), \
             patch("logic.DataManager.now_et", return_value=fake_now):
            for d_str, px in [("2026-12-20", 100.0), ("2026-12-21", 101.0)]:
                mock_raw.return_value = (pl.DataFrame([{"ident": "AAPL", "quote.mark": px}]), [])
                DataManager.save_qVar_data(d_str, "16:00")
            DataManager.compact_staging_days()

            daily_dir = DataManager.data_path / "months" / "2026-12" / "daily"
            self.assertTrue((daily_dir / "2026-12-20.parquet").exists())
            self.assertTrue((daily_dir / "2026-12-21.parquet").exists())

            DataManager.compact_month(12, 2026, overwrite_existing=True)
            self.assertFalse((daily_dir / "2026-12-20.parquet").exists())
            self.assertFalse((daily_dir / "2026-12-21.parquet").exists())
            self.assertFalse(DataManager.month_needs_compaction(2026, 12))

            q_df = DataReader.return_schwab_5m(start="2026-12-20", end="2026-12-21", idents="AAPL", fmt="polars")
            self.assertEqual(len(q_df), 2)

    @patch("logic.lib_clients.fetch_polygon_splits")
    @patch("logic.lib_clients.create_client_schwab")
    def test_backfill_new_symbols_skips_polygon_when_ca_all_present(self, mock_client_fn, mock_poly_splits):
        """Verify new-symbol backfill skips Polygon split calls when ``corporate_actions_all.parquet`` exists.

        Parameters
        ----------
        mock_client_fn : MagicMock
            Patched ``create_client_schwab`` factory.
        mock_poly_splits : MagicMock
            Patched ``fetch_polygon_splits`` verifying zero unnecessary API calls.

        Returns
        -------
        None
            Asserts one symbol is backfilled and ``fetch_polygon_splits`` is not called.

        Notes
        -----
        [AI written]
        """
        h_dir = DataManager.data_path / "historic_daily"
        h_dir.mkdir(parents=True, exist_ok=True)
        ps.safe_write_bars_1d(
            pl.DataFrame([{"day": date(2026, 12, 18), "ident": "EXISTING", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "volume": 100, "source": "schwab_quotes_eod"}]),
            h_dir / "bars_1d.parquet",
        )
        ps.atomic_write_parquet(
            pl.DataFrame([{
                "ex_date": date(2026, 12, 1),
                "ident": "OTHER",
                "action_type": "cash_dividend",
                "corporate.splitRatio": None,
                "corporate.divAmount": 0.25,
                "dividend_type": "CD",
            }]),
            h_dir / "corporate_actions_all.parquet",
        )
        mock_client = MagicMock()
        mock_client.price_history.return_value.json.return_value = {
            "candles": [{"datetime": 1766000000000, "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 500}]
        }
        mock_client_fn.return_value = mock_client

        added = DataManager.backfill_new_symbols_daily_history(["NEWSPAC"])
        self.assertEqual(added, 1)
        mock_poly_splits.assert_not_called()

    def test_tradingview_schema_evolution_epoch_dates_and_panel_routing(self):
        """Verify heterogeneous TradingView multi-month reads, epoch-date conversion, and panel routing.

        Returns
        -------
        None
            Asserts 29-column schema unification, lazy plan pushdown, and new column routing in ``build_panel_1d``.

        Notes
        -----
        [AI written]
        """
        from logic.DataReader import DR
        from logic.UniverseManager import UniverseManager as UM
        from logic.lib_schemas import TV_1D_SCHEMA

        m_old = DataManager.data_path / "months" / "2026-08"
        m_new = DataManager.data_path / "months" / "2026-12"
        m_old.mkdir(parents=True, exist_ok=True)
        m_new.mkdir(parents=True, exist_ok=True)

        # Legacy 10-column universe_1d.parquet
        legacy_df = pl.DataFrame([{
            "day": date(2026, 8, 14),
            "ident": "AAPL",
            "ticker_tv": "NASDAQ:AAPL",
            "type": "stock",
            "exchange": "NASDAQ",
            "sector": "Electronic Technology",
            "industry": "Telecommunications Equipment",
            "close": 248.5,
            "average_volume_30d_calc": 50_000_000.0,
            "market_cap_basic": 3.5e12,
        }])
        ps.atomic_write_parquet(legacy_df, m_old / "universe_1d.parquet")

        # New 29-column snapshot via UniverseManager._save_universe_1d_snapshot with Unix epoch seconds
        new_raw = pl.DataFrame([
            {
                "ticker": "NASDAQ:AAPL",
                "name": "AAPL",
                "type": "stock",
                "exchange": "NASDAQ",
                "sector": "Electronic Technology",
                "industry": "Telecommunications Equipment",
                "close": 342.01,
                "average_volume_30d_calc": 40_000_000.0,
                "market_cap_basic": 5.0e12,
                "earnings_release_next_date": 1801742400.0,  # 2027-02-04 UTC
                "earnings_release_date": float("nan"),
                "earnings_per_share_forecast_next_fq": 2.90,
                "revenue_forecast_next_fq": 1.56e11,
                "price_target_1y": 350.40,
                "price_target_1y_delta": 2.70,
                "price_earnings_fwd": 36.75,
                "enterprise_value_ebitda_fwd": 29.04,
                "float_shares_outstanding": 1.45e10,
                "float_shares_percent_current": 99.88,
                "aum": float("nan"),
                "nav": float("nan"),
                "nav_discount_premium": float("nan"),
                "expense_ratio": float("nan"),
                "fund_flows.1M": float("nan"),
                "brand": "None",
                "subtype": "common",
                "is_primary": True,
                "country": "United States",
            },
            {
                "ticker": "AMEX:SPY",
                "name": "SPY",
                "type": "fund",
                "exchange": "AMEX",
                "sector": None,
                "industry": None,
                "close": 731.48,
                "average_volume_30d_calc": 50_000_000.0,
                "market_cap_basic": None,
                "earnings_release_next_date": None,
                "earnings_release_date": None,
                "earnings_per_share_forecast_next_fq": None,
                "revenue_forecast_next_fq": None,
                "price_target_1y": None,
                "price_target_1y_delta": None,
                "price_earnings_fwd": None,
                "enterprise_value_ebitda_fwd": None,
                "float_shares_outstanding": None,
                "float_shares_percent_current": None,
                "aum": 7.84e11,
                "nav": 731.66,
                "nav_discount_premium": -0.025,
                "expense_ratio": 0.0945,
                "fund_flows.1M": 1.796e10,
                "brand": "SPDR",
                "subtype": "etf",
                "is_primary": True,
                "country": "United States",
            },
        ])
        with patch.object(UM, "data_months_path", DataManager.data_path / "months"):
            UM._save_universe_1d_snapshot(new_raw, "u00", day_str="2026-12-22", save_snapshot=True)

        # 1. Heterogeneous multi-month read succeeds with all 29 canonical columns and no SORT BY in lazy head(5)
        lf = DR.return_tradingview_1d(start="2026-08-01", end="2026-12-31", fmt="lazy")
        self.assertNotIn("SORT BY", lf.head(5).explain())
        tv_all = lf.sort(["day", "ident"]).collect()
        self.assertEqual(set(tv_all.columns), set(TV_1D_SCHEMA.keys()))
        self.assertEqual(len(tv_all), 3)

        aapl_old = tv_all.filter((pl.col("ident") == "AAPL") & (pl.col("day") == date(2026, 8, 14))).row(0, named=True)
        self.assertIsNone(aapl_old["aum"])
        self.assertIsNone(aapl_old["earnings_release_next_date"])

        aapl_new = tv_all.filter((pl.col("ident") == "AAPL") & (pl.col("day") == date(2026, 12, 22))).row(0, named=True)
        self.assertEqual(aapl_new["earnings_release_next_date"], date(2027, 2, 4))
        self.assertIsNone(aapl_new["earnings_release_date"])
        self.assertIsNone(aapl_new["brand"])
        self.assertTrue(aapl_new["is_primary"])
        self.assertAlmostEqual(aapl_new["float_shares_percent_current"], 99.88)

        spy_new = tv_all.filter((pl.col("ident") == "SPY") & (pl.col("day") == date(2026, 12, 22))).row(0, named=True)
        self.assertEqual(spy_new["brand"], "SPDR")
        self.assertEqual(spy_new["subtype"], "etf")
        self.assertAlmostEqual(spy_new["fund_flows.1M"], 1.796e10)

        # 2. Panel routing populates all new TV columns seamlessly
        p = DR.build_panel_1d(
            ["aum", "float_shares_percent_current", "earnings_release_next_date", "is_primary", "country", "fund_flows.1M"],
            start="2026-12-22",
            end="2026-12-22",
            idents=["AAPL", "SPY"],
            adjust=False,
        )
        self.assertEqual(p.shape, (1, 2))
        self.assertAlmostEqual(float(p["float_shares_percent_current"][0, 0]), 99.88)
        self.assertEqual(p["earnings_release_next_date"][0, 0], "2027-02-04")
        self.assertEqual(p["is_primary"][0, 0], True)
        self.assertEqual(p["country"][0, 0], "United States")
        self.assertAlmostEqual(float(p["aum"][0, 1]), 7.84e11)
        self.assertAlmostEqual(float(p["fund_flows.1M"][0, 1]), 1.796e10)


if __name__ == "__main__":
    unittest.main()
