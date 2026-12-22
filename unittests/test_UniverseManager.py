import sys
import os
import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd
import polars as pl
from datetime import date, datetime, timedelta

# Add the project root to sys.path
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.UniverseManager import UniverseManager

class TestUniverseManager(unittest.TestCase):

    def setUp(self):
        """Configure isolated temporary universe/log directories and mock status updates.

        Returns
        -------
        None
            Overrides ``UniverseManager`` class paths and starts the ``update_status`` patcher.

        Notes
        -----
        [AI written]
        """
        # Create a temporary isolated directory for universes and logs
        self.test_dir = Path(tempfile.mkdtemp())
        self.universe_dir = self.test_dir / "universes"
        self.log_dir = self.test_dir / "logs"
        self.universe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Backup original class attributes
        self.orig_universe_folder_path = UniverseManager.universe_folder_path
        self.orig_data_months_path = UniverseManager.data_months_path
        self.orig_log_base_path = UniverseManager.log_base_path
        self.orig_universe_dict = UniverseManager.universe_dict.copy()

        # Override paths to point to temporary directories
        UniverseManager.universe_folder_path = self.universe_dir
        UniverseManager.data_months_path = self.test_dir / "data" / "months"
        UniverseManager.log_base_path = self.log_dir

        # Add a dummy universe dict entry for testing
        UniverseManager.universe_dict["u_test"] = {
            "in": ["dummy_in_condition"],
            "out": ["dummy_out_condition"]
        }

        self.update_status_patcher = patch("logic.lib_files.update_status")
        self.mock_update_status = self.update_status_patcher.start()

    def tearDown(self):
        """Stop patches, restore ``UniverseManager`` paths, and remove temp files.

        Returns
        -------
        None
            Restores class attributes and deletes ``self.test_dir``.

        Notes
        -----
        [AI written]
        """
        self.update_status_patcher.stop()

        # Restore class attributes
        UniverseManager.universe_folder_path = self.orig_universe_folder_path
        UniverseManager.data_months_path = self.orig_data_months_path
        UniverseManager.log_base_path = self.orig_log_base_path
        UniverseManager.universe_dict = self.orig_universe_dict

        # Clean up temporary directory
        shutil.rmtree(self.test_dir)

    # -------------------------------------------------------------------------
    # 1. Input Validation & Exception Handling Tests
    # -------------------------------------------------------------------------
    def test_gen_csv_invalid_code_raises_value_error(self):
        """Verify ``gen_csv`` raises ``ValueError`` for an unknown universe code.

        Returns
        -------
        None
            Asserts expected error message when calling ``gen_csv`` with an invalid code.

        Notes
        -----
        [AI written]
        """
        with self.assertRaises(ValueError) as ctx:
            UniverseManager.gen_csv("invalid_code_999")
        self.assertIn("not found in universe dictionary", str(ctx.exception))

    def test_return_universe_list_file_not_found(self):
        """Verify ``return_universe_list`` raises ``FileNotFoundError`` when the CSV is missing.

        Returns
        -------
        None
            Asserts ``FileNotFoundError`` is raised for a nonexistent universe CSV.

        Notes
        -----
        [AI written]
        """
        with self.assertRaises(FileNotFoundError) as ctx:
            UniverseManager.return_universe_list("nonexistent_universe")
        self.assertIn("not found", str(ctx.exception))

    def test_return_universe_quotes_raw_empty_or_whitespace_code(self):
        """Verify ``return_universe_quotes_raw`` rejects empty or whitespace-only universe codes.

        Returns
        -------
        None
            Asserts ``(None, errors)`` is returned for blank universe identifiers.

        Notes
        -----
        [AI written]
        """
        df, errors = UniverseManager.return_universe_quotes_raw("")
        self.assertIsNone(df)
        self.assertIn("Universe code must be a non-empty string.", errors)

        df_space, errors_space = UniverseManager.return_universe_quotes_raw("   ")
        self.assertIsNone(df_space)
        self.assertIn("Universe code must be a non-empty string.", errors_space)

    # -------------------------------------------------------------------------
    # 2. Universe List Retrieval Tests (return_universe_list)
    # -------------------------------------------------------------------------
    def test_return_universe_list_success(self):
        """Verify ``return_universe_list`` reads ticker symbols from a valid CSV file.

        Returns
        -------
        None
            Asserts the returned symbol list matches the CSV contents.

        Notes
        -----
        [AI written]
        """
        csv_file = self.universe_dir / "u_test.csv"
        df_sample = pd.DataFrame({"name": ["AAPL", "MSFT", "GOOGL"]})
        df_sample.to_csv(csv_file, index=False)

        tickers = UniverseManager.return_universe_list("u_test")
        self.assertEqual(tickers, ["AAPL", "MSFT", "GOOGL"])

    def test_return_universe_list_empty_csv(self):
        """Verify ``return_universe_list`` returns an empty list for a header-only CSV.

        Returns
        -------
        None
            Asserts ``[]`` is returned when the CSV contains no rows.

        Notes
        -----
        [AI written]
        """
        csv_file = self.universe_dir / "u_test.csv"
        pd.DataFrame(columns=["name"]).to_csv(csv_file, index=False)

        tickers = UniverseManager.return_universe_list("u_test")
        self.assertEqual(tickers, [])

    # -------------------------------------------------------------------------
    # 3. CSV Generation Tests (gen_csv)
    # -------------------------------------------------------------------------
    @patch("logic.UniverseManager.Query")
    def test_gen_csv_success_and_ticker_formatting(self, mock_query_cls):
        """Verify ``gen_csv`` writes normalized, sorted CSVs and logs generation.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts generated CSV contents, ticker normalization, and change log entry.

        Notes
        -----
        [AI written]
        """
        # Setup mock scanner data
        raw_data = [
            0,
            pd.DataFrame({
                "name": ["BRK/PA", "TSLA", "AAPL.A"],
                "sector": ["Financials", "Consumer Cyclical", "Technology"],
                "exchange": ["NYSE", "NASDAQ", "NASDAQ"],
                "industry": ["Insurance", "Auto", "Consumer Electronics"],
                "close": [400.0, 200.0, 150.0],
                "average_volume_30d_calc": [1000, 5000, 10000],
                "market_cap_basic": [500e9, 600e9, 2e12]
            })
        ]
        mock_query_inst = MagicMock()
        mock_query_inst.select.return_value = mock_query_inst
        mock_query_inst.where.return_value = mock_query_inst
        mock_query_inst.limit.return_value = mock_query_inst
        mock_query_inst.get_scanner_data.return_value = raw_data
        mock_query_cls.return_value = mock_query_inst

        UniverseManager.gen_csv("u_test")

        long_csv = self.universe_dir / "u_test_long.csv"
        short_csv = self.universe_dir / "u_test.csv"
        self.assertTrue(long_csv.exists())
        self.assertTrue(short_csv.exists())

        # Verify ticker transformations (AAPL.A -> AAPL/A, BRK/PA -> BRK/PRA) and sorting
        df_long = pd.read_csv(long_csv)
        self.assertEqual(df_long["name"].tolist(), ["AAPL/A", "BRK/PRA", "TSLA"])

        df_short = pd.read_csv(short_csv)
        self.assertEqual(df_short["name"].tolist(), ["AAPL/A", "BRK/PRA", "TSLA"])

        # Check log file generation
        current_month = datetime.now().strftime('%m_%Y')
        log_file = self.log_dir / f"universe_change__{current_month}.log"
        self.assertTrue(log_file.exists())
        log_content = log_file.read_text()
        self.assertIn("Freshly Generated universe u_test with 3 symbols", log_content)

    @patch("logic.UniverseManager.Query")
    def test_ticker_transformation_idempotency(self, mock_query_cls):
        """Verify ``gen_csv`` leaves already-expanded ``/PR`` preferred tickers unchanged.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts ``BRK/PRA`` is not double-prefixed.

        Notes
        -----
        [AI written]
        """
        raw_data = [
            0,
            pd.DataFrame({
                "name": ["BRK/PRA"],
                "sector": ["Financials"],
                "exchange": ["NYSE"],
                "industry": ["Insurance"],
                "close": [400.0],
                "average_volume_30d_calc": [1000],
                "market_cap_basic": [500e9]
            })
        ]
        mock_query_inst = MagicMock()
        mock_query_inst.select.return_value = mock_query_inst
        mock_query_inst.where.return_value = mock_query_inst
        mock_query_inst.limit.return_value = mock_query_inst
        mock_query_inst.get_scanner_data.return_value = raw_data
        mock_query_cls.return_value = mock_query_inst

        UniverseManager.gen_csv("u_test")
        df_short = pd.read_csv(self.universe_dir / "u_test.csv")
        self.assertEqual(df_short["name"].tolist(), ["BRK/PRA"])

    # -------------------------------------------------------------------------
    # 4. Universe Regeneration Tests (regen_csv)
    # -------------------------------------------------------------------------
    @patch("logic.UniverseManager.Query")
    def test_regen_csv_from_scratch(self, mock_query_cls):
        """Verify ``regen_csv`` builds a fresh universe CSV when no prior file exists.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts the generated CSV contains sorted mock tickers.

        Notes
        -----
        [AI written]
        """
        in_data = [
            0,
            pd.DataFrame({
                "name": ["NVDA", "AMZN"],
                "sector": ["Tech", "Retail"],
                "exchange": ["NASDAQ", "NASDAQ"],
                "industry": ["Semis", "E-Comm"],
                "close": [120.0, 180.0],
                "average_volume_30d_calc": [20000, 15000],
                "market_cap_basic": [3e12, 1.8e12]
            })
        ]
        mock_query_inst = MagicMock()
        mock_query_inst.select.return_value = mock_query_inst
        mock_query_inst.where.return_value = mock_query_inst
        mock_query_inst.limit.return_value = mock_query_inst
        mock_query_inst.get_scanner_data.return_value = in_data
        mock_query_cls.return_value = mock_query_inst

        UniverseManager.regen_csv("u_test")

        short_csv = self.universe_dir / "u_test.csv"
        self.assertTrue(short_csv.exists())
        df_short = pd.read_csv(short_csv)
        self.assertEqual(df_short["name"].tolist(), ["AMZN", "NVDA"])

    @patch("logic.UniverseManager.Query")
    def test_regen_csv_with_existing_and_out_criteria(self, mock_query_cls):
        """Verify ``regen_csv`` applies hysteresis retention and logs additions and removals.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts retained/added/removed symbols and change log entries.

        Notes
        -----
        [AI written]
        """
        # Create existing long CSV
        long_csv = self.universe_dir / "u_test_long.csv"
        existing_df = pd.DataFrame({
            "ticker": ["AAPL", "OLD1"],
            "name": ["AAPL", "OLD1"],
            "sector": ["Tech", "Misc"],
            "exchange": ["NASDAQ", "NYSE"],
            "industry": ["Consumer Elec", "Misc"],
            "close": [150.0, 50.0],
            "average_volume_30d_calc": [10000, 200],
            "market_cap_basic": [2e12, 1e9]
        })
        existing_df.to_csv(long_csv, index=False)

        # In query returns NEW_STOCK; Out query returns OLD1 (so OLD1 is retained)
        in_df = pd.DataFrame({
            "name": ["NEW_STOCK"], "sector": ["Tech"], "exchange": ["NASDAQ"],
            "industry": ["Software"], "close": [80.0], "average_volume_30d_calc": [5000],
            "market_cap_basic": [5e10]
        })
        out_df = pd.DataFrame({
            "name": ["OLD1"], "sector": ["Misc"], "exchange": ["NYSE"],
            "industry": ["Misc"], "close": [50.0], "average_volume_30d_calc": [200],
            "market_cap_basic": [1e9]
        })

        query_in_inst = MagicMock()
        query_in_inst.select.return_value = query_in_inst
        query_in_inst.where.return_value = query_in_inst
        query_in_inst.limit.return_value = query_in_inst
        query_in_inst.get_scanner_data.return_value = (0, in_df)

        query_out_inst = MagicMock()
        query_out_inst.select.return_value = query_out_inst
        query_out_inst.where.return_value = query_out_inst
        query_out_inst.limit.return_value = query_out_inst
        query_out_inst.get_scanner_data.return_value = (0, out_df)

        mock_query_cls.side_effect = [query_in_inst, query_out_inst]

        UniverseManager.regen_csv("u_test")

        df_short = pd.read_csv(self.universe_dir / "u_test.csv")
        # Combined result should contain NEW_STOCK and OLD1, sorted
        self.assertEqual(df_short["name"].tolist(), ["NEW_STOCK", "OLD1"])

        # Check change log for additions/removals
        current_month = datetime.now().strftime('%m_%Y')
        log_file = self.log_dir / f"universe_change__{current_month}.log"
        log_content = log_file.read_text()
        self.assertIn("Added 1 symbols: NEW_STOCK", log_content)
        self.assertIn("Removed 1 symbols: AAPL", log_content)

    @patch("logic.UniverseManager.Query")
    def test_regen_csv_existing_csv_without_ticker_column(self, mock_query_cls):
        """Verify ``regen_csv`` succeeds when an existing ``_long.csv`` omits the ``ticker`` column.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts regeneration completes without raising ``KeyError``.

        Notes
        -----
        [AI written]
        """
        long_csv = self.universe_dir / "u_test_long.csv"
        existing_df = pd.DataFrame({
            "name": ["AAPL"],
            "sector": ["Tech"],
            "exchange": ["NASDAQ"],
            "industry": ["Consumer Elec"],
            "close": [150.0],
            "average_volume_30d_calc": [10000],
            "market_cap_basic": [2e12]
        })
        existing_df.to_csv(long_csv, index=False)

        query_inst = MagicMock()
        query_inst.select.return_value = query_inst
        query_inst.where.return_value = query_inst
        query_inst.limit.return_value = query_inst
        query_inst.get_scanner_data.return_value = (0, pd.DataFrame())
        mock_query_cls.return_value = query_inst

        # Should execute cleanly without raising KeyError: "['ticker'] not found in axis"
        UniverseManager.regen_csv("u_test")
        self.assertTrue(long_csv.exists())

    @patch("logic.UniverseManager.Query")
    def test_regen_csv_empty_results(self, mock_query_cls):
        """Verify ``regen_csv`` writes schema-valid empty CSVs when scanner queries return no rows.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts empty CSVs are written with ``UniverseManager.long_file_vars`` columns.

        Notes
        -----
        [AI written]
        """
        query_inst = MagicMock()
        query_inst.select.return_value = query_inst
        query_inst.where.return_value = query_inst
        query_inst.limit.return_value = query_inst
        query_inst.get_scanner_data.return_value = (0, pd.DataFrame())
        mock_query_cls.return_value = query_inst

        UniverseManager.regen_csv("u_test")

        short_csv = self.universe_dir / "u_test.csv"
        long_csv = self.universe_dir / "u_test_long.csv"
        self.assertTrue(short_csv.exists())
        self.assertTrue(long_csv.exists())

        df_long = pl.read_csv(long_csv)
        self.assertTrue(df_long.is_empty())
        self.assertEqual(list(df_long.columns), UniverseManager.long_file_vars)

    # -------------------------------------------------------------------------
    # 5. Raw Quotes Retrieval Tests (return_universe_quotes_raw)
    # -------------------------------------------------------------------------
    def test_return_universe_quotes_raw_empty_universe(self):
        """Verify ``return_universe_quotes_raw`` returns ``(None, errors)`` for an empty CSV.

        Returns
        -------
        None
            Asserts no DataFrame is returned and an empty-universe message is recorded.

        Notes
        -----
        [AI written]
        """
        csv_file = self.universe_dir / "u_test.csv"
        pd.DataFrame(columns=["name"]).to_csv(csv_file, index=False)

        df, errors = UniverseManager.return_universe_quotes_raw("u_test")
        self.assertIsNone(df)
        self.assertIn("Universe u_test is empty.", errors)

    @patch("logic.UniverseManager.create_client_schwab")
    def test_return_universe_quotes_raw_success(self, mock_create_client):
        """Verify ``return_universe_quotes_raw`` fetches batched quotes and returns a Polars DataFrame.

        Parameters
        ----------
        mock_create_client : MagicMock
            Patched ``create_client_schwab`` factory.

        Returns
        -------
        None
            Asserts returned DataFrame contains all mocked symbols with no errors.

        Notes
        -----
        [AI written]
        """
        # Setup universe CSV
        csv_file = self.universe_dir / "u_test.csv"
        pd.DataFrame({"name": ["AAPL", "MSFT"]}).to_csv(csv_file, index=False)

        # Mock Schwab client
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "AAPL": {"closePrice": 150.0, "volume": 100000},
            "MSFT": {"closePrice": 300.0, "volume": 200000}
        }
        mock_client.quotes.return_value = mock_response
        mock_create_client.return_value = mock_client

        df, errors = UniverseManager.return_universe_quotes_raw("u_test")

        self.assertIsNotNone(df)
        self.assertEqual(errors, [])
        self.assertEqual(len(df), 2)
        self.assertIn("ident", df.columns)
        self.assertListEqual(sorted(df["ident"].to_list()), ["AAPL", "MSFT"])

    @patch("logic.UniverseManager.create_client_schwab")
    def test_return_universe_quotes_raw_batch_failure(self, mock_create_client):
        """Verify ``return_universe_quotes_raw`` captures batch exceptions into the error list.

        Parameters
        ----------
        mock_create_client : MagicMock
            Patched ``create_client_schwab`` factory.

        Returns
        -------
        None
            Asserts ``None`` DataFrame and descriptive error messages on batch failure.

        Notes
        -----
        [AI written]
        """
        csv_file = self.universe_dir / "u_test.csv"
        pd.DataFrame({"name": ["AAPL"]}).to_csv(csv_file, index=False)

        mock_client = MagicMock()
        mock_client.quotes.side_effect = Exception("API rate limit exceeded")
        mock_create_client.return_value = mock_client

        df, errors = UniverseManager.return_universe_quotes_raw("u_test")

        self.assertIsNone(df)
        self.assertTrue(any("API rate limit exceeded" in err for err in errors))
        self.assertTrue(any("No quotes retrieved" in err for err in errors))

    @patch("logic.UniverseManager.pd.json_normalize", side_effect=AssertionError("Should not use pd.json_normalize"))
    @patch("logic.UniverseManager.create_client_schwab")
    def test_return_universe_quotes_raw_flattens_nested_without_pandas(self, mock_create_client, _mock_norm):
        """Verify nested quote flattening runs without ``pd.json_normalize`` and tracks invalid symbols.

        Parameters
        ----------
        mock_create_client : MagicMock
            Patched ``create_client_schwab`` factory.
        _mock_norm : MagicMock
            Guard patch ensuring ``pd.json_normalize`` is never called.

        Returns
        -------
        None
            Asserts dotted Polars columns and ``invalid_symbols`` error row.

        Notes
        -----
        [AI written]
        """
        csv_file = self.universe_dir / "u_test.csv"
        pd.DataFrame({"name": ["AAPL", "BADSYM"]}).to_csv(csv_file, index=False)

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "AAPL": {
                "quote": {"mark": 342.01, "totalVolume": 123456},
                "reference": {"exchange": "Q", "isShortable": True},
                "extended": {"mark": 342.10},
                "regular": {"regularMarketLastPrice": 342.01},
                "fundamental": {"peRatio": 31.2},
            },
            "errors": {"invalidSymbols": ["BADSYM"]},
        }
        mock_client.quotes.return_value = mock_response
        mock_create_client.return_value = mock_client

        df, errors = UniverseManager.return_universe_quotes_raw("u_test")

        self.assertEqual(errors, [])
        self.assertEqual(len(df), 2)
        aapl = df.filter(df["ident"] == "AAPL").row(0, named=True)
        self.assertAlmostEqual(aapl["quote.mark"], 342.01)
        self.assertEqual(aapl["reference.exchange"], "Q")
        self.assertTrue(aapl["reference.isShortable"])
        self.assertAlmostEqual(aapl["extended.mark"], 342.10)
        self.assertAlmostEqual(aapl["regular.regularMarketLastPrice"], 342.01)
        self.assertAlmostEqual(aapl["fundamental.peRatio"], 31.2)
        err_row = df.filter(df["ident"] == "errors").row(0, named=True)
        self.assertEqual(err_row["invalid_symbols"], "BADSYM")

    # -------------------------------------------------------------------------
    # 6. Series R Preferreds, Test Symbol Filters & Stale Invalid Pruning
    # -------------------------------------------------------------------------
    def test_clean_symbol_series_r_and_external_mode(self):
        """Verify Series R preferred normalization under ``from_tv=True`` and idempotency otherwise.

        Returns
        -------
        None
            Asserts expected symbol conversions across preferred, class, and external inputs.

        Notes
        -----
        [AI written]
        """
        self.assertEqual(UniverseManager._clean_symbol("C/PR", from_tv=True), "C/PRR")
        self.assertEqual(UniverseManager._clean_symbol("PSA/PR", from_tv=True), "PSA/PRR")
        self.assertEqual(UniverseManager._clean_symbol("TFIN/P", from_tv=True), "TFIN/PR")
        self.assertEqual(UniverseManager._clean_symbol("BRK/PRA", from_tv=True), "BRK/PRA")
        self.assertEqual(UniverseManager._clean_symbol("AAPL.A", from_tv=True), "AAPL/A")
        self.assertEqual(UniverseManager._clean_symbol("TFIN/PR", from_tv=False), "TFIN/PR")
        self.assertEqual(UniverseManager._clean_symbol("TFIN/PR"), "TFIN/PR")

    @patch("logic.UniverseManager.Query")
    def test_excluded_test_symbols_and_real_tickers(self, mock_query_cls):
        """Verify exchange test symbols are excluded while real lookalike tickers remain.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.

        Returns
        -------
        None
            Asserts test tickers are dropped and ``C/PRR``, ``DTST``, and ``NTST`` survive.

        Notes
        -----
        [AI written]
        """
        raw_data = [
            0,
            pd.DataFrame({
                "name": ["ZZZTT", "ZVZZT", "ZZZTA", "MTEST", "DTST", "NTST", "C/PR"],
                "sector": [None, None, None, None, "Tech", "Finance", "Finance"],
                "exchange": ["AMEX", "NASDAQ", "NYSE", "AMEX", "NASDAQ", "NYSE", "NYSE"],
                "industry": [None, None, None, None, "IT", "REITs", "Banks"],
                "close": [1.0, 1.0, 1.0, 1.0, 2.3, 18.9, 22.5],
                "average_volume_30d_calc": [8000, 1000, 1000, 1000, 210000, 1600000, 170000],
                "market_cap_basic": [None, None, None, None, 5e6, 2e9, 1e11],
            })
        ]
        mock_query_inst = MagicMock()
        mock_query_inst.select.return_value = mock_query_inst
        mock_query_inst.where.return_value = mock_query_inst
        mock_query_inst.limit.return_value = mock_query_inst
        mock_query_inst.get_scanner_data.return_value = raw_data
        mock_query_cls.return_value = mock_query_inst

        UniverseManager.gen_csv("u_test")
        df_short = pl.read_csv(self.universe_dir / "u_test.csv")
        self.assertEqual(df_short["name"].to_list(), ["C/PRR", "DTST", "NTST"])

    @patch("logic.UniverseManager.now_et")
    @patch("logic.UniverseManager.Query")
    def test_regen_csv_prunes_stale_invalid_symbols_without_flapping(self, mock_query_cls, mock_now_et):
        """Verify stale invalid symbol pruning persists without flapping and clears after cooldown or drop.

        Parameters
        ----------
        mock_query_cls : MagicMock
            Patched TradingView ``Query`` class.
        mock_now_et : MagicMock
            Patched ``now_et`` clock function.

        Returns
        -------
        None
            Asserts suppression lifecycle across initial prune, next day, cooldown expiry, and drop.

        Notes
        -----
        [AI written]
        """
        base_dt = datetime(2026, 12, 8, 23, 30, 0)
        mock_now_et.return_value = base_dt

        d0 = (base_dt - timedelta(days=2)).strftime("%Y-%m-%d")
        d1 = (base_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        d2 = base_dt.strftime("%Y-%m-%d")
        log_file = self.log_dir / f"symbol_errors__{base_dt:%m_%Y}.log"
        log_file.write_text(
            f"{d0} 12:00:00 - Errors for symbols: ['SOVF', 'OTHER']\n"
            f"{d1} 12:00:00 - Errors for symbols: ['SOVF']\n"
            f"{d2} 12:00:00 - Errors for symbols: ['NEW_DELIST', 'SOVF']\n",
            encoding="utf-8",
        )

        tv_with_sovf = pd.DataFrame({
            "name": ["AAPL", "SOVF", "NEW_DELIST"],
            "sector": ["Tech", "Misc", "Tech"],
            "exchange": ["NASDAQ", "AMEX", "NASDAQ"],
            "industry": ["Hardware", "Funds", "Software"],
            "close": [200.0, 31.7, 5.0],
            "average_volume_30d_calc": [50000, 7000, 1000],
            "market_cap_basic": [3e12, None, 1e8],
        })
        mock_q = MagicMock()
        mock_q.select.return_value = mock_q
        mock_q.where.return_value = mock_q
        mock_q.limit.return_value = mock_q
        mock_q.get_scanner_data.return_value = (0, tv_with_sovf)
        mock_query_cls.return_value = mock_q

        # Run 1: SOVF pruned, NEW_DELIST kept
        res1 = UniverseManager.regen_csv("u_test")
        self.assertEqual(res1["pruned_stale"], ["SOVF"])
        self.assertEqual(pl.read_csv(self.universe_dir / "u_test.csv")["name"].to_list(), ["AAPL", "NEW_DELIST"])
        stale_file = self.universe_dir / "stale_invalid_symbols.json"
        self.assertTrue(stale_file.exists())
        self.assertIn("SOVF", stale_file.read_text())

        # Run 2 (next day, SOVF no longer in error log because it wasn't queried): stays pruned (no flapping)
        mock_now_et.return_value = base_dt + timedelta(days=1)
        res2 = UniverseManager.regen_csv("u_test")
        self.assertEqual(res2["pruned_stale"], ["SOVF"])
        self.assertEqual(pl.read_csv(self.universe_dir / "u_test.csv")["name"].to_list(), ["AAPL", "NEW_DELIST"])

        # Run 3 (after cooldown expires, no error logs for SOVF): SOVF re-allowed once
        mock_now_et.return_value = base_dt + timedelta(days=UniverseManager.stale_invalid_cooldown_days)
        res3 = UniverseManager.regen_csv("u_test")
        self.assertEqual(res3["pruned_stale"], [])
        self.assertEqual(pl.read_csv(self.universe_dir / "u_test.csv")["name"].to_list(), ["AAPL", "NEW_DELIST", "SOVF"])

        # Re-suppress SOVF on base_dt, then verify TradingView dropping SOVF clears it from stale_invalid_symbols.json
        mock_now_et.return_value = base_dt
        UniverseManager.regen_csv("u_test")
        self.assertIn("SOVF", stale_file.read_text())

        tv_without_sovf = tv_with_sovf[tv_with_sovf["name"] != "SOVF"].copy()
        mock_q.get_scanner_data.return_value = (0, tv_without_sovf)
        res4 = UniverseManager.regen_csv("u_test")
        self.assertEqual(res4["pruned_stale"], [])
        self.assertNotIn("SOVF", stale_file.read_text())


if __name__ == "__main__":
    unittest.main()
