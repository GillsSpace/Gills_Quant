"""
Unit tests for logic/DataWindow.py and logic/lib_dynamic_filters.py
"""

import unittest
from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl
import xarray as xr

from logic.DataWindow import DataWindow, DW
from logic.DataManager import DataManager
from logic.lib_dynamic_filters import DynamicFilter, DF, F, UniverseMask


class TestDataWindow(unittest.TestCase):

    def setUp(self):
        from datetime import date, timedelta
        from logic.DataCatalog import DataCatalog

        cat = DataCatalog(DataManager.data_path)
        yesterday_str = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        if cat.has_parquet_data():
            self.days = [
                d for d in cat.available_days(end=yesterday_str)
                if datetime.strptime(d, "%Y-%m-%d").weekday() < 5
            ]
            # Pick liquid symbols known to exist across recent months
            avail_syms = set(cat.available_idents(start=self.days[-10], end=self.days[-1])) if len(self.days) >= 10 else set()
            preferred = [s for s in ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"] if s in avail_syms]
            self.symbols = preferred if len(preferred) >= 5 else sorted(avail_syms)[:5]
        elif DataManager.hot_path_db.exists():
            ds = xr.open_zarr(DataManager.hot_path_db, consolidated=True)
            self.days = sorted([str(d) for d in ds.day.values])
            self.symbols = [str(s) for s in ds.ident.values[:5]]
            ds.close()
        else:
            self.skipTest("Neither Parquet Lakehouse nor Hot database found.")

        if len(self.days) < 10:
            self.skipTest("Insufficient days in database for test.")

    def test_01_instantiation_defaults_and_properties(self):
        """Test instantiation with defaults (start_day=None, end_day=None)."""
        with DataWindow(idents=self.symbols[:3]) as window:
            self.assertTrue(len(window.available_days) > 0)
            self.assertTrue(len(window.available_symbols) > 0)
            self.assertEqual(window.sampling_frequency, "5m")
            self.assertTrue(window.adjust_prices)

            # Test 1d get_pane
            pane_1d = window.get_pane(
                window_length=5,
                as_of_day=window.available_days[-1],
                cadence="1d",
                return_format="polars"
            )
            self.assertIsInstance(pane_1d, pl.DataFrame)
            self.assertTrue(pane_1d.shape[0] > 0)

            # Test 5m get_pane with zero-lookahead time gating on anchor day
            pane_5m = window.get_pane(
                window_length=2,
                as_of_day=window.available_days[-1],
                cadence="5m",
                as_of_time="12:00",
                return_format="polars"
            )
            self.assertIsInstance(pane_5m, pl.DataFrame)
            if "time" in pane_5m.columns and len(pane_5m) > 0:
                pane_5m_anchor = pane_5m.filter(pl.col("day") == window.available_days[-1])
                if len(pane_5m_anchor) > 0:
                    max_time = pane_5m_anchor["time"].max()
                    self.assertLessEqual(str(max_time), "12:00")

            # Test 2D Wide format
            pane_wide = window.get_pane(
                window_length=5,
                as_of_day=window.available_days[-1],
                cadence="1d",
                var="quote.closePrice",
                return_format="wide"
            )
            self.assertIsInstance(pane_wide, pl.DataFrame)
            self.assertIn("day", pane_wide.columns)
            self.assertEqual(pane_wide.shape[0], 5)

    def test_02_window_length_parsing_and_error_handling(self):
        """Test string notations ('10d', '50b') and invalid window handling."""
        start_day, end_day = self.days[-5], self.days[-1]
        with DataWindow(start_day=start_day, end_day=end_day, idents=self.symbols[:2]) as window:
            # Test string '3d'
            pane_3d = window.get_pane(window_length="3d", as_of_day=end_day, cadence="1d")
            self.assertIsInstance(pane_3d, pl.DataFrame)

            # Requesting 100 days when only 5 exist with on_invalid_window='error'
            with self.assertRaises(ValueError):
                window.get_pane(window_length=100, as_of_day=end_day, cadence="1d", on_invalid_window="error")

    def test_03_weekends_trading_hours_and_cadence(self):
        """Test weekend filtering, trading hours gating, and 30m/1h cadences."""
        start_day, end_day = self.days[-8], self.days[-1]
        with DataWindow(
            start_day=start_day,
            end_day=end_day,
            idents=self.symbols[:2],
            exclude_weekends=True,
            exclude_non_trading_hours=True,
            frequency="30m"
        ) as window:
            for d in window.available_days:
                self.assertLess(datetime.strptime(d, "%Y-%m-%d").weekday(), 5)

            for t in window.available_times:
                self.assertTrue("09:30" <= t <= "16:00")
                self.assertEqual(int(t.split(':')[1]) % 30, 0)

            # Test get_pane with 30m cadence
            pane_30m = window.get_pane(
                window_length=3,
                as_of_day=end_day,
                cadence="30m",
                return_format="polars"
            )
            self.assertIsInstance(pane_30m, pl.DataFrame)
            if "time" in pane_30m.columns:
                unique_times = pane_30m["time"].unique().to_list()
                for t in unique_times:
                    self.assertEqual(int(t.split(':')[1]) % 30, 0)

    def test_04_iter_panes_generator(self):
        """Test iter_panes generator over daily and intraday steps."""
        start_day, end_day = self.days[-3], self.days[-1]
        with DataWindow(start_day=start_day, end_day=end_day, idents=self.symbols[:2], frequency="1h") as window:
            daily_steps = list(window.iter_panes(window_length=2, cadence="1d", return_format="wide"))
            self.assertTrue(len(daily_steps) > 0)
            for d, pane in daily_steps:
                self.assertIsInstance(d, str)
                self.assertIsInstance(pane, pl.DataFrame)

    def test_05_export_all(self):
        """Test export_all to Polars and parquet."""
        start_day, end_day = self.days[-3], self.days[-1]
        with DataWindow(start_day=start_day, end_day=end_day, idents=self.symbols[:2], frequency="1d") as window:
            df_polars = window.export_all(export_format="polars")
            self.assertIsInstance(df_polars, pl.DataFrame)
            self.assertTrue(len(df_polars) > 0)

            # Test parquet export to top-level cache/panes/
            test_parquet = Path(window.cache_dir) / "panes" / "test_export.parquet"
            try:
                window.export_all(export_format="parquet", destination_path=test_parquet)
                self.assertTrue(test_parquet.exists())
            finally:
                if test_parquet.exists():
                    test_parquet.unlink()

    def test_06_dynamic_filters_fluent_dsl(self):
        """Test DynamicFilter fluent builder, AST serialization, and compilation."""
        filt = (
            DF.daily()
            .where(F('quote.closePrice') >= 1.0)
            .where(F('fundamental.avg10DaysVolume') >= 100_000)
            .top_n(by='quote.closePrice', n=3)
            .intraday(lag='5m')
            .where(F('quote.askPrice') - F('quote.bidPrice') <= 1.0)
        )

        d = filt.to_dict()
        self.assertIn("daily", d)
        self.assertIn("intraday", d)
        self.assertEqual(len(d["daily"]), 2)
        self.assertEqual(len(d["intraday"]), 1)

        # Test from_dict roundtrip
        reconstructed = DynamicFilter.from_dict(d)
        self.assertEqual(len(reconstructed.daily_rules), 2)
        self.assertEqual(len(reconstructed.intraday_rules), 1)

        # Test compilation against DataWindow
        start_day, end_day = self.days[-5], self.days[-1]
        with DataWindow(start_day=start_day, end_day=end_day, idents=self.symbols[:5]) as window:
            mask = filt.compile(window)
            self.assertIsInstance(mask, UniverseMask)
            active_syms = mask.get_active_symbols(end_day)
            self.assertIsInstance(active_syms, list)

    def test_07_asset_type_and_metadata(self):
        """Test asset_type='stocks' filtering and include_metadata=True attachment."""
        start_day, end_day = self.days[-3], self.days[-1]
        with DataWindow(start_day=start_day, end_day=end_day, idents=["AAPL", "SPY"], asset_type="stocks", include_metadata=True) as window:
            # SPY is an ETF/fund so it should be filtered out by asset_type='stocks'
            self.assertIn("AAPL", window.available_symbols)
            self.assertNotIn("SPY", window.available_symbols)

            pane = window.get_pane(window_length=2, frequency="1d", include_metadata=True)
            self.assertIsInstance(pane, pl.DataFrame)
            self.assertIn("sector", pane.columns)
            self.assertIn("industry", pane.columns)
            if len(pane) > 0:
                self.assertEqual(pane["ident"][0], "AAPL")
                self.assertIsNotNone(pane["sector"][0])
                self.assertIsNotNone(pane["industry"][0])


if __name__ == '__main__':
    unittest.main()
