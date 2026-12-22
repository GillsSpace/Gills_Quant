import unittest
import numpy as np

from logic.DataReader import Panel
from logic.lib_dynamic_filters import DynamicFilter as DF, F, UniverseMask


class TestDynamicFilters(unittest.TestCase):
    def test_compile_daily_rules_transforms_lag_and_top_n(self):
        """Verify daily filter compilation with rolling transforms, 1-day lag, and top-N ranking.

        Returns
        -------
        None
            Asserts expected active symbol slices across days.

        Notes
        -----
        [AI written]
        """
        days = np.array(["2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13"])
        idents = ["AAPL", "MSFT", "PENNY"]
        close = np.array([
            [100.0, 200.0, 2.0],
            [102.0, 198.0, 2.5],
            [105.0, 202.0, 3.0],
            [110.0, 205.0, 3.5],
        ])
        vol = np.array([
            [1_000_000.0, 2_000_000.0, 5_000_000.0],
            [1_200_000.0, 1_800_000.0, 5_000_000.0],
            [1_500_000.0, 1_500_000.0, 5_000_000.0],
            [2_000_000.0, 1_200_000.0, 5_000_000.0],
        ])
        panel = Panel({"close": close, "volume": vol}, ts=days, idents=idents, days=days)

        filt = (
            DF.daily()
            .where(F("close") >= 5.0)
            .where(F("close", lag="1d").rolling_mean(window=2) >= 100.0)
            .top_n(by=F("close") * F("volume"), n=1)
        )
        mask = filt.compile(panel)
        self.assertIsInstance(mask, UniverseMask)
        # Day 0 & 1 have NaN for lagged 2-day rolling mean
        self.assertEqual(mask.get_active_symbols("2026-08-10"), [])
        self.assertEqual(mask.get_active_symbols("2026-08-11"), [])
        # Day 2 (2026-08-12): MSFT has higher dollar volume than AAPL; PENNY excluded by price >= 5
        self.assertEqual(mask.get_active_symbols("2026-08-12"), ["MSFT"])
        self.assertEqual(mask.get_active_symbols(2), ["MSFT"])

    def test_compile_intraday_spread_rule_with_lag(self):
        """Verify intraday bid-ask spread filtering across single-bar and multi-bar lags.

        Returns
        -------
        None
            Asserts expected active symbols for ``5m`` and ``10m`` lag settings.

        Notes
        -----
        [AI written]
        """
        ts = np.array(["2026-08-14T09:30", "2026-08-14T09:35", "2026-08-14T09:40"])
        days = np.array(["2026-08-14", "2026-08-14", "2026-08-14"])
        times = np.array(["09:30", "09:35", "09:40"])
        idents = ["AAPL", "WIDE"]
        ask = np.array([[100.02, 50.20], [100.03, 50.04], [100.02, 50.50]])
        bid = np.array([[100.00, 50.00], [100.00, 50.00], [100.00, 50.00]])
        panel = Panel({"quote.askPrice": ask, "quote.bidPrice": bid}, ts=ts, idents=idents, days=days, times=times)

        filt = DF.daily().intraday(lag="5m").where((F("quote.askPrice") - F("quote.bidPrice")) <= 0.08)
        mask = filt.compile(panel)
        # Step 0 has NaN lag -> empty; Step 1 sees step 0 spreads (0.02 vs 0.20) -> AAPL only; Step 2 sees step 1 (0.03 vs 0.04) -> both
        self.assertEqual(mask.get_active_symbols("2026-08-14", "09:30"), [])
        self.assertEqual(mask.get_active_symbols("2026-08-14", "09:35"), ["AAPL"])
        self.assertEqual(mask.get_active_symbols(2), ["AAPL", "WIDE"])

        # Multi-bar intraday lag (10m -> 2 bars)
        filt_10m = DF.daily().intraday(lag="10m").where((F("quote.askPrice") - F("quote.bidPrice")) <= 0.08)
        mask_10m = filt_10m.compile(panel)
        self.assertEqual(mask_10m.get_active_symbols(0), [])
        self.assertEqual(mask_10m.get_active_symbols(1), [])
        self.assertEqual(mask_10m.get_active_symbols(2), ["AAPL"])

    def test_fieldexpr_vs_fieldexpr_division_and_custom_callable(self):
        """Verify field-to-field comparisons, division expressions, and custom filter callables.

        Returns
        -------
        None
            Asserts active symbol selection matches compound rule evaluation.

        Notes
        -----
        [AI written]
        """
        days = np.array(["2026-08-10", "2026-08-11", "2026-08-12"])
        idents = ["AAPL", "MSFT"]
        close = np.array([[100.0, 200.0], [110.0, 190.0], [120.0, 180.0]])
        vol = np.array([[10.0, 10.0], [10.0, 10.0], [10.0, 10.0]])
        panel = Panel({"close": close, "volume": vol}, ts=days, idents=idents, days=days)

        filt = (
            DF.daily()
            .where(F("close") >= F("close").rolling_mean(window=2))
            .where((F("close") / F("volume")) >= 10.5)
            .custom(lambda p, m: np.array([[True, True], [True, True], [True, False]]))
        )
        mask = filt.compile(panel)
        self.assertEqual(mask.get_active_symbols(0), [])
        self.assertEqual(mask.get_active_symbols(1), ["AAPL"])
        self.assertEqual(mask.get_active_symbols(2), ["AAPL"])


if __name__ == "__main__":
    unittest.main()
