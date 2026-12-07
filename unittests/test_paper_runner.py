"""
Unit tests for Alpaca Paper Trading Runner (gill_01_paper_runner.py):
  - Account reset and liquidation
  - 5-minute tick execution
  - Target position netting
  - Paper logging to strategies/paper_log.log
"""

import sys
import unittest
from unittest.mock import patch, MagicMock
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from strategies.gill_01_paper_runner import (
    AlpacaPaperDataContext,
    AlpacaPaperTradingRunner,
    get_paper_runner,
    reset_paper_account,
    run_paper_tick,
    log_file_path,
)
from strategies.TradingDataClasses import (
    CircuitBreakerTier,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioState,
    PositionSnapshot,
    PositionUnit,
    TargetPosition,
    TimeHorizon,
)


class TestAlpacaPaperRunner(unittest.TestCase):

    def test_01_log_file_exists(self):
        """Test that paper_log.log path exists and is configured."""
        self.assertTrue(log_file_path.exists())

    def test_02_paper_runner_initialization(self):
        """Test runner initialization with candidate strategies."""
        runner = AlpacaPaperTradingRunner()
        self.assertEqual(len(runner.strategies), 2)
        strat_names = [s.name for s in runner.strategies]
        self.assertIn("CrossSectionalMR_30m", strat_names)
        self.assertIn("ORB_RVOL_Intraday", strat_names)

    def test_03_paper_data_context(self):
        """Test AlpacaPaperDataContext get_latest_quote and get_history."""
        now = datetime(2026, 8, 16, 10, 0, 0)
        ctx = AlpacaPaperDataContext(now, ["AAPL", "MSFT", "NVDA"])
        quote = ctx.get_latest_quote("AAPL")
        self.assertIn("mark", quote)
        self.assertGreater(quote["mark"], 0)

        df_hist = ctx.get_history(["AAPL"], window=20, cadence="5m")
        self.assertGreater(len(df_hist), 0)

    def test_04_target_position_netting(self):
        """Test whole-share target position delta resolution."""
        runner = AlpacaPaperTradingRunner(symbols=["SOFI", "PLTR"])
        now = datetime(2026, 8, 16, 10, 0, 0)
        ctx = AlpacaPaperDataContext(now, ["SOFI", "PLTR"])

        port = PortfolioState(
            timestamp=now,
            total_equity=2500.0,
            cash=2500.0,
            positions={
                "SOFI": PositionSnapshot(symbol="SOFI", shares=10.0, average_price=20.0, current_price=20.0, market_value=200.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0, weight=0.08),
            }
        )

        # Target: SOFI 25 shares (delta = +15), PLTR 10 shares (delta = +10)
        targets = [
            TargetPosition(symbol="SOFI", target_value=25, unit=PositionUnit.SHARES),
            TargetPosition(symbol="PLTR", target_value=10, unit=PositionUnit.SHARES),
        ]

        deltas = runner._net_target_positions(targets, port, ctx)
        self.assertEqual(deltas.get("SOFI"), 15)
        self.assertEqual(deltas.get("PLTR"), 10)

    @patch("strategies.gill_01_paper_runner.AlpacaPaperTradingRunner._init_alpaca_client")
    def test_05_module_convenience_functions(self, mock_init):
        """Test reset_paper_account and run_paper_tick functions with mocked client to protect live account."""
        runner = AlpacaPaperTradingRunner()
        mock_client = MagicMock()
        mock_client.get_account.return_value = MagicMock(portfolio_value="2500.0", cash="2500.0", buying_power="5000.0", id="test-acc-id", equity="2500.0", last_equity="2500.0")
        mock_client.get_all_positions.return_value = []
        mock_client.get_orders.return_value = []
        mock_client.submit_order.return_value = MagicMock(id="test-mock-order-id")
        mock_client.get_order_by_id.return_value = MagicMock(
            status=MagicMock(value="filled"),
            filled_avg_price="26.88",
            filled_qty="13",
            id="test-mock-order-id",
        )
        runner.alpaca_client = mock_client

        with patch("strategies.gill_01_paper_runner.get_paper_runner", return_value=runner), \
             patch("strategies.StrategyLedger.get_strategy_ledger") as mock_ledger, \
             patch("strategies.gill_01_paper_runner.logger") as mock_logger, \
             patch.object(runner, "_append_telemetry_file") as mock_telemetry:
            mock_ledger.return_value = MagicMock()
            reset_res = reset_paper_account()
            self.assertIn("status", reset_res)

            now_date = datetime.now().strftime("%Y-%m-%d")
            tick_res = run_paper_tick(now_date, "10:00")
            self.assertIn("strategies_evaluated", tick_res)
            self.assertEqual(tick_res["strategies_evaluated"], 2)

    def test_06_interface_paper_summary_and_route(self):
        """Test interface/libs/lib_paper.py and /paper Flask route."""
        from interface.libs.lib_paper import get_paper_trading_summary
        from interface.app import app

        summary = get_paper_trading_summary()
        self.assertIn("base_capital", summary)
        self.assertEqual(summary["base_capital"], 2500.0)
        self.assertIn("strategies", summary)
        self.assertEqual(len(summary["strategies"]), 2)
        self.assertIn("telemetry_stats", summary)

        client = app.test_client()
        res_page = client.get("/paper")
        self.assertEqual(res_page.status_code, 200)

        res_api = client.get("/api/paper/stats")
        self.assertEqual(res_api.status_code, 200)
        self.assertTrue(res_api.is_json)


if __name__ == "__main__":
    unittest.main()
