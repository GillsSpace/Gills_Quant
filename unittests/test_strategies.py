"""
Unit tests for Gills Quant Strategy Framework:
  - BaseStrategy abstract class and DataContext interface
  - Canonical TradingDataClasses (TargetPosition, StrategyOutput, PortfolioState, PositionSnapshot)
  - Concrete alpha models (MeanReversionStrategy, OpeningRangeBreakoutStrategy, EDGARCatalystDriftStrategy)
  - High-Throughput Panel Backtester (Backtester)
"""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

# Add project root to sys.path
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from strategies.StrategiesBase import BaseStrategy, DataContext
from strategies.TradingDataClasses import (
    BacktestConfig,
    CircuitBreakerTier,
    OrderSide,
    OrderStatus,
    OrderType,
    OrderUrgency,
    PortfolioState,
    PositionSnapshot,
    PositionState,
    PositionUnit,
    StrategyOutput,
    StrategyType,
    TargetPosition,
    TearSheetMetrics,
    TimeHorizon,
)
from logic.DataReader import Panel
from strategies.Backtester import BacktestDataContext, Backtester, TearSheetAnalytics
from strategies.implementations.MeanReversionStrategy import MeanReversionStrategy
from strategies.implementations.OpeningRangeBreakoutStrategy import OpeningRangeBreakoutStrategy
from strategies.implementations.EDGARCatalystDriftStrategy import EDGARCatalystDriftStrategy


class MockSimpleDataContext(DataContext):
    """Simple in-memory DataContext for unit testing strategies."""

    def __init__(self, current_dt: datetime, hist_df: pl.DataFrame, quotes: dict, symbols: list):
        self._current_dt = current_dt
        self._hist_df = hist_df
        self._quotes = quotes
        self._symbols = symbols

    @property
    def current_timestamp(self) -> datetime:
        return self._current_dt

    def get_history(self, symbols=None, window=50, cadence="5m") -> pl.DataFrame:
        if symbols:
            target_syms = [symbols] if isinstance(symbols, str) else symbols
            return self._hist_df.filter(pl.col("symbol").is_in(target_syms))
        return self._hist_df

    def get_latest_quote(self, symbol: str) -> dict:
        return self._quotes.get(symbol, {"mark": 50.0, "lastPrice": 50.0, "bidPrice": 49.98, "askPrice": 50.02, "htbRate": 0.5})

    def get_active_universe(self) -> list:
        return list(self._symbols)


class TestStrategyFramework(unittest.TestCase):

    def test_01_enums_and_dataclasses(self):
        """Test PositionUnit, OrderType, TimeHorizon, and dataclass validation."""
        self.assertEqual(PositionUnit.WEIGHT.value, "WEIGHT")
        self.assertEqual(PositionUnit.DOLLARS.value, "DOLLARS")
        self.assertEqual(PositionUnit.SHARES.value, "SHARES")

        self.assertEqual(OrderType.MARKET.value, "MARKET")
        self.assertEqual(OrderType.LIMIT.value, "LIMIT")
        self.assertEqual(OrderType.BRACKET.value, "BRACKET")

        self.assertEqual(TimeHorizon.from_str("5m"), TimeHorizon.FIVE_MIN)
        self.assertEqual(TimeHorizon.from_str("30m"), TimeHorizon.THIRTY_MIN)

        now = datetime(2026, 8, 16, 10, 0, 0)
        target1 = TargetPosition(
            symbol="AAPL",
            target_value=0.10,
            unit=PositionUnit.WEIGHT,
            order_type=OrderType.BRACKET,
            limit_price=50.0,
            stop_loss_price=48.0,
            take_profit_price=54.0,
            predict_to=TimeHorizon.THIRTY_MIN,
            confidence=0.85,
        )
        self.assertTrue(target1.validate())

        output = StrategyOutput(
            timestamp=now,
            strategy_name="MR_Test",
            positions=(target1,),
        )
        df_pl = output.to_polars()
        self.assertEqual(len(df_pl), 1)
        self.assertEqual(df_pl["symbol"][0], "AAPL")
        self.assertEqual(df_pl["target_value"][0], 0.10)

    def test_02_portfolio_state_methods(self):
        """Test PortfolioState leverage and snapshot metrics."""
        now = datetime(2026, 8, 16, 10, 0, 0)
        pos_aapl = PositionSnapshot(
            symbol="AAPL",
            shares=50.0,
            average_price=45.0,
            current_price=50.0,
            market_value=2500.0,
            unrealized_pnl=250.0,
            unrealized_pnl_pct=0.111,
            weight=1.0,
        )
        portfolio = PortfolioState(
            timestamp=now,
            account_id="TEST_ACCT",
            total_equity=2500.0,
            cash=0.0,
            buying_power=2500.0,
            positions={"AAPL": pos_aapl},
            peak_equity=2500.0,
        )
        self.assertTrue(pos_aapl.is_long)
        self.assertFalse(pos_aapl.is_short)
        self.assertEqual(portfolio.gross_exposure, 2500.0)
        self.assertEqual(portfolio.gross_leverage, 1.0)
        self.assertEqual(portfolio.drawdown_pct, 0.0)

    def test_03_mean_reversion_strategy_signals(self):
        """Test MeanReversionStrategy signal calculation."""
        strategy = MeanReversionStrategy(
            name="MR_Test",
            symbols=["AAPL", "MSFT"],
            parameters={"lookback_window": 10, "entry_z_score": 1.5, "exit_z_score": 0.5, "min_price": 10.0, "max_price": 120.0},
            time_horizon=TimeHorizon.THIRTY_MIN,
        )

        now = datetime(2026, 8, 16, 11, 0, 0)
        records = []
        for i in range(25):
            ts = now - timedelta(minutes=30 * (25 - i))
            p_aapl = 50.0 if i < 20 else 35.0  # Sharp crash to trigger oversold
            p_msft = 60.0 + (i % 2) * 0.1
            records.append({"timestamp": ts, "symbol": "AAPL", "open": p_aapl + 0.1, "high": p_aapl + 0.5, "low": p_aapl - 0.5, "close": p_aapl, "volume": 15000, "adv10": 2000000.0})
            records.append({"timestamp": ts, "symbol": "MSFT", "open": p_msft, "high": p_msft + 0.2, "low": p_msft - 0.2, "close": p_msft, "volume": 15000, "adv10": 2000000.0})

        df_hist = pl.DataFrame(records)
        quotes = {
            "AAPL": {"mark": 35.0, "bidPrice": 34.98, "askPrice": 35.02, "avg10DaysVolume": 2000000.0},
            "MSFT": {"mark": 60.0, "bidPrice": 59.98, "askPrice": 60.02, "avg10DaysVolume": 2000000.0},
        }
        ctx = MockSimpleDataContext(now, df_hist, quotes, ["AAPL", "MSFT"])
        output = strategy.predict(ctx)

        self.assertEqual(output.strategy_name, "MR_Test")
        self.assertTrue(strategy.validate_output(output))

    def test_04_opening_range_breakout_strategy_signals(self):
        """Test OpeningRangeBreakoutStrategy 15:50 flat exit and ORB trigger."""
        orb_strat = OpeningRangeBreakoutStrategy(
            name="ORB_Test",
            symbols=["AAPL"],
            parameters={"rvol_threshold": 1.5, "min_price": 10.0, "max_price": 80.0},
        )
        now_flat = datetime(2026, 8, 16, 15, 50, 0)
        df_hist = pl.DataFrame([{"timestamp": now_flat, "symbol": "AAPL", "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.5, "volume": 20000}])
        quotes = {"AAPL": {"mark": 50.5, "bidPrice": 50.48, "askPrice": 50.52}}

        ctx_flat = MockSimpleDataContext(now_flat, df_hist, quotes, ["AAPL"])
        port = PortfolioState(
            timestamp=now_flat,
            total_equity=2500.0,
            positions={"AAPL": PositionSnapshot(symbol="AAPL", shares=10.0, average_price=49.0, current_price=50.5, market_value=505.0, unrealized_pnl=15.0, unrealized_pnl_pct=0.03, weight=0.2)},
        )

        output_flat = orb_strat.predict(ctx_flat, portfolio=port)
        self.assertEqual(len(output_flat.positions), 1)
        self.assertEqual(output_flat.positions[0].target_value, 0.0)
        self.assertEqual(output_flat.positions[0].urgency, OrderUrgency.URGENT)

    def test_05_backtester_panel_execution(self):
        """Test high-throughput Backtester execution across an in-memory Panel."""
        days_list = ["2026-08-14", "2026-08-15"]
        times_list = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55", "10:00"]
        idents = ["AAPL", "MSFT"]

        ts_arr = np.array([f"{d}T{t}:00" for d in days_list for t in times_list])
        days_arr = np.array([d for d in days_list for _ in times_list])
        times_arr = np.array([t for _ in days_list for t in times_list])
        n_t, n_s = len(ts_arr), len(idents)

        mark = np.zeros((n_t, n_s), dtype=np.float64)
        bid = np.zeros((n_t, n_s), dtype=np.float64)
        ask = np.zeros((n_t, n_s), dtype=np.float64)
        vol = np.zeros((n_t, n_s), dtype=np.float64)
        for idx in range(n_t):
            step_in_day = idx % len(times_list)
            mark[idx, 0] = 50.0 + (step_in_day * 0.1)
            bid[idx, 0] = 49.98 + (step_in_day * 0.1)
            ask[idx, 0] = 50.02 + (step_in_day * 0.1)
            vol[idx, 0] = 10000.0
            mark[idx, 1] = 60.0
            bid[idx, 1] = 59.98
            ask[idx, 1] = 60.02
            vol[idx, 1] = 15000.0

        panel = Panel(
            arrays={
                "quote.mark": mark,
                "quote.bidPrice": bid,
                "quote.askPrice": ask,
                "quote.totalVolume": vol,
                "fundamental.avg10DaysVolume": np.full((n_t, n_s), 1_000_000.0),
            },
            ts=ts_arr,
            idents=idents,
            days=days_arr,
            times=times_arr,
        )

        class DummyBuyStrategy(BaseStrategy):
            def predict(self, ctx, portfolio=None):
                hist = ctx.get_history(symbols=["AAPL"], window=2, cadence="5m")
                self.assert_hist_ok = hist.height <= 2
                return StrategyOutput(
                    timestamp=ctx.current_timestamp,
                    strategy_name=self.name,
                    positions=(TargetPosition(symbol="AAPL", target_value=0.10, unit=PositionUnit.WEIGHT),),
                )

        dummy_strat = DummyBuyStrategy(name="DummyStrat", symbols=["AAPL", "MSFT"])
        config = BacktestConfig(initial_capital=2500.0, integer_shares_only=True)

        backtester = Backtester(strategy=dummy_strat, panel=panel, config=config)
        metrics, df_eq, df_trades = backtester.run(rth=False)

        self.assertIsInstance(metrics, TearSheetMetrics)
        self.assertEqual(len(df_eq), n_t)
        self.assertGreater(len(df_trades), 0)
        self.assertTrue(getattr(dummy_strat, "assert_hist_ok", False))
        formatted_sheet = TearSheetAnalytics.format_tear_sheet(metrics, "DummyStrat")
        self.assertIn("GILLS QUANT ENGINE", formatted_sheet)


if __name__ == "__main__":
    unittest.main()
