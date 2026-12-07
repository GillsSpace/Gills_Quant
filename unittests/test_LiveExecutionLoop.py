"""
Unit tests for Live Execution Loop & Coordinator.
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

import polars as pl
from strategies.StrategiesBase import BaseStrategy, DataContext
from strategies.TradingDataClasses import (
    ExecutionMode,
    OrderType,
    PortfolioState,
    PositionUnit,
    StrategyOutput,
    TargetPosition,
    TimeHorizon,
)
from strategies.LiveExecutionLoop import LiveExecutionCoordinator, LiveMarketLoopRunner


class DummyStrategy(BaseStrategy):
    def __init__(self):
        super().__init__("dummy_strat", symbols=["AAPL", "MSFT"])

    def predict(self, ctx: DataContext, portfolio=None) -> StrategyOutput:
        return StrategyOutput(
            strategy_name=self.name,
            timestamp=datetime.now(),
            positions=(
                TargetPosition(
                    symbol="AAPL",
                    target_value=0.05,
                    unit=PositionUnit.WEIGHT,
                    order_type=OrderType.MARKET,
                    predict_to=TimeHorizon.FIVE_MIN,
                ),
            )
        )


class MockLiveContext(DataContext):
    def __init__(self, current_ts: datetime, df: pl.DataFrame):
        self._current_ts = current_ts
        self._df = df

    @property
    def current_timestamp(self) -> datetime:
        return self._current_ts

    def get_history(self, symbols=None, window=50, cadence="5m") -> pl.DataFrame:
        return self._df

    def get_latest_quote(self, symbol: str) -> dict:
        return {"mark": 150.0, "lastPrice": 150.0, "askPrice": 150.05, "bidPrice": 149.95, "htbRate": 0.5}


class TestLiveExecutionLoop(unittest.TestCase):

    def test_run_5m_tick(self):
        strategy = DummyStrategy()
        coordinator = LiveExecutionCoordinator(
            mode=ExecutionMode.PAPER_LOCAL,
            registered_strategies=[strategy],
        )

        dummy_df = pl.DataFrame({
            "timestamp": [datetime(2026, 8, 12, 10, 0)],
            "symbol": ["AAPL"],
            "open": [150.0],
            "high": [151.0],
            "low": [149.0],
            "close": [150.0],
            "volume": [10000.0],
        })
        ctx = MockLiveContext(datetime(2026, 8, 12, 10, 0), dummy_df)

        result = coordinator.run_5m_tick("2026-08-12", "10:00", ctx=ctx)
        self.assertEqual(result["timestamp"], "2026-08-12 10:00")
        self.assertEqual(result["strategies_run"], 1)
        self.assertGreaterEqual(result["orders_placed"], 0)


if __name__ == "__main__":
    unittest.main()
