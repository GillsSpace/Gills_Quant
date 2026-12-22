# Legacy Strategy, Backtesting & Execution Stack — Technical Archive

This document preserves a complete technical record of the strategy framework, panel backtester, alpha models, execution engines, virtual sub-portfolio ledger, Alpaca paper-trading runner, and `/paper` dashboard that were removed from Gills Quant Engine on **2026-12-22**.

> **Purpose**: Retain every exact contract, parameter, broker quirk, architectural blueprint, and **empirical production failure mode** (including the silent dynamic-order-chasing failure and `StrategyLedger` short-position corruption) so a future v2 implementation can rebuild cleanly without repeating the same mistakes.

---

## 1. Overview & Inventory of Removed Files

### 1.1 Removed Paths

| Path | Tracking | Category | Notes |
| :--- | :--- | :--- | :--- |
| `strategies/__init__.py` | Untracked (`.gitignore`) | Strategy package | Re-exported `TradingDataClasses`, `StrategiesBase`, `Backtester`, implementations, and paper runner (did *not* export `ExecutionBridge`, `LiveExecutionLoop`, `StrategyLedger`). |
| `strategies/StrategiesBase.py` | Untracked | Core ABCs | `DataContext` & `BaseStrategy` abstract base classes. |
| `strategies/TradingDataClasses.py` | Untracked | Contracts | 10 Enums, 20 dataclasses, 1 alias (`PositionState = PositionSnapshot`). |
| `strategies/Backtester.py` | Untracked | Backtester | `BacktestDataContext`, `Backtester`, `TearSheetAnalytics`. |
| `strategies/ExecutionBridge.py` | Untracked | Execution | `SchwabOrderGenerator`, `SchwabLiveEngine` (`SchwabExecutionManager`), `ExecutionBridge`. |
| `strategies/LiveExecutionLoop.py` | Untracked | Execution | `LiveExecutionCoordinator` (`LiveMarketLoopRunner`). Never wired into production. |
| `strategies/StrategyLedger.py` | Untracked | Ledger | `VirtualSubPortfolio`, `MultiStrategyAttributionLedger`, `get_strategy_ledger()`. |
| `strategies/gill_01_paper_runner.py` | Untracked | Paper runner | Only active production execution engine (`run_paper_tick`, `reset_paper_account`). |
| `strategies/implementations/__init__.py` | Untracked | Alpha models | Re-exported the 3 concrete strategies. |
| `strategies/implementations/MeanReversionStrategy.py` | Untracked | Alpha model | Cross-sectional residual mean reversion (`30m`). |
| `strategies/implementations/OpeningRangeBreakoutStrategy.py` | Untracked | Alpha model | Opening range breakout with RVOL (`5m`). |
| `strategies/implementations/EDGARCatalystDriftStrategy.py` | Untracked | Alpha model | Post-earnings/SEC filing drift swing (`1d`). |
| `strategies/Backtest_Walkthrough.ipynb` | Untracked | Notebook | Legacy Zarr-era walkthrough (`data/hot/master_db.zarr`). |
| `strategies/Strats_architecture.md` | Untracked | Doc | Legacy Zarr-era architecture draft (Aug 2026). |
| `strategies/paper_log.log`, `strategies/strategy_attribution.json` | Untracked | Runtime state | Stale runtime artifacts inside `strategies/`. |
| `interface/libs/lib_paper.py` | Tracked | Portal backend | Summary loader & telemetry/log parser for `/paper`. |
| `interface/templates/pages/paper_trading.html` | Tracked | Portal UI | 798-line paper trading dashboard (replaced by blank `trade.html`). |
| `unittests/test_strategies.py` | Tracked | Unit tests | 5 tests for enums/dataclasses, MR, ORB flatten, `Backtester`. |
| `unittests/test_ExecutionBridge.py` | Tracked | Unit tests | 5 tests for `TargetPosition`, deltas, long→short reversal, bracket JSON, local fill. |
| `unittests/test_LiveExecutionLoop.py` | Tracked | Unit tests | 1 minimal test for `run_5m_tick`. |
| `unittests/test_paper_runner.py` | Tracked | Unit tests | 6 tests for runner init, context, netting, mocked reset/tick, `/paper` route. |
| `docs/Backtest_Walkthrough.ipynb` | Tracked | Docs notebook | Parquet/Panel-era walkthrough (15 cells). |
| `docs/strategies_architecture.md` | Tracked | Docs | Updated architecture doc (Dec 2026; still retained several Zarr references). |
| `docs/api/backtester.md`, `execution_bridge.md`, `implementations.md`, `live_execution_loop.md`, `paper_runner.md`, `strategies_base.md`, `strategy_ledger.md`, `trading_dataclasses.md` | Tracked | Docs API stubs | MkDocs `mkdocstrings` reference pages. |
| `data/paper/` | Untracked | Runtime data | `execution_telemetry.csv` (3,945 rows), `strategy_trades.csv` (2,804 rows), `strategy_attribution.json`. |
| `logs/paper_log.log` | Untracked | Runtime log | 5.6 MB, 38,235 lines (Aug–Dec 2026). |
| `tests/Strat_Testing.ipynb` | Untracked | Research | Legacy `DataWindow` momentum & short HTB friction notebook. |
| `tests/Strat_Test_Barra.ipynb` | Untracked | Research | Legacy `DataWindow` Barra factor decomposition & OU AR(1) half-life notebook. |
| `tests/Schwab_Account_Tests.ipynb` | Untracked | Broker smoke | 4-cell Schwab `linked_accounts()` / `quote("AAPL")` check. |
| `tests/class_testing.py` | Untracked | Legacy script | Called legacy `logic.PaperManager.execute_paper_trading("12:40")`. |
| `logic/__pycache__/PaperManager*.pyc`, `logic/__pycache__/Stratagies*.pyc` | Untracked | Stale bytecode | Leftover `.pyc` files from deleted legacy modules. |

### 1.2 Intentionally Preserved Components

- **Unified Parquet Lakehouse**: `logic/DataReader.py` (`DR`, `Panel`), `logic/DataManager.py`, `logic/UniverseManager.py`, `logic/lib_parquet.py`, `logic/lib_schemas.py`, `logic/lib_edgar.py`, `logic/lib_time.py`, `logic/lib_files.py`, `logic/lib_notifications.py`, `logic/lib_plots.py`.
- **Dynamic Filter DSL**: `logic/lib_dynamic_filters.py` (`DF`, `F`, `UniverseMask`) — still used by data research/notebooks and tested by `unittests/test_DynamicFilters.py`.
- **Alpaca Corporate Actions Client**: `logic/lib_clients.py::create_client_alpaca_corporate_actions()` — still used as secondary split/dividend source in `logic/lib_parquet.py` and tested by `unittests/test_DataManager.py`. (The trading client `create_client_alpaca_trading()` was removed.)
- **Portal Trade Tab**: Blank placeholder route `/trade` (`interface/templates/pages/trade.html`), with `/paper` issuing a `302` redirect to `/trade`.
- **Unrelated `tests/` files**: `tests/DataBase_test.ipynb`, `tests/API_test.ipynb`, `tests/test_01.py`.
- **UI theme `'paper'`**: Kept in `interface/templates/pages/settings.html` and `interface/static/js/settings.js` (it is a light color scheme, unrelated to paper trading).

---

## 2. Core Strategy & Data Contracts (`StrategiesBase.py`, `TradingDataClasses.py`)

### 2.1 `DataContext` (ABC)

Zero-lookahead data contract enabling "Write-Once, Run-Anywhere" strategies across backtest, paper, and live contexts:

- **Required abstract members**:
  - `current_timestamp -> datetime` (property)
  - `get_history(symbols=None, window=50, cadence="5m") -> pl.DataFrame` — expected schema: `['timestamp', 'symbol', 'open', 'high', 'low', 'close', 'volume']`
  - `get_latest_quote(symbol: str) -> Dict[str, Any]` — L1 snapshot (`bid`, `ask`, `mark`, `volume`, `htbRate`, etc.)
- **Optional concrete defaults**:
  - `get_fundamental(symbol: str, fvar_name: str) -> float` (default `nan`)
  - `get_fundamental_history(symbol: str, quarters: int = 4) -> List[Dict[str, Any]]` (default `[]`)
  - `get_active_universe() -> List[str]` (default `[]`)

### 2.2 `BaseStrategy` (ABC)

- **`__init__`**: `name`, `symbols`, `parameters`, `time_horizon=TimeHorizon.THIRTY_MIN`, `strategy_type=StrategyType.CUSTOM`, `enabled=True`. Scoped logger: `gills_quant.strategies.<name>`.
- **Required abstract method**: `predict(ctx: DataContext, portfolio: Optional[PortfolioState] = None) -> StrategyOutput`.
- **Lifecycle hooks (optional overrides)**: `on_start()`, `on_day_open(dt)` (`09:30`), `on_bar_5m(dt)`, `on_bar_30m(dt)`, `on_bar_1h(dt)`, `on_day_close(dt)` (`16:00`), `on_order_fill(fill: FillEvent)`, `on_stop()`.
- **Helpers**: `validate_output(output)` (validates each `TargetPosition` and asserts `target_value in [-1.0, 1.0]` for `PositionUnit.WEIGHT`), `get_parameter(key, default=None)`, `set_parameter(key, value)`.

### 2.3 Canonical Enums (10 Total)

| Enum | Base | Values |
| :--- | :--- | :--- |
| `PositionUnit` | `str, Enum` | `WEIGHT`, `DOLLARS`, `SHARES` |
| `OrderType` | `str, Enum` | `MARKET`, `LIMIT`, `STOP`, `STOP_LIMIT`, `BRACKET`, `MIDPOINT_PEG`, `TWAP` |
| `OrderSide` | `str, Enum` | `BUY`, `SELL`, `SELL_SHORT`, `BUY_TO_COVER` |
| `OrderStatus` | `str, Enum` | `PENDING_SUBMIT`, `SUBMITTED`, `ACCEPTED`, `WORKING`, `PARTIALLY_FILLED`, `FILLED`, `CANCELED`, `REPLACED`, `REJECTED`, `EXPIRED` |
| `TimeHorizon` | `str, Enum` | `FIVE_MIN="5m"`, `THIRTY_MIN="30m"`, `ONE_HOUR="1h"`, `ONE_DAY="1d"`, `SWING_3D="3d"` (+ `from_str()`) |
| `OrderUrgency` | `str, Enum` | `PATIENT`, `NORMAL`, `URGENT`, `EMERGENCY` |
| `OrderPriority` | `int, Enum` | `P0_EMERGENCY=0`, `P1_PEG_CHASE=1`, `P2_NEW_ENTRY=2`, `P3_PASSIVE_REBALANCE=3` |
| `CircuitBreakerTier` | `str, Enum` | `TIER_0_NORMAL`, `TIER_1_WARNING`, `TIER_2_HARD_HALT`, `TIER_3_EMERGENCY` |
| `ExecutionMode` | `str, Enum` | `BACKTEST`, `PAPER_LOCAL`, `PAPER_ALPACA`, `LIVE_SCHWAB` |
| `StrategyType` | `str, Enum` | `MEAN_REVERSION`, `OPENING_RANGE_BREAKOUT`, `EDGAR_CATALYST_DRIFT`, `MOMENTUM_SCALP`, `CUSTOM` |

### 2.4 Canonical Dataclasses (20 Total + 1 Alias)

| Group | Dataclass | Key Fields / Notes |
| :--- | :--- | :--- |
| Signals & Targets | `TargetPosition` *(frozen)* | `symbol, target_value, unit=WEIGHT, order_type=MARKET, limit_price, stop_loss_price, take_profit_price, predict_to=THIRTY_MIN, confidence=1.0, urgency=NORMAL, metadata`. `.validate()` enforces non-NaN, `confidence in [0,1]`, positive `limit_price` for `LIMIT`, positive SL/TP for `BRACKET`. |
| Signals & Targets | `StrategyOutput` *(frozen)* | `timestamp, strategy_name, positions=(), metadata`. `.to_polars()`, `.to_pandas()`. |
| Signals & Targets | `SizedOrder` *(frozen)* | `symbol, signed_shares: int, side, notional, current_price, order_type, limit_price, stop_loss_price, take_profit_price, urgency=NORMAL, priority=P2_NEW_ENTRY, strategy_id="DEFAULT", metadata`. |
| Portfolio & Ledger | `PositionSnapshot` *(frozen; alias `PositionState`)* | `symbol, shares, average_price, current_price, market_value, unrealized_pnl, unrealized_pnl_pct, weight, htb_rate=0.0, locate_available=1000.0, last_updated`. Props: `is_long`, `is_short`, `is_flat`, `gross_market_value`. |
| Portfolio & Ledger | `PortfolioState` *(frozen)* | `timestamp, account_id="SCHWAB_MARGIN", total_equity=2500.0, cash=2500.0, buying_power=5000.0, positions={}, margin_used=0.0, peak_equity=2500.0, daily_realized_pnl=0.0, daily_unrealized_pnl=0.0, circuit_breaker_tier=TIER_0_NORMAL`. Props: `gross_exposure`, `net_exposure`, `gross_leverage`, `drawdown_pct`. |
| Portfolio & Ledger | `VirtualSubPortfolio` *(mutable)* | `strategy_id, allocated_capital=800.0, virtual_cash=800.0, virtual_positions={}, peak_equity=800.0, realized_pnl=0.0, cumulative_borrow_fees=0.0`. Prop: `total_equity`. |
| Order Lifecycle | `FillEvent` | `fill_id, order_id, symbol, side, filled_shares, fill_price, notional, commission=0.0, sec_finra_fee=0.0, borrow_fee=0.0, timestamp, arrival_midpoint, slippage_bps, spread_capture_pct`. |
| Order Lifecycle | `OrderTicket` | `order_id, client_order_id, symbol, side, order_type, quantity, filled_quantity, remaining_quantity, limit_price, stop_price, status=PENDING_SUBMIT, created_at, updated_at, broker_order_id, account_hash, fills, parent_order_id, child_order_ids, urgency, priority`. |
| Order Lifecycle | `ExecutionTelemetry` | `order_id, symbol, side, t0_generation..t4_complete, arrival_price, arrival_midpoint, arrival_bid, arrival_ask, fill_price, realized_slippage_bps, spread_capture_pct, dollar_savings`. |
| Order Lifecycle | `TradeRecord` | `timestamp, symbol, action, shares, price, notional, commission, sec_finra_fee, borrow_fee, realized_pnl, strategy_id, reason`. |
| Market Data | `QuoteSnapshot` *(frozen)* | `symbol, timestamp, bid_price/size, ask_price/size, last_price/size, mark_price, total_volume, htb_rate, htb_quantity, high/low/open_price, net_change, net_percent_change`. Props: `mid_price`, `spread`, `spread_bps`. |
| Market Data | `Bar5m` *(frozen)* | `symbol, timestamp, open, high, low, close, volume`. |
| Market Data | `OpeningRangeMetrics` | `symbol, date, orh, orl, open_volume, avg_open_volume_10d, rvol, finalized, atr`. |
| EDGAR / Swing | `FundamentalSurpriseResult` | `symbol, filing_date, period_end_date, revenue, prior_4q_revenue_mean, revenue_surprise_z, operating_income, prior_4q_op_income_mean, op_income_surprise_z, operating_margin_expansion, operating_cash_flow, net_income, accrual_quality_score, composite_fundamental_score, is_beat, is_miss`. |
| EDGAR / Swing | `SwingPositionState` | `symbol, direction (+1/-1), entry_date, entry_price, current_price, days_held=1, target_shares=0, stop_loss_price, take_profit_price, confidence=0.5, status="HOLDING"`. |
| Risk & Governance | `RiskCheckResult` | `approved, adjusted_shares, rejection_reason, risk_tier, warning_message, margin_impact`. |
| Risk & Governance | `HTBStatus` | `symbol, htb_rate, locate_quantity, is_shortable, daily_borrow_drag_bps`. |
| Risk & Governance | `DrawdownState` | `current_equity, peak_equity, drawdown_pct, circuit_breaker_tier, sizing_multiplier=1.0, can_open_entries=True`. |
| Backtest | `BacktestConfig` | `initial_capital=2500.0, margin_leverage=2.0, overnight_leverage_cap=1.0, cash_buffer=100.0, spread_crossing=True, default_half_spread_bps=5.0, slippage_bps=0.0, max_volume_pct=0.02, enable_htb_borrow_fees=True, default_htb_rate=0.25, commission_per_trade=0.0, commission_per_share=0.0, sec_fee_rate=0.0000278, finra_taf_per_share=0.000166, finra_taf_max=8.30, integer_shares_only=True, risk_free_rate=0.04`. |
| Backtest | `TearSheetMetrics` | 24 fields: return, CAGR, volatility, Sharpe, Sortino, MDD, MDD duration, Calmar, win rate, PF, trade counts, avg win/loss, payoff ratio, streaks, turnover, borrow fees, commissions/regulatory fees, avg/max gross leverage. |

---

## 3. Backtester & Analytics Engine (`Backtester.py`)

### 3.1 Architecture

- Operated on `logic.DataReader.Panel` — aligned 2D `(T, N)` NumPy arrays (`ts`, `idents`, `days`, optional `times`).
- Accepted optional `logic.lib_dynamic_filters.UniverseMask` compiled against the `Panel` for zero-lookahead point-in-time symbol slicing.
- **`BacktestDataContext`**: O(1) NumPy cursor bounded to `idx <= t_idx`. Column resolution fallback order:
  - `mark`: `quote.mark` → `close` → `quote.lastPrice`
  - `open/high/low/close`: `quote.*Price` → OHLC → `mark`
  - `bid/ask`: `quote.bidPrice`, `quote.askPrice`
  - `volume`: `bar_volume_5m` → `quote.totalVolume` → `volume`
  - HTB: `reference.htbRate`, `reference.htbQuantity`
  - Did **not** override `get_fundamental_history()`.

### 3.2 Simulation Loop Order

For each `t_idx` in `panel.ts` (filtered by `start_day`/`end_day`, optional `rth=True` → `09:30`–`16:00`):
1. **Day-roll**: If `day_str != prev_day`, accrue daily HTB borrow fees (`is_5m=False`) on prior day's `last_ctx`; apply ex-date corporate actions (`corporate.splitRatio` adjusts `shares *= ratio`, `avg_price /= ratio`; `corporate.divAmount` credits/debits `shares * div_amt`).
2. **Lifecycle hooks**: `on_day_open` (`09:30`), `on_bar_5m` (every bar), `on_bar_30m` (`:00`/`:30`), `on_bar_1h` (`:30` except `09:30`), `on_day_close` (`16:00`).
3. **Portfolio & borrow accrual**: Build `PortfolioState`, accrue per-bar HTB borrow fees (`is_5m = panel.times is not None`).
4. **Resting limit order matching**: `_match_limit_orders()` filled pending limits at `limit_price` when crossed (`lim_p >= ask` for buy, `lim_p <= bid` for sell).
5. **Signal & execution (SAME-BAR)**: Called `strategy.predict(ctx, portfolio)` and executed `TargetPosition`s immediately at the **same bar `t_idx`**:
   - Sizing: `SHARES` directly, `WEIGHT` → `w * equity / mark`, `DOLLARS` → `d / mark` (truncated toward zero if `integer_shares_only=True`).
   - Volume participation cap: `|delta| <= floor(vol_5m * max_volume_pct)` (default `2%`).
   - Pricing: buy at `(ask if spread_crossing else mark) * (1 + slippage_bps/10000)`, sell at `(bid if spread_crossing else mark) * (1 - slippage_bps/10000)` (fallback half-spread `5 bps`).
   - Fees: `commission_per_trade + |delta| * commission_per_share`; on sells, SEC Section 31 (`notional * 0.0000278`) + FINRA TAF (`min(|delta| * 0.000166, $8.30)`).
   - Accounting: average-cost basis; single-fill long/short flips allowed; fired `strategy.on_order_fill(FillEvent)`.
6. **Mark-to-market**: Appended `{timestamp, equity, cash, margin_used, leverage}` to `equity_history`.

### 3.3 `TearSheetAnalytics`

Daily-resampled returns (`last` equity per calendar day) → Annualized Volatility ($\sqrt{252}$), Sharpe ($R_f = 4\%$), Sortino (downside semi-deviation below $r_{f,\text{daily}}$), CAGR (calendar days / 365.25), Max Drawdown, MDD Duration, Calmar. Trade metrics computed on closed trades (`SELL` / `BUY_TO_COVER` with `realized_pnl != 0`): win rate, profit factor, avg trade/win/loss, payoff ratio, consecutive win/loss streaks, annualized turnover (`total_traded_volume / (2 * avg_equity) / year_frac`), borrow fees, commissions & regulatory fees, avg/max gross leverage.

### 3.4 Critical v2 Fixes Needed

1. **Same-bar lookahead fills**: Execute signals generated at bar `t` on bar `t+1` (or provide an explicit configurable fill model: next-bar open/VWAP/limit).
2. **Bracket & stop simulation missing**: `_execute_target_positions` only handled `OrderType.LIMIT`. `OrderType.BRACKET` executed immediately as a market fill and silently dropped `stop_loss_price` and `take_profit_price`.
3. **Risk/margin controls unenforced**: `margin_leverage`, `overnight_leverage_cap`, `cash_buffer`, and `CircuitBreakerTier` were never enforced in `_fill_order()`, and `_build_portfolio_state()` left `peak_equity` hardcoded at `2500.0`.
4. **HTB borrow double-accrual on 5m runs**: Charged every 5m bar (`/(288*360)`) **and** again as a full day (`/360`) on every day-roll and end-of-run; `TradeRecord` only logged fees `> $0.001`, silently debiting smaller 5m charges from `cash` without reporting them in `total_borrow_fees`.
5. **`get_history()` strided instead of resampling**: `cadence="30m"` computed `tf_step = max(1, mins // 5)` and strided the array instead of aggregating OHLCV bars (on a `1d` panel, `"30m"` skipped 6 days per step).
6. **Missing `time_str` attribute**: `MeanReversionStrategy` checked `hasattr(ctx, "time_str")` to gate to `:00`/`:30` bars, which was absent on `BacktestDataContext`.
7. **Analytics & reuse bugs**: `max_drawdown_duration_days` counted **bars** instead of days on intraday panels; `calmar_ratio` used `abs(cagr_pct)` (always non-negative); `Backtester.run()` did not reset internal state if invoked twice.

---

## 4. Alpha Strategy Implementations (`strategies/implementations/`)

### 4.1 `MeanReversionStrategy` (`CrossSectionalMR_30m`)

- **Cadence / Type**: `30m`, `MEAN_REVERSION`.
- **Parameters** *(Class default → Paper runner override)*:
  - `lookback_window`: `36` → `20` (30m bars)
  - `rsi_period`: `14`, `atr_period`: `14`
  - `entry_z_score`: `2.0` → `1.5`; `exit_z_score`: `0.5`
  - `rsi_oversold` / `rsi_overbought`: `30.0 / 70.0` → `35.0 / 65.0` (Wilder's smoothed)
  - `max_position_weight`: `0.10` → `0.15`
  - `stop_loss_atr_mult`: `2.0`; `take_profit_atr_mult`: `3.0`
  - `min_price` / `max_price`: `$10–$80` → `$5–$200`
  - `min_adv10`: `1,000,000` → `500,000`
  - `max_spread_bps`: `15.0`; `allow_short`: `True`; `max_htb_rate`: `15.0%`; `min_locate_qty`: `500.0`
- **Signal Logic**: Cross-sectional Z-score of `lookback_window` cumulative return (`(ret - mean) / std`) across qualifying symbols (`>= 2`).
  - **Long**: `Z <= -entry_z` AND `RSI < oversold` → `BRACKET` (`limit=ask`, `SL=price - 2*ATR`, `TP=price + 3*ATR`).
  - **Short**: `Z >= +entry_z` AND `RSI > overbought` AND HTB/locate OK → `BRACKET` (`limit=bid`, `SL=price + 2*ATR`, `TP=price - 3*ATR`).
  - **Exit**: `|Z| <= exit_z` while holding (`|weight| > 0.001`) → `MARKET` to `0.0`.
  - Confidence: `clip(0.60 * c_z + 0.40 * c_rsi, 0.50, 0.99)`.
- **Known Bugs**:
  - `hasattr(ctx, "time_str")` failed on `BacktestDataContext`, causing evaluation on every 5m bar instead of 30m boundaries.
  - `if adv10 < adv_min and adv10 > 0:` silently bypassed liquidity filtering whenever `adv10` was `0`/missing (always true in `BacktestDataContext`).
  - Emitted `OrderType.BRACKET` whose SL/TP legs were ignored by `Backtester`.

### 4.2 `OpeningRangeBreakoutStrategy` (`ORB_RVOL_Intraday`)

- **Cadence / Type**: `5m`, `OPENING_RANGE_BREAKOUT`.
- **Parameters** *(Class default → Paper runner override)*:
  - Opening range: `09:30–10:00 ET`; `no_new_entries_time="15:30"`; `eod_flat_time="15:50"`
  - `rvol_threshold`: `2.0` → `1.2`
  - `atr_period`: `14`; `atr_buffer_mult`: `0.1` → `0.05`
  - `trailing_stop_mult`: `1.5`; `take_profit_mult`: `3.0`
  - `max_position_weight`: `0.10` → `0.15`
  - `min_price` / `max_price`: `$10–$80` → `$5–$200`; `max_spread_pct`: `0.0015` (15 bps); `allow_short`: `True`
- **Signal Logic**: Per-symbol daily state machine (`SCANNING` → `LONG`/`SHORT` → `STOPPED_OUT`/`FLATTENED`). Once `>= 10:00`, computes `ORH`, `ORL`, `open_volume` over `[09:30, 10:00]`, `rvol`, and 14-bar SMA ATR.
  - **Long**: `price > ORH + buf * ATR` AND `rvol >= thr` → `MARKET`, `URGENT`, `confidence = min(1.0, rvol / 4.0)`.
  - **Short**: `price < ORL - buf * ATR` AND `rvol >= thr` AND `htbRate <= 15.0%` → `MARKET`, `URGENT`.
  - **Exits**: Software trailing stop (`1.5 * ATR` from HWM/LWM), fixed TP (`3.0 * ATR`), mandatory `15:50 ET` flatten.
- **Known Bugs**:
  - Pulled only `window=100` 5m bars (~1.3 trading days), so `avg_open_volume_10d` was actually `mean(prior_bar_volumes) * 6` instead of a true 10-day opening-range baseline.
  - Price (`[min, max]`) and spread (`<= 15 bps`) filters executed *before* trailing-stop checks — if a held stock gapped outside the filter, its trailing stop was skipped until `15:50` EOD flatten.
  - Never called `ctx.get_active_universe()` (iterated `self.symbols` only) and never checked locate pool (`htbQuantity`).

### 4.3 `EDGARCatalystDriftStrategy`

- **Cadence / Type**: `1d`, `EDGAR_CATALYST_DRIFT` (1–3 day PEAD swing).
- **Parameters**: Weights `revenue_surprise=0.35`, `op_income_surprise=0.35`, `margin_expansion=0.20`, `cash_flow_quality=0.10`; thresholds `score_long >= 0.30`, `score_short <= -0.30`, `vol_surge >= 1.20`, `price_drift >= 0.5%`; `max_swing_days=3`, `target_position_pct=0.15`, `max_active_positions=5`, `base_capital=$2,500`, `cash_buffer=$100` (`$2,400` max overnight gross); `1.5x ATR` SL / `2.5x ATR` TP; `$10–$80`, `adv_10 >= 1M`, `max_htb_rate=15%`, `min_htb_quantity=500`.
- **Signal Logic**: 4-factor fundamental surprise score squashed via `tanh(2.0 * raw_score) in [-1, 1]`, confirmed by price drift, volume surge, and price vs 20-bar SMA. Emits `PositionUnit.SHARES` with `OrderType.BRACKET`.
- **Known Bugs**:
  - Hardcoded legacy filesystem paths (`universes/todays_filing_symbols.json`, `data/current/current_edgar_data.parquet`).
  - **Synthetic beat bug**: When `ctx.get_fundamental_history()` returned `[]` (the default on `BacktestDataContext`), fabricated 2 prior quarters at `95%/90%` of current revenue and `90%/85%` of current operating income — artificially guaranteeing a positive beat on every filing.
  - **Cadence mismatch**: Called `ctx.get_history(symbol, window=25)` using default `cadence="5m"` instead of `"1d"`, yet treated `closes[-2]` as previous day close and `mean(volumes[-10:])` as `adv_10 >= 1,000,000`.
  - Checked `quote.get("htbQuantity")` while `BacktestDataContext` returned `"reference.htbQuantity"`.

---

## 5. Dynamic Order Chasing & Execution Microstructure (Design vs. Reality — v2 Blueprint)

### 5.1 Intended Architecture (Two Designs)

1. **Architecture Doc Blueprint (`strategies_architecture.md` — IBKR-Style Peg-and-Walk)**:
   - Post `LIMIT` at midpoint $P_{\text{mid}}$, quantized to SEC Rule 612 (`$0.01`).
   - Re-evaluate every 10s via `replace_order()` with urgency convexity $\kappa(\tau) = \tau^\gamma$:
     - `PATIENT`: $T = 120\text{s}, \gamma = 2.0$ (target `1.80 bps` slippage)
     - `NORMAL`: $T = 60\text{s}, \gamma = 1.0$ (target `4.00 bps` slippage)
     - `URGENT`: $T = 30\text{s}, \gamma = 0.5$
   - Iceberg child slicing capped at `2%` of 5m volume with $\pm 10\%$ uniform sizing jitter.
   - Naive market benchmark assumed `18.80 bps` slippage.

2. **Implemented Paper-Runner Algorithm (`gill_01_paper_runner.py` L576–890)**:
   - **Benchmark**: Point-in-time Schwab 5m Parquet quote (`ctx.get_latest_quote(symbol)`), fetched **once** at tick start (`mid = round((bid+ask)/2, 2)`, `spread = max(0.01, round(ask-bid, 4))`).
   - **Initial peg**: `matched_target.limit_price` if `> 0`, else `min(ask, mid)` (BUY) / `max(bid, mid)` (SELL).
   - **Pre-submit cleanup**: Cancel resting open orders for `symbol`, submit `LimitOrderRequest` (`OrderClass.BRACKET` if `matched_target.order_type == BRACKET` with TP/SL, else plain `LIMIT`, `TIF=DAY`).
   - **Chase loop** (`max_chase_steps=4`, `step_delay=1.5s`, 6.0s total):
     - Poll `get_order_by_id(current_order_id)`. Break if `FILLED`.
     - If open/partially filled: steps `0–1` walk `+$0.01` / `-$0.01` toward `ask`/`bid`; steps `2–3` jump directly to `schwab_ask` / `schwab_bid`.
     - Call `replace_order_by_id(...)`.
   - **Final check & market sweep fallback**: Sleep `1.0s` (7.0s total), re-poll. If still unfilled, `cancel_order_by_id`, sleep `0.5s`, submit `MarketOrderRequest(qty=unfilled_qty, TIF=DAY)`, poll up to `6 × 1.0s`.
   - **Telemetry formulas**:
     - BUY: `slippage_bps = (fill - mid) / mid * 10000`, `spread_capture_pct = (ask - fill) / spread * 100`, `price_improvement = (ask - fill) * shares`
     - SELL: `slippage_bps = (mid - fill) / mid * 10000`, `spread_capture_pct = (fill - bid) / spread * 100`, `price_improvement = (fill - bid) * shares`

### 5.2 Empirical Production Audit (`paper_log.log` & `execution_telemetry.csv`, Aug–Dec 2026)

Across **3,945 telemetry rows** and **38,235 log lines**:
- **Order statuses**: `3,830 FILLED`, `96 new`, `13 pending_new`, `2 canceled`, `2 accepted`, `2 pending_cancel` (31 early rows on 2026-08-17 used the `$50.00` fallback quote).
- **Slippage & spread capture (`FILLED`, non-fallback, n=3,828)**:
  - Mean slippage: **`+1.94 bps`** (median `0.0`, p75 `+5.31`, max `+43.13`, std `6.05`); last 5 days (n=62): **`+3.01 bps`**.
  - Mean spread capture: **`-3.63%`** (median `0.0%`, min `-2800%`, max `+2200%`, std `272.1%`); last 5 days: **`-94.5%`**.
  - Mean price improvement: `+$0.016/order` overall (`-$0.022/order` last 5 days).
- **Fill stage**: `2,001` passive/resting limit fills (`step 1: 1,082`, `step 2: 637`, `step 3: 157`, `step 4: 77`, `final check: 48`) vs **`1,841` market sweeps (~47.9%)**.

### 5.3 Six Severe Bugs Exposed in Production

1. **100% Silent Failure of Order Replacement (0 / 4,794 chase steps succeeded!)**:
   - `gill_01_paper_runner.py` called `replace_order_by_id(order_id=..., replace_order_data=replace_req)`.
   - `alpaca-py` `TradingClient.replace_order_by_id` expects **`order_data=`**, not `replace_order_data=`.
   - Every single replace raised `TypeError`, swallowed by `except Exception: logger.debug(...)` while the logger was configured at `INFO`.
   - All **4,794 consecutive chase steps** remained frozen at the initial limit price — dynamic order chasing never modified a single order in production. It functioned purely as a 7-second passive wait before a market sweep.
2. **Partial-Fill `replace_order` Quantity Semantics**:
   - Passing `qty=remaining_chase_qty` on a `PARTIALLY_FILLED` order violates broker APIs (Alpaca requires **total** order `qty > filled_qty`, not remaining qty). Bracket parent legs also cannot be replaced in several states.
3. **Stale Static NBBO Cap**:
   - Quotes came from a 5m Parquet snapshot and were never refreshed during the chase. Clamping to a 15–300s stale `schwab_ask`/`schwab_bid` prevented reaching the live book and produced `-2800%` to `+2200%` spread-capture artifacts on market sweeps.
4. **Market Sweep Exited Early on `PARTIALLY_FILLED` (996 / 1,813 sweeps = 55%)**:
   - Polling loop broke on `m_status in ("FILLED", "PARTIALLY_FILLED") and filled_qty > 0`, recording partial sweeps as complete.
   - `cancel_order_by_id` slept only `0.5s` without confirming `CANCELED`, causing `40310000 insufficient qty available / held_for_orders` rejections.
   - On 6s sweep timeout, code fabricated `mkt_filled_qty = unfilled_qty` and hardcoded `status = "FILLED"`.
   - Mixed limit+market fills recorded only the market leg's price instead of a share-weighted average fill price.
5. **Bracket Misrouting & Destructive Global Cancel (114 / 122 `[ERROR]` logs = 93%)**:
   - `[ERROR]` distribution across `paper_log.log`: `86x` `bracket orders must be entry orders`, `15x` `take_profit.limit_price must be <= base_price - 0.01`, `10x` `take_profit.limit_price must be < stop_loss.stop_price`, `3x` `take_profit.limit_price must be > stop_loss.stop_price`, `4x` `insufficient qty available`, `3x` `order is already in ...`, `1x` `potential wash trade detected`.
   - Cause: Attached `OrderClass.BRACKET` whenever the first target for a symbol had `OrderType.BRACKET`, without checking whether `delta_shares` was a net-new entry matching TP/SL polarity.
   - Compounded by `cancel_orders()` at the start of every 5m tick **destroying all resting OCO TP/SL child legs** from prior bracket entries within ≤5 minutes.
6. **Telemetry Recording Corruption**:
   - `_record_execution_telemetry` unconditionally overwrote `fill_status = "PENDING_FILL"`, ignoring the passed status.
   - Passed `limit_price=fill_report["fill_price"]`, overwriting the initial pegged limit price in `execution_telemetry.csv`.

### 5.4 How to Make Dynamic Order Chasing Work in v2

1. **Refresh live NBBO every chase step** via broker WebSocket (`LEVELONE_EQUITIES` / Alpaca IEX/SIP stream) or direct REST quote call — never benchmark or clamp against a 5m Parquet snapshot.
2. **Verify SDK signatures with unit tests** that exercise actual replace, partial fill, cancel-wait, and sweep code paths — never mock only instant step-1 fills.
3. **Never swallow execution exceptions at `DEBUG`**: log replace/cancel errors at `WARNING`/`ERROR` and track explicit `replace_attempts`, `replace_successes`, `replace_failures` counters in telemetry.
4. **Respect replace semantics**: pass total `qty` (never `remaining_qty`) when replacing partially filled orders, and fall back cleanly to confirmed `cancel → wait for terminal CANCELED/FILLED → submit residual`.
5. **Poll strictly to terminal states** (`FILLED`, `CANCELED`, `EXPIRED`, `REJECTED`), never breaking on `PARTIALLY_FILLED`. Compute true share-weighted average fill price across all child/partial legs.
6. **Log real execution telemetry**: `initial_limit_price`, `final_limit_price`, `chase_steps_taken`, `execution_method` (`PASSIVE_LIMIT` / `CHASE_REPLACE` / `MARKET_SWEEP`), `live_bid_at_submit`, `live_ask_at_submit`, `live_mid_at_submit`, and `fill_timestamp`.
7. **Separate working entry orders from protective exit legs**: never call global `cancel_orders()` on every tick. Only attach `BRACKET` on confirmed flat-to-open net entries where `TP`/`SL` polarity matches entry side and live reference price.

---

## 6. Schwab Live Execution, Capital Guardrails & API Quirks

### 6.1 Capital & Regulatory Framework (From `strategies_architecture.md`)

- `$10,000` Schwab margin account (PDT restriction noted as removed); **`$2,500` dedicated algorithmic base capital**, `$5,000` intraday BP (`2.0x`), `$2,500` overnight cap (`1.0x`), `$100` (`4%`) liquid safety cash buffer.
- **Price bracket `$10–$80` rationale**: `>= $10` keeps `$0.01` tick spread `<= 10 bps`; `<= $80` keeps whole-share discretization error `<= 16%` of a `$500` slot.
- **Margin & Shorting**: Reg-T `50%` initial, `25%` long maintenance, `30%` short maintenance; SEC Reg-SHO Rule 203(b)(1) enforced via `htbQuantity >= 500` and `htbRate <= 15%` (buy-to-cover exempt); actual/360 borrow accrual.
- **Multi-Tier Circuit Breakers** (vs `$2,500` base / HWM):
  - Daily: `TIER_0` (`> -1.5%`), `TIER_1` (`-1.5%` to `-3.0%`: `0.5x` size, `conf >= 0.75`, recover `> -1.0%`), `TIER_2` (`-3.0%` to `-5.0%`: cancel entries, exits only), `TIER_3` (`<= -5.0%`: P0 liquidation + halt + Ntfy alert).
  - Multi-day HWM: `-6%` (`1.5x` lev, `0.75x` size), `-10%` (`1.0x` cash-only, `0.50x` size), `-15%` (shutdown).
- **EOD Sequence (`15:50 ET`, or `close - 10m` on half-days)**: cancel working pegs → flatten intraday scalps → flatten HTB shorts (`> 5%`) → trim swing exposure `<= $2,500`.

### 6.2 Charles Schwab Trader API (`schwabdev 3.0.5`) Quirks

- Account hash auto-resolved via `GET /trader/v1/accounts/accountNumbers` (`client.linked_accounts()`).
- **No single-leg zero-crossing reversals**: Schwab rejects Long → Short or Short → Long in one order; requires atomic 2-step flatten + open (`SELL` → `SELL_SHORT`, `BUY_TO_COVER` → `BUY`).
- **Bracket JSON schema**: Nested `TRIGGERED` parent (`LIMIT`/`MARKET`) + child `OCO` (`LIMIT` take-profit + `STOP` stop-loss), prices rounded to `$0.01`.
- **HTTP 201 `Location` header parsing**: `POST /orders` and `PUT /orders/{orderId}` return empty bodies; parse `orderId` from the `Location` header URL.
- **WebSockets**: `schwabdev.Stream` subscribing to `ACCT_ACTIVITY` (`keys="Account Activity", fields="0,1,2,3"`) and `LEVELONE_EQUITIES`.
- **Rate Limits & Budgets**:
  - `DualTokenBucket`: Market data `120 req/min` (500 symbols/call), Trading orders `60 req/min`.
  - `DailyBudgetTracker`: `4,000` calls/day (`3,800` regular + `200` P0 Emergency Reserve).
  - `PriorityOrderDispatcher`: `P0_EMERGENCY` > `P1_PEG_CHASE` > `P2_NEW_ENTRY` > `P3_PASSIVE_REBALANCE`.
- **Symbol normalization**: `BRK.B` ↔ Alpaca `BRK/B` ↔ EDGAR `BRK-B`. Alpaca extended hours allows `LIMIT` + `DAY` only.

### 6.3 Status of Removed `ExecutionBridge.py` & `LiveExecutionLoop.py`

| Capability | `ExecutionBridge.py` (Schwab / Local) | `LiveExecutionLoop.py` (Coordinator) |
| :--- | :--- | :--- |
| Active in production? | No (unit tests only) | No (unit tests only) |
| Portfolio hydration | Local works; **Live Schwab returned hardcoded `$2,500` stub** | Delegated to `SchwabLiveEngine` |
| Quote source | `DataContext` or `$50` fallback | **Hardcoded `$50.00` stub for 200 symbols** |
| Order generation | Bracket OCO + 2-step reversals (float qty; reversal dropped limit price) | **Double-subtraction delta bug** (passed delta into `TargetPosition(SHARES)`, which subtracted `curr_shares` again); forced `MARKET` |
| Fill confirmation | **Synthetic `FillEvent`** (ignored Schwab response) | Not implemented |
| Circuit breakers | N/A | `TIER_1` no-op; `TIER_2` blocked exits too; `peak_equity` never updated |
| Dropped-symbol exits | N/A | Never closed positions omitted from current tick's targets |

---

## 7. Multi-Strategy Netting & Virtual Sub-Portfolio Ledger (`StrategyLedger.py`)

### 7.1 Design & Persistence Schemas

Shared a single Alpaca paper account (`$2,500` total → `$1,250` each for `CrossSectionalMR_30m` and `ORB_RVOL_Intraday`):
- **`data/paper/strategy_attribution.json`**: Dict keyed by strategy name with `base_capital`, `cash`, `total_equity`, `realized_pnl`, `unrealized_pnl`, `return_pct`, `gross_market_value`, `total_trades`, `win_rate_pct`, `profit_factor`, `open_positions`, `recent_trades` (last 15).
- **`data/paper/strategy_trades.csv`**: `timestamp, strategy, symbol, side, shares, entry_price, exit_price, realized_pnl, pnl_pct` (rewritten in full on every close).
- Design invariants (from `strategies_architecture.md`): linear netting $S_{\text{net}, i} = \sum S_{k, i}$ with internal midpoint crossing, $\sum S_{k, i} = S_{\text{phys}, i}$, asymmetric HTB borrow fee allocation to virtual shorts only, micro-trade suppression (`< 1 sh` or `< $50`, except full exits).

### 7.2 Observed Corrupted State (2026-12-22) & 7 Root-Cause Bugs

Final state before removal:
- `CrossSectionalMR_30m`: `cash = -$50,230.49`, `realized_pnl = -$737.45`, `total_equity = $512.55`, `428` trades, `win_rate = 31.8%`, `PF = 0.26`.
- `ORB_RVOL_Intraday`: `cash = +$7,102.81`, `realized_pnl = -$116.73`, `total_equity = $1,133.27`, `55` trades, `win_rate = 45.5%`, `PF = 0.59`.

Root causes:
1. **SHORT sign-flip infinite phantom-trade loop**: `adjust_target()` stored signed `shares` (`-4` for SHORT), while `reconcile_with_broker()` overwrote `shares = abs(int(qty_val))` (**always `+4`**). Every 5m tick saw `+4 → -4` as a close/flip, booking a phantom trade, debiting `cash`, and flipping back. On 2026-12-21 a single 4-share `RBLX` short booked **18+ phantom closes** from `14:20` to `15:45`.
2. **Broken cash accounting**: `cash` was only adjusted on closes, never debited/credited on opens or adds; entry price was never weighted-averaged on scale-ins/flips.
3. **2x sizing mismatch**: Runner sized `WEIGHT` against `$2,500`, while `StrategyLedger` sized `WEIGHT` against `$1,250`.
4. **Multi-strategy conflicts**: Same-symbol holdings double-counted broker shares across both strategies; opposite-side holdings netting to 0 on Alpaca closed both virtual positions; unmapped fallback `"F" in sym` mistakenly matched `SOFI` and `PFE`.
5. **Cross-process race**: Flask's 5s `/api/paper/stats` poll ran `reconcile_with_broker()` and rewrote JSON/CSV without locks concurrently with `gills_quant_master.service`.
6. **15-trade truncation on reload**: `to_dict()` saved `closed_trades[-15:]`, and `load_state()` restored `closed_trades` from that slice, corrupting `total_trades`, `win_rate_pct`, and `profit_factor` on every restart/reload.
7. **Missing lifecycle hooks**: `record_tick()` ignored symbols dropped from targets; `run_eod_flatten()` did not reconcile the ledger; `reset_account()` did not reset ledger files or `_active_strategy_targets`.

**v2 Requirement**: Single-writer SQLite (WAL mode) or append-only Parquet/JSONL event ledger owned exclusively by the execution daemon; attribute actual confirmed *fills* using signed share quantities consistently; keep all UI endpoints strictly read-only.

---

## 8. Paper Runner & Control Portal Dashboard

- **Active Universe (`gill_01_paper_runner.py`, 12 fixed symbols)**: `SOFI, PLTR, F, SNAP, PFE, BAC, INTC, RBLX, CSCO, NVDA, AAPL, AMD`.
- **Scheduling**: `scripts/gill_01_master.py` called `run_bg("paper_tick", run_paper_tick, date_str, time_str)` when `is_nyse_rth(dt_et)`. EOD flatten triggered at `get_nyse_close_time(date_str) - 10 minutes` (`15:50` normal, `12:50` half-days).
- **Dashboard endpoints removed**: `GET /api/paper/stats`, `POST /api/paper/reset`, `POST /api/paper/trigger-tick` (`GET /paper` now redirects `302` → `/trade`).
- **UI/API design**: 5s polling banner (connection dot, account ID, base cap, intraday cap, display-only circuit breaker), 3 KPI cards (Virtual Equity, Gross Exposure/Leverage, NBBO Spread Capture), per-strategy cards (hardcoded metadata in `lib_paper.py`), aggregate open positions table, last 30 telemetry rows, last 40 lines of `logs/paper_log.log`, manual tick & reset buttons.
- **Dashboard pitfalls to avoid in v2**:
  - `GET` endpoint mutated disk state every 5s via `reconcile_with_broker()`.
  - Each 5s poll created a fresh `TradingClient`, made 2 REST calls, read all 3,945 CSV rows, and called `readlines()` on the entire 5.6 MB log file per open browser tab.
  - `triggerManualTick()` threw JS `TypeError` during EOD flatten (`data.portfolio_value.toFixed(2)` missing).
  - Strategy metadata was hardcoded in `lib_paper.py` rather than introspected from the runner.

---

## 9. Removed Tests & Research Notebooks

- **Unit test gaps**:
  - `StrategyLedger.py` had **0 unit tests**.
  - `EDGARCatalystDriftStrategy` was imported in `test_strategies.py` with **0 tests**.
  - `test_strategies.py` did not assert Mean Reversion actually emitted a buy signal, nor test ORB entries/trailing stops, nor test `Backtester` corporate actions, limits, shorting, HTB borrow, or `UniverseMask`.
  - `test_paper_runner.py` mocked only instant step-1 fills (never testing chase loop, `replace_order_by_id`, partial fills, sweeps, brackets, or telemetry) and hit the **live** Alpaca API & real `data/paper/` files during Flask route tests.
  - `test_LiveExecutionLoop.py` asserted `orders_placed >= 0`, missing the double-subtraction bug.
- **Removed research notebooks**:
  - `tests/Strat_Testing.ipynb`: Legacy `DataWindow` (`close <= $100`) industry momentum ranking and short friction analysis (bid/ask spread + HTB borrow).
  - `tests/Strat_Test_Barra.ipynb`: Legacy `DataWindow` 20-day 5m Barra multi-factor decomposition (`SPY, IWM, QQQ, XLF, XLE`), vectorized discrete Ornstein-Uhlenbeck AR(1) half-life estimation (`0.5h–16h`), and small-account 5m rolling simulation.
  - `docs/Backtest_Walkthrough.ipynb` & `strategies/Backtest_Walkthrough.ipynb`: Walkthroughs showing `Panel` + `UniverseMask` + `MeanReversionStrategy`/`OpeningRangeBreakoutStrategy` backtest pipelines and equity/drawdown/leverage plotting.
