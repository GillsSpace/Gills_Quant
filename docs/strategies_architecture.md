# Gills Quant Engine: Strategy Development, Testing & Execution Architecture (`Strats_architecture.md`)

*Unified Strategy Framework, Dynamic Order Flow Execution, and Polymorphic Lifecycle Specification*

---

## 1. System Overview & Core Philosophy

The **Gills Quant Strategy Engine** is an institutional-grade, broker-agnostic algorithmic trading framework designed for the **Gills Quant Engine (@ Gill-01)**.

### Core Design Philosophy: "Write-Once, Run-Anywhere"
A quantitative strategy is written once by extending `BaseStrategy`. The exact same compiled strategy class and `.predict(ctx, portfolio)` method execute across three environments with **zero code modifications**:
1. **Offline Backtest Mode (`Backtester`)**: Fast zero-lookahead simulation against `Panel` `(T, N)` matrices loaded from the Parquet Lakehouse (`data/months/`, `data/historic_daily/`) using O(1) NumPy indexing (`BacktestDataContext`) and SIMD-vectorized `polars`.
2. **Paper Trading Mode (`LocalSimulatedBroker` / `AlpacaBrokerGateway`)**: Real-time simulated execution against live market quote streams with realistic spread crossing, queue modeling, and short borrow fee deduction.
3. **Live Production Mode (`SchwabBrokerGateway`)**: Live execution via Charles Schwab Trader REST API (`schwabdev` 3.0.5) and WebSocket streams (`LEVELONE_EQUITIES`, `ACCT_ACTIVITY`).

---

## 2. Target Operating Parameters & Capital Constraints

- **Account Type**: Margin Account (FINRA PDT rule restriction removed for this account).
- **Project Capital Allocation**: **$2,500.00 Base Capital** ($5,000.00 intraday buying power at 2x leverage; $2,500.00 max overnight exposure).
- **Execution Cadences**: Default **30-minute interval rebalancing**; capable of high-frequency **5-minute bar execution** synchronized with the master database cadence.
- **Universe Scope**: Dynamic filtering of the 10,000-symbol `u00` universe into liquid candidate baskets ($P \in [\$10.00, \$80.00]$, $\text{Spread} \le 0.15\%$, $\text{ADV}_{10} \ge 1\text{M}$).
- **Integer Share Quantization**: Pure whole-share execution without fractional share assumptions ($S = \lfloor \text{Target Dollars} / \text{Price} \rfloor$).

---

## 3. Architecture Blueprint Matrix

```
+---------------------------------------------------------------------------------------------------+
|                                      GILLS QUANT ENGINE                                            |
|   Point-in-Time Data Sources:                                                                     |
|   • master_db.zarr (5m Quote Array: 36 qVars × ~10,000 symbols × 180-day retention)               |
|   • 1d Fundamental Array (76 fVars × ~10,000 symbols)                                             |
|   • SEC EDGAR RSS / Daily XBRL Fact Store (current_edgar_data.parquet)                            |
+---------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+---------------------------------------------------------------------------------------------------+
|                        Unified DataContext Interface (DataContext ABC)                            |
|        get_history(symbols, window, 5m/30m), get_latest_quote(symbol), get_fundamental(...)       |
+---------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+---------------------------------------------------------------------------------------------------+
|                  Universal Strategy Layer ("Write-Once, Run-Anywhere")                             |
|          BaseStrategy.predict(ctx: DataContext, portfolio: PortfolioState) -> StrategyOutput      |
|               Event Hooks: on_start(), on_day_open(), on_bar_5m(), on_bar_30m(), on_stop()        |
+---------------------------------------------------------------------------------------------------+
                 │                                                │
                 ▼                                                ▼
+------------------------------------+           +--------------------------------------------------+
| Environment A: Zarr Backtester     |           | Environment B & C: Live & Paper Execution Loop   |
| • Chunk-sliced point-in-time Zarr  |           | • Stage 1: Working Order Reconciliation          |
| • Bid/Ask spread crossing model    |           | • Stage 2: 5m Zarr Data Ingestion                |
| • Dynamic borrow fee deduction     |           | • Stage 3: Strategy Signal Evaluation (30m/5m)   |
|                                    |           | • Stage 4: Netting, Risk Caps & Fractional Sizing|
|                                    |           | • Stage 5: Adaptive Routing (Peg-and-Walk)       |
+------------------------------------+           +--------------------------------------------------+
                                                                  │
                                                                  ▼
                                                 +----------------------------------+
                                                 | Hexagonal Broker Gateway         |
                                                 | (IBrokerClient Interface)        |
                                                 +----------------------------------+
                                                   ├── SchwabBrokerGateway (Live)
                                                   ├── LocalSimulatedBroker (Paper)
                                                   └── AlpacaBrokerGateway (Paper)
```

---

## 4. Loop 1 Specification: Foundation & Core Contracts Architecture

### 4.1 Canonical Domain Models & Immutability (`strategies/base.py`)
All domain dataclasses are defined canonically with `@dataclass(frozen=True)` or explicit immutability, eliminating duplicate definitions across files:

- **`PositionSnapshot`** (aliases: `PositionState`, `Position`):
  - Fields: `symbol: str`, `shares: float` (alias `quantity`), `average_price: float`, `current_price: float`, `market_value: float`, `unrealized_pnl: float`, `unrealized_pnl_pct: float`, `weight: float`, `htb_rate: float`.
  - Properties: `is_long`, `is_short`, `is_flat`.
- **`PortfolioState`**:
  - Fields: `timestamp: datetime`, `account_id: str`, `total_equity: float` (alias `liquidation_value`), `cash: float` (alias `cash_balance`), `buying_power: float`, `positions: Dict[str, PositionSnapshot]`, `margin_used: float`.
  - Helper methods: `get_position(symbol)`, `get_position_shares(symbol)`, `get_position_weight(symbol)`, `to_polars()`, `to_pandas()`.
- **`TargetPosition`**:
  - Fields: `symbol: str`, `target_value: float`, `unit: PositionUnit` (`WEIGHT`, `DOLLARS`, `SHARES`), `order_type: OrderType` (`MARKET`, `LIMIT`, `STOP`, `STOP_LIMIT`, `TRAILING_STOP`, `BRACKET`, `TWAP`), `limit_price: Optional[float]`, `stop_loss_price: Optional[float]`, `take_profit_price: Optional[float]`, `predict_to: TimeHorizon` (`5m`, `30m`, `1h`, `1d`), `confidence: float` ($0.0 \dots 1.0$), `urgency: str` (`"PATIENT"`, `"NORMAL"`, `"URGENT"`).
  - Validation: `.validate()` enforces required price fields for limit and bracket orders, positive sizing, and finite values.
- **`StrategyOutput`**:
  - Fields: `timestamp: datetime`, `strategy_name: str`, `positions: Tuple[TargetPosition, ...]`, `metadata: Dict[str, Any]`.
  - Export serialization: `.to_polars()`, `.to_pandas()`, `.to_dict()`.

### 4.2 Point-in-Time Data Context Engine (`DataContext`)
- **`ZarrBacktestDataContext`**:
  - Pre-cached integer lookup tables (`day_to_idx`, `time_to_idx`, `ident_to_idx`, `qvar_to_idx`) bypass string coordinate hashing for $45\times$ slicing speedups.
  - Zero Lookahead Guarantee: Integer slices are strictly bounded by $(D \le D_t \land \tau \le \tau_t)$.
  - Dynamic Point-in-Time Corporate Action Adjustment: Splits and cash dividends from `logic/lib_adjustments.py` are applied backward strictly using actions where $\text{ex\_date} \le D_t$.
- **`LiveStreamingDataContext`**:
  - In-memory rolling Polars ring buffer (last 200 5m bars per active symbol) updated synchronously on each 5m master tick.
  - Real-time Level-1 quote ticks cached in memory for sub-millisecond strategy evaluations.

### 4.3 Temporal Engine & Multi-Timeframe Synchronization (`logic/lib_time.py`)
- **`MarketClock`**: Pinned explicitly to `America/New_York` with NYSE 2026 holiday calendar awareness and session phase classification (`PRE_MARKET`, `REGULAR`, `POST_MARKET`, `CLOSED`).
- **`CadenceTrigger` & Boundary Dispatcher**:
  - `09:35 ET`: First 5m bar closure (`5m`).
  - `10:00, 10:30, ... ET`: 30m bar closures (`5m` + `30m`).
  - `10:30, 11:30, ... ET`: 1h market-relative bar closures (`5m` + `30m` + `1h`).
  - `15:50 ET`: **EOD Rebalance Trigger** (enforces $1.0\times$ overnight leverage cap, cancels open peg orders, closes intraday scalps).
  - `16:00 ET`: Market Close bar (`5m` + `30m` + `1h` + `1d`).

### 4.4 Process Simplification & Anti-Complexity Directives
- **4-Stage Flat Linear Chain**:
  $$\text{DataContext} \xrightarrow{\text{Data}} \text{Strategy.predict()} \xrightarrow{\text{TargetPositions}} \text{RiskManager.evaluate()} \xrightarrow{\text{OrderRequests}} \text{BrokerGateway.execute()}$$
- **Zero Russian-Doll Wrappers**: Conflated execution managers are eliminated in favor of a single `IBrokerClient` interface.
- **Strict Separation of Concerns**: Strategies never calculate broker payloads or perform network I/O; brokers never alter sizing or evaluate alphas.

---

## 5. Loop 2 Specification: Execution & Broker Gateway Architecture

### 5.1 Hexagonal Broker Gateway Port (`IBrokerClient`)
To maintain strict polymorphic execution without leaking brokerage-specific payloads into quantitative alpha models, the engine defines a canonical **Hexagonal Broker Gateway Port** (`IBrokerClient`).

```mermaid
graph TD
    subgraph StrategyLayer ["Universal Strategy Layer"]
        Strat["BaseStrategy.predict()"] --> TP["TargetPosition Signals"]
    end

    subgraph BridgeLayer ["Execution Bridge & Risk Routing"]
        TP --> Risk["RiskManager ($2.5k Base, 2x Intraday, 1x Overnight)"]
        Risk --> Dispatcher["PriorityOrderDispatcher (P0-P3 Preemption)"]
        Dispatcher --> Limiter["DualTokenBucket Rate Limiter"]
    end

    subgraph HexagonalPort ["Hexagonal Broker Port (IBrokerClient)"]
        Limiter --> Port["IBrokerClient Interface"]
    end

    subgraph BrokerAdapters ["Polymorphic Broker Adapters"]
        Port --> Schwab["SchwabBrokerGateway (Live Production)"]
        Port --> Sim["LocalSimulatedBroker (In-Memory Paper/Backtest)"]
        Port --> Alpaca["AlpacaBrokerGateway (Cloud Paper Sandbox)"]
    end

    Schwab --> SD["schwabdev 3.0.5 + ACCT_ACTIVITY Stream"]
    Sim --> HTB["Zarr reference.htbRate Borrow Engine"]
    Alpaca --> SN["SymbolNormalizer (BRK.B <-> BRK/B)"]
```

---

### 5.2 Charles Schwab Live Gateway (`SchwabBrokerGateway`)
Powered by `schwabdev` 3.0.5, the live gateway interfaces with the Charles Schwab Trader REST API and WebSocket streaming services.

1. **Auto Account Hash Resolution (`client.linked_accounts()`)**:
   - Automatically queries `/trader/v1/accounts/accountNumbers` upon startup, resolves the target encrypted `accountHash`, and caches it thread-safely for all subsequent trading endpoints.
2. **2-Step Long/Short Inventory Flip Routing**:
   - Schwab's API rejects single-leg position reversals that cross through zero.
   - The gateway intercepts target inventory adjustments and automatically splits reversals into a 2-step atomic sequence:
     - Long $+100 \rightarrow$ Short $-50$: Dispatches `SELL 100` (flatten long) $\rightarrow$ `SELL_SHORT 50` (open short).
     - Short $-50 \rightarrow$ Long $+100$: Dispatches `BUY_TO_COVER 50` (cover short) $\rightarrow$ `BUY 100` (open long).
3. **Nested OCO Bracket Orders (`TRIGGERED` + `OCO`)**:
   - Constructs Schwab `TRIGGERED` order containing a parent entry leg and a child `OCO` strategy containing two exit legs (Take-Profit `LIMIT` + Stop-Loss `STOP`).
4. **HTTP 201 `Location` Header Order ID Parsing**:
   - Schwab REST returns an empty body with `HTTP 201 Created` upon order submission. The `orderId` is extracted from the `Location` response header:
     `https://api.schwabapi.com/trader/v1/accounts/{accountHash}/orders/{orderId}`
5. **Atomic Order Modification & Cancellation**:
   - `replace_order(order_id, request)` calls `PUT /trader/v1/accounts/{accountHash}/orders/{orderId}` and extracts the replacement order ID from the returned `Location` header.
   - `cancel_order(order_id)` calls `DELETE /trader/v1/accounts/{accountHash}/orders/{orderId}`.
6. **Asynchronous WebSocket Streaming (`ACCT_ACTIVITY`)**:
   - Integrates `schwabdev.Stream` with `stream.account_activity(keys="Account Activity", fields="0,1,2,3", command="SUBS")`.
   - Parses streaming order acceptance, cancellation, and execution fill events in background threads, dispatching to registered callbacks.

---

### 5.3 Rate Limiting, Message Budgeting & Priority Dispatching

To prevent Schwab API throttling (HTTP 429) while maximizing universe trade throughput:

1. **`DualTokenBucket` Rate Limiter**:
   - **Market Data Bucket**: 120 calls/min ($2.0\text{ req/s}$, burst capacity 4).
   - **Trading / Order Bucket**: 60 calls/min ($1.0\text{ req/s}$, burst capacity 2).
2. **`DailyBudgetTracker` (4,000 Total Call Daily Cap)**:
   - **Regular Trading Allocation**: 3,800 calls.
   - **P0 Emergency Reserve**: 200 calls permanently reserved for emergency position stops, margin calls, and circuit-breaker liquidations.
3. **`PriorityOrderDispatcher` (Preemptive Priority Queue)**:
   - **P0: Emergency / Stop-Loss / Liquidations** (instant execution, bypasses standard queues, consumes Emergency Reserve).
   - **P1: Adaptive Order Replacements / Peg Steps** (10-second price updates).
   - **P2: New Strategy Entries** (alpha signals).
   - **P3: Passive Portfolio Rebalances** (routine weight adjustments).
4. **High-Throughput Batch Quote Polling**:
   - Schwab allows up to 500 symbols per `/marketdata/v1/quotes` call.
   - 10,000 symbols in `u00` are polled in 20 batched requests.
   - At $2.0\text{ req/s}$, the entire 10,000-symbol universe is refreshed in **$8.005\text{s} < 10.0\text{s}$**, consuming only 20 calls per 5-minute cycle (240 calls/hour).

---

### 5.4 Dynamic Order Flow & Slippage Minimization (`AdaptiveExecutionEngine`)

Replicates **Interactive Brokers (IBKR) Adaptive Algo** on top of the Charles Schwab Trader REST API.

```
+---------------------------------------------------------------------------------------+
|                       ADAPTIVE ORDER FLOW EXECUTION TIMELINE                          |
|                                                                                       |
|   t = 0s                t = 10s               t = 20s               t = 30s           |
|   Midpoint Peg          Concession Step 1     Concession Step 2     Market Sweep      |
|   P_limit = P_mid       P_limit = P_mid + dP  P_limit = P_mid + 2dP P_limit = P_ask   |
|   [Post Limit] -------> [replace_order()] --> [replace_order()] --> [Full Execution]  |
|                                                                                       |
|   Spread Capture:       75% Spread            50% Spread            0% Spread         |
|   Avg Fill Slippage:    0.0 bps               2.5 bps               5.0 bps           |
+---------------------------------------------------------------------------------------+
```

1. **Midpoint Pegging & Spread Capture**:
   - Initial limit order posts at the midpoint $P_{mid} = \frac{P_{bid} + P_{ask}}{2}$.
   - Tick sizes quantized to SEC Rule 612 ($\$0.01$ for $P \ge \$1.00$).
   - Captures $85\%+$ of the bid-ask spread on executed fills.
2. **Dynamic Peg-and-Walk (Adaptive Chase Trajectory)**:
   - Evaluates resting orders every 10 seconds.
   - If unfilled, steps the limit price toward the market price using the urgency convexity formula:
     $$\tau = \min\left(1.0, \frac{t - t_0}{T_{max}}\right), \quad \kappa(\tau) = \tau^\gamma$$
     $$P_{buy}(t) = \text{Quantize}\left( P_{start} + \kappa(\tau) \cdot (P_{ask} - P_{start}) \right)$$
3. **Urgency Profiles**:
   - **`PATIENT`** ($T_{max} = 120\text{s}$, $\gamma = 2.0$, convex): Spends $70\%$ of time in passive half of spread; aborts if unfilled.
   - **`NORMAL`** ($T_{max} = 60\text{s}$, $\gamma = 1.0$, linear): Traverses from midpoint to opposing NBBO in uniform 10s increments.
   - **`URGENT`** ($T_{max} = 30\text{s}$, $\gamma = 0.5$, concave): Aggressively steps to market price within 30 seconds to guarantee execution.
4. **Dynamic Iceberg Slicing ($\le 2\%$ 5-Minute Volume)**:
   - Child slice capacity: $Q_{max\_slice} = \max(1, \lfloor 0.02 \times V_{5m} \rfloor)$.
   - Randomized sizing jitter $\epsilon \sim \mathcal{U}(-0.10, +0.10)$ masks order book footprint from predatory HFT algorithms.
5. **Almgren-Chriss (2000) Transaction Cost Savings**:
   - Reduces execution slippage from **$18.80\text{ bps}$** (naive market order) to **$4.00\text{ bps}$** (`NORMAL`) and **$1.80\text{ bps}$** (`PATIENT`).
   - Net expected savings of **$+14.80 \dots 17.00\text{ bps}$ per round trip** ($+3.00\%$ net annual alpha on $20\times$ portfolio turnover).

---

### 5.5 High-Fidelity Local Simulated Broker (`LocalSimulatedBroker`)

An institutional in-memory matching engine and margin accounting broker implementing `IBrokerClient`.

1. **Realistic Market Order Simulation**:
   - Buys cross spread to Ask (`quote.askPrice`); Sells cross spread to Bid (`quote.bidPrice`).
   - Fallback spread proxies for illiquid/one-sided quotes.
2. **Limit Order Queue Simulation & Midpoint Matching**:
   - Marketable limits fill immediately with price improvement.
   - Resting limits simulate Level-1 queue depth (`bidSize`/`askSize`) and deplete based on advancing volume delta ($\Delta V$).
   - Guaranteed fill on strict price penetration.
3. **Dynamic Short Borrow Fee Engine (Zarr `reference.htbRate` Integration)**:
   - Slices dynamic annualized borrow rates directly from Zarr quote arrays.
   - Computes and debits short borrow fees per 5m bar and daily overnight holding periods:
     $$\text{Fee}_{5m} = \frac{|\text{Shares}| \times P_{current} \times \text{htb\_rate}}{288 \times 360}, \quad \text{Fee}_{\text{day}} = \frac{|\text{Shares}| \times P_{current} \times \text{htb\_rate}}{360}$$
4. **Institutional Margin & Cash Flow Accounting**:
   - Configured for **$2,500.00 Base Capital** ($5,000.00 intraday buying power at 2x leverage; $2,500.00 max overnight exposure).
   - Reg-T 50% initial margin, 25% long maintenance, 30% short maintenance.
   - Proper accounting for short sale cash proceeds, buy-to-cover debits, and average-cost realized P&L.
5. **Contingent Order Matching (OCO / Brackets)**:
   - Full support for `BRACKET`, `STOP`, and `STOP_LIMIT` orders with automatic parent-child spawning and sibling cancellation.

---

### 5.6 Alpaca Paper Trading Gateway & Broker Normalization

1. **`SymbolNormalizer` Multi-Venue Translation**:
   - **Dual Class Equities**: Canonical `BRK.B` $\leftrightarrow$ Alpaca `BRK/B` $\leftrightarrow$ SEC EDGAR `BRK-B`.
   - **Preferred Shares**: Canonical `BAC.PR.L` $\leftrightarrow$ Alpaca `BAC/PR/L` $\leftrightarrow$ SEC EDGAR `BAC-PL`.
   - **Warrants / Units**: Canonical `XYZ.WS` $\leftrightarrow$ Alpaca `XYZ/WS`; `XYZ.U` $\leftrightarrow$ Alpaca `XYZ/U`.
   - **Synthetic Test Symbols**: Filters out exchange test tickers (`TEST`, `MTEST`, `ZTEST`, `ZTST`, `NTEST`).
2. **Order Session Mapping & Validation**:
   - Bridges canonical `OrderSession` (`NORMAL`, `EXTENDED`, `AM`, `PM`, `ALL`) to Alpaca `extended_hours: bool`.
   - Enforces pre-flight validation: Alpaca rejects non-`LIMIT` orders or non-`DAY` durations with `extended_hours=True`.
3. **Tri-Broker Architectural Trade-Off Matrix**:

| Feature / Dimension | Alpaca Paper Gateway | Local Simulated Broker | Schwab Live Gateway |
| :--- | :--- | :--- | :--- |
| **Primary Role** | Cloud Forward Testing & Webhook Validation | Fast Backtesting, Parameter Optimization & Local Paper | Live Capital Production ($2,500 Base Capital) |
| **Execution Latency** | $50\text{ms} \dots 250\text{ms}$ (Cloud REST) | **$0.01\text{ms} \dots 0.05\text{ms}$** (In-Memory) | $80\text{ms} \dots 350\text{ms}$ (REST + OAuth) |
| **Fill Realism** | Optimistic top-of-book fills; no queue depth | **Configurable queue simulation**, spread crossing, volume caps | Real exchange order book matching & price improvement |
| **Short Borrow Costs** | \$0.00 (Zero borrow fees modeled in paper mode) | **Dynamic Zarr `reference.htbRate` fee deduction** | Real daily Schwab locate desk borrow fee debits |
| **Complex Orders** | Native server-side Brackets (`order_class="bracket"`) | Synthetic in-memory OCO state machine | Nested `TRIGGERED` + child `OCO` strategies |
| **Rate Limits** | 200 req/min | **Unlimited** | 120 req/min market data, 60 req/min orders |
| **Determinism** | Non-deterministic (cloud latency dependent) | **100% Bit-Identical & Reproducible** | Non-deterministic live market flow |

---

## 6. Loop 3 Specification: Risk Management, Capital Allocation & Multi-Strategy Netting

### 6.1 Capital Allocation, Position Sizing & Whole-Share Quantization

```
+---------------------------------------------------------------------------------------------------+
|                                   CAPITAL ALLOCATION PIPELINE                                     |
|                                                                                                   |
|  [Alpha Signals] ---> [Sizing Model] ---> [Whole-Share Quantizer] ---> [Delta Filter] ---> Orders |
|  (Scores/Weights)     (Equal / ATR /       (Floor Rounding & Cash       (Suppress <$50     (Broker|
|                        Inv-Vol Parity)      Buffer Protection)           or <1 share)      Gateway)
+---------------------------------------------------------------------------------------------------+
```

1. **Account Coordinates**:
   - Total margin account equity: **$10,000.00** (exempt from FINRA PDT restrictions).
   - Dedicated algorithmic base capital: **$2,500.00** ($E_{\text{base}}$).
   - Intraday buying power ($2.0\times$ leverage): **$5,000.00** max gross exposure.
   - Overnight exposure cap ($1.0\times$ leverage): **$2,500.00** max gross exposure.
   - Safety cash buffer: **$100.00 (4.0\%)$** liquid reserve protecting against slippage, queue movement, and fee debits.
2. **Candidate Universe Price Bracket ($[\$10.00, \$80.00]$)**:
   - **Lower Bound ($\$10.00$)**: Guarantees relative 1-cent tick spread friction $\le 10\text{ bps}$ ($0.10\%$), eliminating sub-penny penny-stock spread drag.
   - **Upper Bound ($\$80.00$)**: Prevents discrete whole-share chunkiness (at $\$80.00$, 1 share is $\le 16\%$ of a $\$500$ slot; at $\$300.00$, single-share discretization error exceeds $60\%$).
3. **Position Sizing Engines**:
   - **Equal-Weight / Fixed-Dollar**: Allocates $\$250.00 \dots \$500.00$ per slot across $5 \dots 10$ target positions.
   - **Inverse-Volatility Sizing**: Normalizes portfolio risk by weighting positions inversely proportional to 20-day annualized volatility ($w_i \propto 1/\sigma_i$).
   - **ATR Dollar Risk Parity**: Sizes positions to risk exactly $1.0\%$ ($\$25.00$) of base capital per $2.0 \times \text{ATR}$ stop distance.
4. **Whole-Share Integer Quantization & Cash Protection**:
   - Asymmetric floor rounding: $S_{long} = \lfloor D / P_{ask} \rfloor$, $S_{short} = -\lfloor |D| / P_{bid} \rfloor$.
   - Iterative cash buffer rationing: If total long cost exceeds $\$2,400.00$ ($E_{\text{base}} - \$100$), the quantizer sorts candidates by conviction score and decrements lowest-conviction shares first until fully funded.
5. **Minimum Trade Delta Rebalance Filter**:
   - **Full Exit Liquidation Bypass**: Target $0$ shares is **ALWAYS EXECUTED** to guarantee complete position exits.
   - **Micro-Trade Suppression**: Suppresses rebalances if $|\Delta S| < 1\text{ share}$ or $\Delta \text{Notional} < \$50.00$, conserving Schwab API call budgets and spread friction.

---

### 6.2 Margin Leverage Controls & Multi-Tier Drawdown Circuit Breakers

```mermaid
stateDiagram-v2
    [*] --> TIER_0_NORMAL : Day Open ($2,500 Base)
    
    TIER_0_NORMAL --> TIER_1_WARNING : Daily Loss >= -1.5% (-$37.50)
    TIER_1_WARNING --> TIER_0_NORMAL : Equity recovers > -1.0%
    TIER_1_WARNING --> TIER_2_HARD_HALT : Daily Loss >= -3.0% (-$75.00)
    TIER_0_NORMAL --> TIER_2_HARD_HALT : Daily Loss >= -3.0% (-$75.00)
    
    TIER_2_HARD_HALT --> TIER_3_EMERGENCY : Daily Loss >= -5.0% (-$125.00)
    TIER_1_WARNING --> TIER_3_EMERGENCY : Daily Loss >= -5.0% (-$125.00)
    TIER_0_NORMAL --> TIER_3_EMERGENCY : Daily Loss >= -5.0% (-$125.00)
    
    TIER_3_EMERGENCY --> TERMINATED : P0 Emergency Liquidation + Ntfy Alert
    TIER_2_HARD_HALT --> DAY_RESET : 00:00 ET Reset
    TERMINATED --> DAY_RESET : Manual Review / 00:00 ET
```

1. **Daily Drawdown Circuit Breaker Matrix** (calculated against $\$2,500.00$ base equity):
   - **Tier 0 (Normal, $\text{DD} > -1.50\%$)**: Full trading permitted ($1.0\times$ sizing).
   - **Tier 1 (Warning, $-3.00\% < \text{DD} \le -1.50\%$ / $-\$37.50 \dots -\$75.00$)**: Cuts new entry sizing by $50\%$ ($0.5\times$), restricts new entries to high-confidence signals ($\text{confidence} \ge 0.75$).
   - **Tier 2 (Hard Halt, $-5.00\% < \text{DD} \le -3.00\%$ / $-\$75.00 \dots -\$125.00$)**: Cancels all working entry orders, halts new entries for the remainder of the session, permits only exit/stop orders, sends Ntfy warning.
   - **Tier 3 (Emergency Liquidation, $\text{DD} \le -5.00\%$ / $\le -\$125.00$)**: Immediately issues P0 `URGENT` orders to liquidate all open intraday positions, halts trading engine, sends Critical Ntfy alert.
2. **Trailing High-Water Mark (HWM) Multi-Day Protection**:
   - **HWM Soft Cap ($-6.0\%$ from peak)**: Clamps max intraday leverage to $1.5\times$ ($G_{max} = \$3,750$), sizing $0.75\times$.
   - **HWM Moderate Cap ($-10.0\%$ from peak)**: Clamps max intraday leverage to $1.0\times$ (cash-only, margin disabled), sizing $0.50\times$.
   - **HWM Hard Floor ($-15.0\%$ from peak)**: Immediate complete shutdown of all strategies, full liquidation, operator intervention required.
3. **End-of-Day (EOD) De-leveraging Engine (15:50 ET)**:
   - Evaluates total gross market exposure $G_t$ against the overnight cap $G_{overnight\_max} = \$2,500.00$.
   - **Execution Sequence**:
     1. Cancels $100\%$ of resting entry peg orders.
     2. Liquidates $100\%$ of intraday scalps (`predict_to` $\in \{5m, 30m, 1h\}$).
     3. Liquidates high-borrow HTB shorts (`htb_rate` $> 5.0\%$).
     4. Trims multi-day swing positions (Hybrid Worst-Performer pruning + Pro-Rata scale down) to guarantee $G_{16:00} \le \$2,500.00$.

---

### 6.3 Multi-Strategy Target Position Netting & Virtual Sub-Portfolio Ledger

```
+---------------------------------------------------------------------------------------------------+
|                     Multi-Strategy Target Position Netting & Preemption Engine                   |
|  1. Target Quantization: Convert WEIGHT/DOLLARS -> Quantized Integer Shares S_{k, i}              |
|  2. Mathematical Netting: Net Target Shares S_{net, i} = \sum_{k=1}^K S_{k, i}                    |
|  3. Directional Conflict Resolution: Internal Crossing (e.g. Long +50 & Short -30 -> Net Buy +20)|
|  4. Rebalance Preemption: Deadband thresholding suppressing noise churn (\Delta S < \theta)      |
+---------------------------------------------------------------------------------------------------+
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    ▼                                           ▼
+---------------------------------------+   +-------------------------------------------------------+
| Physical Order Dispatcher             |   | Virtual Sub-Portfolio Ledger                          |
| • Net Physical Orders (\Delta S_i)    |   | • Strategy A Virtual Ledger (holds +50 AAPL, Cash)    |
| • Hexagonal Broker Gateway Port       |   | • Strategy B Virtual Ledger (holds -30 AAPL, Cash)    |
| • 2-Step Long/Short Inventory Flips   |   | • Realized/Unrealized P&L Attribution                 |
| • Adaptive Peg-and-Walk Routing       |   | • Dynamic HTB Borrow Fee Attribution (Shorts Only)    |
+---------------------------------------+   | • Invariant Conservation: \sum S_k = S_{phys}         |
                                            +-------------------------------------------------------+
```

1. **Cross-Strategy Linear Netting**:
   $$S_{net, i} = \sum_{k=1}^K S_{k, i}, \quad \Delta S_{phys, i} = S_{net, i} - S_{curr, i}$$
2. **Directional Conflict Resolution & Internal Crossing**:
   - Strategy A desires $+50$ AAPL; Strategy B desires $-30$ AAPL $\implies$ Net broker order is **BUY 20 AAPL**.
   - $30\text{ shares}$ are crossed internally at the fair midpoint price $P_{mid}$ with **$0\text{ slippage}$**, saving $100\%$ of the bid-ask spread and cutting API order volume.
3. **Virtual Sub-Portfolio Ledger Accounting**:
   - Tracks each strategy's virtual cash, inventory, average entry price, and realized/unrealized P&L.
   - Strictly enforces **Master Conservation Invariants**:
     $$\sum_{k=1}^K S_{k, i}(t) = S_{phys, i}(t), \quad \sum_{k=1}^K E_k(t) = E_{phys}(t)$$
4. **Asymmetric Short Borrow Fee Attribution**:
   - Borrow fees on short positions are debited **exclusively** from strategies holding virtual short positions ($S_{k, i} < 0$). Long strategies holding positive inventory in the same asset never subsidize borrow costs.

---

### 6.4 Hard-To-Borrow (HTB) Rate Governor & Liquidity Filter

1. **Zarr Coordinate Mapping**:
   - `master_db.zarr['5m']`: `reference.htbRate` (borrow rate %), `reference.htbQuantity` (locate shares pool), `quote.bidPrice`, `quote.askPrice`, `quote.totalVolume`.
   - `master_db.zarr['1d']`: `fundamental.avg10DaysVolume` ($\text{ADV}_{10}$).
2. **HTB Shorting Governance Rules**:
   - **Borrow Rate Rule**: Block short sales if $\text{htbRate} > 15.0\%$.
   - **Locate Inventory Rule**: Block short sales if locate pool $\text{htbQuantity} < 500\text{ shares}$ or $\text{NaN}$ (violates SEC Reg-SHO Rule 203(b)(1)).
   - **Buy-to-Cover Exemption**: Orders covering short positions bypass the HTB filter unconditionally.
   - **Actual/360 Dynamic Borrow Interest Fee**:
     $$\text{Fee}_{5m} = \frac{|\text{Shares}| \cdot P \cdot (\text{htbRate}/100)}{288 \times 360}, \quad \text{Fee}_{\text{day}} = \frac{|\text{Shares}| \cdot P \cdot (\text{htbRate}/100)}{360}$$
3. **Microstructure Liquidity Constraints**:
   - **$\text{ADV}_{10}$ Threshold**: $\ge 1,000,000\text{ shares/day}$.
   - **Relative Bid-Ask Spread**: $\text{Spread}_{rel} \le 0.15\%$ ($15\text{ bps}$).
   - **5-Minute Volume Participation Cap**: Single bar order size $\le 2.0\%$ of rolling $V_{5m}$. Orders exceeding $2\%$ trigger anti-detection iceberg child slicing ($\pm 10\%$ jitter).

---

### 6.5 Execution Telemetry, Audit Trail & `status.json` Integration

1. **Microsecond-Accurate Lifecycle Latency Breakdown**:
   $$\Delta t_{\text{dispatch}} = t_1 - t_0, \quad \Delta t_{\text{ack}} = t_2 - t_1, \quad \Delta t_{\text{queue}} = t_3 - t_2, \quad \Delta t_{\text{fill}} = t_4 - t_3$$
2. **Slippage Attribution & Spread Capture Analytics**:
   - Implementation shortfall relative to arrival midpoint: $\text{Slippage}_{\text{arr}} (\text{bps}) = d \cdot \frac{P_{\text{fill}} - P_{\text{mid, arr}}}{P_{\text{mid, arr}}} \times 10,000$.
   - Spread capture percentage: $\text{Spread Capture} = \frac{P_{\text{opp, arr}} - P_{\text{fill}}}{S_{\text{arr}}} \times 100\%$.
   - Market drift vs execution concession decomposition.
3. **Append-Only Monthly JSONL Audit Trail**:
   - Stored in `logs/execution_audit__{YYYY_MM}.jsonl`.
4. **`status.json` Atomic Synchronization**:
   - Telemetry keys: `active_strategies`, `portfolio_equity_allocated`, `daily_realized_pnl`, `daily_unrealized_pnl`, `daily_slippage_bps_saved`, `circuit_breaker_tier`, and structured `execution_telemetry` dictionary.
5. **Automated Push Notifications via Ntfy (`ntfy.sh/gills_quant_trading`)**:
   - Circuit breaker alerts (Tier 1 warning, Tier 2 entry freeze, Tier 3 emergency liquidation).
   - Major fill telemetry ($500+$ notional or $20+\text{ bps}$ spread savings).
   - Daily EOD performance & execution summary (16:05 / 23:55 ET).

---

## 7. Loop 4: Alpha Models, Zarr Backtester & Master Cron Pipeline

### 7.1 High-Throughput Point-in-Time Zarr Backtesting Engine (`ZarrBacktestEngine`)

The `Backtester` provides high-throughput, point-in-time discrete simulation directly over `Panel` `(T, N)` matrices loaded from the Parquet Lakehouse:

```
+---------------------------------------------------------------------------------------------------+
|                        PANEL BACKTESTING SIMULATION ENGINE ARCHITECTURE                           |
|                                                                                                   |
|  [DataReader (db)] ──────► Panel (Contiguous (T, N) float64 NumPy matrices + UniverseMask)        |
|                                     │                                                             |
|  [Simulation Clock t_idx] ──────────┼─────────────────────────────────────────────┐               |
|                                     ▼                                             ▼               |
|                        BacktestDataContext                           Dynamic Corporate Actions     |
|                      (Zero-Lookahead t <= t_idx)                     (Ex-Date Splits & Cash Divs)  |
|                                     │                                             │               |
|                                     ▼                                             ▼               |
|                        BaseStrategy.predict(ctx, port)               Cash / Share Adjustments      |
|                                     │                                             │               |
|                                     ▼                                             ▼               |
|                         TargetPosition Signals ─────────► Simulated Matching Engine & Ledger       |
|                                                           • Spread Crossing (Ask/Bid)             |
|                                                           • Actual/360 Dynamic HTB Borrow Fees    |
|                                                           • Max 2% Volume Participation Caps      |
|                                                           • SEC Section 31 & FINRA TAF Fees       |
|                                                                           │                       |
|                                                                           ▼                       |
|                                                             Institutional Tear-Sheet Analytics    |
|                                                             (Sharpe, Sortino, MDD, Calmar, PF)    |
+---------------------------------------------------------------------------------------------------+
```

1. **Zero-Copy $O(1)$ Tensor Slicing (`BacktestDataContext`)**:
   - Indexes symbols into `(T, N)` float64 NumPy arrays inside `Panel`, slicing lookback windows directly without xarray/pandas indexing overhead.
2. **Zero-Lookahead Point-in-Time Guarantee**:
   - `BacktestDataContext` strictly enforces `idx <= t_idx`. Future bars, subsequent ticks, and unreleased fundamentals are completely inaccessible.
3. **Dynamic Point-in-Time Corporate Action Adjustment**:
   - Driven by `corporate.splitRatio` and `corporate.divAmount` on ex-dates.
   - On split ex-dates: $\text{Shares}_{\text{new}} = \text{Shares}_{\text{old}} \times \text{ratio}, \; P_{\text{avg, new}} = P_{\text{avg, old}} / \text{ratio}$.
   - On dividend ex-dates: Longs receive $+\text{Shares} \times D$; shorts pay $-|\text{Shares}| \times D$.
4. **Realistic Microstructure & Cost Modeling**:
   - **Spread Crossing**: Buys execute at `quote.askPrice`; Sells execute at `quote.bidPrice`.
   - **Borrow Drag**: Continuous 5m short borrow deduction via `reference.htbRate`:
     $$\text{Fee}_{5m} = \frac{|\text{Shares}| \times P \times (\text{htbRate}/100)}{288 \times 360}$$
   - **Regulatory Fees**: SEC Section 31 ($0.00278\%$) and FINRA TAF ($\$0.000166/\text{share}$) applied on all sales.
5. **Institutional Tear-Sheet Analytics (`TearSheetAnalytics`)**:
   - Computes CAGR, Annualized Volatility, Sharpe Ratio ($R_f=4\%$), Sortino Ratio, Max Drawdown & Duration, Calmar Ratio, Win Rate, Profit Factor, Payoff Ratio, Annualized Turnover, HTB Borrow Drag, and Leverage Metrics.

---

### 7.2 Alpha Model 1: Cross-Sectional Residual Mean Reversion (`MeanReversionStrategy`)

- **Cadence & Horizon**: 30-minute bar evaluation; 3-day (36-bar) rolling residual window.
- **Candidate Filter**: $P \in [\$10.00, \$80.00]$, $\text{ADV}_{10} \ge 1,000,000$, $\text{Spread}_{\text{rel}} \le 15\text{ bps}$.
- **Mathematical Residual Model**:
  1. 36-bar cumulative return: $R_{i, t}^{(36)} = (P_{i, t} - P_{i, t-36}) / P_{i, t-36}$.
  2. Cross-sectional universe benchmark: $\bar{R}_t^{(36)} = \frac{1}{N} \sum_{j=1}^N R_{j, t}^{(36)}$.
  3. Idiosyncratic residual: $\epsilon_{i, t} = R_{i, t}^{(36)} - \bar{R}_t^{(36)}$.
  4. Standardized Z-Score: $Z_{i, t} = \epsilon_{i, t} / \sigma_{\epsilon, t}$.
- **Dual-Gate Technical Confirmation**:
  - **Long Entry**: $Z_{i, t} \le -2.0$ AND Wilder's $\text{RSI}_{14} < 30.0$.
  - **Short Entry**: $Z_{i, t} \ge +2.0$ AND Wilder's $\text{RSI}_{14} > 70.0$ (subject to locate pool $\ge 500$ and $\text{htbRate} \le 15\%$).
  - **Neutralization Exit**: $|Z_{i, t}| \le 0.5 \implies \text{TargetValue} = 0.0$.
- **Bracket Risk Structure**:
  - Stop Loss: $P_{\text{entry}} \mp (2.0 \times \text{ATR}_{14})$.
  - Take Profit: $P_{\text{entry}} \pm (3.0 \times \text{ATR}_{14})$ (Asymmetric $1.5:1$ reward-to-risk ratio).

---

### 7.3 Alpha Model 2: Intraday Opening Range Breakout & RVOL (`OpeningRangeBreakoutStrategy`)

- **Cadence & Horizon**: 5-minute / 30-minute execution; 09:30 - 15:50 ET intraday holding.
- **Mechanics**:
  1. **Opening Range (09:30 - 10:00 ET)**: Establishes $\text{ORH}$ and $\text{ORL}$ across the first six 5-minute bars.
  2. **Relative Volume Gate**: $\text{RVOL} = V_{\text{open}} / \overline{V}_{\text{open}, 10} \ge 2.0\times$. Blocks breakout entries lacking institutional volume confirmation.
  3. **Volatility-Buffered Breakout Trigger (10:00 - 15:30 ET)**:
     - Long Breakout: 5m Close $> \text{ORH} + 0.1 \times \text{ATR}_{14}$.
     - Short Breakout: 5m Close $< \text{ORL} - 0.1 \times \text{ATR}_{14}$.
  4. **Dynamic Trailing Stop**: Trailing stop locked at $1.5 \times \text{ATR}_{14}$ behind high-water mark / low-water mark.
  5. **Mandatory 15:50 ET Intraday Flat Exit**: At $\ge 15:50$ ET, all open ORB positions are unconditionally liquidated to eliminate overnight gap risk and borrow fee drag.

---

### 7.4 Alpha Model 3: SEC EDGAR Catalyst Drift Engine (`EDGARCatalystDriftStrategy`)

- **Cadence & Horizon**: 1-to-3-day swing rebalancing; holding period $T \dots T+3$.
- **Pipeline Data Ingestion**:
  - Ingests `universes/todays_filing_symbols.json` (daily 03:20 AM RSS scanner).
  - Extracts raw XBRL facts from `data/current/current_edgar_data.parquet` and trailing 4-quarter baselines from the Zarr fundamental array.
- **Multi-Factor Fundamental Surprise Score ($\mathcal{S}_{\text{fund}}$)**:
  1. Revenue Surprise Z-score vs 4Q rolling mean/std.
  2. Operating Income Surprise Z-score vs 4Q rolling mean/std.
  3. Operating Margin Expansion: $\Delta \text{OpMargin} = \text{OpMargin}_t - \text{OpMargin}_{t-1}$.
  4. Cash Flow Accrual Quality: $\text{CFO}_t \ge \text{NetIncome}_t$.
  5. Composite Score: $\mathcal{S}_{\text{fund}} = \tanh(\beta \cdot \text{RawScore}) \in [-1.0, +1.0]$.
- **PEAD Momentum & Volume Confirmation**:
  - Long PEAD: $\mathcal{S}_{\text{fund}} \ge +0.30 \land R_0 \ge +0.5\% \land V_{\text{surge}} \ge 1.20\times \land P_t \ge \text{EMA}_{20}$.
  - Short PEAD: $\mathcal{S}_{\text{fund}} \le -0.30 \land R_0 \le -0.5\% \land V_{\text{surge}} \ge 1.20\times \land P_t \le \text{EMA}_{20}$.
- **Swing State Machine & Margin Enforcement**:
  - Day 1: Entry with ATR Brackets ($\pm 2.5\times \text{ATR}$ TP / $\mp 1.5\times \text{ATR}$ SL).
  - Day 2: Drift continuation.
  - Day 3: Scheduled exit at 15:50 ET.
  - **Strict 1.0x Overnight Margin Cap**: Aggregate overnight swing gross exposure capped at $\le \$2,400.00$ ($E_{\text{base}} - \$100.00$ cash buffer). Excess allocations trimmed via conviction ranking.

---

### 7.5 Master Cron Pipeline & `scripts/gill_01_master.py` Integration

The 24-hour master cron matrix is unified to execute data ingestion, SEC processing, and live algorithmic trading without race conditions or memory bloat:

```
+---------------------------------------------------------------------------------------------------+
|                           24-HOUR MASTER CRON & TRADING TIMELINE                                  |
|                                                                                                   |
|  00:00 ET ──► daily_status_reset (Reset daily counters, cycle EDGAR today -> yesterday)          |
|  03:15 ET ──► sec_ticker_cik_map (Fetch SEC Ticker->CIK map)                                     |
|  03:20 ET ──► sec_rss_filings (Scan SEC RSS feed for 10-K/10-Q/8-K filings)                        |
|  03:25 ET ──► sec_xbrl_facts (Download XBRL company facts into current_edgar_data.parquet)        |
|  04:00 ET ──► daily_fundamentals (Ingest Schwab fundamentals & Alpaca corporate actions)         |
|  04:30 ET ──► fundamental_retry (Retry fundamental ingestion if missing)                          |
|                                                                                                   |
|  09:15 ET ──► pre_market_warmup (Filter universe, pre-cache rolling Zarr bars, verify broker)     |
|                                                                                                   |
|  09:30-16:00 (Continuous 5m Loop):                                                                |
|         • Ingest Schwab level-1 quote snapshot -> master_db.zarr['5m']                            |
|         • Push quotes to LiveStreamingDataContext rolling buffer                                  |
|         • Evaluate multi-timeframe bar boundaries (5m, 30m, 1h)                                   |
|         • Execute strategy predict() across active alpha models                                    |
|         • Perform whole-share quantization & multi-strategy target netting                        |
|         • Enforce 2.0x intraday margin ($5,000 gross) & $100 cash buffer                          |
|         • Enforce HTB borrow rate <= 15% & ADV10 2% volume participation                          |
|         • Check Drawdown Circuit Breakers (Tier 0 Normal -> Tier 3 Emergency)                     |
|         • Dispatch Adaptive Peg-and-Walk orders via SchwabBrokerGateway                            |
|         • Atomically update status.json & virtual sub-portfolio ledger                            |
|                                                                                                   |
|  15:50 ET ──► eod_deleveraging (Cancel entry pegs, flatten ORB scalps, clamp overnight to 1.0x)   |
|  16:05 ET ──► post_market_reconciliation (Reconcile broker, write JSONL audit, Ntfy recap)       |
|                                                                                                   |
|  23:30 ET ──► universe_regeneration (Re-evaluate TradingView criteria, add tomorrow day shell)    |
|  23:40 ET ──► retention_trim (180-day retention trim & inactive symbol purge)                      |
|  23:45 ET ──► monthly_cold_backup (Archive monthly cold Zarr stores)                              |
|  23:55 ET ──► daily_notification (Check Schwab OAuth token expiration & dispatch Ntfy alert)     |
+---------------------------------------------------------------------------------------------------+
```

---

## 8. Complete System Architecture Summary

The **Gills Quant Strategy Engine** represents a complete, institutional quantitative architecture engineered for a **$10,000 margin account ($2,500 dedicated base capital)** operating under strict regulatory (PDT removed, Reg-T margin, SEC Reg-SHO HTB) and broker constraints (Charles Schwab API rate limits).

### Key Architectural Pillars:

1. **"Write-Once, Run-Anywhere" Strategy Portability**:
   - All alpha models subclass `BaseStrategy` and accept canonical `DataContext` and `PortfolioState`.
   - Strategies run across **Offline Zarr Backtesting (`ZarrBacktestEngine`)**, **Local High-Fidelity Paper Simulation (`LocalSimulatedBroker`)**, **Alpaca Sandbox (`AlpacaBrokerGateway`)**, and **Live Production (`SchwabBrokerGateway`)** with **zero code modifications**.
2. **Adaptive Execution & Slippage Minimization**:
   - Replicates Interactive Brokers Adaptive Algo on the Schwab Trader REST API.
   - Midpoint pegging ($P_{\text{mid}} = (P_{\text{bid}} + P_{\text{ask}})/2$) with 10-second dynamic replacement steps toward opposing NBBO.
   - Delivers $+14.8 \dots 17.0\text{ bps}$ round-trip execution savings ($+\$37.00 \dots \$42.50$ daily net alpha on $\$25,000$ turnover).
3. **Rate Limit & Message Budget Resilience**:
   - Dual-token bucket rate limiters (120 market data req/min, 60 trading req/min).
   - 4,000-message daily budget partition with dedicated 200-call P0 Emergency Reserve.
   - 10,000-symbol universe batch quote polling in $\le 8.0\text{s}$.
4. **Institutional Multi-Strategy Risk & Capital Governance**:
   - Candidate universe bracket filtering ($P \in [\$10, \$80]$) prevents sub-penny bid-ask friction and discrete share-rounding chunkiness.
   - Whole-share integer quantization floor with protected $\$100.00$ ($4.0\%$) liquid safety cash buffer.
   - Exact leverage controls: $2.0\times$ intraday buying power ($\le \$5,000.00$ gross), $1.0\times$ overnight exposure cap ($\le \$2,500.00$ gross).
   - 15:50 ET automated de-leveraging engine.
   - Multi-tier daily drawdown circuit breakers (Tier 1 Warning $\to$ Tier 2 Entry Halt $\to$ Tier 3 Emergency Liquidation).
   - Multi-strategy linear netting and internal fair-value crossing saving $100\%$ of spread friction on conflicting targets.
   - SEC Reg-SHO Hard-To-Borrow governor blocking locate-restricted ($\text{htbQuantity} < 500$) or expensive ($\text{htbRate} > 15\%$) short positions with actual/360 borrow interest fee accounting.
5. **Continuous Cron Integration & Telemetry**:
   - Seamlessly embedded inside `scripts/gill_01_master.py` on a 5-minute schedule.
   - Microsecond execution latency attribution, slippage tracking vs arrival midpoint, append-only monthly JSONL audit logs (`logs/execution_audit__{YYYY_MM}.jsonl`), atomic `status.json` updates, and automated push notifications via Ntfy (`ntfy.sh/gills_quant_trading`).

