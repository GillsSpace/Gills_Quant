# Gills Quant Engine: Database & Cron Architecture Guide

This document defines the core architecture, data coordinates, storage schemas, data access patterns, all `logic/` domain modules, authentication/secrets, Docker token servers, and cron orchestration pipelines for the **Gills Quant Engine (@ Gill-01)**.

---

## 1. System Architecture & Component Responsibilities

The codebase follows a strict **Single Responsibility & Decoupled Module Architecture**:

```mermaid
graph TD
    CronDaemon["Cron Daemon / System Scheduler"] --> Master["scripts/gill_01_master.py - Master Orchestrator"]
    DockerHub["Docker: token-hub (FastAPI :8000)"] -->|"POST /update-token"| Secrets["secrets/tokens.db (OAuth Token DB)"]
    
    subgraph DomainModules ["Pure Domain Modules (UpperCase Drivers & lib_* Libraries)"]
        DR["logic/DataReader.py - Static Lazy Reader & Tiered Panel (DR, Panel)"]
        DM["logic/DataManager.py - Ingestion, Compaction & Inventory Driver"]
        UM["logic/UniverseManager.py - Universe Engine"]
        Schemas["logic/lib_schemas.py - Canonical Schemas & Literal Types"]
        Parq["logic/lib_parquet.py - Atomic Parquet & SHA256 Engine"]
        Edgar["logic/lib_edgar.py - SEC EDGAR PIT XBRL Engine"]
        Clients["logic/lib_clients.py - Schwab/Alpaca/Polygon Clients"]
        Dyn["logic/lib_dynamic_filters.py - Point-in-Time Universe DSL"]
        Plots["logic/lib_plots.py - Time-Series Visualization"]
        TimeLib["logic/lib_time.py - 5-Min Cadence & NYSE XNYS Utilities"]
        Notif["logic/lib_notifications.py - Ntfy Push Notifications"]
    end

    subgraph StateFiles ["State & File Management"]
        Files["logic/lib_files.py - Atomic status.json & Cron Helpers"]
        Status[("status.json - Live Metrics & Event Matrix")]
    end

    subgraph WebPortal ["Web Presentation Layer"]
        Dash["interface/ - Flask Dashboard & Logs Portal"]
    end

    Master -->|Calls & Receives Results| DM
    Master -->|Calls & Receives Results| UM
    Master -->|Calls & Receives Results| Edgar
    Master -->|Calls & Receives Results| Notif
    DM --> Parq
    DR --> Parq
    Master -->|Updates Execution State| Files
    Files -->|Writes Atomically| Status
    Dash -->|Reads Live State| Status
    Dash -->|Reads Metrics & Coordinates| DR
```

---

## 2. Complete Logic Modules Reference (`logic/`)

Every module in `logic/` follows a strict two-tier naming convention (`UpperCase` for stateful/driver classes, `lib_` for pure domain utility modules):

| Module File | Primary Purpose & Key Functions |
| :--- | :--- |
| **`logic/DataReader.py`** | **Lakehouse Query & Matrix Driver (`DR`, `DataReader`, `Panel`)**: Pure `@staticmethod`, lazy-by-default (`fmt='lazy'|'polars'|'pandas'`) reader across `staging/`, `months/`, and `historic_daily/`. Key methods: `DR.return_schwab_5m()`, `DR.return_schwab_1d()`, `DR.return_schwab_1d_historic()`, `DR.return_tradingview_1d()`, `DR.return_edgar()`, `DR.return_actions()`, `DR.return_latest_schwab_5m()`, `DR.build_panel_5m()`, `DR.build_panel_1d()`, `DR.build_panel_1d_historic()`, `DR.fetch_daily_live()`. |
| **`logic/DataManager.py`** | **Ingestion, Compaction & Inventory Driver**: Orchestrates atomic 5m staging ticks, daily fundamentals, corporate action enrichment, EOD daily bar appends, `compact_staging_days()`, `compact_month()`, intraday gap backfills, and `available_days('5m'|'1d')`. |
| **`logic/UniverseManager.py`** | **Universe Engine**: Scans TradingView criteria (auto-sharding across exchanges when `>10,000` symbols) to regenerate `universes/u00.csv`, `universes/u00_long.csv`, and daily `universe_1d.parquet` snapshots. |
| **`logic/lib_schemas.py`** | **Canonical Schemas & Types**: Leaf module holding all Parquet schemas (`QUOTES_5M_SCHEMA`, `FUNDAMENTALS_1D_SCHEMA`, `BARS_1D_SCHEMA`, `CORPORATE_ACTIONS_SCHEMA`, `TV_1D_SCHEMA`, `EDGAR_SCHEMA`), `Literal`/union type aliases (`QuoteVar`, `FundamentalVar`, `TradingViewVar`, `EdgarVar`, `Panel5mVar`, `AdjustMode`, `ReturnFmt`, etc.), and semantic variable sets. |
| **`logic/lib_parquet.py`** | **Parquet Lakehouse Engine**: Atomic Zstd Parquet serialization (`atomic_write_parquet`), extended-hours `0.0` sentinel sanitization, `bar_volume_5m` delta computation, bounded-RAM symbol-batch streaming compaction, actual-price candle un-adjustment, and `SHA256SUMS` manifests. |
| **`logic/lib_clients.py`** | **API Client Factory**: Initializes authenticated SDK/REST clients using `secrets/keys.json` and `secrets/tokens.db` (Schwab, Alpaca, Polygon/Massive) and read-only token/health diagnostics. |
| **`logic/lib_dynamic_filters.py`** | **Dynamic Universe Filter DSL (`DF`, `F`)**: Point-in-time daily and lagged intraday screening expressions (`where`, `top_n`) compiled directly against `Panel` into zero-lookahead `UniverseMask` objects. |
| **`logic/lib_edgar.py`** | **SEC EDGAR Engine**: Official SEC Ticker-to-CIK mapping (`10,348+` symbols), paginated SEC EFTS + Atom RSS filing detection, and duration-separated (`Q` 3m vs `FY` 12m) XBRL extraction into monthly and 18-year PIT Parquet stores. |
| **`logic/lib_files.py`** | **State & Filesystem Engine**: Thread-safe atomic JSON management (`update_status`, `update_cron_status`), `run_daily()` catch-up scheduler, `run_bg()`, and midnight status resets (`reset_daily_status`). |
| **`logic/lib_notifications.py`** | **Push Notification Engine**: Dispatches push notifications via Ntfy cooldowns (`send_ntfy_cooldown`), Healthchecks pings, and daily Schwab OAuth token summaries. |
| **`logic/lib_plots.py`** | **Time-Series Visualizer**: Matplotlib plots for single-day 5-minute curves (`plot_day`) and multi-day intraday/daily slices (`plot_range`) backed by `DataReader`. |
| **`logic/lib_time.py`** | **Temporal Utilities**: `XNYS` NYSE holiday/half-day calendar helpers, 5-minute datetime rounding (`round_to_nearest_5m`), and time/date range generators. |

---

## 3. Master Lakehouse Coordinates, Schema & Access Patterns

Active and historical data is stored in the **Unified Parquet Lakehouse** (Zstd-compressed Apache Parquet with `SHA256SUMS` integrity manifests; legacy `data/hot/` and `data/cold/` Zarr stores remain preserved for reference).

### Master Coordinates & Schemas:
- **`day`** (`Date` / `'YYYY-MM-DD'`): Trading or calendar date.
- **`time`** (`Utf8` `'HH:MM'`): 288 daily 5-minute slots (`00:00` to `23:55`) + `ts` (`Datetime('ms')`).
- **`ident`** (`Utf8`): Ticker symbol in canonical Schwab format (`BRK/B`, `BAC/PRB`).
- **`qVar`** (`46` Fields): Original 36 Schwab quote fields + 10 non-duplicate microstructure/HTB fields (`reference.isHardToBorrow`, `reference.isShortable`, `regular.regularMarketLastPrice`, `bar_volume_5m`, `is_backfilled`, MIC IDs).
- **`fVar`** (`83` Fields): Schwab daily fundamentals, `reference.*` metadata, corporate actions (`corporate.splitRatio`, `corporate.divAmount`), and 57 point-in-time SEC EDGAR XBRL metrics (`Q` and `FY`).

### How to Access Data in Code:

```python
from logic.DataReader import DR
from logic.DataManager import DataManager as DM

# 1. Inspect available days in 5m vs 1d store
days_5m = DM.available_days('5m')
days_1d = DM.available_days('1d')

# 2. Single-variable 5m intraday Panel -> NumPy / Polars / Pandas / xarray
mark = DR.build_panel_5m("quote.mark", start="2026-08-01", end="2026-08-31", idents=["AAPL", "MSFT", "NVDA"], rth=True)
arr = mark.to_numpy()      # 2D np.ndarray (n_timestamps, n_symbols)
df_wide = mark.to_polars() # Polars DataFrame with 'ts' + symbol columns

# 3. Multi-variable aligned 5m + 1d + TradingView + PIT EDGAR panel
p = DR.build_panel_5m(["quote.mark", "bar_volume_5m", "fundamental.peRatio", "sector", "fundamental.roe"],
                      start="2026-08-01", end="2026-08-31", idents=["AAPL", "NVDA"], freq="15m")
vwap_proxy = p["quote.mark"] * p["bar_volume_5m"]

# 4. Daily-resolution recent panel (Schwab 1d + TradingView 1d + EDGAR + Actions)
d1 = DR.build_panel_1d(["fundamental.peRatio", "sector", "market_cap_basic", "tv.close", "fundamental.roe"],
                       start="2026-12-01", idents=["AAPL", "NVDA"])

# 5. 20-year daily bars + 18-year PIT SEC EDGAR fundamentals
p1d = DR.build_panel_1d_historic(["close", "volume", "fundamental.revenue", "fundamental.roe"],
                                 start="2010-01-01", idents=["AAPL", "MSFT"], adjust="total_return", edgar_period="Q")
```

### Storage Directory Layout:
```
data/
├── staging/
│   ├── latest.parquet                # Latest live 5m universe snapshot
│   └── YYYY-MM-DD/HHMM.parquet       # Atomic 5-minute tick files
├── months/
│   └── YYYY-MM/                      # Self-contained USB-portable monthly archives
│       ├── quotes_5m.parquet         # Sorted (ident, ts) monthly 5m quotes (or daily/ on active month)
│       ├── fundamentals_1d.parquet   # Daily Schwab fundamentals & reference metadata
│       ├── edgar_filings.parquet     # Month-start PIT baseline + new SEC 10-Q/10-K filings
│       ├── corporate_actions.parquet # Splits & cash dividends (Polygon + Alpaca + Schwab)
│       ├── universe_1d.parquet       # Daily point-in-time u00 membership & sector metadata
│       └── SHA256SUMS                # GNU sha256sum integrity manifest
├── historic_daily/
│   ├── bars_1d.parquet               # 20-year ACTUAL unadjusted daily OHLCV
│   ├── edgar_filings_all.parquet     # ~18-year PIT quarterly ('Q') & annual ('FY') SEC XBRL
│   ├── corporate_actions_all.parquet # 20+ years of US splits & cash dividends
│   └── SHA256SUMS
└── reference/
    └── sec_ticker_cik.parquet        # Official SEC Ticker-to-CIK mapping
```

---

## 4. Secrets, Docker & Token Hub API Server

### Secrets Directory Layout (`secrets/` — Git Ignored):
```
secrets/
├── keys.json     # API credentials (Schwab app_key/secret, Alpaca key/secret)
└── tokens.db     # SQLite DB storing Schwab OAuth tokens & issuance timestamps
```

### `keys.json` Schema:
```json
{
    "schwab": {
        "app_key": "YOUR_SCHWAB_APP_KEY",
        "app_secret": "YOUR_SCHWAB_APP_SECRET"
    },
    "alpaca": {
        "key": "YOUR_ALPACA_KEY",
        "secret": "YOUR_ALPACA_SECRET"
    }
}
```

### Docker Token Hub Server:
- **`docker-compose.yml`**: Runs `token-hub` container listening on port `8000`.
- **`scripts/token-server.py`**: FastAPI microservice inside Docker. Exposes `POST /update-token` taking an uploaded `tokens.db` file and atomically replacing `/app/secrets/tokens.db`. This allows external mobile apps or automated re-auth scripts to sync fresh OAuth tokens without touching the server shell or restarting processes.

---

## 5. Cron Pipeline & Event Keys Lifecycle

All scheduled operations are tracked in `status.json` by **Event Names** rather than time strings.

| Event Key | Scheduled Time | Operation / Function | Purpose |
| :--- | :--- | :--- | :--- |
| `daily_status_reset` | `00:00` | `lib_files.reset_daily_status()` | Cycles EDGAR counters (today $\rightarrow$ yesterday, today $= 0$), resets fundamental flag to `False`, resets all cron event statuses to `Scheduled`/`Standby`. |
| `sec_ticker_cik_map` | `03:15` | `lib_edgar.update_ticker_cik_map()` | Fetches official SEC Ticker-to-CIK mapping JSON. |
| `sec_rss_filings` | `03:20` | `lib_edgar.detect_todays_filing_symbols()` | Scans SEC RSS feed for 10-K, 10-Q, 8-K filings from yesterday, saves `universes/todays_filing_symbols.json`. |
| `sec_xbrl_facts` | `03:25` | `lib_edgar.update_current_edgar_data_file()` | Downloads raw XBRL company facts into `data/current/current_edgar_data.parquet`. |
| `daily_fundamentals` | `04:00` | `dm.save_fVar_data()` & `dm.save_corporate_actions_for_day()` | Pulls Schwab fundamentals & corporate actions (with inline retries) into `fundamentals_1d.parquet` and `corporate_actions_all.parquet`. |
| `quote_ingestion` | Continuous (5m) | `dm.save_qVar_data(date, time)` | Pulls Schwab level-1 quote snapshots across `u00` into `data/staging/` (+ EOD `bars_1d.parquet` snapshot). |
| `universe_regeneration` | `23:30` | `UM.regen_csv('u00')`, `dm.add_db_day_shell()`, `dm.backfill_missing_days_and_corporate_actions()` | Re-evaluates TradingView filters, records `universe_1d.parquet`, and backfills missing days/new symbols. |
| `staging_compaction` | `23:40` | `dm.compact_staging_days()` | Compacts completed 5m staging folders into daily Zstd Parquet files. |
| `monthly_compaction` | `23:45` | `dm.compact_month()` | Compacts current and previous month slices into sorted Zstd Parquet archives + `SHA256SUMS`. |
| `daily_notification` | `23:55` | `lib_notifications.send_daily_notification()` | Checks Schwab refresh token expiration and sends Ntfy push alert. |

---

## 6. State Management & `status.json` Schema

`status.json` is updated atomically using temporary file replacement (`os.replace` / `Path.replace`) to prevent concurrency races with the web interface.

```json
{
    "last_qvar_pull_time": "2026-08-15 23:45",
    "hot_db_symbols_count": 10441,
    "u00_symbols_count": 9911,
    "u00_asset_breakdown": {
        "stocks": 5630,
        "funds": 4281
    },
    "fundamental_data_pulled_today": false,
    "hot_db_disk_size_mb": 3203.85,
    "hot_db_active_days_count": 182,
    "edgar_filings_symbols_yesterday": 75,
    "edgar_filings_symbols_today": 0,
    "cron_status": {
        "daily_status_reset": "Completed",
        "sec_ticker_cik_map": "Completed",
        "sec_rss_filings": "Scheduled",
        "sec_xbrl_facts": "Scheduled",
        "daily_fundamentals": "Scheduled",
        "fundamental_retry": "Standby",
        "universe_regeneration": "Completed",
        "retention_trim": "Scheduled",
        "monthly_cold_backup": "Scheduled",
        "daily_notification": "Scheduled"
    },
    "last_updated_at": "2026-08-15T23:45:02.123456"
}
```

---

## 7. Data Variables Reference

### Quote Variables (`qVar` — 36 Fields)
```python
quote_fields = [
    'reference.htbRate', 'reference.htbQuantity',
    'extended.askPrice', 'extended.askSize', 'extended.bidPrice', 'extended.bidSize',
    'extended.lastPrice', 'extended.lastSize', 'extended.tradeTime', 'extended.totalVolume',
    'extended.quoteTime', 'extended.mark',
    'quote.askPrice', 'quote.askSize', 'quote.askTime',
    'quote.bidPrice', 'quote.bidSize', 'quote.bidTime',
    'quote.lastPrice', 'quote.lastSize', 'quote.tradeTime',
    'quote.totalVolume', 'quote.quoteTime', 'quote.mark',
    'quote.52WeekHigh', 'quote.52WeekLow', 'quote.highPrice', 'quote.lowPrice',
    'quote.markChange', 'quote.markPercentChange', 'quote.openPrice',
    'quote.netChange', 'quote.netPercentChange', 'quote.securityStatus',
    'quote.postMarketChange', 'quote.postMarketPercentChange'
]
```

### Fundamental & Corporate Action Variables (`fVar` — 76 Fields)
```python
fundamental_fields = [
    'assetSubType', 'ssid', 'reference.exchange',
    'fundamental.avg10DaysVolume', 'fundamental.avg1YearVolume',
    'fundamental.declarationDate', 'fundamental.divAmount', 'fundamental.divYield',
    'fundamental.divExDate', 'fundamental.divFreq', 'fundamental.divPayDate',
    'fundamental.divPayAmount', 'fundamental.eps', 'fundamental.lastEarningsDate',
    'fundamental.nextDivExDate', 'fundamental.nextDivPayDate', 'fundamental.peRatio',
    'fundamental.fundLeverageFactor', 'quote.closePrice',
    'corporate.splitRatio', 'corporate.divAmount',
    'fundamental.filingDate', 'fundamental.periodEndDate',
    'fundamental.revenue', 'fundamental.costOfGoodsSold', 'fundamental.grossProfit',
    'fundamental.operatingExpenses', 'fundamental.researchAndDevelopment',
    'fundamental.sellingGeneralAdmin', 'fundamental.operatingIncome',
    'fundamental.interestExpense', 'fundamental.pretaxIncome',
    'fundamental.incomeTaxExpense', 'fundamental.netIncome',
    'fundamental.depreciationAmortization', 'fundamental.ebitda',
    'fundamental.epsBasic', 'fundamental.epsDiluted', 'fundamental.sharesDiluted',
    'fundamental.cashAndEquivalents', 'fundamental.shortTermInvestments',
    'fundamental.accountsReceivable', 'fundamental.inventory',
    'fundamental.currentAssets', 'fundamental.ppAndENet', 'fundamental.goodwill',
    'fundamental.intangibleAssets', 'fundamental.nonCurrentAssets',
    'fundamental.totalAssets', 'fundamental.accountsPayable',
    'fundamental.shortTermDebt', 'fundamental.currentLiabilities',
    'fundamental.longTermDebt', 'fundamental.nonCurrentLiabilities',
    'fundamental.totalLiabilities', 'fundamental.commonStock',
    'fundamental.retainedEarnings', 'fundamental.stockholdersEquity',
    'fundamental.netDebt', 'fundamental.operatingCashFlow',
    'fundamental.capitalExpenditures', 'fundamental.freeCashFlow',
    'fundamental.investingCashFlow', 'fundamental.financingCashFlow',
    'fundamental.dividendsPaid', 'fundamental.shareRepurchases',
    'fundamental.debtIssuance', 'fundamental.debtRepayment',
    'fundamental.netChangeInCash', 'fundamental.grossMargin',
    'fundamental.operatingMargin', 'fundamental.profitMargin',
    'fundamental.roe', 'fundamental.roa',
    'fundamental.currentRatio', 'fundamental.quickRatio', 'fundamental.debtToEquity'
]
```

---

## 8. Agent Operational Protocol & Pair Programming Guidelines

1. **Explicit Rationale for Unsolicited / Auxiliary Edits**:
   - Whenever an agent makes edits, refactors code, introduces new helpers, or modifies files not explicitly requested by the user, the agent **MUST** explicitly explain what it is doing and provide the clear technical rationale before or alongside making the change.
2. **Blast Radius & Multi-Agent Impact Checks**:
   - Before executing non-trivial architectural changes, refactors, schema modifications, or method signature updates, the agent **MUST** proactively perform an impact analysis (launching sub-agents where appropriate) to evaluate potential side-effects or regressions across the entire codebase (e.g. database layers, web routes, background cron pipelines, and unit test suites).
3. **Atomic Parquet Writing**:
   - Write Parquet files via `lib_parquet.atomic_write_parquet()` (temporary file write + `os.replace`) and keep `SHA256SUMS` manifests updated on monthly/historic directories.
4. **Testing Before Commits**:
   - Always run the full test suite with:
     ```bash
     python3 -m unittest discover unittests
     ```
   - Verify web interface routes (`/`, `/database`, `/logs`, `/settings`, `/api/diagnostics/ping`) return `200 OK`.
