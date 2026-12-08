# Gills Quant Engine — Global Design Decisions (GDD)

Authoritative architectural rules for all modules, scripts, UI, and coding agents.

---

## 1. Two Distinct Data Stores: `5m` Intraday vs. `1d` Historic Daily

Never conflate 5-minute intraday quote storage with multi-decade daily bar history.

| Aspect | `5m` Intraday Store | `1d` Historic Daily Store |
| :--- | :--- | :--- |
| **Directory** | `data/staging/YYYY-MM-DD/` → `data/months/YYYY-MM/` | `data/historic_daily/` |
| **Files** | `quotes_5m.parquet`, `fundamentals_1d.parquet`, `universe_1d.parquet`, `edgar_filings.parquet`, `corporate_actions.parquet` | `bars_1d.parquet`, `corporate_actions_all.parquet`, `edgar_filings_all.parquet` |
| **Capture Cadence** | 24/7 every 5 minutes (`288` bars/day), captured live since `2025-09` | 1 bar per NYSE trading day (`~20–30` years: `2006`–present) |
| **Price Basis** | Raw live Schwab level-1 quotes (`quote.mark`, `bidPrice`, etc.) | Actual unadjusted as-traded OHLCV (`open`, `high`, `low`, `close`, `volume`), adjusted dynamically at read time (`none`, `split`, `total_return`) |
| **Survivorship Bias** | **Naturally survivorship-bias-free.** Each 5m snapshot only records tickers that were active members of `u00` at that exact timestamp. Looping over 5m data automatically respects historical universe membership. | **NOT survivorship-bias-free by itself.** `bars_1d.parquet` contains full multi-decade history for every seeded ticker, including years before it met `u00` liquidity/exchange rules. Backtests/research on `1d` data **must** apply explicit inclusion checks (e.g., `universe_1d.parquet` join for recent dates or dynamic price/volume/dollar-volume filters). |
| **Access APIs** | `quotes()`, `panel(..., freq=...)` | `bars_1d()`, `panel_1d()` |

**API Guardrail**: Intraday `5m` methods (`quotes()`, `panel()`) reject daily/multi-day frequencies such as `'1d'`, `'1w'`, `'1mo'` with a `ValueError`. To sample a specific intraday timestamp (e.g. `16:00` ET), use `start_time='16:00', end_time='16:00'`; for historic daily OHLCV, use `bars_1d()` / `panel_1d()`.

---

## 2. No Hot/Cold Split or Fixed Retention Window

- There is **no** Zarr `hot/` vs. `cold/` split and **no** global 180-day retention trimming.
- All monthly Parquet directories (`data/months/YYYY-MM/`) are permanently retained and pruned directly via `day` predicates.
- **Rolling windows & moving averages**: Never rely on a global default "hot" window. Every rolling indicator, lookback, or query must specify its own explicit lookback or `[start, end]` range.

---

## 3. Polars Frequency Notation Standard

- All `freq` and duration parameters across the codebase must follow **Polars duration string notation**:
  - Minutes / Hours (for `5m` intraday resampling): `"5m"`, `"10m"`, `"15m"`, `"20m"`, `"30m"`, `"1h"`, `"2h"`, `"4h"`, etc. (parsed as `(\d+)(m|h)` in multiples of `5m`).
  - Days / Weeks / Months / Years (for daily/historic operations or display): `"1d"`, `"1w"`, `"1mo"`, `"1y"`.
- Avoid legacy aliases (`"5min"`, `"daily"`, `"day"`, `"60m"`) in new code and documentation.

---

## 4. `asset_type` Standardization

- The parameter name for asset-class filtering is **always** `asset_type`.
- Canonical values: `Literal["all", "stocks", "funds"] = "all"` (normalizing singular `"stock"` / `"fund"` if passed, and raising `ValueError` on unknown values).
- **Keep `asset_type`, `asset_subtype`, and `universe` separate**:
  - `asset_type` (`"all"`, `"stocks"`, `"funds"`): high-level asset class (maps to `universe_1d.parquet` `type` `'stock'` / `'fund'`).
  - `asset_subtype`: granular Schwab classification (`COE`, `ADR`, `ETF`, `ETN`, `CEF`, `PRF`, `UIT`, etc.) stored in `fundamentals_1d.parquet`.
  - Future custom universes (`universe="sp500"`, or dynamic liquidity filters like 30d avg volume `< 1M`) remain orthogonal to `asset_type`.

---

## 5. Intraday Time Filtering (`rth` + `start_time` / `end_time`)

- Use `rth: bool = True` (default `True` on `panel()`/`wide()`, `False` on raw `quotes()`) alongside optional `start_time: str | None = None` and `end_time: str | None = None` (`HH:MM` ET).
- **Precedence rule**:
  - When `rth=True`, filter to NYSE trading days (`weekday <= 5` / `lib_time`) and default clock bounds `09:30`–`16:00` ET.
  - When `start_time` and/or `end_time` are explicitly provided (e.g. `start_time="12:00", end_time="15:00"`), they **override** the `09:30` / `16:00` clock bounds while preserving `rth=True` trading-day filtering.

---

## 6. Data Layer Architecture

- **Write / Storage / Inventory (`DataManager`)**: Ingestion (`save_qVar_data`, `save_fVar_data`), compaction (`compact_staging_days`, `compact_month`), backfill, and storage inventory (`available_days(freq='5m'|'1d')`, `available_idents(...)`, `get_lakehouse_disk_size_mb()`).
- **Read / Query (`DataReader` / `db`)**: Pure columnar & matrix reader returning Polars `DataFrame`s for single-table reads and `Panel` for multi-variable aligned tensors.
- **Matrix Container (`Panel`)**: Single aligned `(T, N)` container with `.to_polars()`, `.to_pandas()`, `.to_numpy()`, `.slice_window()`, and lazy `.to_xarray()`.
- **Backtesting (`Backtester` + `BacktestDataContext`)**: Zero-copy NumPy cursor over `Panel` + boolean `UniverseMask` (strict zero-lookahead `<= t_idx`).

---

## 7. Known Data Caveats & Guardrails

Keep these vendor/table quirks in mind in all research, notebooks, and production strategies:

1. **`bars_1d.parquet` vendor artifacts & self-verifying unadjustment (`schwab_hist_unadj`)**:
   - `unadjust_schwab_daily_candles()` self-verifies both splits (skipping rare splits Schwab left raw/unadjusted across `ex_date`) and special cash dividends (`SC` or large US `CD`, adding them back across prior history/splits only when verified by overnight-gap continuity so unadjusted payouts and foreign-currency outliers are untouched).
   - A one-time audit repair on `data/historic_daily/bars_1d.parquet` undid 118 over-applied splits, restored 120 Schwab-subtracted special-dividend series (e.g. `COST` back to exact `$38.44` on `2009-03-09`), and dropped legacy zero-close rows; ~29k residual pre-rename/spin-off `close <= 0` rows (e.g. `GEN`/`NLOK`, `TPL`) remain in cold vendor history and are masked to `NaN` when querying with `clean=True` (default on `panel()`/`panel_1d()`). Always guard custom scans with `(close > 0)`.
2. **Schwab `fundamental.fundLeverageFactor` is stored in percent**:
   - `100.0` means **1x unleveraged** (e.g., `SPY`, `QQQ`), `300.0` means **3x**, `-300.0` means **-3x**, and `0.0` is reported for equities (`AAPL`, `MSFT`). Divide by `100.0` when `abs(val) >= 50.0` for display as leverage multiple.
3. **`edgar_filings` comparative `period_end` rows per accession (`accn`)**:
   - XBRL company-facts extraction emits multiple comparative `period_end` rows under the same `(ident, accn, filed_date)` (e.g. current quarter plus prior-year comparative quarter/balance-sheet snapshot).
   - Always deduplicate or take the latest `period_end` per `(ident, filed_date)` (or use `db.panel_1d()` / `join_asof(..., strategy='backward')` ordered by `(filed_date, period_end)`) so point-in-time joins never multiply rows or pull blank prior-year comparatives.
4. **5m Intraday vs. 1d Historic Survivorship Rules**:
   - Looping directly over `5m` data (`quotes()`, `panel()`) only sees active `u00` tickers at that timestamp (survivorship-bias-free).
   - Looping over `1d` historic data (`bars_1d()`, `panel_1d()`) requires explicit point-in-time inclusion masks (`universe_1d` or `DynamicFilter` price/liquidity/market-cap rules).
