# Web Portal & Diagnostics REST API (`interface/`)

The Flask control portal (`interface/app.py`, `interface/pages.py`, `interface/api.py`) provides real-time operational monitoring, Parquet Lakehouse coverage inspection, paper trading telemetry, log tailing, and embedded static documentation (`/docs/`).

---

## Page Routes (`interface/pages.py`)

| Route | View Function | Description |
| :--- | :--- | :--- |
| `/` | `home()` | Live operational status matrix, Schwab OAuth refresh token countdown (read-only SQLite check), `u00` asset breakdown, and Lakehouse disk/day metrics. |
| `/paper` | `paper_trading()` | Alpaca paper trading attribution dashboard, virtual sub-portfolio equity curves, open positions, and recent trade fills. |
| `/dashboard` | `dashboard()` | Interactive symbol/metric explorer across historical and active dates. |
| `/database` | `database()` | Unified Parquet Lakehouse coverage breakdown (`staging/`, `months/`, `historic_daily/`), missing vs. inactive NaN diagnostics, and ticker explorer. |
| `/logs` | `logs()` | Bounded tail viewer (`lib_logs.py`) for `temp_cron_log.log`, `symbol_errors`, `category_errors`, `universe_change`, and `paper_log.log`. |
| `/settings` | `settings()` | Theme customization and interactive diagnostics ping controls. |
| `/docs/` | `docs_site()` | Serves the compiled MkDocs static documentation site (`interface/cache/docs_site/`). |

---

## JSON API Endpoints (`interface/api.py` & `interface/pages.py`)

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /api/diagnostics/ping` | Non-destructive connectivity & latency health check across Schwab, Alpaca, and Lakehouse storage. |
| `GET /api/get-last-pull` | Returns the latest 5-minute quote snapshot (`data/staging/latest.parquet`) formatted as JSON. |
| `GET /api/ticker/<symbol>?range=1Y` | Returns 8 asset-type-specific metrics (stock vs. fund/ETF) and price chart (`5m Intraday` for `1D`/`5D`/`1M`, `1d Historic Daily` for `6M`/`1Y`/`5Y`/`ALL`). Supports `/` tickers such as `BRK/B`. |
| `GET /api/paper/stats` | Returns live multi-strategy paper trading attribution and telemetry statistics. |
| `POST /api/logs/clear-cron-log` | Atomically truncates `logs/temp_cron_log.log` via temporary file replacement (`POST` only). |
