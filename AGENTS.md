# Gills Quant Engine — Agent Guide

Lean operating guide for coding agents. Keep context small, edits minimal, and changes committed.

## 1. Context & Token Discipline (READ THIS FIRST)
- **Global Design Decisions**: Read [GDD.md](GDD.md) for authoritative rules on `5m` vs `1d` stores, Polars frequency notation, `asset_type`, `rth` + `start_time`/`end_time`, and data architecture.
- **Search before reading**: Locate symbols with `grep -rn` (`--exclude-dir={.venv,.git,data,logs,interface/cache}`) before calling `read_file`. Read only the needed `StartLine..EndLine` slice (<150 lines). Never read large modules (`lib_parquet.py`, `DataReader.py`, `DataManager.py`, `lib_edgar.py`) in full.
- **Skip heavy docs/data**: Do NOT read `docs/`, `data/`, or `logs/` unless the task specifically targets them. Inspect logs with `tail -n 100` and Parquet files with `.schema` / `.head(5)` only.
- **No broad exploration**: Use the map below to jump straight to the target file.

## 2. Repo Map (Where Everything Lives)
- `scripts/gill_01_master.py`: Single-file cron/daemon loop (`--daemon` via `gills_quant_master.service`).
- `logic/` Drivers (`UpperCase`):
  - `DataReader.py` (`DR`, `DataReader`, `Panel`): Pure static Parquet Lakehouse reader (`return_schwab_5m()`, `return_schwab_1d()`, `return_schwab_1d_historic()`, `return_tradingview_1d()`, `return_edgar()`, `return_actions()`, `return_latest_schwab_5m()`, `build_panel_5m()`, `build_panel_1d()`, `build_panel_1d_historic()`, `price()`).
  - `DataManager.py`: 5m tick ingestion, fundamentals, corporate actions, compaction, gap backfill, inventory (`available_days('5m'|'1d')`, `available_idents()`).
  - `UniverseManager.py`: TradingView scanner -> `universes/u00.csv` & `universe_1d.parquet`.
- `logic/` Pure Libraries (`lib_*`):
  - `lib_schemas.py` (canonical Parquet schemas, column sets, & `Literal`/union type aliases), `lib_parquet.py` (atomic Zstd Parquet + `SHA256SUMS`), `lib_edgar.py` (SEC EFTS/RSS/XBRL), `lib_clients.py` (Schwab/Alpaca/Polygon + OAuth SQLite helpers), `lib_files.py` (`get_config`, `status.json`, `run_daily`, `run_bg`), `lib_time.py` (`XNYS` NYSE calendar, ET helpers), `lib_notifications.py` (Ntfy cooldowns + Healthchecks), `lib_dynamic_filters.py` (`DynamicFilter`, `F`, `UniverseMask`), `lib_plots.py`.
- `interface/`: Flask portal (`app.py`, `pages.py`, `api.py`, `libs/`, `templates/`). UI/docs caches belong strictly in `interface/cache/` (never in `data/`).
- `mobile_app/backend/`: Tailscale FastAPI token sync (`gills_quant_mobile.service`).
- `strategies/`: `StrategiesBase.py`, `Backtester.py`, `ExecutionBridge.py`, `StrategyLedger.py`, `gill_01_paper_runner.py`, `implementations/`.
- `data/`: `staging/`, `months/YYYY-MM/`, `historic_daily/`, `reference/`, `paper/`. **Do NOT touch `data/hot/` or `data/cold/` unless explicitly asked.**
- `secrets/` (git-ignored): `config.json` (IPs, ports, Ntfy/Healthchecks), `keys.json`, `tokens.db`. Never print or commit secrets.

## 3. Design & Operational Rules
- **Keep user-facing code simple**: Plain top-to-bottom Python (`DR.price(...)`, `run_daily(...)`, `send_ntfy_cooldown(...)`). No magic `ctx` wrappers, no extra folders. Tuck heavy plumbing inside `logic/lib_*`.
- **No `data/` clutter**: Dashboard/docs caches go in `interface/cache/` only.
- **24/7 quote ingestion**: Keep 5m quote collection running 24/7; use `lib_time.py` (`XNYS`) for market-hours/trading-day logic.
- **Explain auxiliary edits**: Briefly state the rationale for any unrequested/helper edits.
- **Always commit and sync to GitHub**: Before finishing a task that modifies tracked files, verify `git status` (no secrets/caches), `git commit` with a clear message, and `git push` to sync with GitHub.

## 4. Verification Commands
- **Unit tests** (run after edits):
  ```bash
  POLARS_MAX_THREADS=4 .venv/bin/python -m unittest discover unittests
  ```
- **Single test file** (fast iteration):
  ```bash
  POLARS_MAX_THREADS=4 .venv/bin/python -m unittest unittests/test_<Name>.py
  ```
- **Portal route check** (avoid `pkill`; test in-process via `app.test_client()`):
  Verify `/`, `/database`, `/logs`, `/settings`, `/api/diagnostics/ping`, `/docs/` return `200 OK`.
- **Docs rebuild** (only when `logic/` or `strategies/` public APIs/docstrings change):
  ```bash
  NO_MKDOCS_2_WARNING=1 JUPYTER_PLATFORM_DIRS=1 .venv/bin/mkdocs build
  ```
- **Live services** (system-level `systemd`): `gills_quant_master.service`, `gills_quant.service`, `gills_quant_mobile.service`. Note if a `systemctl restart` is needed after code edits.
