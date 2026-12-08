# Gills Quant Engine (`@ Gill-01`) Documentation

Welcome to the complete technical documentation and live API reference for the **Gills Quant Engine**.

---

## Core Architecture at a Glance

The engine is organized into two decoupled layers with strict file-naming conventions (`UpperCase` for stateful/driver engines, `lib_*` for pure domain utility libraries):

| Layer | Key Modules | Purpose |
| :--- | :--- | :--- |
| **Unified Parquet Lakehouse (`logic/`)** | `DataReader` (`DR`, `Panel`), `DataManager`, `UniverseManager`, `lib_schemas`, `lib_parquet`, `lib_edgar`, `lib_dynamic_filters`, `lib_plots` | Atomic 5-minute Schwab level-1 staging, self-contained monthly Zstd Parquet archives (`SHA256SUMS`), 20-year unadjusted daily OHLCV (`data/historic_daily/`), ~18-year point-in-time SEC EDGAR (`Q` & `FY`), canonical schemas/types (`lib_schemas`), and lazy-by-default columnar/matrix readers. |
| **Strategy & Execution (`strategies/`)** | `StrategiesBase`, `TradingDataClasses`, `Backtester`, `ExecutionBridge`, `LiveExecutionLoop`, `StrategyLedger`, `gill_01_paper_runner` | Write-once-run-anywhere quantitative alpha framework supporting array-backed backtesting, Alpaca paper trading, and live Schwab execution with virtual sub-portfolio attribution. |
| **Control Portal (`interface/` & `scripts/`)** | `gill_01_master.py`, `seed_20y_history.py`, `interface/app.py`, `token-server.py` | 5-minute cron orchestrator, courtesy-yielding historical seeder, OAuth token hub, and live Flask diagnostics portal. |

---

## 60-Second Data Quickstart

```python
from logic.DataReader import DR
from logic.lib_dynamic_filters import DF, F

# 1. Single-variable 5m intraday Panel -> NumPy / Polars / Pandas / xarray
mark_p = DR.build_panel_5m(
    "quote.mark",
    start="2026-08-24",
    end="2026-08-28",
    idents=["AAPL", "MSFT", "NVDA"],
    rth=True,
)
arr = mark_p.to_numpy()     # (n_timestamps, n_symbols) float64 ndarray
df_pl = mark_p.to_polars()  # Polars DataFrame with 'ts' + ticker columns

# 2. Multi-variable aligned 5m + 1d Schwab + TradingView + PIT SEC EDGAR panel
panel = DR.build_panel_5m(
    ["quote.mark", "bar_volume_5m", "fundamental.peRatio", "sector", "fundamental.revenue"],
    start="2026-08-24",
    end="2026-08-28",
    idents=["AAPL", "MSFT", "NVDA"],
    freq="15m",
    rth=True,
    start_time="10:00",
    end_time="15:30",
)
dollar_vol = panel["quote.mark"] * panel["bar_volume_5m"]

# 3. 20-year historic daily OHLCV + 18-year point-in-time SEC EDGAR fundamentals
daily = DR.build_panel_1d_historic(
    ["close", "volume", "fundamental.revenue", "fundamental.roe"],
    start="2010-01-01",
    idents=["AAPL", "MSFT"],
    asset_type="stocks",
    adjust="total_return",  # 'none' (actual tape) | 'split' | 'total_return'
    edgar_period="Q",       # 'Q' (3m standalone)  | 'FY' (12m annual)
)

# 4. Zero-lookahead UniverseMask compiled directly against a Panel
screen = (
    DF.daily()
    .where(F("close") >= 5.0)
    .top_n(by=F("close") * F("volume"), n=50)
)
mask = screen.compile(daily)
```

---

## Common Recipes

```python
import numpy as np
import polars as pl
from logic.DataReader import DR

# A. 1-Year Total-Return Daily Log/Simple Returns (Top 500 Stocks)
u_latest = DR.return_tradingview_1d(start="2026-12-01", asset_type="stocks", fmt="polars").sort(["day", "market_cap_basic"], descending=[False, True])
top500 = u_latest.filter(pl.col("day") == pl.col("day").max()).head(500)["ident"].to_list()
p1d = DR.build_panel_1d_historic(["close", "volume"], start="2025-12-01", idents=top500, adjust="total_return")
close = p1d.to_numpy("close")
valid = (close[1:] > 0) & (close[:-1] > 0)  # Guard against vendor <= 0 prices
ret_1d = np.where(valid, close[1:] / close[:-1] - 1.0, np.nan)

# B. 5m RTH Panel with Custom Intraday Window (10:00 - 15:30 ET)
p5m = DR.build_panel_5m("quote.mark", start="2026-12-01", idents=["SPY", "QQQ"], freq="15m", rth=True, start_time="10:00", end_time="15:30")

# C. Clean Point-in-Time EDGAR Snapshot per (ident, filed_date) (lazy-loaded & collected)
edgar_q = (
    DR.return_edgar(ident=["AAPL", "MSFT"], period_type="Q", use_all_history=True)
    .sort(["ident", "filed_date", "period_end"])
    .group_by(["ident", "filed_date"], maintain_order=True)
    .last()
    .collect()
)
```

---

## Where to Go Next

- **[Global Design Decisions (GDD)](GDD.md)**: Authoritative rules on `5m` vs `1d` stores, survivorship bias, Polars frequency notation, `asset_type`, and `rth` + `start_time`/`end_time`.
- **[Data Inspection & Parameter Guide](Data_Guide_and_Reference.ipynb)**: Interactive Jupyter notebook documenting schema columns and examples.
- **[Lakehouse & Cron Architecture](PROJECT_GUIDE.md)**: Complete directory layout, cron schedule (`00:00`–`23:55`), `status.json` schema, and `46` `qVar` / `83` `fVar` dictionaries.
- **[API Reference — `DataReader` & `Panel`](api/data_reader.md)**, **[`DataManager`](api/data_manager.md)**, and **[`Backtester`](api/backtester.md)**: Live auto-generated signatures, type annotations, and expandable Python source code.

---

## Rebuilding Documentation

Whenever docstrings, notebooks, or Markdown files are updated, rebuild the static site served at `/docs` with:

```bash
.venv/bin/mkdocs build
```
Or launch a live-reloading preview server during development:

```bash
.venv/bin/mkdocs serve -a 127.0.0.1:8001
```
