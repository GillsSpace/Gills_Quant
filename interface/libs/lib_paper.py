import os
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import polars as pl

from logic.lib_clients import create_client_alpaca_trading
from strategies.gill_01_paper_runner import get_paper_runner

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TELEMETRY_CSV = BASE_DIR / "data" / "paper" / "execution_telemetry.csv"
PAPER_LOG_FILE = BASE_DIR / "logs" / "paper_log.log"


def get_paper_trading_summary() -> Dict[str, Any]:
    """
    Fetches real-time paper trading account status, open positions, strategy stats,
    and aggregate execution telemetry.
    """
    summary: Dict[str, Any] = {
        "connected": False,
        "account_id": "N/A",
        "base_capital": 2500.0,
        "virtual_equity": 2500.0,
        "virtual_cash": 2500.0,
        "virtual_buying_power": 5000.0,
        "gross_exposure": 0.0,
        "gross_leverage": 0.0,
        "unrealized_pnl": 0.0,
        "unrealized_pnl_pct": 0.0,
        "realized_pnl_estimate": 0.0,
        "circuit_breaker_tier": "TIER 0 - NORMAL",
        "circuit_breaker_status": "NORMAL (Full Sizing Enabled)",
        "circuit_breaker_color": "var(--accent-emerald)",
        "open_positions": [],
        "open_positions_count": 0,
        "strategies": [],
        "telemetry_stats": {
            "total_orders": 0,
            "avg_spread_capture_pct": 0.0,
            "avg_slippage_bps": 0.0,
            "total_price_improvement": 0.0,
        },
        "recent_telemetry": [],
        "recent_logs": [],
    }

    # 1. Fetch live Alpaca Paper Account & Positions
    total_realized_from_ledger = 0.0
    try:
        from strategies.StrategyLedger import get_strategy_ledger
        ledger = get_strategy_ledger()
        ledger.load_state()  # Always read fresh state from disk
        ledger_dict = ledger.to_dict()
        for sub_dict in ledger_dict.values():
            total_realized_from_ledger += float(sub_dict.get("realized_pnl", 0.0))
    except Exception:
        ledger_dict = {}

    try:
        client = create_client_alpaca_trading(paper=True)
        if client:
            account = client.get_account()
            summary["connected"] = True
            summary["account_id"] = str(account.id)

            # Daily movement reported by Alpaca ($99,977.25 vs $99,984.37 = -$7.12)
            alpaca_equity = float(account.equity)
            alpaca_last_equity = float(account.last_equity) if account.last_equity else alpaca_equity
            daily_movement = alpaca_equity - alpaca_last_equity
            summary["alpaca_daily_movement"] = round(daily_movement, 2)

            alpaca_positions = client.get_all_positions()
            total_open_mkt = 0.0
            total_unrealized = 0.0
            total_gross = 0.0
            positions_list = []

            for p in alpaca_positions:
                sym = p.symbol
                qty = float(p.qty)
                avg_entry = float(p.avg_entry_price)
                curr_price = float(p.current_price)
                mkt_val = float(p.market_value)
                unrealized = float(p.unrealized_pl)
                unrealized_pct = float(p.unrealized_plpc) * 100.0
                side = "LONG" if qty > 0 else "SHORT"

                total_open_mkt += mkt_val
                total_gross += abs(mkt_val)
                total_unrealized += unrealized

                positions_list.append({
                    "symbol": sym,
                    "side": side,
                    "shares": abs(int(qty)),
                    "avg_entry_price": round(avg_entry, 2),
                    "current_price": round(curr_price, 2),
                    "market_value": round(mkt_val, 2),
                    "unrealized_pnl": round(unrealized, 2),
                    "unrealized_pnl_pct": round(unrealized_pct, 2),
                    "weight_pct": 0.0,
                })

            # Reconcile strategy sub-portfolios with live broker ground truth
            try:
                quotes_map = {p.symbol: {"mark": float(p.current_price)} for p in alpaca_positions}
                ledger.reconcile_with_broker(alpaca_positions, quotes_map)
                ledger_dict = ledger.to_dict()
            except Exception:
                pass

            # Exact realized P&L: fallback to Alpaca daily movement minus unrealized if ledger is fresh
            realized_pnl = total_realized_from_ledger
            if realized_pnl == 0.0 and abs(daily_movement) > 0:
                realized_pnl = daily_movement - total_unrealized

            # Virtual sub-account equity bounded to $2,500 base allocation
            virtual_eq = 2500.0 + realized_pnl + total_unrealized
            virtual_c = max(0.0, virtual_eq - total_open_mkt)
            virtual_bp = max(0.0, (virtual_eq * 2.0) - total_gross)
            leverage = (total_gross / virtual_eq) if virtual_eq > 0 else 0.0

            for pos in positions_list:
                pos["weight_pct"] = round((pos["market_value"] / virtual_eq * 100.0), 1) if virtual_eq > 0 else 0.0

            summary["virtual_equity"] = round(virtual_eq, 2)
            summary["virtual_cash"] = round(virtual_c, 2)
            summary["virtual_buying_power"] = round(virtual_bp, 2)
            summary["gross_exposure"] = round(total_gross, 2)
            summary["gross_leverage"] = round(leverage, 2)
            summary["realized_pnl_estimate"] = round(realized_pnl, 2)
            summary["unrealized_pnl"] = round(total_unrealized, 2)
            summary["unrealized_pnl_pct"] = round((total_unrealized / 2500.0 * 100.0), 2)
            summary["total_pnl"] = round(realized_pnl + total_unrealized, 2)
            summary["total_pnl_pct"] = round(((realized_pnl + total_unrealized) / 2500.0 * 100.0), 2)
            summary["open_positions"] = positions_list
            summary["open_positions_count"] = len(positions_list)

            # Circuit breaker tier assessment
            drawdown_pct = ((virtual_eq - 2500.0) / 2500.0) * 100.0
            if drawdown_pct <= -5.0:
                summary["circuit_breaker_tier"] = "TIER 3 - EMERGENCY"
                summary["circuit_breaker_status"] = "EMERGENCY HALT (All Positions Liquidated)"
                summary["circuit_breaker_color"] = "#ef4444"
            elif drawdown_pct <= -3.0:
                summary["circuit_breaker_tier"] = "TIER 2 - HARD HALT"
                summary["circuit_breaker_status"] = "HARD HALT (Entries Blocked, Exits Only)"
                summary["circuit_breaker_color"] = "var(--accent-gold)"
            elif drawdown_pct <= -1.5:
                summary["circuit_breaker_tier"] = "TIER 1 - WARNING"
                summary["circuit_breaker_status"] = "WARNING (50% Sizing Reduction Active)"
                summary["circuit_breaker_color"] = "var(--accent-gold)"

    except Exception as e:
        summary["error"] = str(e)

    # 2. Strategy Configurations & Multi-Strategy Performance Attribution
    mr_sub = ledger_dict.get("CrossSectionalMR_30m", {})
    orb_sub = ledger_dict.get("ORB_RVOL_Intraday", {})

    summary["strategies"] = [
        {
            "name": "Cross-Sectional Residual Mean Reversion",
            "code": "CrossSectionalMR_30m",
            "timeframe": "30-Min Bars",
            "cadence_label": "Swing / Mean Reversion",
            "status": "Active (Streaming)",
            "status_color": "var(--accent-emerald)",
            "allocation_pct": "50% ($1,250)",
            "max_pos_weight": "15% ($375)",
            "universe_count": 12,
            "virtual_equity": float(mr_sub.get("total_equity", 1250.0)),
            "realized_pnl": float(mr_sub.get("realized_pnl", 0.0)),
            "unrealized_pnl": float(mr_sub.get("unrealized_pnl", 0.0)),
            "return_pct": float(mr_sub.get("return_pct", 0.0)),
            "win_rate_pct": float(mr_sub.get("win_rate_pct", 0.0)),
            "profit_factor": float(mr_sub.get("profit_factor", 1.0)),
            "total_trades": int(mr_sub.get("total_trades", 0)),
            "open_positions": mr_sub.get("open_positions", []),
            "recent_trades": mr_sub.get("recent_trades", []),
            "description": "Calculates 20-period cross-sectional residual Z-scores and 14-period RSI to capture intra-day overextension and reversion.",
            "rules": [
                "Long Entry: Z-Score ≤ -1.5 & RSI ≤ 35",
                "Short Entry: Z-Score ≥ +1.5 & RSI ≥ 65",
                "Exit Condition: |Z-Score| ≤ 0.5 or TP/SL hit",
                "Protection: 3.0x ATR Take-Profit, 2.0x ATR Stop-Loss",
            ]
        },
        {
            "name": "Intraday Opening Range Breakout & RVOL",
            "code": "ORB_RVOL_Intraday",
            "timeframe": "5-Min Bars",
            "cadence_label": "High-Frequency Intraday",
            "status": "Active (Streaming)",
            "status_color": "var(--accent-emerald)",
            "allocation_pct": "50% ($1,250)",
            "max_pos_weight": "15% ($375)",
            "universe_count": 12,
            "virtual_equity": float(orb_sub.get("total_equity", 1250.0)),
            "realized_pnl": float(orb_sub.get("realized_pnl", 0.0)),
            "unrealized_pnl": float(orb_sub.get("unrealized_pnl", 0.0)),
            "return_pct": float(orb_sub.get("return_pct", 0.0)),
            "win_rate_pct": float(orb_sub.get("win_rate_pct", 0.0)),
            "profit_factor": float(orb_sub.get("profit_factor", 1.0)),
            "total_trades": int(orb_sub.get("total_trades", 0)),
            "open_positions": orb_sub.get("open_positions", []),
            "recent_trades": orb_sub.get("recent_trades", []),
            "description": "Establishes 09:30-10:00 ET opening ranges and enters volume-confirmed breakouts with mandatory 15:50 close.",
            "rules": [
                "Filter: RVOL ≥ 1.2x rolling 10-day volume",
                "Long Entry: 5m Bar Close > ORH + 0.05 ATR",
                "Short Entry: 5m Bar Close < ORL - 0.05 ATR",
                "Risk Governance: 1.5x ATR Trailing Stop, 15:50 ET Flatten",
            ]
        }
    ]

    # 3. Read Execution Telemetry CSV
    if TELEMETRY_CSV.exists():
        try:
            df = pl.read_csv(TELEMETRY_CSV)
            if len(df) > 0:
                rows = df.to_dicts()
                rows.reverse()  # Newest first

                total_orders = len(rows)
                spread_captures = [r["spread_capture_pct"] for r in rows if r.get("spread_capture_pct") is not None]
                slippages = [r["slippage_bps"] for r in rows if r.get("slippage_bps") is not None]
                savings = [r["price_improvement_dollars"] for r in rows if r.get("price_improvement_dollars") is not None]

                summary["telemetry_stats"]["total_orders"] = total_orders
                summary["telemetry_stats"]["avg_spread_capture_pct"] = round(sum(spread_captures) / len(spread_captures), 1) if spread_captures else 0.0
                summary["telemetry_stats"]["avg_slippage_bps"] = round(sum(slippages) / len(slippages), 2) if slippages else 0.0
                summary["telemetry_stats"]["total_price_improvement"] = round(sum(savings), 2) if savings else 0.0

                # Formatted list of recent executions
                recent = []
                for r in rows[:30]:
                    recent.append({
                        "timestamp": str(r.get("timestamp", "N/A")),
                        "symbol": str(r.get("symbol", "N/A")),
                        "side": str(r.get("side", "N/A")),
                        "shares": int(r.get("shares", 0)),
                        "fill_price": round(float(r.get("fill_price", 0.0)), 2),
                        "limit_price": round(float(r.get("limit_price", 0.0)), 2),
                        "schwab_bid": round(float(r.get("schwab_bid", 0.0)), 2),
                        "schwab_ask": round(float(r.get("schwab_ask", 0.0)), 2),
                        "schwab_mid": round(float(r.get("schwab_mid", 0.0)), 2),
                        "spread_capture_pct": round(float(r.get("spread_capture_pct", 0.0)), 1),
                        "slippage_bps": round(float(r.get("slippage_bps", 0.0)), 1),
                        "price_improvement_dollars": round(float(r.get("price_improvement_dollars", 0.0)), 2),
                        "status": str(r.get("status", "FILLED")).upper(),
                    })
                summary["recent_telemetry"] = recent
        except Exception as e:
            summary["telemetry_error"] = str(e)

    # 4. Tail recent paper logs
    if PAPER_LOG_FILE.exists():
        try:
            with open(PAPER_LOG_FILE, "r", encoding="utf-8") as f:
                lines = f.readlines()
                summary["recent_logs"] = [line.strip() for line in lines[-40:] if line.strip()]
                summary["recent_logs"].reverse()
        except Exception as e:
            summary["log_error"] = str(e)

    return summary
