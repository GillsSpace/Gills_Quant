"""
Non-Interfering, Checkpoint-Resumable 20-Year Daily & 18-Year PIT SEC EDGAR Seeder
File: scripts/seed_20y_history.py

Populates `data/historic_daily/` without interfering with regular 5-minute quote ingestion:
  1. `corporate_actions_all.parquet` (2005-01-01 .. present splits & cash dividends via Polygon/Massive)
  2. `edgar_filings_all.parquet` (~18yr 2009..present quarterly 'Q' & annual 'FY' SEC XBRL across all u00 stocks)
     + syncs self-contained `edgar_filings.parquet` + `SHA256SUMS` into every `data/months/YYYY-MM/` folder
  3. `bars_1d.parquet` (20yr ACTUAL unadjusted as-traded daily OHLCV across all u00 symbols, reconstructed
     to the exact penny by multiplying Schwab split-adjusted daily candles by Polygon future splits)
  4. `SHA256SUMS` integrity manifest inside `data/historic_daily/`

Courtesy Yielding:
  - Never acquires `/tmp/gill_01_master.lock`
  - Automatically pauses during `:X4:48 .. :X5:15` and `:X9:48 .. :X0:15` around every 5-minute cron boundary
    so live 5m Schwab quote pulls always have 100% API rate-limit headroom and zero SQLite contention.
  - Checkpoints every batch to disk so the script can be stopped and resumed at any point with zero lost progress.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import polars as pl

root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.DataManager import DataManager as DM
from logic.UniverseManager import UniverseManager as UM
from logic import lib_parquet as ps
from logic.lib_clients import (
    check_schwab_refresh_token,
    create_client_schwab,
    fetch_polygon_dividends,
    fetch_polygon_splits,
)
from logic.lib_edgar import (
    extract_all_sec_filings,
    fetch_sec_company_facts,
    get_ticker_cik_map,
    lookup_cik,
    rows_to_edgar_df,
    sync_month_edgar_parquet,
)


def yield_for_5m_cron_window() -> None:
    """Pause execution near 5-minute cron boundaries to avoid API contention.

    Returns
    -------
    None
        Sleeps until 16 seconds past the 5-minute mark when inside ``[-12s, +16s]``.

    Notes
    -----
    Gives ``gill_01_master.py`` exclusive Schwab API bandwidth during live quote pulls.
    [AI written]
    """
    now = datetime.now()
    sec_in_5m = (now.minute % 5) * 60 + now.second + now.microsecond / 1_000_000.0
    if sec_in_5m >= 288.0:  # >= 4m48s -> sleep until +16s past the 5m mark
        sleep_s = (300.0 - sec_in_5m) + 16.0
        time.sleep(sleep_s)
    elif sec_in_5m < 16.0:  # < 16s past the 5m mark
        time.sleep(16.0 - sec_in_5m)


def seed_20y_corporate_actions(paths: dict[str, Path]) -> pl.DataFrame:
    """Fetch and persist 20-year US splits and cash dividends from Polygon/Massive.

    Parameters
    ----------
    paths : dict[str, Path]
        Lakehouse directory mapping returned by ``lib_parquet.get_paths``.

    Returns
    -------
    pl.DataFrame
        Consolidated 20-year corporate-actions DataFrame saved to ``corporate_actions_all.parquet``.

    Notes
    -----
    [AI written]
    """
    ca_all_path = paths['historic_daily'] / 'corporate_actions_all.parquet'
    done_flag = paths['historic_daily'] / '.ca_20y_seeded'
    if ca_all_path.exists() and done_flag.exists():
        df = pl.read_parquet(ca_all_path)
        print(f"[1/3 Corporate Actions] Already seeded ({len(df):,} events).", flush=True)
        return df

    print("[1/3 Corporate Actions] Fetching 2005-01-01 .. present US splits & dividends via Polygon (paced 13s/page)...", flush=True)
    today_str = datetime.now().strftime('%Y-%m-%d')
    events: dict[tuple[str, str, str], dict] = {}

    # 1. Splits since 2005 (typically ~5–10 paginated pages total)
    raw_splits = fetch_polygon_splits('2005-01-01', today_str, pace_seconds=13.0)
    for sp in raw_splits:
        raw_sym = sp.get('ticker')
        ex_d = str(sp.get('execution_date') or '')[:10]
        sf = float(sp.get('split_from') or 0)
        st = float(sp.get('split_to') or 0)
        if not raw_sym or not ex_d or sf <= 0 or st <= 0:
            continue
        sym = UM._clean_symbol(str(raw_sym))
        ratio = st / sf
        if abs(ratio - 1.0) > 1e-6:
            events[(ex_d, sym, 'split')] = {
                'ex_date': ex_d,
                'payable_date': ex_d,
                'declaration_date': None,
                'ident': sym,
                'action_type': 'forward_split' if ratio > 1.0 else 'reverse_split',
                'corporate.splitRatio': ratio,
                'corporate.divAmount': None,
                'dividend_type': None,
                'new_symbol': None,
                'source': 'polygon',
            }
    print(f"  Fetched {len(events):,} historical split events since 2005.", flush=True)

    # 2. Dividends chunked by 3-year windows since 2006 with 13s pacing per page
    years = list(range(2006, datetime.now().year + 1, 3))
    for y_start in years:
        y_end = min(y_start + 2, datetime.now().year)
        d_s = f"{y_start}-01-01"
        d_e = today_str if y_end == datetime.now().year else f"{y_end}-12-31"
        time.sleep(13.0)
        raw_divs = fetch_polygon_dividends(d_s, d_e, pace_seconds=13.0)
        for dv in raw_divs:
            raw_sym = dv.get('ticker')
            ex_d = str(dv.get('ex_dividend_date') or '')[:10]
            amt = float(dv.get('cash_amount') or 0)
            if not raw_sym or not ex_d or amt <= 0:
                continue
            sym = UM._clean_symbol(str(raw_sym))
            key = (ex_d, sym, 'div')
            if key in events:
                events[key]['corporate.divAmount'] = float(events[key]['corporate.divAmount'] or 0.0) + amt
            else:
                events[key] = {
                    'ex_date': ex_d,
                    'payable_date': str(dv.get('pay_date') or '')[:10] or None,
                    'declaration_date': str(dv.get('declaration_date') or '')[:10] or None,
                    'ident': sym,
                    'action_type': 'cash_dividend',
                    'corporate.splitRatio': None,
                    'corporate.divAmount': amt,
                    'dividend_type': str(dv.get('dividend_type') or 'CD'),
                    'new_symbol': None,
                    'source': 'polygon',
                }
        print(f"  Fetched dividends through {d_e} (running total events: {len(events):,})", flush=True)

    df_ca = pl.DataFrame(list(events.values()), infer_schema_length=None).select([
        pl.col('ex_date').cast(pl.Utf8).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False),
        pl.col('payable_date').cast(pl.Utf8).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False),
        pl.col('declaration_date').cast(pl.Utf8).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False),
        pl.col('ident').cast(pl.Utf8),
        pl.col('action_type').cast(pl.Utf8),
        pl.col('corporate.splitRatio').cast(pl.Float64, strict=False),
        pl.col('corporate.divAmount').cast(pl.Float64, strict=False),
        pl.col('dividend_type').cast(pl.Utf8),
        pl.col('new_symbol').cast(pl.Utf8),
        pl.col('source').cast(pl.Utf8),
    ]).sort(['ex_date', 'ident', 'action_type'])

    if ca_all_path.exists():
        existing = pl.read_parquet(ca_all_path)
        df_ca = pl.concat([existing, df_ca], how='diagonal_relaxed').unique(subset=['ex_date', 'ident', 'action_type'], keep='last').sort(['ex_date', 'ident', 'action_type'])

    ps.atomic_write_parquet(df_ca, ca_all_path)

    # Also sync enriched monthly corporate_actions.parquet slices across data/months/YYYY-MM/
    if paths['months'].exists():
        curr_ym = datetime.now().strftime('%Y-%m')
        for m_dir in sorted(paths['months'].iterdir()):
            if m_dir.is_dir() and len(m_dir.name) == 7 and '-' in m_dir.name:
                yr, mo = int(m_dir.name[:4]), int(m_dir.name[5:7])
                m_start = datetime(yr, mo, 1).date()
                m_end = datetime(yr + (1 if mo == 12 else 0), 1 if mo == 12 else mo + 1, 1).date()
                m_ca_path = m_dir / 'corporate_actions.parquet'
                m_slice = df_ca.filter((pl.col('ex_date') >= m_start) & (pl.col('ex_date') < m_end))
                if m_ca_path.exists():
                    ex_m = pl.read_parquet(m_ca_path)
                    m_slice = pl.concat([ex_m, m_slice], how='diagonal_relaxed').unique(subset=['ex_date', 'ident', 'action_type'], keep='last').sort(['ex_date', 'ident', 'action_type'])
                ps.atomic_write_parquet(m_slice, m_ca_path)
                if m_dir.name != curr_ym:
                    ps.write_sha256sums(m_dir)

    done_flag.write_text(datetime.now().isoformat())
    print(f"[1/3 Corporate Actions] Saved {len(df_ca):,} 20y corporate actions -> {ca_all_path}", flush=True)
    return df_ca


def seed_18y_edgar_filings(paths: dict[str, Path]) -> None:
    """Checkpoint-seed 18-year point-in-time SEC EDGAR filings for all ``u00`` stocks.

    Parameters
    ----------
    paths : dict[str, Path]
        Lakehouse directory mapping returned by ``lib_parquet.get_paths``.

    Returns
    -------
    None
        Writes batch checkpoints, consolidates ``edgar_filings_all.parquet``, and syncs monthly archives.

    Notes
    -----
    [AI written]
    """
    ckpt_dir = paths['historic_daily'] / '_edgar_checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_manifest = ckpt_dir / 'completed_symbols.json'
    done_syms: set[str] = set(json.loads(done_manifest.read_text())) if done_manifest.exists() else set()

    u00_long = root_path / 'universes' / 'u00_long.csv'
    if u00_long.exists():
        u_df = pl.read_csv(u00_long)
        stock_syms = u_df.filter(pl.col('type') == 'stock')['name'].to_list() if 'type' in u_df.columns else u_df['name'].to_list()
    else:
        stock_syms = UM.return_universe_list('u00')

    cik_map = get_ticker_cik_map()
    todo = [(s, lookup_cik(s, cik_map)) for s in stock_syms if s not in done_syms]
    todo = [(s, c) for s, c in todo if c is not None]

    print(f"[2/3 SEC EDGAR 18y] {len(done_syms)} stocks already checkpointed, {len(todo)} remaining...", flush=True)
    batch_rows: list[dict] = []
    batch_syms: list[str] = []
    batch_idx = len(list(ckpt_dir.glob('batch_*.parquet')))

    for i, (sym, cik) in enumerate(todo, 1):
        facts = fetch_sec_company_facts(cik, sleep_sec=0.115)
        if facts:
            batch_rows.extend(extract_all_sec_filings(facts, sym, cik))
            del facts
        batch_syms.append(sym)

        if len(batch_syms) >= 200 or i == len(todo):
            if batch_rows:
                b_df = rows_to_edgar_df(batch_rows)
                ps.atomic_write_parquet(b_df, ckpt_dir / f"batch_{batch_idx:04d}.parquet")
                batch_idx += 1
                batch_rows.clear()
            done_syms.update(batch_syms)
            batch_syms.clear()
            tmp_m = done_manifest.with_name('.completed_symbols.tmp')
            tmp_m.write_text(json.dumps(sorted(done_syms)))
            os.replace(tmp_m, done_manifest)
            print(f"  [EDGAR Checkpoint] {i}/{len(todo)} stocks processed (total done: {len(done_syms)})", flush=True)

    # Consolidate all EDGAR checkpoint batches into edgar_filings_all.parquet & sync monthly self-contained slices
    batch_files = sorted(ckpt_dir.glob('batch_*.parquet'))
    if batch_files:
        frames = [pl.read_parquet(p) for p in batch_files]
        ed_all_path = paths['historic_daily'] / 'edgar_filings_all.parquet'
        if ed_all_path.exists():
            frames.insert(0, pl.read_parquet(ed_all_path))
        merged = (
            pl.concat(frames, how='diagonal_relaxed')
            .unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
            .sort(['ident', 'filed_date', 'period_end', 'period_type'])
        )
        ps.atomic_write_parquet(merged, ed_all_path)
        print(f"[2/3 SEC EDGAR 18y] Consolidated {len(merged):,} filings across {merged['ident'].n_unique():,} stocks -> {ed_all_path}", flush=True)

        if paths['months'].exists():
            for m_dir in sorted(paths['months'].iterdir()):
                if m_dir.is_dir() and len(m_dir.name) == 7 and '-' in m_dir.name:
                    yr, mo = int(m_dir.name[:4]), int(m_dir.name[5:7])
                    sync_month_edgar_parquet(yr, mo, merged, months_dir=paths['months'], all_filings_path=ed_all_path)
                    if m_dir.name != datetime.now().strftime('%Y-%m'):
                        ps.write_sha256sums(m_dir)
            print("  Synced self-contained edgar_filings.parquet + SHA256SUMS across all monthly folders!", flush=True)


def seed_20y_daily_bars(paths: dict[str, Path], ca_df: pl.DataFrame, years: int = 20) -> None:
    """Checkpoint-seed unadjusted multi-year daily OHLCV bars from Schwab for ``u00`` symbols.

    Parameters
    ----------
    paths : dict[str, Path]
        Lakehouse directory mapping returned by ``lib_parquet.get_paths``.
    ca_df : pl.DataFrame
        Historical corporate actions used to un-adjust Schwab split and special-dividend adjustments.
    years : int, optional
        Number of trailing years of daily candles to fetch (default ``20``).

    Returns
    -------
    None
        Writes batch checkpoints, updates ``bars_1d.parquet``, and writes ``SHA256SUMS``.

    Notes
    -----
    [AI written]
    """
    ckpt_dir = paths['historic_daily'] / '_bars_checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_manifest = ckpt_dir / 'completed_symbols.json'
    done_syms: set[str] = set(json.loads(done_manifest.read_text())) if done_manifest.exists() else set()

    all_syms = UM.return_universe_list('u00')
    todo = [s for s in all_syms if s not in done_syms]
    print(f"[3/3 Schwab 20y Daily Bars] {len(done_syms)} symbols checkpointed, {len(todo)} remaining...", flush=True)

    # Build fast in-memory split & special-dividend maps per symbol from ca_df
    splits_by_sym: dict[str, list[dict]] = {}
    sdivs_by_sym: dict[str, list[dict]] = {}
    if not ca_df.is_empty():
        sp_only = ca_df.filter(pl.col('corporate.splitRatio').is_not_null())
        for r in sp_only.iter_rows(named=True):
            splits_by_sym.setdefault(r['ident'], []).append({
                'date': r['ex_date'].strftime('%Y-%m-%d'),
                'ratio': float(r['corporate.splitRatio']),
            })
        sd_only = ca_df.filter(
            (pl.col('action_type') == 'cash_dividend')
            & pl.col('corporate.divAmount').is_not_null()
            & ((pl.col('dividend_type') == 'SC') | (pl.col('corporate.divAmount') >= 5.0))
        )
        for r in sd_only.iter_rows(named=True):
            sdivs_by_sym.setdefault(r['ident'], []).append({
                'date': r['ex_date'].strftime('%Y-%m-%d'),
                'amount': float(r['corporate.divAmount']),
                'type': str(r.get('dividend_type') or 'SC'),
            })

    batch_frames: list[pl.DataFrame] = []
    batch_syms: list[str] = []
    batch_idx = len(list(ckpt_dir.glob('batch_*.parquet')))

    client = None
    try:
        for i, sym in enumerate(todo, 1):
            # Yield politely around every 5-minute cron boundary
            yield_for_5m_cron_window()

            # Refresh/re-open client every 250 symbols so we never hold stale SQLite handles
            if client is None or (i % 250 == 1):
                if client is not None and hasattr(client, 'tokens'):
                    try:
                        client.tokens._close()
                    except Exception:
                        pass
                ok, reason = check_schwab_refresh_token()
                if not ok:
                    print(f"  [Paused] Schwab token unavailable ({reason}); stopping cleanly at checkpoint.", flush=True)
                    break
                client = create_client_schwab()

            try:
                resp = client.price_history(sym, periodType='year', period=years, frequencyType='daily', frequency=1)
                if resp.status_code == 200:
                    candles = resp.json().get('candles') or []
                    if candles:
                        df_sym = ps.unadjust_schwab_daily_candles(
                            candles,
                            symbol=sym,
                            splits=splits_by_sym.get(sym, []),
                            special_divs=sdivs_by_sym.get(sym, []),
                        )
                        if not df_sym.is_empty():
                            batch_frames.append(df_sym)
                elif resp.status_code == 429:
                    time.sleep(10.0)
                    continue
            except Exception:
                pass

            batch_syms.append(sym)
            # Gentle ~1.2 req/s pacing (leaves ~40% of Schwab 120 req/min budget untouched)
            time.sleep(0.82)

            if len(batch_syms) >= 100 or i == len(todo):
                if batch_frames:
                    b_df = pl.concat(batch_frames, how='diagonal_relaxed').sort(['ident', 'day'])
                    ps.atomic_write_parquet(b_df, ckpt_dir / f"batch_{batch_idx:04d}.parquet")
                    batch_idx += 1
                    batch_frames.clear()
                done_syms.update(batch_syms)
                batch_syms.clear()
                tmp_m = done_manifest.with_name('.completed_symbols.tmp')
                tmp_m.write_text(json.dumps(sorted(done_syms)))
                os.replace(tmp_m, done_manifest)

                # Incrementally update bars_1d.parquet every 500 symbols so notebooks can query immediately!
                if (len(done_syms) % 500 < 100) or i == len(todo):
                    _consolidate_bars_checkpoints(paths, ckpt_dir)
                print(f"  [20y Bars Checkpoint] {i}/{len(todo)} processed (total done: {len(done_syms)}/{len(all_syms)})", flush=True)
    finally:
        if client is not None and hasattr(client, 'tokens'):
            try:
                client.tokens._close()
            except Exception:
                pass

    _consolidate_bars_checkpoints(paths, ckpt_dir)
    ps.write_sha256sums(paths['historic_daily'])


def _consolidate_bars_checkpoints(paths: dict[str, Path], ckpt_dir: Path) -> None:
    """Merge daily-bar checkpoint batches with live EOD rows into ``bars_1d.parquet``.

    Parameters
    ----------
    paths : dict[str, Path]
        Lakehouse directory mapping returned by ``lib_parquet.get_paths``.
    ckpt_dir : Path
        Directory holding ``batch_*.parquet`` checkpoint files.

    Returns
    -------
    None
        Atomically updates ``historic_daily/bars_1d.parquet`` via ``safe_write_bars_1d``.

    Notes
    -----
    [AI written]
    """
    b_files = sorted(ckpt_dir.glob('batch_*.parquet'))
    if not b_files:
        return
    bars_out = paths['historic_daily'] / 'bars_1d.parquet'
    frames = [pl.read_parquet(p) for p in b_files]
    if bars_out.exists():
        # Keep any newer EOD rows appended by live save_qVar_data
        frames.append(pl.read_parquet(bars_out).filter(pl.col('source') == 'schwab_quotes_eod'))
    merged = (
        pl.concat(frames, how='diagonal_relaxed')
        .unique(subset=['ident', 'day'], keep='last')
        .sort(['ident', 'day'])
    )
    ps.safe_write_bars_1d(merged, bars_out, min_expected_rows=1)


def main():
    """Parse CLI flags and run the resumable 20-year history seeding pipeline.

    Returns
    -------
    None
        Seeds corporate actions, optional EDGAR filings, optional daily bars, and ``SHA256SUMS``.

    Notes
    -----
    [AI written]
    """
    parser = argparse.ArgumentParser(description='Seed 20-year daily history & 18-year SEC EDGAR store safely.')
    parser.add_argument('--years', type=int, default=20)
    parser.add_argument('--skip-edgar', action='store_true')
    parser.add_argument('--skip-bars', action='store_true')
    args = parser.parse_args()

    paths = ps.get_paths(DM.data_path)
    paths['historic_daily'].mkdir(parents=True, exist_ok=True)

    ca_df = seed_20y_corporate_actions(paths)
    if not args.skip_edgar:
        seed_18y_edgar_filings(paths)
    if not args.skip_bars:
        seed_20y_daily_bars(paths, ca_df=ca_df, years=args.years)
    ps.write_sha256sums(paths['historic_daily'])
    print("=== 20-Year History Seeding Complete! ===", flush=True)


if __name__ == '__main__':
    main()
