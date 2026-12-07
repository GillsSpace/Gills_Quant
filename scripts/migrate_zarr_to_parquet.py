"""
One-Shot Non-Destructive Zarr v3 -> Parquet Lakehouse Migration Script
File: scripts/migrate_zarr_to_parquet.py

Reads data/cold/master_db_month__*.zarr and data/hot/master_db.zarr in read-only mode
day-by-day (<1.5 GB RAM), decodes ordinal float categories & YYYYMMDD.0 float dates
back into lossless String & Date columns, sanitizes extended-hours 0.0 sentinel prices,
computes bar_volume_5m, populates universe_1d.parquet + corporate_actions.parquet +
initial edgar_filings.parquet, and writes SHA256SUMS for every closed month.

Leaves data/hot/ and data/cold/ 100% untouched.
"""

from __future__ import annotations

import gc
import os
import re
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import zarr

root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic.DataManager import DataManager as DM
from logic.UniverseManager import UniverseManager as UM
from logic import lib_parquet as ps
from logic.lib_edgar import update_ticker_cik_map, read_current_edgar_data, ALL_EDGAR_METRIC_COLS, rows_to_edgar_df, sync_month_edgar_parquet

STATUS_REV = {float(i): cat for i, cat in enumerate(DM.quote_securityStatus_dtype.categories)}
SUBTYPE_REV = {float(i): cat for i, cat in enumerate(DM.fundamental_assetSubType_dtype.categories)}
EXCH_REV = {float(i): cat for i, cat in enumerate(DM.fundamental_exchange_dtype.categories)}


def _decode_float_date_series(arr_1d_col: np.ndarray) -> list[date | None]:
    out: list[date | None] = []
    for v in arr_1d_col:
        if np.isnan(v) or np.isinf(v) or v <= 0:
            out.append(None)
            continue
        iv = int(round(float(v)))
        yr, rem = divmod(iv, 10000)
        mo, dy = divmod(rem, 100)
        try:
            out.append(date(yr, mo, dy))
        except ValueError:
            out.append(None)
    return out


def _convert_single_day_5m(
    day_str: str,
    d5: np.ndarray,
    times: list[str],
    idents: list[str],
    qvars: list[str],
) -> pl.DataFrame | None:
    """
    Vectorized conversion of one day's (T, N, Q) float64 Zarr slice into canonical QUOTES_5M_SCHEMA,
    dropping completely all-NaN (time, ident) cells.
    """
    # Mask of (t, s) pairs that have at least one non-NaN value across all qVars
    valid_mask = ~np.isnan(d5).all(axis=2)  # shape (T, N)
    t_idxs, s_idxs = np.where(valid_mask)
    if len(t_idxs) == 0:
        return None

    vals_2d = d5[t_idxs, s_idxs, :]  # (K, Q)
    n_rows = len(t_idxs)
    d_val = date.fromisoformat(day_str)

    times_np = np.asarray(times, dtype='U8')[t_idxs]
    idents_np = np.asarray(idents, dtype='U16')[s_idxs]
    t_minutes = np.array([int(t[:2]) * 60 + int(t[3:5]) for t in times], dtype=np.int64)[t_idxs]
    dt_epoch_ms = int((d_val - date(1970, 1, 1)).total_seconds() * 1000) + t_minutes * 60_000

    base_df = pl.DataFrame({
        'time': times_np,
        'ts': pl.from_epoch(pl.Series('ts', dt_epoch_ms, dtype=pl.Int64), time_unit='ms'),
        'ident': idents_np,
    }).with_columns(pl.lit(d_val, dtype=pl.Date).alias('day'))

    q_idx_map = {q: idx for idx, q in enumerate(qvars)}
    add_exprs: list[pl.Expr] = [
        pl.lit(None, dtype=pl.Boolean).alias(c) for c in ps.QUOTES_5M_BOOL_COLS
    ]
    raw_cols: dict[str, pl.Series] = {}

    ext_qt = vals_2d[:, q_idx_map['extended.quoteTime']] if 'extended.quoteTime' in q_idx_map else None
    ext_zero_guarded = {'extended.askPrice', 'extended.bidPrice', 'extended.mark'}
    ext_price_cols = {'extended.askPrice', 'extended.bidPrice', 'extended.mark', 'extended.lastPrice'}

    for col in ps.QUOTES_5M_FLOAT_COLS:
        if col not in q_idx_map:
            add_exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))
            continue
        raw_c = vals_2d[:, q_idx_map[col]].copy()
        if col in ext_price_cols:
            bad = np.isnan(raw_c) | (raw_c <= 0.0)
            if col in ext_zero_guarded and ext_qt is not None:
                bad |= np.isnan(ext_qt) | (ext_qt <= 0.0)
            raw_c[bad] = np.nan
        s_pl = pl.Series(col, raw_c, dtype=pl.Float64)
        raw_cols[col] = s_pl
        add_exprs.append(pl.when(pl.col(col).is_nan()).then(None).otherwise(pl.col(col)).alias(col))

    for col in ps.QUOTES_5M_INT_COLS:
        if col not in q_idx_map:
            add_exprs.append(pl.lit(None, dtype=pl.Int64).alias(col))
            continue
        raw_cols[col] = pl.Series(col, vals_2d[:, q_idx_map[col]], dtype=pl.Float64)
        add_exprs.append(
            pl.when(pl.col(col).is_nan() | pl.col(col).is_null())
            .then(None)
            .otherwise(pl.col(col).round(0).cast(pl.Int64, strict=False))
            .alias(col)
        )

    status_cats = np.array(list(DM.quote_securityStatus_dtype.categories), dtype=object)
    for col in ps.QUOTES_5M_STR_COLS:
        if col == 'quote.securityStatus' and col in q_idx_map:
            raw_c = vals_2d[:, q_idx_map[col]]
            out_s = np.full(n_rows, None, dtype=object)
            valid_st = ~np.isnan(raw_c) & (raw_c >= 0) & (raw_c < len(status_cats))
            out_s[valid_st] = status_cats[raw_c[valid_st].astype(np.int64)]
            raw_cols[col] = pl.Series(col, out_s.tolist(), dtype=pl.Utf8)
        else:
            add_exprs.append(pl.lit(None, dtype=pl.Utf8).alias(col))

    add_exprs.append(pl.lit(None, dtype=pl.Int64).alias('bar_volume_5m'))
    add_exprs.append(pl.lit(False, dtype=pl.Boolean).alias('is_backfilled'))

    df_day = (
        base_df.hstack(pl.DataFrame(raw_cols))
        .with_columns(add_exprs)
        .select(list(ps.QUOTES_5M_SCHEMA.keys()))
    )
    return ps.recompute_day_bar_volume(df_day)


def _convert_single_day_1d(
    day_str: str,
    d1: np.ndarray,
    idents: list[str],
    fvars: list[str],
) -> tuple[pl.DataFrame | None, list[dict]]:
    """
    Extracts non-empty daily Schwab fundamental rows + any Zarr-recorded corporate actions for day_str.
    """
    f_idx_map = {f: idx for idx, f in enumerate(fvars)}
    d_val = date.fromisoformat(day_str)

    # Extract Zarr corporate actions first
    ca_events: list[dict] = []
    if 'corporate.splitRatio' in f_idx_map:
        sp_arr = d1[:, f_idx_map['corporate.splitRatio']]
        for i_s, val in enumerate(sp_arr):
            if not np.isnan(val) and val > 0 and abs(val - 1.0) > 1e-5:
                ca_events.append({
                    'ex_date': d_val,
                    'payable_date': d_val,
                    'declaration_date': None,
                    'ident': idents[i_s],
                    'action_type': 'forward_split' if val > 1.0 else 'reverse_split',
                    'corporate.splitRatio': float(val),
                    'corporate.divAmount': None,
                    'dividend_type': None,
                    'new_symbol': None,
                    'source': 'zarr_migrated',
                })
    if 'corporate.divAmount' in f_idx_map:
        dv_arr = d1[:, f_idx_map['corporate.divAmount']]
        for i_s, val in enumerate(dv_arr):
            if not np.isnan(val) and val > 0:
                ca_events.append({
                    'ex_date': d_val,
                    'payable_date': None,
                    'declaration_date': None,
                    'ident': idents[i_s],
                    'action_type': 'cash_dividend',
                    'corporate.splitRatio': None,
                    'corporate.divAmount': float(val),
                    'dividend_type': 'CD',
                    'new_symbol': None,
                    'source': 'zarr_migrated',
                })

    schwab_check_cols = [
        f_idx_map[c] for c in ('ssid', 'quote.closePrice', 'assetSubType', 'reference.exchange', 'fundamental.peRatio')
        if c in f_idx_map
    ]
    if not schwab_check_cols:
        return None, ca_events

    valid_mask = ~np.isnan(d1[:, schwab_check_cols]).all(axis=1)
    s_idxs = np.where(valid_mask)[0]
    if len(s_idxs) == 0:
        return None, ca_events

    sub = d1[s_idxs, :]
    syms = [idents[i] for i in s_idxs]
    n_k = len(syms)

    cols: dict[str, pl.Series] = {
        'day': pl.Series('day', [d_val] * n_k, dtype=pl.Date),
        'ident': pl.Series('ident', syms, dtype=pl.Utf8),
    }

    for col in ps.FUNDAMENTALS_1D_STR_COLS:
        if col == 'assetSubType' and col in f_idx_map:
            vals = [None if np.isnan(v) else SUBTYPE_REV.get(float(v)) for v in sub[:, f_idx_map[col]]]
            cols[col] = pl.Series(col, vals, dtype=pl.Utf8)
        elif col == 'reference.exchange' and col in f_idx_map:
            vals = [None if np.isnan(v) else EXCH_REV.get(float(v)) for v in sub[:, f_idx_map[col]]]
            cols[col] = pl.Series(col, vals, dtype=pl.Utf8)
        else:
            cols[col] = pl.Series(col, [None] * n_k, dtype=pl.Utf8)

    for col in ps.FUNDAMENTALS_1D_BOOL_COLS:
        cols[col] = pl.Series(col, [None] * n_k, dtype=pl.Boolean)

    for col in ps.FUNDAMENTALS_1D_INT_COLS:
        if col in f_idx_map:
            s_pl = pl.Series(col, sub[:, f_idx_map[col]], dtype=pl.Float64)
            cols[col] = pl.DataFrame({'v': s_pl}).select(
                pl.when(pl.col('v').is_nan() | pl.col('v').is_null())
                .then(None)
                .otherwise(pl.col('v').round(0).cast(pl.Int64, strict=False))
                .alias(col)
            )[col]
        else:
            cols[col] = pl.Series(col, [None] * n_k, dtype=pl.Int64)

    for col in ps.FUNDAMENTALS_1D_FLOAT_COLS:
        if col in f_idx_map:
            s_pl = pl.Series(col, sub[:, f_idx_map[col]], dtype=pl.Float64)
            cols[col] = pl.DataFrame({'v': s_pl}).select(
                pl.when(pl.col('v').is_nan()).then(None).otherwise(pl.col('v')).alias(col)
            )[col]
        else:
            cols[col] = pl.Series(col, [None] * n_k, dtype=pl.Float64)

    for col in ps.FUNDAMENTALS_1D_DATE_COLS:
        if col in f_idx_map:
            cols[col] = pl.Series(col, _decode_float_date_series(sub[:, f_idx_map[col]]), dtype=pl.Date)
        else:
            cols[col] = pl.Series(col, [None] * n_k, dtype=pl.Date)

    return pl.DataFrame(cols).select(list(ps.FUNDAMENTALS_1D_SCHEMA.keys())), ca_events


def main():
    t_start = time.time()
    paths = ps.get_paths(DM.data_path)
    for k in ('staging', 'months', 'history_1d', 'reference'):
        paths[k].mkdir(parents=True, exist_ok=True)

    # 1. Restore full SEC Ticker->CIK mapping (10,358 tickers)
    print("=== Step 1: Refreshing Official SEC Ticker->CIK Map ===", flush=True)
    cik_map = update_ticker_cik_map(max_retries=3)
    print(f"  Loaded {len(cik_map)} SEC CIK mappings.", flush=True)

    # Save current universe_1d snapshot
    u00_long_file = root_path / 'universes' / 'u00_long.csv'
    if u00_long_file.exists():
        u_df = pl.read_csv(u00_long_file)
        UM._save_universe_1d_snapshot(u_df, 'u00')

    # Seed initial edgar_filings_all.parquet from existing current_edgar_data.parquet while background 20y seeder runs later
    cur_edgar_file = root_path / 'data' / 'current' / 'current_edgar_data.parquet'
    if cur_edgar_file.exists() and not (paths['history_1d'] / 'edgar_filings_all.parquet').exists():
        ed_cur = pl.read_parquet(cur_edgar_file)
        if not ed_cur.is_empty() and 'ident' in ed_cur.columns:
            init_rows = []
            for r in ed_cur.iter_rows(named=True):
                sym = r.get('ident')
                if not sym:
                    continue
                f_raw = r.get('filingDate')
                e_raw = r.get('periodEndDate')
                f_s = '2025-08-01'
                e_s = '2025-06-30'
                if f_raw and not np.isnan(float(f_raw)) and int(f_raw) > 19900000:
                    iv = int(round(float(f_raw)))
                    f_s = f"{iv // 10000:04d}-{(iv % 10000) // 100:02d}-{iv % 100:02d}"
                if e_raw and not np.isnan(float(e_raw)) and int(e_raw) > 19900000:
                    iv = int(round(float(e_raw)))
                    e_s = f"{iv // 10000:04d}-{(iv % 10000) // 100:02d}-{iv % 100:02d}"
                row_d = {
                    'ident': sym,
                    'cik': cik_map.get(sym.upper(), ''),
                    'accn': '',
                    'form': '10-Q',
                    'period_type': 'Q',
                    'fy': int(e_s[:4]),
                    'fp': 'Q',
                    'filed_date': f_s,
                    'period_end': e_s,
                    'fundamental.filingDate': f_s,
                    'fundamental.periodEndDate': e_s,
                }
                for c in ALL_EDGAR_METRIC_COLS:
                    val = r.get(c)
                    row_d[f'fundamental.{c}'] = None if (val is None or np.isnan(float(val))) else float(val)
                init_rows.append(row_d)
            if init_rows:
                ed_all_df = rows_to_edgar_df(init_rows)
                ps.atomic_write_parquet(ed_all_df, paths['history_1d'] / 'edgar_filings_all.parquet')

    # 2. Index all Zarr stores (cold + hot) by calendar month & day
    cold_stores: dict[str, Path] = {}
    for p in sorted(DM.cold_path.glob('master_db_month__*.zarr')):
        m = re.match(r'master_db_month__(\d{4})_(\d{2})\.zarr', p.name)
        if m:
            cold_stores[f"{m.group(1)}-{m.group(2)}"] = p

    hot_z = zarr.open_group(str(DM.hot_path_db), mode='r') if DM.hot_path_db.exists() else None
    hot_days_map: dict[str, int] = {}
    hot_idents: list[str] = []
    hot_times: list[str] = []
    hot_qvars: list[str] = []
    hot_fvars: list[str] = []
    if hot_z is not None:
        for idx, d in enumerate(hot_z['day'][:]):
            hot_days_map[str(d)] = idx
        hot_idents = [str(x) for x in hot_z['ident'][:]]
        hot_times = [str(x) for x in hot_z['time'][:]]
        hot_qvars = [str(x) for x in hot_z['qVar'][:]]
        hot_fvars = [str(x) for x in hot_z['fVar'][:]]

    all_yms = sorted(set(cold_stores.keys()) | {d[:7] for d in hot_days_map.keys()})
    today_str = datetime.now().strftime('%Y-%m-%d')
    curr_ym = today_str[:7]

    print(f"=== Step 2: Migrating {len(all_yms)} Months ({all_yms[0]} .. {all_yms[-1]}) ===", flush=True)
    all_migrated_ca: list[dict] = []

    for ym in all_yms:
        m_t0 = time.time()
        yr, mo = int(ym[:4]), int(ym[5:7])
        month_dir = paths['months'] / ym
        month_dir.mkdir(parents=True, exist_ok=True)
        out_quotes = month_dir / 'quotes_5m.parquet'

        # Skip closed months already migrated on re-run
        if ym != curr_ym and out_quotes.exists() and (month_dir / 'SHA256SUMS').exists():
            print(f"  [{ym}] Already migrated ({out_quotes.stat().st_size / (1024*1024):.1f} MB) — skipping.", flush=True)
            continue

        cold_z = zarr.open_group(str(cold_stores[ym]), mode='r') if ym in cold_stores else None
        cold_days_map: dict[str, int] = {}
        if cold_z is not None:
            for idx, d in enumerate(cold_z['day'][:]):
                cold_days_map[str(d)] = idx
            c_idents = [str(x) for x in cold_z['ident'][:]]
            c_times = [str(x) for x in cold_z['time'][:]]
            c_qvars = [str(x) for x in cold_z['qVar'][:]]
            c_fvars = [str(x) for x in cold_z['fVar'][:]]

        month_days = sorted(
            {d for d in cold_days_map if d.startswith(ym)}
            | {d for d in hot_days_map if d.startswith(ym)}
        )

        daily_tmp_dir = month_dir / ('daily' if ym == curr_ym else '_mig_daily')
        daily_tmp_dir.mkdir(parents=True, exist_ok=True)
        f1d_frames: list[pl.DataFrame] = []
        month_ca: list[dict] = []
        total_5m_rows = 0

        for d_str in month_days:
            # Prefer cold store for historical months <= 2026-08 (preserves any pre-trim symbols),
            # and prefer hot store for >= 2026-09 (has latest writes after 23:45 backup)
            use_hot = (d_str in hot_days_map) and (d_str not in cold_days_map or ym >= '2026-09')
            if use_hot and hot_z is not None:
                di = hot_days_map[d_str]
                d5 = hot_z['5m'][di]
                d1 = hot_z['1d'][di]
                idents_use, times_use, qvars_use, fvars_use = hot_idents, hot_times, hot_qvars, hot_fvars
            else:
                di = cold_days_map[d_str]
                d5 = cold_z['5m'][di]
                d1 = cold_z['1d'][di]
                idents_use, times_use, qvars_use, fvars_use = c_idents, c_times, c_qvars, c_fvars

            df_5m = _convert_single_day_5m(d_str, d5, times_use, idents_use, qvars_use)
            if df_5m is not None and not df_5m.is_empty():
                total_5m_rows += len(df_5m)
                if d_str == today_str:
                    # Write pre-cutover ticks into staging/today/ only if not already written by live Parquet ticks
                    for t_key, grp in df_5m.group_by('time', maintain_order=True):
                        tv = t_key[0] if isinstance(t_key, tuple) else str(t_key)
                        hhmm = tv.replace(':', '')
                        st_path = paths['staging'] / today_str / f"{hhmm}.parquet"
                        if not st_path.exists():
                            ps.atomic_write_parquet(grp.sort('ident'), st_path)
                else:
                    ps.atomic_write_parquet(df_5m, daily_tmp_dir / f"{d_str}.parquet", row_group_size=100_000)

            df_1d, ca_ev = _convert_single_day_1d(d_str, d1, idents_use, fvars_use)
            if df_1d is not None and not df_1d.is_empty():
                f1d_frames.append(df_1d)
            if ca_ev:
                month_ca.extend(ca_ev)
                all_migrated_ca.extend(ca_ev)

        # Consolidate fundamentals_1d.parquet for this month
        if f1d_frames:
            f_out = month_dir / 'fundamentals_1d.parquet'
            f_merged = pl.concat(f1d_frames, how='diagonal_relaxed')
            if f_out.exists():
                f_merged = pl.concat([f_merged, pl.read_parquet(f_out)], how='diagonal_relaxed')
            f_merged = f_merged.unique(subset=['ident', 'day'], keep='last').sort(['ident', 'day'])
            ps.atomic_write_parquet(f_merged, f_out)

        # Seed initial corporate_actions.parquet from Zarr before Step 3 Polygon enrichment
        ca_out = month_dir / 'corporate_actions.parquet'
        if month_ca and not ca_out.exists():
            ca_df = pl.DataFrame(month_ca).select([
                pl.col('ex_date').cast(pl.Date),
                pl.col('payable_date').cast(pl.Date),
                pl.col('declaration_date').cast(pl.Date),
                pl.col('ident').cast(pl.Utf8),
                pl.col('action_type').cast(pl.Utf8),
                pl.col('corporate.splitRatio').cast(pl.Float64),
                pl.col('corporate.divAmount').cast(pl.Float64),
                pl.col('dividend_type').cast(pl.Utf8),
                pl.col('new_symbol').cast(pl.Utf8),
                pl.col('source').cast(pl.Utf8),
            ]).unique(subset=['ex_date', 'ident', 'action_type'], keep='last').sort(['ex_date', 'ident'])
            ps.atomic_write_parquet(ca_df, ca_out)
        elif not ca_out.exists():
            ps.atomic_write_parquet(pl.DataFrame(schema=ps.CORPORATE_ACTIONS_SCHEMA), ca_out)

        # Consolidate closed months into single quotes_5m.parquet + edgar_filings.parquet + SHA256SUMS
        if ym != curr_ym:
            d_files = sorted(daily_tmp_dir.glob('*.parquet'))
            if d_files:
                ps.stream_merge_5m_files_sorted(d_files, out_quotes, ident_batch_size=1200, row_group_size=100_000)
            shutil.rmtree(daily_tmp_dir, ignore_errors=True)
            sync_month_edgar_parquet(yr, mo)
            ps.write_sha256sums(month_dir)
            mb = out_quotes.stat().st_size / (1024 * 1024) if out_quotes.exists() else 0.0
            print(f"  [{ym}] Closed month migrated: {len(month_days)} days, {total_5m_rows:,} rows -> {mb:.1f} MB ({time.time()-m_t0:.1f}s)", flush=True)
            gc.collect()
        else:
            sync_month_edgar_parquet(yr, mo)
            # Ensure staging/latest.parquet exists if no live tick has landed yet
            latest_p = paths['staging'] / 'latest.parquet'
            if not latest_p.exists():
                t_files = sorted((paths['staging'] / today_str).glob('*.parquet')) if (paths['staging'] / today_str).exists() else []
                if t_files:
                    ps.atomic_write_parquet(pl.read_parquet(t_files[-1]), latest_p)
                else:
                    d_files = sorted(daily_tmp_dir.glob('*.parquet'))
                    if d_files:
                        last_d = pl.read_parquet(d_files[-1])
                        max_t = last_d.filter(pl.col('quote.mark').is_not_null())['time'].max()
                        ps.atomic_write_parquet(last_d.filter(pl.col('time') == max_t), latest_p)
            print(f"  [{ym}] Active month migrated: {len(month_days)} days, {total_5m_rows:,} rows ({time.time()-m_t0:.1f}s)", flush=True)

    # 3. Enrich corporate_actions.parquet across 2025-09-01 .. today via Polygon/Massive (paced safely at 13s/page)
    print("=== Step 3: Enriching 2025-09 .. Present Corporate Actions via Polygon/Massive ===", flush=True)
    try:
        ca_enriched = ps.save_corporate_actions_range(
            start_day='2025-09-01',
            end_day=today_str,
            data_path=DM.data_path,
            symbols=None,
            use_polygon=True,
        )
        # Re-sign SHA256SUMS on closed months after corporate_actions update
        for ym in all_yms:
            if ym != curr_ym and (paths['months'] / ym).exists():
                ps.write_sha256sums(paths['months'] / ym)
        print(f"  Enriched {len(ca_enriched):,} corporate action events across {all_yms[0]}..{today_str}!", flush=True)
    except Exception as e:
        print(f"  Corporate actions enrichment warning: {e}", flush=True)

    print(f"=== Migration Complete in {time.time() - t_start:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
