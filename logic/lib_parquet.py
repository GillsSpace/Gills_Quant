"""
Gills Quant Engine (@ Gill-01) — Unified Parquet Lakehouse Storage Engine
File: logic/lib_parquet.py

Manages atomic 5-minute quote staging (`data/staging/`), daily & monthly compaction
(`data/months/YYYY-MM/`), self-contained monthly SHA256SUMS manifests, daily Schwab
fundamentals, multi-provider corporate actions (Polygon/Massive + Alpaca + Schwab),
20-year actual-price daily OHLCV (`data/historic_daily/`), and server-downtime backfill.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import shutil
from bisect import bisect_left
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from logic.UniverseManager import UniverseManager as UM
from logic.lib_time import now_et

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / 'data'

KNOWN_SECURITY_STATUS = {'Normal', 'Halted', 'Closed', 'Unknown', 'None'}
KNOWN_ASSET_SUBTYPES = {
    'ADR', 'COE', 'PRF', 'UIT', 'CEF', 'ETF', 'ETN',
    'MUTUAL_FUND', 'MMF', 'INDEX', 'EQUITY', 'COMMON', 'OEF'
}
KNOWN_EXCHANGES = {'N', 'A', '9', 'P', 'Q', 'Z', 'B', 'V', '3'}

# Exact 36 legacy qVar names + 9 non-duplicate Schwab fields + 2 derived/meta fields
QUOTES_5M_FLOAT_COLS = [
    'reference.htbRate',
    'extended.askPrice', 'extended.bidPrice', 'extended.lastPrice', 'extended.mark',
    'quote.askPrice', 'quote.bidPrice', 'quote.lastPrice', 'quote.mark',
    'quote.52WeekHigh', 'quote.52WeekLow', 'quote.highPrice', 'quote.lowPrice',
    'quote.markChange', 'quote.markPercentChange', 'quote.openPrice',
    'quote.netChange', 'quote.netPercentChange',
    'quote.postMarketChange', 'quote.postMarketPercentChange',
    'regular.regularMarketLastPrice',
]

QUOTES_5M_INT_COLS = [
    'reference.htbQuantity',
    'extended.askSize', 'extended.bidSize', 'extended.lastSize',
    'extended.tradeTime', 'extended.totalVolume', 'extended.quoteTime',
    'quote.askSize', 'quote.askTime', 'quote.bidSize', 'quote.bidTime',
    'quote.lastSize', 'quote.tradeTime', 'quote.totalVolume', 'quote.quoteTime',
    'regular.regularMarketLastSize', 'regular.regularMarketTradeTime',
]

QUOTES_5M_BOOL_COLS = [
    'reference.isHardToBorrow',
    'reference.isShortable',
]

QUOTES_5M_STR_COLS = [
    'quote.securityStatus',
    'quote.askMICId',
    'quote.bidMICId',
    'quote.lastMICId',
]

QUOTES_5M_SCHEMA: dict[str, pl.DataType] = {
    'day': pl.Date,
    'time': pl.Utf8,
    'ts': pl.Datetime('ms'),
    'ident': pl.Utf8,
    **{c: pl.Boolean for c in QUOTES_5M_BOOL_COLS},
    **{c: pl.Float64 for c in QUOTES_5M_FLOAT_COLS},
    **{c: pl.Int64 for c in QUOTES_5M_INT_COLS},
    **{c: pl.Utf8 for c in QUOTES_5M_STR_COLS},
    'bar_volume_5m': pl.Int64,
    'is_backfilled': pl.Boolean,
}

FUNDAMENTALS_1D_DATE_COLS = [
    'fundamental.declarationDate',
    'fundamental.divExDate',
    'fundamental.divPayDate',
    'fundamental.lastEarningsDate',
    'fundamental.nextDivExDate',
    'fundamental.nextDivPayDate',
]

FUNDAMENTALS_1D_FLOAT_COLS = [
    'fundamental.avg10DaysVolume',
    'fundamental.avg1YearVolume',
    'fundamental.divAmount',
    'fundamental.divYield',
    'fundamental.divPayAmount',
    'fundamental.eps',
    'fundamental.peRatio',
    'fundamental.fundLeverageFactor',
    'quote.closePrice',
    'regular.regularMarketLastPrice',
]

FUNDAMENTALS_1D_INT_COLS = [
    'ssid',
    'fundamental.divFreq',
    'fundamental.sharesOutstanding',
]

FUNDAMENTALS_1D_STR_COLS = [
    'assetSubType',
    'reference.exchange',
    'reference.cusip',
    'reference.description',
    'reference.fsiCode',
]

FUNDAMENTALS_1D_BOOL_COLS = [
    'reference.optionable',
    'reference.ethOptionEligible',
]

FUNDAMENTALS_1D_SCHEMA: dict[str, pl.DataType] = {
    'day': pl.Date,
    'ident': pl.Utf8,
    **{c: pl.Utf8 for c in FUNDAMENTALS_1D_STR_COLS},
    **{c: pl.Boolean for c in FUNDAMENTALS_1D_BOOL_COLS},
    **{c: pl.Int64 for c in FUNDAMENTALS_1D_INT_COLS},
    **{c: pl.Float64 for c in FUNDAMENTALS_1D_FLOAT_COLS},
    **{c: pl.Date for c in FUNDAMENTALS_1D_DATE_COLS},
}

CORPORATE_ACTIONS_SCHEMA: dict[str, pl.DataType] = {
    'ex_date': pl.Date,
    'payable_date': pl.Date,
    'declaration_date': pl.Date,
    'ident': pl.Utf8,
    'action_type': pl.Utf8,
    'corporate.splitRatio': pl.Float64,
    'corporate.divAmount': pl.Float64,
    'dividend_type': pl.Utf8,
    'new_symbol': pl.Utf8,
    'source': pl.Utf8,
}

BARS_1D_SCHEMA: dict[str, pl.DataType] = {
    'day': pl.Date,
    'ident': pl.Utf8,
    'open': pl.Float64,
    'high': pl.Float64,
    'low': pl.Float64,
    'close': pl.Float64,
    'volume': pl.Int64,
    'source': pl.Utf8,
}

QuoteVar = Literal[
    'reference.isHardToBorrow', 'reference.isShortable',
    'reference.htbRate', 'reference.htbQuantity',
    'extended.askPrice', 'extended.bidPrice', 'extended.lastPrice', 'extended.mark',
    'extended.askSize', 'extended.bidSize', 'extended.lastSize',
    'extended.tradeTime', 'extended.totalVolume', 'extended.quoteTime',
    'quote.askPrice', 'quote.bidPrice', 'quote.lastPrice', 'quote.mark',
    'quote.askSize', 'quote.askTime', 'quote.askMICId',
    'quote.bidSize', 'quote.bidTime', 'quote.bidMICId',
    'quote.lastSize', 'quote.tradeTime', 'quote.lastMICId',
    'quote.totalVolume', 'quote.quoteTime',
    'quote.52WeekHigh', 'quote.52WeekLow', 'quote.highPrice', 'quote.lowPrice',
    'quote.markChange', 'quote.markPercentChange', 'quote.openPrice',
    'quote.netChange', 'quote.netPercentChange', 'quote.securityStatus',
    'quote.postMarketChange', 'quote.postMarketPercentChange',
    'regular.regularMarketLastPrice', 'regular.regularMarketLastSize', 'regular.regularMarketTradeTime',
    'bar_volume_5m', 'is_backfilled',
]

FundamentalVar = Literal[
    'assetSubType', 'ssid',
    'reference.exchange', 'reference.cusip', 'reference.description', 'reference.fsiCode',
    'reference.optionable', 'reference.ethOptionEligible',
    'fundamental.avg10DaysVolume', 'fundamental.avg1YearVolume',
    'fundamental.declarationDate', 'fundamental.divAmount', 'fundamental.divYield',
    'fundamental.divExDate', 'fundamental.divFreq', 'fundamental.divPayDate', 'fundamental.divPayAmount',
    'fundamental.eps', 'fundamental.lastEarningsDate', 'fundamental.nextDivExDate', 'fundamental.nextDivPayDate',
    'fundamental.peRatio', 'fundamental.fundLeverageFactor', 'fundamental.sharesOutstanding',
    'quote.closePrice', 'regular.regularMarketLastPrice',
]

CorporateVar = Literal['corporate.splitRatio', 'corporate.divAmount']
Bar1dVar = Literal['open', 'high', 'low', 'close', 'volume', 'source']


def get_paths(data_path: Path | None = None) -> dict[str, Path]:
    base = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    return {
        'base': base,
        'staging': base / 'staging',
        'months': base / 'months',
        'historic_daily': base / 'historic_daily',
        'reference': base / 'reference',
    }


def atomic_write_parquet(
    df: pl.DataFrame,
    target_path: Path,
    compression: str = 'zstd',
    compression_level: int = 3,
    row_group_size: int | None = None,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        kwargs: dict[str, Any] = {
            'compression': compression,
            'compression_level': compression_level,
            'statistics': True,
        }
        if row_group_size is not None:
            kwargs['row_group_size'] = row_group_size
        df.write_parquet(tmp_path, **kwargs)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


def stream_merge_5m_files_sorted(
    parquet_files: list[Path],
    target_path: Path,
    ident_batch_size: int = 1200,
    row_group_size: int = 100_000,
) -> int:
    """
    Merges daily/monthly 5m Parquet files into a single globally (ident, ts)-sorted
    Parquet file using bounded (<1.2 GB) memory by streaming symbol batches in sorted order.
    """
    if not parquet_files:
        return 0

    scan_opts = pl.ScanCastOptions(
        datetime_cast=['millisecond-upcast', 'microsecond-downcast', 'nanosecond-downcast']
    )
    all_idents = sorted(
        pl.scan_parquet(parquet_files, cast_options=scan_opts)
        .select('ident')
        .unique()
        .collect()['ident']
        .drop_nulls()
        .to_list()
    )
    if not all_idents:
        return 0

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    writer: pq.ParquetWriter | None = None
    total_rows = 0

    try:
        for i in range(0, len(all_idents), ident_batch_size):
            sym_batch = all_idents[i:i + ident_batch_size]
            batch_df = (
                pl.scan_parquet(parquet_files, cast_options=scan_opts)
                .filter(pl.col('ident').is_in(sym_batch))
                .collect()
                .with_columns(pl.col('ts').cast(pl.Datetime('ms')))
                .unique(subset=['ident', 'day', 'time'], keep='last')
                .sort(['ident', 'ts'])
                .select(list(QUOTES_5M_SCHEMA.keys()))
            )
            if batch_df.is_empty():
                continue
            tbl = batch_df.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(
                    str(tmp_path),
                    tbl.schema,
                    compression='zstd',
                    compression_level=3,
                    write_statistics=True,
                )
            writer.write_table(tbl, row_group_size=row_group_size)
            total_rows += len(batch_df)
            del batch_df, tbl
            gc.collect()

        if writer is not None:
            writer.close()
            writer = None
            os.replace(tmp_path, target_path)
        return total_rows
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


def write_sha256sums(folder: Path) -> Path | None:
    """Computes GNU sha256sum-compatible checksums for all .parquet files in folder."""
    if not folder.exists():
        return None
    pq_files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == '.parquet')
    if not pq_files:
        return None
    lines = []
    for p in pq_files:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.name}\n")
    out_path = folder / 'SHA256SUMS'
    tmp_path = folder / f".SHA256SUMS.{os.getpid()}.tmp"
    tmp_path.write_text(''.join(lines), encoding='utf-8')
    os.replace(tmp_path, out_path)
    return out_path


def _parse_date_col_expr(col_name: str) -> pl.Expr:
    """Safely parses ISO date strings ('2026-11-12T00:00:00Z' or '2026-11-12') or YYYYMMDD floats into pl.Date."""
    s = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    # Handle both '2026-07-15...' and '20260715' / '20260715.0'
    cleaned = (
        pl.when(s.str.contains('-'))
        .then(s.str.slice(0, 10))
        .otherwise(
            pl.when(s.str.slice(0, 8).str.contains(r'^\d{8}$'))
            .then(
                s.str.slice(0, 4) + pl.lit('-') + s.str.slice(4, 2) + pl.lit('-') + s.str.slice(6, 2)
            )
            .otherwise(pl.lit(None, dtype=pl.Utf8))
        )
    )
    return cleaned.str.to_date('%Y-%m-%d', strict=False).alias(col_name)


def clean_5m_quotes_df(
    raw_quotes_df: pl.DataFrame,
    day_str: str,
    time_str: str,
    prev_tick_df: pl.DataFrame | None = None,
    log_error_symbols_fn: Callable[[list], None] | None = None,
    log_error_categories_fn: Callable[[list, str], None] | None = None,
    is_backfilled: bool = False,
) -> pl.DataFrame:
    """
    Cleans a raw Schwab quotes DataFrame into the canonical QUOTES_5M_SCHEMA:
      - Extracts & logs invalidSymbols from 'errors' rows
      - Preserves lossless string categories while logging unseen codes
      - Sanitizes extended-hours 0.0 sentinel prices when extended.quoteTime == 0
      - Computes incremental bar_volume_5m when prev_tick_df is from the same day
    """
    df = raw_quotes_df
    if 'ident' in df.columns:
        error_rows = df.filter(pl.col('ident') == 'errors')
        if not error_rows.is_empty() and log_error_symbols_fn is not None:
            err_syms: list[str] = []
            for err_col in ('invalid_symbols', 'invalidSymbols'):
                if err_col in error_rows.columns:
                    for val in error_rows[err_col].drop_nulls().to_list():
                        if isinstance(val, list):
                            err_syms.extend(str(x) for x in val if x)
                        elif val:
                            err_syms.append(str(val))
            if err_syms:
                log_error_symbols_fn(sorted(set(err_syms)))
        df = df.filter(pl.col('ident') != 'errors')

    if df.is_empty():
        return pl.DataFrame(schema=QUOTES_5M_SCHEMA)

    # Non-destructive category check on quote.securityStatus
    if 'quote.securityStatus' in df.columns and log_error_categories_fn is not None:
        seen = [
            str(s) for s in df['quote.securityStatus'].drop_nulls().unique().to_list()
            if str(s) not in KNOWN_SECURITY_STATUS and str(s) not in ('nan', 'None', '')
        ]
        if seen:
            log_error_categories_fn(seen, 'quote.securityStatus')

    dt_obj = datetime.strptime(f"{day_str[:10]} {time_str[:5]}", "%Y-%m-%d %H:%M")
    day_val = dt_obj.date()

    exprs: list[pl.Expr] = [
        pl.lit(day_val, dtype=pl.Date).alias('day'),
        pl.lit(time_str[:5], dtype=pl.Utf8).alias('time'),
        pl.lit(dt_obj).cast(pl.Datetime('ms')).alias('ts'),
        pl.col('ident').cast(pl.Utf8),
    ]

    for col in QUOTES_5M_BOOL_COLS:
        if col in df.columns:
            exprs.append(pl.col(col).cast(pl.Boolean, strict=False).alias(col))
        else:
            exprs.append(pl.lit(None, dtype=pl.Boolean).alias(col))

    has_ext_qtime = 'extended.quoteTime' in df.columns
    ext_zero_guarded = {'extended.askPrice', 'extended.bidPrice', 'extended.mark'}
    ext_price_cols = {'extended.askPrice', 'extended.bidPrice', 'extended.mark', 'extended.lastPrice'}

    for col in QUOTES_5M_FLOAT_COLS:
        if col not in df.columns:
            exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))
        elif col in ext_price_cols:
            c_f = pl.col(col).cast(pl.Float64, strict=False)
            cond = c_f.is_null() | c_f.is_nan() | (c_f <= 0.0)
            if col in ext_zero_guarded and has_ext_qtime:
                qt = pl.col('extended.quoteTime').cast(pl.Int64, strict=False)
                cond = cond | qt.is_null() | (qt <= 0)
            exprs.append(pl.when(cond).then(None).otherwise(c_f).cast(pl.Float64).alias(col))
        else:
            c_f = pl.col(col).cast(pl.Float64, strict=False)
            exprs.append(pl.when(c_f.is_nan()).then(None).otherwise(c_f).alias(col))

    for col in QUOTES_5M_INT_COLS:
        if col in df.columns:
            c_f = pl.col(col).cast(pl.Float64, strict=False)
            exprs.append(
                pl.when(c_f.is_null() | c_f.is_nan())
                .then(None)
                .otherwise(c_f.round(0).cast(pl.Int64, strict=False))
                .alias(col)
            )
        else:
            exprs.append(pl.lit(None, dtype=pl.Int64).alias(col))

    for col in QUOTES_5M_STR_COLS:
        if col in df.columns:
            s_col = pl.col(col).cast(pl.Utf8, strict=False)
            exprs.append(
                pl.when(s_col.is_in(['nan', 'NaN', 'None', '']))
                .then(None)
                .otherwise(s_col)
                .alias(col)
            )
        else:
            exprs.append(pl.lit(None, dtype=pl.Utf8).alias(col))

    cleaned = df.select(exprs)

    # Compute bar_volume_5m continuously across midnight & SIP session resets (23/5 & 23/7 safe)
    if 'bar_volume_5m' in df.columns:
        cleaned = cleaned.with_columns(
            df['bar_volume_5m'].cast(pl.Int64, strict=False).alias('bar_volume_5m')
        )
    elif prev_tick_df is not None and not prev_tick_df.is_empty() and 'day' in prev_tick_df.columns:
        prev_day_cutoff = day_val - timedelta(days=1)
        prev_recent = prev_tick_df.filter(
            (pl.col('day') >= prev_day_cutoff) & (pl.col('day') <= day_val)
        ).select([
            pl.col('ident'),
            pl.col('quote.totalVolume').alias('_prev_vol'),
        ])
        if not prev_recent.is_empty():
            cleaned = (
                cleaned.join(prev_recent, on='ident', how='left')
                .with_columns(
                    pl.when(pl.col('quote.totalVolume').is_null())
                    .then(None)
                    .when(pl.col('_prev_vol').is_null() | (pl.col('quote.totalVolume') < pl.col('_prev_vol')))
                    .then(pl.col('quote.totalVolume').clip(lower_bound=0))
                    .otherwise((pl.col('quote.totalVolume') - pl.col('_prev_vol')).clip(lower_bound=0))
                    .cast(pl.Int64)
                    .alias('bar_volume_5m')
                )
                .drop('_prev_vol')
            )
        else:
            cleaned = cleaned.with_columns(
                pl.col('quote.totalVolume').clip(lower_bound=0).cast(pl.Int64).alias('bar_volume_5m')
            )
    else:
        cleaned = cleaned.with_columns(
            pl.col('quote.totalVolume').clip(lower_bound=0).cast(pl.Int64).alias('bar_volume_5m')
        )

    cleaned = cleaned.with_columns(pl.lit(bool(is_backfilled), dtype=pl.Boolean).alias('is_backfilled'))
    return cleaned.select(list(QUOTES_5M_SCHEMA.keys())).sort('ident')


def write_5m_quote_tick(
    raw_quotes_df: pl.DataFrame,
    day_str: str,
    time_str: str,
    data_path: Path | None = None,
    log_error_symbols_fn: Callable[[list], None] | None = None,
    log_error_categories_fn: Callable[[list, str], None] | None = None,
) -> dict[str, Any]:
    paths = get_paths(data_path)
    latest_path = paths['staging'] / 'latest.parquet'
    prev_df = None
    if latest_path.exists():
        try:
            prev_df = pl.read_parquet(latest_path, columns=['day', 'ident', 'quote.totalVolume'])
        except Exception:
            prev_df = None

    cleaned = clean_5m_quotes_df(
        raw_quotes_df=raw_quotes_df,
        day_str=day_str,
        time_str=time_str,
        prev_tick_df=prev_df,
        log_error_symbols_fn=log_error_symbols_fn,
        log_error_categories_fn=log_error_categories_fn,
        is_backfilled=False,
    )
    if cleaned.is_empty():
        return {'success': False, 'symbols_written': 0}

    hhmm = time_str[:5].replace(':', '')
    tick_path = paths['staging'] / day_str[:10] / f"{hhmm}.parquet"
    atomic_write_parquet(cleaned, tick_path)
    atomic_write_parquet(cleaned, latest_path)

    return {
        'success': True,
        'symbols_written': len(cleaned),
        'tick_path': str(tick_path),
    }


def recompute_day_bar_volume(df_day: pl.DataFrame) -> pl.DataFrame:
    """
    Recomputes exact 5m delta bar_volume_5m across a sorted single-day DataFrame:
      - Preserves live cross-midnight delta on the day's first bar (`prev_vol is null`) when already populated
      - Detects mid-day/pre-market SIP session resets (`totalVolume < prev_vol`) and uses `totalVolume` directly
    """
    if df_day.is_empty():
        return df_day
    df_sorted = df_day.sort(['ident', 'ts'])
    prev_vol = pl.col('quote.totalVolume').shift(1).over(['ident', 'day'])
    has_existing_bar_vol = pl.col('bar_volume_5m').is_not_null() if 'bar_volume_5m' in df_sorted.columns else pl.lit(False)
    computed_delta = (
        pl.when(pl.col('quote.totalVolume').is_null())
        .then(None)
        .when(prev_vol.is_null())
        .then(
            pl.when(has_existing_bar_vol)
            .then(pl.col('bar_volume_5m'))
            .otherwise(pl.col('quote.totalVolume').clip(lower_bound=0))
        )
        .when(pl.col('quote.totalVolume') < prev_vol)
        .then(pl.col('quote.totalVolume').clip(lower_bound=0))
        .otherwise((pl.col('quote.totalVolume') - prev_vol).clip(lower_bound=0))
        .cast(pl.Int64)
    )
    return df_sorted.with_columns(
        pl.when(pl.col('is_backfilled') & has_existing_bar_vol)
        .then(pl.col('bar_volume_5m'))
        .otherwise(computed_delta)
        .alias('bar_volume_5m')
    )


def compact_day(
    day_str: str,
    data_path: Path | None = None,
    prune_old_staging: bool = True,
) -> Path | None:
    """
    Compacts data/staging/YYYY-MM-DD/*.parquet into data/months/YYYY-MM/daily/YYYY-MM-DD.parquet,
    sorted by (ident, ts) with row_group_size=100_000. Prunes staging directories >24h old.
    """
    paths = get_paths(data_path)
    d_clean = day_str[:10]
    stage_day_dir = paths['staging'] / d_clean
    ym = d_clean[:7]
    daily_out = paths['months'] / ym / 'daily' / f"{d_clean}.parquet"

    if stage_day_dir.exists():
        tick_files = sorted(stage_day_dir.glob('*.parquet'))
        if tick_files:
            frames = [pl.read_parquet(p) for p in tick_files]
            if daily_out.exists():
                frames.insert(0, pl.read_parquet(daily_out))
            combined = (
                pl.concat(frames, how='diagonal_relaxed')
                .with_columns(pl.col('ts').cast(pl.Datetime('ms')))
                .unique(subset=['ident', 'day', 'time'], keep='last')
            )
            combined = recompute_day_bar_volume(combined)
            atomic_write_parquet(combined, daily_out, row_group_size=100_000)

    if prune_old_staging and paths['staging'].exists():
        cutoff = now_et().date().strftime('%Y-%m-%d')
        for child in paths['staging'].iterdir():
            if child.is_dir() and len(child.name) == 10 and child.name < cutoff:
                compacted_check = paths['months'] / child.name[:7] / 'daily' / f"{child.name}.parquet"
                closed_check = paths['months'] / child.name[:7] / 'quotes_5m.parquet'
                if compacted_check.exists() or closed_check.exists():
                    shutil.rmtree(child, ignore_errors=True)

    return daily_out if daily_out.exists() else None


def compact_month(
    year: int,
    month: int,
    data_path: Path | None = None,
    overwrite_existing: bool = True,
) -> Path | None:
    """
    Consolidates all daily files (and any uncompacted staging days) for YYYY-MM into
    data/months/YYYY-MM/quotes_5m.parquet (sorted by ident, ts), syncs edgar_filings.parquet,
    removes daily/ if the month is in the past, and writes SHA256SUMS.
    """
    paths = get_paths(data_path)
    ym = f"{int(year):04d}-{int(month):02d}"
    month_dir = paths['months'] / ym
    out_quotes = month_dir / 'quotes_5m.parquet'

    if out_quotes.exists() and not overwrite_existing:
        write_sha256sums(month_dir)
        return out_quotes

    # First compact any staging folders belonging to this month (except today if still live)
    today_str = now_et().strftime('%Y-%m-%d')
    if paths['staging'].exists():
        for s_dir in sorted(paths['staging'].iterdir()):
            if s_dir.is_dir() and s_dir.name.startswith(ym) and s_dir.name != today_str:
                compact_day(s_dir.name, data_path=data_path, prune_old_staging=False)

    daily_dir = month_dir / 'daily'
    daily_files = sorted(daily_dir.glob('*.parquet')) if daily_dir.exists() else []

    # Also compact today's staging ticks to a temp file if compacting the active month
    stage_today_dir = paths['staging'] / today_str
    today_ticks = sorted(stage_today_dir.glob('*.parquet')) if (today_str.startswith(ym) and stage_today_dir.exists()) else []
    temp_today_pq: Path | None = None
    if today_ticks:
        t_df = pl.concat([pl.read_parquet(p) for p in today_ticks], how='diagonal_relaxed')
        t_df = recompute_day_bar_volume(t_df.unique(subset=['ident', 'day', 'time'], keep='last'))
        temp_today_pq = month_dir / f".today_stage_{os.getpid()}.tmp.parquet"
        atomic_write_parquet(t_df, temp_today_pq)
        del t_df

    source_files: list[Path] = []
    if out_quotes.exists() and (daily_files or temp_today_pq):
        source_files.append(out_quotes)
    source_files.extend(daily_files)
    if temp_today_pq is not None:
        source_files.append(temp_today_pq)

    now_dt = now_et()
    is_closed_month = (int(year), int(month)) < (now_dt.year, now_dt.month)

    try:
        if source_files:
            stream_merge_5m_files_sorted(source_files, out_quotes, row_group_size=100_000)
            if is_closed_month and daily_dir.exists():
                shutil.rmtree(daily_dir, ignore_errors=True)
                if paths['staging'].exists():
                    for s_dir in list(paths['staging'].iterdir()):
                        if s_dir.is_dir() and s_dir.name.startswith(ym):
                            shutil.rmtree(s_dir, ignore_errors=True)
    finally:
        if temp_today_pq is not None and temp_today_pq.exists():
            temp_today_pq.unlink(missing_ok=True)

    # Sync self-contained monthly edgar_filings.parquet if global EDGAR history exists
    all_edgar = paths['historic_daily'] / 'edgar_filings_all.parquet'
    if all_edgar.exists() and month_dir.exists():
        try:
            from logic.lib_edgar import sync_month_edgar_parquet
            sync_month_edgar_parquet(int(year), int(month), months_dir=paths['months'], all_filings_path=all_edgar)
        except Exception:
            pass

    if month_dir.exists():
        write_sha256sums(month_dir)
    return out_quotes if out_quotes.exists() else None


def write_1d_fundamentals(
    raw_df: pl.DataFrame,
    day_str: str,
    data_path: Path | None = None,
    log_error_symbols_fn: Callable[[list], None] | None = None,
    log_error_categories_fn: Callable[[list, str], None] | None = None,
) -> bool:
    """
    Cleans and upserts daily Schwab fundamental & reference variables into
    data/months/YYYY-MM/fundamentals_1d.parquet with lossless String & Date types.
    """
    paths = get_paths(data_path)
    df = raw_df
    if 'ident' in df.columns:
        error_rows = df.filter(pl.col('ident') == 'errors')
        if not error_rows.is_empty() and log_error_symbols_fn is not None:
            err_syms: list[str] = []
            for err_col in ('invalid_symbols', 'invalidSymbols'):
                if err_col in error_rows.columns:
                    for val in error_rows[err_col].drop_nulls().to_list():
                        if isinstance(val, list):
                            err_syms.extend(str(x) for x in val if x)
                        elif val:
                            err_syms.append(str(val))
            if err_syms:
                log_error_symbols_fn(sorted(set(err_syms)))
        df = df.filter(pl.col('ident') != 'errors')

    if df.is_empty():
        return False

    if log_error_categories_fn is not None:
        if 'assetSubType' in df.columns:
            unseen_sub = [
                str(s) for s in df['assetSubType'].drop_nulls().unique().to_list()
                if str(s) not in KNOWN_ASSET_SUBTYPES and str(s) not in ('nan', 'None', '')
            ]
            if unseen_sub:
                log_error_categories_fn(unseen_sub, 'assetSubType')
        if 'reference.exchange' in df.columns:
            unseen_ex = [
                str(s) for s in df['reference.exchange'].drop_nulls().unique().to_list()
                if str(s) not in KNOWN_EXCHANGES and str(s) not in ('nan', 'None', '')
            ]
            if unseen_ex:
                log_error_categories_fn(unseen_ex, 'reference.exchange')

    day_val = date.fromisoformat(day_str[:10])
    ym = day_str[:7]
    out_path = paths['months'] / ym / 'fundamentals_1d.parquet'

    exprs: list[pl.Expr] = [
        pl.lit(day_val, dtype=pl.Date).alias('day'),
        pl.col('ident').cast(pl.Utf8),
    ]
    for col in FUNDAMENTALS_1D_STR_COLS:
        if col in df.columns:
            s = pl.col(col).cast(pl.Utf8, strict=False)
            exprs.append(pl.when(s.is_in(['nan', 'NaN', 'None', ''])).then(None).otherwise(s).alias(col))
        else:
            exprs.append(pl.lit(None, dtype=pl.Utf8).alias(col))

    for col in FUNDAMENTALS_1D_BOOL_COLS:
        if col in df.columns:
            exprs.append(pl.col(col).cast(pl.Boolean, strict=False).alias(col))
        else:
            exprs.append(pl.lit(None, dtype=pl.Boolean).alias(col))

    for col in FUNDAMENTALS_1D_INT_COLS:
        if col in df.columns:
            c_f = pl.col(col).cast(pl.Float64, strict=False)
            exprs.append(
                pl.when(c_f.is_null() | c_f.is_nan())
                .then(None)
                .otherwise(c_f.round(0).cast(pl.Int64, strict=False))
                .alias(col)
            )
        else:
            exprs.append(pl.lit(None, dtype=pl.Int64).alias(col))

    for col in FUNDAMENTALS_1D_FLOAT_COLS:
        if col in df.columns:
            c_f = pl.col(col).cast(pl.Float64, strict=False)
            exprs.append(pl.when(c_f.is_nan()).then(None).otherwise(c_f).alias(col))
        else:
            exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))

    for col in FUNDAMENTALS_1D_DATE_COLS:
        if col in df.columns:
            exprs.append(_parse_date_col_expr(col))
        else:
            exprs.append(pl.lit(None, dtype=pl.Date).alias(col))

    cleaned = df.select(exprs).select(list(FUNDAMENTALS_1D_SCHEMA.keys()))

    if out_path.exists():
        existing = pl.read_parquet(out_path).filter(pl.col('day') != day_val)
        merged = pl.concat([existing, cleaned], how='diagonal_relaxed').sort(['ident', 'day'])
    else:
        merged = cleaned.sort(['ident', 'day'])

    atomic_write_parquet(merged, out_path)
    return True


def safe_write_bars_1d(
    merged: pl.DataFrame,
    bars_path: Path,
    min_expected_rows: int = 0,
) -> None:
    """
    Pre-swap validation gate + rolling `.bak` rotation before updating `bars_1d.parquet`.
    Validates schema columns, clamps OHLC bounds (`low <= open,close <= high`), enforces
    non-shrinking row count and `null_close == 0`, rotates a `.bak` backup, and atomically replaces.
    """
    missing_cols = [c for c in BARS_1D_SCHEMA if c not in merged.columns]
    if missing_cols:
        raise ValueError(f"bars_1d schema validation failed; missing columns: {missing_cols}")

    if merged.height < int(min_expected_rows):
        raise ValueError(
            f"bars_1d row-count regression blocked: {merged.height:,} < expected minimum {int(min_expected_rows):,}"
        )

    null_close = int(merged['close'].null_count())
    if null_close > 0:
        raise ValueError(f"bars_1d validation failed: {null_close} null close values")

    sanitized = merged.with_columns([
        pl.max_horizontal(['open', 'high', 'low', 'close']).alias('high'),
        pl.min_horizontal(['open', 'high', 'low', 'close']).alias('low'),
    ])

    if bars_path.exists():
        bak_path = bars_path.with_name(f"{bars_path.name}.bak")
        shutil.copy2(bars_path, bak_path)

    atomic_write_parquet(sanitized, bars_path, row_group_size=250_000)


def append_daily_bars_from_quotes(
    day_str: str,
    quotes_df: pl.DataFrame,
    data_path: Path | None = None,
) -> int:
    """
    Appends/upserts today's actual (unadjusted as-traded) daily OHLCV bar across all symbols
    into data/historic_daily/bars_1d.parquet directly from the post-close batch quotes() snapshot
    in <0.1s with ZERO per-stock price_history API calls.
    """
    if quotes_df is None or quotes_df.is_empty():
        return 0
    paths = get_paths(data_path)
    bars_path = paths['historic_daily'] / 'bars_1d.parquet'
    day_val = date.fromisoformat(day_str[:10])

    df = quotes_df.filter(pl.col('ident') != 'errors') if 'ident' in quotes_df.columns else quotes_df
    if df.is_empty():
        return 0

    def _col_or_null(name: str) -> pl.Expr:
        return pl.col(name).cast(pl.Float64, strict=False) if name in df.columns else pl.lit(None, dtype=pl.Float64)

    close_expr = pl.coalesce([
        pl.when(_col_or_null('regular.regularMarketLastPrice') > 0).then(_col_or_null('regular.regularMarketLastPrice')).otherwise(None),
        pl.when(_col_or_null('quote.mark') > 0).then(_col_or_null('quote.mark')).otherwise(None),
        pl.when(_col_or_null('quote.lastPrice') > 0).then(_col_or_null('quote.lastPrice')).otherwise(None),
    ])
    open_expr = pl.when(_col_or_null('quote.openPrice') > 0).then(_col_or_null('quote.openPrice')).otherwise(close_expr)
    high_expr = pl.when(_col_or_null('quote.highPrice') > 0).then(_col_or_null('quote.highPrice')).otherwise(pl.max_horizontal(open_expr, close_expr))
    low_expr = pl.when(_col_or_null('quote.lowPrice') > 0).then(_col_or_null('quote.lowPrice')).otherwise(pl.min_horizontal(open_expr, close_expr))
    vol_raw = _col_or_null('quote.totalVolume')
    vol_expr = pl.when(vol_raw.is_null() | vol_raw.is_nan() | (vol_raw < 0)).then(0).otherwise(vol_raw.round(0).cast(pl.Int64))

    daily_rows = (
        df.select([
            pl.lit(day_val, dtype=pl.Date).alias('day'),
            pl.col('ident').cast(pl.Utf8),
            open_expr.alias('open'),
            high_expr.alias('high'),
            low_expr.alias('low'),
            close_expr.alias('close'),
            vol_expr.alias('volume'),
            pl.lit('schwab_quotes_eod', dtype=pl.Utf8).alias('source'),
        ])
        .filter(pl.col('close').is_not_null() & (pl.col('close') > 0) & (pl.col('volume') > 0))
    )
    if daily_rows.is_empty():
        return 0

    min_rows = 0
    if bars_path.exists():
        existing = pl.read_parquet(bars_path).filter(pl.col('day') != day_val)
        min_rows = existing.height
        merged = pl.concat([existing, daily_rows], how='diagonal_relaxed').sort(['ident', 'day'])
    else:
        merged = daily_rows.sort(['ident', 'day'])

    safe_write_bars_1d(merged, bars_path, min_expected_rows=min_rows)
    return len(daily_rows)


def unadjust_schwab_daily_candles(
    candles: list[dict],
    symbol: str,
    splits: list[dict],
    special_divs: list[dict] | None = None,
) -> pl.DataFrame:
    """
    Converts Schwab's split/special-dividend-adjusted daily price_history candles back
    into actual (as-traded) OHLCV using historical split events (date, ratio) and
    optional special cash dividends (date, amount, type), self-verifying continuity across
    each event ex-date so unadjusted raw Schwab candles are never double-adjusted.
    """
    if not candles:
        return pl.DataFrame(schema=BARS_1D_SCHEMA)

    # Pre-parse and sort raw candles ascending by trading day (keep last on duplicate day)
    by_day: dict[str, tuple[float, float, float, float, float]] = {}
    for c in candles:
        ts_ms = c.get('datetime')
        if ts_ms is None:
            continue
        d_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime('%Y-%m-%d')
        by_day[d_str] = (
            float(c['open']),
            float(c['high']),
            float(c['low']),
            float(c['close']),
            float(c.get('volume') or 0),
        )
    if not by_day:
        return pl.DataFrame(schema=BARS_1D_SCHEMA)

    sorted_days = sorted(by_day.keys())
    raw = [by_day[d] for d in sorted_days]
    day_dates = [date.fromisoformat(d) for d in sorted_days]

    # Sort splits ascending by ex_date: list of (date_str, split_ratio = split_to / split_from)
    valid_splits = sorted(
        [(str(s['date'])[:10], float(s['ratio'])) for s in splits if s.get('date') and float(s.get('ratio') or 0) > 0],
        key=lambda x: x[0],
    )

    # Self-verify splits against raw candle continuity when both neighbors exist in the window:
    # skip any split where Schwab left raw candles already unadjusted across s_date.
    applied_splits: list[tuple[str, float]] = []
    for s_date, s_ratio in valid_splits:
        if abs(math.log(s_ratio)) > 0.04:
            idx = bisect_left(sorted_days, s_date)
            prev_i = idx - 1
            while prev_i >= 0 and raw[prev_i][3] <= 0:
                prev_i -= 1
            s_dt = date.fromisoformat(s_date)
            ex_i = idx
            while ex_i < len(sorted_days) and (day_dates[ex_i] - s_dt).days <= 10:
                if raw[ex_i][3] > 0:
                    break
                ex_i += 1
            else:
                ex_i = -1
            if prev_i >= 0 and 0 <= ex_i < len(sorted_days):
                c_prev = raw[prev_i][3]
                c_ex = raw[ex_i][3]
                if abs(math.log(c_ex / c_prev)) >= abs(math.log((c_ex * s_ratio) / c_prev)):
                    continue
        applied_splits.append((s_date, s_ratio))

    # Pass 1: unadjust splits on all bars with day < s_date
    unadj: list[list[float]] = []
    for d_str, (ro, rh, rl, rcl, rvol) in zip(sorted_days, raw):
        cum_future_split = 1.0
        for s_date, s_ratio in applied_splits:
            if s_date > d_str:
                cum_future_split *= s_ratio
        unadj.append([
            ro * cum_future_split,
            rh * cum_future_split,
            rl * cum_future_split,
            rcl * cum_future_split,
            rvol / cum_future_split,
        ])

    # Pass 2: self-verifying add-back for special dividends Schwab subtracted dollar-for-dollar
    if special_divs:
        day_to_idx = {d: i for i, d in enumerate(sorted_days)}
        cand_divs: list[tuple[str, float, str]] = []
        for dv in special_divs:
            d_ex = str(dv.get('date') or '')[:10]
            amt = float(dv.get('amount') or 0)
            dtype = str(dv.get('type') or 'SC')
            if d_ex and amt >= 0.50:
                cand_divs.append((d_ex, amt, dtype))
        cand_divs.sort(key=lambda x: x[0])

        accepted_divs: list[tuple[str, float]] = []
        for d_ex, amt, dtype in cand_divs:
            ex_i = day_to_idx.get(d_ex)
            if ex_i is None or ex_i == 0:
                continue
            prev_c = unadj[ex_i - 1][3]
            ex_o = unadj[ex_i][0]
            if ex_o <= 0:
                continue
            yield_pct = amt / ex_o
            if yield_pct > 0.85:
                continue
            gap_frac = (prev_c - ex_o) / amt
            is_sub_sc = dtype == 'SC' and yield_pct >= 0.02 and abs(gap_frac) < 0.35
            is_sub_cd = (
                dtype == 'CD'
                and amt >= 5.0
                and 0.04 <= yield_pct <= 0.25
                and abs(gap_frac) < 0.25
                and abs(prev_c - ex_o) / ex_o < 0.03
            )
            if is_sub_sc or is_sub_cd:
                accepted_divs.append((d_ex, amt))

        if accepted_divs:
            for i, d_str in enumerate(sorted_days):
                add_amt = 0.0
                for d_ex, amt in accepted_divs:
                    if d_str < d_ex:
                        # Scale post-split ex-date dividend into pre-split share units on d_str
                        split_between = 1.0
                        for s_date, s_ratio in applied_splits:
                            if d_str < s_date <= d_ex:
                                split_between *= s_ratio
                        add_amt += amt * split_between
                if add_amt != 0.0:
                    unadj[i][0] += add_amt
                    unadj[i][1] += add_amt
                    unadj[i][2] += add_amt
                    unadj[i][3] += add_amt

    rows = []
    for d_str, (uo, uh, ul, ucl, uvol) in zip(sorted_days, unadj):
        o = round(uo, 4)
        h_raw = round(uh, 4)
        l_raw = round(ul, 4)
        cl = round(ucl, 4)
        if cl <= 0:
            continue
        h = max(o, h_raw, l_raw, cl)
        l = min(o, h_raw, l_raw, cl)
        vol = int(round(uvol))
        rows.append({
            'day': d_str,
            'ident': symbol,
            'open': o,
            'high': h,
            'low': l,
            'close': cl,
            'volume': vol,
            'source': 'schwab_hist_unadj',
        })

    if not rows:
        return pl.DataFrame(schema=BARS_1D_SCHEMA)

    return (
        pl.DataFrame(rows, infer_schema_length=None, strict=False)
        .with_columns([
            pl.col('day').str.to_date('%Y-%m-%d'),
            pl.col('ident').cast(pl.Utf8),
            pl.col('open').cast(pl.Float64),
            pl.col('high').cast(pl.Float64),
            pl.col('low').cast(pl.Float64),
            pl.col('close').cast(pl.Float64),
            pl.col('volume').cast(pl.Int64),
            pl.col('source').cast(pl.Utf8),
        ])
        .unique(subset=['ident', 'day'], keep='last')
        .sort(['ident', 'day'])
    )


def save_corporate_actions_range(
    start_day: str,
    end_day: str | None = None,
    data_path: Path | None = None,
    symbols: list[str] | None = None,
    use_polygon: bool | None = None,
) -> pl.DataFrame:
    """
    Fetches corporate actions over [start_day, end_day] indexed strictly by EX-DATE using:
      1. Polygon/Massive market-wide v3 splits & dividends (Primary — 2 HTTP calls total)
      2. Alpaca CorporateActionsClient over [start-45d, end+15d] (Secondary — catches stock_dividends & symbol renames)
      3. Local Schwab fundamentals_1d.parquet fallback (Tertiary — divExDate == ex_date)
        Upserts into months/YYYY-MM/corporate_actions.parquet and historic_daily/corporate_actions_all.parquet.
    """
    paths = get_paths(data_path)
    s_str = start_day[:10]
    e_str = (end_day or start_day)[:10]
    s_dt = date.fromisoformat(s_str)
    e_dt = date.fromisoformat(e_str)
    is_live_path = paths['base'].resolve() == DEFAULT_DATA_PATH.resolve()
    if use_polygon is None:
        use_polygon = is_live_path

    # Keyed by (ex_date_str, ident, category['split'|'div'])
    events: dict[tuple[str, str, str], dict[str, Any]] = {}
    allowed_syms = set(symbols) if symbols else None

    # 1. Primary: Polygon / Massive market-wide splits & dividends
    if use_polygon:
        try:
            from logic.lib_clients import fetch_polygon_splits, fetch_polygon_dividends
            poly_splits = fetch_polygon_splits(s_str, e_str)
            for sp in poly_splits:
                raw_sym = sp.get('ticker')
                ex_d = str(sp.get('execution_date') or '')[:10]
                sf = float(sp.get('split_from') or 0)
                st = float(sp.get('split_to') or 0)
                if not raw_sym or not ex_d or sf <= 0 or st <= 0:
                    continue
                sym = UM._clean_symbol(str(raw_sym))
                if allowed_syms is not None and sym not in allowed_syms:
                    continue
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

            poly_divs = fetch_polygon_dividends(s_str, e_str)
            for dv in poly_divs:
                raw_sym = dv.get('ticker')
                ex_d = str(dv.get('ex_dividend_date') or '')[:10]
                amt = float(dv.get('cash_amount') or 0)
                if not raw_sym or not ex_d or amt <= 0:
                    continue
                sym = UM._clean_symbol(str(raw_sym))
                if allowed_syms is not None and sym not in allowed_syms:
                    continue
                key = (ex_d, sym, 'div')
                # Sum multiple same-day distributions (e.g. regular CD + special SC on same ex-date)
                if key in events and events[key]['source'] == 'polygon':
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
        except Exception as e:
            print(f"Polygon corporate actions warning ({s_str}..{e_str}): {e}")

    # 2. Secondary: Alpaca CorporateActionsClient with wide process_date window so ex_date != payable_date isn't missed
    try:
        from logic.lib_clients import create_client_alpaca_corporate_actions
        from alpaca.data.requests import CorporateActionsRequest

        client = create_client_alpaca_corporate_actions()
        alpaca_syms = symbols
        if alpaca_syms is None:
            try:
                alpaca_syms = UM.return_universe_list(UM.universe_dict and 'u00')
            except Exception:
                alpaca_syms = []

        # Query widened window on single-day / short-range runs to bridge process_date vs ex_date
        q_start = (s_dt - timedelta(days=45)).strftime('%Y-%m-%d') if (e_dt - s_dt).days <= 35 else s_str
        q_end = (e_dt + timedelta(days=30)).strftime('%Y-%m-%d') if (e_dt - s_dt).days <= 35 else e_str

        # Note: if Polygon already succeeded on a 10k-symbol live run, we can query Alpaca without symbol-batching
        # by passing types=['forward_split', 'reverse_split', 'stock_dividend'] (1 call!) or batching when symbols is small/Polygon empty
        if events and len(alpaca_syms) > 500:
            req = CorporateActionsRequest(
                types=['forward_split', 'reverse_split', 'unit_split', 'stock_dividend'],
                start=q_start,
                end=q_end,
            )
            raw_batches = [client.get_corporate_actions(req)]
        else:
            raw_batches = []
            batch_size = 200
            for i in range(0, len(alpaca_syms), batch_size):
                batch = alpaca_syms[i:i + batch_size]
                req = CorporateActionsRequest(symbols=batch, start=q_start, end=q_end)
                raw_batches.append(client.get_corporate_actions(req))

        for raw_data in raw_batches:
            if not isinstance(raw_data, dict):
                continue
            for spl_type, act_label in (('forward_splits', 'forward_split'), ('reverse_splits', 'reverse_split')):
                for spl in raw_data.get(spl_type, []):
                    ex_d = str(spl.get('ex_date') or '')[:10]
                    sym = UM._clean_symbol(str(spl.get('symbol') or ''))
                    if not sym or not (s_str <= ex_d <= e_str):
                        continue
                    if allowed_syms is not None and sym not in allowed_syms:
                        continue
                    old_r = float(spl.get('old_rate') or 1.0)
                    new_r = float(spl.get('new_rate') or 1.0)
                    ratio = new_r / old_r if old_r != 0 else 1.0
                    if abs(ratio - 1.0) <= 1e-6:
                        continue
                    key = (ex_d, sym, 'split')
                    if key not in events:
                        events[key] = {
                            'ex_date': ex_d,
                            'payable_date': str(spl.get('payable_date') or '')[:10] or None,
                            'declaration_date': None,
                            'ident': sym,
                            'action_type': act_label,
                            'corporate.splitRatio': ratio,
                            'corporate.divAmount': None,
                            'dividend_type': None,
                            'new_symbol': spl.get('new_symbol'),
                            'source': 'alpaca',
                        }
                    elif spl.get('new_symbol') and not events[key].get('new_symbol'):
                        events[key]['new_symbol'] = spl.get('new_symbol')

            for sdiv in raw_data.get('stock_dividends', []):
                ex_d = str(sdiv.get('ex_date') or '')[:10]
                sym = UM._clean_symbol(str(sdiv.get('symbol') or ''))
                rate = float(sdiv.get('rate') or 0.0)
                if not sym or rate <= 0 or not (s_str <= ex_d <= e_str):
                    continue
                if allowed_syms is not None and sym not in allowed_syms:
                    continue
                key = (ex_d, sym, 'split')
                if key not in events:
                    events[key] = {
                        'ex_date': ex_d,
                        'payable_date': str(sdiv.get('payable_date') or '')[:10] or None,
                        'declaration_date': None,
                        'ident': sym,
                        'action_type': 'stock_dividend',
                        'corporate.splitRatio': 1.0 + rate,
                        'corporate.divAmount': None,
                        'dividend_type': None,
                        'new_symbol': None,
                        'source': 'alpaca',
                    }

            for cdiv in raw_data.get('cash_dividends', []):
                ex_d = str(cdiv.get('ex_date') or '')[:10]
                sym = UM._clean_symbol(str(cdiv.get('symbol') or ''))
                amt = float(cdiv.get('rate') or cdiv.get('amount') or 0.0)
                if not sym or amt <= 0 or not (s_str <= ex_d <= e_str):
                    continue
                if allowed_syms is not None and sym not in allowed_syms:
                    continue
                key = (ex_d, sym, 'div')
                if key not in events:
                    events[key] = {
                        'ex_date': ex_d,
                        'payable_date': str(cdiv.get('payable_date') or '')[:10] or None,
                        'declaration_date': None,
                        'ident': sym,
                        'action_type': 'cash_dividend',
                        'corporate.splitRatio': None,
                        'corporate.divAmount': amt,
                        'dividend_type': 'SC' if cdiv.get('special') else 'CD',
                        'new_symbol': None,
                        'source': 'alpaca',
                    }
    except Exception as e:
        print(f"Alpaca query failed for {s_str}: {e}")

    # 3. Tertiary fallback: Local Schwab fundamentals_1d.parquet (divExDate in [s_dt, e_dt])
    cur_m = date(s_dt.year, s_dt.month, 1)
    end_m = date(e_dt.year, e_dt.month, 1)
    while cur_m <= end_m:
        ym = f"{cur_m.year:04d}-{cur_m.month:02d}"
        f1d_path = paths['months'] / ym / 'fundamentals_1d.parquet'
        if f1d_path.exists():
            try:
                f_df = pl.read_parquet(
                    f1d_path,
                    columns=['day', 'ident', 'fundamental.divExDate', 'fundamental.divPayAmount', 'fundamental.divPayDate', 'fundamental.declarationDate'],
                )
                cand = (
                    f_df.filter(
                        pl.col('fundamental.divExDate').is_not_null()
                        & (pl.col('fundamental.divExDate') >= s_dt)
                        & (pl.col('fundamental.divExDate') <= e_dt)
                        & pl.col('fundamental.divPayAmount').is_not_null()
                        & (pl.col('fundamental.divPayAmount') > 0)
                    )
                    .sort('day')
                    .unique(subset=['ident', 'fundamental.divExDate'], keep='last')
                )
                for r in cand.iter_rows(named=True):
                    ex_d = r['fundamental.divExDate'].strftime('%Y-%m-%d')
                    sym = r['ident']
                    if allowed_syms is not None and sym not in allowed_syms:
                        continue
                    key = (ex_d, sym, 'div')
                    if key not in events:
                        events[key] = {
                            'ex_date': ex_d,
                            'payable_date': r['fundamental.divPayDate'].strftime('%Y-%m-%d') if r.get('fundamental.divPayDate') else None,
                            'declaration_date': r['fundamental.declarationDate'].strftime('%Y-%m-%d') if r.get('fundamental.declarationDate') else None,
                            'ident': sym,
                            'action_type': 'cash_dividend',
                            'corporate.splitRatio': None,
                            'corporate.divAmount': float(r['fundamental.divPayAmount']),
                            'dividend_type': 'CD',
                            'new_symbol': None,
                            'source': 'schwab',
                        }
            except Exception:
                pass
        cur_m = (cur_m.replace(day=28) + timedelta(days=4)).replace(day=1)

    if not events:
        new_df = pl.DataFrame(schema=CORPORATE_ACTIONS_SCHEMA)
    else:
        raw_ev = pl.DataFrame(list(events.values()), infer_schema_length=None)
        new_df = raw_ev.select([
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

    # Upsert into each touched month's corporate_actions.parquet
    cur_m = date(s_dt.year, s_dt.month, 1)
    while cur_m <= end_m:
        ym = f"{cur_m.year:04d}-{cur_m.month:02d}"
        m_next = (cur_m.replace(day=28) + timedelta(days=4)).replace(day=1)
        ca_path = paths['months'] / ym / 'corporate_actions.parquet'
        m_slice = new_df.filter((pl.col('ex_date') >= cur_m) & (pl.col('ex_date') < m_next))
        if ca_path.exists():
            existing = pl.read_parquet(ca_path).filter(
                ~((pl.col('ex_date') >= max(s_dt, cur_m)) & (pl.col('ex_date') <= min(e_dt, m_next - timedelta(days=1))))
            )
            merged_m = pl.concat([existing, m_slice], how='diagonal_relaxed').sort(['ex_date', 'ident', 'action_type'])
            atomic_write_parquet(merged_m, ca_path)
        elif not m_slice.is_empty() or (paths['months'] / ym).exists():
            atomic_write_parquet(m_slice, ca_path)
        cur_m = m_next

    # Upsert into historic_daily/corporate_actions_all.parquet when present or on live path
    all_ca_path = paths['historic_daily'] / 'corporate_actions_all.parquet'
    if is_live_path or all_ca_path.exists():
        if all_ca_path.exists():
            existing_all = pl.read_parquet(all_ca_path).filter(~((pl.col('ex_date') >= s_dt) & (pl.col('ex_date') <= e_dt)))
            merged_all = pl.concat([existing_all, new_df], how='diagonal_relaxed').sort(['ex_date', 'ident', 'action_type'])
        else:
            merged_all = new_df
        if not merged_all.is_empty() or all_ca_path.exists():
            atomic_write_parquet(merged_all, all_ca_path)

    return new_df


def backfill_intraday_day_from_schwab(
    day_str: str,
    symbols: list[str],
    data_path: Path | None = None,
    pace_seconds: float = 0.55,
) -> Path | None:
    """
    Recovers missed 5-minute intraday bars for day_str (up to ~6.5 months back) from Schwab's
    price_history(frequencyType='minute', frequency=5, needExtendedHoursData=True) endpoint,
    marking rows with is_backfilled=True.
    """
    from zoneinfo import ZoneInfo
    from logic.lib_clients import create_client_schwab

    paths = get_paths(data_path)
    et_tz = ZoneInfo('America/New_York')
    d_val = date.fromisoformat(day_str[:10])
    start_dt = datetime(d_val.year, d_val.month, d_val.day, 0, 0, 0, tzinfo=et_tz)
    end_dt = datetime(d_val.year, d_val.month, d_val.day, 23, 59, 59, tzinfo=et_tz)

    client = create_client_schwab()
    rows: list[dict[str, Any]] = []
    try:
        for idx, sym in enumerate(symbols):
            try:
                resp = client.price_history(
                    sym,
                    periodType='day',
                    frequencyType='minute',
                    frequency=5,
                    startDate=start_dt,
                    endDate=end_dt,
                    needExtendedHoursData=True,
                ).json()
                candles = resp.get('candles') or []
                cum_vol = 0
                rth_open = None
                rth_high = -np.inf
                rth_low = np.inf
                for c in candles:
                    dt_et = datetime.fromtimestamp(c['datetime'] / 1000.0, tz=et_tz)
                    if dt_et.date() != d_val:
                        continue
                    t_str = dt_et.strftime('%H:%M')
                    b_vol = int(c.get('volume') or 0)
                    cum_vol += b_vol
                    cl = float(c['close'])
                    hi = float(c['high'])
                    lo = float(c['low'])
                    op = float(c['open'])
                    if '09:30' <= t_str <= '16:00':
                        if rth_open is None:
                            rth_open = op
                        rth_high = max(rth_high, hi)
                        rth_low = min(rth_low, lo)
                    rows.append({
                        'ident': sym,
                        'time': t_str,
                        'quote.mark': cl,
                        'quote.lastPrice': cl,
                        'quote.openPrice': rth_open if rth_open is not None else op,
                        'quote.highPrice': rth_high if rth_high > -np.inf else hi,
                        'quote.lowPrice': rth_low if rth_low < np.inf else lo,
                        'quote.totalVolume': cum_vol,
                        'bar_volume_5m': b_vol,
                        'quote.securityStatus': 'Normal',
                    })
                if pace_seconds > 0 and idx + 1 < len(symbols):
                    import time as _tm
                    _tm.sleep(pace_seconds)
            except Exception:
                continue
    finally:
        if hasattr(client, 'tokens'):
            try:
                client.tokens._close()
            except Exception:
                pass

    if not rows:
        return None

    # Group by time and clean through canonical schema with is_backfilled=True
    raw_df = pl.DataFrame(rows, infer_schema_length=None, strict=False)
    frames = []
    for t_str, grp in raw_df.group_by('time', maintain_order=True):
        t_val = t_str[0] if isinstance(t_str, tuple) else str(t_str)
        frames.append(clean_5m_quotes_df(grp, day_str=day_str[:10], time_str=t_val, is_backfilled=True))

    day_df = pl.concat(frames, how='diagonal_relaxed').sort(['ident', 'ts'])
    ym = day_str[:7]
    daily_out = paths['months'] / ym / 'daily' / f"{day_str[:10]}.parquet"
    atomic_write_parquet(day_df, daily_out, row_group_size=100_000)
    return daily_out
