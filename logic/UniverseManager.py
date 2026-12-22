import ast
import json
import os
import re
import time as tm
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl
import requests
from requests.adapters import HTTPAdapter
from tradingview_screener import Column, Query

from logic.lib_clients import create_client_schwab
from logic.lib_schemas import TV_1D_SCHEMA, TV_LONG_FILE_VARS
from logic.lib_time import now_et


def _flatten_quote_payload(ident: str, payload: dict) -> dict:
    """Flatten a nested Schwab quote dictionary into dotted keys without pandas.

    Parameters
    ----------
    ident : str
        Ticker symbol identifier assigned to the ``ident`` field.
    payload : dict
        Nested Schwab quote payload dictionary for ``ident``.

    Returns
    -------
    dict
        Flat dictionary mapping dotted field names (e.g., ``'quote.mark'``) to values.

    Notes
    -----
    [AI written]
    """
    flat: dict = {'ident': ident}
    stack: list[tuple[str, dict]] = [('', payload)]
    while stack:
        prefix, obj = stack.pop()
        for k, v in obj.items():
            full_key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                stack.append((full_key, v))
            else:
                flat[full_key] = v
    return flat

class UniverseManager:
    
    universe_folder_path = Path(__file__).resolve().parent.parent / 'universes'
    data_months_path = Path(__file__).resolve().parent.parent / 'data' / 'months'
    log_base_path = Path(__file__).resolve().parent.parent / 'logs'

    long_file_vars = list(TV_LONG_FILE_VARS)
    default_exchanges = ['AMEX', 'NASDAQ', 'NYSE']

    universe_excluded_idents = [
        'MTEST',  # Official CTA/AMEX synthetic exchange test ticker
        'TEST',   # Generic exchange system test symbol
        'ZTEST',  # NASDAQ/UTP exchange test ticker
        'ZTST',   # Cboe/BATS exchange test ticker
        'NTEST',  # NYSE consolidated tape test ticker
        'ATEST',  # NYSE American exchange test ticker
        'CTEST',  # CTA/consolidated tape test ticker
        'PTEST',  # NYSE Arca exchange test ticker
        'CBOET',  # Cboe exchange test ticker
        'ZZZTT',  # CTA/AMEX test symbol
        'ZVZZT',  # NASDAQ test symbol
        'ZWZZT',  # NASDAQ test symbol
        'ZXZZT',  # NASDAQ test symbol
        'ZAZZT',  # CTA test symbol
        'ZBZZT',  # CTA test symbol
        'ZCZZT',  # CTA test symbol
        'ZIEXT',  # IEX test symbol
        'ZEXIT',  # IEX test symbol
        'ZJZZT',  # NASDAQ test symbol
        'ZVZZC',  # NASDAQ test symbol
        'ZWZZC',  # NASDAQ test symbol
    ]
    universe_excluded_pattern = r'^(?:[A-Z]?TEST|Z[A-Z]ZZ[A-Z]|ZZZT[A-Z]?)$'
    stale_invalid_min_days: int = 3
    stale_invalid_cooldown_days: int = 30

    universe_dict = {
        "u00": {
            "in": [
                Column('average_volume_30d_calc') > 400,
                Column('type').isin(['stock', 'fund']),
                Column('exchange').isin(['AMEX', 'NASDAQ', 'NYSE']),
            ],
            "out": [
                Column('average_volume_30d_calc') > 100,
                Column('type').isin(['stock', 'fund']),
                Column('exchange').isin(['AMEX', 'NASDAQ', 'NYSE']),
            ]
        },
    }

    @staticmethod
    def _clean_symbol(s: str, from_tv: bool = False) -> str:
        """Normalize ticker formatting into Schwab slash notation (``.`` -> ``/``, ``/P*`` -> ``/PR*``).

        Parameters
        ----------
        s : str
            Raw ticker symbol string to normalize.
        from_tv : bool, optional
            When ``True``, expand TradingView's single-letter preferred prefix (``/P``)
            to ``/PR`` while preserving Series R preferreds (e.g., ``C/PR`` -> ``C/PRR``).

        Returns
        -------
        str
            Normalized Schwab-compatible ticker symbol string.

        Notes
        -----
        External callers should use ``from_tv=False`` so an already-Schwab ``TFIN/PR`` is not double-prefixed.
        [AI written]
        """
        if not isinstance(s, str):
            return s
        if from_tv:
            s = re.sub(r'/P(?!R[A-Za-z])([^/]*)', r'/PR\1', s)
        else:
            s = re.sub(r'/P(?!R)([^/]*)', r'/PR\1', s)
        return s.replace('.', '/')

    @staticmethod
    def _clean_ticker_df(df: pl.DataFrame) -> pl.DataFrame:
        """Normalize ticker symbols in a TradingView DataFrame and exclude invalid symbols.

        Parameters
        ----------
        df : pl.DataFrame
            Raw TradingView scanner DataFrame containing a ``name`` column.

        Returns
        -------
        pl.DataFrame
            Filtered DataFrame with Schwab-normalized ticker names.

        Notes
        -----
        [AI written]
        """
        if not df.is_empty() and 'name' in df.columns:
            df = df.with_columns(
                pl.col('name').map_elements(
                    lambda s: UniverseManager._clean_symbol(s, from_tv=True),
                    return_dtype=pl.String,
                ).alias('name')
            )
            df = df.filter(
                ~pl.col('name').is_in(UniverseManager.universe_excluded_idents)
                & ~pl.col('name').str.contains(UniverseManager.universe_excluded_pattern)
            )
        return df

    @staticmethod
    def _run_scanner_query(conditions: list) -> pd.DataFrame:
        """Execute a TradingView scanner query, sharding by exchange if results exceed 10,000 rows.

        Parameters
        ----------
        conditions : list
            TradingView screener filter condition expressions.

        Returns
        -------
        pd.DataFrame
            Combined scanner result DataFrame with zero truncation.

        Notes
        -----
        [AI written]
        """
        query = (
            Query()
            .select(*UniverseManager.long_file_vars)
            .where(*conditions)
            .limit(10_000)
        )
        total_count, raw_df = query.get_scanner_data()
        raw_df = pd.DataFrame(raw_df)
        try:
            needs_sharding = int(total_count or 0) > len(raw_df) and len(raw_df) >= 10_000
        except (TypeError, ValueError):
            needs_sharding = False

        if not needs_sharding:
            return raw_df

        sharded_frames = []
        for exch in UniverseManager.default_exchanges:
            exch_q = (
                Query()
                .select(*UniverseManager.long_file_vars)
                .where(*conditions, Column('exchange') == exch)
                .limit(10_000)
            )
            _, exch_df = exch_q.get_scanner_data()
            exch_pd = pd.DataFrame(exch_df)
            if not exch_pd.empty:
                sharded_frames.append(exch_pd)
        if sharded_frames:
            return pd.concat(sharded_frames, ignore_index=True).drop_duplicates(subset=['name'], keep='first')
        return raw_df

    @staticmethod
    def _save_universe_1d_snapshot(
        df: pl.DataFrame,
        universe_code: str,
        day_str: str | None = None,
        save_snapshot: bool | None = None,
    ):
        """Upsert today's point-in-time universe snapshot into ``universe_1d.parquet``.

        Parameters
        ----------
        df : pl.DataFrame
            Universe constituent DataFrame returned by the TradingView scanner.
        universe_code : str
            Universe identifier (snapshot is only saved for the primary ``u00`` universe by default).
        day_str : str or None, optional
            Override ``YYYY-MM-DD`` snapshot date; defaults to the current ET date.
        save_snapshot : bool or None, optional
            Explicitly enable or disable snapshot persistence regardless of ``universe_code``.

        Returns
        -------
        None
            Atomically writes or upserts ``data/months/YYYY-MM/universe_1d.parquet`` when enabled.

        Notes
        -----
        [AI written]
        """
        if universe_code != 'u00' or df.is_empty():
            return
        if save_snapshot is None:
            default_u_dir = Path(__file__).resolve().parent.parent / 'universes'
            save_snapshot = UniverseManager.universe_folder_path.resolve() == default_u_dir.resolve()
        if not save_snapshot:
            return
        try:
            from logic.lib_parquet import atomic_write_parquet, update_sha256sum_entry

            target_day = day_str or now_et().strftime('%Y-%m-%d')
            ym = target_day[:7]
            out_path = UniverseManager.data_months_path / ym / 'universe_1d.parquet'

            snap = df.with_columns([
                pl.lit(target_day).str.to_date('%Y-%m-%d').alias('day'),
                pl.col('name').cast(pl.Utf8).alias('ident'),
                pl.col('ticker').cast(pl.Utf8).alias('ticker_tv') if 'ticker' in df.columns else pl.lit(None, dtype=pl.Utf8).alias('ticker_tv'),
            ])
            for c in TV_1D_SCHEMA:
                if c not in snap.columns:
                    snap = snap.with_columns(pl.lit(None).alias(c))

            cast_exprs: list[pl.Expr] = []
            for c, dt in TV_1D_SCHEMA.items():
                src_dt = snap.schema[c]
                if dt == pl.Date:
                    if c == 'day' or src_dt == pl.Date:
                        cast_exprs.append(pl.col(c).cast(pl.Date).alias(c))
                    elif src_dt in (pl.Utf8, pl.String):
                        cast_exprs.append(pl.col(c).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False).alias(c))
                    else:
                        # TradingView returns earnings dates as Unix epoch seconds (float/int)
                        c_f = pl.col(c).cast(pl.Float64, strict=False)
                        cast_exprs.append(
                            pl.when(c_f.is_null() | c_f.is_nan() | (c_f <= 0))
                            .then(None)
                            .otherwise((c_f * 1000.0).round(0).cast(pl.Int64, strict=False).cast(pl.Datetime('ms')).dt.date())
                            .alias(c)
                        )
                elif dt == pl.Float64:
                    c_f = pl.col(c).cast(pl.Float64, strict=False)
                    cast_exprs.append(pl.when(c_f.is_nan()).then(None).otherwise(c_f).alias(c))
                elif dt == pl.Int64:
                    cast_exprs.append(pl.col(c).cast(pl.Int64, strict=False).alias(c))
                elif dt == pl.Boolean:
                    cast_exprs.append(pl.col(c).cast(pl.Boolean, strict=False).alias(c))
                elif dt == pl.Utf8:
                    s = pl.col(c).cast(pl.Utf8, strict=False)
                    cast_exprs.append(
                        pl.when(s.is_in(['nan', 'NaN', 'None', ''])).then(None).otherwise(s).alias(c)
                    )
                else:
                    cast_exprs.append(pl.col(c).cast(dt).alias(c))
            snap = snap.select(cast_exprs)

            if out_path.exists():
                existing = pl.read_parquet(out_path)
                target_dt = datetime.strptime(target_day, '%Y-%m-%d').date()
                existing = existing.filter(pl.col('day') != target_dt)
                combined = pl.concat([existing, snap], how='diagonal_relaxed').sort(['day', 'ident'])
            else:
                combined = snap.sort(['day', 'ident'])

            atomic_write_parquet(combined, out_path)
            update_sha256sum_entry(out_path)
        except Exception as e:
            print(f"\tWarning: Failed saving universe_1d.parquet snapshot: {e}")

    @staticmethod
    def gen_csv(universe_code: str):
        """Generate universe CSV files and point-in-time snapshot from scanner inclusion criteria.

        Parameters
        ----------
        universe_code : str
            Universe identifier key defined in ``UniverseManager.universe_dict``.

        Returns
        -------
        None
            Writes ``{universe_code}_long.csv``, ``{universe_code}.csv``, snapshot Parquet, and change log.

        Notes
        -----
        [AI re-factored]
        """
        if universe_code not in UniverseManager.universe_dict:
            raise ValueError(f"Universe code {universe_code} not found in universe dictionary.")

        universe_criteria = UniverseManager.universe_dict[universe_code]["in"]
        raw_df = UniverseManager._run_scanner_query(universe_criteria)
        df: pl.DataFrame = pl.from_pandas(raw_df)

        # Transform Names:
        df = UniverseManager._clean_ticker_df(df)

        # Sort alphabetically by name:
        if not df.is_empty() and 'name' in df.columns:
            df = df.sort('name')

        # Save CSV:
        UniverseManager.universe_folder_path.mkdir(parents=True, exist_ok=True)
        UniverseManager.log_base_path.mkdir(parents=True, exist_ok=True)
        df.write_csv(UniverseManager.universe_folder_path / f"{universe_code}_long.csv")
        df.select('name').write_csv(UniverseManager.universe_folder_path / f"{universe_code}.csv")
        UniverseManager._save_universe_1d_snapshot(df, universe_code)

        now_dt = now_et()
        current_month = now_dt.strftime('%m_%Y')
        log_dir = UniverseManager.log_base_path / f"universe_change__{current_month}.log"
        with log_dir.open('a') as f:
            timestamp = now_dt.strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"{timestamp} - Freshly Generated universe {universe_code} with {len(df)} symbols.\n")

    @staticmethod
    def get_universe_stats(df: pl.DataFrame) -> dict:
        """Compute summary statistics and asset-type breakdown for a universe DataFrame.

        Parameters
        ----------
        df : pl.DataFrame
            Universe constituent DataFrame (typically loaded from ``{code}_long.csv``).

        Returns
        -------
        dict
            Dictionary containing total counts and asset-type breakdown metrics.

        Notes
        -----
        [AI written]
        """
        symbol_count = len(df) if not df.is_empty() else 0
        stocks_count = len(df.filter(pl.col('type') == 'stock')) if not df.is_empty() and 'type' in df.columns else 0
        funds_count = len(df.filter(pl.col('type') == 'fund')) if not df.is_empty() and 'type' in df.columns else 0
        return {
            "symbols_count": symbol_count,
            "asset_breakdown": {
                "stocks": stocks_count,
                "funds": funds_count
            }
        }

    @staticmethod
    def get_stale_invalid_symbols(min_days: int | None = None, as_of: date | None = None) -> set[str]:
        """Identify symbols that failed Schwab quotes across consecutive recent log days.

        Parameters
        ----------
        min_days : int or None, optional
            Number of consecutive logged days required to mark a symbol stale.
        as_of : date or None, optional
            Reference end date for log inspection; defaults to today in ET.

        Returns
        -------
        set[str]
            Set of ticker symbols that failed on every logged day in the inspection window.

        Notes
        -----
        Scans recent ``symbol_errors__MM_YYYY.log`` files ending on ``as_of``.
        [AI written]
        """
        days_req = UniverseManager.stale_invalid_min_days if min_days is None else int(min_days)
        if days_req <= 0:
            return set()
        target_day = now_et().date() if as_of is None else as_of
        cutoff_day = target_day - timedelta(days=days_req + 1)

        log_paths: list[Path] = []
        if target_day.day <= days_req + 2:
            prev_month_last = target_day.replace(day=1) - timedelta(days=1)
            log_paths.append(UniverseManager.log_base_path / f"symbol_errors__{prev_month_last:%m_%Y}.log")
        log_paths.append(UniverseManager.log_base_path / f"symbol_errors__{target_day:%m_%Y}.log")

        line_re = re.compile(r'^(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\s+-\s+Errors for symbols:\s+(\[.*\])$')
        day_to_syms: dict[date, set[str]] = {}

        for lp in log_paths:
            if not lp.exists():
                continue
            try:
                lines = lp.read_text(encoding='utf-8', errors='replace').splitlines()
            except Exception:
                continue
            for line in lines:
                m = line_re.match(line.strip())
                if not m:
                    continue
                try:
                    d_val = date.fromisoformat(m.group(1))
                    if not (cutoff_day <= d_val <= target_day):
                        continue
                    parsed = ast.literal_eval(m.group(2))
                    if isinstance(parsed, (list, tuple, set)):
                        day_to_syms[d_val] = {str(s) for s in parsed if s}
                except Exception:
                    continue

        days = sorted(day_to_syms.keys())
        if len(days) < days_req or days[-1] != target_day:
            return set()
        return set.intersection(*(day_to_syms[d] for d in days[-days_req:]))

    @staticmethod
    def _load_suppressed_invalid_symbols() -> dict[str, str]:
        """Load persistently suppressed stale invalid symbols from disk.

        Returns
        -------
        dict[str, str]
            Mapping of suppressed ticker symbols to their suppression reason or date string.

        Notes
        -----
        [AI written]
        """
        path = UniverseManager.universe_folder_path / "stale_invalid_symbols.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if k and v}
        except Exception:
            pass
        return {}

    @staticmethod
    def _save_suppressed_invalid_symbols(suppressed: dict[str, str]) -> None:
        """Atomically persist the suppressed stale invalid symbols map to JSON.

        Parameters
        ----------
        suppressed : dict[str, str]
            Mapping of suppressed ticker symbols to their suppression reason or date string.

        Returns
        -------
        None
            Writes ``universes/stale_invalid_symbols.json`` via atomic temp-file replacement.

        Notes
        -----
        [AI written]
        """
        path = UniverseManager.universe_folder_path / "stale_invalid_symbols.json"
        if not suppressed and not path.exists():
            return
        UniverseManager.universe_folder_path.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_text(json.dumps(suppressed, indent=2, sort_keys=True) + "\n", encoding='utf-8')
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            raise

    @staticmethod
    def regen_csv(universe_code: str):
        """Regenerate universe CSV files while enforcing hysteresis and stale-symbol pruning.

        Parameters
        ----------
        universe_code : str
            Universe identifier key defined in ``UniverseManager.universe_dict``.

        Returns
        -------
        None
            Updates universe CSVs, snapshots, suppression list, status metrics, and change log.

        Notes
        -----
        [AI re-factored]
        """
        long_csv_path = UniverseManager.universe_folder_path / f"{universe_code}_long.csv"
        short_csv_path = UniverseManager.universe_folder_path / f"{universe_code}.csv"

        in_conditions = UniverseManager.universe_dict[universe_code]['in']
        out_conditions = UniverseManager.universe_dict[universe_code]['out']

        in_raw_df = UniverseManager._run_scanner_query(in_conditions)
        new_stocks_df = UniverseManager._clean_ticker_df(pl.from_pandas(in_raw_df))
        
        existing_df = pl.DataFrame()

        if os.path.exists(long_csv_path):
            existing_df = pl.read_csv(long_csv_path, null_values=[])
            
            # Align existing_df to the current schema (long_file_vars)
            keep_cols = (['ticker'] if 'ticker' in existing_df.columns else []) + UniverseManager.long_file_vars
            for col in UniverseManager.long_file_vars:
                if col not in existing_df.columns:
                    existing_df = existing_df.with_columns(pl.lit(None).alias(col))
            existing_df = existing_df.select([c for c in keep_cols if c in existing_df.columns])
            
            out_raw_df = UniverseManager._run_scanner_query(out_conditions)
            out_stocks_df = UniverseManager._clean_ticker_df(pl.from_pandas(out_raw_df))
            
            if not out_stocks_df.is_empty() and not existing_df.is_empty():
                existing_out_stocks = existing_df.filter(pl.col('name').is_in(out_stocks_df['name'].to_list()))
            else:
                existing_out_stocks = pl.DataFrame(schema=existing_df.schema if not existing_df.is_empty() else None)
        else:
            existing_out_stocks = pl.DataFrame()
        
        dfs_to_concat = [d for d in [new_stocks_df, existing_out_stocks] if not d.is_empty()]
        if dfs_to_concat:
            combined_df = pl.concat(dfs_to_concat, how='diagonal')
        else:
            combined_df = pl.DataFrame()
        
        if not combined_df.is_empty():
            combined_df = combined_df.unique(subset=['name'], keep='first').sort('name')

        now_dt = now_et()
        today_dt = now_dt.date()
        today_str = today_dt.isoformat()
        suppressed = UniverseManager._load_suppressed_invalid_symbols()
        current_names = set(combined_df['name'].to_list()) if not combined_df.is_empty() and 'name' in combined_df.columns else set()

        active_suppressed: dict[str, str] = {}
        for sym, d_str in suppressed.items():
            if sym not in current_names:
                continue
            try:
                added_dt = date.fromisoformat(str(d_str)[:10])
                if (today_dt - added_dt).days < UniverseManager.stale_invalid_cooldown_days:
                    active_suppressed[sym] = added_dt.isoformat()
            except Exception:
                continue

        newly_stale = UniverseManager.get_stale_invalid_symbols(as_of=today_dt) & current_names
        for sym in newly_stale:
            active_suppressed.setdefault(sym, today_str)

        pruned_stale = sorted(current_names & set(active_suppressed.keys()))
        if pruned_stale and not combined_df.is_empty():
            combined_df = combined_df.filter(~pl.col('name').is_in(pruned_stale))

        UniverseManager._save_suppressed_invalid_symbols(active_suppressed)

        UniverseManager.universe_folder_path.mkdir(parents=True, exist_ok=True)
        if not combined_df.is_empty():
            combined_df.write_csv(long_csv_path)
            combined_df.select('name').write_csv(short_csv_path)
            UniverseManager._save_universe_1d_snapshot(combined_df, universe_code)
        else:
            pl.DataFrame(schema={col: pl.String for col in UniverseManager.long_file_vars}).write_csv(long_csv_path)
            pl.DataFrame(schema={'name': pl.String}).write_csv(short_csv_path)

        before_stocks_list = existing_df['name'].to_list() if not existing_df.is_empty() and 'name' in existing_df.columns else []
        after_stocks_list = combined_df['name'].to_list() if not combined_df.is_empty() and 'name' in combined_df.columns else []
        added_stocks = list(set(after_stocks_list) - set(before_stocks_list))
        removed_stocks = list(set(before_stocks_list) - set(after_stocks_list))

        current_month = now_dt.strftime('%m_%Y')
        log_dir = UniverseManager.log_base_path / f"universe_change__{current_month}.log"
        UniverseManager.log_base_path.mkdir(parents=True, exist_ok=True)
        with log_dir.open('a') as f:
            timestamp = now_dt.strftime('%Y-%m-%d %H:%M:%S')
            if added_stocks:
                f.write(f"{timestamp} - Added {len(added_stocks)} symbols: {', '.join(str(s) for s in sorted(added_stocks))}\n")
            if removed_stocks:
                f.write(f"{timestamp} - Removed {len(removed_stocks)} symbols: {', '.join(str(s) for s in sorted(removed_stocks))}\n")
            if pruned_stale:
                f.write(
                    f"{timestamp} - Pruned {len(pruned_stale)} stale invalid symbols "
                    f"(failed Schwab quotes >={UniverseManager.stale_invalid_min_days}d): "
                    f"{', '.join(pruned_stale)}\n"
                )
            if not added_stocks and not removed_stocks and not pruned_stale:
                f.write(f"{timestamp} - No changes in the universe.\n")

        print(f"\tNew Universe Size: {len(after_stocks_list)} symbols")
        if added_stocks:
            print(f"\tAdded {len(added_stocks)} symbols: {', '.join(str(s) for s in sorted(added_stocks))}")
        else:
            print(f"\tAdded 0 symbols")
        if removed_stocks:
            print(f"\tRemoved {len(removed_stocks)} symbols: {', '.join(str(s) for s in sorted(removed_stocks))}")
        else:
            print(f"\tRemoved 0 symbols")
        if pruned_stale:
            print(f"\tPruned {len(pruned_stale)} stale invalid symbols: {', '.join(pruned_stale)}")

        stats = UniverseManager.get_universe_stats(combined_df)

        return {
            'universe_code': universe_code,
            'new_size': len(after_stocks_list),
            'added': sorted(added_stocks),
            'removed': sorted(removed_stocks),
            'pruned_stale': pruned_stale,
            'symbols_count': stats['symbols_count'],
            'asset_breakdown': stats['asset_breakdown']
        }

    @staticmethod
    def return_universe_list(universe_code: str) -> list:
        """Read and return the list of ticker symbols in a universe CSV file.

        Parameters
        ----------
        universe_code : str
            Universe identifier corresponding to ``universes/{universe_code}.csv``.

        Returns
        -------
        list
            List of ticker symbol strings, or an empty list if the CSV is empty.

        Notes
        -----
        [AI re-factored]
        """
        csv_path = UniverseManager.universe_folder_path / f"{universe_code}.csv"
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Universe CSV file for code {universe_code} not found.")

        df = pl.read_csv(csv_path, null_values=[])
        if df.is_empty():
            return []
        return df['name'].to_list()
    
    @staticmethod
    def return_universe_quotes_raw(universe_code: str, fields: str | None = None) -> tuple[pl.DataFrame|None, list]:
        """Fetch raw Schwab Level-1 quotes concurrently for all symbols in a universe.

        Parameters
        ----------
        universe_code : str
            Universe identifier whose symbols should be quoted.
        fields : str or None, optional
            Optional comma-separated Schwab root fields (e.g., ``'quote,reference,extended,regular'``)
            to avoid fetching static daily fundamentals on 5-minute ticks.

        Returns
        -------
        tuple[pl.DataFrame or None, list]
            Tuple of ``(quotes_dataframe, error_symbols)`` where the DataFrame is ``None`` on total failure.

        Notes
        -----
        [AI re-factored]
        """
        # Normalize and validate input early
        universe_code = str(universe_code).strip()
        if not universe_code:
            return (None, ["Universe code must be a non-empty string."])
        error_messages = []

        tickers = UniverseManager.return_universe_list(universe_code)
        if not tickers:
            error_messages.append(f"Universe {universe_code} is empty.")
            return (None,error_messages)

        client = None
        session: requests.Session | None = None
        invalid_symbols_accum: list[str] = []
        batches = [tickers[i:i + 500] for i in range(0, len(tickers), 500)]
        batch_results: dict[int, dict] = {}
        batch_errors: dict[int, str] = {}
        try:
            client = create_client_schwab()
            is_live_schwab = (
                isinstance(getattr(client, '_base_api_url', None), str)
                and hasattr(client, 'tokens')
                and hasattr(client, 'update_tokens')
                and hasattr(client, '_format_list')
                and hasattr(client, '_parse_params')
            )

            if is_live_schwab and len(batches) > 1:
                client.update_tokens()
                access_token = getattr(client.tokens, 'access_token', None)
                base_url = client._base_api_url
                timeout = getattr(client, 'timeout', 10)
                session = requests.Session()
                adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
                session.mount('https://', adapter)
                session.mount('http://', adapter)
                if access_token:
                    session.headers.update({'Authorization': f'Bearer {access_token}'})

                def _fetch_batch(idx: int, batch: list[str]) -> tuple[int, dict | None, str | None]:
                    """Fetch a single batch of Schwab quotes with one token-refresh retry.

                    Parameters
                    ----------
                    idx : int
                        Zero-based batch index for ordered error reporting.
                    batch : list[str]
                        List of ticker symbols to request in this batch.

                    Returns
                    -------
                    tuple[int, dict or None, str or None]
                        Tuple of ``(batch_index, json_payload, error_message)``.

                    Notes
                    -----
                    [AI written]
                    """
                    try:
                        params = client._parse_params({
                            'symbols': client._format_list(batch),
                            'fields': fields,
                            'indicative': False,
                        })
                        resp = session.request('GET', f'{base_url}/marketdata/v1/quotes', params=params, timeout=timeout)
                        if resp.status_code != 200:
                            # Retry once through schwabdev.Client (auto-refreshes token on 401)
                            resp = client.quotes(batch, fields=fields) if fields is not None else client.quotes(batch)
                        return idx, resp.json(), None
                    except Exception as e:
                        return idx, None, f"Error fetching quotes for batch {idx + 1}: {str(e)}"

                with ThreadPoolExecutor(max_workers=4) as pool:
                    for idx, payload, err in pool.map(lambda item: _fetch_batch(item[0], item[1]), enumerate(batches)):
                        if err is not None:
                            batch_errors[idx] = err
                        elif isinstance(payload, dict):
                            batch_results[idx] = payload
            else:
                for idx, batch in enumerate(batches):
                    try:
                        quotes = client.quotes(batch, fields=fields) if fields is not None else client.quotes(batch)
                        quotes_dict = quotes.json()
                        if isinstance(quotes_dict, dict):
                            batch_results[idx] = quotes_dict
                    except Exception as e:
                        batch_errors[idx] = f"Error fetching quotes for batch {idx + 1}: {str(e)}"
                        # If initial 3 batches failed consecutively with no data retrieved, fail fast
                        if not batch_results and idx >= 2:
                            error_messages.append("Aborting quote fetch early: consecutive batches failed with no quotes.")
                            break
                        continue
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            if client is not None and hasattr(client, 'tokens'):
                try:
                    client.tokens._close()
                except Exception:
                    pass

        for idx in sorted(batch_errors):
            error_messages.append(batch_errors[idx])

        flat_rows: list[dict] = []
        for idx in sorted(batch_results):
            quotes_dict = batch_results[idx]
            if 'errors' in quotes_dict:
                err_obj = quotes_dict.pop('errors', None)
                if isinstance(err_obj, dict):
                    inv = err_obj.get('invalidSymbols') or err_obj.get('invalid_symbols') or []
                    if isinstance(inv, list):
                        invalid_symbols_accum.extend(str(s) for s in inv if s)
                    elif inv:
                        invalid_symbols_accum.append(str(inv))

            for key, value in quotes_dict.items():
                if isinstance(value, dict):
                    flat_rows.append(_flatten_quote_payload(key, value))

        if invalid_symbols_accum:
            for sym in sorted(set(invalid_symbols_accum)):
                flat_rows.append({"ident": "errors", "invalid_symbols": sym})

        if not flat_rows:
            error_messages.append(f"No quotes retrieved for universe {universe_code}.")
            return (None, error_messages)

        quotes_df = pl.DataFrame(flat_rows, infer_schema_length=None, strict=False)
        return (quotes_df, error_messages)