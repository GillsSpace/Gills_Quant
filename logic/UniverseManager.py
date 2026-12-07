import os
import re
import json
import time as tm
import pandas as pd
import polars as pl
import schwabdev as sd

from pathlib import Path
from datetime import datetime
from tradingview_screener import Column, Query

from logic.lib_time import *
from logic.lib_clients import *

class UniverseManager:
    
    universe_folder_path = Path(__file__).resolve().parent.parent / 'universes'
    data_months_path = Path(__file__).resolve().parent.parent / 'data' / 'months'
    log_base_path = Path(__file__).resolve().parent.parent / 'logs'

    long_file_vars = ['name','type','sector','exchange','industry','close','average_volume_30d_calc','market_cap_basic']
    default_exchanges = ['AMEX', 'NASDAQ', 'NYSE']

    universe_excluded_idents = [
        'MTEST',  # Official CTA/AMEX synthetic exchange test ticker
        'TEST',   # Generic exchange system test symbol
        'ZTEST',  # NASDAQ/UTP exchange test ticker
        'ZTST',   # Cboe/BATS exchange test ticker
        'NTEST',  # NYSE consolidated tape test ticker
    ]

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
    def _clean_symbol(s: str) -> str:
        if not isinstance(s, str):
            return s
        s = re.sub(r'/P(?!R)([^/]*)', r'/PR\1', s)
        return s.replace('.', '/')

    @staticmethod
    def _clean_ticker_df(df: pl.DataFrame) -> pl.DataFrame:
        if not df.is_empty() and 'name' in df.columns:
            df = df.with_columns(
                pl.col('name').map_elements(UniverseManager._clean_symbol, return_dtype=pl.String).alias('name')
            )
            df = df.filter(~pl.col('name').is_in(UniverseManager.universe_excluded_idents))
        return df

    @staticmethod
    def _run_scanner_query(conditions: list) -> pd.DataFrame:
        """
        Executes a TradingView scanner query. If total matching symbols exceed the 10,000-row
        API limit, automatically shards across default_exchanges so zero symbols are truncated.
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
    def _save_universe_1d_snapshot(df: pl.DataFrame, universe_code: str, day_str: str | None = None):
        """
        Appends/upserts today's point-in-time universe snapshot into data/months/YYYY-MM/universe_1d.parquet
        when saving the primary u00 universe (skipped during isolated unit tests pointing universe_folder_path to /tmp).
        """
        if universe_code != 'u00' or df.is_empty():
            return
        # Only write to live data_months_path when universe_folder_path is the real project universes dir
        default_u_dir = Path(__file__).resolve().parent.parent / 'universes'
        if UniverseManager.universe_folder_path.resolve() != default_u_dir.resolve():
            return
        try:
            target_day = day_str or datetime.now().strftime('%Y-%m-%d')
            ym = target_day[:7]
            month_dir = UniverseManager.data_months_path / ym
            month_dir.mkdir(parents=True, exist_ok=True)
            out_path = month_dir / 'universe_1d.parquet'
            tmp_path = month_dir / f'universe_1d.{os.getpid()}.tmp.parquet'

            snap = df.with_columns([
                pl.lit(target_day).str.to_date('%Y-%m-%d').alias('day'),
                pl.col('name').cast(pl.Utf8).alias('ident'),
                pl.col('ticker').cast(pl.Utf8).alias('ticker_tv') if 'ticker' in df.columns else pl.lit(None, dtype=pl.Utf8).alias('ticker_tv'),
            ])
            cols = ['day', 'ident', 'ticker_tv', 'type', 'exchange', 'sector', 'industry', 'close', 'average_volume_30d_calc', 'market_cap_basic']
            for c in cols:
                if c not in snap.columns:
                    snap = snap.with_columns(pl.lit(None).alias(c))
            snap = snap.select([
                pl.col('day').cast(pl.Date),
                pl.col('ident').cast(pl.Utf8),
                pl.col('ticker_tv').cast(pl.Utf8),
                pl.col('type').cast(pl.Utf8),
                pl.col('exchange').cast(pl.Utf8),
                pl.col('sector').cast(pl.Utf8),
                pl.col('industry').cast(pl.Utf8),
                pl.col('close').cast(pl.Float64, strict=False),
                pl.col('average_volume_30d_calc').cast(pl.Float64, strict=False),
                pl.col('market_cap_basic').cast(pl.Float64, strict=False),
            ])

            if out_path.exists():
                existing = pl.read_parquet(out_path)
                target_dt = datetime.strptime(target_day, '%Y-%m-%d').date()
                existing = existing.filter(pl.col('day') != target_dt)
                combined = pl.concat([existing, snap], how='diagonal_relaxed').sort(['day', 'ident'])
            else:
                combined = snap.sort(['day', 'ident'])

            combined.write_parquet(tmp_path, compression='zstd', compression_level=3)
            os.replace(tmp_path, out_path)
        except Exception as e:
            print(f"\tWarning: Failed saving universe_1d.parquet snapshot: {e}")

    @staticmethod
    def gen_csv(universe_code: str):
        """
        Generates a CSV file for the given universe code based on its inclusion criteria. Logs any changes.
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

        current_month = datetime.now().strftime('%m_%Y')
        log_dir = UniverseManager.log_base_path / f"universe_change__{current_month}.log"
        with log_dir.open('a') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"{timestamp} - Freshly Generated universe {universe_code} with {len(df)} symbols.\n")

    @staticmethod
    def get_universe_stats(df: pl.DataFrame) -> dict:
        """
        Returns structured statistics and asset breakdown for a universe DataFrame.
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
    def regen_csv(universe_code: str):
        """
        Regenerates the CSV files for the given universe code.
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

        current_month = datetime.now().strftime('%m_%Y')
        log_dir = UniverseManager.log_base_path / f"universe_change__{current_month}.log"
        UniverseManager.log_base_path.mkdir(parents=True, exist_ok=True)
        with log_dir.open('a') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            if added_stocks:
                f.write(f"{timestamp} - Added {len(added_stocks)} symbols: {', '.join(str(s) for s in sorted(added_stocks))}\n")
            if removed_stocks:
                f.write(f"{timestamp} - Removed {len(removed_stocks)} symbols: {', '.join(str(s) for s in sorted(removed_stocks))}\n")
            if not added_stocks and not removed_stocks:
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

        stats = UniverseManager.get_universe_stats(combined_df)

        return {
            'universe_code': universe_code,
            'new_size': len(after_stocks_list),
            'added': sorted(added_stocks),
            'removed': sorted(removed_stocks),
            'symbols_count': stats['symbols_count'],
            'asset_breakdown': stats['asset_breakdown']
        }

    @staticmethod
    def return_universe_list(universe_code: str) -> list:
        """
        Returns the list of stock names in the given universe code.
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
        """
        Return the raw DataFrame of stock quotes for a universe.

        Parameters
        ----------
        universe_code : str
            Universe identifier. It will be coerced to a stripped string.
        fields : str | None, optional
            Optional comma-separated Schwab root fields (e.g. 'quote,reference,extended,regular'
            to skip downloading static daily fundamentals on 5-minute ticks).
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
        invalid_symbols_accum: list[str] = []
        try:
            client = create_client_schwab()
            list_of_quotes = []
            batch_size = 500

            for i in range(0, len(tickers), batch_size):
                batch = tickers[i:i + batch_size]
                try:
                    quotes = client.quotes(batch, fields=fields) if fields is not None else client.quotes(batch)
                    quotes_dict = quotes.json()

                    if isinstance(quotes_dict, dict) and 'errors' in quotes_dict:
                        err_obj = quotes_dict.pop('errors', None)
                        if isinstance(err_obj, dict):
                            inv = err_obj.get('invalidSymbols') or err_obj.get('invalid_symbols') or []
                            if isinstance(inv, list):
                                invalid_symbols_accum.extend([str(s) for s in inv if s])
                            elif inv:
                                invalid_symbols_accum.append(str(inv))

                    list_of_quotes.extend([
                        {"ident":key, **value}
                        for key, value in quotes_dict.items()
                        if isinstance(value, dict)
                    ])

                    if i + batch_size < len(tickers):
                        tm.sleep(0.2)  # Rate limiting

                except Exception as e:
                    error_messages.append(f"Error fetching quotes for batch {i//batch_size+1}: {str(e)}")
                    # If initial 3 batches failed consecutively with no data retrieved, fail fast
                    if not list_of_quotes and (i // batch_size) >= 2:
                        error_messages.append("Aborting quote fetch early: consecutive batches failed with no quotes.")
                        break
                    continue
        finally:
            if client is not None and hasattr(client, 'tokens'):
                try:
                    client.tokens._close()
                except Exception:
                    pass

        if invalid_symbols_accum:
            for sym in sorted(set(invalid_symbols_accum)):
                list_of_quotes.append({"ident": "errors", "invalid_symbols": sym})

        if not list_of_quotes:
            error_messages.append(f"No quotes retrieved for universe {universe_code}.")
            return (None,error_messages)

        quotes_df = pl.from_pandas(pd.json_normalize(list_of_quotes))
        return (quotes_df,error_messages)