import json
import os
import shutil
import time as tm
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from logic import lib_parquet as ps
from logic import lib_schemas as ls
from logic.DataReader import DataReader
from logic.UniverseManager import UniverseManager as UM
from logic.lib_time import (
    get_nyse_close_time,
    get_nyse_trading_days,
    is_nyse_trading_day,
    now_et,
    return_day_str_range,
    return_time_str_shift,
)


_KEY_QUOTE_COLS = {'day', 'time', 'ts', 'ident'}
_EXTRA_QUOTE_SET = {
    'reference.isHardToBorrow', 'reference.isShortable',
    'regular.regularMarketLastPrice', 'regular.regularMarketLastSize', 'regular.regularMarketTradeTime',
    'quote.askMICId', 'quote.bidMICId', 'quote.lastMICId',
    'bar_volume_5m', 'is_backfilled',
}
_EXTRA_FUND_SET = {
    'fundamental.sharesOutstanding', 'reference.cusip', 'reference.description',
    'reference.fsiCode', 'reference.optionable', 'reference.ethOptionEligible',
}


class DataManager:

    data_path = Path(__file__).resolve().parent.parent / 'data'
    # Unified Parquet Lakehouse directories
    staging_path = data_path / 'staging'
    months_path = data_path / 'months'
    historic_daily_path = data_path / 'historic_daily'
    reference_path = data_path / 'reference'
    current_edgar_file = reference_path / 'current_edgar_data.parquet'

    log_path = Path(__file__).resolve().parent.parent / 'logs'

    master_universe = 'u00'

    #region Quote & Fundamental Constants (Verbatim Naming Preserved + 15 Non-Duplicate Additions)
    Q_HTB_RATE = 'reference.htbRate'
    Q_HTB_QUANTITY = 'reference.htbQuantity'
    R_IS_HTB = 'reference.isHardToBorrow'
    R_IS_SHORTABLE = 'reference.isShortable'
    Q_ASK_PRICE_EXT = 'extended.askPrice'
    Q_ASK_SIZE_EXT = 'extended.askSize'
    Q_BID_PRICE_EXT = 'extended.bidPrice'
    Q_BID_SIZE_EXT = 'extended.bidSize'
    Q_LAST_PRICE_EXT = 'extended.lastPrice'
    Q_LAST_SIZE_EXT = 'extended.lastSize'
    Q_TRADE_TIME_EXT = 'extended.tradeTime'
    Q_TOTAL_VOLUME_EXT = 'extended.totalVolume'
    Q_QUOTE_TIME_EXT = 'extended.quoteTime'
    Q_MARK_EXT = 'extended.mark'
    Q_ASK_PRICE = 'quote.askPrice'
    Q_ASK_SIZE = 'quote.askSize'
    Q_ASK_TIME = 'quote.askTime'
    Q_ASK_MIC = 'quote.askMICId'
    Q_BID_PRICE = 'quote.bidPrice'
    Q_BID_SIZE = 'quote.bidSize'
    Q_BID_TIME = 'quote.bidTime'
    Q_BID_MIC = 'quote.bidMICId'
    Q_LAST_PRICE = 'quote.lastPrice'
    Q_LAST_SIZE = 'quote.lastSize'
    Q_TRADE_TIME = 'quote.tradeTime'
    Q_LAST_MIC = 'quote.lastMICId'
    Q_TOTAL_VOLUME = 'quote.totalVolume'
    Q_BAR_VOLUME_5M = 'bar_volume_5m'
    Q_QUOTE_TIME = 'quote.quoteTime'
    Q_MARK = 'quote.mark'
    Q_52WEEK_HIGH = 'quote.52WeekHigh'
    Q_52WEEK_LOW = 'quote.52WeekLow'
    Q_HIGH_PRICE = 'quote.highPrice'
    Q_LOW_PRICE = 'quote.lowPrice'
    Q_MARK_CHANGE = 'quote.markChange'
    Q_MARK_PERCENT_CHANGE = 'quote.markPercentChange'
    Q_OPEN_PRICE = 'quote.openPrice'
    Q_NET_CHANGE = 'quote.netChange'
    Q_NET_PERCENT_CHANGE = 'quote.netPercentChange'
    Q_SECURITY_STATUS = 'quote.securityStatus'
    Q_POST_MARKET_CHANGE = 'quote.postMarketChange'
    Q_POST_MARKET_PERCENT_CHANGE = 'quote.postMarketPercentChange'
    REG_LAST_PRICE = 'regular.regularMarketLastPrice'
    REG_LAST_SIZE = 'regular.regularMarketLastSize'
    REG_TRADE_TIME = 'regular.regularMarketTradeTime'

    F_ASSET_SUBTYPE = 'assetSubType'
    F_SSID = 'ssid'
    F_EXCHANGE = 'reference.exchange'
    R_CUSIP = 'reference.cusip'
    R_DESCRIPTION = 'reference.description'
    R_FSI_CODE = 'reference.fsiCode'
    R_OPTIONABLE = 'reference.optionable'
    R_ETH_OPTION_ELIGIBLE = 'reference.ethOptionEligible'
    F_SHARES_OUTSTANDING = 'fundamental.sharesOutstanding'
    F_AVG_10DAYS_VOLUME = 'fundamental.avg10DaysVolume'
    F_AVG_1YEAR_VOLUME = 'fundamental.avg1YearVolume'
    F_DECLARATION_DATE = 'fundamental.declarationDate'
    F_DIV_AMOUNT = 'fundamental.divAmount'
    F_DIV_YIELD = 'fundamental.divYield'
    F_DIV_EX_DATE = 'fundamental.divExDate'
    F_DIV_FREQ = 'fundamental.divFreq'
    F_DIV_PAY_DATE = 'fundamental.divPayDate'
    F_DIV_PAY_AMOUNT = 'fundamental.divPayAmount'
    F_EPS = 'fundamental.eps'
    F_LAST_EARNINGS_DATE = 'fundamental.lastEarningsDate'
    F_NEXT_DIV_EX_DATE = 'fundamental.nextDivExDate'
    F_NEXT_DIV_PAY_DATE = 'fundamental.nextDivPayDate'
    F_PE_RATIO = 'fundamental.peRatio'
    F_FUND_LEVERAGE_FACTOR = 'fundamental.fundLeverageFactor'
    F_CLOSE_PRICE = 'quote.closePrice'
    C_SPLIT_RATIO = 'corporate.splitRatio'
    C_DIV_AMOUNT = 'corporate.divAmount'

    F_FILING_DATE = 'fundamental.filingDate'
    F_PERIOD_END_DATE = 'fundamental.periodEndDate'
    F_REVENUE = 'fundamental.revenue'
    F_COST_OF_GOODS_SOLD = 'fundamental.costOfGoodsSold'
    F_GROSS_PROFIT = 'fundamental.grossProfit'
    F_OPERATING_EXPENSES = 'fundamental.operatingExpenses'
    F_RESEARCH_AND_DEVELOPMENT = 'fundamental.researchAndDevelopment'
    F_SELLING_GENERAL_ADMIN = 'fundamental.sellingGeneralAdmin'
    F_OPERATING_INCOME = 'fundamental.operatingIncome'
    F_INTEREST_EXPENSE = 'fundamental.interestExpense'
    F_PRETAX_INCOME = 'fundamental.pretaxIncome'
    F_INCOME_TAX_EXPENSE = 'fundamental.incomeTaxExpense'
    F_NET_INCOME = 'fundamental.netIncome'
    F_DEPRECIATION_AMORTIZATION = 'fundamental.depreciationAmortization'
    F_EBITDA = 'fundamental.ebitda'
    F_EPS_BASIC = 'fundamental.epsBasic'
    F_EPS_DILUTED = 'fundamental.epsDiluted'
    F_SHARES_DILUTED = 'fundamental.sharesDiluted'
    F_CASH_AND_EQUIVALENTS = 'fundamental.cashAndEquivalents'
    F_SHORT_TERM_INVESTMENTS = 'fundamental.shortTermInvestments'
    F_ACCOUNTS_RECEIVABLE = 'fundamental.accountsReceivable'
    F_INVENTORY = 'fundamental.inventory'
    F_CURRENT_ASSETS = 'fundamental.currentAssets'
    F_PP_AND_E_NET = 'fundamental.ppAndENet'
    F_GOODWILL = 'fundamental.goodwill'
    F_INTANGIBLE_ASSETS = 'fundamental.intangibleAssets'
    F_NON_CURRENT_ASSETS = 'fundamental.nonCurrentAssets'
    F_TOTAL_ASSETS = 'fundamental.totalAssets'
    F_ACCOUNTS_PAYABLE = 'fundamental.accountsPayable'
    F_SHORT_TERM_DEBT = 'fundamental.shortTermDebt'
    F_CURRENT_LIABILITIES = 'fundamental.currentLiabilities'
    F_LONG_TERM_DEBT = 'fundamental.longTermDebt'
    F_NON_CURRENT_LIABILITIES = 'fundamental.nonCurrentLiabilities'
    F_TOTAL_LIABILITIES = 'fundamental.totalLiabilities'
    F_COMMON_STOCK = 'fundamental.commonStock'
    F_RETAINED_EARNINGS = 'fundamental.retainedEarnings'
    F_STOCKHOLDERS_EQUITY = 'fundamental.stockholdersEquity'
    F_NET_DEBT = 'fundamental.netDebt'
    F_OPERATING_CASH_FLOW = 'fundamental.operatingCashFlow'
    F_CAPITAL_EXPENDITURES = 'fundamental.capitalExpenditures'
    F_FREE_CASH_FLOW = 'fundamental.freeCashFlow'
    F_INVESTING_CASH_FLOW = 'fundamental.investingCashFlow'
    F_FINANCING_CASH_FLOW = 'fundamental.financingCashFlow'
    F_DIVIDENDS_PAID = 'fundamental.dividendsPaid'
    F_SHARE_REPURCHASES = 'fundamental.shareRepurchases'
    F_DEBT_ISSUANCE = 'fundamental.debtIssuance'
    F_DEBT_REPAYMENT = 'fundamental.debtRepayment'
    F_NET_CHANGE_IN_CASH = 'fundamental.netChangeInCash'
    F_GROSS_MARGIN = 'fundamental.grossMargin'
    F_OPERATING_MARGIN = 'fundamental.operatingMargin'
    F_PROFIT_MARGIN = 'fundamental.profitMargin'
    F_ROE = 'fundamental.roe'
    F_ROA = 'fundamental.roa'
    F_CURRENT_RATIO = 'fundamental.currentRatio'
    F_QUICK_RATIO = 'fundamental.quickRatio'
    F_DEBT_TO_EQUITY = 'fundamental.debtToEquity'
    #endregion

    # Derive field inventories directly from lib_schemas so they never drift
    quote_fields = [c for c in ls.QUOTES_5M_SCHEMA if c not in _KEY_QUOTE_COLS and c not in _EXTRA_QUOTE_SET]
    extra_quote_fields = [c for c in ls.QUOTES_5M_SCHEMA if c in _EXTRA_QUOTE_SET]

    fundamental_fields = (
        [c for c in ls.FUNDAMENTALS_1D_SCHEMA if c not in {'day', 'ident'} and c not in _EXTRA_FUND_SET]
        + ['corporate.splitRatio', 'corporate.divAmount', 'fundamental.filingDate', 'fundamental.periodEndDate']
        + [f'fundamental.{c}' for c in ls.ALL_EDGAR_METRIC_COLS]
    )
    extra_fundamental_fields = [c for c in ls.FUNDAMENTALS_1D_SCHEMA if c in _EXTRA_FUND_SET]

    @staticmethod
    def ensure_dirs():
        """Create required lakehouse and logging directories if they do not exist.

        Returns
        -------
        None
            Ensures log, staging, months, historic_daily, and reference directories exist on disk.

        Notes
        -----
        [AI written]
        """
        p = ps.get_paths(DataManager.data_path)
        for path in (
            DataManager.log_path,
            p['staging'], p['months'], p['historic_daily'], p['reference'],
        ):
            os.makedirs(path, exist_ok=True)

    @staticmethod
    def _log_error_symbols(error_symbols):
        """Append failed quote symbols to the monthly symbol error log with daily deduplication.

        Parameters
        ----------
        error_symbols : Iterable[str]
            Collection of ticker symbols that failed quote retrieval.

        Returns
        -------
        None
            Appends a timestamped entry to ``symbol_errors__MM_YYYY.log`` when not duplicated.

        Notes
        -----
        [AI re-factored]
        """
        if not error_symbols:
            return
        syms = sorted({str(s) for s in error_symbols if s})
        if not syms:
            return
        now_dt = now_et()
        today_str = now_dt.strftime('%Y-%m-%d')
        current_month = now_dt.strftime('%m_%Y')
        log_path = DataManager.log_path / f"symbol_errors__{current_month}.log"
        payload = f"Errors for symbols: {syms}"

        if log_path.exists():
            try:
                size = log_path.stat().st_size
                with log_path.open('rb') as fb:
                    fb.seek(max(0, size - 4096))
                    tail = fb.read().decode('utf-8', errors='replace')
                last_line = next((ln for ln in reversed(tail.splitlines()) if ln.strip()), '')
                if last_line.startswith(today_str) and last_line.endswith(payload):
                    return
            except Exception:
                pass

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            f.write(f"{now_dt.strftime('%Y-%m-%d %H:%M:%S')} - {payload}\n")

    @staticmethod
    def _log_error_categories(missed_categories, category_type: str):
        """Append unrecognized categorical field values to the monthly category error log.

        Parameters
        ----------
        missed_categories : Iterable
            Unknown categorical values encountered during ingestion.
        category_type : str
            Name of the categorical column or field group where values were missed.

        Returns
        -------
        None
            Appends a timestamped entry to ``category_errors__MM_YYYY.log``.

        Notes
        -----
        [AI re-factored]
        """
        if not missed_categories:
            return
        now_dt = now_et()
        current_month = now_dt.strftime('%m_%Y')
        log_path = DataManager.log_path / f"category_errors__{current_month}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            f.write(f"{now_dt.strftime('%Y-%m-%d %H:%M:%S')} - Missed category for {category_type}: {missed_categories}\n")

    @staticmethod
    def create_new_db(initial_day):
        """Initialize a fresh Parquet Lakehouse directory layout starting from a given day.

        Parameters
        ----------
        initial_day : str
            Initial ``YYYY-MM-DD`` date used to seed the first ``months/YYYY-MM`` directory.

        Returns
        -------
        None
            Regenerates the master universe CSV and creates lakehouse subdirectories.

        Notes
        -----
        [AI re-factored]
        """
        UM.gen_csv(DataManager.master_universe)
        p = ps.get_paths(DataManager.data_path)
        for key in ('staging', 'months', 'historic_daily', 'reference'):
            p[key].mkdir(parents=True, exist_ok=True)
        (p['months'] / str(initial_day)[:7]).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def save_qVar_data(day, time):
        """Pull Schwab Level-1 quotes and write an atomic 5-minute staging Parquet tick.

        Parameters
        ----------
        day : str
            Trading date in ``YYYY-MM-DD`` format.
        time : str
            Slot time label in ``HH:MM`` format (ET).

        Returns
        -------
        None
            Writes staging tick and ``staging/latest.parquet``, and updates EOD ``bars_1d.parquet`` after close.

        Notes
        -----
        Skips static fundamental payloads on 5m ticks and appends EOD daily bars at 16:15/16:20 ET (13:15/13:20 ET on half-days).
        [AI re-factored]
        """
        (raw_quotes_df, error_messages) = UM.return_universe_quotes_raw(
            DataManager.master_universe,
            fields='quote,reference,extended,regular',
        )
        if raw_quotes_df is None or raw_quotes_df.is_empty():
            print(f"Error: Failed to retrieve quotes for universe {DataManager.master_universe}. Messages: {error_messages}")
            return None

        res = ps.write_5m_quote_tick(
            raw_quotes_df=raw_quotes_df,
            day_str=day,
            time_str=time,
            data_path=DataManager.data_path,
            log_error_symbols_fn=DataManager._log_error_symbols,
            log_error_categories_fn=DataManager._log_error_categories,
        )

        # Zero-extra-API-call EOD daily bar snapshot 15m/20m after official session close
        # (16:15/16:20 ET regular, 13:15/13:20 ET half-days) — before any 20:00 ET 23h overnight rollover
        try:
            d_clean = str(day)[:10]
            t_clean = str(time)[:5]
            if is_nyse_trading_day(d_clean):
                close_et = get_nyse_close_time(d_clean)
                snap_slots = (
                    return_time_str_shift(close_et, mins=15),
                    return_time_str_shift(close_et, mins=20),
                )
                if t_clean in snap_slots:
                    ps.append_daily_bars_from_quotes(d_clean, raw_quotes_df, data_path=DataManager.data_path)
        except Exception as e:
            print(f"Warning updating 1d bar store for {day}: {e}")

        return {
            'success': bool(res.get('success')),
            'symbols_written': int(res.get('symbols_written', 0)),
            'total_db_symbols': res.get('symbols_written', 0),
        }

    @staticmethod
    def save_fVar_data(day):
        """Pull daily Schwab fundamentals and write them to ``fundamentals_1d.parquet``.

        Parameters
        ----------
        day : str
            Trading date in ``YYYY-MM-DD`` format.

        Returns
        -------
        None
            Persists daily fundamental and reference snapshots in ``data/months/YYYY-MM/fundamentals_1d.parquet``.

        Notes
        -----
        [AI re-factored]
        """
        (raw_fundamentals_df, error_messages) = UM.return_universe_quotes_raw(DataManager.master_universe)
        if raw_fundamentals_df is None or raw_fundamentals_df.is_empty():
            print(f"Error: Failed to retrieve fundamentals for universe {DataManager.master_universe}. Messages: {error_messages}")
            return False

        return ps.write_1d_fundamentals(
            raw_df=raw_fundamentals_df,
            day_str=day,
            data_path=DataManager.data_path,
            log_error_symbols_fn=DataManager._log_error_symbols,
            log_error_categories_fn=DataManager._log_error_categories,
        )

    @staticmethod
    def has_fundamental_data(day):
        """Check whether daily Schwab fundamental rows exist for a given date.

        Parameters
        ----------
        day : str
            Date string in ``YYYY-MM-DD`` format.

        Returns
        -------
        bool
            ``True`` if ``fundamentals_1d.parquet`` contains at least one row for ``day``.

        Notes
        -----
        [AI written]
        """
        p = ps.get_paths(DataManager.data_path)
        ym = str(day)[:7]
        f_path = p['months'] / ym / 'fundamentals_1d.parquet'
        if f_path.exists():
            try:
                d_val = date.fromisoformat(str(day)[:10])
                sub = pl.scan_parquet(f_path).filter(pl.col('day') == d_val).collect()
                if not sub.is_empty():
                    return True
            except Exception:
                pass
        return False

    @staticmethod
    def compact_month(month, year, overwrite_existing=False):
        """Compact staging and daily 5m files into a self-contained monthly Parquet archive.

        Parameters
        ----------
        month : int or str
            Calendar month number (1–12).
        year : int or str
            Four-digit calendar year.
        overwrite_existing : bool, optional
            If ``True``, rebuild the monthly archive even if already compacted.

        Returns
        -------
        None
            Writes ``quotes_5m.parquet``, syncs ``edgar_filings.parquet``, and updates ``SHA256SUMS``.

        Notes
        -----
        [AI written]
        """
        month_int = int(month)
        year_int = int(year)
        print(f"\tCompacting monthly Parquet archive for {year_int}-{month_int:02d} (overwrite_existing={overwrite_existing})")
        return ps.compact_month(
            year=year_int,
            month=month_int,
            data_path=DataManager.data_path,
            overwrite_existing=overwrite_existing,
        )

    @staticmethod
    def month_needs_compaction(year: int, month: int) -> bool:
        """Check whether a calendar month has uncompacted staging or daily 5m files.

        Parameters
        ----------
        year : int
            Four-digit calendar year.
        month : int
            Calendar month number (1–12).

        Returns
        -------
        bool
            ``True`` if uncompacted 5-minute files exist for ``YYYY-MM``.

        Notes
        -----
        [AI written]
        """
        p = ps.get_paths(DataManager.data_path)
        ym = f"{int(year):04d}-{int(month):02d}"
        month_dir = p['months'] / ym
        daily_dir = month_dir / 'daily'
        if daily_dir.exists() and any(daily_dir.glob('*.parquet')):
            return True
        if p['staging'].exists() and any(s.is_dir() and s.name.startswith(ym) for s in p['staging'].iterdir()):
            return True
        return False

    @staticmethod
    def compact_staging_days():
        """Compact completed staging tick directories into daily Parquet files.

        Returns
        -------
        None
            Merges completed intraday staging ticks into daily files under ``months/YYYY-MM/``.

        Notes
        -----
        Monthly Parquet folders are self-contained and require no retention trimming.
        [AI written]
        """
        p = ps.get_paths(DataManager.data_path)
        now_dt = now_et()
        today_str = now_dt.strftime('%Y-%m-%d')
        now_hm = now_dt.strftime('%H:%M')
        days_compacted = 0
        if p['staging'].exists():
            for s_dir in sorted(p['staging'].iterdir()):
                if s_dir.is_dir() and len(s_dir.name) == 10 and s_dir.name <= today_str:
                    # Compact completed days (and today at 23:40 nightly maintenance)
                    if s_dir.name < today_str or now_hm >= '23:35':
                        if ps.compact_day(s_dir.name, data_path=DataManager.data_path) is not None:
                            days_compacted += 1

        days = DataReader.available_days()
        idents = DataReader.available_idents()
        return {
            'days_compacted': days_compacted,
            'num_days_after': len(days),
            'num_idents_after': len(idents),
        }

    @staticmethod
    def get_lakehouse_disk_size_mb() -> float:
        """Calculate the total on-disk size of the Parquet Lakehouse in megabytes.

        Returns
        -------
        float
            Combined size (MB) of ``months/``, ``staging/``, and ``historic_daily/``.

        Notes
        -----
        [AI written]
        """
        p = ps.get_paths(DataManager.data_path)
        total_size = 0
        for root_dir in (p['months'], p['staging'], p['historic_daily']):
            if root_dir.exists():
                for dirpath, _, filenames in os.walk(root_dir):
                    for f in filenames:
                        fp = os.path.join(dirpath, f)
                        if os.path.exists(fp):
                            total_size += os.path.getsize(fp)
        return round(total_size / (1024 * 1024), 2)

    @staticmethod
    def create_backup():
        """Copy core lakehouse subdirectories into a sibling ``data_backup`` directory.

        Returns
        -------
        None
            Replaces any existing ``data_backup`` folder with copies of ``months``, ``staging``, ``historic_daily``, and ``reference``.

        Notes
        -----
        [AI re-factored]
        """
        backup_path = Path(DataManager.data_path).parent / 'data_backup'
        if backup_path.exists():
            shutil.rmtree(backup_path)
        backup_path.mkdir(parents=True, exist_ok=True)
        for sub in ('months', 'staging', 'historic_daily', 'reference'):
            src = DataManager.data_path / sub
            if src.exists():
                shutil.copytree(src, backup_path / sub)

    @staticmethod
    def available_days(freq: str = '5m', start: str | None = None, end: str | None = None) -> list[str]:
        """Return sorted available trading dates in the Lakehouse for a store frequency.

        Parameters
        ----------
        freq : str, optional
            Target store frequency (``'5m'`` or ``'1d'``).
        start : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` start bound.
        end : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` end bound.

        Returns
        -------
        list[str]
            Sorted list of available ``YYYY-MM-DD`` date strings.

        Notes
        -----
        [AI written]
        """
        return DataReader.available_days(freq=freq, start=start, end=end)

    @staticmethod
    def available_idents(start: str | None = None, end: str | None = None, asset_type: str = 'all') -> list[str]:
        """Return sorted ticker symbols available in the Lakehouse over a date range.

        Parameters
        ----------
        start : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` start bound.
        end : str or None, optional
            Optional inclusive ``YYYY-MM-DD`` end bound.
        asset_type : str, optional
            Asset-type filter forwarded to ``DataReader.available_idents`` (default ``'all'``).

        Returns
        -------
        list[str]
            Sorted list of matching ticker symbols.

        Notes
        -----
        [AI written]
        """
        return DataReader.available_idents(start=start, end=end, asset_type=asset_type)

    @staticmethod
    def return_db_stats() -> dict | None:
        """Compute high-level inventory counts for the Parquet Lakehouse.

        Returns
        -------
        dict or None
            Dictionary with ``num_days``, ``num_idents``, ``num_qVars``, ``num_fVars``, and ``current_universe_size``, or ``None`` if no Parquet data exists.

        Notes
        -----
        [AI re-factored]
        """
        if not DataReader.has_parquet_data():
            return None
        days = DataReader.available_days()
        idents = DataReader.available_idents()
        try:
            u_size = len(UM.return_universe_list(DataManager.master_universe))
        except Exception:
            u_size = len(idents)
        return {
            'num_days': len(days),
            'num_idents': len(idents),
            'num_qVars': len(DataManager.quote_fields) + len(DataManager.extra_quote_fields),
            'num_fVars': len(DataManager.fundamental_fields) + len(DataManager.extra_fundamental_fields),
            'current_universe_size': u_size,
        }

    @staticmethod
    def save_corporate_actions_for_day(day):
        """Fetch and persist corporate actions for a single day indexed by ``ex_date``.

        Parameters
        ----------
        day : str
            Target date in ``YYYY-MM-DD`` format.

        Returns
        -------
        None
            Upserts split and dividend records into ``data/months/YYYY-MM/corporate_actions.parquet``.

        Notes
        -----
        Uses Polygon/Massive as primary source with windowed Alpaca and Schwab fallbacks.
        [AI written]
        """
        syms = None
        try:
            syms = UM.return_universe_list(DataManager.master_universe)
        except Exception:
            syms = None
        return ps.save_corporate_actions_range(
            start_day=day,
            end_day=day,
            data_path=DataManager.data_path,
            symbols=syms,
        )

    @staticmethod
    def backfill_new_symbols_daily_history(symbols: list[str], years: int = 20):
        """Backfill multi-year unadjusted daily OHLCV bars for newly added universe symbols.

        Parameters
        ----------
        symbols : list[str]
            List of newly added ticker symbols to backfill.
        years : int, optional
            Number of trailing years of daily history to request (default ``20``).

        Returns
        -------
        int
            Number of missing symbols successfully backfilled into ``bars_1d.parquet``.

        Notes
        -----
        [AI written]
        """
        if not symbols:
            return 0
        p = ps.get_paths(DataManager.data_path)
        bars_path = p['historic_daily'] / 'bars_1d.parquet'
        if not bars_path.exists():
            return 0

        from logic.lib_clients import create_client_schwab, fetch_polygon_dividends, fetch_polygon_splits
        existing_syms = set(pl.scan_parquet(bars_path).select('ident').unique().collect()['ident'].to_list())
        missing_syms = [s for s in symbols if s not in existing_syms]
        if not missing_syms:
            return 0

        ca_all = p['historic_daily'] / 'corporate_actions_all.parquet'
        ca_df = pl.read_parquet(ca_all) if ca_all.exists() else pl.DataFrame()

        client = create_client_schwab()
        frames: list[pl.DataFrame] = []
        try:
            for idx, sym in enumerate(missing_syms):
                try:
                    resp = client.price_history(sym, periodType='year', period=years, frequencyType='daily', frequency=1).json()
                    candles = resp.get('candles') or []
                    if not candles:
                        continue
                    splits = []
                    special_divs = []
                    if not ca_df.is_empty():
                        sub_sp = ca_df.filter((pl.col('ident') == sym) & pl.col('corporate.splitRatio').is_not_null())
                        splits = [{'date': r['ex_date'].strftime('%Y-%m-%d'), 'ratio': float(r['corporate.splitRatio'])} for r in sub_sp.iter_rows(named=True)]
                        sub_sd = ca_df.filter(
                            (pl.col('ident') == sym)
                            & (pl.col('action_type') == 'cash_dividend')
                            & pl.col('corporate.divAmount').is_not_null()
                            & ((pl.col('dividend_type') == 'SC') | (pl.col('corporate.divAmount') >= 5.0))
                        )
                        special_divs = [
                            {
                                'date': r['ex_date'].strftime('%Y-%m-%d'),
                                'amount': float(r['corporate.divAmount']),
                                'type': str(r.get('dividend_type') or 'SC'),
                            }
                            for r in sub_sd.iter_rows(named=True)
                        ]
                    if not splits and ca_df.is_empty():
                        raw_sp = fetch_polygon_splits('2005-01-01', now_et().strftime('%Y-%m-%d'), ticker=sym)
                        splits = [{'date': s['execution_date'], 'ratio': float(s['split_to']) / float(s['split_from'])} for s in raw_sp if float(s.get('split_from') or 0) > 0]
                    if ca_df.is_empty():
                        raw_dv = fetch_polygon_dividends('2005-01-01', now_et().strftime('%Y-%m-%d'), ticker=sym)
                        special_divs = [
                            {
                                'date': dv['ex_dividend_date'],
                                'amount': float(dv['cash_amount']),
                                'type': str(dv.get('dividend_type') or 'CD'),
                            }
                            for dv in raw_dv
                            if dv.get('ex_dividend_date')
                            and float(dv.get('cash_amount') or 0) > 0
                            and (str(dv.get('dividend_type') or 'CD') == 'SC' or float(dv.get('cash_amount') or 0) >= 5.0)
                        ]
                    frames.append(ps.unadjust_schwab_daily_candles(candles, symbol=sym, splits=splits, special_divs=special_divs))
                    if idx + 1 < len(missing_syms):
                        tm.sleep(0.55)
                except Exception:
                    continue
        finally:
            if hasattr(client, 'tokens'):
                try:
                    client.tokens._close()
                except Exception:
                    pass

        if not frames:
            return 0
        new_bars = pl.concat(frames, how='diagonal_relaxed')
        existing_bars = pl.read_parquet(bars_path)
        merged = pl.concat([existing_bars, new_bars], how='diagonal_relaxed').unique(subset=['ident', 'day'], keep='last').sort(['ident', 'day'])
        ps.safe_write_bars_1d(merged, bars_path, min_expected_rows=existing_bars.height)
        return len(missing_syms)

    @staticmethod
    def backfill_missing_days_and_corporate_actions(
        backfill_5m: bool = False,
        sync_edgar: bool | None = None,
    ):
        """Detect and backfill missed NYSE trading days, corporate actions, and filings.

        Parameters
        ----------
        backfill_5m : bool, optional
            When ``True``, also recover missing 5-minute intraday bars via Schwab's 6.5-month price history endpoint.
        sync_edgar : bool or None, optional
            When ``True``, catch up missed SEC EDGAR filings; ``None`` uses default gap-recovery behavior.

        Returns
        -------
        None
            Updates corporate actions, optional 5m bars, and optional EDGAR records across current and prior months.

        Notes
        -----
        [AI written]
        """
        existing_days = set(DataReader.available_days())
        current_date = now_et().date()
        first_curr = current_date.replace(day=1)
        last_prev = first_curr - timedelta(days=1)
        start_date_str = last_prev.replace(day=1).strftime('%Y-%m-%d')
        end_date_str = current_date.strftime('%Y-%m-%d')

        expected_trading_days = get_nyse_trading_days(start_date_str, end_date_str)
        missing_days = [d for d in expected_trading_days if d not in existing_days and d < end_date_str]
        if not missing_days:
            return []

        # Track already-recovered corporate-action/EDGAR gap windows so 23:30 doesn't re-fetch prior unquoted months nightly
        gap_marker = Path(DataManager.data_path) / 'reference' / 'recovered_gap_days.json'
        recovered_set: set[str] = set()
        if not backfill_5m and gap_marker.exists():
            try:
                recovered_set = set(json.loads(gap_marker.read_text()))
            except Exception:
                recovered_set = set()
        unrecovered_days = [d for d in missing_days if d not in recovered_set]
        if not unrecovered_days:
            return []
        missing_days = unrecovered_days

        try:
            u_syms = UM.return_universe_list(DataManager.master_universe)
        except Exception:
            u_syms = None

        # 1. Recover corporate actions across [first_missing, last_missing] in one range call
        ps.save_corporate_actions_range(missing_days[0], missing_days[-1], data_path=DataManager.data_path, symbols=u_syms)

        # 2. Recover missed SEC EDGAR 10-K/10-Q filings on live path (or when explicitly requested)
        should_sync_edgar = (
            Path(DataManager.data_path).resolve() == ps.DEFAULT_DATA_PATH.resolve()
            if sync_edgar is None
            else sync_edgar
        )
        if should_sync_edgar:
            try:
                from logic.lib_edgar import detect_todays_filing_symbols, update_current_edgar_data_file
                syms = detect_todays_filing_symbols(start_date=missing_days[0], end_date=missing_days[-1], max_retries=3)
                if syms:
                    update_current_edgar_data_file(symbols_to_update=syms, max_retries=3)
            except Exception as e:
                print(f"\tWarning during EDGAR downtime catch-up: {e}")

        # 3. Optional 5-minute intraday recovery
        if backfill_5m:
            for d in missing_days:
                ps.backfill_intraday_day_from_schwab(d, symbols=u_syms or [], data_path=DataManager.data_path)
        else:
            try:
                gap_marker.parent.mkdir(parents=True, exist_ok=True)
                recovered_set.update(missing_days)
                gap_marker.write_text(json.dumps(sorted(recovered_set)))
            except Exception:
                pass

        return missing_days

    @staticmethod
    def gen_test_db(num_days: int, num_idents: int, start_date: str, num_full_nan_idents: int, random_day_skips: bool = True):
        """Generate a synthetic Parquet Lakehouse dataset for unit and integration testing.

        Parameters
        ----------
        num_days : int
            Number of synthetic trading days to generate.
        num_idents : int
            Total number of synthetic ticker symbols to create.
        start_date : str
            Starting ``YYYY-MM-DD`` date for the synthetic series.
        num_full_nan_idents : int
            Number of symbols populated entirely with missing/NaN values.
        random_day_skips : bool, optional
            If ``True``, randomly omit some dates to simulate gaps.

        Returns
        -------
        None
            Writes synthetic Parquet partitions into ``DataManager.data_path``.

        Notes
        -----
        [AI re-factored]
        """
        from random import sample
        day_list = return_day_str_range(start_date, n=num_days)
        if random_day_skips and len(day_list) > 1:
            skip_days = set(sample(day_list, max(1, num_days // 10)))
            day_list = [d for d in day_list if d not in skip_days]
        valid_idents = [f'SYM{i:05d}' for i in range(max(0, num_idents - num_full_nan_idents))]
        for d_str in day_list:
            rows = [{
                'ident': s,
                'quote.mark': float(np.random.uniform(20.0, 200.0)),
                'quote.lastPrice': float(np.random.uniform(20.0, 200.0)),
                'quote.totalVolume': int(np.random.randint(1000, 100000)),
                'quote.securityStatus': 'Normal',
            } for s in valid_idents]
            if rows:
                df_q = pl.DataFrame(rows)
                ps.write_5m_quote_tick(df_q, d_str, '10:00', data_path=DataManager.data_path)
                ps.compact_day(d_str, data_path=DataManager.data_path, prune_old_staging=False)
                df_f = pl.DataFrame([{'ident': s, 'quote.closePrice': 100.0, 'assetSubType': 'COE', 'reference.exchange': 'Q'} for s in valid_idents])
                ps.write_1d_fundamentals(df_f, d_str, data_path=DataManager.data_path)
