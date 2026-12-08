import os
import shutil
import calendar
import time as tm
import numpy as np
import pandas as pd
import polars as pl

import json
from pathlib import Path
from pandas.api.types import CategoricalDtype
from datetime import datetime, timedelta, time, date

from logic.lib_time import *
from logic.UniverseManager import UniverseManager as UM
from logic import lib_parquet as ps
from logic.DataReader import DataReader


class DataManager:

    data_path = Path(__file__).resolve().parent.parent / 'data'
    # Unified Parquet Lakehouse directories
    staging_path = data_path / 'staging'
    months_path = data_path / 'months'
    historic_daily_path = data_path / 'historic_daily'
    reference_path = data_path / 'reference'
    current_path = reference_path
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

    quote_fields = [
        'reference.htbRate',
        'reference.htbQuantity',
        'extended.askPrice',
        'extended.askSize',
        'extended.bidPrice',
        'extended.bidSize',
        'extended.lastPrice',
        'extended.lastSize',
        'extended.tradeTime',
        'extended.totalVolume',
        'extended.quoteTime',
        'extended.mark',
        'quote.askPrice',
        'quote.askSize',
        'quote.askTime',
        'quote.bidPrice',
        'quote.bidSize',
        'quote.bidTime',
        'quote.lastPrice',
        'quote.lastSize',
        'quote.tradeTime',
        'quote.totalVolume',
        'quote.quoteTime',
        'quote.mark',
        'quote.52WeekHigh',
        'quote.52WeekLow',
        'quote.highPrice',
        'quote.lowPrice',
        'quote.markChange',
        'quote.markPercentChange',
        'quote.openPrice',
        'quote.netChange',
        'quote.netPercentChange',
        'quote.securityStatus',
        'quote.postMarketChange',
        'quote.postMarketPercentChange',
    ]

    extra_quote_fields = [
        'reference.isHardToBorrow',
        'reference.isShortable',
        'regular.regularMarketLastPrice',
        'regular.regularMarketLastSize',
        'regular.regularMarketTradeTime',
        'quote.askMICId',
        'quote.bidMICId',
        'quote.lastMICId',
        'bar_volume_5m',
        'is_backfilled',
    ]

    fundamental_fields = [
        'assetSubType',
        'ssid',
        'reference.exchange',
        'fundamental.avg10DaysVolume',
        'fundamental.avg1YearVolume',
        'fundamental.declarationDate',
        'fundamental.divAmount',
        'fundamental.divYield',
        'fundamental.divExDate',
        'fundamental.divFreq',
        'fundamental.divPayDate',
        'fundamental.divPayAmount',
        'fundamental.eps',
        'fundamental.lastEarningsDate',
        'fundamental.nextDivExDate',
        'fundamental.nextDivPayDate',
        'fundamental.peRatio',
        'fundamental.fundLeverageFactor',
        'quote.closePrice',
        'corporate.splitRatio',
        'corporate.divAmount',
        'fundamental.filingDate',
        'fundamental.periodEndDate',
        'fundamental.revenue',
        'fundamental.costOfGoodsSold',
        'fundamental.grossProfit',
        'fundamental.operatingExpenses',
        'fundamental.researchAndDevelopment',
        'fundamental.sellingGeneralAdmin',
        'fundamental.operatingIncome',
        'fundamental.interestExpense',
        'fundamental.pretaxIncome',
        'fundamental.incomeTaxExpense',
        'fundamental.netIncome',
        'fundamental.depreciationAmortization',
        'fundamental.ebitda',
        'fundamental.epsBasic',
        'fundamental.epsDiluted',
        'fundamental.sharesDiluted',
        'fundamental.cashAndEquivalents',
        'fundamental.shortTermInvestments',
        'fundamental.accountsReceivable',
        'fundamental.inventory',
        'fundamental.currentAssets',
        'fundamental.ppAndENet',
        'fundamental.goodwill',
        'fundamental.intangibleAssets',
        'fundamental.nonCurrentAssets',
        'fundamental.totalAssets',
        'fundamental.accountsPayable',
        'fundamental.shortTermDebt',
        'fundamental.currentLiabilities',
        'fundamental.longTermDebt',
        'fundamental.nonCurrentLiabilities',
        'fundamental.totalLiabilities',
        'fundamental.commonStock',
        'fundamental.retainedEarnings',
        'fundamental.stockholdersEquity',
        'fundamental.netDebt',
        'fundamental.operatingCashFlow',
        'fundamental.capitalExpenditures',
        'fundamental.freeCashFlow',
        'fundamental.investingCashFlow',
        'fundamental.financingCashFlow',
        'fundamental.dividendsPaid',
        'fundamental.shareRepurchases',
        'fundamental.debtIssuance',
        'fundamental.debtRepayment',
        'fundamental.netChangeInCash',
        'fundamental.grossMargin',
        'fundamental.operatingMargin',
        'fundamental.profitMargin',
        'fundamental.roe',
        'fundamental.roa',
        'fundamental.currentRatio',
        'fundamental.quickRatio',
        'fundamental.debtToEquity',
    ]

    extra_fundamental_fields = [
        'fundamental.sharesOutstanding',
        'reference.cusip',
        'reference.description',
        'reference.fsiCode',
        'reference.optionable',
        'reference.ethOptionEligible',
    ]

    quote_securityStatus_dtype = CategoricalDtype(categories=[
        'Normal', 'Halted', 'Closed', 'Unknown', 'None',
    ], ordered=True)

    fundamental_assetSubType_dtype = CategoricalDtype(categories=[
        'ADR', 'COE', 'PRF', 'UIT', 'CEF', 'ETF', 'ETN',
        'MUTUAL_FUND', 'MMF', 'INDEX', 'EQUITY', 'COMMON', 'OEF',
    ], ordered=True)

    fundamental_exchange_dtype = CategoricalDtype(categories=[
        'N', 'A', '9', 'P', 'Q', 'Z', 'B', 'V', '3',
    ], ordered=True)

    def __init__(self):
        p = ps.get_paths(self.data_path)
        for path in [
            self.current_path, self.log_path,
            p['staging'], p['months'], p['historic_daily'], p['reference'],
        ]:
            os.makedirs(path, exist_ok=True)

    @staticmethod
    def _log_error_symbols(error_symbols):
        if not error_symbols:
            return
        current_month = datetime.now().strftime('%m_%Y')
        log_path = DataManager.log_path / f"symbol_errors__{current_month}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"{timestamp} - Errors for symbols: {error_symbols}\n")

    @staticmethod
    def _log_error_categories(missed_categories, category_type: str):
        if not missed_categories:
            return
        current_month = datetime.now().strftime('%m_%Y')
        log_path = DataManager.log_path / f"category_errors__{current_month}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"{timestamp} - Missed category for {category_type}: {missed_categories}\n")

    @staticmethod
    def _log_error_missed_idents(missed_idents):
        if not missed_idents:
            return
        current_month = datetime.now().strftime('%m_%Y')
        log_path = DataManager.log_path / f"missed_idents__{current_month}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"{timestamp} - Missed idents: {missed_idents}\n")

    @staticmethod
    def add_db_day_shell(day, idents_for_day=None, is_initial_creation=False):
        """
        Parquet Lakehouse requires zero pre-allocated NaN day shells.
        Ensures the target month directory exists and compacts any completed prior staging days.
        """
        p = ps.get_paths(DataManager.data_path)
        ym = str(day)[:7]
        (p['months'] / ym).mkdir(parents=True, exist_ok=True)
        today_str = datetime.now().strftime('%Y-%m-%d')
        if p['staging'].exists():
            for s_dir in sorted(p['staging'].iterdir()):
                if s_dir.is_dir() and len(s_dir.name) == 10 and s_dir.name < today_str:
                    ps.compact_day(s_dir.name, data_path=DataManager.data_path)

    @staticmethod
    def create_new_db(initial_day):
        """Initializes a fresh Parquet Lakehouse structure starting from initial_day."""
        UM.gen_csv(DataManager.master_universe)
        p = ps.get_paths(DataManager.data_path)
        for key in ('staging', 'months', 'historic_daily', 'reference'):
            p[key].mkdir(parents=True, exist_ok=True)
        (p['months'] / str(initial_day)[:7]).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def save_qVar_data(day, time):
        """
        Pulls Schwab Level-1 quotes (skipping static fundamental payload via fields filter)
        and atomically writes a 5m Parquet staging tick + staging/latest.parquet in ~3ms.
        Also updates the 20-year daily bar store at post-close EOD ('20:00' / '23:30').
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

        cat = DataReader(DataManager.data_path)
        return {
            'success': bool(res.get('success')),
            'symbols_written': int(res.get('symbols_written', 0)),
            'total_db_symbols': res.get('symbols_written', 0),
            'active_days_count': len(cat.available_days()),
        }

    @staticmethod
    def save_fVar_data(day):
        """
        Pulls daily Schwab fundamentals & reference fields and writes them losslessly
        to data/months/YYYY-MM/fundamentals_1d.parquet.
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
        """Checks if daily Schwab fundamental rows exist for day in fundamentals_1d.parquet."""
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
        """
        Compacts daily/staging files for (year, month) into self-contained
        data/months/YYYY-MM/quotes_5m.parquet, syncs edgar_filings.parquet, and writes SHA256SUMS.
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
    def compact_staging_days():
        """
        Compacts any completed staging days into daily Parquet files (<1s).
        Monthly Parquet folders are self-contained and require zero destructive trimming.
        """
        p = ps.get_paths(DataManager.data_path)
        today_str = datetime.now().strftime('%Y-%m-%d')
        if p['staging'].exists():
            for s_dir in sorted(p['staging'].iterdir()):
                if s_dir.is_dir() and len(s_dir.name) == 10 and s_dir.name <= today_str:
                    # Compact completed days (and today at 23:40 nightly maintenance)
                    if s_dir.name < today_str or datetime.now().strftime('%H:%M') >= '23:35':
                        ps.compact_day(s_dir.name, data_path=DataManager.data_path)

        cat = DataReader(DataManager.data_path)
        days = cat.available_days()
        idents = cat.available_idents()
        return {
            'num_days_before': len(days),
            'num_days_after': len(days),
            'days_removed': [],
            'num_idents_before': len(idents),
            'num_idents_after': len(idents),
            'idents_removed': [],
        }

    @staticmethod
    def get_lakehouse_disk_size_mb() -> float:
        """Calculates total disk size (MB) of the Parquet Lakehouse (months/ + staging/ + historic_daily/)."""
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
        """Returns sorted available date strings (`YYYY-MM-DD`) for `'5m'` or `'1d'` store."""
        return DataReader(DataManager.data_path).available_days(freq=freq, start=start, end=end)

    @staticmethod
    def available_idents(start: str | None = None, end: str | None = None, asset_type: str = 'all') -> list[str]:
        """Returns sorted available ticker symbols filtered by date span and `asset_type`."""
        return DataReader(DataManager.data_path).available_idents(start=start, end=end, asset_type=asset_type)

    @staticmethod
    def return_db_stats() -> dict | None:
        cat = DataReader(DataManager.data_path)
        if not cat.has_parquet_data():
            return None
        days = cat.available_days()
        idents = cat.available_idents()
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
        """
        Fetches corporate actions (Polygon/Massive primary + windowed Alpaca + Schwab fallback)
        indexed strictly by ex_date and writes to months/YYYY-MM/corporate_actions.parquet.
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
        """
        Backfills 20-year actual-price daily OHLCV into historic_daily/bars_1d.parquet for newly added u00 symbols.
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
                    if not splits:
                        raw_sp = fetch_polygon_splits('2005-01-01', datetime.now().strftime('%Y-%m-%d'), ticker=sym)
                        splits = [{'date': s['execution_date'], 'ratio': float(s['split_to']) / float(s['split_from'])} for s in raw_sp if float(s.get('split_from') or 0) > 0]
                    if ca_df.is_empty():
                        raw_dv = fetch_polygon_dividends('2005-01-01', datetime.now().strftime('%Y-%m-%d'), ticker=sym)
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
    def backfill_missing_days_and_corporate_actions(backfill_5m: bool = False):
        """
        Detects missed weekday trading days in the current and previous month (e.g. after server downtime),
        recovers corporate actions and missed SEC EDGAR filings across the gap, and optionally recovers
        5-minute intraday bars via Schwab's 6.5-month 5m price_history endpoint.
        """
        cat = DataReader(DataManager.data_path)
        existing_days = set(cat.available_days())
        current_date = datetime.now().date()
        first_curr = current_date.replace(day=1)
        last_prev = first_curr - timedelta(days=1)
        start_date_str = last_prev.replace(day=1).strftime('%Y-%m-%d')
        end_date_str = current_date.strftime('%Y-%m-%d')

        expected_weekdays = return_day_str_range(start_date_str, end_date_str, exclude_weekends=True)
        missing_days = [d for d in expected_weekdays if d not in existing_days and d < end_date_str]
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

        # 1. Recover corporate actions across [first_missing, last_missing] in one range call
        DataManager.save_corporate_actions_range_wrapper(missing_days[0], missing_days[-1])

        # 2. Recover missed SEC EDGAR 10-K/10-Q filings on live path
        if Path(DataManager.data_path).resolve() == ps.DEFAULT_DATA_PATH.resolve():
            try:
                from logic.lib_edgar import detect_todays_filing_symbols, update_current_edgar_data_file
                syms = detect_todays_filing_symbols(start_date=missing_days[0], end_date=missing_days[-1], max_retries=3)
                if syms:
                    update_current_edgar_data_file(symbols_to_update=syms, max_retries=3)
            except Exception as e:
                print(f"\tWarning during EDGAR downtime catch-up: {e}")

        # 3. Optional 5-minute intraday recovery
        if backfill_5m:
            try:
                u_syms = UM.return_universe_list(DataManager.master_universe)
            except Exception:
                u_syms = []
            for d in missing_days:
                ps.backfill_intraday_day_from_schwab(d, symbols=u_syms, data_path=DataManager.data_path)
        else:
            try:
                gap_marker.parent.mkdir(parents=True, exist_ok=True)
                recovered_set.update(missing_days)
                gap_marker.write_text(json.dumps(sorted(recovered_set)))
            except Exception:
                pass

        return missing_days

    @staticmethod
    def save_corporate_actions_range_wrapper(start_day: str, end_day: str):
        syms = None
        try:
            syms = UM.return_universe_list(DataManager.master_universe)
        except Exception:
            syms = None
        return ps.save_corporate_actions_range(start_day, end_day, data_path=DataManager.data_path, symbols=syms)

    @staticmethod
    def gen_test_db(num_days: int, num_idents: int, start_date: str, num_full_nan_idents: int, random_day_skips: bool = True):
        """Generates a synthetic Parquet Lakehouse dataset for unit/integration testing."""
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
