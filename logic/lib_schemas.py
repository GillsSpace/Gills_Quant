"""
Gills Quant Engine (@ Gill-01) — Canonical Lakehouse Schemas & Type Definitions
File: logic/lib_schemas.py

Leaf module (zero internal repository imports) holding all canonical Parquet
schemas, column inventories, semantic variable groups, and `Literal`/union
type aliases shared across `lib_parquet`, `lib_edgar`, `UniverseManager`,
`DataManager`, `DataReader`, and `lib_plots`.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

# ---------------------------------------------------------------------------
# 1. 5-Minute Schwab Quotes (`data/staging/` & `data/months/YYYY-MM/quotes_5m.parquet`)
# ---------------------------------------------------------------------------

QUOTES_5M_FLOAT_COLS: list[str] = [
    'reference.htbRate',
    'extended.askPrice', 'extended.bidPrice', 'extended.lastPrice', 'extended.mark',
    'quote.askPrice', 'quote.bidPrice', 'quote.lastPrice', 'quote.mark',
    'quote.52WeekHigh', 'quote.52WeekLow', 'quote.highPrice', 'quote.lowPrice',
    'quote.markChange', 'quote.markPercentChange', 'quote.openPrice',
    'quote.netChange', 'quote.netPercentChange',
    'quote.postMarketChange', 'quote.postMarketPercentChange',
    'regular.regularMarketLastPrice',
]

QUOTES_5M_INT_COLS: list[str] = [
    'reference.htbQuantity',
    'extended.askSize', 'extended.bidSize', 'extended.lastSize',
    'extended.tradeTime', 'extended.totalVolume', 'extended.quoteTime',
    'quote.askSize', 'quote.askTime', 'quote.bidSize', 'quote.bidTime',
    'quote.lastSize', 'quote.tradeTime', 'quote.totalVolume', 'quote.quoteTime',
    'regular.regularMarketLastSize', 'regular.regularMarketTradeTime',
]

QUOTES_5M_BOOL_COLS: list[str] = [
    'reference.isHardToBorrow',
    'reference.isShortable',
]

QUOTES_5M_STR_COLS: list[str] = [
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

# ---------------------------------------------------------------------------
# 2. Daily Schwab Fundamentals (`data/months/YYYY-MM/fundamentals_1d.parquet`)
# ---------------------------------------------------------------------------

FUNDAMENTALS_1D_DATE_COLS: list[str] = [
    'fundamental.declarationDate',
    'fundamental.divExDate',
    'fundamental.divPayDate',
    'fundamental.lastEarningsDate',
    'fundamental.nextDivExDate',
    'fundamental.nextDivPayDate',
]

FUNDAMENTALS_1D_FLOAT_COLS: list[str] = [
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

FUNDAMENTALS_1D_INT_COLS: list[str] = [
    'ssid',
    'fundamental.divFreq',
    'fundamental.sharesOutstanding',
]

FUNDAMENTALS_1D_STR_COLS: list[str] = [
    'assetSubType',
    'reference.exchange',
    'reference.cusip',
    'reference.description',
    'reference.fsiCode',
]

FUNDAMENTALS_1D_BOOL_COLS: list[str] = [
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

# ---------------------------------------------------------------------------
# 3. Corporate Actions, Historic Daily OHLCV, TradingView, & SEC EDGAR
# ---------------------------------------------------------------------------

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

TV_LONG_FILE_VARS: list[str] = [
    'name', 'type', 'sector', 'exchange', 'industry',
    'close', 'average_volume_30d_calc', 'market_cap_basic',
    # Analyst estimates & earnings calendar
    'earnings_release_next_date', 'earnings_release_date',
    'earnings_per_share_forecast_next_fq', 'revenue_forecast_next_fq',
    'price_target_1y', 'price_target_1y_delta',
    'price_earnings_fwd', 'enterprise_value_ebitda_fwd',
    # Free float
    'float_shares_outstanding', 'float_shares_percent_current',
    # ETF / fund metadata & flows
    'aum', 'nav', 'nav_discount_premium', 'expense_ratio', 'fund_flows.1M', 'brand',
    # Classification & domicile
    'subtype', 'is_primary', 'country',
]

TV_1D_SCHEMA: dict[str, pl.DataType] = {
    'day': pl.Date,
    'ident': pl.Utf8,
    'ticker_tv': pl.Utf8,
    'type': pl.Utf8,
    'exchange': pl.Utf8,
    'sector': pl.Utf8,
    'industry': pl.Utf8,
    'close': pl.Float64,
    'average_volume_30d_calc': pl.Float64,
    'market_cap_basic': pl.Float64,
    # Analyst estimates & earnings calendar
    'earnings_release_next_date': pl.Date,
    'earnings_release_date': pl.Date,
    'earnings_per_share_forecast_next_fq': pl.Float64,
    'revenue_forecast_next_fq': pl.Float64,
    'price_target_1y': pl.Float64,
    'price_target_1y_delta': pl.Float64,
    'price_earnings_fwd': pl.Float64,
    'enterprise_value_ebitda_fwd': pl.Float64,
    # Free float
    'float_shares_outstanding': pl.Float64,
    'float_shares_percent_current': pl.Float64,
    # ETF / fund metadata & flows
    'aum': pl.Float64,
    'nav': pl.Float64,
    'nav_discount_premium': pl.Float64,
    'expense_ratio': pl.Float64,
    'fund_flows.1M': pl.Float64,
    'brand': pl.Utf8,
    # Classification & domicile
    'subtype': pl.Utf8,
    'is_primary': pl.Boolean,
    'country': pl.Utf8,
}

EDGAR_RAW_METRIC_COLS: list[str] = [
    'revenue', 'costOfGoodsSold', 'grossProfit', 'operatingExpenses',
    'researchAndDevelopment', 'sellingGeneralAdmin', 'operatingIncome',
    'interestExpense', 'pretaxIncome', 'incomeTaxExpense', 'netIncome',
    'depreciationAmortization', 'epsBasic', 'epsDiluted', 'sharesDiluted',
    'cashAndEquivalents', 'shortTermInvestments', 'accountsReceivable',
    'inventory', 'currentAssets', 'ppAndENet', 'goodwill', 'intangibleAssets',
    'nonCurrentAssets', 'totalAssets', 'accountsPayable', 'shortTermDebt',
    'currentLiabilities', 'longTermDebt', 'nonCurrentLiabilities',
    'totalLiabilities', 'commonStock', 'retainedEarnings', 'stockholdersEquity',
    'operatingCashFlow', 'capitalExpenditures', 'investingCashFlow',
    'financingCashFlow', 'dividendsPaid', 'shareRepurchases', 'debtIssuance',
    'debtRepayment', 'netChangeInCash',
]

EDGAR_DERIVED_FIELDS: list[str] = [
    'ebitda', 'netDebt', 'freeCashFlow',
    'grossMargin', 'operatingMargin', 'profitMargin',
    'roe', 'roa', 'currentRatio', 'quickRatio', 'debtToEquity',
]

ALL_EDGAR_METRIC_COLS: list[str] = EDGAR_RAW_METRIC_COLS + EDGAR_DERIVED_FIELDS

EDGAR_SCHEMA: dict[str, pl.DataType] = {
    'ident': pl.Utf8,
    'cik': pl.Utf8,
    'accn': pl.Utf8,
    'form': pl.Utf8,
    'period_type': pl.Utf8,
    'fy': pl.Int32,
    'fp': pl.Utf8,
    'filed_date': pl.Date,
    'period_end': pl.Date,
    'fundamental.filingDate': pl.Date,
    'fundamental.periodEndDate': pl.Date,
    **{f'fundamental.{c}': pl.Float64 for c in ALL_EDGAR_METRIC_COLS},
}

# ---------------------------------------------------------------------------
# 4. Literal & Union Type Aliases
# ---------------------------------------------------------------------------

ReturnFmt = Literal['lazy', 'polars', 'pandas']
AdjustMode = Literal['none', 'split', 'total_return']
SplitAdjustMode = Literal['none', 'split']
AssetType = Literal['all', 'stocks', 'funds']
EdgarPeriod = Literal['Q', 'FY']
DataFreq = Literal['5m', '1d']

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

TradingViewVar = Literal[
    'ticker_tv',
    'type',
    'exchange',
    'sector',
    'industry',
    'tv.close',
    'average_volume_30d_calc',
    'market_cap_basic',
    'earnings_release_next_date',
    'earnings_release_date',
    'earnings_per_share_forecast_next_fq',
    'revenue_forecast_next_fq',
    'price_target_1y',
    'price_target_1y_delta',
    'price_earnings_fwd',
    'enterprise_value_ebitda_fwd',
    'float_shares_outstanding',
    'float_shares_percent_current',
    'aum',
    'nav',
    'nav_discount_premium',
    'expense_ratio',
    'fund_flows.1M',
    'brand',
    'subtype',
    'is_primary',
    'country',
]

EdgarVar = Literal[
    'fundamental.filingDate', 'fundamental.periodEndDate',
    'fundamental.revenue', 'fundamental.costOfGoodsSold', 'fundamental.grossProfit',
    'fundamental.operatingExpenses', 'fundamental.researchAndDevelopment', 'fundamental.sellingGeneralAdmin',
    'fundamental.operatingIncome', 'fundamental.interestExpense', 'fundamental.pretaxIncome',
    'fundamental.incomeTaxExpense', 'fundamental.netIncome', 'fundamental.depreciationAmortization',
    'fundamental.epsBasic', 'fundamental.epsDiluted', 'fundamental.sharesDiluted',
    'fundamental.cashAndEquivalents', 'fundamental.shortTermInvestments', 'fundamental.accountsReceivable',
    'fundamental.inventory', 'fundamental.currentAssets', 'fundamental.ppAndENet',
    'fundamental.goodwill', 'fundamental.intangibleAssets', 'fundamental.nonCurrentAssets',
    'fundamental.totalAssets', 'fundamental.accountsPayable', 'fundamental.shortTermDebt',
    'fundamental.currentLiabilities', 'fundamental.longTermDebt', 'fundamental.nonCurrentLiabilities',
    'fundamental.totalLiabilities', 'fundamental.commonStock', 'fundamental.retainedEarnings',
    'fundamental.stockholdersEquity', 'fundamental.operatingCashFlow', 'fundamental.capitalExpenditures',
    'fundamental.investingCashFlow', 'fundamental.financingCashFlow', 'fundamental.dividendsPaid',
    'fundamental.shareRepurchases', 'fundamental.debtIssuance', 'fundamental.debtRepayment',
    'fundamental.netChangeInCash', 'fundamental.ebitda', 'fundamental.netDebt', 'fundamental.freeCashFlow',
    'fundamental.grossMargin', 'fundamental.operatingMargin', 'fundamental.profitMargin',
    'fundamental.roe', 'fundamental.roa', 'fundamental.currentRatio', 'fundamental.quickRatio',
    'fundamental.debtToEquity',
]

Panel5mVar = QuoteVar | FundamentalVar | TradingViewVar | Bar1dVar | EdgarVar | CorporateVar
Panel1dVar = FundamentalVar | TradingViewVar | Bar1dVar | EdgarVar | CorporateVar
Panel1dHistoricVar = Bar1dVar | EdgarVar | CorporateVar | FundamentalVar | TradingViewVar
PanelVar = Panel5mVar
PanelHistoricVar = Panel1dHistoricVar

# ---------------------------------------------------------------------------
# 5. Semantic Variable Sets (Adjustment, Resolution Guards, & Overlay Routing)
# ---------------------------------------------------------------------------

QUOTES_5M_ONLY_VARS: set[str] = (
    (set(QUOTES_5M_SCHEMA) - {'day', 'time', 'ts', 'ident'})
    - (set(FUNDAMENTALS_1D_SCHEMA) - {'day', 'ident'})
)

PRICE_COLS_5M: set[str] = {
    'quote.openPrice', 'quote.highPrice', 'quote.lowPrice', 'quote.lastPrice',
    'quote.mark', 'quote.askPrice', 'quote.bidPrice',
    'quote.52WeekHigh', 'quote.52WeekLow',
    'extended.lastPrice', 'extended.mark', 'extended.askPrice', 'extended.bidPrice',
    'regular.regularMarketLastPrice',
    'quote.closePrice',
}

VOLUME_COLS_5M: set[str] = {
    'quote.totalVolume', 'bar_volume_5m', 'extended.totalVolume',
    'quote.askSize', 'quote.bidSize', 'quote.lastSize',
    'extended.askSize', 'extended.bidSize', 'extended.lastSize',
    'regular.regularMarketLastSize',
}

EDGAR_FVAR_SET: set[str] = {f'fundamental.{c}' for c in ALL_EDGAR_METRIC_COLS} | {
    'fundamental.filingDate', 'fundamental.periodEndDate'
}

CORP_FVAR_SET: set[str] = {'corporate.splitRatio', 'corporate.divAmount'}
BAR_1D_VAR_SET: set[str] = {'open', 'high', 'low', 'close', 'volume'}
TV_META_VAR_SET: set[str] = set(TV_1D_SCHEMA) - {'day', 'ident', 'close'}
UNIVERSE_META_COLS: set[str] = set(TV_1D_SCHEMA) - {'day', 'ident', 'ticker_tv', 'close'}
