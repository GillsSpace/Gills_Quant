import os
import re
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from logic.lib_files import DEFAULT_CONFIG, get_config
from logic.lib_parquet import atomic_write_parquet, update_sha256sum_entry
from logic.lib_schemas import ALL_EDGAR_METRIC_COLS, EDGAR_DERIVED_FIELDS, EDGAR_SCHEMA
from logic.lib_time import now_et

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / 'universes'
REFERENCE_DIR = ROOT_DIR / 'data' / 'reference'
HISTORIC_DAILY_DIR = ROOT_DIR / 'data' / 'historic_daily'
MONTHS_DIR = ROOT_DIR / 'data' / 'months'

TICKER_CIK_CACHE_FILE = CACHE_DIR / 'sec_ticker_cik.json'  # Legacy read-only fallback
TICKER_CIK_PARQUET_FILE = REFERENCE_DIR / 'sec_ticker_cik.parquet'
TODAYS_FILING_SYMBOLS_FILE = REFERENCE_DIR / 'todays_filing_symbols.json'
CURRENT_EDGAR_PARQUET_FILE = REFERENCE_DIR / 'current_edgar_data.parquet'
EDGAR_FILINGS_ALL_FILE = HISTORIC_DAILY_DIR / 'edgar_filings_all.parquet'


def _get_sec_headers() -> dict[str, str]:
    """Build HTTP request headers containing the configured SEC EDGAR User-Agent.

    Returns
    -------
    dict[str, str]
        Dictionary with the required ``User-Agent`` header for SEC requests.

    Notes
    -----
    [AI written]
    """
    ua = get_config().get('sec_user_agent') or DEFAULT_CONFIG['sec_user_agent']
    return {'User-Agent': str(ua)}


SEC_HEADERS = _get_sec_headers()

TAG_MAP = {
    'revenue': [
        'RevenueFromContractWithCustomerExcludingAssessedTax',
        'SalesRevenueNet',
        'Revenues',
        'TotalRevenuesAndOtherIncome',
        'RealEstateRevenueNet'
    ],
    'costOfGoodsSold': [
        'CostOfGoodsAndServicesSold',
        'CostOfRevenue',
        'CostOfGoodsSold',
        'CostOfDirectMaterials'
    ],
    'grossProfit': [
        'GrossProfit'
    ],
    'operatingExpenses': [
        'OperatingExpenses',
        'CostsAndExpenses'
    ],
    'researchAndDevelopment': [
        'ResearchAndDevelopmentExpense',
        'ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost'
    ],
    'sellingGeneralAdmin': [
        'SellingGeneralAndAdministrativeExpense',
        'SellingAndMarketingExpense',
        'GeneralAndAdministrativeExpense'
    ],
    'operatingIncome': [
        'OperatingIncomeLoss'
    ],
    'interestExpense': [
        'InterestExpense',
        'InterestAndDebtExpense',
        'InterestExpenseNonoperating'
    ],
    'pretaxIncome': [
        'IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeTaxes',
        'IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest'
    ],
    'incomeTaxExpense': [
        'IncomeTaxExpenseBenefit'
    ],
    'netIncome': [
        'NetIncomeLoss',
        'ProfitLoss'
    ],
    'depreciationAmortization': [
        'DepreciationDepletionAndAmortization',
        'DepreciationAndAmortization',
        'Depreciation'
    ],
    'epsBasic': [
        'EarningsPerShareBasic'
    ],
    'epsDiluted': [
        'EarningsPerShareDiluted'
    ],
    'sharesDiluted': [
        'WeightedAverageNumberOfDilutedSharesOutstanding'
    ],
    'cashAndEquivalents': [
        'CashAndCashEquivalentsAtCarryingValue',
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents'
    ],
    'shortTermInvestments': [
        'MarketableSecuritiesCurrent',
        'ShortTermInvestments',
        'AvailableForSaleSecuritiesCurrent'
    ],
    'accountsReceivable': [
        'AccountsReceivableNetCurrent',
        'ReceivablesNetCurrent'
    ],
    'inventory': [
        'InventoryNet',
        'InventoryFinishedGoodsNetOfReserves'
    ],
    'currentAssets': [
        'AssetsCurrent'
    ],
    'ppAndENet': [
        'PropertyPlantAndEquipmentNet'
    ],
    'goodwill': [
        'Goodwill'
    ],
    'intangibleAssets': [
        'IntangibleAssetsNetExcludingGoodwill',
        'FiniteLivedIntangibleAssetsNet'
    ],
    'nonCurrentAssets': [
        'AssetsNoncurrent'
    ],
    'totalAssets': [
        'Assets'
    ],
    'accountsPayable': [
        'AccountsPayableCurrent'
    ],
    'shortTermDebt': [
        'DebtCurrent',
        'CommercialPaper',
        'ShortTermBorrowings'
    ],
    'currentLiabilities': [
        'LiabilitiesCurrent'
    ],
    'longTermDebt': [
        'LongTermDebtNoncurrent',
        'LongTermDebtAndCapitalLeaseObligations'
    ],
    'nonCurrentLiabilities': [
        'LiabilitiesNoncurrent'
    ],
    'totalLiabilities': [
        'Liabilities'
    ],
    'commonStock': [
        'CommonStockValue',
        'CommonStocksIncludingAdditionalPaidInCapital'
    ],
    'retainedEarnings': [
        'RetainedEarningsAccumulatedDeficit'
    ],
    'stockholdersEquity': [
        'StockholdersEquity',
        'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest'
    ],
    'operatingCashFlow': [
        'NetCashProvidedByUsedInOperatingActivities'
    ],
    'capitalExpenditures': [
        'PaymentsToAcquirePropertyPlantAndEquipment',
        'PaymentsToAcquireProductiveAssets'
    ],
    'investingCashFlow': [
        'NetCashProvidedByUsedInInvestingActivities'
    ],
    'financingCashFlow': [
        'NetCashProvidedByUsedInFinancingActivities'
    ],
    'dividendsPaid': [
        'PaymentsOfDividends',
        'PaymentsOfDividendsCommonStock'
    ],
    'shareRepurchases': [
        'PaymentsForRepurchaseOfCommonStock',
        'PaymentsForRepurchaseOfEquity'
    ],
    'debtIssuance': [
        'ProceedsFromIssuanceOfLongTermDebt'
    ],
    'debtRepayment': [
        'RepaymentsOfLongTermDebt'
    ],
    'netChangeInCash': [
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect'
    ]
}


def lookup_cik(symbol: str, ticker_cik_map: dict) -> str | None:
    """Resolve a Schwab-formatted ticker symbol to its 10-digit SEC CIK.

    Parameters
    ----------
    symbol : str
        Ticker symbol (e.g., ``'AAPL'``, ``'BRK/B'``, ``'ABR/PRD'``).
    ticker_cik_map : dict
        Mapping of normalized ticker strings to 10-digit zero-padded CIK strings.

    Returns
    -------
    str or None
        10-digit SEC CIK string if matched, or ``None`` if not found.

    Notes
    -----
    Tries exact match, slash-to-dash preferred/class variants, and parent issuer before ``/PR``.
    [AI written]
    """
    if not symbol or not ticker_cik_map:
        return None
    s = symbol.strip().upper()
    candidates = [
        s,
        s.replace('/PR', '-P').replace('/', '-'),
        s.replace('/', '-'),
        s.replace('/', ''),
    ]
    if '/PR' in s:
        candidates.append(s.split('/PR')[0])
    elif '/' in s:
        candidates.append(s.split('/')[0])

    for cand in candidates:
        if cand in ticker_cik_map:
            return ticker_cik_map[cand]
    return None


def _persist_ticker_cik_map(ticker_map: dict) -> None:
    """Write the ticker-to-CIK mapping atomically to ``sec_ticker_cik.parquet``.

    Parameters
    ----------
    ticker_map : dict
        Mapping of ticker symbols to 10-digit CIK strings.

    Returns
    -------
    None
        Writes the sorted Parquet cache file via ``atomic_write_parquet``.

    Notes
    -----
    [AI written]
    """
    df_map = pl.DataFrame({
        'ticker': list(ticker_map.keys()),
        'cik': list(ticker_map.values()),
    }).sort('ticker')
    atomic_write_parquet(df_map, TICKER_CIK_PARQUET_FILE)


def get_ticker_cik_map(force_refresh: bool = False) -> dict:
    """Load or download the official SEC ticker-to-CIK mapping cache.

    Parameters
    ----------
    force_refresh : bool, optional
        If ``True``, bypass the local Parquet cache and re-fetch from SEC.

    Returns
    -------
    dict
        Mapping of ticker symbols to 10-digit zero-padded CIK strings.

    Notes
    -----
    Auto-refreshes if the cached file is older than 7 days or contains fewer than 100 entries.
    [AI written]
    """
    if not force_refresh and TICKER_CIK_PARQUET_FILE.exists():
        file_age_days = (time.time() - TICKER_CIK_PARQUET_FILE.stat().st_mtime) / (3600 * 24)
        if file_age_days < 7:
            try:
                df_cached = pl.read_parquet(TICKER_CIK_PARQUET_FILE)
                if df_cached.height >= 100 and 'ticker' in df_cached.columns and 'cik' in df_cached.columns:
                    return dict(zip(df_cached['ticker'].to_list(), df_cached['cik'].to_list()))
            except Exception:
                pass

    if not force_refresh and TICKER_CIK_CACHE_FILE.exists():
        file_age_days = (time.time() - TICKER_CIK_CACHE_FILE.stat().st_mtime) / (3600 * 24)
        if file_age_days < 7:
            try:
                with open(TICKER_CIK_CACHE_FILE, 'r') as f:
                    cached = json.load(f)
                if isinstance(cached, dict) and len(cached) >= 100:
                    return cached
            except Exception:
                pass

    try:
        url = 'https://www.sec.gov/files/company_tickers.json'
        req = urllib.request.Request(url, headers=_get_sec_headers())
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode('utf-8'))

        ticker_map = {
            v['ticker'].upper(): str(v['cik_str']).zfill(10)
            for v in data.values()
            if isinstance(v, dict) and v.get('ticker') and v.get('cik_str') is not None
        }
        if ticker_map:
            _persist_ticker_cik_map(ticker_map)
        return ticker_map
    except Exception as e:
        print(f"Failed to fetch SEC Ticker->CIK map: {e}")
        if TICKER_CIK_PARQUET_FILE.exists():
            try:
                df_cached = pl.read_parquet(TICKER_CIK_PARQUET_FILE)
                return dict(zip(df_cached['ticker'].to_list(), df_cached['cik'].to_list()))
            except Exception:
                pass
        if TICKER_CIK_CACHE_FILE.exists():
            try:
                with open(TICKER_CIK_CACHE_FILE, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}


def fetch_sec_company_facts(cik: str, sleep_sec: float = 0.11) -> dict:
    """Fetch official SEC XBRL company facts JSON directly into memory.

    Parameters
    ----------
    cik : str
        10-digit SEC CIK identifier (zero-padded automatically if shorter).
    sleep_sec : float, optional
        Rate-limit sleep duration in seconds before issuing the request (default ``0.11``).

    Returns
    -------
    dict
        Parsed SEC ``companyfacts`` JSON payload, or an empty dictionary on failure/missing CIK.

    Notes
    -----
    [AI written]
    """
    if not cik:
        return {}
    cik_padded = str(cik).zfill(10)
    url = f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json'
    req = urllib.request.Request(url, headers=_get_sec_headers())
    try:
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except Exception:
        return {}


def _safe_float(val, default=np.nan):
    """Convert a value to ``float``, returning ``default`` on ``None``, ``NaN``, or errors.

    Parameters
    ----------
    val : Any
        Input value to convert.
    default : float, optional
        Fallback value returned when conversion fails or yields ``NaN`` (default ``np.nan``).

    Returns
    -------
    float
        Converted finite/valid float value or ``default``.

    Notes
    -----
    [AI written]
    """
    if val is None:
        return default
    try:
        res = float(val)
        return res if not np.isnan(res) else default
    except (ValueError, TypeError):
        return default


def _duration_days(start_str: str, end_str: str) -> int | None:
    """Compute the calendar-day span between two ISO date strings.

    Parameters
    ----------
    start_str : str
        Period start date string (at least ``YYYY-MM-DD`` prefix).
    end_str : str
        Period end date string (at least ``YYYY-MM-DD`` prefix).

    Returns
    -------
    int or None
        Number of days between start and end, or ``None`` if either input is missing or invalid.

    Notes
    -----
    [AI written]
    """
    if not start_str or not end_str:
        return None
    try:
        d0 = date.fromisoformat(start_str[:10])
        d1 = date.fromisoformat(end_str[:10])
        return (d1 - d0).days
    except Exception:
        return None


def _classify_period(start_str: str, end_str: str, form: str) -> str | None:
    """Classify an XBRL fact duration into instant, standalone quarter, or full year.

    Parameters
    ----------
    start_str : str
        XBRL fact start date string, or empty for balance-sheet instants.
    end_str : str
        XBRL fact period end date string.
    form : str
        SEC filing form type (e.g., ``'10-Q'``, ``'10-K'``, ``'10-K/A'``).

    Returns
    -------
    str or None
        ``'INSTANT'`` (no start date), ``'Q'`` (65–115 days), ``'FY'`` (340–390 days), or ``None`` for cumulative/stub periods.

    Notes
    -----
    Prevents mixing 6m/9m YTD cumulative flow numbers with standalone 3-month quarterly figures.
    [AI written]
    """
    if not start_str:
        return 'INSTANT'
    days = _duration_days(start_str, end_str)
    if days is None:
        return None
    if 65 <= days <= 115:
        return 'Q'
    if 340 <= days <= 390 and form in ('10-K', '10-K/A', '10-Q', '10-Q/A'):
        return 'FY'
    return None


def _compute_derived_metrics(extracted: dict) -> dict:
    """Populate derived profitability, cash flow, leverage, and liquidity metrics in place.

    Parameters
    ----------
    extracted : dict
        Dictionary of raw extracted XBRL financial line items.

    Returns
    -------
    dict
        The mutated ``extracted`` dictionary augmented with derived metrics and ratios.

    Notes
    -----
    [AI written]
    """
    rev = _safe_float(extracted.get('revenue'))
    cogs = _safe_float(extracted.get('costOfGoodsSold'))
    op_inc = _safe_float(extracted.get('operatingIncome'))
    net_inc = _safe_float(extracted.get('netIncome'))
    da = _safe_float(extracted.get('depreciationAmortization'), default=0.0)
    assets = _safe_float(extracted.get('totalAssets'))
    equity = _safe_float(extracted.get('stockholdersEquity'))
    curr_assets = _safe_float(extracted.get('currentAssets'))
    curr_liab = _safe_float(extracted.get('currentLiabilities'))
    st_debt = _safe_float(extracted.get('shortTermDebt'), default=0.0)
    lt_debt = _safe_float(extracted.get('longTermDebt'), default=0.0)
    cash = _safe_float(extracted.get('cashAndEquivalents'), default=0.0)
    st_inv = _safe_float(extracted.get('shortTermInvestments'), default=0.0)
    rec = _safe_float(extracted.get('accountsReceivable'), default=0.0)
    op_cf = _safe_float(extracted.get('operatingCashFlow'))
    capex = _safe_float(extracted.get('capitalExpenditures'), default=0.0)

    if np.isnan(_safe_float(extracted.get('grossProfit'))) and not np.isnan(rev) and not np.isnan(cogs):
        extracted['grossProfit'] = rev - cogs

    extracted['ebitda'] = (op_inc + da) if not np.isnan(op_inc) else np.nan

    has_bs = any(
        not np.isnan(_safe_float(extracted.get(k)))
        for k in ('shortTermDebt', 'longTermDebt', 'cashAndEquivalents', 'shortTermInvestments', 'totalAssets')
    )
    tot_debt = st_debt + lt_debt
    extracted['netDebt'] = (tot_debt - (cash + st_inv)) if has_bs else np.nan
    extracted['freeCashFlow'] = (op_cf - capex) if not np.isnan(op_cf) else np.nan

    def _safe_ratio(num, den):
        """Divide ``num`` by ``den``, returning ``np.nan`` for missing, NaN, or zero inputs.

        Parameters
        ----------
        num : float or None
            Numerator value.
        den : float or None
            Denominator value.

        Returns
        -------
        float
            Quotient ``num / den``, or ``np.nan`` if undefined.

        Notes
        -----
        [AI written]
        """
        if num is None or den is None or np.isnan(num) or np.isnan(den) or den == 0:
            return np.nan
        return num / den

    extracted['grossMargin'] = _safe_ratio(_safe_float(extracted.get('grossProfit')), rev)
    extracted['operatingMargin'] = _safe_ratio(op_inc, rev)
    extracted['profitMargin'] = _safe_ratio(net_inc, rev)
    extracted['roe'] = _safe_ratio(net_inc, equity)
    extracted['roa'] = _safe_ratio(net_inc, assets)
    extracted['currentRatio'] = _safe_ratio(curr_assets, curr_liab)
    extracted['quickRatio'] = _safe_ratio((cash + st_inv + rec) if has_bs else np.nan, curr_liab)
    extracted['debtToEquity'] = _safe_ratio(tot_debt if has_bs else np.nan, equity)
    return extracted


def extract_point_in_time_sec_fundamentals(facts: dict, target_day: str, prefer_period: str = 'Q') -> dict:
    """Extract point-in-time SEC XBRL fundamentals filed on or before ``target_day``.

    Parameters
    ----------
    facts : dict
        SEC ``companyfacts`` JSON payload for a single issuer.
    target_day : str
        Point-in-time cutoff date in ``YYYY-MM-DD`` format (``filed <= target_day``).
    prefer_period : str, optional
        Preferred flow period classification (``'Q'`` or ``'FY'``).

    Returns
    -------
    dict
        Dictionary of extracted line items, metadata, and derived ratios.

    Notes
    -----
    Strictly rejects 6m/9m cumulative YTD entries in Q2/Q3 10-Qs when standalone quarterly/annual values exist.
    [AI written]
    """
    target_clean = str(target_day)[:10]
    if not facts or 'facts' not in facts or 'us-gaap' not in facts['facts']:
        return {}

    gaap = facts['facts']['us-gaap']
    extracted = {}
    latest_filed = None
    latest_end = None

    for key, tag_list in TAG_MAP.items():
        best_item = None
        best_rank = (-1, '', '')
        for tag in tag_list:
            if tag not in gaap:
                continue
            units = gaap[tag].get('units', {})
            for unit_name in ('USD', 'shares', 'USD/shares'):
                if unit_name not in units:
                    continue
                for item in units[unit_name]:
                    filed = str(item.get('filed') or '')[:10]
                    form = str(item.get('form') or '')
                    end = str(item.get('end') or '')[:10]
                    start = str(item.get('start') or '')[:10]
                    if form not in ('10-K', '10-Q', '10-K/A', '10-Q/A') or not filed or not end or filed > target_clean:
                        continue
                    ptype = _classify_period(start, end, form)
                    if ptype is None:
                        continue
                    # Prefer requested period type ('Q' > 'FY' for flow items; 'INSTANT' has rank 2)
                    if ptype == 'INSTANT':
                        p_score = 2
                    elif ptype == prefer_period:
                        p_score = 2
                    else:
                        p_score = 1
                    cand_rank = (end, filed, p_score)
                    if best_item is None or (cand_rank[0], cand_rank[1], cand_rank[2]) > (best_rank[1], best_rank[2], best_rank[0]):
                        best_item = item
                        best_rank = (p_score, end, filed)
            if best_item is not None:
                break

        if best_item is not None:
            extracted[key] = _safe_float(best_item.get('val'), default=np.nan)
            f_date = str(best_item.get('filed') or '')[:10].replace('-', '')
            e_date = str(best_item.get('end') or '')[:10].replace('-', '')
            if f_date.isdigit() and (latest_filed is None or f_date > latest_filed):
                latest_filed = f_date
            if e_date.isdigit() and (latest_end is None or e_date > latest_end):
                latest_end = e_date

    if not extracted:
        return {}

    extracted['filingDate'] = _safe_float(latest_filed) if latest_filed else np.nan
    extracted['periodEndDate'] = _safe_float(latest_end) if latest_end else np.nan
    return _compute_derived_metrics(extracted)


def extract_all_sec_filings(facts: dict, symbol: str, cik: str = "") -> list[dict]:
    """Extract the full multi-year point-in-time filing history from a ``companyfacts`` payload.

    Parameters
    ----------
    facts : dict
        SEC ``companyfacts`` JSON payload for a single issuer.
    symbol : str
        Normalized ticker symbol attached to each output row.
    cik : str, optional
        10-digit SEC CIK attached to each output row.

    Returns
    -------
    list[dict]
        List of standalone quarterly (``'Q'``) and annual (``'FY'``) filing rows with derived metrics.

    Notes
    -----
    [AI written]
    """
    if not facts or 'facts' not in facts or 'us-gaap' not in facts['facts']:
        return []

    gaap = facts['facts']['us-gaap']
    cik_clean = str(cik or facts.get('cik') or '').zfill(10) if (cik or facts.get('cik')) else ''

    # Collect flow records keyed by (period_type, end, filed) and instant records keyed by (end, filed)
    flow_buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    instant_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    for key, tag_list in TAG_MAP.items():
        # Track seen bucket keys per metric so higher-priority tags in tag_list win
        seen_flow: set[tuple[str, str, str]] = set()
        seen_inst: set[tuple[str, str]] = set()
        for tag in tag_list:
            if tag not in gaap:
                continue
            units = gaap[tag].get('units', {})
            for unit_name in ('USD', 'shares', 'USD/shares'):
                if unit_name not in units:
                    continue
                for item in units[unit_name]:
                    filed = str(item.get('filed') or '')[:10]
                    end = str(item.get('end') or '')[:10]
                    start = str(item.get('start') or '')[:10]
                    form = str(item.get('form') or '')
                    if form not in ('10-K', '10-Q', '10-K/A', '10-Q/A') or len(filed) != 10 or len(end) != 10:
                        continue
                    val = _safe_float(item.get('val'))
                    if np.isnan(val):
                        continue

                    ptype = _classify_period(start, end, form)
                    if ptype is None:
                        continue

                    if ptype == 'INSTANT':
                        ik = (end, filed)
                        if ik not in seen_inst:
                            seen_inst.add(ik)
                            rec = instant_buckets.setdefault(ik, {
                                '_form': form,
                                '_accn': str(item.get('accn') or ''),
                                '_fy': item.get('fy'),
                                '_fp': str(item.get('fp') or ''),
                            })
                            rec[key] = val
                    else:
                        fk = (ptype, end, filed)
                        if fk not in seen_flow:
                            seen_flow.add(fk)
                            rec = flow_buckets.setdefault(fk, {
                                '_form': form,
                                '_accn': str(item.get('accn') or ''),
                                '_fy': item.get('fy'),
                                '_fp': str(item.get('fp') or ''),
                            })
                            rec[key] = val

    # Also capture balance-sheet-only filings if any (end, filed) had instant facts without flow facts
    for (end, filed), irec in instant_buckets.items():
        form = irec.get('_form', '')
        default_pt = 'FY' if form in ('10-K', '10-K/A') else 'Q'
        if (default_pt, end, filed) not in flow_buckets and ('Q', end, filed) not in flow_buckets and ('FY', end, filed) not in flow_buckets:
            flow_buckets[(default_pt, end, filed)] = dict(irec)

    # Sort instants by (end, filed) for point-in-time matching onto flow filings
    inst_by_end: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for (end, filed), irec in instant_buckets.items():
        inst_by_end.setdefault(end, []).append((filed, irec))
    for end in inst_by_end:
        inst_by_end[end].sort(key=lambda x: x[0])

    rows: list[dict] = []
    for (ptype, end, filed), frec in sorted(flow_buckets.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        merged = {k: v for k, v in frec.items() if not k.startswith('_')}
        # Attach matching point-in-time balance sheet items for same period_end filed <= this filing
        if end in inst_by_end:
            for i_filed, irec in inst_by_end[end]:
                if i_filed <= filed:
                    for k, v in irec.items():
                        if not k.startswith('_') and (k not in merged or np.isnan(_safe_float(merged.get(k)))):
                            merged[k] = v

        merged = _compute_derived_metrics(merged)
        fy_raw = frec.get('_fy')
        try:
            fy_val = int(fy_raw) if fy_raw is not None else None
        except (TypeError, ValueError):
            fy_val = None

        row: dict[str, Any] = {
            'ident': symbol,
            'cik': cik_clean,
            'accn': str(frec.get('_accn') or ''),
            'form': str(frec.get('_form') or ''),
            'period_type': ptype,
            'fy': fy_val,
            'fp': str(frec.get('_fp') or ''),
            'filed_date': filed,
            'period_end': end,
        }
        for col in ALL_EDGAR_METRIC_COLS:
            v = _safe_float(merged.get(col))
            row[f'fundamental.{col}'] = None if np.isnan(v) else float(v)
        row['fundamental.filingDate'] = filed
        row['fundamental.periodEndDate'] = end
        rows.append(row)

    return rows


def rows_to_edgar_df(rows: list[dict]) -> pl.DataFrame:
    """Convert raw EDGAR filing dictionaries into a schema-conformant, deduplicated Polars DataFrame.

    Parameters
    ----------
    rows : list[dict]
        List of filing row dictionaries produced by ``extract_all_sec_filings``.

    Returns
    -------
    pl.DataFrame
        Sorted DataFrame matching ``EDGAR_SCHEMA`` and deduplicated on ``(ident, period_type, period_end, filed_date)``.

    Notes
    -----
    [AI written]
    """
    schema = EDGAR_SCHEMA

    if not rows:
        return pl.DataFrame(schema=schema)

    df = pl.DataFrame(rows, infer_schema_length=None, strict=False)
    exprs = []
    for c, dt in schema.items():
        if c not in df.columns:
            exprs.append(pl.lit(None, dtype=dt).alias(c))
        elif dt == pl.Date:
            exprs.append(pl.col(c).cast(pl.Utf8).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False).alias(c))
        else:
            exprs.append(pl.col(c).cast(dt, strict=False).alias(c))
    return (
        df.select(exprs)
        .unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
        .sort(['ident', 'filed_date', 'period_end', 'period_type'])
    )


def sync_month_edgar_parquet(
    year: int,
    month: int,
    all_filings_df: pl.DataFrame | None = None,
    months_dir: Path | None = None,
    all_filings_path: Path | None = None,
) -> Path | None:
    """Write a self-contained monthly ``edgar_filings.parquet`` archive.

    Parameters
    ----------
    year : int
        Four-digit calendar year.
    month : int
        Calendar month number (1–12).
    all_filings_df : pl.DataFrame or None, optional
        Preloaded full filings history DataFrame; read from disk if ``None``.
    months_dir : Path or None, optional
        Override path to the ``months/`` directory.
    all_filings_path : Path or None, optional
        Override path to ``edgar_filings_all.parquet``.

    Returns
    -------
    Path or None
        Path to the written monthly Parquet file, or ``None`` if no source data exists.

    Notes
    -----
    Includes each stock's trailing 4 quarters + latest FY baseline prior to ``YYYY-MM-01`` plus all filings submitted during ``YYYY-MM``.
    [AI written]
    """
    src_path = all_filings_path or EDGAR_FILINGS_ALL_FILE
    if all_filings_df is None:
        if not src_path.exists():
            return None
        all_filings_df = pl.read_parquet(src_path)

    if all_filings_df.is_empty():
        return None

    m_start = date(int(year), int(month), 1)
    m_end = date(int(year) + (1 if int(month) == 12 else 0), 1 if int(month) == 12 else int(month) + 1, 1)

    prior = all_filings_df.filter(pl.col('filed_date') < m_start)
    prior_q = (
        prior.filter(pl.col('period_type') == 'Q')
        .sort(['ident', 'period_end', 'filed_date'])
        .group_by('ident', maintain_order=True)
        .tail(4)
    )
    prior_fy = (
        prior.filter(pl.col('period_type') == 'FY')
        .sort(['ident', 'period_end', 'filed_date'])
        .group_by('ident', maintain_order=True)
        .tail(2)
    )
    in_month = all_filings_df.filter((pl.col('filed_date') >= m_start) & (pl.col('filed_date') < m_end))

    slice_df = (
        pl.concat([prior_q, prior_fy, in_month], how='diagonal_relaxed')
        .unique(subset=['ident', 'period_type', 'period_end', 'filed_date'], keep='last')
        .sort(['ident', 'filed_date', 'period_end'])
    )

    target_root = months_dir or MONTHS_DIR
    out_file = target_root / f"{int(year):04d}-{int(month):02d}" / 'edgar_filings.parquet'
    atomic_write_parquet(slice_df, out_file)
    update_sha256sum_entry(out_file)
    return out_file


def update_ticker_cik_map(max_retries: int = 5) -> dict:
    """Refresh and persist the SEC ticker-to-CIK mapping with retries and backoff.

    Parameters
    ----------
    max_retries : int, optional
        Maximum download attempts before raising (default ``5``).

    Returns
    -------
    dict
        Refreshed ticker-to-CIK mapping dictionary.

    Notes
    -----
    Scheduled nightly at 03:15 AM ET.
    [AI written]
    """
    for attempt in range(1, max_retries + 1):
        try:
            url = 'https://www.sec.gov/files/company_tickers.json'
            req = urllib.request.Request(url, headers=_get_sec_headers())
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            ticker_map = {
                v['ticker'].upper(): str(v['cik_str']).zfill(10)
                for v in data.values()
                if isinstance(v, dict) and v.get('ticker') and v.get('cik_str') is not None
            }
            _persist_ticker_cik_map(ticker_map)
            print(f"\tUpdated SEC Ticker->CIK map ({len(ticker_map)} tickers)", flush=True)
            return ticker_map
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2 ** attempt)
            else:
                print(f"\tFailed fetching SEC Ticker->CIK map: {e}", flush=True)
    return get_ticker_cik_map(force_refresh=False)


def _poll_efts_ciks(start_date: str, end_date: str) -> set[str] | None:
    """Query SEC's paginated EFTS JSON index for CIKs filing in a date range.

    Parameters
    ----------
    start_date : str
        Inclusive start filing date in ``YYYY-MM-DD`` format.
    end_date : str
        Inclusive end filing date in ``YYYY-MM-DD`` format.

    Returns
    -------
    set[str] or None
        Set of 10-digit CIK strings with matching filings, or ``None`` if the response is not JSON.

    Notes
    -----
    Paginates so peak earnings days (>100 filings) are not truncated; returns ``None`` for XML test mocks.
    [AI written]
    """
    ciks: set[str] = set()
    offset = 0
    page_size = 100
    while True:
        params = urllib.parse.urlencode({
            'forms': '10-K,10-Q,10-K/A,10-Q/A',
            'startdt': start_date[:10],
            'enddt': end_date[:10],
            'from': str(offset),
            'size': str(page_size),
        })
        url = f"https://efts.sec.gov/LATEST/search-index?{params}"
        req = urllib.request.Request(url, headers=_get_sec_headers())
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
        stripped = raw.lstrip()
        if not stripped.startswith(b'{'):
            return None
        payload = json.loads(stripped.decode('utf-8'))
        hits_obj = payload.get('hits') or {}
        hits = hits_obj.get('hits') or []
        for h in hits:
            src = h.get('_source') or {}
            for raw_cik in (src.get('ciks') or []):
                digits = ''.join(ch for ch in str(raw_cik) if ch.isdigit())
                if digits:
                    ciks.add(digits.zfill(10))
        total_val = (hits_obj.get('total') or {}).get('value', 0)
        offset += len(hits)
        if not hits or offset >= int(total_val) or offset >= 5000:
            break
    return ciks


def _poll_atom_rss_ciks() -> set[str]:
    """Poll SEC EDGAR Atom RSS feeds for recent 10-Q and 10-K filing CIKs.

    Returns
    -------
    set[str]
        Set of 10-digit CIK strings parsed from recent RSS feed entry titles.

    Notes
    -----
    [AI written]
    """
    ciks: set[str] = set()
    headers = _get_sec_headers()
    for form_type in ('10-Q', '10-K'):
        url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type={form_type}&count=100&output=atom"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
            title = entry.find('{http://www.w3.org/2005/Atom}title')
            if title is not None and title.text:
                match = re.search(r'\((\d{10})\)', title.text)
                if match:
                    ciks.add(match.group(1))
    return ciks


def detect_todays_filing_symbols(
    universe_symbols: list | None = None,
    max_retries: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list:
    """Detect universe symbols with new 10-Q, 10-K, or amendment filings.

    Parameters
    ----------
    universe_symbols : list or None, optional
        Optional subset of ticker symbols to match; uses the master universe if ``None``.
    max_retries : int, optional
        Maximum retry attempts for SEC feed requests (default ``5``).
    start_date : str or None, optional
        Explicit inclusive start date (``YYYY-MM-DD``); defaults to yesterday ET.
    end_date : str or None, optional
        Explicit inclusive end date (``YYYY-MM-DD``); defaults to today ET.

    Returns
    -------
    list
        Sorted list of ticker symbols with detected filings in the query window.

    Notes
    -----
    Uses paginated EFTS search with Atom RSS fallback. Defaults to ``yesterday..today`` ET so the 03:15 ET run captures prior-day filings.
    [AI written]
    """
    if universe_symbols is None:
        try:
            u_df = pl.read_csv(CACHE_DIR / 'u00.csv')
            universe_symbols = u_df['name'].to_list()
        except Exception:
            universe_symbols = []

    ticker_cik_map = get_ticker_cik_map()
    now_dt = now_et()
    today_str = now_dt.strftime('%Y-%m-%d')
    yesterday_str = (now_dt - timedelta(days=1)).strftime('%Y-%m-%d')
    s_dt = start_date or yesterday_str
    e_dt = end_date or today_str
    ciks_found: set[str] = set()

    for attempt in range(1, max_retries + 1):
        try:
            efts_ciks = _poll_efts_ciks(s_dt, e_dt)
            if efts_ciks is not None:
                ciks_found.update(efts_ciks)
            else:
                ciks_found.update(_poll_atom_rss_ciks())
            break
        except Exception as e:
            try:
                ciks_found.update(_poll_atom_rss_ciks())
                break
            except Exception:
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                else:
                    print(f"\tFailed polling SEC filing feeds: {e}", flush=True)

    symbols_to_update = []
    if universe_symbols:
        for sym in universe_symbols:
            cik = lookup_cik(sym, ticker_cik_map)
            if cik and cik in ciks_found:
                symbols_to_update.append(sym)

    try:
        TODAYS_FILING_SYMBOLS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_f = TODAYS_FILING_SYMBOLS_FILE.with_name(f"{TODAYS_FILING_SYMBOLS_FILE.name}.{os.getpid()}.tmp")
        with open(tmp_f, 'w') as f:
            json.dump(symbols_to_update, f)
        os.replace(tmp_f, TODAYS_FILING_SYMBOLS_FILE)
    except Exception as e:
        print(f"\tWarning: Failed writing {TODAYS_FILING_SYMBOLS_FILE.name}: {e}")

    return symbols_to_update


def rebuild_current_edgar_data_file(
    universe_symbols: list | None = None,
    max_retries: int = 5,
    sync_history: bool | None = None,
) -> Any:
    """Rebuild ``current_edgar_data.parquet`` and update full filing history in memory.

    Parameters
    ----------
    universe_symbols : list or None, optional
        Optional list of ticker symbols to rebuild; uses the master universe when ``None``.
    max_retries : int, optional
        Maximum retry attempts per symbol request (default ``5``).
    sync_history : bool or None, optional
        Control whether ``edgar_filings_all.parquet`` and monthly archives are synced.

    Returns
    -------
    pl.DataFrame
        Rebuilt current EDGAR fundamentals snapshot DataFrame.

    Notes
    -----
    [AI written]
    """
    if universe_symbols is None:
        try:
            u_df = pl.read_csv(CACHE_DIR / 'u00.csv')
            universe_symbols = u_df['name'].to_list()
        except Exception:
            universe_symbols = []

    print(f"[EDGAR Recovery] Attempting to rebuild missing {CURRENT_EDGAR_PARQUET_FILE}...", flush=True)
    ticker_cik_map = get_ticker_cik_map()
    now_dt = now_et()
    target_day = now_dt.strftime("%Y-%m-%d")

    snap_rows = []
    hist_rows = []
    print(f"[EDGAR Recovery] Streaming in-memory SEC facts for {len(universe_symbols)} universe symbols...", flush=True)
    for sym in universe_symbols:
        cik = lookup_cik(sym, ticker_cik_map)
        if not cik:
            continue
        for attempt in range(1, max_retries + 1):
            try:
                facts = fetch_sec_company_facts(cik)
                if facts:
                    sec_dict = extract_point_in_time_sec_fundamentals(facts, target_day)
                    if sec_dict:
                        sec_dict['ident'] = sym
                        snap_rows.append(sec_dict)
                    hist_rows.extend(extract_all_sec_filings(facts, sym, cik))
                    del facts
                break
            except Exception:
                if attempt < max_retries:
                    time.sleep(1)

    df = pl.DataFrame(snap_rows, infer_schema_length=None, strict=False) if snap_rows else pl.DataFrame()
    if not df.is_empty():
        atomic_write_parquet(df, CURRENT_EDGAR_PARQUET_FILE)

    should_sync_hist = (
        CURRENT_EDGAR_PARQUET_FILE.resolve() == (REFERENCE_DIR / 'current_edgar_data.parquet').resolve()
        if sync_history is None
        else sync_history
    )
    if hist_rows and should_sync_hist:
        hist_df = rows_to_edgar_df(hist_rows)
        atomic_write_parquet(hist_df, EDGAR_FILINGS_ALL_FILE)
        update_sha256sum_entry(EDGAR_FILINGS_ALL_FILE)
        sync_month_edgar_parquet(now_dt.year, now_dt.month, hist_df)

    return df


def update_current_edgar_data_file(
    symbols_to_update: list | None = None,
    universe_symbols: list | None = None,
    max_retries: int = 5,
    sync_history: bool | None = None,
) -> Any:
    """Incrementally update current EDGAR fundamentals, history, and monthly archive.

    Parameters
    ----------
    symbols_to_update : list or None, optional
        Specific ticker symbols to refresh; reads today's detected filing list when ``None``.
    universe_symbols : list or None, optional
        Optional universe list used for fallback context and validation.
    max_retries : int, optional
        Maximum retry attempts per SEC request (default ``5``).
    sync_history : bool or None, optional
        Control whether ``edgar_filings_all.parquet`` and monthly archives are synced.

    Returns
    -------
    pl.DataFrame
        Updated current EDGAR fundamentals snapshot DataFrame.

    Notes
    -----
    [AI written]
    """
    if universe_symbols is None:
        try:
            u_df = pl.read_csv(CACHE_DIR / 'u00.csv')
            universe_symbols = u_df['name'].to_list()
        except Exception:
            universe_symbols = []

    if symbols_to_update is None and TODAYS_FILING_SYMBOLS_FILE.exists():
        try:
            with open(TODAYS_FILING_SYMBOLS_FILE, 'r') as f:
                symbols_to_update = json.load(f)
        except Exception:
            symbols_to_update = []

    if not CURRENT_EDGAR_PARQUET_FILE.exists():
        return rebuild_current_edgar_data_file(universe_symbols, max_retries=max_retries, sync_history=sync_history)

    current_df = pl.read_parquet(CURRENT_EDGAR_PARQUET_FILE)
    ticker_cik_map = get_ticker_cik_map()
    now_dt = now_et()
    target_day = now_dt.strftime("%Y-%m-%d")

    updates_dict = {}
    new_hist_rows: list[dict] = []

    if symbols_to_update:
        for sym in symbols_to_update:
            cik = lookup_cik(sym, ticker_cik_map)
            if not cik:
                continue
            for attempt in range(1, max_retries + 1):
                try:
                    facts = fetch_sec_company_facts(cik)
                    sec_dict = extract_point_in_time_sec_fundamentals(facts, target_day)
                    if sec_dict:
                        sec_dict['ident'] = sym
                        updates_dict[sym] = sec_dict
                    new_hist_rows.extend(extract_all_sec_filings(facts, sym, cik))
                    break
                except Exception as e:
                    if attempt == max_retries:
                        print(f"[03:25 EDGAR Update] Failed fetching facts for {sym}: {e}", flush=True)
                    else:
                        time.sleep(2 ** attempt)

    if universe_symbols and 'ident' in current_df.columns:
        current_df = current_df.filter(pl.col('ident').is_in(universe_symbols))

    existing_idents = set(current_df['ident'].to_list()) if 'ident' in current_df.columns else set()
    new_rows = []
    for sym, row in updates_dict.items():
        if sym in existing_idents:
            current_df = current_df.filter(pl.col('ident') != sym)
        new_rows.append(row)

    if new_rows:
        new_df = pl.DataFrame(new_rows, infer_schema_length=None, strict=False)
        current_df = pl.concat([current_df, new_df], how='diagonal_relaxed')

    atomic_write_parquet(current_df, CURRENT_EDGAR_PARQUET_FILE)

    should_sync_hist = (
        CURRENT_EDGAR_PARQUET_FILE.resolve() == (REFERENCE_DIR / 'current_edgar_data.parquet').resolve()
        if sync_history is None
        else sync_history
    )
    if new_hist_rows and should_sync_hist:
        delta_hist = rows_to_edgar_df(new_hist_rows)
        if EDGAR_FILINGS_ALL_FILE.exists():
            updated_syms = sorted({r['ident'] for r in new_hist_rows})
            base_hist = pl.read_parquet(EDGAR_FILINGS_ALL_FILE).filter(~pl.col('ident').is_in(updated_syms))
            combined_hist = pl.concat([base_hist, delta_hist], how='diagonal_relaxed').sort(['ident', 'filed_date', 'period_end'])
        else:
            combined_hist = delta_hist
        atomic_write_parquet(combined_hist, EDGAR_FILINGS_ALL_FILE)
        update_sha256sum_entry(EDGAR_FILINGS_ALL_FILE)
        sync_month_edgar_parquet(now_dt.year, now_dt.month, combined_hist)

    print(f"\tUpdated {CURRENT_EDGAR_PARQUET_FILE.name} (Total Symbols: {len(current_df)})", flush=True)
    return current_df
