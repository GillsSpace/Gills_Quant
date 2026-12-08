import os
import re
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SEC_HEADERS = {'User-Agent': 'GillsQuant research@gillsquant.com'}
ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / 'universes'
TICKER_CIK_CACHE_FILE = CACHE_DIR / 'sec_ticker_cik.json'
TODAYS_FILING_SYMBOLS_FILE = CACHE_DIR / 'todays_filing_symbols.json'
CURRENT_EDGAR_PARQUET_FILE = ROOT_DIR / 'data' / 'reference' / 'current_edgar_data.parquet'

REFERENCE_DIR = ROOT_DIR / 'data' / 'reference'
TICKER_CIK_PARQUET_FILE = REFERENCE_DIR / 'sec_ticker_cik.parquet'
HISTORIC_DAILY_DIR = ROOT_DIR / 'data' / 'historic_daily'
EDGAR_FILINGS_ALL_FILE = HISTORIC_DAILY_DIR / 'edgar_filings_all.parquet'
MONTHS_DIR = ROOT_DIR / 'data' / 'months'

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

EDGAR_DERIVED_FIELDS = [
    'ebitda', 'netDebt', 'freeCashFlow',
    'grossMargin', 'operatingMargin', 'profitMargin',
    'roe', 'roa', 'currentRatio', 'quickRatio', 'debtToEquity'
]

ALL_EDGAR_METRIC_COLS = list(TAG_MAP.keys()) + EDGAR_DERIVED_FIELDS


def lookup_cik(symbol: str, ticker_cik_map: dict) -> str | None:
    """
    Resolves a Schwab-formatted symbol (e.g. 'AAPL', 'BRK/B', 'ABR/PRD') to a 10-digit SEC CIK.
    Tries exact match, slash-to-dash variants ('BRK-B', 'ABR-PD', 'ABR-PRD'), and parent issuer before '/PR'.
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_json = TICKER_CIK_CACHE_FILE.with_name(f"{TICKER_CIK_CACHE_FILE.name}.{os.getpid()}.tmp")
    with open(tmp_json, 'w') as f:
        json.dump(ticker_map, f)
    os.replace(tmp_json, TICKER_CIK_CACHE_FILE)

    try:
        TICKER_CIK_PARQUET_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_pq = TICKER_CIK_PARQUET_FILE.with_name(f"{TICKER_CIK_PARQUET_FILE.name}.{os.getpid()}.tmp")
        df_map = pl.DataFrame({
            'ticker': list(ticker_map.keys()),
            'cik': list(ticker_map.values()),
        }).sort('ticker')
        df_map.write_parquet(tmp_pq, compression='zstd', compression_level=3)
        os.replace(tmp_pq, TICKER_CIK_PARQUET_FILE)
    except Exception:
        pass


def get_ticker_cik_map(force_refresh: bool = False) -> dict:
    """
    Downloads and caches the official SEC Ticker -> CIK mapping JSON & Parquet files.
    Auto-refreshes if the cached map is older than 7 days or trivially truncated (<100 entries).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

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
        req = urllib.request.Request(url, headers=SEC_HEADERS)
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
        if TICKER_CIK_CACHE_FILE.exists():
            try:
                with open(TICKER_CIK_CACHE_FILE, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}


def fetch_sec_company_facts(cik: str, sleep_sec: float = 0.11) -> dict:
    """
    Fetches official SEC XBRL company facts for a given CIK directly in-memory.
    """
    if not cik:
        return {}
    cik_padded = str(cik).zfill(10)
    url = f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json'
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    try:
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except Exception:
        return {}


def _safe_float(val, default=np.nan):
    if val is None:
        return default
    try:
        res = float(val)
        return res if not np.isnan(res) else default
    except (ValueError, TypeError):
        return default


def _duration_days(start_str: str, end_str: str) -> int | None:
    if not start_str or not end_str:
        return None
    try:
        d0 = date.fromisoformat(start_str[:10])
        d1 = date.fromisoformat(end_str[:10])
        return (d1 - d0).days
    except Exception:
        return None


def _classify_period(start_str: str, end_str: str, form: str) -> str | None:
    """
    Classifies an XBRL fact duration to prevent mixing 6m/9m YTD cumulative numbers with 3m quarterly numbers:
    - 'INSTANT': Balance sheet item with no start date
    - 'Q': Standalone ~3-month quarter (65..115 days)
    - 'FY': Standalone ~12-month annual period (340..390 days)
    - None: Cumulative 6-month / 9-month YTD or irregular stub period (excluded from Q/FY flow series)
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
    """
    Parses SEC XBRL company facts as of target_day (filed <= target_day).
    Strictly rejects 6m/9m cumulative YTD entries in Q2/Q3 10-Qs when standalone quarterly/annual values exist.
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
    """
    Extracts the full ~18-year point-in-time filing history ('Q' 3-month quarters & 'FY' 12-month annuals)
    from a single SEC companyfacts payload, attaching balance-sheet instants and derived ratios to each filing.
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
    schema: dict[str, Any] = {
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
    }
    for col in ALL_EDGAR_METRIC_COLS:
        schema[f'fundamental.{col}'] = pl.Float64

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
    """
    Writes a self-contained data/months/YYYY-MM/edgar_filings.parquet containing:
      1. Every stock's trailing-4-quarters ('Q') + latest annual ('FY') active baseline prior to YYYY-MM-01
      2. All new filings submitted during YYYY-MM
    Makes each monthly folder 100% standalone for external hard-drive copy-paste.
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
    m_dir = target_root / f"{int(year):04d}-{int(month):02d}"
    m_dir.mkdir(parents=True, exist_ok=True)
    out_file = m_dir / 'edgar_filings.parquet'
    tmp_file = m_dir / f'edgar_filings.{os.getpid()}.tmp.parquet'
    slice_df.write_parquet(tmp_file, compression='zstd', compression_level=3)
    os.replace(tmp_file, out_file)
    return out_file


def update_ticker_cik_map(max_retries: int = 5) -> dict:
    """
    Fetches SEC ticker -> CIK map with up to max_retries retries and exponential backoff.
    Executed nightly at 03:15 AM.
    """
    for attempt in range(1, max_retries + 1):
        try:
            url = 'https://www.sec.gov/files/company_tickers.json'
            req = urllib.request.Request(url, headers=SEC_HEADERS)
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
    """
    Queries SEC's official EFTS JSON search index with pagination so peak earnings days (>100 filings)
    never drop filings. Returns None if response is not JSON (e.g. XML mock in unit tests).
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
        req = urllib.request.Request(url, headers=SEC_HEADERS)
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
    ciks: set[str] = set()
    for form_type in ('10-Q', '10-K'):
        url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type={form_type}&count=100&output=atom"
        req = urllib.request.Request(url, headers=SEC_HEADERS)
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
    """
    Detects universe symbols with new 10-Q / 10-K / 10-Q/A / 10-K/A filings via paginated SEC EFTS search
    (falling back to SEC Atom RSS feed). Supports date ranges for server-downtime catch-up.
    """
    if universe_symbols is None:
        try:
            u_df = pl.read_csv(CACHE_DIR / 'u00.csv')
            universe_symbols = u_df['name'].to_list()
        except Exception:
            universe_symbols = []

    ticker_cik_map = get_ticker_cik_map()
    today_str = datetime.now().strftime('%Y-%m-%d')
    s_dt = start_date or today_str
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


def rebuild_current_edgar_data_file(universe_symbols: list | None = None, max_retries: int = 5) -> Any:
    """
    Rebuilds data/current/current_edgar_data.parquet (and updates edgar_filings_all.parquet)
    by streaming SEC XBRL company facts in-memory.
    """
    if universe_symbols is None:
        try:
            u_df = pl.read_csv(CACHE_DIR / 'u00.csv')
            universe_symbols = u_df['name'].to_list()
        except Exception:
            universe_symbols = []

    print(f"[EDGAR Recovery] Attempting to rebuild missing {CURRENT_EDGAR_PARQUET_FILE}...", flush=True)
    ticker_cik_map = get_ticker_cik_map()
    target_day = time.strftime("%Y-%m-%d")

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
        CURRENT_EDGAR_PARQUET_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_cur = CURRENT_EDGAR_PARQUET_FILE.with_name(f"{CURRENT_EDGAR_PARQUET_FILE.name}.{os.getpid()}.tmp")
        df.write_parquet(tmp_cur, compression='zstd', compression_level=3)
        os.replace(tmp_cur, CURRENT_EDGAR_PARQUET_FILE)

    if hist_rows and CURRENT_EDGAR_PARQUET_FILE.resolve() == (ROOT_DIR / 'data' / 'reference' / 'current_edgar_data.parquet').resolve():
        hist_df = rows_to_edgar_df(hist_rows)
        EDGAR_FILINGS_ALL_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_all = EDGAR_FILINGS_ALL_FILE.with_name(f"{EDGAR_FILINGS_ALL_FILE.name}.{os.getpid()}.tmp")
        hist_df.write_parquet(tmp_all, compression='zstd', compression_level=3)
        os.replace(tmp_all, EDGAR_FILINGS_ALL_FILE)
        now_dt = datetime.now()
        sync_month_edgar_parquet(now_dt.year, now_dt.month, hist_df)

    return df


def update_current_edgar_data_file(
    symbols_to_update: list | None = None,
    universe_symbols: list | None = None,
    max_retries: int = 5,
) -> Any:
    """
    Incrementally updates both data/current/current_edgar_data.parquet and
    historic_daily/edgar_filings_all.parquet + current month's edgar_filings.parquet.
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
        return rebuild_current_edgar_data_file(universe_symbols, max_retries=max_retries)

    current_df = pl.read_parquet(CURRENT_EDGAR_PARQUET_FILE)
    ticker_cik_map = get_ticker_cik_map()
    target_day = time.strftime("%Y-%m-%d")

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

    CURRENT_EDGAR_PARQUET_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_cur = CURRENT_EDGAR_PARQUET_FILE.with_name(f"{CURRENT_EDGAR_PARQUET_FILE.name}.{os.getpid()}.tmp")
    current_df.write_parquet(tmp_cur, compression='zstd', compression_level=3)
    os.replace(tmp_cur, CURRENT_EDGAR_PARQUET_FILE)

    # Also upsert multi-year history & current month's self-contained edgar_filings.parquet when running on live path
    if new_hist_rows and CURRENT_EDGAR_PARQUET_FILE.resolve() == (ROOT_DIR / 'data' / 'reference' / 'current_edgar_data.parquet').resolve():
        delta_hist = rows_to_edgar_df(new_hist_rows)
        if EDGAR_FILINGS_ALL_FILE.exists():
            updated_syms = list(updates_dict.keys())
            base_hist = pl.read_parquet(EDGAR_FILINGS_ALL_FILE).filter(~pl.col('ident').is_in(updated_syms))
            combined_hist = pl.concat([base_hist, delta_hist], how='diagonal_relaxed').sort(['ident', 'filed_date', 'period_end'])
        else:
            combined_hist = delta_hist
        EDGAR_FILINGS_ALL_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_all = EDGAR_FILINGS_ALL_FILE.with_name(f"{EDGAR_FILINGS_ALL_FILE.name}.{os.getpid()}.tmp")
        combined_hist.write_parquet(tmp_all, compression='zstd', compression_level=3)
        os.replace(tmp_all, EDGAR_FILINGS_ALL_FILE)
        now_dt = datetime.now()
        sync_month_edgar_parquet(now_dt.year, now_dt.month, combined_hist)

    print(f"\tUpdated {CURRENT_EDGAR_PARQUET_FILE.name} (Total Symbols: {len(current_df)})", flush=True)
    return current_df


def read_current_edgar_data() -> Any:
    """Reads data/current/current_edgar_data.parquet locally in <5 milliseconds."""
    if not CURRENT_EDGAR_PARQUET_FILE.exists():
        return rebuild_current_edgar_data_file()
    try:
        return pl.read_parquet(CURRENT_EDGAR_PARQUET_FILE)
    except Exception as e:
        print(f"Warning: Failed reading {CURRENT_EDGAR_PARQUET_FILE.name}: {e}")
        return rebuild_current_edgar_data_file()
