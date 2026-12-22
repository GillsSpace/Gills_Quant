import React, { useState, useEffect, useCallback } from 'react';
import {
  Activity,
  CheckCircle2,
  Clock,
  ExternalLink,
  Key,
  Palette,
  Radio,
  RefreshCw,
  Search,
  ShieldCheck,
} from 'lucide-react';
import { THEME_ORDER, THEME_PRESETS, applyTheme, getSavedThemeKey } from './themes';

const QUICK_TICKERS = ['SPY', 'QQQ', 'AAPL', 'NVDA', 'MSFT'];

const CRON_LABELS = {
  daily_status_reset: 'Daily Reset',
  sec_edgar_pipeline: 'SEC EDGAR',
  daily_fundamentals: 'Fundamentals',
  universe_regeneration: 'Universe Regen',
  nightly_compaction: 'Compaction',
  daily_notification: 'Daily Notify',
};

function formatRefreshTime(sec) {
  if (!sec || sec <= 0) return 'Expired';
  const d = Math.floor(sec / (3600 * 24));
  const h = Math.floor((sec % (3600 * 24)) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (d > 0) return `${d}d ${h}h remaining`;
  if (h > 0) return `${h}h ${m}m remaining`;
  return `${m}m remaining`;
}

function getProgressPercent(sec) {
  if (!sec || sec <= 0) return 0;
  return Math.min(100, Math.max(0, (sec / (7 * 86400)) * 100));
}

function fmtPrice(val) {
  if (val === null || val === undefined) return '—';
  return `$${Number(val).toFixed(2)}`;
}

function fmtCompact(val, prefix = '') {
  if (val === null || val === undefined) return '—';
  const num = Number(val);
  const sign = num < 0 ? '-' : '';
  const abs = Math.abs(num);
  if (abs >= 1e12) return `${sign}${prefix}${(abs / 1e12).toFixed(2)}T`;
  if (abs >= 1e9) return `${sign}${prefix}${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}${prefix}${(abs / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${sign}${prefix}${(abs / 1e3).toFixed(1)}K`;
  return `${sign}${prefix}${abs.toFixed(2)}`;
}

function fmtPct(val, showPlus = false) {
  if (val === null || val === undefined) return '—';
  const num = Number(val);
  const plus = showPlus && num > 0 ? '+' : '';
  return `${plus}${num.toFixed(2)}%`;
}

function fmtDisk(mb) {
  if (!mb && mb !== 0) return '—';
  const num = Number(mb);
  if (num >= 1024) return `${(num / 1024).toFixed(2)} GB`;
  return `${num.toFixed(1)} MB`;
}

function healthDotClass(health) {
  if (health === 'Healthy') return 'healthy';
  if (health === 'Out of Date') return 'out-of-date';
  return 'danger';
}

function cronValClass(val) {
  const s = String(val || '').toLowerCase();
  if (s.includes('complete')) return 'green';
  if (s.includes('fail') || s.includes('error')) return 'danger';
  if (s.includes('run')) return 'gold';
  return '';
}

export default function App() {
  const [activeTab, setActiveTab] = useState('auth');
  const [themeKey, setThemeKey] = useState(() => getSavedThemeKey());
  const [themeToast, setThemeToast] = useState(null);

  // Auth state (preserves existing Schwab OAuth flow)
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [updating, setUpdating] = useState(false);
  const [authUrl, setAuthUrl] = useState(null);
  const [redirectUrlInput, setRedirectUrlInput] = useState('');
  const [logs, setLogs] = useState([]);

  // Health state
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [healthError, setHealthError] = useState(null);
  const [pingResult, setPingResult] = useState(null);
  const [pingLoading, setPingLoading] = useState(false);

  // Quote state
  const [tickerInput, setTickerInput] = useState('');
  const [quote, setQuote] = useState(null);
  const [quoteLoading, setQuoteLoading] = useState(false);
  const [quoteError, setQuoteError] = useState(null);

  const addLog = useCallback((text, type = 'info') => {
    const time = new Date().toLocaleTimeString();
    setLogs((prev) => [{ time, text, type }, ...prev].slice(0, 40));
  }, []);

  const fetchStatus = useCallback(async () => {
    try {
      setLoading(true);
      const res = await fetch('/api/status');
      const data = await res.json();
      setStatus(data);
      if (data.refresh_token_valid) {
        addLog('Refresh token active & valid', 'success');
      } else {
        addLog('Refresh token expired. OAuth re-authentication required.', 'error');
      }
    } catch (err) {
      addLog(`Failed to connect to gill-01: ${err.message}`, 'error');
    } finally {
      setLoading(false);
    }
  }, [addLog]);

  const fetchAuthUrl = useCallback(async () => {
    try {
      const res = await fetch('/api/auth-url');
      const data = await res.json();
      setAuthUrl(data.auth_url);
    } catch (err) {
      addLog(`Failed to retrieve Schwab Auth URL: ${err.message}`, 'error');
    }
  }, [addLog]);

  const fetchHealth = useCallback(async () => {
    try {
      setHealthLoading(true);
      setHealthError(null);
      const res = await fetch('/api/system-health');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setHealth(data);
    } catch (err) {
      setHealthError(`Failed to load system health: ${err.message}`);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const handlePing = async () => {
    try {
      setPingLoading(true);
      const res = await fetch('/api/ping');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setPingResult(await res.json());
    } catch (err) {
      setPingResult({ error: err.message });
    } finally {
      setPingLoading(false);
    }
  };

  const fetchQuote = useCallback(async (symbolRaw) => {
    const sym = String(symbolRaw || '').trim().toUpperCase();
    if (!sym) return;
    try {
      setQuoteLoading(true);
      setQuoteError(null);
      const res = await fetch(`/api/quote/${encodeURIComponent(sym)}`);
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Symbol '${sym}' not found`);
      }
      const data = await res.json();
      setQuote(data);
      setTickerInput(sym);
    } catch (err) {
      setQuote(null);
      setQuoteError(err.message);
    } finally {
      setQuoteLoading(false);
    }
  }, []);

  useEffect(() => {
    applyTheme(themeKey);
  }, [themeKey]);

  useEffect(() => {
    fetchStatus();
    fetchAuthUrl();
  }, [fetchStatus, fetchAuthUrl]);

  useEffect(() => {
    if (activeTab === 'health' && !health && !healthLoading) {
      fetchHealth();
    }
  }, [activeTab, health, healthLoading, fetchHealth]);

  const handleCycleTheme = () => {
    const idx = THEME_ORDER.indexOf(themeKey);
    const nextKey = THEME_ORDER[(idx + 1) % THEME_ORDER.length];
    setThemeKey(nextKey);
    setThemeToast(THEME_PRESETS[nextKey].name);
    window.clearTimeout(window.__gqToastTimer);
    window.__gqToastTimer = window.setTimeout(() => setThemeToast(null), 1500);
  };

  const handleCompleteAuth = async () => {
    if (!redirectUrlInput.trim()) return;
    setUpdating(true);
    addLog('Completing Schwab OAuth authentication & token sync...', 'info');
    try {
      const res = await fetch('/api/update-tokens', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ redirect_url: redirectUrlInput.trim() }),
      });
      const data = await res.json();

      if (data.upload_result && data.upload_result.success) {
        addLog('OAuth successful! Tokens synced to gill-01 server.', 'success');
      } else {
        addLog(`Tokens updated. Sync status: ${JSON.stringify(data.upload_result)}`, 'info');
      }

      if (data.token_status) {
        setStatus(data.token_status);
      }
      setRedirectUrlInput('');
    } catch (err) {
      addLog(`OAuth sync failed: ${err.message}`, 'error');
    } finally {
      setUpdating(false);
    }
  };

  const isTokenValid = status?.refresh_token_valid;
  const isServerOnline = status !== null;
  const isFund = quote && (quote.meta?.type === 'fund' || quote.etf?.aum !== null && quote.etf?.aum !== undefined);

  return (
    <>
      <header className="app-header">
        <div className="app-header-inner">
          <div className="brand-group">
            <div className="brand-text">
              <h1>Gills Quant</h1>
              <p>@ Gill-01 · Mobile</p>
            </div>
          </div>

          <div className="header-controls">
            <div className="status-badge">
              <span className={`status-dot ${isServerOnline ? (isTokenValid ? 'active' : 'warning') : 'danger'}`} />
              <span>{isServerOnline ? (isTokenValid ? 'Online' : 'Re-Auth') : 'Offline'}</span>
            </div>
            <button
              type="button"
              className="theme-btn"
              onClick={handleCycleTheme}
              title={`Theme: ${THEME_PRESETS[themeKey]?.name || themeKey}`}
              aria-label="Cycle theme preset"
            >
              <Palette size={14} />
            </button>
          </div>
        </div>
        <div className="header-accent-stripe" />
      </header>

      {themeToast && <div className="theme-toast">Theme: {themeToast}</div>}

      <main className="main-content">
        {/* ================= TAB 1: AUTH ================= */}
        {activeTab === 'auth' && (
          <>
            <section className="quant-box border-gold">
              <div className="quant-head">
                <div className="quant-title">
                  <ShieldCheck size={14} color="var(--accent-gold)" />
                  Refresh Token Status
                </div>
                <div className="quant-head-right">
                  <span className="quant-tag">Schwab OAuth</span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={fetchStatus}
                    disabled={loading}
                    title="Refresh Status"
                  >
                    <RefreshCw size={14} className={loading ? 'spin-icon' : ''} />
                  </button>
                </div>
              </div>

              <div className="quant-body">
                <div className="metric-highlight">
                  <div className="metric-label">7-Day Schwab Refresh Token</div>
                  <div className={`metric-main-val ${isTokenValid ? (status?.refresh_token_expires_in > 86400 ? 'green' : 'gold') : 'danger'}`}>
                    {isTokenValid ? formatRefreshTime(status?.refresh_token_expires_in) : 'Expired'}
                  </div>
                  <div className="progress-bar-bg">
                    <div
                      className={`progress-bar-fill ${isTokenValid ? (status?.refresh_token_expires_in > 86400 ? 'active' : 'warning') : 'danger'}`}
                      style={{ width: `${getProgressPercent(status?.refresh_token_expires_in)}%` }}
                    />
                  </div>
                </div>

                {status?.refresh_token_issued && (
                  <div className="metric-sub-text">
                    Issued: {new Date(status.refresh_token_issued).toLocaleString()}
                  </div>
                )}
              </div>
            </section>

            <section className="quant-box border-blue">
              <div className="quant-head">
                <div className="quant-title">
                  <Key size={14} color="var(--accent-blue)" />
                  Re-Authentication
                </div>
                <span className="quant-tag">7-Day Renewal</span>
              </div>
              <div className="quant-sub">
                Open Schwab's login portal, authorize access, then paste the redirected callback URL below.
              </div>
              <div className="quant-body">
                {authUrl && (
                  <a
                    href={authUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="btn btn-secondary"
                  >
                    <ExternalLink size={14} /> Open Schwab Login Portal
                  </a>
                )}

                <div>
                  <div className="metric-label" style={{ marginBottom: '6px' }}>Redirected Callback URL</div>
                  <input
                    type="text"
                    className="input-field"
                    placeholder="https://127.0.0.1/?code=..."
                    value={redirectUrlInput}
                    onChange={(e) => setRedirectUrlInput(e.target.value)}
                  />
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={handleCompleteAuth}
                  disabled={updating || !redirectUrlInput.trim()}
                >
                  {updating ? <div className="spinner" /> : <CheckCircle2 size={14} />}
                  {updating ? 'Authenticating & Syncing...' : 'Complete Re-Auth & Sync'}
                </button>
              </div>
            </section>

            <section className="quant-box border-neutral">
              <div className="quant-head">
                <div className="quant-title">
                  <Clock size={14} color="var(--card-sub-color)" />
                  Activity Log
                </div>
                <span className="quant-tag">OAuth Log</span>
              </div>
              <div className="quant-body">
                <div className="log-box">
                  {logs.length === 0 ? (
                    <div className="log-item" style={{ fontStyle: 'italic' }}>System ready. Status checked.</div>
                  ) : (
                    logs.map((item, idx) => (
                      <div key={idx} className={`log-item ${item.type}`}>
                        <span style={{ opacity: 0.65 }}>[{item.time}]</span> {item.text}
                      </div>
                    ))
                  )}
                </div>
              </div>
            </section>
          </>
        )}

        {/* ================= TAB 2: HEALTH ================= */}
        {activeTab === 'health' && (
          <>
            {healthError && <div className="error-callout">{healthError}</div>}

            <section className="quant-box border-emerald">
              <div className="quant-head">
                <div className="quant-title">
                  <Activity size={14} color="var(--accent-emerald)" />
                  Lakehouse &amp; Ingestion
                </div>
                <div className="quant-head-right">
                  <span className="quant-tag">Parquet Store</span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={fetchHealth}
                    disabled={healthLoading}
                    title="Refresh Health"
                  >
                    <RefreshCw size={14} className={healthLoading ? 'spin-icon' : ''} />
                  </button>
                </div>
              </div>
              <div className="quant-body">
                <div className="metric-highlight">
                  <div className="status-row">
                    <span className={`status-dot ${healthDotClass(health?.health)}`} />
                    <div className="metric-main-val">
                      {health ? health.health : (healthLoading ? 'Loading...' : '—')}
                    </div>
                  </div>
                  <div className="metric-sub-text">
                    Last 5m Pull: {health?.last_qvar_pull_time || '—'}
                    {health?.minutes_ago !== null && health?.minutes_ago !== undefined
                      ? ` (${health.minutes_ago}m ago)`
                      : ''}
                  </div>
                </div>

                {health && (
                  <div className="quant-data-list">
                    <div className="quant-data-row">
                      <span className="quant-data-label">Universe u00 Active</span>
                      <span className="quant-data-val">{health.u00_symbols_count?.toLocaleString()}</span>
                    </div>
                    {health.u00_asset_breakdown?.stocks !== undefined && (
                      <div className="quant-data-row">
                        <span className="quant-data-label">Asset Breakdown</span>
                        <span className="quant-data-val">
                          {health.u00_asset_breakdown.stocks?.toLocaleString()} Stocks / {health.u00_asset_breakdown.funds?.toLocaleString()} Funds
                        </span>
                      </div>
                    )}
                    <div className="quant-data-row">
                      <span className="quant-data-label">Recorded 5m Days</span>
                      <span className="quant-data-val">{health.lakehouse_active_days_count} Days</span>
                    </div>
                    <div className="quant-data-row">
                      <span className="quant-data-label">Disk Utilization</span>
                      <span className="quant-data-val">{fmtDisk(health.lakehouse_disk_size_mb)}</span>
                    </div>
                    <div className="quant-data-row">
                      <span className="quant-data-label">EDGAR Filings Today</span>
                      <span className="quant-data-val">{health.edgar_filings_symbols_today ?? 0}</span>
                    </div>
                  </div>
                )}
              </div>
            </section>

            <section className="quant-box border-blue">
              <div className="quant-head">
                <div className="quant-title">Daily Cron Pipeline</div>
                <span className="quant-tag">Scheduler</span>
              </div>
              <div className="quant-body">
                <div className="quant-data-list" style={{ borderTop: 'none', paddingTop: 0 }}>
                  {health?.cron_status && Object.entries(health.cron_status).length > 0 ? (
                    Object.entries(health.cron_status).map(([key, val]) => (
                      <div className="quant-data-row" key={key}>
                        <span className="quant-data-label">{CRON_LABELS[key] || key}</span>
                        <span className={`quant-data-val ${cronValClass(val)}`}>{val}</span>
                      </div>
                    ))
                  ) : (
                    <div className="metric-sub-text">No pipeline status available.</div>
                  )}
                </div>
              </div>
            </section>

            <section className="quant-box border-gold">
              <div className="quant-head">
                <div className="quant-title">
                  <Radio size={14} color="var(--accent-gold)" />
                  API Diagnostics
                </div>
                <span className="quant-tag">Latency</span>
              </div>
              <div className="quant-body">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handlePing}
                  disabled={pingLoading}
                >
                  {pingLoading ? <div className="spinner" /> : <Radio size={14} />}
                  {pingLoading ? 'Pinging APIs...' : 'Ping APIs'}
                </button>

                {pingResult && !pingResult.error && (
                  <div className="quant-data-list">
                    {['schwab', 'alpaca', 'edgar'].map((svc) => {
                      const info = pingResult[svc];
                      if (!info) return null;
                      const ok = info.status === 'ok';
                      return (
                        <div className="quant-data-row" key={svc}>
                          <span className="quant-data-label" style={{ textTransform: 'uppercase' }}>{svc}</span>
                          <span className={`quant-data-val ${ok ? 'green' : 'danger'}`}>
                            {info.message || (ok ? 'OK' : 'Error')}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
                {pingResult?.error && <div className="error-callout">Ping failed: {pingResult.error}</div>}
              </div>
            </section>

            <section className="quant-box border-neutral">
              <div className="quant-head">
                <div className="quant-title">Recent Server Events</div>
                <span className="quant-tag">Server Logs</span>
              </div>
              <div className="quant-body">
                <div className="log-box">
                  {health?.recent_events?.length > 0 ? (
                    health.recent_events.map((ev, idx) => (
                      <div key={idx} className={`log-item ${ev.level}`}>
                        <span className="log-src">{ev.source}</span>
                        {ev.text}
                      </div>
                    ))
                  ) : (
                    <div className="log-item" style={{ fontStyle: 'italic' }}>No recent events loaded.</div>
                  )}
                </div>
              </div>
            </section>
          </>
        )}

        {/* ================= TAB 3: QUOTE ================= */}
        {activeTab === 'quote' && (
          <>
            <section className="quant-box border-blue">
              <div className="quant-head">
                <div className="quant-title">
                  <Search size={14} color="var(--accent-blue)" />
                  Ticker Lookup
                </div>
                <span className="quant-tag">Latest 5m</span>
              </div>
              <div className="quant-body">
                <form
                  className="search-row"
                  onSubmit={(e) => {
                    e.preventDefault();
                    fetchQuote(tickerInput);
                  }}
                >
                  <input
                    type="text"
                    className="input-field"
                    placeholder="AAPL, NVDA, SPY..."
                    autoCapitalize="characters"
                    autoCorrect="off"
                    value={tickerInput}
                    onChange={(e) => setTickerInput(e.target.value.toUpperCase())}
                  />
                  <button type="submit" className="btn btn-primary" disabled={quoteLoading || !tickerInput.trim()}>
                    {quoteLoading ? <div className="spinner" /> : 'Load'}
                  </button>
                </form>

                <div className="chip-row">
                  {QUICK_TICKERS.map((sym) => (
                    <button
                      key={sym}
                      type="button"
                      className={`chip-btn ${quote?.symbol === sym ? 'active' : ''}`}
                      onClick={() => fetchQuote(sym)}
                    >
                      {sym}
                    </button>
                  ))}
                </div>
              </div>
            </section>

            {quoteError && <div className="error-callout">{quoteError}</div>}

            {quote && (
              <>
                <section className={`quant-box ${isFund ? 'border-gold' : 'border-emerald'}`}>
                  <div className="quant-head">
                    <div className="quant-title">{quote.symbol}</div>
                    <span className="quant-tag">
                      {[quote.meta?.exchange, quote.meta?.subtype || quote.meta?.type].filter(Boolean).join(' · ') || 'QUOTE'}
                    </span>
                  </div>
                  {quote.description && <div className="quant-sub">{quote.description}</div>}
                  <div className="quant-body">
                    <div className="metric-highlight">
                      <div className="quote-price-row">
                        <span className="metric-main-val">{fmtPrice(quote.price?.mark ?? quote.price?.last)}</span>
                        {quote.price?.net_pct !== null && quote.price?.net_pct !== undefined && (
                          <span className={`quote-delta ${quote.price.net_pct >= 0 ? 'green' : 'danger'}`}>
                            {quote.price.net_change >= 0 ? '+' : ''}{Number(quote.price.net_change || 0).toFixed(2)} ({fmtPct(quote.price.net_pct, true)})
                          </span>
                        )}
                      </div>
                      <div className="metric-sub-text">
                        Snapshot: {quote.ts ? quote.ts.replace('T', ' ').slice(0, 16) : '—'}
                        {quote.price?.security_status ? ` · ${quote.price.security_status}` : ''}
                      </div>
                    </div>

                    <div className="quant-data-list">
                      <div className="quant-data-row">
                        <span className="quant-data-label">Bid / Ask</span>
                        <span className="quant-data-val">
                          {fmtPrice(quote.price?.bid)} / {fmtPrice(quote.price?.ask)}
                        </span>
                      </div>
                      <div className="quant-data-row">
                        <span className="quant-data-label">Open / High / Low</span>
                        <span className="quant-data-val">
                          {fmtPrice(quote.price?.open)} · {fmtPrice(quote.price?.high)} · {fmtPrice(quote.price?.low)}
                        </span>
                      </div>
                      {quote.price?.extended_mark !== null && quote.price?.extended_mark !== undefined && (
                        <div className="quant-data-row">
                          <span className="quant-data-label">Extended Mark</span>
                          <span className="quant-data-val gold">{fmtPrice(quote.price.extended_mark)}</span>
                        </div>
                      )}
                      <div className="quant-data-row">
                        <span className="quant-data-label">Day Volume</span>
                        <span className="quant-data-val">{fmtCompact(quote.price?.volume)}</span>
                      </div>
                    </div>
                  </div>
                </section>

                <section className="quant-box border-gold">
                  <div className="quant-head">
                    <div className="quant-title">{isFund ? 'ETF / Fund Profile' : 'Fundamentals & Outlook'}</div>
                    <span className="quant-tag">{isFund ? 'Fund Data' : 'TV + Schwab'}</span>
                  </div>
                  <div className="quant-body">
                    <div className="quant-data-list" style={{ borderTop: 'none', paddingTop: 0 }}>
                      {isFund ? (
                        <>
                          <div className="quant-data-row">
                            <span className="quant-data-label">AUM</span>
                            <span className="quant-data-val">{fmtCompact(quote.etf?.aum, '$')}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">NAV</span>
                            <span className="quant-data-val">{fmtPrice(quote.etf?.nav)}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Premium / Discount</span>
                            <span className="quant-data-val">{fmtPct(quote.etf?.nav_discount_premium, true)}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Expense Ratio</span>
                            <span className="quant-data-val">{fmtPct(quote.etf?.expense_ratio)}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">1M Fund Flows</span>
                            <span className={`quant-data-val ${(quote.etf?.fund_flows_1m ?? 0) >= 0 ? 'green' : 'danger'}`}>
                              {fmtCompact(quote.etf?.fund_flows_1m, '$')}
                            </span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Issuer</span>
                            <span className="quant-data-val">{quote.meta?.brand || '—'}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">30d Avg Volume</span>
                            <span className="quant-data-val">{fmtCompact(quote.fundamentals?.avg_vol_30d)}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Country</span>
                            <span className="quant-data-val">{quote.meta?.country || '—'}</span>
                          </div>
                        </>
                      ) : (
                        <>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Market Cap</span>
                            <span className="quant-data-val">{fmtCompact(quote.fundamentals?.market_cap, '$')}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Free Float</span>
                            <span className="quant-data-val">
                              {fmtPct(quote.fundamentals?.float_pct)}
                              {quote.fundamentals?.float_shares ? ` (${fmtCompact(quote.fundamentals.float_shares)})` : ''}
                            </span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">P/E (TTM / Fwd)</span>
                            <span className="quant-data-val">
                              {quote.fundamentals?.pe_ratio !== null && quote.fundamentals?.pe_ratio !== undefined ? Number(quote.fundamentals.pe_ratio).toFixed(1) : '—'}
                              {' / '}
                              {quote.fundamentals?.pe_fwd !== null && quote.fundamentals?.pe_fwd !== undefined ? Number(quote.fundamentals.pe_fwd).toFixed(1) : '—'}
                            </span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">EV / EBITDA Fwd</span>
                            <span className="quant-data-val">
                              {quote.fundamentals?.ev_ebitda_fwd !== null && quote.fundamentals?.ev_ebitda_fwd !== undefined ? Number(quote.fundamentals.ev_ebitda_fwd).toFixed(1) : '—'}
                            </span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">1Y Price Target</span>
                            <span className="quant-data-val">
                              {fmtPrice(quote.fundamentals?.price_target_1y)}
                              {quote.fundamentals?.price_target_delta !== null && quote.fundamentals?.price_target_delta !== undefined
                                ? ` (${fmtPct(quote.fundamentals.price_target_delta, true)})`
                                : ''}
                            </span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Next Earnings</span>
                            <span className="quant-data-val gold">{quote.fundamentals?.next_earnings || '—'}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Div Yield</span>
                            <span className="quant-data-val">{fmtPct(quote.fundamentals?.div_yield)}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Sector</span>
                            <span className="quant-data-val">{quote.meta?.sector || '—'}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Industry</span>
                            <span className="quant-data-val">{quote.meta?.industry || '—'}</span>
                          </div>
                          <div className="quant-data-row">
                            <span className="quant-data-label">Country</span>
                            <span className="quant-data-val">{quote.meta?.country || '—'}</span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </section>
              </>
            )}
          </>
        )}
      </main>

      <nav className="bottom-nav" aria-label="Primary navigation">
        <button
          type="button"
          className={`nav-tab ${activeTab === 'auth' ? 'active' : ''}`}
          onClick={() => setActiveTab('auth')}
        >
          <Key size={16} />
          <span>Auth</span>
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'health' ? 'active' : ''}`}
          onClick={() => setActiveTab('health')}
        >
          <Activity size={16} />
          <span>Health</span>
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'quote' ? 'active' : ''}`}
          onClick={() => setActiveTab('quote')}
        >
          <Search size={16} />
          <span>Quote</span>
        </button>
      </nav>
    </>
  );
}
