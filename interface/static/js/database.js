let chartRendered = false;

/**
 * Switch the active Database Explorer tab and lazily render Plotly charts on first view.
 *
 * @param {string} tabId - Tab suffix identifier matching ``content-<tabId>`` and ``tab-<tabId>``.
 * @returns {void}
 *
 * [AI written]
 */
function switchTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
    document.querySelectorAll('.db-tab-btn').forEach(el => el.classList.remove('active-tab'));

    document.getElementById('content-' + tabId).style.display = 'block';
    document.getElementById('tab-' + tabId).classList.add('active-tab');

    if (tabId === 'daily-stats' && !chartRendered) {
        renderPlotlyChart();
    }
}

/**
 * Render the daily ticker-count and null/NaN-density Plotly charts from embedded JSON data.
 *
 * @returns {void}
 *
 * [AI written]
 */
function renderPlotlyChart() {
    const chartDiv = document.getElementById('plotly-chart');
    const changesChartDiv = document.getElementById('plotly-changes-chart');
    if (!chartDiv) return;

    const dataEl = document.getElementById('db-chart-data');
    let chartData = {};
    try {
        chartData = dataEl ? JSON.parse(dataEl.textContent) : {};
    } catch (e) {
        chartData = {};
    }

    const days = chartData.days || [];
    const closePrices = chartData.closePrices || [];
    const markTickers = chartData.markTickers || [];
    const nanPercents = chartData.nanPercents || [];
    const quoteNaNPercents = chartData.quoteNaNPercents || [];
    const extendedNaNPercents = chartData.extendedNaNPercents || [];
    const htbNaNPercents = chartData.htbNaNPercents || [];

    const style = getComputedStyle(document.documentElement);
    const cardValColor = style.getPropertyValue('--card-val-color').trim() || '#f8fafc';
    const cardSubColor = style.getPropertyValue('--card-sub-color').trim() || '#94a3b8';
    const cardBg = style.getPropertyValue('--card-bg').trim() || '#12243d';
    const cardDivider = 'rgba(142, 153, 169, 0.12)';
    const accentBlue = style.getPropertyValue('--accent-blue').trim() || '#2f5fa6';
    const accentGold = style.getPropertyValue('--accent-gold').trim() || '#c9a227';
    const accentEmerald = style.getPropertyValue('--accent-emerald').trim() || '#10b981';

    const hoverBoxStyle = {
        bgcolor: cardBg,
        bordercolor: accentGold,
        font: { family: 'IBM Plex Mono, monospace', size: 12, color: cardValColor }
    };

    const traceClose = {
        x: days,
        y: closePrices,
        name: 'Close Prices (1d)',
        type: 'scatter',
        mode: 'lines',
        fill: 'tozeroy',
        fillcolor: 'rgba(47, 95, 166, 0.06)',
        line: { color: accentBlue, width: 2 },
        hovertemplate: '<b>Date:</b> %{x}<br><b>Close Prices:</b> %{y:,.0f}<extra></extra>'
    };

    const traceMark = {
        x: days,
        y: markTickers,
        name: 'Quote Marks (5m)',
        type: 'scatter',
        mode: 'lines',
        line: { color: accentGold, width: 2 },
        hovertemplate: '<b>Date:</b> %{x}<br><b>Quote Marks:</b> %{y:,.0f}<extra></extra>'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {
            gridcolor: cardDivider,
            zeroline: false,
            showline: false,
            tickcolor: cardDivider,
            tickfont: { color: cardSubColor, family: 'IBM Plex Mono, monospace', size: 10 },
            type: 'date'
        },
        yaxis: {
            gridcolor: cardDivider,
            zeroline: false,
            showline: false,
            tickcolor: cardDivider,
            tickfont: { color: cardSubColor, family: 'IBM Plex Mono, monospace', size: 10 },
            title: {
                text: 'POPULATED TICKER COUNT',
                font: { color: cardValColor, size: 10, family: 'Archivo, sans-serif', weight: '700', letterSpacing: '0.08em' }
            }
        },
        margin: { t: 15, r: 15, b: 40, l: 55 },
        hovermode: 'closest',
        hoverlabel: hoverBoxStyle,
        legend: {
            font: { color: cardValColor, family: 'IBM Plex Mono, monospace', size: 11 },
            orientation: 'h',
            yanchor: 'bottom',
            y: 1.02,
            xanchor: 'right',
            x: 1
        }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot('plotly-chart', [traceClose, traceMark], layout, config);

    if (changesChartDiv) {
        const traceTotal = {
            x: days,
            y: nanPercents,
            name: 'Total Null/NaN %',
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(239, 68, 68, 0.05)',
            line: { color: '#ef4444', width: 2 },
            hovertemplate: '<b>Date:</b> %{x}<br><b>Total NaN:</b> %{y:.2f}%<extra></extra>'
        };

        const traceQuote = {
            x: days,
            y: quoteNaNPercents,
            name: 'Std Quotes NaN %',
            type: 'scatter',
            mode: 'lines',
            line: { color: accentEmerald, width: 1.75 },
            hovertemplate: '<b>Date:</b> %{x}<br><b>Std Quotes NaN:</b> %{y:.2f}%<extra></extra>'
        };

        const traceExtended = {
            x: days,
            y: extendedNaNPercents,
            name: 'Extended Hours NaN %',
            type: 'scatter',
            mode: 'lines',
            line: { color: accentGold, width: 1.75 },
            hovertemplate: '<b>Date:</b> %{x}<br><b>Extended Hours NaN:</b> %{y:.2f}%<extra></extra>'
        };

        const traceHtb = {
            x: days,
            y: htbNaNPercents,
            name: 'HTB Info NaN %',
            type: 'scatter',
            mode: 'lines',
            line: { color: accentBlue, width: 1.75 },
            hovertemplate: '<b>Date:</b> %{x}<br><b>HTB NaN:</b> %{y:.2f}%<extra></extra>'
        };

        const layoutNaN = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            xaxis: {
                gridcolor: cardDivider,
                zeroline: false,
                showline: false,
                tickcolor: cardDivider,
                tickfont: { color: cardSubColor, family: 'IBM Plex Mono, monospace', size: 10 },
                type: 'date'
            },
            yaxis: {
                gridcolor: cardDivider,
                zeroline: false,
                showline: false,
                tickcolor: cardDivider,
                tickfont: { color: cardSubColor, family: 'IBM Plex Mono, monospace', size: 10 },
                title: {
                    text: 'NULL / NAN DENSITY (%)',
                    font: { color: cardValColor, size: 10, family: 'Archivo, sans-serif', weight: '700', letterSpacing: '0.08em' }
                }
            },
            margin: { t: 15, r: 15, b: 40, l: 55 },
            hovermode: 'closest',
            hoverlabel: hoverBoxStyle,
            legend: {
                font: { color: cardValColor, family: 'IBM Plex Mono, monospace', size: 11 },
                orientation: 'h',
                yanchor: 'bottom',
                y: 1.02,
                xanchor: 'right',
                x: 1
            }
        };

        Plotly.newPlot('plotly-changes-chart', [traceTotal, traceQuote, traceExtended, traceHtb], layoutNaN, config);
    }

    chartRendered = true;
}

/**
 * Filter displayed ticker tags in the Database Explorer by case-insensitive substring match.
 *
 * @returns {void}
 *
 * [AI written]
 */
function filterTickers() {
    const query = document.getElementById('ticker-search').value.toUpperCase().trim();
    const tags = document.querySelectorAll('.quant-ticker-tag');
    let anyVisible = false;

    tags.forEach(tag => {
        const symbol = tag.getAttribute('data-symbol');
        if (symbol.includes(query)) {
            tag.style.display = 'block';
            anyVisible = true;
        } else {
            tag.style.display = 'none';
        }
    });

    const noResults = document.getElementById('ticker-no-results');
    noResults.style.display = anyVisible ? 'none' : 'block';
}

let currentModalSymbol = null;
let currentModalRange = '1Y';
let tickerRequestSeq = 0;

const MODAL_LOADING_HTML = `
    <div style="width: 36px; height: 36px; border: 3px solid var(--card-divider); border-top-color: var(--accent-blue); border-radius: 50%; animation: spin 1s linear infinite;"></div>
    <div style="color: var(--sub-color); font-family: var(--font-disp); font-size: 0.9rem;">Retrieving dataset metrics...</div>
`;

/**
 * Open the ticker detail modal and trigger loading the default ``1Y`` horizon.
 *
 * @param {string} symbol - Ticker symbol to inspect in the modal.
 * @returns {void}
 *
 * [AI written]
 */
function openTickerModal(symbol) {
    const modal = document.getElementById('ticker-modal');
    const loading = document.getElementById('modal-loading');
    const body = document.getElementById('modal-body');

    currentModalSymbol = symbol;
    currentModalRange = '1Y';
    document.getElementById('modal-ticker-symbol').innerText = symbol;
    document.getElementById('modal-ticker-name').innerText = 'Loading company metadata...';

    loading.innerHTML = MODAL_LOADING_HTML;
    loading.style.display = 'flex';
    body.style.display = 'none';
    modal.classList.add('active');

    loadTickerRange('1Y', true);
}

/**
 * Fetch ticker metadata and price history for the selected chart range and update the modal.
 *
 * @param {string} range - Time-horizon code (e.g., ``'1D'``, ``'5D'``, ``'1M'``, ``'1Y'``, ``'ALL'``).
 * @param {boolean} [isInitial=false] - Whether this is the initial modal load.
 * @returns {void}
 *
 * [AI written]
 */
function loadTickerRange(range, isInitial = false) {
    if (!currentModalSymbol) return;
    const targetSymbol = currentModalSymbol;
    const reqId = ++tickerRequestSeq;
    currentModalRange = range;

    document.querySelectorAll('.range-btn').forEach(btn => {
        btn.classList.toggle('active-range', btn.getAttribute('data-range') === range);
    });

    const loading = document.getElementById('modal-loading');
    const body = document.getElementById('modal-body');
    const chartEl = document.getElementById('ticker-history-chart');
    if (!isInitial && chartEl) {
        chartEl.style.opacity = '0.45';
    }

    fetch('/api/ticker/' + encodeURIComponent(targetSymbol) + '?range=' + encodeURIComponent(range))
        .then(res => {
            if (!res.ok) throw new Error('API failure (' + res.status + ')');
            return res.json();
        })
        .then(data => {
            if (reqId !== tickerRequestSeq || targetSymbol !== currentModalSymbol) return;

            loading.style.display = 'none';
            body.style.display = 'block';
            if (chartEl) chartEl.style.opacity = '1';

            const catBadge = data.asset_category === 'fund' ? 'FUND / ETF' : 'STOCK';
            document.getElementById('modal-ticker-name').innerText = (data.name || data.asset_type || '') + ' · ' + catBadge;
            document.getElementById('modal-data-source-badge').innerText = data.data_source || '1d Historic Daily';

            const grid = document.getElementById('modal-metrics-grid');
            if (Array.isArray(data.metrics)) {
                grid.innerHTML = data.metrics.map(m => {
                    const valStyle = m.accent ? 'color: var(--accent-blue);' : 'font-size: 0.92rem; line-height: 1.25;';
                    return `<div class="modal-stat-card">
                        <div class="modal-stat-label">${m.label}</div>
                        <div class="modal-stat-value" style="${valStyle}">${m.value}</div>
                    </div>`;
                }).join('');
            }

            renderDetailChart(data.chart_dates, data.chart_prices, targetSymbol, data.data_source);
        })
        .catch(err => {
            if (reqId !== tickerRequestSeq || targetSymbol !== currentModalSymbol) return;
            console.error(err);
            if (chartEl) chartEl.style.opacity = '1';
            if (isInitial) {
                document.getElementById('modal-ticker-name').innerText = 'Error loading ticker stats';
                loading.innerHTML = '<div style="color: #ef4444; font-weight: 600; text-align: center; margin-top: 1rem;">Failed to fetch ticker stats.</div>';
            } else if (chartEl) {
                if (typeof Plotly !== 'undefined' && Plotly.purge) {
                    Plotly.purge('ticker-history-chart');
                }
                chartEl.innerHTML = '<div style="color: #ef4444; font-weight: 600; text-align: center; padding-top: 5.5rem;">Failed to load ' + range + ' chart data.</div>';
            }
        });
}

/**
 * Render the ticker price history line chart inside the detail modal using Plotly.
 *
 * @param {string[]} dates - Ordered date or timestamp strings for the x-axis.
 * @param {number[]} prices - Price series values aligned with ``dates``.
 * @param {string} symbol - Ticker symbol used as the trace label.
 * @param {string} dataSource - Source descriptor controlling intraday vs. daily axis formatting.
 * @returns {void}
 *
 * [AI written]
 */
function renderDetailChart(dates, prices, symbol, dataSource) {
    const chartEl = document.getElementById('ticker-history-chart');
    if (typeof Plotly !== 'undefined' && Plotly.purge && chartEl) {
        Plotly.purge('ticker-history-chart');
    }
    if (!Array.isArray(dates) || dates.length === 0) {
        if (chartEl) {
            chartEl.innerHTML = '<div style="color: var(--sub-color); font-size: 0.9rem; text-align: center; padding-top: 5.5rem;">No price data available for this range.</div>';
        }
        return;
    }

    const style = getComputedStyle(document.documentElement);
    const cardValColor = style.getPropertyValue('--card-val-color').trim() || '#f8fafc';
    const cardDivider = style.getPropertyValue('--card-divider').trim() || '#334155';
    const accentBlue = style.getPropertyValue('--accent-blue').trim() || '#2f5fa6';
    const isIntraday = (dataSource || '').includes('5m');

    const trace = {
        x: dates,
        y: prices,
        name: symbol,
        type: 'scatter',
        mode: dates.length <= 5 ? 'lines+markers' : 'lines',
        line: { color: accentBlue, width: 2 },
        hovertemplate: (isIntraday ? '<b>Time:</b> %{x}' : '<b>Date:</b> %{x}') + '<br><b>Price:</b> $%{y:.2f}<extra></extra>'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {
            gridcolor: cardDivider,
            tickcolor: cardDivider,
            tickfont: { color: cardValColor, family: 'IBM Plex Mono, monospace', size: 10 },
            type: isIntraday ? 'category' : 'date',
            nticks: isIntraday ? 8 : undefined
        },
        yaxis: {
            gridcolor: cardDivider,
            tickcolor: cardDivider,
            tickfont: { color: cardValColor, family: 'IBM Plex Mono, monospace', size: 10 },
            title: { text: 'Price ($)', font: { color: cardValColor, size: 12, family: 'Archivo, sans-serif' } }
        },
        margin: { t: 10, r: 10, b: 35, l: 45 },
        hovermode: 'closest'
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot('ticker-history-chart', [trace], layout, config);
}

/**
 * Close the ticker detail modal when forced or when clicking the modal backdrop.
 *
 * @param {Event} event - Click event originating from the modal container or button.
 * @param {boolean} [force=false] - Force closing regardless of click target.
 * @returns {void}
 *
 * [AI written]
 */
function closeTickerModal(event, force = false) {
    if (force || event.target.id === 'ticker-modal') {
        document.getElementById('ticker-modal').classList.remove('active');
    }
}
