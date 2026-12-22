const presets = {
    midnight: {
        name: "Midnight Quant (Dark Navy)",
        vars: {
            '--page-bg': '#0a1628',
            '--card-bg': '#12243d',
            '--card-border': '#1e293b',
            '--heading-color': '#f8fafc',
            '--sub-color': '#94a3b8',
            '--card-title-color': '#f8fafc',
            '--card-sub-color': '#94a3b8',
            '--card-val-color': '#f8fafc',
            '--card-label-color': '#cbd5e1',
            '--card-divider': 'rgba(255, 255, 255, 0.08)',
            '--accent-blue': '#2f5fa6',
            '--accent-gold': '#c9a227',
            '--accent-emerald': '#10b981'
        }
    },
    obsidian: {
        name: "Obsidian Gold (Dark Slate)",
        vars: {
            '--page-bg': '#0f172a',
            '--card-bg': '#1e293b',
            '--card-border': '#334155',
            '--heading-color': '#ffffff',
            '--sub-color': '#94a3b8',
            '--card-title-color': '#f8fafc',
            '--card-sub-color': '#94a3b8',
            '--card-val-color': '#ffffff',
            '--card-label-color': '#94a3b8',
            '--card-divider': 'rgba(255, 255, 255, 0.08)',
            '--accent-blue': '#c9a227',
            '--accent-gold': '#f59e0b',
            '--accent-emerald': '#10b981'
        }
    },
    paper: {
        name: "Crisp Paper (Warm Light)",
        vars: {
            '--page-bg': '#ffffff',
            '--card-bg': '#FCFCFA',
            '--card-border': '#e2e8f0',
            '--heading-color': '#0a1628',
            '--sub-color': '#475569',
            '--card-title-color': '#0a1628',
            '--card-sub-color': '#64748b',
            '--card-val-color': '#0a1628',
            '--card-label-color': '#475569',
            '--card-divider': '#e2e8f0',
            '--accent-blue': '#2f5fa6',
            '--accent-gold': '#b45309',
            '--accent-emerald': '#059669'
        }
    },
    solarized: {
        name: "Solarized Sand (Warm Light)",
        vars: {
            '--page-bg': '#fdf6e3',
            '--card-bg': '#fffbf0',
            '--card-border': '#eee8d5',
            '--heading-color': '#073642',
            '--sub-color': '#586e75',
            '--card-title-color': '#073642',
            '--card-sub-color': '#657b83',
            '--card-val-color': '#073642',
            '--card-label-color': '#586e75',
            '--card-divider': '#eee8d5',
            '--accent-blue': '#268bd2',
            '--accent-gold': '#b58900',
            '--accent-emerald': '#2aa198'
        }
    },
    emerald: {
        name: "Cyber Emerald (Dark Teal)",
        vars: {
            '--page-bg': '#05131a',
            '--card-bg': '#0a222d',
            '--card-border': '#133848',
            '--heading-color': '#ecfdf5',
            '--sub-color': '#6ee7b7',
            '--card-title-color': '#ecfdf5',
            '--card-sub-color': '#94a3b8',
            '--card-val-color': '#34d399',
            '--card-label-color': '#94a3b8',
            '--card-divider': 'rgba(255, 255, 255, 0.08)',
            '--accent-blue': '#10b981',
            '--accent-gold': '#f59e0b',
            '--accent-emerald': '#34d399'
        }
    },
    nordic: {
        name: "Nordic Frost (Dark Slate Blue)",
        vars: {
            '--page-bg': '#1a202c',
            '--card-bg': '#2d3748',
            '--card-border': '#4a5568',
            '--heading-color': '#f7fafc',
            '--sub-color': '#a0aec0',
            '--card-title-color': '#f7fafc',
            '--card-sub-color': '#cbd5e0',
            '--card-val-color': '#f7fafc',
            '--card-label-color': '#cbd5e0',
            '--card-divider': 'rgba(255, 255, 255, 0.08)',
            '--accent-blue': '#38bdf8',
            '--accent-gold': '#f6ad55',
            '--accent-emerald': '#68d391'
        }
    }
};

/**
 * Apply a named color theme preset, persist it to ``localStorage``, and highlight its card.
 *
 * @param {string} key - Theme preset key defined in ``presets``.
 * @returns {void}
 *
 * [AI written]
 */
function selectTheme(key) {
    const theme = presets[key];
    if (!theme) return;

    for (const [vKey, vVal] of Object.entries(theme.vars)) {
        document.documentElement.style.setProperty(vKey, vVal);
    }

    localStorage.setItem('gills_quant_active_theme_key', key);
    localStorage.setItem('gills_quant_theme_vars', JSON.stringify(theme.vars));

    document.querySelectorAll('.theme-select-card').forEach(el => el.classList.remove('active-theme'));
    const activeCard = document.getElementById('theme-card-' + key);
    if (activeCard) activeCard.classList.add('active-theme');
}

document.addEventListener('DOMContentLoaded', function() {
    const activeKey = localStorage.getItem('gills_quant_active_theme_key') || 'midnight';
    selectTheme(activeKey);
});

/**
 * Request the Schwab OAuth2 login URL from the backend and open it in a new browser tab.
 *
 * @returns {Promise<void>} Resolves once the authorization URL request completes.
 *
 * [AI written]
 */
async function openSchwabAuth() {
    const msg = document.getElementById('tok-action-msg');
    msg.style.color = 'var(--sub-color)';
    msg.innerText = 'Fetching Schwab authorization URL...';
    try {
        const res = await fetch('/api/token/auth-url');
        const data = await res.json();
        if (data.auth_url) {
            window.open(data.auth_url, '_blank', 'noopener');
            msg.style.color = 'var(--accent-gold)';
            msg.innerText = 'Opened Schwab login in a new tab. After approving, copy the https://127.0.0.1/?code=... URL and paste it above.';
        } else {
            msg.style.color = '#ef4444';
            msg.innerText = 'Failed to generate auth URL: ' + (data.message || 'Unknown error');
        }
    } catch (err) {
        msg.style.color = '#ef4444';
        msg.innerText = 'Error: ' + err;
    }
}

/**
 * Submit a Schwab token refresh request using either a pasted redirect URL or existing refresh token.
 *
 * @param {boolean} requireRedirect - When ``true``, require and send the pasted OAuth redirect URL.
 * @returns {Promise<void>} Resolves once the backend refresh call and UI update finish.
 *
 * [AI written]
 */
async function submitTokenRefresh(requireRedirect) {
    const msg = document.getElementById('tok-action-msg');
    const input = document.getElementById('schwab-redirect-input');
    const redirectUrl = input ? input.value.trim() : '';
    if (requireRedirect && !redirectUrl) {
        msg.style.color = '#ef4444';
        msg.innerText = 'Please paste the https://127.0.0.1/?code=... redirect URL first.';
        return;
    }
    msg.style.color = 'var(--sub-color)';
    msg.innerText = 'Updating & verifying tokens.db...';
    try {
        const res = await fetch('/api/token/refresh', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({redirect_url: requireRedirect ? redirectUrl : null})
        });
        const data = await res.json();
        if (res.ok && data.token_status) {
            document.getElementById('tok-display-str').innerText = data.token_status.display || 'Valid';
            document.getElementById('tok-issued-str').innerText = data.token_status.refresh_token_issued || '';
            document.getElementById('tok-badge').innerText = data.token_status.refresh_token_valid ? 'VALID' : 'CHECK';
            if (input && requireRedirect) input.value = '';
            msg.style.color = 'var(--accent-emerald)';
            msg.innerText = '✓ Schwab tokens updated and verified atomically!';
        } else {
            msg.style.color = '#ef4444';
            msg.innerText = 'Update failed: ' + (data.message || JSON.stringify(data));
        }
    } catch (err) {
        msg.style.color = '#ef4444';
        msg.innerText = 'Error: ' + err;
    }
}

/**
 * Upload a selected SQLite ``tokens.db`` file for server-side validation and atomic installation.
 *
 * @returns {Promise<void>} Resolves once the upload response has been reflected in the UI.
 *
 * [AI written]
 */
async function uploadTokensFile() {
    const msg = document.getElementById('tok-action-msg');
    const fileInput = document.getElementById('tokens-db-file');
    if (!fileInput || !fileInput.files.length) {
        msg.style.color = '#ef4444';
        msg.innerText = 'Select a tokens.db file to upload first.';
        return;
    }
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    msg.style.color = 'var(--sub-color)';
    msg.innerText = 'Uploading & running SQLite integrity check...';
    try {
        const res = await fetch('/api/token/upload', {method: 'POST', body: formData});
        const data = await res.json();
        if (res.ok && data.token_status) {
            document.getElementById('tok-display-str').innerText = data.token_status.display || 'Valid';
            document.getElementById('tok-issued-str').innerText = data.token_status.refresh_token_issued || '';
            document.getElementById('tok-badge').innerText = data.token_status.refresh_token_valid ? 'VALID' : 'CHECK';
            msg.style.color = 'var(--accent-emerald)';
            msg.innerText = '✓ Uploaded tokens.db passed integrity check and is now live!';
        } else {
            msg.style.color = '#ef4444';
            msg.innerText = 'Upload rejected: ' + (data.message || JSON.stringify(data));
        }
    } catch (err) {
        msg.style.color = '#ef4444';
        msg.innerText = 'Error: ' + err;
    }
}
