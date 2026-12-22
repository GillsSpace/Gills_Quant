export const THEME_PRESETS = {
  midnight: {
    name: 'Midnight Quant',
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
      '--accent-emerald': '#10b981',
    },
  },
  obsidian: {
    name: 'Obsidian Gold',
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
      '--accent-emerald': '#10b981',
    },
  },
  paper: {
    name: 'Crisp Paper',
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
      '--accent-emerald': '#059669',
    },
  },
  solarized: {
    name: 'Solarized Sand',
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
      '--accent-emerald': '#2aa198',
    },
  },
  emerald: {
    name: 'Cyber Emerald',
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
      '--accent-emerald': '#34d399',
    },
  },
  nordic: {
    name: 'Nordic Frost',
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
      '--accent-emerald': '#68d391',
    },
  },
};

export const THEME_ORDER = ['midnight', 'obsidian', 'paper', 'solarized', 'emerald', 'nordic'];

export function getSavedThemeKey() {
  try {
    const saved = localStorage.getItem('gills_quant_active_theme_key');
    if (saved && THEME_PRESETS[saved]) return saved;
  } catch (_) {}
  return 'midnight';
}

export function applyTheme(key) {
  const theme = THEME_PRESETS[key];
  if (!theme) return;
  for (const [vKey, vVal] of Object.entries(theme.vars)) {
    document.documentElement.style.setProperty(vKey, vVal);
  }
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta && theme.vars['--page-bg']) {
    meta.setAttribute('content', theme.vars['--page-bg']);
  }
  try {
    localStorage.setItem('gills_quant_active_theme_key', key);
    localStorage.setItem('gills_quant_theme_vars', JSON.stringify(theme.vars));
  } catch (_) {}
}
