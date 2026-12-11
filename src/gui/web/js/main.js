/**
 * Ponto de entrada da aplicação Desktop AutoClip Broadcast Studio:
 * roteador de 4 telas, View Transitions, telemetria de hardware e eventos locais.
 */

import { api } from './api.js';
import { applyThemeToDocument, store } from './store.js';
import {
  STAGE_LABELS,
  escapeHtml,
  icon,
  progressPercent,
  setProgressRing,
  setupCopyCommands,
  setupDialogs,
  showToast,
  syncAllRangeSliders,
} from './ui.js';
import { renderWorkspace } from './views/workspace.js';
import { renderClips } from './views/clips.js';
import { renderPresets } from './views/presets.js';
import { renderSettings } from './views/settings.js';

// Aplicar tema antes do bootstrap para minimizar mudança visual inicial
applyThemeToDocument(store.getState().theme);

const ROUTES = {
  workspace: {
    title: 'Estúdio de Produção',
    subtitle: 'Envie vídeo local ou URL e acompanhe sinais de energia, IA e renderização 9:16',
    render: renderWorkspace,
  },
  clips: {
    title: 'Biblioteca de Clipes',
    subtitle: 'Galeria vertical 9:16, edição rápida de legenda e curadoria por score viral',
    render: renderClips,
  },
  presets: {
    title: 'Estúdio de Legendas',
    subtitle: 'Personalize fonte, cores, posição e efeito karaokê ASS ao vivo',
    render: renderPresets,
  },
  settings: {
    title: 'Configurações & Sistema',
    subtitle: 'Tema visual, modelos Gemini, Whisper offline, codec GPU e diagnóstico',
    render: renderSettings,
  },
};

const THEME_META = {
  dark: { label: 'Escuro', icon: 'moon' },
  light: { label: 'Claro', icon: 'sun' },
  system: { label: 'Sistema', icon: 'monitor' },
};

let currentCleanup = null;
let currentMountAbort = null;
let currentRoute = 'workspace';
let currentParam = null;
let hasMountedOnce = false;
let mountSeq = 0;
let beforeLeaveGuard = null;
let isCheckingLeaveGuard = false;
let lastCommittedHash = '';
let ignoreNextHashChange = false;
let ignoreNextHashTarget = '';
let ignoreNextHashTimer = null;

function clearIgnoreNextHashChange() {
  ignoreNextHashChange = false;
  ignoreNextHashTarget = '';
  if (ignoreNextHashTimer) {
    clearTimeout(ignoreNextHashTimer);
    ignoreNextHashTimer = null;
  }
}
let lastChromeTheme = null;
let lastChromeRoute = null;
let lastHealthChromeSig = '';
let shellWired = false;
let storeWired = false;

export function setBeforeLeaveGuard(fn) {
  beforeLeaveGuard = typeof fn === 'function' ? fn : null;
  return () => {
    if (beforeLeaveGuard === fn) beforeLeaveGuard = null;
  };
}

function parseHash() {
  const raw = (window.location.hash || '#workspace').replace(/^#/, '');
  const [routePart, ...rest] = raw.split('/');
  const normalized = routePart === 'dashboard' || routePart === 'new' || routePart === 'jobs'
    ? 'workspace'
    : (routePart === 'subtitles' || routePart === 'legendas' ? 'presets' : routePart);
  const route = ROUTES[normalized] ? normalized : 'workspace';
  let param = null;
  if (rest.length) {
    const rawParam = rest.join('/');
    try {
      param = decodeURIComponent(rawParam);
    } catch {
      param = rawParam;
    }
  }
  return { route, param };
}

function updateThemeToggleUI(theme) {
  if (theme === lastChromeTheme) return;
  lastChromeTheme = theme;
  const meta = THEME_META[theme] || THEME_META.dark;
  const iconEl = document.getElementById('topbar-theme-icon');
  const labelEl = document.getElementById('topbar-theme-label');
  if (iconEl) iconEl.innerHTML = icon(meta.icon, 14);
  if (labelEl) labelEl.textContent = meta.label;
}

function updateShellChrome(state) {
  updateThemeToggleUI(state.theme);

  if (currentRoute !== lastChromeRoute) {
    lastChromeRoute = currentRoute;
    document.querySelectorAll('.nav-link[data-route]').forEach((link) => {
      const active = link.dataset.route === currentRoute;
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });
  }

  const activeJobs = store.getActiveJobs();
  const badge = document.getElementById('nav-active-badge');
  if (badge) {
    if (activeJobs.length > 0) {
      const nextCount = String(activeJobs.length);
      if (badge.textContent !== nextCount) badge.textContent = nextCount;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  }

  const miniCard = document.getElementById('sidebar-active-job');
  const latest = store.getRunningOrLatestJob();
  const running = latest && store.isJobActive(latest.status) ? latest : null;
  if (miniCard) {
    if (running) {
      miniCard.hidden = false;
      const nextHref = `#workspace/${encodeURIComponent(running.id)}`;
      if (miniCard.getAttribute('href') !== nextHref) miniCard.href = nextHref;
      const stageEl = document.getElementById('sidebar-job-stage');
      const pctEl = document.getElementById('sidebar-job-pct');
      const ringEl = document.getElementById('sidebar-job-ring');
      const barEl = document.getElementById('sidebar-job-bar');
      const pct = progressPercent(running.progress);
      const nextStage = STAGE_LABELS[running.status] || running.status;
      if (stageEl && stageEl.textContent !== nextStage) stageEl.textContent = nextStage;
      setProgressRing(ringEl, pct, pctEl, `${pct}%`);
      if (barEl) barEl.value = pct;
    } else {
      miniCard.hidden = true;
    }
  }

  const pill = document.getElementById('sidebar-health-pill');
  const dot = pill?.querySelector('.status-dot');
  const txt = document.getElementById('sidebar-health-text');
  const hwTxt = document.getElementById('sidebar-hw-text');
  const topbarTel = document.getElementById('topbar-telemetry');
  const h = state.health;

  if (dot && txt && h) {
    const hwEnc = h.hw_encoders || {};
    const encName = hwEnc.recommended || 'libx264';
    const diskPctUsed = Math.round(Number(h.disk?.percent_used ?? 0));
    const healthSig = [
      h.ready === false ? 0 : 1,
      h.ffmpeg_ok ? 1 : 0,
      h.ffprobe_ok ? 1 : 0,
      h.gemini_ready ? 1 : 0,
      h.whisper_cuda_ready ? 1 : 0,
      state.sseConnected ? 1 : 0,
      state.sseClosed ? 1 : 0,
      hwEnc.gpu_accelerated ? 1 : 0,
      encName,
      diskPctUsed,
      h.disk?.watermark_exceeded ? 1 : 0,
    ].join('|');

    if (healthSig !== lastHealthChromeSig) {
      lastHealthChromeSig = healthSig;
      if (h.ready === false || !h.ffmpeg_ok || !h.ffprobe_ok) {
        dot.dataset.state = 'error';
        txt.textContent = !h.ffmpeg_ok
          ? 'FFmpeg ausente'
          : !h.ffprobe_ok
            ? 'FFprobe ausente'
            : 'Mídia indisponível';
      } else if (state.sseClosed) {
        dot.dataset.state = 'error';
        txt.textContent = 'Desconectado';
      } else if (!state.sseConnected) {
        dot.dataset.state = 'checking';
        txt.textContent = 'Reconectando SSE…';
      } else if (h.gemini_ready) {
        dot.dataset.state = 'ok';
        txt.textContent = 'Pronto · Gemini IA';
      } else {
        dot.dataset.state = 'warn';
        txt.textContent = 'Pronto · Modo local';
      }

      if (pill) {
        if (state.sseClosed) {
          pill.dataset.sseClosed = 'true';
          pill.title = 'Conexão perdida. Clique para reconectar o stream em tempo real.';
          pill.setAttribute('aria-label', 'Desconectado. Clique para reconectar ao estúdio local.');
        } else {
          delete pill.dataset.sseClosed;
          pill.removeAttribute('title');
          pill.setAttribute('aria-label', 'Estado do ambiente local e hardware');
        }
      }

      const whisperLabel = h.whisper_cuda_ready ? 'CUDA' : 'CPU';
      if (hwTxt) {
        hwTxt.textContent = state.sseClosed
          ? 'Clique para reconectar'
          : `${encName.toUpperCase()} • Whisper ${whisperLabel}`;
      }

      if (topbarTel) {
        const freePct = Math.max(0, 100 - diskPctUsed);
        const chips = [
          {
            icon: 'cpu',
            label: hwEnc.gpu_accelerated ? `GPU: ${encName}` : `Codec: ${encName}`,
            tone: hwEnc.gpu_accelerated ? 'ok' : 'signal',
          },
          {
            icon: 'sparkles',
            label: h.gemini_ready ? 'Gemini IA' : 'Sinais locais',
            tone: h.gemini_ready ? 'ok' : 'warn',
          },
          {
            icon: 'activity',
            label: `Disco ${freePct}% livre`,
            tone: h.disk?.watermark_exceeded ? 'error' : 'signal',
          },
        ];
        topbarTel.innerHTML = chips
          .map((c) => `<span class="telemetry-chip" data-tone="${c.tone}">${icon(c.icon, 12)}<span>${escapeHtml(c.label)}</span></span>`)
          .join('');
      }
    }
  }
}

async function renderCurrentView(meta, route, param, { focusHeading = false, isStale = () => false, signal = null, showSpinner = true } = {}) {
  if (isStale()) return;
  const titleEl = document.getElementById('page-title');
  const subEl = document.getElementById('page-subtitle');
  const mainEl = document.getElementById('app-main');

  if (titleEl) titleEl.textContent = meta.title;
  if (subEl) subEl.textContent = meta.subtitle;
  updateShellChrome(store.getState());

  if (typeof currentCleanup === 'function') {
    try {
      currentCleanup();
    } catch {
      // ignora erro de cleanup anterior
    }
    currentCleanup = null;
  }

  if (!mainEl || isStale()) return;
  if (showSpinner) {
    mainEl.innerHTML = `
      <div class="loading-shell">
        <progress class="loading-spinner" aria-label="Carregando seção"></progress>
        <span>Carregando ${escapeHtml(meta.title)}…</span>
      </div>
    `;
  }

  try {
    const cleanup = await meta.render(mainEl, { route, param, setBeforeLeaveGuard, isStale, signal });
    if (isStale()) {
      if (typeof cleanup === 'function') {
        try {
          cleanup();
        } catch {
          // ignora erro de cleanup abortado
        }
      }
      return;
    }
    currentCleanup = typeof cleanup === 'function' ? cleanup : null;
    syncAllRangeSliders(mainEl);
  } catch (err) {
    if (isStale()) return;
    mainEl.innerHTML = `<div class="alert alert-error">Falha ao carregar tela: ${escapeHtml(err.message)}</div>`;
  }

  if (focusHeading && titleEl && !isStale()) {
    titleEl.focus({ preventScroll: true });
  }
}

function revertHashWithoutRemount(targetHash) {
  if (window.location.hash !== targetHash) {
    clearIgnoreNextHashChange();
    ignoreNextHashChange = true;
    ignoreNextHashTarget = targetHash;
    ignoreNextHashTimer = setTimeout(() => {
      clearIgnoreNextHashChange();
    }, 150);
    window.location.hash = targetHash;
  }
}

async function mountRoute() {
  if (ignoreNextHashChange) {
    const expectedTarget = ignoreNextHashTarget;
    clearIgnoreNextHashChange();
    if (!expectedTarget || (window.location.hash || '') === expectedTarget) {
      return;
    }
  }
  const { route, param } = parseHash();
  const routeChanged = route !== currentRoute;
  const paramChanged = param !== currentParam;

  if (hasMountedOnce && !routeChanged && route === 'workspace') {
    currentParam = param;
    lastCommittedHash = window.location.hash || '#workspace';
    if (param) {
      window.dispatchEvent(new CustomEvent('autoclip:select-job', { detail: { jobId: param } }));
    }
    return;
  }

  if (hasMountedOnce && (routeChanged || paramChanged) && typeof beforeLeaveGuard === 'function') {
    const targetHash = lastCommittedHash || `#${currentRoute}`;
    if (isCheckingLeaveGuard) {
      revertHashWithoutRemount(targetHash);
      return;
    }
    isCheckingLeaveGuard = true;
    let allowLeave = true;
    try {
      allowLeave = (await beforeLeaveGuard()) !== false;
    } catch {
      allowLeave = true;
    } finally {
      isCheckingLeaveGuard = false;
    }
    if (!allowLeave) {
      revertHashWithoutRemount(targetHash);
      return;
    }
  }

  const seq = ++mountSeq;
  if (currentMountAbort) {
    currentMountAbort.abort();
    currentMountAbort = null;
  }
  const mountAbort = new AbortController();
  currentMountAbort = mountAbort;
  const isStale = () => seq !== mountSeq || mountAbort.signal.aborted;
  currentRoute = route;
  currentParam = param;
  lastCommittedHash = window.location.hash || `#${route}`;
  beforeLeaveGuard = null;
  const meta = ROUTES[route];

  const shouldFocus = hasMountedOnce && routeChanged;
  hasMountedOnce = true;

  if (typeof currentCleanup === 'function') {
    const prevCleanup = currentCleanup;
    currentCleanup = null;
    try {
      prevCleanup();
    } catch {
      // ignora erro de cleanup anterior
    }
  }

  const canTransition =
    shouldFocus
    && typeof document.startViewTransition === 'function'
    && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (canTransition) {
    const vt = document.startViewTransition(async () => {
      await renderCurrentView(meta, route, param, {
        focusHeading: false,
        isStale,
        signal: mountAbort.signal,
        showSpinner: false,
      });
    });
    await vt.finished.catch(() => {});
    if (shouldFocus && !isStale()) {
      document.getElementById('page-title')?.focus({ preventScroll: true });
    }
    return;
  }
  await renderCurrentView(meta, route, param, {
    focusHeading: shouldFocus,
    isStale,
    signal: mountAbort.signal,
    showSpinner: true,
  });
}

function setupGlobalShortcuts() {
  const keys = ['workspace', 'clips', 'presets', 'settings'];
  window.addEventListener('keydown', (ev) => {
    if (!ev.altKey || ev.ctrlKey || ev.metaKey) return;
    if (document.querySelector('dialog[open]')) return;
    const idx = Number(ev.key) - 1;
    if (idx >= 0 && idx < keys.length) {
      ev.preventDefault();
      window.location.hash = `#${keys[idx]}`;
    }
  });
}

function setupFocusGroupFallback() {
  if ('focusGroup' in HTMLElement.prototype) return;
  document.addEventListener('keydown', (ev) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(ev.key)) return;
    const current = document.activeElement;
    if (!(current instanceof HTMLElement)) return;
    const group = current.closest('[focusgroup*="tablist"]');
    if (!group) return;
    const items = [...group.querySelectorAll('a[href], button:not(:disabled)')];
    const idx = items.indexOf(current);
    if (idx < 0 || !items.length) return;

    let nextIdx = idx;
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') nextIdx = (idx + 1) % items.length;
    else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') nextIdx = (idx - 1 + items.length) % items.length;
    else if (ev.key === 'Home') nextIdx = 0;
    else if (ev.key === 'End') nextIdx = items.length - 1;

    ev.preventDefault();
    items[nextIdx].focus();
  });
}

async function boot() {
  if (!shellWired) {
    shellWired = true;
    setupCopyCommands();
    setupDialogs();
    setupGlobalShortcuts();
    setupFocusGroupFallback();
    updateThemeToggleUI(store.getState().theme);

    document.getElementById('topbar-theme-btn')?.addEventListener('click', () => {
      const order = ['dark', 'light', 'system'];
      const cur = store.getState().theme || 'dark';
      const next = order[(order.indexOf(cur) + 1) % order.length];
      store.setTheme(next);
    });

    const outBtn = document.getElementById('topbar-output-btn');
    outBtn?.addEventListener('click', async () => {
      if (outBtn.disabled) return;
      outBtn.disabled = true;
      try {
        await api.openFolder('output');
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        if (outBtn.isConnected) outBtn.disabled = false;
      }
    });

    document.getElementById('sidebar-active-job')?.addEventListener('click', (ev) => {
      if (currentRoute !== 'workspace') return;
      const href = ev.currentTarget.getAttribute('href') || '';
      const jobId = decodeURIComponent(href.replace(/^#workspace\/?/, ''));
      if (!jobId) return;
      ev.preventDefault();
      const nextHash = `#workspace/${encodeURIComponent(jobId)}`;
      currentParam = jobId;
      lastCommittedHash = nextHash;
      if ((window.location.hash || '') !== nextHash) {
        history.replaceState(null, '', nextHash);
      }
      window.dispatchEvent(new CustomEvent('autoclip:select-job', { detail: { jobId } }));
    });

    const healthPill = document.getElementById('sidebar-health-pill');
    healthPill?.addEventListener('click', async (ev) => {
      if (!store.getState().sseClosed) return;
      ev.preventDefault();
      showToast('Reconectando ao estúdio local…', 'info', 2500);
      try {
        await store.reconnectSSE();
        showToast('Conexão em tempo real restabelecida.', 'success', 2500);
      } catch (err) {
        showToast(err?.message || 'Não foi possível reconectar ao estúdio local.', 'error', 4000);
      }
    });
  }

  try {
    await store.init();
  } catch (err) {
    lastHealthChromeSig = '';
    const dot = document.querySelector('#sidebar-health-pill .status-dot');
    const txt = document.getElementById('sidebar-health-text');
    const hwTxt = document.getElementById('sidebar-hw-text');
    if (dot) dot.dataset.state = 'error';
    if (txt) txt.textContent = 'Falha ao conectar';
    if (hwTxt) hwTxt.textContent = 'Backend indisponível';

    const mainEl = document.getElementById('app-main');
    if (mainEl) {
      mainEl.innerHTML = `
        <div class="alert alert-error">
          <span>Erro ao conectar ao backend local do AutoClip: ${escapeHtml(err.message)}</span>
          <button type="button" id="boot-retry-btn" class="btn btn-xs btn-secondary">Tentar novamente</button>
        </div>
      `;
      mainEl.querySelector('#boot-retry-btn')?.addEventListener('click', (ev) => {
        const retryBtn = ev.currentTarget;
        if (retryBtn) retryBtn.disabled = true;
        if (dot) dot.dataset.state = 'checking';
        if (txt) txt.textContent = 'Verificando ambiente…';
        if (hwTxt) hwTxt.textContent = 'Reconectando ao estúdio…';
        boot();
      });
    }
    return;
  }

  if (!storeWired) {
    storeWired = true;
    store.subscribe(updateShellChrome);
    store.on('job_completed', (data) => {
      const status = data.status || 'COMPLETED';
      const isOk = status === 'COMPLETED';
      showToast(
        isOk
          ? `Processamento concluído: ${data.clips_count || 0} clipe(s) pronto(s).`
          : `Processamento encerrado: ${STAGE_LABELS[status] || status}`,
        isOk ? 'success' : 'warning',
        5500
      );
    });

    store.on('clip_rerender_failed', (ev) => {
      showToast(ev?.error || 'Falha ao re-renderizar clipe.', 'error', 5000);
    });

    store.on('clip_rerender_cancelled', () => {
      showToast('Re-renderização cancelada.', 'info', 3000);
    });

    store.on('file_dropped', (data) => {
      if (!data?.path) return;
      showToast(`Arquivo recebido: ${data.path.split(/[\\/]/).pop()}`, 'info');
      if (currentRoute !== 'workspace' && currentRoute !== 'presets') {
        window.location.hash = '#workspace';
      }
    });

    window.addEventListener('hashchange', mountRoute);
  }
  await mountRoute();
}

boot();
