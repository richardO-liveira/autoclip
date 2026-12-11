/**
 * Utilitários compartilhados de UI, diálogos nativos, toasts popover Top Layer,
 * cópia com `--copy`, validação acessível, sliders/progress-rings e Player 9:16 editável.
 */

import { api } from './api.js';
import { store } from './store.js';
import { createCropEditor } from './components/crop-editor.js';

const ICON_PATHS = {
  play: '<polygon points="6 4 20 12 6 20 6 4" fill="currentColor" stroke="none" />',
  pause: '<rect x="6" y="4" width="4" height="16" /><rect x="14" y="4" width="4" height="16" />',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z" />',
  check: '<polyline points="20 6 9 17 4 12" />',
  x: '<line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />',
  plus: '<line x1="12" y1="5" x2="12" y2="19" /><line x1="5" y1="12" x2="19" y2="12" />',
  trash: '<polyline points="3 6 5 6 21 6" /><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" /><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />',
  refresh: '<polyline points="23 4 23 10 17 10" /><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />',
  copy: '<rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />',
  save: '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" /><polyline points="17 21 17 13 7 13 7 21" /><polyline points="7 3 7 8 15 8" />',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="17 8 12 3 7 8" /><line x1="12" y1="3" x2="12" y2="15" />',
  video: '<rect x="2" y="6" width="14" height="12" rx="2" /><polygon points="22 8 16 12 22 16 22 8" />',
  terminal: '<polyline points="4 17 10 11 4 5" /><line x1="12" y1="19" x2="20" y2="19" />',
  sliders: '<line x1="4" y1="7" x2="20" y2="7" /><line x1="4" y1="17" x2="20" y2="17" /><circle cx="9" cy="7" r="2.2" fill="currentColor" stroke="none" /><circle cx="15" cy="17" r="2.2" fill="currentColor" stroke="none" />',
  settings: '<circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.79 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />',
  'chevron-down': '<polyline points="6 9 12 15 18 9" />',
  'chevron-right': '<polyline points="9 18 15 12 9 6" />',
  'rotate-ccw': '<polyline points="1 4 1 10 7 10" /><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />',
  sparkles: '<path d="M12 3l1.9 5.2L19 10l-5.1 1.8L12 17l-1.9-5.2L5 10l5.1-1.8L12 3z" /><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z" />',
  cpu: '<rect x="5" y="5" width="14" height="14" rx="2" /><rect x="9" y="9" width="6" height="6" /><path d="M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4" />',
  activity: '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />',
  wand: '<path d="M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8L19 13M17.8 6.2L19 5M3 21l9-9M12.2 6.2L11 5" />',
  film: '<rect x="2" y="2" width="20" height="20" rx="2.5" /><path d="M7 2v20M17 2v20M2 12h20M2 7h5M2 17h5M17 7h5M17 17h5" />',
  eye: '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" /><circle cx="12" cy="12" r="3" />',
  'eye-off': '<path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" /><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" /><line x1="1" y1="1" x2="23" y2="23" />',
  sun: '<circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />',
  moon: '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />',
  monitor: '<rect x="2" y="3" width="20" height="14" rx="2" /><line x1="8" y1="21" x2="16" y2="21" /><line x1="12" y1="17" x2="12" y2="21" />',
  grid: '<rect x="3" y="3" width="18" height="18" rx="2" /><path d="M9 3v18M15 3v18M3 9h18M3 15h18" />',
  smartphone: '<rect x="6" y="2" width="12" height="20" rx="2.5" /><line x1="11" y1="18" x2="13" y2="18" />',
  zap: '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />',
  search: '<circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />',
  'alert-triangle': '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" />',
  info: '<circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" />',
};

export function icon(name, size = 16) {
  const inner = ICON_PATHS[name] || '';
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
}

export const PIPELINE_STAGES = [
  { id: 'DOWNLOADING_AUDIO', label: '1. Origem' },
  { id: 'ANALYZING_SIGNALS', label: '2. Sinais' },
  { id: 'TRANSCRIBING', label: '3. Whisper' },
  { id: 'LLM_SCORING', label: '4. Seleção IA' },
  { id: 'DOWNLOADING_SEGMENTS', label: '5. Trechos' },
  { id: 'RENDERING', label: '6. Render 9:16' },
  { id: 'COMPLETED', label: '7. Pronto' },
];

export const STAGE_LABELS = {
  QUEUED: 'Na fila',
  DOWNLOADING_AUDIO: 'Extraindo áudio / origem',
  ANALYZING_SIGNALS: 'Analisando energia e sinais',
  TRANSCRIBING: 'Transcrevendo fala (Whisper)',
  LLM_SCORING: 'Selecionando cortes (IA / Sinais)',
  DOWNLOADING_SEGMENTS: 'Separando trechos de vídeo',
  RENDERING: 'Renderizando vídeo 9:16',
  COMPLETED: 'Concluído',
  FAILED: 'Falhou',
};

const LAYOUT_LABELS = {
  split_screen_preset: 'Split Screen',
  face_tracking_9_16: 'Vertical 9:16',
  pip_overlay: 'PiP Flutuante',
  dual_cam_split: 'Dual-Cam Split',
  auto_adaptive: 'Auto Adaptativo',
  irl_adaptive: 'Câmera Adaptativa',
  irl_letterbox_blur: 'Tela Cheia 16:9 (Blur)',
};

export function formatLayoutLabel(mode) {
  return LAYOUT_LABELS[mode] || mode || 'Split Screen';
}

export function formatContentTypeMeta(contentType) {
  if (String(contentType || '').toLowerCase() === 'video') {
    return { label: 'Vídeo normal', shortLabel: 'Vídeo', badgeCls: 'badge-signal', icon: 'film' };
  }
  return { label: 'Live / Stream', shortLabel: 'Live', badgeCls: 'badge-accent', icon: 'zap' };
}

export function buildPresetSelectOptionsHtml(presets = [], selectedId = 'default', { includeLayout = true } = {}) {
  const list = Array.isArray(presets) ? presets : [];
  if (!list.length) return '';

  const videoBuiltins = [];
  const liveBuiltins = [];
  const customPresets = [];

  for (const p of list) {
    if (!p?.is_builtin) {
      customPresets.push(p);
    } else if (String(p.content_type || '').toLowerCase() === 'video') {
      videoBuiltins.push(p);
    } else {
      liveBuiltins.push(p);
    }
  }

  const renderOpt = (p) => {
    const selected = p.creator_id === selectedId ? 'selected' : '';
    const label = includeLayout
      ? `${p.name} — ${formatLayoutLabel(p.layout_mode)}`
      : p.name;
    return `<option value="${escapeHtml(p.creator_id)}" ${selected}>${escapeHtml(label)}</option>`;
  };

  const groups = [];
  if (videoBuiltins.length) {
    groups.push(`<optgroup label="Vídeos Normais">${videoBuiltins.map(renderOpt).join('')}</optgroup>`);
  }
  if (liveBuiltins.length) {
    groups.push(`<optgroup label="Lives / Streams">${liveBuiltins.map(renderOpt).join('')}</optgroup>`);
  }
  if (customPresets.length) {
    groups.push(`<optgroup label="Meus Presets">${customPresets.map(renderOpt).join('')}</optgroup>`);
  }
  return groups.join('');
}

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length === 0 || a.length !== b.length) {
    return -1;
  }
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : -1;
}

export function progressPercent(rawProgress) {
  const n = Number(rawProgress || 0);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return Math.max(0, Math.min(100, Math.round(n * 100)));
}

export function setProgressRing(progressEl, pct, labelTextEl = null, valueText = null) {
  if (!progressEl) return;
  const clamped = Math.max(0, Math.min(100, Math.round(Number(pct || 0))));
  progressEl.value = clamped;
  progressEl.setAttribute('value', String(clamped));
  progressEl.style.setProperty('--value', String(clamped));
  if (valueText !== null) {
    progressEl.setAttribute('aria-valuetext', valueText);
  }
  if (labelTextEl) {
    labelTextEl.textContent = valueText ?? `${clamped}%`;
  }
}

export function syncRangeSlider(inputEl) {
  if (!(inputEl instanceof HTMLInputElement) || inputEl.type !== 'range') return;
  inputEl.style.setProperty('--attr-min', inputEl.min === '' ? '0' : inputEl.min);
  inputEl.style.setProperty('--attr-max', inputEl.max === '' ? '100' : inputEl.max);
  inputEl.style.setProperty('--control-value', inputEl.value);
}

export function syncAllRangeSliders(root = document) {
  root.querySelectorAll('input[type="range"]').forEach(syncRangeSlider);
}

let sliderSyncWired = false;
export function ensureSliderTracking() {
  if (sliderSyncWired) return;
  sliderSyncWired = true;
  document.addEventListener('input', (ev) => {
    if (ev.target instanceof HTMLInputElement && ev.target.type === 'range') {
      syncRangeSlider(ev.target);
    }
  });
}

export function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

const buttonIdleHtml = new WeakMap();

export function setButtonBusy(btn, busy, busyLabel = 'Aguarde…', { keepDisabled = false } = {}) {
  if (!btn) return;
  if (busy) {
    if (!buttonIdleHtml.has(btn)) {
      buttonIdleHtml.set(btn, btn.innerHTML);
    }
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
    btn.classList.add('is-busy');
    btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHtml(busyLabel)}</span>`;
    return;
  }
  btn.removeAttribute('aria-busy');
  btn.classList.remove('is-busy');
  if (buttonIdleHtml.has(btn)) {
    btn.innerHTML = buttonIdleHtml.get(btn);
    buttonIdleHtml.delete(btn);
  }
  btn.disabled = Boolean(keepDisabled);
}

export function statusBadgeMeta(status) {
  switch (status) {
    case 'QUEUED':
      return { label: 'Na fila', cls: 'badge-queued', icon: 'activity' };
    case 'DOWNLOADING_AUDIO':
    case 'ANALYZING_SIGNALS':
    case 'TRANSCRIBING':
    case 'LLM_SCORING':
    case 'DOWNLOADING_SEGMENTS':
    case 'RENDERING':
      return { label: STAGE_LABELS[status] || status, cls: 'badge-running', icon: 'zap' };
    case 'COMPLETED':
      return { label: 'Concluído', cls: 'badge-completed', icon: 'check' };
    case 'FAILED':
      return { label: 'Falhou', cls: 'badge-failed', icon: 'alert-triangle' };
    case 'APPROVED':
      return { label: 'Aprovado', cls: 'badge-approved', icon: 'check' };
    case 'REJECTED':
      return { label: 'Rejeitado', cls: 'badge-rejected', icon: 'x' };
    case 'RENDERED':
      return { label: 'Pronto', cls: 'badge-queued', icon: 'film' };
    case 'DOWNLOADED':
      return { label: 'Cortado', cls: 'badge-neutral', icon: 'video' };
    case 'IDENTIFIED':
      return { label: 'Identificado', cls: 'badge-neutral', icon: 'sparkles' };
    default:
      return { label: status || '—', cls: 'badge-neutral', icon: 'info' };
  }
}

/**
 * Normaliza pontuação de gancho (`0..100`, aceitando fração legado `0..1`) para percentual inteiro.
 */
export function hookPercent(value) {
  const n = Number(value || 0);
  if (!Number.isFinite(n) || n <= 0) return 0;
  const pct = n <= 1.0 ? n * 100 : n;
  return Math.max(0, Math.min(100, Math.round(pct)));
}

export function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  const val = n / (1024 ** idx);
  return `${val >= 100 || idx === 0 ? Math.round(val) : val.toFixed(1)} ${units[idx]}`;
}

export function formatDuration(seconds) {
  const total = Math.max(0, Number(seconds || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = Math.floor(total % 60);
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function formatDateShort(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString('pt-BR', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function shortSourceLabel(src) {
  if (!src) return 'Origem desconhecida';
  const s = String(src);
  if (s.startsWith('http://') || s.startsWith('https://')) {
    try {
      const u = new URL(s);
      const tail = `${u.pathname}${u.search}`.slice(0, 46);
      return `${u.hostname}${tail}${u.pathname.length + u.search.length > 46 ? '…' : ''}`;
    } catch {
      return s;
    }
  }
  const parts = s.split(/[\\/]/);
  return parts[parts.length - 1] || s;
}

/**
 * Converte cor ASS (`&HAABBGGRR` ou `&HBBGGRR`) para hex CSS `#RRGGBB`.
 */
export function assColorToHex(assColor, fallback = '#ffffff') {
  if (!assColor || typeof assColor !== 'string') return fallback;
  const clean = assColor.trim().replace(/^&[Hh]/, '');
  if (/^[0-9a-fA-F]{8}$/.test(clean)) {
    const bb = clean.slice(2, 4);
    const gg = clean.slice(4, 6);
    const rr = clean.slice(6, 8);
    return `#${rr}${gg}${bb}`.toLowerCase();
  }
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    const bb = clean.slice(0, 2);
    const gg = clean.slice(2, 4);
    const rr = clean.slice(4, 6);
    return `#${rr}${gg}${bb}`.toLowerCase();
  }
  return fallback;
}

/**
 * Converte `#RRGGBB` CSS para ASS `&HAABBGGRR`.
 */
export function hexToAssColor(hexColor, alphaHex = '00') {
  const m = String(hexColor || '').trim().match(/^#?([0-9a-fA-F]{6})$/);
  if (!m) return `&H${alphaHex.toUpperCase()}FFFFFF`;
  const hex = m[1].toUpperCase();
  const rr = hex.slice(0, 2);
  const gg = hex.slice(2, 4);
  const bb = hex.slice(4, 6);
  return `&H${alphaHex.toUpperCase()}${bb}${gg}${rr}`;
}

/* ---------------- Toasts com Popover Top Layer & Pause-on-Hover/Focus ---------------- */

let toastSeq = 0;
let lastFocusedOutsideToast = null;
let toastFocusWired = false;
const toastDismissFns = new WeakMap();

function canFocusElement(candidate) {
  return candidate instanceof Element && typeof candidate.focus === 'function';
}

function recordToastReturnFocus(candidate, region = document.getElementById('toast-region')) {
  if (
    canFocusElement(candidate) &&
    candidate !== document.body &&
    candidate !== document.documentElement &&
    (!region || !region.contains(candidate))
  ) {
    lastFocusedOutsideToast = candidate;
  }
}

function ensureToastFocusTracking() {
  if (toastFocusWired) return;
  toastFocusWired = true;
  document.addEventListener('focusin', (ev) => {
    recordToastReturnFocus(ev.target);
  });
}

function layoutToasts() {
  const region = document.getElementById('toast-region');
  if (!region) return;
  const items = [...region.querySelectorAll('.toast-item')];
  const heights = items.map((el) => el.offsetHeight || 52);
  let bottom = 20;
  for (let i = items.length - 1; i >= 0; i -= 1) {
    items[i].style.insetBlockEnd = `${bottom}px`;
    bottom += heights[i] + 10;
  }
}

export function showToast(message, kind = 'info', durationMs = 4500) {
  const region = document.getElementById('toast-region');
  const announcer = document.getElementById('sr-announcer');
  if (typeof document.ariaNotify === 'function') {
    document.ariaNotify(message);
  } else if (announcer) {
    announcer.textContent = '';
    requestAnimationFrame(() => {
      announcer.textContent = message;
    });
  }
  if (!region) return;

  ensureToastFocusTracking();
  recordToastReturnFocus(document.activeElement, region);

  const existingToasts = region.querySelectorAll('.toast-item');
  if (existingToasts.length >= 4) {
    for (let i = 0; i <= existingToasts.length - 4; i += 1) {
      const oldToast = existingToasts[i];
      const oldDismiss = toastDismissFns.get(oldToast);
      if (typeof oldDismiss === 'function') {
        oldDismiss();
      } else {
        oldToast.remove();
      }
    }
  }

  const toastId = `ac-toast-${++toastSeq}`;
  const el = document.createElement('div');
  el.id = toastId;
  el.className = 'toast-item';
  el.setAttribute('popover', 'manual');
  el.dataset.kind = kind;

  const msgSpan = document.createElement('span');
  msgSpan.textContent = message;

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'btn btn-xs btn-ghost btn-icon';
  closeBtn.setAttribute('popovertarget', toastId);
  closeBtn.setAttribute('popovertargetaction', 'hide');
  closeBtn.setAttribute('aria-label', 'Fechar notificação');
  closeBtn.innerHTML = icon('x', 13);

  el.append(msgSpan, closeBtn);
  region.appendChild(el);

  let timer = null;
  let remainingMs = durationMs;
  let startedAt = Date.now();
  let hovered = false;
  let focused = false;
  let cleaned = false;
  let closingHadFocus = false;

  const dismiss = () => {
    if (typeof el.hidePopover === 'function' && el.isConnected) {
      try {
        el.hidePopover();
        return;
      } catch {
        // fallback para remoção direta
      }
    }
    cleanup();
  };

  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    if (timer) clearTimeout(timer);
    el.classList.remove('is-open');

    const nextToastCandidate = el.nextElementSibling?.classList?.contains('toast-item')
      ? el.nextElementSibling
      : null;
    const hadFocus = el.contains(document.activeElement)
      || (closingHadFocus && (!document.activeElement || document.activeElement === document.body));

    if (el.isConnected) el.remove();
    layoutToasts();

    if (hadFocus) {
      const nextToast = (nextToastCandidate?.isConnected ? nextToastCandidate : null)
        || region.querySelector('.toast-item');
      const nextCloseBtn = nextToast?.querySelector('button[popovertargetaction="hide"]')
        || nextToast?.querySelector('button');
      if (canFocusElement(nextCloseBtn)) {
        nextCloseBtn.focus();
      } else {
        const prevFocus = lastFocusedOutsideToast;
        lastFocusedOutsideToast = null;
        if (canFocusElement(prevFocus) && prevFocus.isConnected) {
          prevFocus.focus();
        }
      }
    }
  };
  toastDismissFns.set(el, dismiss);

  const armTimer = () => {
    if (timer) clearTimeout(timer);
    if (hovered || focused || remainingMs <= 0) return;
    startedAt = Date.now();
    timer = setTimeout(dismiss, remainingMs);
  };

  const pauseTimer = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
      remainingMs = Math.max(400, remainingMs - (Date.now() - startedAt));
    }
  };

  el.addEventListener('pointerenter', () => { hovered = true; pauseTimer(); });
  el.addEventListener('pointerleave', () => { hovered = false; armTimer(); });
  closeBtn.addEventListener('pointerdown', () => {
    recordToastReturnFocus(document.activeElement, region);
  });
  el.addEventListener('focusin', (ev) => {
    focused = true;
    pauseTimer();
    recordToastReturnFocus(ev.relatedTarget, region);
  });
  el.addEventListener('focusout', () => {
    focused = el.contains(document.activeElement);
    if (!focused) armTimer();
  });

  el.addEventListener('beforetoggle', (ev) => {
    if (ev.newState === 'closed') {
      closingHadFocus = el.contains(document.activeElement);
    }
  });
  el.addEventListener('toggle', (ev) => {
    if (ev.newState === 'closed') cleanup();
  });

  if (typeof el.showPopover === 'function') {
    el.showPopover();
  } else {
    el.classList.add('is-open');
    closeBtn.addEventListener('click', dismiss);
  }

  requestAnimationFrame(layoutToasts);
  armTimer();
}

/* ---------------- Cópia via Invoker `--copy` + fallback ---------------- */

export async function copyPlainText(text, triggerEl = null) {
  if (!text) {
    showToast('Nada para copiar.', 'warning', 2200);
    return false;
  }

  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    const previousFocus = document.activeElement;
    const tmp = document.createElement('textarea');
    tmp.value = text;
    tmp.setAttribute('readonly', '');
    tmp.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
    const host = document.querySelector('dialog[open]') || document.body;
    try {
      host.appendChild(tmp);
      tmp.select();
      copied = document.execCommand('copy');
    } catch {
      copied = false;
    } finally {
      tmp.remove();
      if (previousFocus instanceof HTMLElement) {
        previousFocus.focus({ preventScroll: true });
      }
    }
  }

  if (!copied) {
    showToast('Não foi possível copiar para a área de transferência.', 'error');
    return false;
  }

  const wrap = triggerEl?.closest('.copy-wrap');
  const feedback = wrap?.querySelector('.copy-feedback');
  if (feedback) {
    clearTimeout(Number(feedback.dataset.timerId || '0'));
    feedback.textContent = '';
    feedback.classList.add('is-visible');
    requestAnimationFrame(() => {
      feedback.textContent = 'Copiado';
    });
    const tid = setTimeout(() => {
      feedback.classList.remove('is-visible');
      feedback.textContent = '';
    }, 1800);
    feedback.dataset.timerId = String(tid);
  } else {
    showToast('Copiado para a área de transferência.', 'success', 1800);
  }
  return true;
}

async function executeCopy(triggerEl, targetEl) {
  if (!targetEl) return;
  const text = targetEl instanceof HTMLInputElement || targetEl instanceof HTMLTextAreaElement
    ? targetEl.value
    : (targetEl.textContent || '');
  await copyPlainText(text, triggerEl);
}

export function setupCopyCommands() {
  if ('CommandEvent' in window) {
    document.addEventListener('command', (ev) => {
      if (ev.command === '--copy') {
        executeCopy(ev.source, ev.target);
      }
    }, { capture: true });
  } else {
    document.addEventListener('click', (ev) => {
      if (ev.defaultPrevented) return;
      const btn = ev.target instanceof Element
        ? ev.target.closest('button[command="--copy"][commandfor]')
        : null;
      if (!btn) return;
      const targetId = btn.getAttribute('commandfor');
      const targetEl = targetId ? document.getElementById(targetId) : null;
      executeCopy(btn, targetEl);
    });
  }
}

/* ---------------- Diálogos nativos <dialog> + Top Layer Exit Fallback ---------------- */

const SINGLE_REGION_MODES = new Set(['face_tracking_9_16', 'irl_adaptive', 'irl_letterbox_blur']);

let activePlayerClip = null;
let activeClipsList = [];
let onPlayerClipUpdated = null;
let playerOriginalTitle = '';
let playerOriginalCaption = '';
let reframeOriginalSnapshot = '';
let reframeEditor = null;
let reframeDraft = null;
let reframeFrameUrl = null;
let reframeFrameReqSeq = 0;
let reframeDetectSeq = 0;
let reframeFaces = [];
let pendingMetadataHandler = null;
let isCurating = false;
let isLoadingRawFrame = false;
let isDetectingFaces = false;
let isSubmittingReframe = false;
let isSavingPlayerMeta = false;
let isConfirmingPlayerClose = false;
let reframeCoordsDirty = false;
let reframeCoordTarget = 'camera';
let reframeCancelFallbackTimer = null;

function clearReframeCancelFallback() {
  if (reframeCancelFallbackTimer) {
    clearTimeout(reframeCancelFallbackTimer);
    reframeCancelFallbackTimer = null;
  }
}

function clampEven(val, min, max, fallback) {
  const num = Number(val);
  const raw = Number.isFinite(num) ? num : fallback;
  const clamped = Math.max(min, Math.min(max, raw));
  const even = Math.round(clamped / 2) * 2;
  return Math.max(min, Math.min(max, even));
}

function getDefaultReframeBox(target, layoutMode) {
  if (target === 'camera2') return { x: 60, y: 600, width: 480, height: 320 };
  if (target === 'gameplay') return { x: 474, y: 0, width: 972, height: 1080 };
  if (layoutMode === 'irl_letterbox_blur') return { x: 0, y: 0, width: 1920, height: 1080 };
  if (layoutMode === 'face_tracking_9_16' || layoutMode === 'irl_adaptive') {
    return { x: 656, y: 0, width: 608, height: 1080 };
  }
  return { x: 1380, y: 600, width: 480, height: 320 };
}

function reframePropForTarget(target) {
  if (target === 'camera2') return 'camera_2_crop';
  if (target === 'gameplay') return 'gameplay_crop';
  return 'camera_crop';
}

function getAvailableReframeTargets(draft) {
  const mode = draft?.layout_mode || 'split_screen_preset';
  if (mode === 'split_screen_preset' || mode === 'auto_adaptive') {
    return ['camera', 'gameplay'];
  }
  if (mode === 'dual_cam_split') {
    return draft?.gameplay_crop ? ['camera', 'camera2', 'gameplay'] : ['camera', 'camera2'];
  }
  return ['camera'];
}

function syncReframeCoordInputs() {
  const targetSel = document.getElementById('reframe-coord-target');
  const xInp = document.getElementById('reframe-crop-x');
  const yInp = document.getElementById('reframe-crop-y');
  const wInp = document.getElementById('reframe-crop-w');
  const hInp = document.getElementById('reframe-crop-h');
  if (!reframeDraft) return;
  const validTargets = getAvailableReframeTargets(reframeDraft);
  if (!validTargets.includes(reframeCoordTarget)) {
    reframeCoordTarget = 'camera';
  }
  if (targetSel) {
    for (const opt of targetSel.options) {
      const ok = validTargets.includes(opt.value);
      opt.hidden = !ok;
      opt.disabled = !ok;
    }
    targetSel.value = reframeCoordTarget;
  }
  const propKey = reframePropForTarget(reframeCoordTarget);
  const box = reframeDraft[propKey] || getDefaultReframeBox(reframeCoordTarget, reframeDraft.layout_mode);
  if (xInp) xInp.value = String(box.x ?? 0);
  if (yInp) yInp.value = String(box.y ?? 0);
  if (wInp) wInp.value = String(box.width ?? 480);
  if (hInp) hInp.value = String(box.height ?? 320);
  reframeCoordsDirty = false;
}

function setPlayerVideoError(message = '') {
  const videoEl = document.getElementById('player-video');
  const errEl = document.getElementById('player-video-error');
  const playBtn = document.getElementById('player-play-btn');
  const rwBtn = document.getElementById('player-rw-btn');
  const ffBtn = document.getElementById('player-ff-btn');
  const hasErr = Boolean(message);
  if (errEl) {
    errEl.textContent = message;
    errEl.hidden = !hasErr;
  }
  if (videoEl) {
    videoEl.hidden = hasErr;
  }
  if (playBtn) playBtn.disabled = hasErr;
  if (rwBtn) rwBtn.disabled = hasErr;
  if (ffBtn) ffBtn.disabled = hasErr;
}

function syncPlayerPlayButton(videoEl = document.getElementById('player-video')) {
  const playBtn = document.getElementById('player-play-btn');
  if (!playBtn || !videoEl) return;
  const playing = !videoEl.paused && !videoEl.ended && !videoEl.hidden;
  playBtn.textContent = playing ? 'Pausar' : 'Reproduzir';
  playBtn.setAttribute('aria-pressed', playing ? 'true' : 'false');
}

function resetReframeAsyncState() {
  reframeFrameReqSeq += 1;
  reframeDetectSeq += 1;
  isLoadingRawFrame = false;
  isDetectingFaces = false;
  clearReframeCancelFallback();
  reframeFaces = [];
  reframeEditor?.setDetectedFaces([], null);
  const lockControls = activePlayerClip?.can_rerender === false || Boolean(activePlayerClip?.is_rerendering);
  const loadBtn = document.getElementById('reframe-load-frame-btn');
  if (loadBtn) {
    if (loadBtn.dataset.origLabel) loadBtn.textContent = loadBtn.dataset.origLabel;
    loadBtn.disabled = lockControls || isSubmittingReframe;
  }
  const detectBtn = document.getElementById('reframe-detect-faces-btn');
  if (detectBtn) {
    if (detectBtn.dataset.origLabel) detectBtn.textContent = detectBtn.dataset.origLabel;
    detectBtn.disabled = lockControls || isSubmittingReframe;
  }
  const cancelBtn = document.getElementById('reframe-cancel-btn');
  if (cancelBtn) {
    setButtonBusy(cancelBtn, false);
    cancelBtn.hidden = !Boolean(activePlayerClip?.is_rerendering);
  }
}

function clearPendingMetadataListener(videoEl) {
  if (videoEl && pendingMetadataHandler) {
    videoEl.removeEventListener('loadedmetadata', pendingMetadataHandler);
  }
  pendingMetadataHandler = null;
}

function clearReframeFrameUrl() {
  if (reframeFrameUrl) {
    URL.revokeObjectURL(reframeFrameUrl);
    reframeFrameUrl = null;
  }
  reframeEditor?.setBackgroundImageUrl(null);
}

export function resolveBasePresetForClip(clip) {
  const list = store.getState().presets || [];
  const found =
    list.find((p) => p.creator_id === clip?.preset_id) ||
    list.find((p) => p.creator_id === 'default');
  if (found) return JSON.parse(JSON.stringify(found));
  return {
    creator_id: 'default',
    layout_mode: 'auto_adaptive',
    tracking_mode: 'follow_speaker',
    auto_relocate_webcam: true,
    scene_adaptive_layout: true,
    enable_cold_open: false,
    pip_position: 'top_right',
    irl_focus_mode: 'auto',
    no_face_behavior: 'letterbox_blur',
    multi_cam_behavior: 'auto_split',
    camera_stability: 'tripod',
    camera_crop: null,
    camera_2_crop: null,
    gameplay_crop: null,
    subtitle_preset: { margin_v: 280 },
  };
}

function buildReframeDraft(clip, { ignoreOverride = false } = {}) {
  const base = resolveBasePresetForClip(clip);
  const prevMode = base.layout_mode || 'split_screen_preset';
  const ov = (!ignoreOverride && clip?.render_override) || null;
  if (ov) {
    if (ov.layout_mode) base.layout_mode = ov.layout_mode;
    if (ov.tracking_mode) base.tracking_mode = ov.tracking_mode;
    const nextMode = base.layout_mode || 'split_screen_preset';
    const isSingleRegion = SINGLE_REGION_MODES.has(nextMode);
    if (ov.camera_crop !== undefined) {
      base.camera_crop = ov.camera_crop ? { ...ov.camera_crop } : null;
    } else if (isSingleRegion && (!SINGLE_REGION_MODES.has(prevMode) || ov.camera_crop === undefined)) {
      base.camera_crop = null;
    }
    if (ov.camera_2_crop !== undefined) {
      base.camera_2_crop = ov.camera_2_crop ? { ...ov.camera_2_crop } : null;
    } else if (nextMode !== 'dual_cam_split') {
      base.camera_2_crop = null;
    }
    if (ov.gameplay_crop !== undefined) {
      base.gameplay_crop = ov.gameplay_crop ? { ...ov.gameplay_crop } : null;
    } else if (isSingleRegion || nextMode === 'pip_overlay') {
      base.gameplay_crop = null;
    }
    if (ov.pip_position) base.pip_position = ov.pip_position;
    if (ov.irl_focus_mode) base.irl_focus_mode = ov.irl_focus_mode;
    if (ov.no_face_behavior) base.no_face_behavior = ov.no_face_behavior;
    if (ov.multi_cam_behavior) base.multi_cam_behavior = ov.multi_cam_behavior;
    if (ov.camera_stability) base.camera_stability = ov.camera_stability;
    if (typeof ov.auto_relocate_webcam === 'boolean') base.auto_relocate_webcam = ov.auto_relocate_webcam;
    if (typeof ov.scene_adaptive_layout === 'boolean') base.scene_adaptive_layout = ov.scene_adaptive_layout;
    if (typeof ov.enable_cold_open === 'boolean') base.enable_cold_open = ov.enable_cold_open;
    if (typeof ov.subtitle_margin_v === 'number') base.subtitle_margin_v = ov.subtitle_margin_v;
    base.reference_embeddings = Array.isArray(ov.reference_embeddings) ? ov.reference_embeddings : null;
  } else {
    base.reference_embeddings = null;
  }
  base.tracking_mode = base.tracking_mode || 'lock_primary';
  base.pip_position = base.pip_position || 'top_right';
  base.irl_focus_mode = base.irl_focus_mode || 'auto';
  base.no_face_behavior = base.no_face_behavior || 'hold_last';
  base.auto_relocate_webcam = base.auto_relocate_webcam !== false;
  base.scene_adaptive_layout = base.scene_adaptive_layout !== false;
  base.enable_cold_open = base.enable_cold_open !== false;
  const fallbackMarginV = Number(base.subtitle_preset?.margin_v ?? 280);
  base.subtitle_margin_v = Number.isFinite(Number(base.subtitle_margin_v))
    ? Number(base.subtitle_margin_v)
    : fallbackMarginV;
  base.subtitle_preset = {
    ...(base.subtitle_preset || {}),
    margin_v: base.subtitle_margin_v,
  };
  return base;
}

function syncReframeFaceMatches() {
  if (!reframeEditor) return;
  const locked = Array.isArray(reframeDraft?.reference_embeddings) ? reframeDraft.reference_embeddings : [];
  const tagged = reframeFaces.map((face) => {
    const best = locked.reduce(
      (acc, emb) => Math.max(acc, cosineSimilarity(face.embedding, emb)),
      -1
    );
    return { ...face, matched: best >= 0.38 };
  });
  reframeFaces = tagged;
  reframeEditor.setDetectedFaces(reframeFaces, (face) => {
    if (!reframeDraft || !Array.isArray(face?.embedding)) return;
    reframeDraft.reference_embeddings = [face.embedding];
    const lockChip = document.getElementById('reframe-face-lock-chip');
    if (lockChip) {
      lockChip.className = 'badge badge-completed';
      lockChip.textContent = 'Face Re-ID: Streamer Travado';
    }
    syncReframeFaceMatches();
    showToast('Rosto travado para o re-render!', 'success', 2200);
  });
}

function syncReframeControlsFromDraft(clip) {
  if (!reframeDraft) return;
  const layoutSel = document.getElementById('reframe-layout-select');
  const trackSel = document.getElementById('reframe-tracking-select');
  const pipWrap = document.getElementById('reframe-pip-pos-wrap');
  const pipSel = document.getElementById('reframe-pip-pos-select');
  const irlRow = document.getElementById('reframe-irl-options-row');
  const irlFocusSel = document.getElementById('reframe-irl-focus-select');
  const noFaceSel = document.getElementById('reframe-no-face-select');
  const multiCamSel = document.getElementById('reframe-multi-cam-select');
  const stabilitySel = document.getElementById('reframe-stability-select');
  const marginSlider = document.getElementById('reframe-marginv-slider');
  const marginValEl = document.getElementById('reframe-marginv-val');
  const relocChk = document.getElementById('reframe-auto-relocate');
  const dualGpWrap = document.getElementById('reframe-dual-gameplay-wrap');
  const dualGpChk = document.getElementById('reframe-dual-gameplay');
  const adaptChk = document.getElementById('reframe-scene-adaptive');
  const coldOpenChk = document.getElementById('reframe-cold-open');
  const lockChip = document.getElementById('reframe-face-lock-chip');
  const statusBadge = document.getElementById('player-reframe-status-badge');
  const unavailHint = document.getElementById('reframe-unavailable-hint');
  const loadBtn = document.getElementById('reframe-load-frame-btn');
  const detectBtn = document.getElementById('reframe-detect-faces-btn');
  const submitBtn = document.getElementById('reframe-submit-btn');

  const layoutMode = reframeDraft.layout_mode || 'split_screen_preset';
  const isIrlMode = layoutMode === 'irl_adaptive' || layoutMode === 'irl_letterbox_blur';
  const isIrlOrVertical = isIrlMode || layoutMode === 'face_tracking_9_16';
  if (layoutSel) layoutSel.value = layoutMode;
  if (trackSel) trackSel.value = reframeDraft.tracking_mode || 'lock_primary';
  if (pipWrap) pipWrap.hidden = layoutMode !== 'pip_overlay';
  if (pipSel) pipSel.value = reframeDraft.pip_position || 'top_right';
  if (irlRow) irlRow.hidden = !isIrlOrVertical;
  if (irlFocusSel) irlFocusSel.value = reframeDraft.irl_focus_mode || 'auto';
  if (noFaceSel) noFaceSel.value = reframeDraft.no_face_behavior || 'hold_last';
  if (multiCamSel) multiCamSel.value = reframeDraft.multi_cam_behavior || 'hard_cut_speaker';
  if (stabilitySel) stabilitySel.value = reframeDraft.camera_stability || 'smooth';
  const marginV = Number(reframeDraft.subtitle_margin_v ?? reframeDraft.subtitle_preset?.margin_v ?? 280);
  if (marginSlider) {
    marginSlider.value = String(marginV);
    syncRangeSlider(marginSlider);
  }
  if (marginValEl) marginValEl.textContent = String(marginV);
  if (relocChk) {
    relocChk.checked = isIrlMode ? false : reframeDraft.auto_relocate_webcam !== false;
    const relocWrap = relocChk.closest('label');
    if (relocWrap) relocWrap.hidden = isIrlMode;
  }
  if (dualGpWrap) dualGpWrap.hidden = layoutMode !== 'dual_cam_split';
  if (dualGpChk) dualGpChk.checked = Boolean(reframeDraft.gameplay_crop);
  if (adaptChk) adaptChk.checked = reframeDraft.scene_adaptive_layout !== false;
  if (coldOpenChk) coldOpenChk.checked = reframeDraft.enable_cold_open !== false;

  const hasCustomFace = Array.isArray(reframeDraft.reference_embeddings) && reframeDraft.reference_embeddings.length > 0;
  if (lockChip) {
    lockChip.className = hasCustomFace ? 'badge badge-completed' : 'badge badge-neutral';
    lockChip.textContent = hasCustomFace ? 'Face Re-ID: Rosto Travado' : 'Face Re-ID: Padrão do Preset';
  }

  const canRerender = clip?.can_rerender !== false;
  const isBusy = Boolean(clip?.is_rerendering);
  const lockReframe = !canRerender || isBusy || isSubmittingReframe;
  const approveBtn = document.getElementById('player-approve-btn');
  const rejectBtn = document.getElementById('player-reject-btn');
  if (approveBtn) approveBtn.disabled = isBusy || isCurating;
  if (rejectBtn) rejectBtn.disabled = isBusy || isCurating;
  if (unavailHint) unavailHint.hidden = canRerender;
  const reframeControlIds = [
    'reframe-ts-slider',
    'reframe-load-frame-btn',
    'reframe-detect-faces-btn',
    'reframe-coord-target',
    'reframe-crop-x',
    'reframe-crop-y',
    'reframe-crop-w',
    'reframe-crop-h',
    'reframe-layout-select',
    'reframe-tracking-select',
    'reframe-pip-pos-select',
    'reframe-irl-focus-select',
    'reframe-no-face-select',
    'reframe-marginv-slider',
    'reframe-dual-gameplay',
    'reframe-auto-relocate',
    'reframe-scene-adaptive',
    'reframe-cold-open',
    'reframe-reset-btn',
    'reframe-submit-btn',
  ];
  for (const id of reframeControlIds) {
    const el = document.getElementById(id);
    if (!el) continue;
    if (id === 'reframe-load-frame-btn') {
      el.disabled = lockReframe || isLoadingRawFrame;
    } else if (id === 'reframe-detect-faces-btn') {
      el.disabled = lockReframe || isDetectingFaces;
    } else {
      el.disabled = lockReframe;
    }
  }
  const reframeStageEl = document.getElementById('reframe-stage-canvas');
  if (reframeStageEl) {
    reframeStageEl.style.pointerEvents = lockReframe ? 'none' : '';
    reframeStageEl.setAttribute('aria-disabled', lockReframe ? 'true' : 'false');
  }
  const cancelBtn = document.getElementById('reframe-cancel-btn');
  if (cancelBtn) {
    cancelBtn.hidden = !isBusy;
    if (!isBusy) {
      setButtonBusy(cancelBtn, false);
    }
  }
  syncReframeCoordInputs();

  if (statusBadge) {
    if (isBusy) {
      statusBadge.className = 'badge badge-rendering';
      statusBadge.textContent = 'Re-renderizando...';
    } else if (!canRerender) {
      statusBadge.className = 'badge badge-neutral';
      statusBadge.textContent = 'Sem mídia bruta';
    } else if (clip?.render_override) {
      statusBadge.className = 'badge badge-accent';
      statusBadge.textContent = 'Sobrescrito';
    } else {
      statusBadge.className = 'badge badge-neutral';
      statusBadge.textContent = 'Pronto';
    }
  }
  reframeEditor?.render();
}

function renderReframeMetaStrip(clip) {
  const strip = document.getElementById('reframe-meta-strip');
  if (!strip) return;
  const meta = clip?.render_meta;
  if (!meta || typeof meta !== 'object') {
    strip.innerHTML = '<span class="field-help">Sem telemetria de render gravada para este clipe.</span>';
    return;
  }
  const pills = [];
  const modes = Array.isArray(meta.layout_modes_used)
    ? meta.layout_modes_used
    : (meta.layout_mode ? [meta.layout_mode] : []);
  modes.forEach((m) => pills.push(`<span class="metric-chip">${escapeHtml(formatLayoutLabel(m))}</span>`));
  const segCount = meta.scene_segments ?? meta.scenes_count;
  if (typeof segCount === 'number') pills.push(`<span class="metric-chip tabular">${segCount} cena(s)</span>`);
  if (meta.webcam_relocated) pills.push('<span class="metric-chip">Webcam realocada</span>');
  if (typeof meta.primary_lock_ratio === 'number' && meta.primary_lock_ratio > 0) {
    pills.push(`<span class="metric-chip tabular">Face Re-ID ${Math.round(meta.primary_lock_ratio * 100)}%</span>`);
  }
  if (meta.encoder_used) pills.push(`<span class="metric-chip mono">${escapeHtml(meta.encoder_used)}</span>`);
  strip.innerHTML = pills.join('');
}

async function loadClipRawStageFrame(clipId, ts, { invalidateDetect = true } = {}) {
  if (!clipId) return false;
  const seq = ++reframeFrameReqSeq;
  isLoadingRawFrame = true;
  if (invalidateDetect) {
    reframeDetectSeq += 1;
    isDetectingFaces = false;
    const detectBtn = document.getElementById('reframe-detect-faces-btn');
    if (detectBtn) {
      if (detectBtn.dataset.origLabel) detectBtn.textContent = detectBtn.dataset.origLabel;
      detectBtn.disabled =
        activePlayerClip?.can_rerender === false ||
        Boolean(activePlayerClip?.is_rerendering) ||
        isSubmittingReframe;
    }
  }
  reframeFaces = [];
  reframeEditor?.setDetectedFaces([], null);
  const loadBtn = document.getElementById('reframe-load-frame-btn');
  const origLabel = loadBtn?.dataset.origLabel || loadBtn?.textContent?.trim() || 'Carregar';
  if (loadBtn) {
    loadBtn.dataset.origLabel = origLabel;
    loadBtn.disabled = true;
    loadBtn.textContent = 'Carregando…';
  }
  try {
    const blob = await api.getClipRawFrame(clipId, ts);
    if (seq !== reframeFrameReqSeq || activePlayerClip?.id !== clipId) return false;
    clearReframeFrameUrl();
    reframeFaces = [];
    reframeEditor?.setDetectedFaces([], null);
    reframeFrameUrl = URL.createObjectURL(blob);
    reframeEditor?.setBackgroundImageUrl(reframeFrameUrl);
    return true;
  } catch (err) {
    if (seq === reframeFrameReqSeq && activePlayerClip?.id === clipId) {
      showToast(err.message || 'Falha ao carregar frame bruto.', 'error');
    }
    return false;
  } finally {
    if (seq === reframeFrameReqSeq) {
      isLoadingRawFrame = false;
      if (loadBtn) {
        loadBtn.textContent = loadBtn.dataset.origLabel || origLabel;
        loadBtn.disabled =
          activePlayerClip?.can_rerender === false ||
          Boolean(activePlayerClip?.is_rerendering) ||
          isSubmittingReframe;
      }
    }
  }
}

function supportsTopLayerExit() {
  return CSS.supports('transition-behavior', 'allow-discrete') && CSS.supports('overlay', 'auto');
}

function closeDialogSmooth(dlg, returnValue = 'cancel') {
  if (!dlg || !dlg.open) return;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced || supportsTopLayerExit()) {
    dlg.close(returnValue);
    return;
  }
  dlg.dataset.closing = 'true';
  setTimeout(() => {
    delete dlg.dataset.closing;
    if (dlg.open) dlg.close(returnValue);
  }, 160);
}

function serializeReframeDraft(draft) {
  if (!draft) return '';
  return JSON.stringify({
    layout_mode: draft.layout_mode || 'split_screen_preset',
    tracking_mode: draft.tracking_mode || 'lock_primary',
    pip_position: draft.pip_position || 'top_right',
    irl_focus_mode: draft.irl_focus_mode || 'auto',
    no_face_behavior: draft.no_face_behavior || 'hold_last',
    multi_cam_behavior: draft.multi_cam_behavior || 'hard_cut_speaker',
    camera_stability: draft.camera_stability || 'smooth',
    auto_relocate_webcam: draft.auto_relocate_webcam !== false,
    scene_adaptive_layout: draft.scene_adaptive_layout !== false,
    enable_cold_open: draft.enable_cold_open !== false,
    subtitle_margin_v: Number(draft.subtitle_margin_v ?? draft.subtitle_preset?.margin_v ?? 280),
    camera_crop: draft.camera_crop || null,
    camera_2_crop: draft.camera_2_crop || null,
    gameplay_crop: draft.gameplay_crop || null,
    reference_embeddings: Array.isArray(draft.reference_embeddings) ? draft.reference_embeddings : null,
  });
}

function isPlayerMetaDirty() {
  const titleVal = document.getElementById('player-title-text')?.value ?? '';
  const captionVal = document.getElementById('player-caption-text')?.value ?? '';
  return titleVal !== playerOriginalTitle || captionVal !== playerOriginalCaption;
}

function isPlayerReframeDirty() {
  if (!reframeDraft || !reframeOriginalSnapshot) return false;
  return serializeReframeDraft(reframeDraft) !== reframeOriginalSnapshot;
}

async function canDiscardPlayerChanges() {
  const metaDirty = isPlayerMetaDirty();
  const reframeDirty = isPlayerReframeDirty();
  if (!metaDirty && !reframeDirty) return true;
  if (isConfirmingPlayerClose) return false;
  isConfirmingPlayerClose = true;
  try {
    const desc =
      metaDirty && reframeDirty
        ? 'Há alterações não salvas nos metadados e no re-enquadramento do clipe. Deseja descartar?'
        : reframeDirty
          ? 'Há alterações não salvas no re-enquadramento do clipe. Deseja descartar?'
          : 'Há alterações não salvas no clipe. Deseja descartar?';
    return await confirmDialog({
      kicker: 'ALTERAÇÕES PENDENTES',
      title: 'Descartar alterações do clipe?',
      description: desc,
      confirmLabel: 'Descartar',
      cancelLabel: 'Continuar editando',
      danger: true,
    });
  } finally {
    isConfirmingPlayerClose = false;
  }
}

function updatePlayerDirtyState() {
  const titleInput = document.getElementById('player-title-text');
  const captionInput = document.getElementById('player-caption-text');
  const titleCount = document.getElementById('player-title-count');
  const captionCount = document.getElementById('player-caption-count');
  const saveBtn = document.getElementById('player-save-meta-btn');
  const dirtyHint = document.getElementById('player-dirty-hint');

  const tVal = titleInput?.value ?? '';
  const cVal = captionInput?.value ?? '';
  if (titleCount) titleCount.textContent = `${tVal.length}/80`;
  if (captionCount) captionCount.textContent = `${cVal.length}/500`;

  const isDirty = tVal !== playerOriginalTitle || cVal !== playerOriginalCaption;
  if (saveBtn) saveBtn.disabled = !isDirty || isSavingPlayerMeta;
  if (dirtyHint) {
    dirtyHint.textContent = isDirty
      ? 'Alterações pendentes — clique em Salvar alterações'
      : 'Metadados sincronizados com o clipe';
  }
}

function populatePlayerClip(clip, { autoPlay = true, preserveVideo = false, preserveReframe = false, preserveMeta = false } = {}) {
  const keepDirtyInputs = preserveMeta && isPlayerMetaDirty();
  clearPendingMetadataListener(document.getElementById('player-video'));
  activePlayerClip = clip;
  playerOriginalTitle = clip.title_overlay || '';
  playerOriginalCaption = clip.caption_text || '';

  const titleEl = document.getElementById('player-title');
  const metaEl = document.getElementById('player-meta');
  const videoEl = document.getElementById('player-video');
  const durEl = document.getElementById('player-duration');
  const statusEl = document.getElementById('player-status-badge');
  const viralRing = document.getElementById('player-viral-ring');
  const viralVal = document.getElementById('player-viral-val');
  const hookProg = document.getElementById('player-hook-progress');
  const hookVal = document.getElementById('player-hook-val');
  const titleInput = document.getElementById('player-title-text');
  const captionInput = document.getElementById('player-caption-text');
  const tagsHost = document.getElementById('player-hashtags-list');
  const prevBtn = document.getElementById('player-prev-btn');
  const nextBtn = document.getElementById('player-next-btn');

  if (titleEl) titleEl.textContent = clip.title_overlay || `Clipe ${clip.id}`;
  if (metaEl) {
    metaEl.textContent = `${clip.preset_id || 'default'} • ${formatDuration(clip.start_time)} → ${formatDuration(clip.end_time)} • ${formatBytes(clip.file_size_bytes)}`;
  }
  if (durEl) durEl.textContent = `${Number(clip.duration_seconds || 0).toFixed(1)}s`;

  const st = statusBadgeMeta(clip.status);
  if (statusEl) {
    statusEl.className = `badge ${st.cls}`;
    statusEl.innerHTML = `${icon(st.icon, 12)}<span>${escapeHtml(st.label)}</span>`;
  }

  const vScore = Math.max(0, Math.min(100, Math.round(Number(clip.virality_score || 0))));
  setProgressRing(viralRing, vScore, viralVal, String(vScore));

  const hPct = hookPercent(clip.hook_strength);
  if (hookProg) hookProg.value = hPct;
  if (hookVal) hookVal.textContent = `${hPct}%`;

  if (!keepDirtyInputs) {
    if (titleInput) titleInput.value = playerOriginalTitle;
    if (captionInput) captionInput.value = playerOriginalCaption;
  }
  updatePlayerDirtyState();

  const tags = Array.isArray(clip.hashtags) ? clip.hashtags : [];
  if (tagsHost) {
    tagsHost.innerHTML = tags.length
      ? tags.map((t) => `<span class="hashtag-pill">${escapeHtml(t)}</span>`).join('')
      : '<span class="field-help">Sem hashtags geradas para este clipe.</span>';
  }

  const idx = activeClipsList.findIndex((c) => c.id === clip.id);
  const hasNav = activeClipsList.length > 1 && idx >= 0;
  if (prevBtn) prevBtn.disabled = !hasNav || idx <= 0;
  if (nextBtn) nextBtn.disabled = !hasNav || idx >= activeClipsList.length - 1;
  const approveEl = document.getElementById('player-approve-btn');
  const rejectEl = document.getElementById('player-reject-btn');
  if (approveEl) approveEl.disabled = Boolean(clip.is_rerendering) || isCurating;
  if (rejectEl) rejectEl.disabled = Boolean(clip.is_rerendering) || isCurating;

  if (videoEl) {
    if (clip.file_exists === false) {
      videoEl.pause();
      videoEl.removeAttribute('src');
      videoEl.load();
      setPlayerVideoError('Arquivo .mp4 não encontrado no disco. Re-renderize ou verifique a pasta de saída.');
      syncPlayerPlayButton(videoEl);
    } else {
      setPlayerVideoError('');
      if (!preserveVideo || videoEl.getAttribute('src') !== clip.media_url) {
        videoEl.src = clip.media_url;
        if (autoPlay) videoEl.play().catch(() => {});
      }
      syncPlayerPlayButton(videoEl);
    }
  }

  let shouldLoadRawFrame = false;
  let initialRawFrameTs = 1;
  if (!preserveReframe) {
    reframeDraft = buildReframeDraft(clip);
    reframeOriginalSnapshot = serializeReframeDraft(reframeDraft);
    resetReframeAsyncState();
    clearReframeFrameUrl();
    const tsSlider = document.getElementById('reframe-ts-slider');
    const tsVal = document.getElementById('reframe-ts-val');
    if (tsSlider) {
      const maxSec = Math.max(5, Math.floor(Number(clip.duration_seconds || 30)));
      const initTs = Math.min(maxSec, Math.max(0.5, Number((maxSec * 0.25).toFixed(1))));
      tsSlider.max = String(maxSec);
      tsSlider.value = String(initTs);
      syncRangeSlider(tsSlider);
      if (tsVal) tsVal.textContent = `${initTs.toFixed(1)}s`;
    }
    const drawer = document.getElementById('player-reframe-drawer');
    if (drawer?.open && clip.can_rerender !== false && !clip.is_rerendering) {
      shouldLoadRawFrame = true;
      initialRawFrameTs = Number(tsSlider?.value || 1);
    }
  }
  renderReframeMetaStrip(clip);
  syncReframeControlsFromDraft(clip);
  if (shouldLoadRawFrame) {
    loadClipRawStageFrame(clip.id, initialRawFrameTs);
  }
}

export function setupDialogs() {
  ensureSliderTracking();
  ensureToastFocusTracking();

  const playerDlg = document.getElementById('clip-player-dialog');
  const playerVideo = document.getElementById('player-video');

  document.addEventListener('click', async (ev) => {
    const closer = ev.target instanceof Element ? ev.target.closest('[data-dialog-close]') : null;
    if (closer) {
      const dlg = closer.closest('dialog');
      if (dlg && dlg.open) {
        if (dlg === playerDlg && !(await canDiscardPlayerChanges())) return;
        closeDialogSmooth(dlg, 'cancel');
      }
    }
  });

  // Fallback de clique no backdrop quando `closedby="any"` não é nativo
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    document.querySelectorAll('dialog.modal-dialog').forEach((dlg) => {
      dlg.addEventListener('click', async (ev) => {
        if (ev.target !== dlg) return;
        const rect = dlg.getBoundingClientRect();
        const outside = ev.clientX < rect.left || ev.clientX > rect.right || ev.clientY < rect.top || ev.clientY > rect.bottom;
        if (outside) {
          if (dlg === playerDlg && !(await canDiscardPlayerChanges())) return;
          closeDialogSmooth(dlg, 'cancel');
        }
      });
    });
  }

  const reframeDrawer = document.getElementById('player-reframe-drawer');
  const reframeStage = document.getElementById('reframe-stage-canvas');
  const reframePreview = document.getElementById('reframe-preview-canvas');

  if (reframeStage && reframePreview && !reframeEditor) {
    reframeEditor = createCropEditor({
      stageCanvas: reframeStage,
      previewCanvas: reframePreview,
      getPreset: () => reframeDraft,
      onCropChanged: (target, box) => {
        if (!reframeDraft) return;
        if (target === 'camera') reframeDraft.camera_crop = box;
        else if (target === 'camera2') reframeDraft.camera_2_crop = box;
        else reframeDraft.gameplay_crop = box;
        reframeCoordTarget = target;
        syncReframeCoordInputs();
      },
    });
  }

  const coordTargetSel = document.getElementById('reframe-coord-target');
  coordTargetSel?.addEventListener('change', (ev) => {
    reframeCoordTarget = ev.target.value || 'camera';
    syncReframeCoordInputs();
  });

  const applyReframeCoordInputs = (normalizeDom = false) => {
    if (!reframeDraft) return;
    const validTargets = getAvailableReframeTargets(reframeDraft);
    const tgt = validTargets.includes(reframeCoordTarget) ? reframeCoordTarget : 'camera';
    const propKey = reframePropForTarget(tgt);
    const prev = reframeDraft[propKey] || getDefaultReframeBox(tgt, reframeDraft.layout_mode);
    const width = clampEven(document.getElementById('reframe-crop-w')?.value, 120, 1920, prev.width);
    const height = clampEven(document.getElementById('reframe-crop-h')?.value, 120, 1080, prev.height);
    const x = clampEven(document.getElementById('reframe-crop-x')?.value, 0, Math.max(0, 1920 - width), prev.x);
    const y = clampEven(document.getElementById('reframe-crop-y')?.value, 0, Math.max(0, 1080 - height), prev.y);
    reframeDraft[propKey] = { x, y, width, height };
    if (normalizeDom) syncReframeCoordInputs();
    reframeEditor?.render();
  };

  ['reframe-crop-x', 'reframe-crop-y', 'reframe-crop-w', 'reframe-crop-h'].forEach((id) => {
    const inp = document.getElementById(id);
    inp?.addEventListener('input', () => {
      reframeCoordsDirty = true;
      applyReframeCoordInputs(false);
    });
    inp?.addEventListener('change', () => {
      reframeCoordsDirty = true;
      applyReframeCoordInputs(true);
    });
    inp?.addEventListener('blur', () => {
      if (!reframeCoordsDirty) return;
      applyReframeCoordInputs(true);
    });
  });

  if (playerVideo) {
    playerVideo.addEventListener('play', () => syncPlayerPlayButton(playerVideo));
    playerVideo.addEventListener('pause', () => syncPlayerPlayButton(playerVideo));
    playerVideo.addEventListener('ended', () => syncPlayerPlayButton(playerVideo));
    playerVideo.addEventListener('loadeddata', () => {
      if (playerDlg?.open && activePlayerClip?.file_exists !== false) {
        setPlayerVideoError('');
        syncPlayerPlayButton(playerVideo);
      }
    });
    playerVideo.addEventListener('error', () => {
      if (!playerDlg?.open || !activePlayerClip || !playerVideo.getAttribute('src')) return;
      setPlayerVideoError('Não foi possível reproduzir este clipe (.mp4 ausente ou formato incompatível).');
      syncPlayerPlayButton(playerVideo);
    });
  }

  reframeDrawer?.addEventListener('toggle', () => {
    if (!reframeDrawer.open || !activePlayerClip) return;
    reframeEditor?.render();
    if (!reframeFrameUrl && activePlayerClip.can_rerender !== false && !activePlayerClip.is_rerendering) {
      const ts = Number(document.getElementById('reframe-ts-slider')?.value || 1);
      loadClipRawStageFrame(activePlayerClip.id, ts);
    }
  });

  const tsSlider = document.getElementById('reframe-ts-slider');
  const tsValEl = document.getElementById('reframe-ts-val');
  tsSlider?.addEventListener('input', () => {
    if (tsValEl) tsValEl.textContent = `${Number(tsSlider.value || 0).toFixed(1)}s`;
    reframeDetectSeq += 1;
    isDetectingFaces = false;
    reframeFaces = [];
    reframeEditor?.setDetectedFaces([], null);
    const detectBtn = document.getElementById('reframe-detect-faces-btn');
    if (detectBtn) {
      if (detectBtn.dataset.origLabel) detectBtn.textContent = detectBtn.dataset.origLabel;
      detectBtn.disabled =
        activePlayerClip?.can_rerender === false ||
        Boolean(activePlayerClip?.is_rerendering) ||
        isSubmittingReframe;
    }
  });
  tsSlider?.addEventListener('change', () => {
    if (activePlayerClip && activePlayerClip.can_rerender !== false && !activePlayerClip.is_rerendering) {
      loadClipRawStageFrame(activePlayerClip.id, Number(tsSlider.value || 1));
    }
  });

  document.getElementById('reframe-load-frame-btn')?.addEventListener('click', () => {
    if (!activePlayerClip || activePlayerClip.is_rerendering || isLoadingRawFrame) return;
    loadClipRawStageFrame(activePlayerClip.id, Number(tsSlider?.value || 1));
  });

  document.getElementById('reframe-detect-faces-btn')?.addEventListener('click', async () => {
    if (!activePlayerClip || activePlayerClip.is_rerendering || isDetectingFaces) return;
    const clipId = activePlayerClip.id;
    const detectSeq = ++reframeDetectSeq;
    isDetectingFaces = true;
    const ts = Number(tsSlider?.value || 1);
    const btn = document.getElementById('reframe-detect-faces-btn');
    const origLabel = btn?.dataset.origLabel || btn?.textContent?.trim() || 'Detectar Rostos';
    if (btn) {
      btn.dataset.origLabel = origLabel;
      btn.disabled = true;
      btn.textContent = 'Detectando…';
    }
    try {
      const ok = await loadClipRawStageFrame(clipId, ts, { invalidateDetect: false });
      if (!ok || detectSeq !== reframeDetectSeq || activePlayerClip?.id !== clipId) return;
      const res = await api.detectClipFaces(clipId, ts);
      if (detectSeq !== reframeDetectSeq || activePlayerClip?.id !== clipId) return;
      reframeFaces = Array.isArray(res?.faces) ? res.faces : [];
      syncReframeFaceMatches();
      showToast(
        reframeFaces.length
          ? `${reframeFaces.length} rosto(s) detectado(s). Clique em um anel para travar.`
          : 'Nenhum rosto encontrado neste quadro.',
        reframeFaces.length ? 'success' : 'info',
        2600
      );
    } catch (err) {
      if (detectSeq === reframeDetectSeq && activePlayerClip?.id === clipId) {
        showToast(err.message || 'Falha ao detectar rostos no clipe.', 'error');
      }
    } finally {
      if (detectSeq === reframeDetectSeq) {
        isDetectingFaces = false;
        if (btn) {
          btn.textContent = btn.dataset.origLabel || origLabel;
          btn.disabled =
            activePlayerClip?.can_rerender === false ||
            Boolean(activePlayerClip?.is_rerendering) ||
            isSubmittingReframe;
        }
      }
    }
  });

  document.getElementById('reframe-layout-select')?.addEventListener('change', (ev) => {
    if (!reframeDraft) return;
    const prevMode = reframeDraft.layout_mode;
    const nextMode = ev.target.value;
    const wasMultiRegion = !SINGLE_REGION_MODES.has(prevMode);
    reframeDraft.layout_mode = nextMode;
    if ((nextMode === 'split_screen_preset' || nextMode === 'auto_adaptive') && !reframeDraft.gameplay_crop) {
      reframeDraft.gameplay_crop = { x: 474, y: 0, width: 972, height: 1080 };
    }
    if (nextMode === 'dual_cam_split' && !reframeDraft.camera_2_crop) {
      reframeDraft.camera_2_crop = { x: 1080, y: 180, width: 720, height: 720 };
    }
    if (nextMode !== 'dual_cam_split') {
      reframeDraft.camera_2_crop = null;
    }
    if (nextMode === 'pip_overlay') {
      reframeDraft.gameplay_crop = null;
    }
    if (nextMode === 'irl_adaptive') {
      reframeDraft.gameplay_crop = null;
      reframeDraft.auto_relocate_webcam = false;
      if (wasMultiRegion || prevMode !== 'irl_adaptive') {
        reframeDraft.camera_crop = null;
      }
    } else if (nextMode === 'irl_letterbox_blur') {
      reframeDraft.gameplay_crop = null;
      reframeDraft.auto_relocate_webcam = false;
      reframeDraft.camera_crop = null;
    } else if (nextMode === 'face_tracking_9_16') {
      reframeDraft.gameplay_crop = null;
      if (wasMultiRegion || prevMode !== 'face_tracking_9_16') {
        reframeDraft.camera_crop = null;
      }
    } else if (!reframeDraft.camera_crop) {
      if (nextMode === 'pip_overlay') {
        reframeDraft.camera_crop = { x: 1380, y: 40, width: 480, height: 360 };
      } else if (nextMode === 'dual_cam_split') {
        reframeDraft.camera_crop = { x: 120, y: 180, width: 720, height: 720 };
      } else {
        reframeDraft.camera_crop = { x: 1380, y: 600, width: 480, height: 320 };
      }
    }
    syncReframeControlsFromDraft(activePlayerClip);
  });

  document.getElementById('reframe-tracking-select')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.tracking_mode = ev.target.value;
  });
  document.getElementById('reframe-pip-pos-select')?.addEventListener('change', (ev) => {
    if (!reframeDraft) return;
    reframeDraft.pip_position = ev.target.value;
    reframeEditor?.render();
  });
  document.getElementById('reframe-irl-focus-select')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.irl_focus_mode = ev.target.value;
  });
  document.getElementById('reframe-no-face-select')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.no_face_behavior = ev.target.value;
  });
  document.getElementById('reframe-multi-cam-select')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.multi_cam_behavior = ev.target.value;
  });
  document.getElementById('reframe-stability-select')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.camera_stability = ev.target.value;
  });
  document.getElementById('reframe-marginv-slider')?.addEventListener('input', (ev) => {
    if (!reframeDraft) return;
    const val = Math.round(Number(ev.target.value) || 280);
    reframeDraft.subtitle_margin_v = val;
    reframeDraft.subtitle_preset = { ...(reframeDraft.subtitle_preset || {}), margin_v: val };
    const valEl = document.getElementById('reframe-marginv-val');
    if (valEl) valEl.textContent = String(val);
    reframeEditor?.render();
  });
  document.getElementById('reframe-dual-gameplay')?.addEventListener('change', (ev) => {
    if (!reframeDraft) return;
    if (ev.target.checked) {
      reframeDraft.gameplay_crop = reframeDraft.gameplay_crop || { x: 474, y: 0, width: 972, height: 1080 };
    } else {
      reframeDraft.gameplay_crop = null;
    }
    syncReframeControlsFromDraft(activePlayerClip);
  });
  document.getElementById('reframe-auto-relocate')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.auto_relocate_webcam = ev.target.checked;
  });
  document.getElementById('reframe-scene-adaptive')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.scene_adaptive_layout = ev.target.checked;
  });
  document.getElementById('reframe-cold-open')?.addEventListener('change', (ev) => {
    if (reframeDraft) reframeDraft.enable_cold_open = ev.target.checked;
  });

  document.getElementById('reframe-reset-btn')?.addEventListener('click', () => {
    if (!activePlayerClip) return;
    reframeDraft = buildReframeDraft(activePlayerClip, { ignoreOverride: true });
    syncReframeControlsFromDraft(activePlayerClip);
    syncReframeFaceMatches();
    showToast('Parâmetros restaurados para o preset original.', 'info', 2200);
  });

  document.getElementById('reframe-submit-btn')?.addEventListener('click', async () => {
    if (!activePlayerClip || !reframeDraft || isSubmittingReframe) return;
    const mode = reframeDraft.layout_mode || 'split_screen_preset';
    const isCameraOnly =
      mode === 'face_tracking_9_16' ||
      mode === 'pip_overlay' ||
      mode === 'irl_adaptive' ||
      mode === 'irl_letterbox_blur';
    const isIrlMode = mode === 'irl_adaptive' || mode === 'irl_letterbox_blur';
    const isIrlOrVertical = isIrlMode || mode === 'face_tracking_9_16';
    const marginVVal = Math.round(
      Number(reframeDraft.subtitle_margin_v ?? reframeDraft.subtitle_preset?.margin_v ?? 280)
    );
    const overridePayload = {
      layout_mode: mode,
      tracking_mode: reframeDraft.tracking_mode || 'lock_primary',
      camera_crop: reframeDraft.camera_crop || null,
      camera_2_crop: mode === 'dual_cam_split' ? reframeDraft.camera_2_crop || null : null,
      gameplay_crop: isCameraOnly ? null : reframeDraft.gameplay_crop || null,
      pip_position: mode === 'pip_overlay' ? reframeDraft.pip_position || 'top_right' : null,
      auto_relocate_webcam: isIrlMode ? false : Boolean(reframeDraft.auto_relocate_webcam),
      scene_adaptive_layout: Boolean(reframeDraft.scene_adaptive_layout),
      enable_cold_open: reframeDraft.enable_cold_open !== false,
      subtitle_margin_v: marginVVal,
      ...(isIrlOrVertical && reframeDraft.irl_focus_mode ? { irl_focus_mode: reframeDraft.irl_focus_mode } : {}),
      ...(isIrlOrVertical && reframeDraft.no_face_behavior ? { no_face_behavior: reframeDraft.no_face_behavior } : {}),
      ...(reframeDraft.multi_cam_behavior ? { multi_cam_behavior: reframeDraft.multi_cam_behavior } : {}),
      ...(reframeDraft.camera_stability ? { camera_stability: reframeDraft.camera_stability } : {}),
      ...(Array.isArray(reframeDraft.reference_embeddings)
        ? { reference_embeddings: reframeDraft.reference_embeddings }
        : {}),
    };
    const clipId = activePlayerClip.id;
    const submitBtn = document.getElementById('reframe-submit-btn');
    isSubmittingReframe = true;
    setButtonBusy(submitBtn, true, 'Iniciando…');
    try {
      await api.rerenderClip(clipId, overridePayload);
      const listIdx = activeClipsList.findIndex((c) => c.id === clipId);
      if (listIdx >= 0) {
        activeClipsList[listIdx] = { ...activeClipsList[listIdx], is_rerendering: true };
      }
      if (playerDlg?.open && activePlayerClip?.id === clipId) {
        activePlayerClip = { ...activePlayerClip, is_rerendering: true };
        reframeOriginalSnapshot = serializeReframeDraft(reframeDraft);
      }
      showToast('Re-renderização iniciada em segundo plano!', 'info', 2600);
    } catch (err) {
      showToast(err.message || 'Não foi possível iniciar re-renderização.', 'error');
    } finally {
      isSubmittingReframe = false;
      const currentLock = !(
        playerDlg?.open &&
        activePlayerClip &&
        activePlayerClip.can_rerender !== false &&
        !activePlayerClip.is_rerendering
      );
      setButtonBusy(submitBtn, false, '', { keepDisabled: currentLock });
      if (playerDlg?.open && activePlayerClip) {
        syncReframeControlsFromDraft(activePlayerClip);
      }
    }
  });

  document.getElementById('reframe-cancel-btn')?.addEventListener('click', async () => {
    if (!activePlayerClip || !activePlayerClip.is_rerendering) return;
    const clipId = activePlayerClip.id;
    const jobId = activePlayerClip.job_id;
    const cancelBtn = document.getElementById('reframe-cancel-btn');
    setButtonBusy(cancelBtn, true, 'Cancelando…');
    clearReframeCancelFallback();
    try {
      await api.cancelRerenderClip(clipId);
      showToast('Solicitação de cancelamento enviada.', 'info', 2600);
      reframeCancelFallbackTimer = setTimeout(async () => {
        reframeCancelFallbackTimer = null;
        if (!playerDlg?.open || activePlayerClip?.id !== clipId || !activePlayerClip?.is_rerendering) {
          return;
        }
        try {
          const res = await api.listClips({ jobId: jobId || '' });
          const latest = (res?.clips || []).find((c) => c.id === clipId);
          if (latest && playerDlg?.open && activePlayerClip?.id === clipId) {
            const listIdx = activeClipsList.findIndex((c) => c.id === clipId);
            if (listIdx >= 0) activeClipsList[listIdx] = latest;
            activePlayerClip = latest;
            setButtonBusy(cancelBtn, false);
            syncReframeControlsFromDraft(activePlayerClip);
          } else if (playerDlg?.open && activePlayerClip?.id === clipId) {
            setButtonBusy(cancelBtn, false);
          }
        } catch {
          if (playerDlg?.open && activePlayerClip?.id === clipId) {
            setButtonBusy(cancelBtn, false);
          }
        }
      }, 4500);
    } catch (err) {
      clearReframeCancelFallback();
      setButtonBusy(cancelBtn, false);
      showToast(err.message || 'Não foi possível cancelar a re-renderização.', 'error');
    }
  });

  store.on('clip_rerendering', (ev) => {
    const cid = ev?.id || ev?.clip_id;
    if (!cid) return;
    const listIdx = activeClipsList.findIndex((c) => c.id === cid);
    if (listIdx >= 0) {
      activeClipsList[listIdx] = { ...activeClipsList[listIdx], is_rerendering: true };
    }
    if (!activePlayerClip || activePlayerClip.id !== cid) return;
    activePlayerClip.is_rerendering = true;
    syncReframeControlsFromDraft(activePlayerClip);
  });

  store.on('clip_rerender_failed', (ev) => {
    const cid = ev?.id || ev?.clip_id;
    if (!cid) return;
    const listIdx = activeClipsList.findIndex((c) => c.id === cid);
    if (listIdx >= 0) {
      activeClipsList[listIdx] = { ...activeClipsList[listIdx], is_rerendering: false };
    }
    if (!activePlayerClip || activePlayerClip.id !== cid) return;
    clearReframeCancelFallback();
    activePlayerClip.is_rerendering = false;
    syncReframeControlsFromDraft(activePlayerClip);
  });

  store.on('clip_rerender_cancelled', (ev) => {
    const cid = ev?.id || ev?.clip_id;
    if (!cid) return;
    const listIdx = activeClipsList.findIndex((c) => c.id === cid);
    if (listIdx >= 0) {
      activeClipsList[listIdx] = { ...activeClipsList[listIdx], is_rerendering: false };
    }
    if (!activePlayerClip || activePlayerClip.id !== cid) return;
    clearReframeCancelFallback();
    activePlayerClip.is_rerendering = false;
    syncReframeControlsFromDraft(activePlayerClip);
  });

  store.on('clip_updated', (updated) => {
    if (!updated?.id) return;
    const listIdx = activeClipsList.findIndex((c) => c.id === updated.id);
    if (listIdx >= 0) activeClipsList[listIdx] = updated;
    if (!activePlayerClip || activePlayerClip.id !== updated.id) return;
    clearReframeCancelFallback();
    const wasRerendering = Boolean(activePlayerClip.is_rerendering);
    const mediaChanged = updated.media_url && updated.media_url !== activePlayerClip.media_url;
    const titleInput = document.getElementById('player-title-text');
    const captionInput = document.getElementById('player-caption-text');
    const titleDirty = titleInput ? titleInput.value !== playerOriginalTitle : false;
    const captionDirty = captionInput ? captionInput.value !== playerOriginalCaption : false;

    activePlayerClip = updated;
    playerOriginalTitle = updated.title_overlay || '';
    playerOriginalCaption = updated.caption_text || '';
    if (titleInput && !titleDirty) titleInput.value = playerOriginalTitle;
    if (captionInput && !captionDirty) captionInput.value = playerOriginalCaption;
    updatePlayerDirtyState();

    const titleEl = document.getElementById('player-title');
    if (titleEl) titleEl.textContent = updated.title_overlay || `Clipe ${updated.id}`;
    const metaEl = document.getElementById('player-meta');
    if (metaEl) {
      metaEl.textContent = `${updated.preset_id || 'default'} • ${formatDuration(updated.start_time)} → ${formatDuration(updated.end_time)} • ${formatBytes(updated.file_size_bytes)}`;
    }
    const durEl = document.getElementById('player-duration');
    if (durEl) durEl.textContent = `${Number(updated.duration_seconds || 0).toFixed(1)}s`;
    const statusEl = document.getElementById('player-status-badge');
    if (statusEl) {
      const st = statusBadgeMeta(updated.status);
      statusEl.className = `badge ${st.cls}`;
      statusEl.innerHTML = `${icon(st.icon, 12)}<span>${escapeHtml(st.label)}</span>`;
    }
    const viralRing = document.getElementById('player-viral-ring');
    const viralVal = document.getElementById('player-viral-val');
    const vScore = Math.max(0, Math.min(100, Math.round(Number(updated.virality_score || 0))));
    setProgressRing(viralRing, vScore, viralVal, String(vScore));
    const hookProg = document.getElementById('player-hook-progress');
    const hookVal = document.getElementById('player-hook-val');
    const hPct = hookPercent(updated.hook_strength);
    if (hookProg) hookProg.value = hPct;
    if (hookVal) hookVal.textContent = `${hPct}%`;
    const tagsHost = document.getElementById('player-hashtags-list');
    const tags = Array.isArray(updated.hashtags) ? updated.hashtags : [];
    if (tagsHost) {
      tagsHost.innerHTML = tags.length
        ? tags.map((t) => `<span class="hashtag-pill">${escapeHtml(t)}</span>`).join('')
        : '<span class="field-help">Sem hashtags geradas para este clipe.</span>';
    }
    renderReframeMetaStrip(updated);
    syncReframeControlsFromDraft(updated);
    if (playerVideo) {
      if (updated.file_exists === false) {
        clearPendingMetadataListener(playerVideo);
        playerVideo.pause();
        playerVideo.removeAttribute('src');
        playerVideo.load();
        setPlayerVideoError('Arquivo .mp4 não encontrado no disco. Re-renderize ou verifique a pasta de saída.');
        syncPlayerPlayButton(playerVideo);
      } else if (mediaChanged) {
        setPlayerVideoError('');
        const prevTime = Number(playerVideo.currentTime || 0);
        const wasPaused = playerVideo.paused;
        clearPendingMetadataListener(playerVideo);
        const clipIdForSeek = updated.id;
        pendingMetadataHandler = () => {
          pendingMetadataHandler = null;
          if (!playerDlg?.open || activePlayerClip?.id !== clipIdForSeek) return;
          if (Number.isFinite(prevTime) && prevTime > 0 && prevTime < (playerVideo.duration || 9999)) {
            playerVideo.currentTime = prevTime;
          }
          if (!wasPaused) playerVideo.play().catch(() => {});
          syncPlayerPlayButton(playerVideo);
        };
        playerVideo.addEventListener('loadedmetadata', pendingMetadataHandler, { once: true });
        playerVideo.src = updated.media_url;
        playerVideo.load();
      }
    }
    if (wasRerendering && !updated.is_rerendering) {
      showToast('Clipe re-renderizado com sucesso!', 'success', 3000);
      onPlayerClipUpdated?.(updated);
    }
  });

  if (playerDlg && playerVideo) {
    playerDlg.addEventListener('close', () => {
      clearPendingMetadataListener(playerVideo);
      playerVideo.pause();
      playerVideo.removeAttribute('src');
      playerVideo.load();
      setPlayerVideoError('');
      syncPlayerPlayButton(playerVideo);
      clearReframeFrameUrl();
      resetReframeAsyncState();
      if (reframeDrawer) reframeDrawer.open = false;
      activePlayerClip = null;
      activeClipsList = [];
      onPlayerClipUpdated = null;
      reframeDraft = null;
      reframeOriginalSnapshot = '';
      reframeCoordsDirty = false;
      reframeCoordTarget = 'camera';
    });
  }

  const titleInput = document.getElementById('player-title-text');
  const captionInput = document.getElementById('player-caption-text');
  titleInput?.addEventListener('input', updatePlayerDirtyState);
  captionInput?.addEventListener('input', updatePlayerDirtyState);

  const editForm = document.getElementById('player-edit-form');
  editForm?.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (!activePlayerClip || isSavingPlayerMeta) return;
    const clipId = activePlayerClip.id;
    const saveBtn = document.getElementById('player-save-meta-btn');
    isSavingPlayerMeta = true;
    setButtonBusy(saveBtn, true, 'Salvando…');
    try {
      const updated = await api.updateClip(clipId, {
        title_overlay: titleInput?.value.trim() ?? '',
        caption_text: captionInput?.value.trim() ?? '',
      });
      const listIdx = activeClipsList.findIndex((c) => c.id === updated.id);
      if (listIdx >= 0) activeClipsList[listIdx] = updated;
      if (playerDlg?.open && activePlayerClip?.id === clipId) {
        populatePlayerClip(updated, { autoPlay: false, preserveVideo: true, preserveReframe: true });
      }
      showToast('Metadados do clipe salvos!', 'success', 2600);
      onPlayerClipUpdated?.(updated);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      isSavingPlayerMeta = false;
      setButtonBusy(saveBtn, false, '', { keepDisabled: true });
      if (playerDlg?.open && activePlayerClip) {
        updatePlayerDirtyState();
      }
    }
  });

  document.getElementById('player-copy-tags-btn')?.addEventListener('click', async () => {
    if (!activePlayerClip) return;
    const joined = (activePlayerClip.hashtags || []).join(' ');
    await copyPlainText(joined);
  });

  const approveBtn = document.getElementById('player-approve-btn');
  const rejectBtn = document.getElementById('player-reject-btn');
  const revealBtn = document.getElementById('player-reveal-btn');

  const curate = async (nextStatus) => {
    if (isCurating || !activePlayerClip || activePlayerClip.is_rerendering) return;
    isCurating = true;
    const clipId = activePlayerClip.id;
    if (approveBtn) approveBtn.disabled = true;
    if (rejectBtn) rejectBtn.disabled = true;
    try {
      const updated = await api.updateClip(clipId, { status: nextStatus });
      const listIdx = activeClipsList.findIndex((c) => c.id === updated.id);
      if (listIdx >= 0) activeClipsList[listIdx] = updated;
      if (playerDlg?.open && activePlayerClip?.id === clipId) {
        populatePlayerClip(updated, { autoPlay: false, preserveVideo: true, preserveReframe: true, preserveMeta: true });
      }
      showToast(
        nextStatus === 'APPROVED' ? 'Clipe marcado como aprovado!' : 'Clipe marcado como rejeitado.',
        nextStatus === 'APPROVED' ? 'success' : 'info',
        2600
      );
      onPlayerClipUpdated?.(updated);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      isCurating = false;
      const disableActions = Boolean(activePlayerClip?.is_rerendering);
      if (approveBtn) approveBtn.disabled = disableActions;
      if (rejectBtn) rejectBtn.disabled = disableActions;
    }
  };

  const navigateClip = async (delta) => {
    if (!activePlayerClip || activeClipsList.length < 2) return;
    const currentId = activePlayerClip.id;
    const idx = activeClipsList.findIndex((c) => c.id === currentId);
    const next = activeClipsList[idx + delta];
    if (!next) return;
    if (!(await canDiscardPlayerChanges())) return;
    if (!playerDlg?.open || activePlayerClip?.id !== currentId) return;
    const latestIdx = activeClipsList.findIndex((c) => c.id === currentId);
    const latestNext = activeClipsList[latestIdx + delta];
    if (!latestNext) return;
    populatePlayerClip(latestNext, { autoPlay: true });
  };

  approveBtn?.addEventListener('click', () => curate('APPROVED'));
  rejectBtn?.addEventListener('click', () => curate('REJECTED'));
  revealBtn?.addEventListener('click', async () => {
    if (!activePlayerClip || revealBtn.disabled) return;
    const clipId = activePlayerClip.id;
    revealBtn.disabled = true;
    try {
      await api.revealClip(clipId);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      if (revealBtn.isConnected) revealBtn.disabled = false;
    }
  });

  document.getElementById('player-prev-btn')?.addEventListener('click', () => navigateClip(-1));
  document.getElementById('player-next-btn')?.addEventListener('click', () => navigateClip(1));
  document.getElementById('player-rw-btn')?.addEventListener('click', () => {
    if (playerVideo) playerVideo.currentTime = Math.max(0, (playerVideo.currentTime || 0) - 5);
  });
  document.getElementById('player-ff-btn')?.addEventListener('click', () => {
    if (playerVideo) playerVideo.currentTime = Math.min(playerVideo.duration || 9999, (playerVideo.currentTime || 0) + 5);
  });
  document.getElementById('player-play-btn')?.addEventListener('click', () => {
    if (!playerVideo) return;
    if (playerVideo.paused) playerVideo.play().catch(() => {});
    else playerVideo.pause();
  });

  playerDlg?.addEventListener('cancel', async (ev) => {
    if (!isPlayerMetaDirty() && !isPlayerReframeDirty()) return;
    ev.preventDefault();
    if (await canDiscardPlayerChanges()) {
      closeDialogSmooth(playerDlg, 'cancel');
    }
  });

  playerDlg?.addEventListener('keydown', (ev) => {
    if (!activePlayerClip || ev.repeat) return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.target === playerVideo) return;
    if (ev.target instanceof Element && ev.target.closest('input, textarea, select, [contenteditable="true"]')) {
      return;
    }
    if (ev.code === 'Space' && ev.target instanceof Element && ev.target.closest('button, summary, a[href]')) {
      return;
    }
    const k = ev.key.toLowerCase();
    if (ev.code === 'Space' || k === 'k') {
      ev.preventDefault();
      if (playerVideo?.paused) playerVideo.play().catch(() => {});
      else playerVideo?.pause();
    } else if (k === 'j') {
      ev.preventDefault();
      if (playerVideo) playerVideo.currentTime = Math.max(0, (playerVideo.currentTime || 0) - 5);
    } else if (k === 'l') {
      ev.preventDefault();
      if (playerVideo) playerVideo.currentTime = Math.min(playerVideo.duration || 9999, (playerVideo.currentTime || 0) + 5);
    } else if (k === 'a') {
      ev.preventDefault();
      curate('APPROVED');
    } else if (k === 'r') {
      ev.preventDefault();
      curate('REJECTED');
    } else if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      navigateClip(-1);
    } else if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      navigateClip(1);
    }
  });
}

export function openClipPlayerModal(clip, { clipsList = [], onUpdated = null } = {}) {
  const dlg = document.getElementById('clip-player-dialog');
  if (!dlg || !clip) return;
  activeClipsList = Array.isArray(clipsList) && clipsList.length ? [...clipsList] : [clip];
  onPlayerClipUpdated = onUpdated;

  populatePlayerClip(clip, { autoPlay: true });
  if (!dlg.open) dlg.showModal();
  const focusBtn = !document.getElementById('player-play-btn')?.disabled
    ? document.getElementById('player-play-btn')
    : dlg.querySelector('[data-dialog-close]');
  focusBtn?.focus({ preventScroll: true });
}

export function confirmDeleteJob(job) {
  return new Promise((resolve) => {
    const dlg = document.getElementById('delete-job-dialog');
    const desc = document.getElementById('delete-job-desc');
    const chk = document.getElementById('delete-job-clips-check');
    if (!dlg || dlg.open) {
      resolve({ confirmed: false, deleteClips: false });
      return;
    }

    if (desc) {
      desc.textContent = `Excluir o job ${job.id} (${shortSourceLabel(job.source_url)}) e sua pasta temporária de trabalho? Esta ação não pode ser desfeita.`;
    }
    if (chk) chk.checked = false;
    // Reset returnValue BEFORE showModal so form submit reads "confirm" vs "cancel" accurately
    dlg.returnValue = '';

    const onClose = () => {
      const confirmed = dlg.returnValue === 'confirm';
      const deleteClips = Boolean(chk?.checked);
      dlg.returnValue = '';
      resolve({ confirmed, deleteClips });
    };
    dlg.addEventListener('close', onClose, { once: true });
    if (!dlg.open) dlg.showModal();
  });
}

export function confirmDialog({
  title = 'Confirmar ação?',
  description = '',
  kicker = 'CONFIRMAÇÃO',
  confirmLabel = 'Confirmar',
  cancelLabel = 'Cancelar',
  danger = true,
} = {}) {
  return new Promise((resolve) => {
    const dlg = document.getElementById('confirm-dialog');
    const kickerEl = document.getElementById('confirm-dialog-kicker');
    const titleEl = document.getElementById('confirm-dialog-title');
    const descEl = document.getElementById('confirm-dialog-desc');
    const cancelBtn = document.getElementById('confirm-dialog-cancel');
    const okBtn = document.getElementById('confirm-dialog-ok');
    if (!dlg || dlg.open) {
      resolve(false);
      return;
    }

    if (kickerEl) kickerEl.textContent = kicker;
    if (titleEl) titleEl.textContent = title;
    if (descEl) descEl.textContent = description;
    if (cancelBtn) cancelBtn.textContent = cancelLabel;
    if (okBtn) {
      okBtn.textContent = confirmLabel;
      okBtn.className = danger ? 'btn btn-danger' : 'btn btn-primary';
    }

    // Reset returnValue BEFORE showModal so form submit reads "confirm" vs "cancel" accurately
    dlg.returnValue = '';

    const onClose = () => {
      const confirmed = dlg.returnValue === 'confirm';
      dlg.returnValue = '';
      resolve(confirmed);
    };
    dlg.addEventListener('close', onClose, { once: true });
    if (!dlg.open) dlg.showModal();
    cancelBtn?.focus({ preventScroll: true });
  });
}

/* ---------------- Validação acessível inline (blur -> input -> submit) ---------------- */

function syncErrorDescribedBy(inputEl, errId, isInvalid) {
  if (!inputEl || !errId || !inputEl.dataset.error) return;
  const ids = (inputEl.getAttribute('aria-describedby') || '')
    .split(/\s+/)
    .filter((id) => id && id !== errId);
  if (isInvalid) ids.push(errId);
  if (ids.length) inputEl.setAttribute('aria-describedby', ids.join(' '));
  else inputEl.removeAttribute('aria-describedby');
}

export function setFieldError(inputEl, message) {
  if (!inputEl) return true;
  const errId = inputEl.dataset.error || inputEl.getAttribute('aria-describedby') || `${inputEl.id}-err`;
  const errEl = document.getElementById(errId);
  if (message) {
    inputEl.setAttribute('aria-invalid', 'true');
    syncErrorDescribedBy(inputEl, errId, true);
    if (errEl) errEl.textContent = message;
    return false;
  }
  inputEl.setAttribute('aria-invalid', 'false');
  syncErrorDescribedBy(inputEl, errId, false);
  if (errEl) errEl.textContent = '';
  return true;
}

export function wireFieldValidation(formEl, validators) {
  if (!formEl) return () => true;
  const fields = Object.entries(validators).map(([rawId, fn]) => [
    rawId.startsWith('#') ? rawId.slice(1) : rawId,
    fn,
  ]);

  const checkOne = (id, fn) => {
    const el = formEl.querySelector(`#${id}`);
    if (!el) return true;
    const msg = fn(el.value, el);
    return setFieldError(el, msg || '');
  };

  for (const [id, fn] of fields) {
    const el = formEl.querySelector(`#${id}`);
    if (!el) continue;
    el.addEventListener('blur', () => checkOne(id, fn));
    el.addEventListener('input', () => {
      if (el.getAttribute('aria-invalid') === 'true') checkOne(id, fn);
    });
    el.addEventListener('change', () => checkOne(id, fn));
  }

  return () => {
    let firstInvalid = null;
    let allValid = true;
    for (const [id, fn] of fields) {
      const ok = checkOne(id, fn);
      if (!ok) {
        allValid = false;
        if (!firstInvalid) firstInvalid = formEl.querySelector(`#${id}`);
      }
    }
    if (firstInvalid) {
      const detailsEl = firstInvalid.closest('details');
      if (detailsEl && !detailsEl.open) detailsEl.open = true;
      firstInvalid.focus();
    }
    return allValid;
  };
}
