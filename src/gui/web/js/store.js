/**
 * Estado reativo central da interface desktop AutoClip.
 */

import { api, connectEvents } from './api.js';

const ACTIVE_STATUSES = new Set([
  'QUEUED',
  'DOWNLOADING_AUDIO',
  'ANALYZING_SIGNALS',
  'TRANSCRIBING',
  'LLM_SCORING',
  'DOWNLOADING_SEGMENTS',
  'RENDERING',
]);

export const MAX_LOGS_PER_JOB = 5000;
const VALID_THEMES = new Set(['system', 'dark', 'light']);

function readSavedTheme() {
  const docTheme = typeof document !== 'undefined' ? document.documentElement?.dataset?.theme : '';
  if (VALID_THEMES.has(docTheme)) {
    return docTheme;
  }
  try {
    const val = localStorage.getItem('autoclip.theme');
    if (VALID_THEMES.has(val)) return val;
  } catch {
    // ignora restrição de armazenamento
  }
  return 'dark';
}

export function applyThemeToDocument(mode) {
  const safe = VALID_THEMES.has(mode) ? mode : 'dark';
  const meta = document.getElementById('meta-color-scheme');
  if (meta) {
    meta.setAttribute('content', safe === 'system' ? 'light dark' : safe);
  }
  document.documentElement.dataset.theme = safe;
  return safe;
}

const state = {
  ready: false,
  sseConnected: false,
  sseClosed: false,
  theme: readSavedTheme(),
  health: null,
  settings: null,
  schemaDefaults: null,
  presets: [],
  jobs: [],
  logsByJob: new Map(),
  logSeqByJob: new Map(),
  logResetVersionByJob: new Map(),
  draftNewJobSource: '',
  lastClipMutationAt: 0,
};

const listeners = new Set();
const eventListeners = new Map();
let closeEventsFn = null;
let pendingHealthRefresh = null;
let pendingHealthForce = false;
let pendingJobsRefresh = null;
let pendingPresetsRefresh = null;
let pendingReconnect = null;
let lastSettingsSyncSig = '';
let lastSettingsSyncAt = 0;
let lastSettingsSyncPromise = null;
let themeSaveTimer = null;
let lastSnapshotAt = 0;
let reconnectFallbackTimer = null;
let hasReceivedSnapshot = false;
let hadSseDisconnect = false;

function isThemeOnlySettingsChange(prev, next) {
  if (!prev || !next || typeof prev !== 'object' || typeof next !== 'object') {
    return false;
  }
  if (prev.theme === next.theme) {
    return false;
  }
  const keys = new Set([...Object.keys(prev), ...Object.keys(next)]);
  for (const key of keys) {
    if (key === 'theme') continue;
    if (JSON.stringify(prev[key]) !== JSON.stringify(next[key])) {
      return false;
    }
  }
  return true;
}

function notifyState() {
  for (const fn of listeners) {
    try {
      fn(state);
    } catch (err) {
      console.error('Erro em listener do store:', err);
    }
  }
}

function emitCustom(eventName, detail) {
  const set = eventListeners.get(eventName);
  if (!set) return;
  for (const fn of set) {
    try {
      fn(detail);
    } catch (err) {
      console.error(`Erro em evento '${eventName}':`, err);
    }
  }
}

function sortJobs(jobs) {
  return [...jobs].sort((a, b) => {
    const ta = Date.parse(a.created_at || '') || 0;
    const tb = Date.parse(b.created_at || '') || 0;
    return tb - ta;
  });
}

function upsertJob(jobSummary) {
  if (!jobSummary || !jobSummary.id) return;
  const idx = state.jobs.findIndex((j) => j.id === jobSummary.id);
  if (idx >= 0) {
    const next = [...state.jobs];
    next[idx] = { ...next[idx], ...jobSummary };
    state.jobs = sortJobs(next);
  } else {
    state.jobs = sortJobs([jobSummary, ...state.jobs]);
  }
}

function handleSSEEvent(type, data) {
  switch (type) {
    case 'snapshot': {
      lastSnapshotAt = Date.now();
      if (reconnectFallbackTimer) {
        clearTimeout(reconnectFallbackTimer);
        reconnectFallbackTimer = null;
      }
      const reconnected = hadSseDisconnect || hasReceivedSnapshot;
      hasReceivedSnapshot = true;
      hadSseDisconnect = false;
      if (Array.isArray(data.jobs)) {
        state.jobs = sortJobs(data.jobs);
      }
      if (data.health) {
        state.health = data.health;
      }
      notifyState();
      emitCustom('snapshot', { ...data, reconnected });
      if (reconnected) {
        emitCustom('sse_reconnected', data);
      }
      break;
    }
    case 'job_created':
    case 'job_updated': {
      upsertJob(data);
      notifyState();
      emitCustom(type, data);
      break;
    }
    case 'job_progress': {
      const idx = state.jobs.findIndex((j) => j.id === data.job_id);
      if (idx >= 0) {
        const next = [...state.jobs];
        const prev = next[idx];
        next[idx] = {
          ...prev,
          status: data.stage || prev.status,
          progress: typeof data.overall_progress === 'number' ? data.overall_progress : prev.progress,
          stage_progress:
            typeof data.stage_progress === 'number' ? data.stage_progress : prev.stage_progress,
          progress_message: data.message ?? prev.progress_message,
          updated_at: new Date().toISOString(),
        };
        state.jobs = next;
        notifyState();
      }
      emitCustom('job_progress', data);
      break;
    }
    case 'job_log': {
      const jobId = data.job_id;
      if (jobId) {
        let list = state.logsByJob.get(jobId);
        if (!list) {
          list = [];
          state.logsByJob.set(jobId, list);
        }
        list.push({
          ts: data.ts || new Date().toISOString(),
          level: data.level || 'info',
          message: data.message || '',
        });
        if (list.length > MAX_LOGS_PER_JOB) {
          list.splice(0, list.length - MAX_LOGS_PER_JOB);
        }
        state.logSeqByJob.set(jobId, (state.logSeqByJob.get(jobId) || 0) + 1);
        emitCustom('job_log', data);
      }
      break;
    }
    case 'job_completed': {
      const normalized = { ...data, id: data.id || data.job_id, status: data.status || 'COMPLETED' };
      upsertJob(normalized);
      notifyState();
      emitCustom('job_completed', normalized);
      store.refreshHealth(false).catch(() => {});
      break;
    }
    case 'job_deleted': {
      if (data.id) {
        state.jobs = state.jobs.filter((j) => j.id !== data.id);
        state.logsByJob.delete(data.id);
        state.logSeqByJob.delete(data.id);
        state.logResetVersionByJob.delete(data.id);
        notifyState();
        emitCustom('job_deleted', data);
      }
      break;
    }
    case 'clip_updated': {
      state.lastClipMutationAt = Date.now();
      notifyState();
      emitCustom('clip_updated', data);
      break;
    }
    case 'clip_rerendering': {
      state.lastClipMutationAt = Date.now();
      notifyState();
      emitCustom('clip_rerendering', data);
      break;
    }
    case 'clip_rerender_failed': {
      state.lastClipMutationAt = Date.now();
      notifyState();
      emitCustom('clip_rerender_failed', data);
      break;
    }
    case 'clip_rerender_cancelled': {
      state.lastClipMutationAt = Date.now();
      notifyState();
      emitCustom('clip_rerender_cancelled', data);
      break;
    }
    case 'preset_saved': {
      const targetId = String(data?.creator_id || '').toLowerCase();
      const idx = state.presets.findIndex((p) => String(p?.creator_id || '').toLowerCase() === targetId);
      const next = [...state.presets];
      if (idx >= 0) next[idx] = data;
      else next.push(data);
      next.sort((a, b) => String(a?.creator_id || '').localeCompare(String(b?.creator_id || '')));
      state.presets = next;
      notifyState();
      emitCustom('preset_saved', data);
      break;
    }
    case 'preset_deleted': {
      const targetId = String(data?.creator_id || '').toLowerCase();
      state.presets = state.presets.filter((p) => String(p?.creator_id || '').toLowerCase() !== targetId);
      notifyState();
      emitCustom('preset_deleted', data);
      break;
    }
    case 'settings_updated': {
      const prevSettings = state.settings;
      const prevDataDir = prevSettings?.effective_data_dir || prevSettings?.data_dir || '';
      const nextDataDir = data?.effective_data_dir || data?.data_dir || '';
      const dataDirChanged = Boolean(data && prevSettings && prevDataDir !== nextDataDir);
      const themeOnly = isThemeOnlySettingsChange(prevSettings, data);
      state.settings = data;
      if (!themeSaveTimer && VALID_THEMES.has(data?.theme) && data.theme !== state.theme) {
        state.theme = applyThemeToDocument(data.theme);
        try {
          localStorage.setItem('autoclip.theme', state.theme);
        } catch {
          // ignora restrição de armazenamento
        }
      }
      if (dataDirChanged) {
        state.logsByJob.clear();
        state.logSeqByJob.clear();
        state.logResetVersionByJob.clear();
      }
      store
        .syncAfterSettingsChange(data, {
          prevDataDir: dataDirChanged ? prevDataDir : '',
          forceHealth: !themeOnly,
        })
        .catch(() => {
          notifyState();
        });
      emitCustom('settings_updated', data);
      break;
    }
    case 'model_download': {
      if (state.health) {
        state.health = {
          ...state.health,
          whisper_status: data,
        };
      }
      notifyState();
      emitCustom('model_download', data);
      break;
    }
    case 'file_dropped': {
      if (data.path) {
        state.draftNewJobSource = data.path;
        emitCustom('file_dropped', data);
      }
      break;
    }
    default:
      break;
  }
}

function connectSSE() {
  if (closeEventsFn) closeEventsFn();
  if (reconnectFallbackTimer) {
    clearTimeout(reconnectFallbackTimer);
    reconnectFallbackTimer = null;
  }
  let hadDisconnect = false;
  closeEventsFn = connectEvents(handleSSEEvent, (connected, meta = {}) => {
    state.sseConnected = Boolean(connected);
    state.sseClosed = Boolean(!connected && meta?.closed);
    notifyState();
    if (!connected) {
      hadDisconnect = true;
      hadSseDisconnect = true;
      if (reconnectFallbackTimer) {
        clearTimeout(reconnectFallbackTimer);
        reconnectFallbackTimer = null;
      }
    } else if (hadDisconnect && state.ready) {
      hadDisconnect = false;
      if (Date.now() - lastSnapshotAt >= 2000) {
        const openAt = Date.now();
        if (reconnectFallbackTimer) clearTimeout(reconnectFallbackTimer);
        reconnectFallbackTimer = setTimeout(() => {
          reconnectFallbackTimer = null;
          if (!state.ready || !state.sseConnected || lastSnapshotAt >= openAt) return;
          hadSseDisconnect = false;
          store.refreshJobs().catch(() => {});
          store.refreshHealth(false).catch(() => {});
          emitCustom('sse_reconnected', { fallback: true });
        }, 450);
      }
    }
  });
}

export const store = {
  getState() {
    return state;
  },

  isJobActive(status) {
    return ACTIVE_STATUSES.has(status);
  },

  getActiveJobs() {
    return state.jobs.filter((j) => ACTIVE_STATUSES.has(j.status));
  },

  getRunningOrLatestJob() {
    const running = state.jobs.find((j) => ACTIVE_STATUSES.has(j.status) && j.status !== 'QUEUED');
    if (running) return running;
    const queued = state.jobs.find((j) => j.status === 'QUEUED');
    return queued || state.jobs[0] || null;
  },

  subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },

  on(eventName, fn) {
    let set = eventListeners.get(eventName);
    if (!set) {
      set = new Set();
      eventListeners.set(eventName, set);
    }
    set.add(fn);
    return () => set.delete(fn);
  },

  setDraftSource(path) {
    state.draftNewJobSource = path || '';
  },

  setTheme(mode) {
    const safe = applyThemeToDocument(mode);
    state.theme = safe;
    try {
      localStorage.setItem('autoclip.theme', safe);
    } catch {
      // ignora restrição de armazenamento
    }
    notifyState();
    if (state.ready) {
      clearTimeout(themeSaveTimer);
      themeSaveTimer = setTimeout(() => {
        themeSaveTimer = null;
        if (state.theme !== safe) return;
        api.saveSettings({ theme: safe }).catch(() => {});
      }, 250);
    }
    return safe;
  },

  consumeDraftSource() {
    const val = state.draftNewJobSource;
    state.draftNewJobSource = '';
    return val;
  },

  seedJobLogs(jobId, logs) {
    if (!jobId || !Array.isArray(logs)) return;
    const keyOf = (e) => `${e?.ts || ''}|${e?.level || ''}|${e?.message || ''}`;
    const tsOf = (e) => {
      const ms = Date.parse(e?.ts || '');
      return Number.isFinite(ms) ? ms : null;
    };
    const existing = state.logsByJob.get(jobId) || [];
    if (!existing.length) {
      if (!logs.length) return;
      const sliced = logs.slice(-MAX_LOGS_PER_JOB);
      state.logsByJob.set(jobId, sliced);
      state.logSeqByJob.set(jobId, Math.max(state.logSeqByJob.get(jobId) || 0, sliced.length));
      state.logResetVersionByJob.set(jobId, (state.logResetVersionByJob.get(jobId) || 0) + 1);
      return;
    }
    if (!logs.length) return;

    const logsKeySet = new Set(logs.map(keyOf));
    const firstOverlapIdx = existing.findIndex((e) => logsKeySet.has(keyOf(e)));
    const seen = new Set();
    const items = [];
    let order = 0;

    if (firstOverlapIdx > 0) {
      for (let i = 0; i < firstOverlapIdx; i += 1) {
        const entry = existing[i];
        const key = keyOf(entry);
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({ entry, tsMs: tsOf(entry), bucket: 0, order: order++ });
      }
    }

    for (const entry of logs) {
      const key = keyOf(entry);
      if (seen.has(key)) continue;
      seen.add(key);
      items.push({ entry, tsMs: tsOf(entry), bucket: 1, order: order++ });
    }

    const startTail = firstOverlapIdx > 0 ? firstOverlapIdx : 0;
    for (let i = startTail; i < existing.length; i += 1) {
      const entry = existing[i];
      const key = keyOf(entry);
      if (seen.has(key)) continue;
      seen.add(key);
      items.push({ entry, tsMs: tsOf(entry), bucket: 2, order: order++ });
    }

    items.sort((a, b) => {
      if (a.tsMs !== null && b.tsMs !== null && a.tsMs !== b.tsMs) {
        return a.tsMs - b.tsMs;
      }
      if (a.bucket !== b.bucket) return a.bucket - b.bucket;
      return a.order - b.order;
    });

    const finalLogs = items.map((x) => x.entry).slice(-MAX_LOGS_PER_JOB);
    const unchanged =
      finalLogs.length === existing.length &&
      finalLogs.every((entry, idx) => keyOf(entry) === keyOf(existing[idx]));
    if (unchanged) return;

    state.logsByJob.set(jobId, finalLogs);
    state.logSeqByJob.set(jobId, Math.max(state.logSeqByJob.get(jobId) || 0, finalLogs.length));
    state.logResetVersionByJob.set(jobId, (state.logResetVersionByJob.get(jobId) || 0) + 1);
  },

  getJobLogs(jobId) {
    if (!jobId) return [];
    return state.logsByJob.get(jobId) || [];
  },

  getJobLogSeq(jobId) {
    if (!jobId) return 0;
    return state.logSeqByJob.get(jobId) || 0;
  },

  getJobLogResetVersion(jobId) {
    if (!jobId) return 0;
    return state.logResetVersionByJob.get(jobId) || 0;
  },

  setSettings(updated) {
    if (!updated) return;
    const prevDataDir = state.settings?.effective_data_dir || state.settings?.data_dir || '';
    const nextDataDir = updated?.effective_data_dir || updated?.data_dir || '';
    const dataDirChanged = Boolean(state.settings && prevDataDir !== nextDataDir);
    state.settings = updated;
    if (!themeSaveTimer && VALID_THEMES.has(updated?.theme) && updated.theme !== state.theme) {
      state.theme = applyThemeToDocument(updated.theme);
      try {
        localStorage.setItem('autoclip.theme', state.theme);
      } catch {
        // ignora restrição de armazenamento
      }
    } else if (themeSaveTimer && updated?.theme === state.theme) {
      clearTimeout(themeSaveTimer);
      themeSaveTimer = null;
    }
    if (dataDirChanged) {
      state.logsByJob.clear();
      state.logSeqByJob.clear();
      state.logResetVersionByJob.clear();
    }
    notifyState();
  },

  async init() {
    const boot = await api.bootstrap();
    state.health = boot.health;
    state.settings = boot.settings;
    if (VALID_THEMES.has(boot.settings?.theme)) {
      state.theme = applyThemeToDocument(boot.settings.theme);
      try {
        localStorage.setItem('autoclip.theme', state.theme);
      } catch {
        // ignora restrição de armazenamento
      }
    }
    state.schemaDefaults = boot.schema_defaults || null;
    state.presets = boot.presets || [];
    state.jobs = sortJobs(boot.jobs || []);
    state.ready = true;
    notifyState();
    connectSSE();
    return state;
  },

  async reconnectSSE() {
    if (pendingReconnect) {
      return pendingReconnect;
    }
    const run = (async () => {
      if (closeEventsFn) {
        closeEventsFn();
        closeEventsFn = null;
      }
      if (reconnectFallbackTimer) {
        clearTimeout(reconnectFallbackTimer);
        reconnectFallbackTimer = null;
      }
      state.sseClosed = false;
      state.sseConnected = false;
      hadSseDisconnect = true;
      notifyState();
      try {
        return await store.init();
      } catch (err) {
        state.sseClosed = true;
        state.sseConnected = false;
        notifyState();
        throw err;
      }
    })();
    pendingReconnect = run;
    try {
      return await run;
    } finally {
      if (pendingReconnect === run) {
        pendingReconnect = null;
      }
    }
  },

  async refreshHealth(force = false) {
    const forceFlag = Boolean(force);
    if (pendingHealthRefresh && (!forceFlag || pendingHealthForce)) {
      return pendingHealthRefresh;
    }
    const req = (async () => {
      state.health = await api.getHealth(forceFlag);
      notifyState();
      return state.health;
    })();
    pendingHealthRefresh = req;
    pendingHealthForce = forceFlag;
    try {
      return await req;
    } finally {
      if (pendingHealthRefresh === req) {
        pendingHealthRefresh = null;
        pendingHealthForce = false;
      }
    }
  },

  async refreshJobs() {
    if (pendingJobsRefresh) {
      return pendingJobsRefresh;
    }
    const req = (async () => {
      const res = await api.listJobs();
      state.jobs = sortJobs(res.jobs || []);
      notifyState();
      return state.jobs;
    })();
    pendingJobsRefresh = req;
    try {
      return await req;
    } finally {
      if (pendingJobsRefresh === req) {
        pendingJobsRefresh = null;
      }
    }
  },

  async refreshPresets() {
    if (pendingPresetsRefresh) {
      return pendingPresetsRefresh;
    }
    const req = (async () => {
      const res = await api.listPresets();
      state.presets = res.presets || [];
      notifyState();
      return state.presets;
    })();
    pendingPresetsRefresh = req;
    try {
      return await req;
    } finally {
      if (pendingPresetsRefresh === req) {
        pendingPresetsRefresh = null;
      }
    }
  },

  syncAfterSettingsChange(data, { prevDataDir = '', forceHealth = true } = {}) {
    const sig = JSON.stringify(data || {});
    if (lastSettingsSyncPromise && sig === lastSettingsSyncSig && (Date.now() - lastSettingsSyncAt) < 3000) {
      return lastSettingsSyncPromise;
    }
    const nextDataDir = data?.effective_data_dir || data?.data_dir || '';
    const dataDirChanged = Boolean(prevDataDir && nextDataDir !== prevDataDir);
    const tasks = [];
    if (forceHealth) {
      tasks.push(store.refreshHealth(true));
    }
    if (dataDirChanged) {
      tasks.push(store.refreshJobs(), store.refreshPresets());
    }
    if (!tasks.length) {
      notifyState();
      return Promise.resolve();
    }
    lastSettingsSyncSig = sig;
    lastSettingsSyncAt = Date.now();
    const p = Promise.all(tasks).catch((err) => {
      if (lastSettingsSyncPromise === p) {
        lastSettingsSyncSig = '';
        lastSettingsSyncPromise = null;
      }
      throw err;
    });
    lastSettingsSyncPromise = p;
    return p;
  },
};
