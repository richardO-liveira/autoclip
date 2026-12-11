/**
 * Cliente HTTP & SSE autenticado para o servidor local do AutoClip.
 */

export class APIRequestError extends Error {
  constructor(message, status = 0, payload = null) {
    super(message);
    this.name = 'APIRequestError';
    this.status = status;
    this.payload = payload;
  }
}

let csrfToken = '';

async function requestJson(url, options = {}) {
  const { headers: customHeaders, ...restOptions } = options;
  const opts = {
    credentials: 'same-origin',
    ...restOptions,
    headers: {
      ...(options.body ? { 'Content-Type': 'application/json' } : {}),
      ...(csrfToken ? { 'X-AutoClip-Token': csrfToken } : {}),
      ...(customHeaders || {}),
    },
  };

  const resp = await fetch(url, opts);
  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { raw: text };
    }
  }
  if (!resp.ok) {
    const msg = (data && (data.error || data.message)) || `Erro HTTP ${resp.status}`;
    throw new APIRequestError(msg, resp.status, data);
  }
  return data;
}

export const api = {
  async bootstrap() {
    const data = await requestJson('/api/bootstrap');
    if (data && typeof data.csrf_token === 'string' && data.csrf_token) {
      csrfToken = data.csrf_token;
    }
    return data;
  },

  getHealth(refresh = false) {
    return requestJson(`/api/health${refresh ? '?refresh=1' : ''}`);
  },

  listJobs() {
    return requestJson('/api/jobs');
  },

  createJob(payload) {
    return requestJson('/api/jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  getJob(jobId) {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  getJobLogs(jobId, limit = 500) {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/logs?limit=${encodeURIComponent(limit)}`);
  },

  cancelJob(jobId) {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
      body: '{}',
    });
  },

  resumeJob(jobId, fromStage = null) {
    const payload = fromStage ? { from_stage: fromStage } : {};
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  exportDiagnosticsUrl(jobId = '') {
    return `/api/diagnostics/export${jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''}`;
  },

  deleteJob(jobId, deleteClips = false) {
    return requestJson(
      `/api/jobs/${encodeURIComponent(jobId)}?delete_clips=${deleteClips ? '1' : '0'}`,
      { method: 'DELETE' }
    );
  },

  listClips({ jobId = '', status = '', search = '' } = {}) {
    const params = new URLSearchParams();
    if (jobId) params.set('job_id', jobId);
    if (status) params.set('status', status);
    if (search) params.set('search', search);
    const q = params.toString();
    return requestJson(`/api/clips${q ? `?${q}` : ''}`);
  },

  updateClip(clipId, payload) {
    return requestJson(`/api/clips/${encodeURIComponent(clipId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
  },

  revealClip(clipId) {
    return requestJson(`/api/clips/${encodeURIComponent(clipId)}/reveal`, {
      method: 'POST',
      body: '{}',
    });
  },

  listPresets() {
    return requestJson('/api/presets');
  },

  getPreset(presetId) {
    return requestJson(`/api/presets/${encodeURIComponent(presetId)}`);
  },

  savePreset(presetId, payload) {
    if (presetId) {
      return requestJson(`/api/presets/${encodeURIComponent(presetId)}`, {
        method: 'PUT',
        body: JSON.stringify(payload),
      });
    }
    return requestJson('/api/presets', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  deletePreset(presetId) {
    return requestJson(`/api/presets/${encodeURIComponent(presetId)}`, {
      method: 'DELETE',
    });
  },

  async captureFrame(source, timestamp = 5.0) {
    const resp = await fetch('/api/frames/capture', {
      method: 'POST',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        ...(csrfToken ? { 'X-AutoClip-Token': csrfToken } : {}),
      },
      body: JSON.stringify({ source, timestamp }),
    });
    if (!resp.ok) {
      let msg = `Falha ao capturar quadro (HTTP ${resp.status})`;
      try {
        const err = await resp.json();
        if (err && err.error) msg = err.error;
      } catch {
        // resposta não JSON
      }
      throw new APIRequestError(msg, resp.status);
    }
    return resp.blob();
  },

  suggestPresetLayout(source, timestamp = 5.0) {
    return requestJson('/api/presets/suggest-layout', {
      method: 'POST',
      body: JSON.stringify({ source, timestamp }),
    });
  },

  detectPresetFaces(source, timestamp = 5.0) {
    return requestJson('/api/presets/detect-faces', {
      method: 'POST',
      body: JSON.stringify({ source, timestamp }),
    });
  },

  async getClipRawFrame(clipId, timestamp = 1.0) {
    const resp = await fetch(`/api/clips/${encodeURIComponent(clipId)}/raw-frame`, {
      method: 'POST',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        ...(csrfToken ? { 'X-AutoClip-Token': csrfToken } : {}),
      },
      body: JSON.stringify({ timestamp }),
    });
    if (!resp.ok) {
      let msg = `Falha HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        if (err && err.error) msg = err.error;
      } catch {
        // resposta não JSON
      }
      throw new APIRequestError(msg, resp.status);
    }
    return resp.blob();
  },

  detectClipFaces(clipId, timestamp = 1.0) {
    return requestJson(`/api/clips/${encodeURIComponent(clipId)}/detect-faces`, {
      method: 'POST',
      body: JSON.stringify({ timestamp }),
    });
  },

  rerenderClip(clipId, overridePayload) {
    return requestJson(`/api/clips/${encodeURIComponent(clipId)}/rerender`, {
      method: 'POST',
      body: JSON.stringify(overridePayload || {}),
    });
  },

  cancelRerenderClip(clipId) {
    return requestJson(`/api/clips/${encodeURIComponent(clipId)}/cancel-rerender`, {
      method: 'POST',
      body: '{}',
    });
  },

  getSettings() {
    return requestJson('/api/settings');
  },

  saveSettings(payload) {
    return requestJson('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  testGemini(payload = {}) {
    return requestJson('/api/settings/test-gemini', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  downloadWhisper(model) {
    return requestJson('/api/settings/download-whisper', {
      method: 'POST',
      body: JSON.stringify({ model }),
    });
  },

  getWhisperStatus(model) {
    return requestJson(`/api/settings/whisper-status?model=${encodeURIComponent(model)}`);
  },

  openFolder(kind) {
    return requestJson('/api/system/open-folder', {
      method: 'POST',
      body: JSON.stringify({ kind }),
    });
  },

  pickFile() {
    return requestJson('/api/native/pick-file', {
      method: 'POST',
      body: '{}',
    });
  },

  pickFolder(initialDir = '') {
    return requestJson('/api/native/pick-folder', {
      method: 'POST',
      body: JSON.stringify({ initial_dir: initialDir }),
    });
  },
};

/**
 * Conecta ao stream SSE `/events` com reconexão automática do navegador.
 */
export function connectEvents(onEvent, onConnectionChange) {
  const es = new EventSource('/events', { withCredentials: true });
  const eventTypes = [
    'snapshot',
    'job_created',
    'job_updated',
    'job_progress',
    'job_log',
    'job_completed',
    'job_deleted',
    'clip_updated',
    'clip_rerendering',
    'clip_rerender_failed',
    'clip_rerender_cancelled',
    'preset_saved',
    'preset_deleted',
    'settings_updated',
    'model_download',
    'file_dropped',
  ];

  const parseData = (ev) => {
    try {
      return JSON.parse(ev.data);
    } catch {
      return {};
    }
  };

  for (const type of eventTypes) {
    es.addEventListener(type, (ev) => {
      onEvent(type, parseData(ev));
    });
  }

  es.onopen = () => {
    onConnectionChange?.(true, { closed: false });
  };
  es.onerror = () => {
    const isClosed = es.readyState === EventSource.CLOSED;
    onConnectionChange?.(false, { closed: isClosed });
  };

  return () => es.close();
}
