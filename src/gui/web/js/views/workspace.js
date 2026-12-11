/**
 * Tela principal Estúdio de Produção: ingestão URL/arquivo local, monitor Broadcast 9:16,
 * curva de energia/sinais, candidatos IA, fila em tempo real e console de logs filtrável.
 */

import { api, APIRequestError } from '../api.js';
import { MAX_LOGS_PER_JOB, store } from '../store.js';
import {
  PIPELINE_STAGES,
  STAGE_LABELS,
  confirmDeleteJob,
  copyPlainText,
  escapeHtml,
  formatDateShort,
  formatDuration,
  hookPercent,
  icon,
  openClipPlayerModal,
  progressPercent,
  setButtonBusy,
  setFieldError,
  setProgressRing,
  shortSourceLabel,
  showToast,
  statusBadgeMeta,
  syncAllRangeSliders,
} from '../ui.js';

const STAGE_ORDER = PIPELINE_STAGES.map((s) => s.id);

function stepStateFor(stageId, job) {
  if (!job) return 'pending';
  if (job.status === 'COMPLETED') return 'done';
  if (job.status === 'FAILED') {
    const idxFailed = STAGE_ORDER.indexOf(stageId);
    const savedStage = job.last_active_stage;
    const savedIdx = savedStage && STAGE_ORDER.includes(savedStage)
      ? STAGE_ORDER.indexOf(savedStage)
      : -1;
    const estIdx = savedIdx >= 0
      ? savedIdx
      : Math.min(STAGE_ORDER.length - 2, Math.floor((job.progress || 0) * (STAGE_ORDER.length - 1)));
    if (idxFailed < estIdx) return 'done';
    if (idxFailed === estIdx) return 'error';
    return 'pending';
  }
  const curIdx = STAGE_ORDER.indexOf(job.status);
  const idx = STAGE_ORDER.indexOf(stageId);
  if (curIdx < 0) return 'pending';
  if (idx < curIdx) return 'done';
  if (idx === curIdx) return 'active';
  return 'pending';
}

function buildHypeTimelineSvg(detail) {
  const curve = Array.isArray(detail?.hype_curve) ? detail.hype_curve : [];
  const candidates = Array.isArray(detail?.candidates) ? detail.candidates : [];
  const totalDur = Math.max(
    1,
    Number(detail?.signals_info?.duration_seconds || 0),
    curve.length ? Number(curve[curve.length - 1].t || 0) : 0,
    ...candidates.map((c) => Number(c.end_time || 0))
  );

  if (!curve.length && !candidates.length) return '';

  const w = 640;
  const h = 104;
  const padY = 8;
  const plotH = h - padY * 2;
  const maxScore = Math.max(0.25, ...curve.map((p) => Number(p.score || 0)));

  const candidateRects = candidates.map((c, idx) => {
    const x1 = Math.max(0, Math.min(w, (Number(c.start_time || 0) / totalDur) * w));
    const x2 = Math.max(x1 + 3, Math.min(w, (Number(c.end_time || 0) / totalDur) * w));
    const score = Math.round(Number(c.virality_score || 0));
    const title = c.suggested_title_overlay || `Candidato #${idx + 1}`;
    return `
      <g>
        <rect x="${x1.toFixed(1)}" y="2" width="${(x2 - x1).toFixed(1)}" height="${h - 4}" rx="3" fill="var(--accent)" opacity="0.16" stroke="var(--accent)" stroke-opacity="0.45" stroke-width="1">
          <title>${escapeHtml(title)} (${formatDuration(c.start_time)}–${formatDuration(c.end_time)} • Score ${score})</title>
        </rect>
      </g>
    `;
  }).join('');

  let curveMarkup = '';
  if (curve.length >= 2) {
    const pts = curve.map((p, i) => {
      const x = curve.length === 1 ? 0 : (Number(p.t || 0) / totalDur) * w || (i / (curve.length - 1)) * w;
      const norm = Math.max(0, Math.min(1, Number(p.score || 0) / maxScore));
      const y = h - padY - norm * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const firstX = pts[0].split(',')[0];
    const lastX = pts[pts.length - 1].split(',')[0];
    const areaPts = `${firstX},${h - padY} ${pts.join(' ')} ${lastX},${h - padY}`;
    curveMarkup = `
      <polygon points="${areaPts}" fill="url(#ac-hype-fill)" />
      <polyline points="${pts.join(' ')}" fill="none" stroke="var(--signal)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
    `;
  }

  return `
    <div class="hype-chart-box">
      <div class="detail-label-row">
        <span class="field-label">${icon('activity', 13)}<span>Curva de Energia &amp; Janelas Selecionadas</span></span>
        <span class="field-help tabular">00:00 → ${formatDuration(totalDur)}</span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" class="hype-svg" role="img" aria-label="Linha do tempo de energia e candidatos">
        <defs>
          <linearGradient id="ac-hype-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--signal)" stop-opacity="0.34" />
            <stop offset="100%" stop-color="var(--signal)" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        <line x1="0" y1="${h - padY}" x2="${w}" y2="${h - padY}" stroke="var(--border-subtle)" stroke-dasharray="3 3" />
        <line x1="0" y1="${(h / 2).toFixed(1)}" x2="${w}" y2="${(h / 2).toFixed(1)}" stroke="var(--border-subtle)" stroke-dasharray="3 3" opacity="0.55" />
        ${candidateRects}
        ${curveMarkup}
      </svg>
    </div>
  `;
}

export function renderWorkspace(container, { param = null, isStale = null, signal = null } = {}) {
  let disposed = false;
  const isCancelled = () => disposed || Boolean(isStale?.()) || Boolean(signal?.aborted);
  const onAbort = () => {
    disposed = true;
  };
  if (signal && typeof signal.addEventListener === 'function') {
    if (signal.aborted) {
      disposed = true;
    } else {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  }
  let filterMode = 'all';
  let selectedJobId = param || null;
  let pinnedCompletedJobId = null;
  let jobDetail = null;
  let detailError = null;
  let loadedDetailForJob = null;
  let detailRequestSeq = 0;
  let renderedDetailJobId = null;
  let renderedDetailStatus = null;
  let renderedDetailError = '';
  let renderedDetailLastActiveStage = '';
  let lastStageSeen = null;
  let renderedListSig = '';
  let renderedActionsSig = '';
  let renderedErrorSig = '';
  let renderedTelemetrySig = '';
  let renderedClipsSig = '';
  let renderedLogJobId = null;
  let renderedLogFilter = null;
  let renderedLogSeq = 0;
  let renderedLogResetVersion = -1;
  let isSubmitting = false;
  let currentDetailJob = null;
  let logDrawerOpen = false;
  let userToggledLogs = false;
  let suppressDrawerToggle = false;
  let candidatesOpen = true;
  let logLevelFilter = 'all';
  const deletingJobIds = new Set();
  let inFlightDetailPromise = null;
  let inFlightDetailJobId = null;
  let needsDetailRefetch = false;
  let pendingDropToastTimer = null;
  let cancelFallbackTimer = null;
  let resumeFallbackTimer = null;
  let lastEnvHintsSig = '';

  function clearActionFallbackTimers() {
    if (cancelFallbackTimer) {
      clearTimeout(cancelFallbackTimer);
      cancelFallbackTimer = null;
    }
    if (resumeFallbackTimer) {
      clearTimeout(resumeFallbackTimer);
      resumeFallbackTimer = null;
    }
  }

  function initialSourceLooksRemote(src) {
    return /^https?:\/\//i.test(String(src || '').trim());
  }

  const state = store.getState();
  const initialSource = store.consumeDraftSource() || '';
  let sourceMode = initialSource && !initialSourceLooksRemote(initialSource) ? 'file' : 'url';
  const presets = state.presets || [];
  const defaultPreset = state.settings?.default_preset || presets[0]?.creator_id || 'default';
  const defaultLang = state.settings?.whisper_language || 'auto';
  const defaultMaxClips = Number(state.settings?.default_max_clips || 3);

  function filteredJobs(jobs) {
    if (filterMode === 'active') return jobs.filter((j) => store.isJobActive(j.status));
    if (filterMode === 'completed') return jobs.filter((j) => j.status === 'COMPLETED');
    if (filterMode === 'failed') return jobs.filter((j) => j.status === 'FAILED');
    return jobs;
  }

  function pickDefaultJob(jobs) {
    if (pinnedCompletedJobId) {
      const pinned = jobs.find((j) => j.id === pinnedCompletedJobId);
      if (pinned) return pinned;
      pinnedCompletedJobId = null;
    }
    const visible = filteredJobs(jobs);
    if (!visible.length) return null;
    if (selectedJobId && visible.some((j) => j.id === selectedJobId)) {
      return visible.find((j) => j.id === selectedJobId);
    }
    const active = visible.find((j) => store.isJobActive(j.status));
    return active || visible[0];
  }

  container.innerHTML = `
    <div id="ws-ffmpeg-banner"></div>
    <div class="workspace-split">
      <!-- Deck Esquerdo: Ingest Studio -->
      <section class="card stack-md workspace-deck-left" aria-labelledby="ws-new-heading">
        <div class="card-header">
          <div>
            <span class="card-kicker">INGEST STUDIO</span>
            <h2 id="ws-new-heading" class="card-title">Nova produção 9:16</h2>
          </div>
          <span id="ws-mode-badge" class="badge badge-neutral"></span>
        </div>

        <form id="ws-form" class="stack-md" novalidate>
          <div class="tabs-inline" role="tablist" aria-label="Tipo de origem" focusgroup="tablist nomemory">
            <button type="button" class="tab-chip ${sourceMode === 'url' ? 'is-active' : ''}" data-source-mode="url" role="tab" aria-selected="${sourceMode === 'url'}">
              ${icon('zap', 13)}<span>URL (YouTube / Live)</span>
            </button>
            <button type="button" class="tab-chip ${sourceMode === 'file' ? 'is-active' : ''}" data-source-mode="file" role="tab" aria-selected="${sourceMode === 'file'}">
              ${icon('folder', 13)}<span>Arquivo Local</span>
            </button>
          </div>

          <div id="ws-dropzone" class="dropzone stack-sm">
            <div class="field">
              <div class="detail-label-row">
                <label for="ws-source" class="field-label">Origem do vídeo</label>
                <button type="button" class="help-tip-btn" interestfor="ws-ingest-tip" aria-label="Formatos e fontes suportadas">?</button>
              </div>
              <div class="source-input-row">
                <input
                  id="ws-source"
                  name="source_url"
                  type="text"
                  value="${escapeHtml(initialSource)}"
                  placeholder="${sourceMode === 'file' ? 'C:\\Videos\\video.mp4' : 'https://youtube.com/watch?v=... ou caminho local'}"
                  autocorrect="off"
                  autocapitalize="none"
                  spellcheck="false"
                  aria-invalid="false"
                  data-error="ws-source-err"
                >
                <button type="button" id="ws-pick-file-btn" class="btn btn-sm btn-secondary" title="Selecionar arquivo de vídeo no computador">
                  ${icon('folder', 14)}
                  <span>Procurar</span>
                </button>
              </div>
              <span id="ws-source-err" class="field-error" aria-live="polite"></span>
            </div>
            <p class="field-help">${icon('upload', 12)} Arraste um MP4/MKV/MOV/WebM diretamente para esta área ou cole o link.</p>
          </div>

          <div id="ws-ingest-tip" popover="hint" class="hint-popover">
            Aceita vídeos normais e lives do YouTube, Twitch e Kick (via yt-dlp + runtime JS: Deno/Node/Bun) ou arquivos MP4, MKV, MOV e WebM locais.
          </div>

          <div id="ws-auto-director-card" class="auto-director-card">
            <div class="auto-director-head">
              <span class="badge badge-completed">${icon('sparkles', 11)}<span>Diretor Automático v2</span></span>
              <a id="ws-edit-subtitles-link" href="#presets" class="btn btn-xs btn-secondary">${icon('sliders', 13)}<span>Personalizar legendas</span></a>
            </div>
            <p class="auto-director-desc">Enquadramento inteligente por cena: 1 pessoa em tela cheia 9:16 ou 2 pessoas em split 50/50 limpo, sem bordas ou duplicação.</p>
          </div>

          <div class="field">
            <div class="detail-label-row">
              <label for="ws-max-clips" class="field-label">Quantidade máxima de clipes</label>
              <span id="ws-max-clips-val" class="metric-chip tabular">${defaultMaxClips} clipe${defaultMaxClips === 1 ? '' : 's'}</span>
            </div>
            <input id="ws-max-clips" name="max_clips" type="range" min="1" max="10" step="1" value="${defaultMaxClips}" aria-valuetext="${defaultMaxClips} clipe${defaultMaxClips === 1 ? '' : 's'}">
          </div>

          <details class="studio-accordion">
            <summary>
              <span class="summary-lead">${icon('sliders', 14)}<span>Opções avançadas de fala e corte</span></span>
            </summary>
            <div class="accordion-body stack-sm">
              <div class="field">
                <label for="ws-lang" class="field-label">Idioma da fala (Whisper)</label>
                <select id="ws-lang" name="whisper_language">
                  <option value="auto" ${defaultLang === 'auto' ? 'selected' : ''}>Detectar automaticamente</option>
                  <option value="pt" ${defaultLang === 'pt' ? 'selected' : ''}>Português (pt)</option>
                  <option value="en" ${defaultLang === 'en' ? 'selected' : ''}>Inglês (en)</option>
                  <option value="es" ${defaultLang === 'es' ? 'selected' : ''}>Espanhol (es)</option>
                </select>
              </div>
            </div>
          </details>

          <button type="submit" id="ws-submit-btn" class="btn btn-primary" style="inline-size:100%;">
            ${icon('play', 15)}
            <span class="btn-text">Iniciar corte e renderização 9:16</span>
          </button>

          <p id="ws-ai-hint" class="field-help"></p>
        </form>
      </section>

      <!-- Deck Direito: Fila, Broadcast Monitor, Sinais IA & Logs -->
      <section class="card job-queue-panel" aria-labelledby="ws-queue-heading">
        <div class="card-header">
          <div>
            <span class="card-kicker">PIPELINE MONITOR &amp; IA</span>
            <h2 id="ws-queue-heading" class="card-title">Fila de processamento</h2>
          </div>
          <div class="btn-row">
            <div class="tabs-inline" role="tablist" aria-label="Filtrar fila" focusgroup="tablist nomemory">
              <button type="button" class="tab-chip is-active" data-filter="all" role="tab" aria-selected="true">Todos</button>
              <button type="button" class="tab-chip" data-filter="active" role="tab" aria-selected="false">Ativos</button>
              <button type="button" class="tab-chip" data-filter="completed" role="tab" aria-selected="false">Concluídos</button>
              <button type="button" class="tab-chip" data-filter="failed" role="tab" aria-selected="false">Falhas</button>
            </div>
            <button type="button" id="ws-refresh-btn" class="btn btn-xs btn-secondary btn-icon" title="Atualizar fila" aria-label="Atualizar fila">
              ${icon('refresh', 13)}
            </button>
          </div>
        </div>

        <div id="ws-job-list" class="job-list"></div>
        <div id="ws-job-detail"></div>
      </section>
    </div>
  `;

  syncAllRangeSliders(container);

  const ffmpegBanner = container.querySelector('#ws-ffmpeg-banner');
  const modeBadge = container.querySelector('#ws-mode-badge');
  const aiHint = container.querySelector('#ws-ai-hint');
  const form = container.querySelector('#ws-form');
  const sourceInput = container.querySelector('#ws-source');
  const sourceErr = container.querySelector('#ws-source-err');
  const dropzone = container.querySelector('#ws-dropzone');
  const maxClipsRange = container.querySelector('#ws-max-clips');
  const maxClipsVal = container.querySelector('#ws-max-clips-val');
  const submitBtn = container.querySelector('#ws-submit-btn');
  const listHost = container.querySelector('#ws-job-list');
  const detailHost = container.querySelector('#ws-job-detail');

  maxClipsRange?.addEventListener('input', () => {
    const n = Number(maxClipsRange.value || 3);
    if (maxClipsVal) maxClipsVal.textContent = `${n} clipe${n === 1 ? '' : 's'}`;
  });

  container.querySelectorAll('[data-source-mode]').forEach((tab) => {
    tab.addEventListener('click', () => {
      sourceMode = tab.dataset.sourceMode;
      container.querySelectorAll('[data-source-mode]').forEach((t) => {
        const active = t === tab;
        t.classList.toggle('is-active', active);
        t.setAttribute('aria-selected', String(active));
      });
      if (sourceInput) {
        sourceInput.placeholder = sourceMode === 'file'
          ? 'C:\\Videos\\video.mp4'
          : 'https://youtube.com/watch?v=... ou caminho local';
      }
    });
  });

  const maxClipsSlider = container.querySelector('#ws-max-clips');
  maxClipsSlider?.addEventListener('input', () => {
    const n = Number(maxClipsSlider.value || 3);
    maxClipsSlider.setAttribute('aria-valuetext', `${n} clipe${n === 1 ? '' : 's'}`);
  });

  function updateEnvHints() {
    const h = store.getState().health || {};
    const mediaNotReady = h.ready === false || h.ffmpeg_ok === false || h.ffprobe_ok === false;
    if (submitBtn) {
      submitBtn.disabled = isSubmitting || mediaNotReady;
    }
    const sig = `${h.ready === false ? 0 : 1}|${h.ffmpeg_ok === false ? 0 : 1}|${h.ffprobe_ok === false ? 0 : 1}|${h.gemini_ready ? 1 : 0}`;
    if (sig === lastEnvHintsSig) return;
    lastEnvHintsSig = sig;
    if (ffmpegBanner) {
      if (mediaNotReady) {
        const title = h.ffmpeg_ok === false
          ? 'FFmpeg ausente:'
          : h.ffprobe_ok === false
            ? 'FFprobe ausente:'
            : 'Mídia indisponível:';
        const desc = h.ffmpeg_ok === false
          ? 'configure o caminho do ffmpeg.exe em Configurações para liberar a renderização.'
          : h.ffprobe_ok === false
            ? 'o binário ffprobe.exe não foi encontrado junto ao FFmpeg. Verifique em Configurações.'
            : 'verifique o FFmpeg/FFprobe em Configurações para liberar a renderização.';
        ffmpegBanner.innerHTML = `
          <div class="alert alert-error" style="margin-block-end:1rem;">
            <span><strong>${title}</strong> ${desc}</span>
            <a href="#settings" class="btn btn-xs btn-secondary">Abrir Configurações</a>
          </div>
        `;
      } else {
        ffmpegBanner.innerHTML = '';
      }
    }
    if (modeBadge) {
      modeBadge.className = `badge ${h.gemini_ready ? 'badge-completed' : 'badge-accent'}`;
      modeBadge.innerHTML = `${icon(h.gemini_ready ? 'sparkles' : 'activity', 12)}<span>${h.gemini_ready ? 'Gemini IA Ativo' : 'Sinais Locais'}</span>`;
    }
    if (aiHint) {
      aiHint.textContent = h.gemini_ready
        ? 'Análise multimodal Gemini + transcrição Whisper + renderização NVENC/x264.'
        : 'Modo offline ativo: seleção automática pelos picos de áudio, fala (VAD) e ritmo.';
    }
  }

  async function ensureJobDetail(job, forceRefresh = false) {
    if (!job) {
      detailRequestSeq += 1;
      inFlightDetailPromise = null;
      inFlightDetailJobId = null;
      needsDetailRefetch = false;
      jobDetail = null;
      detailError = null;
      loadedDetailForJob = null;
      return;
    }
    if (!forceRefresh && loadedDetailForJob === job.id && jobDetail) {
      return;
    }
    if (inFlightDetailPromise && inFlightDetailJobId === job.id) {
      if (forceRefresh) needsDetailRefetch = true;
      return inFlightDetailPromise;
    }
    const reqSeq = ++detailRequestSeq;
    loadedDetailForJob = job.id;
    detailError = null;
    inFlightDetailJobId = job.id;
    needsDetailRefetch = false;
    const req = (async () => {
      try {
        let remainingRefetches = 1;
        while (true) {
          const detail = await api.getJob(job.id);
          if (isCancelled() || reqSeq !== detailRequestSeq || selectedJobId !== job.id) return;
          jobDetail = detail;
          detailError = null;
          if (Array.isArray(detail.logs)) {
            store.seedJobLogs(job.id, detail.logs);
          }
          if (needsDetailRefetch && remainingRefetches > 0) {
            needsDetailRefetch = false;
            remainingRefetches -= 1;
            continue;
          }
          break;
        }
      } catch (err) {
        if (!isCancelled() && reqSeq === detailRequestSeq && selectedJobId === job.id) {
          jobDetail = null;
          detailError = err?.message || 'Falha ao carregar detalhes do processamento.';
        }
      } finally {
        if (inFlightDetailPromise === req) {
          inFlightDetailPromise = null;
          inFlightDetailJobId = null;
          needsDetailRefetch = false;
        }
      }
    })();
    inFlightDetailPromise = req;
    return req;
  }

  function setFilterUi(nextMode) {
    filterMode = nextMode || 'all';
    container.querySelectorAll('[data-filter]').forEach((b) => {
      const active = b.dataset.filter === filterMode;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-selected', String(active));
    });
  }

  async function applyFilterMode(nextMode) {
    pinnedCompletedJobId = null;
    setFilterUi(nextMode);
    const jobs = store.getState().jobs || [];
    const prevId = selectedJobId;
    const target = pickDefaultJob(jobs);
    selectedJobId = target ? target.id : null;
    lastStageSeen = target ? `${target.id}:${target.status}` : null;
    renderJobList(jobs);
    if (!target) {
      await ensureJobDetail(null);
      if (!isCancelled()) renderJobDetail(null);
      return;
    }
    if (target.id !== prevId || loadedDetailForJob !== target.id) {
      renderJobDetail(target);
      await ensureJobDetail(target, true);
      if (!isCancelled() && selectedJobId === target.id) {
        const latest = (store.getState().jobs || []).find((j) => j.id === target.id) || target;
        renderJobDetail(latest);
      }
    } else {
      renderJobDetail(target);
    }
  }

  async function selectJobById(clickedId) {
    if (!clickedId) return;
    pinnedCompletedJobId = null;
    const jobs = store.getState().jobs || [];
    const job = jobs.find((j) => j.id === clickedId);
    if (!job) return;
    if (filterMode !== 'all' && !filteredJobs([job]).length) {
      setFilterUi('all');
    }
    selectedJobId = clickedId;
    userToggledLogs = false;
    lastStageSeen = `${job.id}:${job.status}`;
    renderJobList(store.getState().jobs || []);
    renderJobDetail(job);
    await ensureJobDetail(job, true);
    if (!isCancelled() && selectedJobId === clickedId) {
      const latest = (store.getState().jobs || []).find((j) => j.id === clickedId) || job;
      renderJobDetail(latest);
    }
  }

  function renderJobList(jobs) {
    if (!listHost) return;
    let focusRestoreAttr = null;
    let focusRestoreId = null;
    const activeEl = document.activeElement;
    if (activeEl instanceof HTMLElement && listHost.contains(activeEl)) {
      const selBtn = activeEl.closest('[data-select-job]');
      const delBtn = activeEl.closest('[data-delete-job]');
      if (selBtn) {
        focusRestoreAttr = 'data-select-job';
        focusRestoreId = selBtn.dataset.selectJob;
      } else if (delBtn) {
        focusRestoreAttr = 'data-delete-job';
        focusRestoreId = delBtn.dataset.deleteJob;
      }
    }

    renderedListSig = listSignature(jobs);
    const rows = filteredJobs(jobs);
    if (!rows.length) {
      const hasOtherJobs = jobs.length > 0 && filterMode !== 'all';
      listHost.innerHTML = hasOtherJobs
        ? `
          <div class="card-inset muted stack-sm" style="text-align:center; padding:1.25rem; align-items:center;">
            <span>Nenhum processamento corresponde ao filtro atual.</span>
            <button type="button" id="ws-filter-show-all-btn" class="btn btn-xs btn-secondary">Mostrar todos</button>
          </div>
        `
        : `
          <div class="card-inset muted" style="text-align:center; padding:1.25rem;">
            Nenhum processamento nesta lista. Envie um vídeo ao lado para iniciar a produção.
          </div>
        `;
      listHost.querySelector('#ws-filter-show-all-btn')?.addEventListener('click', () => {
        applyFilterMode('all');
      });
      return;
    }

    listHost.innerHTML = rows.map((job) => {
      const st = statusBadgeMeta(job.status);
      const pct = progressPercent(job.progress);
      const isSel = job.id === selectedJobId;
      const active = store.isJobActive(job.status);
      return `
        <div class="job-list-item ${isSel ? 'is-selected' : ''}">
          <button type="button" class="job-list-select" data-select-job="${escapeHtml(job.id)}" ${isSel ? 'aria-current="true"' : ''}>
            <div class="job-list-top">
              <strong class="job-list-title truncate" title="${escapeHtml(job.source_url)}">${escapeHtml(shortSourceLabel(job.source_url))}</strong>
              <span class="badge ${st.cls}">${icon(st.icon, 11)}<span>${escapeHtml(st.label)}</span></span>
            </div>
            <progress class="linear-progress" value="${pct}" max="100" aria-label="Progresso do job ${escapeHtml(job.id)}"></progress>
            <div class="job-list-bottom">
              <span class="truncate">Diretor Automático • ${job.clips_count || 0} clipe(s)</span>
              <span class="tabular" style="flex-shrink:0;">${pct}% • ${escapeHtml(formatDateShort(job.created_at))}</span>
            </div>
          </button>
          <button
            type="button"
            class="btn btn-xs btn-danger-outline job-list-delete"
            data-delete-job="${escapeHtml(job.id)}"
            ${active || deletingJobIds.has(job.id) ? 'disabled' : ''}
            title="${active ? 'Cancele o processamento antes de excluir' : 'Excluir processamento'}"
            aria-label="Excluir processamento"
          >
            ${icon('trash', 13)}
            <span>Excluir</span>
          </button>
        </div>
      `;
    }).join('');

    listHost.querySelectorAll('[data-select-job]').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectJobById(btn.dataset.selectJob);
      });
    });

    listHost.querySelectorAll('[data-delete-job]').forEach((btn) => {
      btn.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const job = (store.getState().jobs || []).find((j) => j.id === btn.dataset.deleteJob);
        await handleDeleteJob(job, btn);
      });
    });

    if (focusRestoreAttr && focusRestoreId) {
      const restoreEl = listHost.querySelector(`[${focusRestoreAttr}="${CSS.escape(focusRestoreId)}"]`);
      if (restoreEl instanceof HTMLElement && !restoreEl.disabled) {
        restoreEl.focus({ preventScroll: true });
      }
    }
  }

  async function handleDeleteJob(job, triggerBtn = null) {
    if (!job || deletingJobIds.has(job.id)) return;
    if (store.isJobActive(job.status)) {
      showToast('Cancele o processamento em andamento antes de excluí-lo.', 'warning');
      return;
    }
    const { confirmed, deleteClips } = await confirmDeleteJob(job);
    if (!confirmed || isCancelled() || deletingJobIds.has(job.id)) return;
    deletingJobIds.add(job.id);
    if (triggerBtn) triggerBtn.disabled = true;
    const listDelBtn = listHost?.querySelector(`[data-delete-job="${CSS.escape(job.id)}"]`);
    if (listDelBtn) listDelBtn.disabled = true;
    try {
      await api.deleteJob(job.id, deleteClips);
      if (pinnedCompletedJobId === job.id) {
        pinnedCompletedJobId = null;
      }
      if (selectedJobId === job.id) {
        selectedJobId = null;
        loadedDetailForJob = null;
        jobDetail = null;
      }
      showToast('Processamento removido.', 'info');
      await store.refreshJobs();
      await syncFromStore();
    } catch (err) {
      if (!isCancelled()) showToast(err.message, 'error');
    } finally {
      deletingJobIds.delete(job.id);
      if (!isCancelled()) {
        const latestJob = (store.getState().jobs || []).find((j) => j.id === job.id);
        const shouldDisable = latestJob ? store.isJobActive(latestJob.status) : false;
        if (triggerBtn && triggerBtn.isConnected) triggerBtn.disabled = shouldDisable;
        const currentListDelBtn = listHost?.querySelector(`[data-delete-job="${CSS.escape(job.id)}"]`);
        if (currentListDelBtn && currentListDelBtn.isConnected) currentListDelBtn.disabled = shouldDisable;
        const currentDetailDelBtn = detailHost?.querySelector('#ws-delete-btn');
        if (currentDetailDelBtn && currentDetailDelBtn.isConnected && currentDetailJob?.id === job.id) {
          currentDetailDelBtn.disabled = shouldDisable;
        }
      }
    }
  }

  function filteredLogs(logs) {
    if (!logs || logLevelFilter === 'all') return logs || [];
    return logs.filter((e) => (e.level || 'info').toLowerCase() === logLevelFilter);
  }

  function createLogLineElement(entry) {
    const lvl = (entry.level || 'info').toLowerCase();
    const lvlCls = lvl === 'error' ? 'log-lvl-error' : lvl === 'warning' ? 'log-lvl-warning' : 'log-lvl-info';
    const ts = String(entry.ts || '').slice(11, 19) || '--:--:--';
    const line = document.createElement('div');
    line.className = 'log-line';
    line.innerHTML = `
      <span class="log-ts">${escapeHtml(ts)}</span>
      <span class="${lvlCls}">${escapeHtml(lvl.toUpperCase())}</span>
      <span>${escapeHtml(entry.message || '')}</span>
    `;
    return line;
  }

  function renderLogsIntoConsole(consoleEl, logs, jobId = selectedJobId) {
    if (!consoleEl) return;
    const allLogs = Array.isArray(logs) ? logs : [];
    const wasNearBottom = consoleEl.childElementCount === 0
      || (consoleEl.scrollHeight - consoleEl.scrollTop - consoleEl.clientHeight) < 48;

    const totalSeq = store.getJobLogSeq(jobId);
    const resetVersion = store.getJobLogResetVersion(jobId);
    const hasEmptyPlaceholder = Boolean(consoleEl.querySelector(':scope > .muted'));
    const deltaCount = totalSeq - renderedLogSeq;
    const canAppend =
      renderedLogJobId === jobId &&
      renderedLogFilter === logLevelFilter &&
      renderedLogResetVersion === resetVersion &&
      renderedLogSeq > 0 &&
      deltaCount >= 0 &&
      deltaCount <= allLogs.length;

    if (canAppend) {
      if (deltaCount > 0) {
        const delta = filteredLogs(allLogs.slice(allLogs.length - deltaCount));
        if (delta.length > 0) {
          if (hasEmptyPlaceholder) {
            consoleEl.replaceChildren();
          }
          const frag = document.createDocumentFragment();
          for (const entry of delta) {
            frag.appendChild(createLogLineElement(entry));
          }
          consoleEl.appendChild(frag);
          while (consoleEl.childElementCount > MAX_LOGS_PER_JOB) {
            consoleEl.firstElementChild?.remove();
          }
          if (wasNearBottom) {
            consoleEl.scrollTop = consoleEl.scrollHeight;
          }
        }
        renderedLogSeq = totalSeq;
      }
      return;
    }

    renderedLogJobId = jobId;
    renderedLogFilter = logLevelFilter;
    renderedLogSeq = totalSeq;
    renderedLogResetVersion = resetVersion;

    const rows = filteredLogs(allLogs).slice(-MAX_LOGS_PER_JOB);
    if (!rows.length) {
      consoleEl.innerHTML = `<div class="muted">${allLogs.length ? 'Nenhum log neste nível de filtro.' : 'Aguardando eventos do pipeline…'}</div>`;
      return;
    }
    const frag = document.createDocumentFragment();
    for (const entry of rows) {
      frag.appendChild(createLogLineElement(entry));
    }
    consoleEl.replaceChildren(frag);
    if (wasNearBottom) {
      consoleEl.scrollTop = consoleEl.scrollHeight;
    }
  }

  function mountJobDetailShell(job) {
    renderedActionsSig = '';
    renderedErrorSig = '';
    renderedTelemetrySig = '';
    renderedClipsSig = '';
    renderedLogJobId = null;
    renderedLogFilter = null;
    renderedLogSeq = 0;
    renderedLogResetVersion = -1;
    suppressDrawerToggle = false;

    const pct = progressPercent(job.progress);
    const logs = store.getJobLogs(job.id);

    detailHost.innerHTML = `
      <div id="ws-detail-card" class="card-inset stack-md">
        <div class="monitor-head">
          <div class="monitor-title-wrap">
            <div class="progress-ring-wrapper">
              <progress id="ws-detail-ring" class="progress-ring" value="${pct}" max="100" aria-label="Progresso total do processamento" style="--value:${pct};"></progress>
              <span id="ws-detail-ring-pct" class="progress-ring-content tabular" aria-hidden="true">${pct}%</span>
            </div>
            <div class="stack-xs" style="min-inline-size:0; flex:1;">
              <div class="btn-row">
                <strong id="ws-detail-title" class="truncate" style="font-size:0.9375rem;" title="${escapeHtml(job.source_url)}">${escapeHtml(shortSourceLabel(job.source_url))}</strong>
                <span id="ws-detail-status-badge" class="badge badge-neutral"></span>
              </div>
              <div id="ws-detail-subtitle" class="field-help mono truncate">
                ID ${escapeHtml(job.id)} • Preset ${escapeHtml(job.creator_preset_id)}
              </div>
              <div id="ws-detail-msg" class="field-help truncate"></div>
            </div>
          </div>

          <div id="ws-detail-actions" class="btn-row">
            <span id="ws-detail-stage-actions" class="btn-row"></span>
            <a href="#clips/${encodeURIComponent(job.id)}" class="btn btn-xs btn-secondary">${icon('video', 13)}<span>Biblioteca</span></a>
            <button type="button" class="btn btn-xs btn-danger-outline" id="ws-delete-btn" aria-label="Excluir processamento">
              ${icon('trash', 13)}
              <span>Excluir</span>
            </button>
          </div>
        </div>

        <div class="stepper">
          ${PIPELINE_STAGES.map((stage) => `
            <div class="step-item" data-stage="${escapeHtml(stage.id)}" data-state="pending">
              <strong>${escapeHtml(stage.label)}</strong>
              <span>—</span>
            </div>
          `).join('')}
        </div>

        <div id="ws-detail-error-slot"></div>
        <div id="ws-detail-telemetry-slot"></div>
        <div id="ws-detail-clips-slot"></div>

        <details id="ws-log-drawer" class="log-drawer" ${logDrawerOpen ? 'open' : ''}>
          <summary>
            <span class="summary-lead">${icon('terminal', 13)}<span id="ws-log-count-label">Logs de execução (${logs.length})</span></span>
            <span class="field-help">Stream SSE ao vivo</span>
          </summary>
          <div class="accordion-body stack-sm">
            <div class="log-toolbar">
              <div class="tabs-inline" role="tablist" aria-label="Filtrar nível de log" focusgroup="tablist nomemory">
                ${['all', 'info', 'warning', 'error'].map((lvl) => `
                  <button type="button" class="tab-chip ${logLevelFilter === lvl ? 'is-active' : ''}" data-log-level="${lvl}" role="tab" aria-selected="${logLevelFilter === lvl}">
                    ${lvl === 'all' ? 'Todos' : lvl.toUpperCase()}
                  </button>
                `).join('')}
              </div>
              <button type="button" id="ws-copy-logs-btn" class="btn btn-xs btn-secondary">${icon('copy', 12)}<span>Copiar logs</span></button>
            </div>
            <div id="ws-log-console" class="log-console"></div>
          </div>
        </details>
      </div>
    `;

    const drawerEl = detailHost.querySelector('#ws-log-drawer');
    const consoleEl = detailHost.querySelector('#ws-log-console');

    drawerEl?.querySelector('summary')?.addEventListener('click', () => {
      suppressDrawerToggle = false;
    });

    drawerEl?.addEventListener('toggle', () => {
      if (suppressDrawerToggle) {
        suppressDrawerToggle = false;
        return;
      }
      userToggledLogs = true;
      logDrawerOpen = drawerEl.open;
    });

    detailHost.querySelectorAll('[data-log-level]').forEach((btn) => {
      btn.addEventListener('click', () => {
        logLevelFilter = btn.dataset.logLevel;
        detailHost.querySelectorAll('[data-log-level]').forEach((b) => {
          b.classList.toggle('is-active', b === btn);
          b.setAttribute('aria-selected', String(b === btn));
        });
        if (currentDetailJob) {
          renderLogsIntoConsole(consoleEl, store.getJobLogs(currentDetailJob.id), currentDetailJob.id);
        }
      });
    });

    detailHost.querySelector('#ws-copy-logs-btn')?.addEventListener('click', async () => {
      if (!currentDetailJob) return;
      const text = filteredLogs(store.getJobLogs(currentDetailJob.id))
        .map((e) => `[${String(e.ts || '').slice(11, 19)}] ${(e.level || 'info').toUpperCase()} ${e.message || ''}`)
        .join('\n');
      await copyPlainText(text);
    });

    const detailDelBtn = detailHost.querySelector('#ws-delete-btn');
    detailDelBtn?.addEventListener('click', async () => {
      if (currentDetailJob) {
        await handleDeleteJob(currentDetailJob, detailDelBtn);
      }
    });
  }

  function syncJobDetailSections(job) {
    const detail = jobDetail && jobDetail.id === job.id ? jobDetail : null;
    const active = store.isJobActive(job.status);
    const pct = progressPercent(job.progress);
    const st = statusBadgeMeta(job.status);
    const logs = store.getJobLogs(job.id);
    const clips = Array.isArray(detail?.clips) ? detail.clips : [];
    const candidates = Array.isArray(detail?.candidates) ? detail.candidates : [];
    const sigInfo = detail?.signals_info || null;
    const hasTelemetry = Boolean(sigInfo || candidates.length || detail?.has_transcript || detail?.hype_curve?.length);

    if (!userToggledLogs) {
      logDrawerOpen = active || job.status === 'FAILED';
    }

    // Header ring, badge & message
    const ring = detailHost.querySelector('#ws-detail-ring');
    const ringPct = detailHost.querySelector('#ws-detail-ring-pct');
    setProgressRing(ring, pct, ringPct, `${pct}%`);
    const badgeEl = detailHost.querySelector('#ws-detail-status-badge');
    if (badgeEl) {
      badgeEl.className = `badge ${st.cls}`;
      badgeEl.innerHTML = `${icon(st.icon, 11)}<span>${escapeHtml(st.label)}</span>`;
    }
    const msgEl = detailHost.querySelector('#ws-detail-msg');
    if (msgEl) {
      msgEl.textContent = job.progress_message || STAGE_LABELS[job.status] || job.status;
    }

    // Delete button state
    const deleteBtn = detailHost.querySelector('#ws-delete-btn');
    if (deleteBtn) {
      deleteBtn.disabled = active || deletingJobIds.has(job.id);
      deleteBtn.title = active ? 'Cancele o processamento antes de excluir' : 'Excluir processamento';
    }

    // Stage-dependent action controls (Cancel / Resume)
    const actionsSig = `${job.id}:${active ? 1 : 0}:${job.status === 'FAILED' ? 1 : 0}`;
    if (actionsSig !== renderedActionsSig) {
      renderedActionsSig = actionsSig;
      clearActionFallbackTimers();
      const stageActionsEl = detailHost.querySelector('#ws-detail-stage-actions');
      if (stageActionsEl) {
        stageActionsEl.innerHTML = `
          ${active ? `<button type="button" class="btn btn-xs btn-danger-outline" id="ws-cancel-btn">${icon('x', 13)}<span>Cancelar</span></button>` : ''}
          ${job.status === 'FAILED' ? `
            <select id="ws-resume-stage-select" class="select" style="inline-size:auto; min-inline-size:8.5rem; font-size:0.75rem; padding-block:0.2rem;" aria-label="Etapa de retomada">
              <option value="">Automático (checkpoint)</option>
              <option value="DOWNLOADING_AUDIO">1. Origem</option>
              <option value="ANALYZING_SIGNALS">2. Sinais</option>
              <option value="TRANSCRIBING">3. Whisper</option>
              <option value="LLM_SCORING">4. Seleção IA</option>
              <option value="DOWNLOADING_SEGMENTS">5. Trechos</option>
              <option value="RENDERING">6. Render 9:16</option>
            </select>
            <button type="button" class="btn btn-xs btn-primary" id="ws-resume-btn">${icon('rotate-ccw', 13)}<span>Retomar</span></button>
          ` : ''}
        `;

        stageActionsEl.querySelector('#ws-cancel-btn')?.addEventListener('click', async (ev) => {
          const btn = ev.currentTarget;
          const targetJobId = job.id;
          setButtonBusy(btn, true, 'Cancelando…');
          if (cancelFallbackTimer) {
            clearTimeout(cancelFallbackTimer);
            cancelFallbackTimer = null;
          }
          try {
            const res = await api.cancelJob(targetJobId);
            if (res && (res.ok === false || res.cancelled === false)) {
              throw new Error(res.message || res.error || 'Não foi possível cancelar este processamento.');
            }
            showToast('Solicitação de cancelamento enviada.', 'info');
            cancelFallbackTimer = setTimeout(async () => {
              cancelFallbackTimer = null;
              if (disposed) return;
              try {
                await store.refreshJobs();
                if (!disposed) await syncFromStore(true);
              } catch {
                // ignora erro de refresh de segurança
              } finally {
                const latest = (store.getState().jobs || []).find((j) => j.id === targetJobId);
                if (!disposed && latest && store.isJobActive(latest.status) && btn?.isConnected) {
                  setButtonBusy(btn, false);
                }
              }
            }, 4500);
          } catch (err) {
            if (cancelFallbackTimer) {
              clearTimeout(cancelFallbackTimer);
              cancelFallbackTimer = null;
            }
            if (btn && btn.isConnected) setButtonBusy(btn, false);
            showToast(err.message, 'error');
          }
        });

        stageActionsEl.querySelector('#ws-resume-btn')?.addEventListener('click', async (ev) => {
          const btn = ev.currentTarget;
          const targetJobId = job.id;
          const stageSel = detailHost.querySelector('#ws-resume-stage-select');
          const fromStage = stageSel?.value || null;
          setButtonBusy(btn, true, 'Retomando…');
          if (resumeFallbackTimer) {
            clearTimeout(resumeFallbackTimer);
            resumeFallbackTimer = null;
          }
          try {
            await api.resumeJob(targetJobId, fromStage);
            showToast('Job recolocado na fila para retomada.', 'success');
            resumeFallbackTimer = setTimeout(async () => {
              resumeFallbackTimer = null;
              if (disposed) return;
              try {
                await store.refreshJobs();
                if (!disposed) await syncFromStore(true);
              } catch {
                // ignora erro de refresh de segurança
              } finally {
                const latest = (store.getState().jobs || []).find((j) => j.id === targetJobId);
                if (!disposed && latest && latest.status === 'FAILED' && btn?.isConnected) {
                  setButtonBusy(btn, false);
                }
              }
            }, 4500);
          } catch (err) {
            if (resumeFallbackTimer) {
              clearTimeout(resumeFallbackTimer);
              resumeFallbackTimer = null;
            }
            if (btn && btn.isConnected) setButtonBusy(btn, false);
            showToast(err.message, 'error');
          }
        });
      }
    }

    // Stepper states in place
    detailHost.querySelectorAll('.stepper .step-item[data-stage]').forEach((stepEl) => {
      const stageId = stepEl.dataset.stage;
      const sState = stepStateFor(stageId, job);
      if (stepEl.dataset.state !== sState) {
        stepEl.dataset.state = sState;
      }
      const labelSpan = stepEl.querySelector('span');
      const nextText = sState === 'done' ? 'OK' : sState === 'active' ? 'Ativo' : sState === 'error' ? 'Erro' : '—';
      if (labelSpan && labelSpan.textContent !== nextText) {
        labelSpan.textContent = nextText;
      }
    });

    // Error alerts slot
    const jobErrText = job.status === 'FAILED' && job.error_message ? job.error_message : '';
    const detErrText = detailError && !detail ? detailError : '';
    const errSig = `${jobErrText}|${detErrText}`;
    if (errSig !== renderedErrorSig) {
      renderedErrorSig = errSig;
      const errSlot = detailHost.querySelector('#ws-detail-error-slot');
      if (errSlot) {
        errSlot.innerHTML = `
          ${jobErrText ? `
            <div class="alert alert-error">
              <span>${escapeHtml(jobErrText)}</span>
            </div>
          ` : ''}
          ${detErrText ? `
            <div class="alert alert-error">
              <span>${escapeHtml(detErrText)}</span>
              <button type="button" id="ws-retry-detail-btn" class="btn btn-xs btn-secondary">Tentar novamente</button>
            </div>
          ` : ''}
        `;
        errSlot.querySelector('#ws-retry-detail-btn')?.addEventListener('click', async (ev) => {
          const btn = ev.currentTarget;
          if (!btn || btn.disabled) return;
          btn.disabled = true;
          try {
            const targetJob = (store.getState().jobs || []).find((j) => j.id === job.id) || job;
            await ensureJobDetail(targetJob, true);
            if (!isCancelled() && selectedJobId === job.id) {
              const latestJob = (store.getState().jobs || []).find((j) => j.id === job.id) || targetJob;
              renderJobDetail(latestJob);
            }
          } finally {
            if (!isCancelled() && btn.isConnected) {
              btn.disabled = false;
            }
          }
        });
      }
    }

    // Telemetry slot (KPIs, Hype SVG, Candidates drawer)
    const telemetrySig = hasTelemetry
      ? JSON.stringify({
        dur: sigInfo?.duration_seconds ?? null,
        peak: sigInfo?.peak_hype_score ?? null,
        pts: sigInfo?.point_count ?? null,
        curveLen: detail?.hype_curve?.length ?? 0,
        hasTx: Boolean(detail?.has_transcript),
        cands: candidates.map((c) => `${c.clip_id || ''}:${c.start_time}:${c.end_time}:${c.virality_score}`),
      })
      : '';
    if (telemetrySig !== renderedTelemetrySig) {
      renderedTelemetrySig = telemetrySig;
      const telemetrySlot = detailHost.querySelector('#ws-detail-telemetry-slot');
      if (telemetrySlot) {
        telemetrySlot.innerHTML = hasTelemetry ? `
          <div class="stack-sm">
            <div class="telemetry-kpis">
              ${sigInfo ? `
                <div class="kpi-tile">
                  <span class="kpi-label">Duração Origem</span>
                  <span class="kpi-value tabular">${formatDuration(sigInfo.duration_seconds)}</span>
                </div>
                <div class="kpi-tile">
                  <span class="kpi-label">Pico de Energia</span>
                  <span class="kpi-value tabular">${Math.round(Number(sigInfo.peak_hype_score || 0) * 100)}%</span>
                </div>
                <div class="kpi-tile">
                  <span class="kpi-label">Pontos Analisados</span>
                  <span class="kpi-value tabular">${Number(sigInfo.point_count || 0)}</span>
                </div>
              ` : ''}
              <div class="kpi-tile">
                <span class="kpi-label">Candidatos IA</span>
                <span class="kpi-value tabular">${candidates.length}</span>
              </div>
              <div class="kpi-tile">
                <span class="kpi-label">Transcrição</span>
                <span class="kpi-value">${detail?.has_transcript ? 'Pronta' : 'Aguardando'}</span>
              </div>
            </div>

            ${buildHypeTimelineSvg(detail)}

            ${candidates.length ? `
              <details id="ws-candidates-drawer" class="studio-accordion" ${candidatesOpen ? 'open' : ''}>
                <summary>
                  <span class="summary-lead">${icon('sparkles', 14)}<span>Candidatos identificados (${candidates.length})</span></span>
                  <span class="field-help">Timestamps e avaliação de viralidade</span>
                </summary>
                <div class="accordion-body candidates-list">
                  ${candidates.map((c, idx) => {
                    const v = Math.round(Number(c.virality_score || 0));
                    const hPct = hookPercent(c.hook_strength);
                    return `
                      <div class="candidate-row">
                        <div class="candidate-head">
                          <strong style="font-size:0.8125rem;">${escapeHtml(c.suggested_title_overlay || `Candidato #${idx + 1}`)}</strong>
                          <div class="btn-row">
                            <span class="metric-chip tabular">${formatDuration(c.start_time)} → ${formatDuration(c.end_time)}</span>
                            <span class="badge badge-accent tabular">Viral ${v}</span>
                            <span class="badge badge-neutral tabular">Gancho ${hPct}%</span>
                          </div>
                        </div>
                        ${c.reasoning ? `<p class="field-help">${escapeHtml(c.reasoning)}</p>` : ''}
                      </div>
                    `;
                  }).join('')}
                </div>
              </details>
            ` : ''}
          </div>
        ` : '';

        const candDrawerEl = telemetrySlot.querySelector('#ws-candidates-drawer');
        candDrawerEl?.addEventListener('toggle', () => {
          candidatesOpen = candDrawerEl.open;
        });
      }
    }

    // Clips strip slot
    const clipsSig = clips.length
      ? clips.map((c) => `${c.id}:${c.status}:${c.is_rerendering ? 1 : 0}:${c.media_url}:${c.title_overlay || ''}`).join('|')
      : '';
    if (clipsSig !== renderedClipsSig) {
      renderedClipsSig = clipsSig;
      const clipsSlot = detailHost.querySelector('#ws-detail-clips-slot');
      if (clipsSlot) {
        clipsSlot.innerHTML = clips.length ? `
          <div class="stack-sm">
            <div class="detail-label-row">
              <span class="field-label">${icon('film', 13)}<span>Clipes gerados (${clips.length})</span></span>
              <button type="button" class="btn btn-xs btn-secondary" id="ws-open-output-btn">${icon('folder', 13)}<span>Pasta de saída</span></button>
            </div>
            <div class="clips-strip">
              ${clips.map((c) => {
                const cst = statusBadgeMeta(c.status);
                const vScore = Math.round(Number(c.virality_score || 0));
                return `
                  <article class="clip-card ${c.is_rerendering ? 'is-rerendering' : ''}" data-ws-clip-card="${escapeHtml(c.id)}">
                    <button type="button" class="clip-poster" data-ws-play-clip="${escapeHtml(c.id)}" aria-label="Assistir e editar ${escapeHtml(c.title_overlay || c.id)}">
                      <img src="${escapeHtml(c.poster_url)}" alt="" loading="lazy">
                      <div class="clip-poster-overlay">
                        <div class="clip-hud-row">
                          ${c.is_rerendering
                            ? `<span class="badge badge-rendering">${icon('refresh', 11)}<span>Re-renderizando</span></span>`
                            : `<span class="badge ${cst.cls}">${escapeHtml(cst.label)}</span>`}
                        </div>
                        <span class="clip-play-pill">${icon('play', 16)}</span>
                        <div class="clip-hud-row">
                          <span class="clip-score-pill tabular">${icon('sparkles', 11)} ${vScore}</span>
                          <span class="clip-score-pill tabular">${formatDuration(c.duration_seconds)}</span>
                        </div>
                      </div>
                    </button>
                    <div class="clip-body" style="padding:0.5625rem 0.6875rem;">
                      <div class="clip-title truncate" title="${escapeHtml(c.title_overlay || c.id)}">${escapeHtml(c.title_overlay || `Clipe ${c.id}`)}</div>
                      <div class="btn-row">
                        <button type="button" class="btn btn-xs btn-secondary" data-ws-reveal-clip="${escapeHtml(c.id)}">${icon('folder', 12)}<span>Explorer</span></button>
                      </div>
                    </div>
                  </article>
                `;
              }).join('')}
            </div>
          </div>
        ` : '';

        clipsSlot.querySelectorAll('.clip-poster img').forEach((img) => {
          img.addEventListener('load', () => {
            img.hidden = false;
          });
          img.addEventListener('error', () => {
            img.hidden = true;
          });
        });

        const wsOutBtn = clipsSlot.querySelector('#ws-open-output-btn');
        wsOutBtn?.addEventListener('click', async () => {
          if (wsOutBtn.disabled) return;
          wsOutBtn.disabled = true;
          try {
            await api.openFolder('output');
          } catch (err) {
            if (!disposed) showToast(err.message, 'error');
          } finally {
            if (!disposed && wsOutBtn.isConnected) wsOutBtn.disabled = false;
          }
        });

        clipsSlot.querySelectorAll('[data-ws-play-clip]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const currentClips = (jobDetail && jobDetail.id === job.id && Array.isArray(jobDetail.clips))
              ? jobDetail.clips
              : clips;
            const clip = currentClips.find((c) => c.id === btn.dataset.wsPlayClip);
            if (!clip) return;
            const jobId = job.id;
            openClipPlayerModal(clip, {
              clipsList: currentClips,
              onUpdated: async (updated) => {
                if (disposed || selectedJobId !== jobId) return;
                if (updated?.id && patchJobDetailClipInPlace(updated)) {
                  return;
                }
                const latestJob = (store.getState().jobs || []).find((j) => j.id === jobId);
                if (!latestJob) return;
                await ensureJobDetail(latestJob, true);
                if (disposed || selectedJobId !== jobId) return;
                const refreshed = (store.getState().jobs || []).find((j) => j.id === jobId) || latestJob;
                renderJobDetail(refreshed);
              },
            });
          });
        });

        clipsSlot.querySelectorAll('[data-ws-reveal-clip]').forEach((btn) => {
          btn.addEventListener('click', async () => {
            if (btn.disabled) return;
            btn.disabled = true;
            try {
              await api.revealClip(btn.dataset.wsRevealClip);
            } catch (err) {
              if (!disposed) showToast(err.message, 'error');
            } finally {
              if (!disposed && btn.isConnected) btn.disabled = false;
            }
          });
        });
      }
    }

    // Log drawer & console (preserve scroll + drawer state)
    const drawerEl = detailHost.querySelector('#ws-log-drawer');
    if (drawerEl && !userToggledLogs && drawerEl.open !== logDrawerOpen) {
      suppressDrawerToggle = true;
      drawerEl.open = logDrawerOpen;
    }
    const countLabel = detailHost.querySelector('#ws-log-count-label');
    if (countLabel) {
      countLabel.textContent = `Logs de execução (${logs.length})`;
    }
    const consoleEl = detailHost.querySelector('#ws-log-console');
    renderLogsIntoConsole(consoleEl, logs, job.id);
  }

  function renderJobDetail(job) {
    if (!detailHost) return;
    if (!job) {
      clearActionFallbackTimers();
      currentDetailJob = null;
      renderedDetailJobId = null;
      renderedDetailStatus = null;
      renderedDetailError = '';
      renderedDetailLastActiveStage = '';
      renderedActionsSig = '';
      renderedErrorSig = '';
      renderedTelemetrySig = '';
      renderedClipsSig = '';
      renderedLogJobId = null;
      renderedLogFilter = null;
      renderedLogSeq = 0;
      renderedLogResetVersion = -1;
      detailHost.innerHTML = '';
      return;
    }

    currentDetailJob = job;
    const isSameJobShell = renderedDetailJobId === job.id && Boolean(detailHost.querySelector('#ws-detail-card'));
    renderedDetailJobId = job.id;
    renderedDetailStatus = job.status;
    renderedDetailError = job.error_message || '';
    renderedDetailLastActiveStage = job.last_active_stage || '';

    if (!isSameJobShell) {
      if (!userToggledLogs) {
        logDrawerOpen = store.isJobActive(job.status) || job.status === 'FAILED';
      }
      mountJobDetailShell(job);
    }
    syncJobDetailSections(job);
  }

  async function syncFromStore(forceDetailRefresh = false) {
    if (isCancelled()) return;
    updateEnvHints();
    const jobs = store.getState().jobs || [];
    const target = pickDefaultJob(jobs);
    const expectedId = target ? target.id : null;
    selectedJobId = expectedId;
    lastStageSeen = target ? `${target.id}:${target.status}` : null;
    renderJobList(jobs);
    await ensureJobDetail(target, forceDetailRefresh);
    if (isCancelled() || selectedJobId !== expectedId) return;
    const latest = expectedId
      ? (store.getState().jobs || []).find((j) => j.id === expectedId) || target
      : null;
    renderJobDetail(latest);
  }

  function setSourceMode(mode) {
    sourceMode = mode;
    container.querySelectorAll('[data-source-mode]').forEach((t) => {
      const active = t.dataset.sourceMode === mode;
      t.classList.toggle('is-active', active);
      t.setAttribute('aria-selected', String(active));
    });
    if (sourceInput) {
      sourceInput.placeholder = mode === 'file'
        ? 'C:\\Videos\\video.mp4'
        : 'https://youtube.com/watch?v=... ou caminho local';
    }
  }

  sourceInput?.addEventListener('input', () => {
    setFieldError(sourceInput, '');
  });

  const tipBtn = container.querySelector('.help-tip-btn');
  const tipPop = container.querySelector('#ws-ingest-tip');
  if (tipBtn && tipPop && typeof tipPop.togglePopover === 'function') {
    tipBtn.addEventListener('click', () => {
      try {
        tipPop.togglePopover({ source: tipBtn });
      } catch {
        try { tipPop.togglePopover(); } catch { /* ignore */ }
      }
    });
  }

  const pickFileBtn = container.querySelector('#ws-pick-file-btn');
  pickFileBtn?.addEventListener('click', async () => {
    pickFileBtn.disabled = true;
    try {
      const res = await api.pickFile();
      if (disposed) return;
      if (res.supported && res.path && sourceInput) {
        setSourceMode('file');
        sourceInput.value = res.path;
        setFieldError(sourceInput, '');
      } else if (!res.supported) {
        showToast(res.message || 'Cole o caminho do arquivo ou uma URL.', 'info');
      }
    } catch (err) {
      if (!disposed) showToast(err.message, 'error');
    } finally {
      if (!disposed && pickFileBtn.isConnected) pickFileBtn.disabled = false;
    }
  });

  if (dropzone) {
    dropzone.addEventListener('dragover', (ev) => {
      ev.preventDefault();
      dropzone.classList.add('is-dragover');
    });
    dropzone.addEventListener('dragleave', (ev) => {
      if (ev.relatedTarget instanceof Node && dropzone.contains(ev.relatedTarget)) return;
      dropzone.classList.remove('is-dragover');
    });
    dropzone.addEventListener('drop', (ev) => {
      ev.preventDefault();
      dropzone.classList.remove('is-dragover');
      clearTimeout(pendingDropToastTimer);
      pendingDropToastTimer = null;
      const file = ev.dataTransfer?.files?.[0];
      if (file && file.path && sourceInput) {
        setSourceMode('file');
        sourceInput.value = file.path;
        setFieldError(sourceInput, '');
      } else if (file) {
        const msg = 'Arraste pelo desktop ou use "Procurar" para preencher o caminho completo.';
        if (typeof window !== 'undefined' && window.pywebview) {
          pendingDropToastTimer = setTimeout(() => {
            pendingDropToastTimer = null;
            if (!disposed) showToast(msg, 'info');
          }, 180);
        } else {
          showToast(msg, 'info');
        }
      }
    });
  }

  form?.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (isSubmitting) return;
    const raw = sourceInput?.value.trim() || '';
    if (!raw) {
      setFieldError(sourceInput, 'Informe o caminho de um vídeo ou cole uma URL.');
      sourceInput?.focus();
      return;
    }
    setFieldError(sourceInput, '');

    isSubmitting = true;
    setButtonBusy(submitBtn, true, 'Iniciando…');
    try {
      const created = await api.createJob({
        source_url: raw,
        preset_id: 'default',
        max_clips: Number(container.querySelector('#ws-max-clips')?.value || 3),
        whisper_language: container.querySelector('#ws-lang')?.value || 'auto',
      });
      if (disposed) return;
      pinnedCompletedJobId = null;
      setFilterUi('all');
      selectedJobId = created.id;
      userToggledLogs = false;
      if (sourceInput) sourceInput.value = '';
      showToast('Processamento adicionado à fila!', 'success');
      await store.refreshJobs();
      if (disposed) return;
      await syncFromStore(true);
    } catch (err) {
      if (!disposed) {
        const msg = err?.message || 'Erro ao iniciar processamento.';
        if (
          err instanceof APIRequestError &&
          (err.status === 422 || err.status === 400 || err.status === 404) &&
          !(err.status === 400 && /ffmpeg|ffprobe/i.test(msg))
        ) {
          setFieldError(sourceInput, msg);
          sourceInput?.focus();
        } else {
          showToast(msg, 'error', 6000);
        }
      }
    } finally {
      isSubmitting = false;
      if (!disposed) {
        setButtonBusy(submitBtn, false);
        updateEnvHints();
      }
    }
  });

  container.querySelectorAll('[data-filter]').forEach((chip) => {
    chip.addEventListener('click', () => {
      applyFilterMode(chip.dataset.filter);
    });
  });

  const refreshBtn = container.querySelector('#ws-refresh-btn');
  refreshBtn?.addEventListener('click', async () => {
    refreshBtn.disabled = true;
    try {
      await store.refreshJobs();
      await syncFromStore(true);
    } catch (err) {
      showToast(err?.message || 'Falha ao atualizar fila.', 'error');
    } finally {
      if (refreshBtn) refreshBtn.disabled = false;
    }
  });

  function listSignature(jobs) {
    return filteredJobs(jobs)
      .map((j) => `${j.id}:${j.status}:${j.clips_count || 0}:${j.id === selectedJobId ? 1 : 0}`)
      .join('|');
  }

  function updateProgressInPlace(jobs, target) {
    if (listHost) {
      for (const job of filteredJobs(jobs)) {
        const btn = listHost.querySelector(`[data-select-job="${CSS.escape(job.id)}"]`);
        if (!btn) continue;
        const pct = progressPercent(job.progress);
        const prog = btn.querySelector('progress.linear-progress');
        if (prog) prog.value = pct;
        const metaSpan = btn.querySelector('.job-list-bottom > span:last-child');
        if (metaSpan) metaSpan.textContent = `${pct}% • ${formatDateShort(job.created_at)}`;
      }
    }
    if (detailHost && target && target.id === renderedDetailJobId) {
      const pct = progressPercent(target.progress);
      const ring = detailHost.querySelector('#ws-detail-ring');
      const ringPct = detailHost.querySelector('#ws-detail-ring-pct');
      setProgressRing(ring, pct, ringPct, `${pct}%`);
      const msgEl = detailHost.querySelector('#ws-detail-msg');
      if (msgEl) msgEl.textContent = target.progress_message || STAGE_LABELS[target.status] || target.status;
    }
  }

  const TELEMETRY_REFRESH_STAGES = new Set([
    'ANALYZING_SIGNALS',
    'TRANSCRIBING',
    'LLM_SCORING',
    'DOWNLOADING_SEGMENTS',
    'RENDERING',
    'COMPLETED',
    'FAILED',
    'CANCELLED',
  ]);

  const unsubState = store.subscribe(() => {
    if (isCancelled()) return;
    updateEnvHints();
    const jobs = store.getState().jobs || [];
    if (
      filterMode === 'active' &&
      selectedJobId &&
      renderedDetailJobId === selectedJobId &&
      store.isJobActive(renderedDetailStatus)
    ) {
      const curSel = jobs.find((j) => j.id === selectedJobId);
      if (curSel && !store.isJobActive(curSel.status)) {
        pinnedCompletedJobId = curSel.id;
      }
    }
    const target = pickDefaultJob(jobs);
    selectedJobId = target ? target.id : null;
    const nextSig = listSignature(jobs);
    const sameList = nextSig === renderedListSig;
    const sameDetail =
      (target?.id || null) === renderedDetailJobId &&
      (target?.status || null) === renderedDetailStatus &&
      (target?.error_message || '') === renderedDetailError &&
      (target?.last_active_stage || '') === renderedDetailLastActiveStage;

    if (sameList && sameDetail) {
      updateProgressInPlace(jobs, target);
      return;
    }

    if (!sameList) {
      renderedListSig = nextSig;
      renderJobList(jobs);
    }
    const stageKey = target ? `${target.id}:${target.status}` : null;
    if (target && stageKey !== lastStageSeen) {
      lastStageSeen = stageKey;
      if (TELEMETRY_REFRESH_STAGES.has(target.status)) {
        const targetId = target.id;
        renderJobDetail(target);
        ensureJobDetail(target, true).then(() => {
          if (!isCancelled() && selectedJobId === targetId) {
            const latest = (store.getState().jobs || []).find((j) => j.id === targetId) || target;
            renderJobDetail(latest);
          }
        });
        return;
      }
    }
    renderJobDetail(target);
  });

  const unsubLog = store.on('job_log', (entry) => {
    if (isCancelled() || !entry || entry.job_id !== selectedJobId) return;
    const consoleEl = detailHost?.querySelector('#ws-log-console');
    if (consoleEl) {
      const logs = store.getJobLogs(selectedJobId);
      renderLogsIntoConsole(consoleEl, logs, selectedJobId);
      const countLabel = detailHost?.querySelector('#ws-log-count-label');
      if (countLabel) countLabel.textContent = `Logs de execução (${logs.length})`;
    }
  });

  const unsubDone = store.on('job_completed', async (data) => {
    if (isCancelled()) return;
    const doneId = data?.id || data?.job_id;
    if (filterMode === 'active' && doneId && doneId === selectedJobId) {
      pinnedCompletedJobId = doneId;
    }
    try {
      await store.refreshJobs();
      if (!isCancelled() && doneId && doneId === selectedJobId) {
        const job = (store.getState().jobs || []).find((j) => j.id === selectedJobId);
        await ensureJobDetail(job, true);
        if (!isCancelled() && selectedJobId === doneId) {
          const latest = (store.getState().jobs || []).find((j) => j.id === doneId) || job;
          renderJobDetail(latest);
        }
      }
    } catch (err) {
      if (!isCancelled()) showToast(err?.message || 'Falha ao atualizar fila.', 'error');
    }
  });

  function patchStripCardDom(cardEl, clip) {
    const rerendering = Boolean(clip.is_rerendering);
    cardEl.classList.toggle('is-rerendering', rerendering);
    const posterBtn = cardEl.querySelector('.clip-poster');
    if (posterBtn) {
      posterBtn.setAttribute('aria-label', `Assistir e editar ${clip.title_overlay || clip.id}`);
    }
    const img = cardEl.querySelector('.clip-poster img');
    if (img) {
      if (!clip.poster_url) {
        img.hidden = true;
      } else if (img.getAttribute('src') !== clip.poster_url) {
        img.hidden = false;
        img.src = clip.poster_url;
      }
    }
    const badge = cardEl.querySelector('.clip-hud-row .badge');
    if (badge) {
      if (rerendering) {
        badge.className = 'badge badge-rendering';
        badge.innerHTML = `${icon('refresh', 11)}<span>Re-renderizando</span>`;
      } else {
        const cst = statusBadgeMeta(clip.status);
        badge.className = `badge ${cst.cls}`;
        badge.textContent = cst.label;
      }
    }
    const titleEl = cardEl.querySelector('.clip-title');
    if (titleEl) {
      titleEl.title = clip.title_overlay || clip.id;
      titleEl.textContent = clip.title_overlay || `Clipe ${clip.id}`;
    }
  }

  function computeClipsSig(list) {
    return list.length
      ? list.map((c) => `${c.id}:${c.status}:${c.is_rerendering ? 1 : 0}:${c.media_url}:${c.title_overlay || ''}`).join('|')
      : '';
  }

  function patchJobDetailClipInPlace(updatedClip) {
    if (!updatedClip?.id || !jobDetail || !Array.isArray(jobDetail.clips)) return false;
    const idx = jobDetail.clips.findIndex((c) => c.id === updatedClip.id);
    if (idx < 0) return false;
    const nextClips = [...jobDetail.clips];
    nextClips[idx] = updatedClip;
    jobDetail.clips = nextClips;
    renderedClipsSig = computeClipsSig(nextClips);
    const cardEl = detailHost?.querySelector(`[data-ws-clip-card="${CSS.escape(updatedClip.id)}"]`);
    if (!cardEl) return false;
    patchStripCardDom(cardEl, updatedClip);
    return true;
  }

  function patchJobDetailClipRerendering(clipId, isRerendering) {
    if (!clipId || !jobDetail || !Array.isArray(jobDetail.clips)) return false;
    const idx = jobDetail.clips.findIndex((c) => c.id === clipId);
    if (idx < 0) return false;
    const nextClip = { ...jobDetail.clips[idx], is_rerendering: isRerendering };
    return patchJobDetailClipInPlace(nextClip);
  }

  const unsubClipEvents = ['clip_updated', 'clip_rerendering', 'clip_rerender_failed', 'clip_rerender_cancelled'].map((evName) =>
    store.on(evName, async (ev) => {
      if (disposed || !selectedJobId) return;
      if (ev?.job_id && ev.job_id !== selectedJobId) return;
      const cid = ev?.id || ev?.clip_id;
      if (evName === 'clip_rerendering' && patchJobDetailClipRerendering(cid, true)) {
        return;
      }
      if ((evName === 'clip_rerender_failed' || evName === 'clip_rerender_cancelled') && patchJobDetailClipRerendering(cid, false)) {
        return;
      }
      if (evName === 'clip_updated' && ev?.id && patchJobDetailClipInPlace(ev)) {
        return;
      }
      const jobId = selectedJobId;
      const job = (store.getState().jobs || []).find((j) => j.id === jobId);
      if (!job) return;
      await ensureJobDetail(job, true);
      if (!disposed && selectedJobId === jobId) {
        const latest = (store.getState().jobs || []).find((j) => j.id === jobId) || job;
        renderJobDetail(latest);
      }
    })
  );

  const unsubDrop = store.on('file_dropped', (data) => {
    clearTimeout(pendingDropToastTimer);
    pendingDropToastTimer = null;
    if (disposed || !data?.path || !sourceInput) return;
    setSourceMode('file');
    sourceInput.value = data.path;
    store.consumeDraftSource();
    setFieldError(sourceInput, '');
  });

  const onSelectJobEvent = (ev) => {
    if (disposed || !ev?.detail?.jobId) return;
    selectJobById(ev.detail.jobId);
  };
  window.addEventListener('autoclip:select-job', onSelectJobEvent);

  updateEnvHints();
  const initialJobs = store.getState().jobs || [];
  const initialTarget = pickDefaultJob(initialJobs);
  selectedJobId = initialTarget ? initialTarget.id : null;
  lastStageSeen = initialTarget ? `${initialTarget.id}:${initialTarget.status}` : null;
  renderJobList(initialJobs);
  renderJobDetail(initialTarget);
  syncFromStore(true).catch(() => {});

  return () => {
    disposed = true;
    clearTimeout(pendingDropToastTimer);
    clearActionFallbackTimers();
    if (signal && typeof signal.removeEventListener === 'function') {
      signal.removeEventListener('abort', onAbort);
    }
    window.removeEventListener('autoclip:select-job', onSelectJobEvent);
    unsubState();
    unsubLog();
    unsubDone();
    unsubDrop();
    unsubClipEvents.forEach((fn) => fn());
  };
}
