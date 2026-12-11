import { api, APIRequestError } from '../api.js';
import { store } from '../store.js';
import {
  icon,
  escapeHtml,
  showToast,
  formatBytes,
  confirmDialog,
  copyPlainText,
  setButtonBusy,
  syncAllRangeSliders,
} from '../ui.js';

const BUILTIN_GEMINI_MODELS = [
  'gemini-4-hydrogen',
  'gemini-3.8-flash',
  'gemini-4-carbon',
  'gemini-4-argon',
  'gemini-2.5-flash',
  'gemini-2.5-pro',
];

const WHISPER_MODELS = ['tiny', 'base', 'small', 'medium', 'large-v3'];

export function renderSettings(container, { setBeforeLeaveGuard = null } = {}) {
  const st = store.getState();
  const s = st.settings || {};
  const h = st.health || {};
  const schema = st.schemaDefaults || {};
  const presets = st.presets || [];
  const hw = h.hw_encoders || { available: ['libx264'], recommended: 'libx264', gpu_accelerated: false };

  const baseGeminiModels = Array.isArray(schema.gemini_models) && schema.gemini_models.length
    ? schema.gemini_models
    : BUILTIN_GEMINI_MODELS;
  const whisperModelsList = Array.isArray(schema.whisper_models) && schema.whisper_models.length
    ? schema.whisper_models
    : WHISPER_MODELS;

  const selectedGeminiModel = s.gemini_model || baseGeminiModels[0];
  const geminiModels = baseGeminiModels.includes(selectedGeminiModel)
    ? baseGeminiModels
    : [selectedGeminiModel, ...baseGeminiModels];

  const encoderOptions = Array.from(
    new Set(['auto', ...(Array.isArray(hw.available) ? hw.available : []), 'libx264', 'h264_nvenc', 'h264_amf', 'h264_qsv'])
  );

  const initialTheme = st.theme || 'dark';
  const watermarkPct = Math.round((Number(s.disk_watermark) || 0.85) * 100);
  const beamSize = Math.max(1, Math.min(10, Number(s.whisper_beam_size ?? 3) || 3));
  const beamPresets = [
    { val: 2, label: '2 — Rápido' },
    { val: 3, label: '3 — Equilibrado' },
    { val: 5, label: '5 — Precisão' },
  ];
  const beamOptions = beamPresets.some((b) => b.val === beamSize)
    ? beamPresets
    : [...beamPresets, { val: beamSize, label: `${beamSize} — Personalizado` }].sort((a, b) => a.val - b.val);

  container.innerHTML = `
    <form id="settings-form" class="col" style="gap: 1.125rem;" novalidate>
      <div class="settings-bento">
        <section class="section-card" aria-label="Aparência e Tema">
          <div class="section-card-head">
            <div>
              <h2 class="section-card-title">${icon('sliders', 16)} Aparência do Estúdio</h2>
              <p class="section-card-desc">Paleta adaptativa com <code class="mono">light-dark()</code> e contraste calibrado</p>
            </div>
          </div>

          <div class="theme-choice-grid" role="group" aria-label="Escolha o tema da interface">
            <button type="button" class="theme-card-btn" data-theme-choice="dark" aria-pressed="${initialTheme === 'dark'}">
              <div class="row" style="gap: 0.45rem;">${icon('moon', 15)} <strong>Escuro Obsidian</strong></div>
              <span class="muted" style="font-size: 0.76rem; text-align: start;">Cabine de edição Broadcast com baixo reflexo</span>
            </button>

            <button type="button" class="theme-card-btn" data-theme-choice="light" aria-pressed="${initialTheme === 'light'}">
              <div class="row" style="gap: 0.45rem;">${icon('sun', 15)} <strong>Claro Papel</strong></div>
              <span class="muted" style="font-size: 0.76rem; text-align: start;">Superfície quente de alta legibilidade diurna</span>
            </button>

            <button type="button" class="theme-card-btn" data-theme-choice="system" aria-pressed="${initialTheme === 'system'}">
              <div class="row" style="gap: 0.45rem;">${icon('monitor', 15)} <strong>Sistema Windows</strong></div>
              <span class="muted" style="font-size: 0.76rem; text-align: start;">Alterna automaticamente conforme o tema do SO</span>
            </button>
          </div>
        </section>

        <section class="section-card" aria-label="Credenciais e Modelos Gemini AI">
          <div class="section-card-head">
            <div>
              <h2 class="section-card-title">${icon('sparkles', 16)} Gemini AI & Roteirização</h2>
              <p class="section-card-desc">Chave salva no cofre seguro do Windows (Keyring)</p>
            </div>
            <span id="api-key-status-badge" class="badge ${s.has_api_key ? 'badge-completed' : 'badge-failed'}">
              ${s.api_key_from_env ? 'Via ENV' : s.has_api_key ? `Salva (${escapeHtml(s.api_key_preview || '***')})` : 'Sem chave'}
            </span>
          </div>

          ${
            s.api_key_from_env
              ? `<div class="callout callout-info" style="margin-block-end: 0.75rem;">
                   A variável de ambiente <code class="mono">GEMINI_API_KEY</code> está ativa e tem prioridade sobre a chave local.
                 </div>`
              : ''
          }

          <div class="field-group">
            <label for="set-api-key" class="field-label">Nova Chave Gemini API</label>
            <div class="row" style="gap: 0.4rem;">
              <input
                type="password"
                id="set-api-key"
                class="input mono"
                autocomplete="off"
                placeholder="${s.has_api_key ? 'Deixe em branco para manter a chave atual' : 'Cole AIzaSy...'}"
              />
              <button type="button" class="btn btn-secondary btn-sm" id="btn-toggle-key" aria-pressed="false" aria-label="Mostrar chave">
                ${icon('eye', 14)}
              </button>
            </div>
          </div>

          <div class="form-row-grid" style="margin-block-start: 0.75rem;">
            <div class="field-group">
              <label for="set-gemini-model" class="field-label">Modelo Gemini Padrão</label>
              <select id="set-gemini-model" class="select">
                ${geminiModels
                  .map(
                    (m) =>
                      `<option value="${escapeHtml(m)}" ${selectedGeminiModel === m ? 'selected' : ''}>${escapeHtml(m)}</option>`
                  )
                  .join('')}
              </select>
            </div>
            <div class="field-group">
              <label for="set-output-lang" class="field-label">Idioma dos Títulos & Legendas</label>
              <select id="set-output-lang" class="select">
                <option value="pt-br" ${(s.output_language || 'pt-br') === 'pt-br' ? 'selected' : ''}>Português (Brasil)</option>
                <option value="en" ${s.output_language === 'en' ? 'selected' : ''}>English</option>
                <option value="es" ${s.output_language === 'es' ? 'selected' : ''}>Español</option>
              </select>
            </div>
            <div class="field-group">
              <label for="set-max-clips" class="field-label">Clipes padrão por Job</label>
              <input type="number" id="set-max-clips" class="input mono" min="1" max="10" value="${Number(s.default_max_clips ?? 3)}" />
            </div>
          </div>

          <div class="btn-row" style="margin-block-start: 0.85rem;">
            <button type="button" class="btn btn-secondary btn-sm" id="btn-test-gemini">
              ${icon('zap', 14)} Testar Chave Gemini
            </button>
            <button
              type="button"
              class="btn btn-danger-outline btn-sm"
              id="btn-clear-key"
              ${s.has_api_key && !s.api_key_from_env ? '' : 'hidden'}
            >
              Remover chave do cofre
            </button>
            <span id="gemini-test-msg" class="field-hint"></span>
          </div>
        </section>

        <section class="section-card" aria-label="Transcrição Local Whisper">
          <div class="section-card-head">
            <div>
              <h2 class="section-card-title">${icon('cpu', 16)} Transcrição Local (faster-whisper)</h2>
              <p class="section-card-desc">Reconhecimento de voz offline e alinhamento por palavra</p>
            </div>
            <span id="settings-cuda-badge" class="badge ${h.whisper_cuda_ready ? 'badge-signal' : 'badge-neutral'}">
              ${h.whisper_cuda_ready ? 'CUDA Pronto' : 'Modo CPU'}
            </span>
          </div>

          <div class="form-row-grid">
            <div class="field-group">
              <label for="set-whisper-model" class="field-label">Tamanho do Modelo</label>
              <select id="set-whisper-model" class="select">
                ${whisperModelsList.map(
                  (wm) =>
                    `<option value="${escapeHtml(wm)}" ${(s.whisper_model || 'small') === wm ? 'selected' : ''}>${escapeHtml(wm)}</option>`
                ).join('')}
              </select>
            </div>
            <div class="field-group">
              <label for="set-whisper-device" class="field-label">Dispositivo</label>
              <select id="set-whisper-device" class="select">
                <option value="auto" ${(s.whisper_device || 'auto') === 'auto' ? 'selected' : ''}>Automático</option>
                <option value="cpu" ${s.whisper_device === 'cpu' ? 'selected' : ''}>CPU (Seguro)</option>
                <option value="cuda" ${s.whisper_device === 'cuda' ? 'selected' : ''}>NVIDIA CUDA</option>
              </select>
            </div>
            <div class="field-group">
              <label for="set-whisper-compute" class="field-label">Precisão</label>
              <select id="set-whisper-compute" class="select">
                <option value="int8" ${(s.whisper_compute_type || 'int8') === 'int8' ? 'selected' : ''}>int8 (Rápido)</option>
                <option value="int8_float16" ${s.whisper_compute_type === 'int8_float16' ? 'selected' : ''}>int8_float16 (Híbrido GPU)</option>
                <option value="float16" ${s.whisper_compute_type === 'float16' ? 'selected' : ''}>float16 (GPU)</option>
                <option value="float32" ${s.whisper_compute_type === 'float32' ? 'selected' : ''}>float32</option>
                <option value="default" ${s.whisper_compute_type === 'default' ? 'selected' : ''}>default (Automático)</option>
              </select>
            </div>
          </div>

          <div class="form-row-grid" style="margin-block-start: 0.75rem;">
            <div class="field-group">
              <label for="set-whisper-lang" class="field-label">Idioma padrão da fala</label>
              <select id="set-whisper-lang" class="select">
                <option value="auto" ${(s.whisper_language || 'auto') === 'auto' ? 'selected' : ''}>Detectar automaticamente</option>
                <option value="pt" ${s.whisper_language === 'pt' ? 'selected' : ''}>Português (pt)</option>
                <option value="en" ${s.whisper_language === 'en' ? 'selected' : ''}>Inglês (en)</option>
                <option value="es" ${s.whisper_language === 'es' ? 'selected' : ''}>Espanhol (es)</option>
              </select>
            </div>
            <div class="field-group">
              <label for="set-whisper-threads" class="field-label">Threads CPU Whisper</label>
              <input type="number" id="set-whisper-threads" class="input mono" min="1" max="32" value="${Number(s.whisper_cpu_threads ?? 2)}" />
            </div>
            <div class="field-group">
              <label for="set-whisper-beam" class="field-label">Qualidade (Beam Size)</label>
              <select id="set-whisper-beam" class="select">
                ${beamOptions
                  .map(
                    (b) =>
                      `<option value="${b.val}" ${beamSize === b.val ? 'selected' : ''}>${escapeHtml(b.label)}</option>`
                  )
                  .join('')}
              </select>
            </div>
          </div>

          <div class="col" style="gap: 0.5rem; margin-block-start: 0.85rem;">
            <div class="row-between">
              <span class="field-label" style="margin: 0;">Cache do Modelo Local</span>
              <span class="mono muted" id="whisper-status-text" style="font-size: 0.75rem;">
                ${escapeHtml(h.whisper_status?.message || 'Pronto para verificar')}
              </span>
            </div>
            <progress
              id="whisper-dl-progress"
              class="linear-progress linear-progress-cyan"
              max="100"
              value="${h.whisper_status?.status === 'ready' ? 100 : 0}"
            ></progress>
            <div class="btn-row">
              <button type="button" class="btn btn-secondary btn-sm" id="btn-check-whisper">
                ${icon('refresh', 14)} Verificar cache
              </button>
              <button type="button" class="btn btn-primary btn-sm" id="btn-download-whisper">
                ${icon('upload', 14)} Baixar / Atualizar modelo
              </button>
            </div>
          </div>
        </section>

        <section class="section-card" aria-label="Pastas, Encoder GPU e Padrões">
          <div class="section-card-head">
            <div>
              <h2 class="section-card-title">${icon('folder', 16)} Pastas, Encoder GPU & Padrões</h2>
              <p class="section-card-desc">Aceleração por hardware NVENC/AMF/QSV e armazenamento</p>
            </div>
            <span id="settings-encoder-rec-badge" class="badge ${hw.gpu_accelerated ? 'badge-completed' : 'badge-neutral'}">
              Rec: ${escapeHtml((hw.recommended || 'libx264').toUpperCase())}
            </span>
          </div>

          ${
            s.data_dir_from_env || s.output_dir_from_env
              ? `<div class="callout callout-info" style="margin-block-end: 0.75rem;">
                   ${
                     s.output_dir_from_env && s.data_dir_from_env
                       ? 'As variáveis de ambiente <code class="mono">AUTOCLIP_OUTPUT_DIR</code> e <code class="mono">AUTOCLIP_DATA_DIR</code> estão ativas e têm prioridade sobre os caminhos salvos.'
                       : s.output_dir_from_env
                         ? 'A variável de ambiente <code class="mono">AUTOCLIP_OUTPUT_DIR</code> está ativa e tem prioridade sobre a pasta de saída local.'
                         : 'A variável de ambiente <code class="mono">AUTOCLIP_DATA_DIR</code> está ativa e tem prioridade sobre a pasta de dados local.'
                   }
                 </div>`
              : ''
          }

          <div class="field-group">
            <label for="set-output-dir" class="field-label">Pasta de Clipes Exportados (MP4)</label>
            <div class="row" style="gap: 0.4rem;">
              <input type="text" id="set-output-dir" class="input mono" value="${escapeHtml(s.output_dir || '')}" placeholder="${escapeHtml(s.effective_output_dir || '')}" />
              <button type="button" class="btn btn-secondary btn-sm" id="btn-pick-output" title="Escolher pasta" aria-label="Escolher pasta de clipes exportados">${icon('folder', 14)}</button>
            </div>
          </div>

          <div class="field-group" style="margin-block-start: 0.65rem;">
            <label for="set-temp-dir" class="field-label">Pasta de Dados, Cache & Banco SQLite</label>
            <div class="row" style="gap: 0.4rem;">
              <input type="text" id="set-temp-dir" class="input mono" value="${escapeHtml(s.data_dir || '')}" placeholder="${escapeHtml(s.effective_data_dir || '')}" />
              <button type="button" class="btn btn-secondary btn-sm" id="btn-pick-temp" title="Escolher pasta" aria-label="Escolher pasta de dados, cache e banco SQLite">${icon('folder', 14)}</button>
            </div>
          </div>

          <div class="form-row-grid" style="margin-block-start: 0.75rem;">
            <div class="field-group">
              <label for="set-encoder" class="field-label">Encoder de Vídeo H.264</label>
              <select id="set-encoder" class="select">
                ${encoderOptions
                  .map(
                    (enc) =>
                      `<option value="${escapeHtml(enc)}" ${(s.render_encoder || 'auto') === enc ? 'selected' : ''}>${escapeHtml(
                        enc === 'auto' ? `Automático (${hw.recommended || 'libx264'})` : enc
                      )}</option>`
                  )
                  .join('')}
              </select>
            </div>
            <div class="field-group">
              <label for="set-threads" class="field-label">Threads FFmpeg</label>
              <input type="number" id="set-threads" class="input mono" min="1" max="16" value="${Number(s.render_threads ?? 2)}" />
            </div>
          </div>

          <div class="form-row-grid" style="margin-block-start: 0.75rem;">
            <div class="field-group">
              <label for="set-ffmpeg-path" class="field-label">Binário FFmpeg customizado (opcional)</label>
              <div class="row" style="gap: 0.4rem;">
                <input type="text" id="set-ffmpeg-path" class="input mono" value="${escapeHtml(s.ffmpeg_path || '')}" placeholder="Detecção automática no PATH/bundle" />
                <button type="button" class="btn btn-secondary btn-sm" id="btn-pick-ffmpeg" title="Escolher pasta do FFmpeg" aria-label="Escolher pasta do binário FFmpeg">${icon('folder', 14)}</button>
              </div>
            </div>
            <div class="field-group">
              <label for="set-disk-watermark" class="field-label">
                Alerta de Disco Cheio <span class="slider-val mono" id="set-disk-watermark-val">${watermarkPct}%</span>
              </label>
              <input type="range" id="set-disk-watermark" class="range-slider" min="50" max="98" step="1" value="${watermarkPct}" />
            </div>
          </div>

          <div class="row" style="gap: 1.25rem; flex-wrap: wrap; margin-block-start: 0.75rem;">
            <label class="row" style="gap: 0.45rem; font-size: 0.8125rem; cursor: pointer;">
              <input type="checkbox" id="set-face-tracking" ${s.enable_face_tracking !== false ? 'checked' : ''} /> Rastreamento facial ativo
            </label>
            <label class="row" style="gap: 0.45rem; font-size: 0.8125rem; cursor: pointer;">
              <input type="checkbox" id="set-scene-snap" ${s.enable_scene_cut_snap !== false ? 'checked' : ''} /> Ajuste de cortes em trocas de cena
            </label>
            <label class="row" style="gap: 0.45rem; font-size: 0.8125rem; cursor: pointer;">
              <input type="checkbox" id="set-parallel-render" ${s.enable_parallel_render !== false ? 'checked' : ''} /> Renderização paralela de clipes
            </label>
          </div>
        </section>

        <section class="section-card settings-bento-wide" aria-label="Diagnóstico do Ambiente Windows">
          <div class="section-card-head">
            <div>
              <h2 class="section-card-title">${icon('activity', 16)} Diagnóstico do Ambiente Windows</h2>
              <p class="section-card-desc">Status de binários de mídia, runtime JS, WebView2 e capacidade de disco</p>
            </div>
            <div class="btn-row">
              <button type="button" class="btn btn-secondary btn-sm" id="btn-refresh-health">
                ${icon('refresh', 14)} Revalidar sistema
              </button>
              <button type="button" class="btn btn-secondary btn-sm" id="btn-copy-diag">
                ${icon('copy', 14)} Copiar diagnóstico
              </button>
              <button type="button" class="btn btn-secondary btn-sm" id="btn-export-diagnostics-zip">
                ${icon('save', 14)} Exportar pacote de diagnóstico (.zip)
              </button>
            </div>
          </div>

          <div class="diag-grid" id="diag-grid-body"></div>
        </section>
      </div>

      <div class="row-between" style="padding-block: 0.35rem 1rem;">
        <span class="muted" style="font-size: 0.78rem;">
          Diretório efetivo de saída: <code class="mono" id="settings-effective-output">${escapeHtml(s.effective_output_dir || '')}</code>
        </span>
        <button type="submit" class="btn btn-primary" id="btn-save-settings">
          ${icon('save', 15)} Salvar Configurações
        </button>
      </div>
    </form>
  `;

  const q = (sel) => container.querySelector(sel);
  let disposed = false;
  let whisperReqSeq = 0;
  let clearKeyRequested = false;
  let activeWhisperDl = null;
  let isSavingSettings = false;

  function captureSettingsSnapshot() {
    return JSON.stringify({
      apiKey: q('#set-api-key')?.value || '',
      clearKey: Boolean(clearKeyRequested),
      geminiModel: q('#set-gemini-model')?.value || '',
      outputLang: q('#set-output-lang')?.value || '',
      maxClips: q('#set-max-clips')?.value || '',
      whisperModel: q('#set-whisper-model')?.value || '',
      whisperDevice: q('#set-whisper-device')?.value || '',
      whisperCompute: q('#set-whisper-compute')?.value || '',
      whisperLang: q('#set-whisper-lang')?.value || '',
      whisperThreads: q('#set-whisper-threads')?.value || '',
      whisperBeam: q('#set-whisper-beam')?.value || '',
      outputDir: q('#set-output-dir')?.value || '',
      dataDir: q('#set-temp-dir')?.value || '',
      encoder: q('#set-encoder')?.value || '',
      renderThreads: q('#set-threads')?.value || '',
      ffmpegPath: q('#set-ffmpeg-path')?.value || '',
      diskWatermark: q('#set-disk-watermark')?.value || '',
      faceTrack: Boolean(q('#set-face-tracking')?.checked),
      sceneSnap: Boolean(q('#set-scene-snap')?.checked),
      parallelRender: Boolean(q('#set-parallel-render')?.checked),
    });
  }
  let savedSettingsSnapshot = captureSettingsSnapshot();

  function syncHardwareBadgesAndEncoders(healthObj, preferredEncoder = null) {
    const hd = healthObj || store.getState().health || {};
    const encInfo = hd.hw_encoders || { available: ['libx264'], recommended: 'libx264', gpu_accelerated: false };
    const cudaBadge = q('#settings-cuda-badge');
    if (cudaBadge) {
      cudaBadge.className = `badge ${hd.whisper_cuda_ready ? 'badge-signal' : 'badge-neutral'}`;
      cudaBadge.textContent = hd.whisper_cuda_ready ? 'CUDA Pronto' : 'Modo CPU';
    }
    const recBadge = q('#settings-encoder-rec-badge');
    if (recBadge) {
      recBadge.className = `badge ${encInfo.gpu_accelerated ? 'badge-completed' : 'badge-neutral'}`;
      recBadge.textContent = `Rec: ${(encInfo.recommended || 'libx264').toUpperCase()}`;
    }
    const encSel = q('#set-encoder');
    if (encSel) {
      const selectedEnc = preferredEncoder || encSel.value || store.getState().settings?.render_encoder || 'auto';
      const nextOpts = Array.from(
        new Set([
          'auto',
          ...(Array.isArray(encInfo.available) ? encInfo.available : []),
          'libx264',
          'h264_nvenc',
          'h264_amf',
          'h264_qsv',
          selectedEnc,
        ])
      );
      encSel.innerHTML = nextOpts
        .map(
          (enc) =>
            `<option value="${escapeHtml(enc)}" ${selectedEnc === enc ? 'selected' : ''}>${escapeHtml(
              enc === 'auto' ? `Automático (${encInfo.recommended || 'libx264'})` : enc
            )}</option>`
        )
        .join('');
    }
  }

  function renderDiagnostics(healthObj) {
    const hd = healthObj || store.getState().health || {};
    const disk = hd.disk || {};
    const usedPct = Math.min(100, Math.max(0, Math.round(Number(disk.percent_used ?? 0))));
    const freeStr = formatBytes(disk.free_bytes || 0);
    const totalStr = formatBytes(disk.total_bytes || 0);
    const encInfo = hd.hw_encoders || {};

    const tiles = [
      {
        title: 'FFmpeg Engine',
        ok: hd.ffmpeg_ok,
        badge: hd.ffmpeg_ok ? 'Pronto' : 'Ausente',
        detail: hd.ffmpeg_version || 'Não encontrado',
        sub: hd.ffmpeg_path || 'PATH / Bundled',
      },
      {
        title: 'FFprobe Inspector',
        ok: hd.ffprobe_ok,
        badge: hd.ffprobe_ok ? 'Pronto' : 'Ausente',
        detail: hd.ffprobe_ok ? 'Disponível' : 'Indisponível',
        sub: hd.ffprobe_path || '',
      },
      {
        title: 'Aceleração GPU',
        ok: true,
        badge: encInfo.gpu_accelerated ? 'Hardware' : 'Software',
        detail: `Recomendado: ${encInfo.recommended || 'libx264'}`,
        sub: `Disponíveis: ${(encInfo.available || ['libx264']).join(', ')}`,
      },
      {
        title: 'yt-dlp Extractor',
        ok: hd.ytdlp_ok,
        badge: hd.ytdlp_ok ? 'Pronto' : 'Alerta',
        detail: hd.ytdlp_ok ? `Versão ${hd.ytdlp_version || 'desconhecida'}` : (hd.ytdlp_version || 'Não disponível'),
        sub: 'Download YouTube / Twitch',
      },
      {
        title: 'Runtime JavaScript',
        ok: hd.js_runtime_ok,
        badge: hd.js_runtime_ok ? 'Pronto' : 'Ausente',
        detail: hd.js_runtime_name || 'Não encontrado',
        sub: hd.js_runtime_path || 'Necessário para desafios YouTube',
      },
      {
        title: 'Edge WebView2',
        ok: hd.webview2_ok,
        badge: hd.webview2_ok ? 'Ativo' : 'Alerta',
        detail: hd.webview2_version || 'Não detectado',
        sub: 'Host desktop nativo',
      },
    ];

    const tilesHtml = tiles
      .map(
        (t) => `
          <div class="diag-tile">
            <div class="diag-tile-head">
              <strong>${escapeHtml(t.title)}</strong>
              <span class="badge ${t.ok ? 'badge-completed' : 'badge-failed'}">${escapeHtml(t.badge)}</span>
            </div>
            <div class="mono muted" style="font-size: 0.74rem; word-break: break-word;">${escapeHtml(t.detail)}</div>
            ${t.sub ? `<div class="muted" style="font-size: 0.7rem; word-break: break-all;">${escapeHtml(t.sub)}</div>` : ''}
          </div>
        `
      )
      .join('');

    const diskTileHtml = `
      <div class="diag-tile" style="grid-column: 1 / -1;">
        <div class="diag-tile-head">
          <strong>Capacidade de Disco (${escapeHtml(hd.paths?.data_dir || 'dados')})</strong>
          <span class="badge ${disk.watermark_exceeded ? 'badge-failed' : 'badge-signal'}">
            ${usedPct}% usado · ${escapeHtml(freeStr)} livres de ${escapeHtml(totalStr)}
          </span>
        </div>
        <progress class="linear-progress linear-progress-lg ${disk.watermark_exceeded ? '' : 'linear-progress-cyan'}" max="100" value="${usedPct}"></progress>
        <div class="row-between muted" style="font-size: 0.72rem;">
          <span>Limite de proteção configurado: ${Number(disk.watermark_percent ?? 85)}%</span>
          <span>${disk.watermark_exceeded ? 'Acima do limite: limpeza recomendada' : 'Folga operacional saudável'}</span>
        </div>
      </div>
    `;

    q('#diag-grid-body').innerHTML = tilesHtml + diskTileHtml;
  }

  function syncThemeButtons(activeMode) {
    container.querySelectorAll('[data-theme-choice]').forEach((btn) => {
      const m = btn.getAttribute('data-theme-choice');
      btn.setAttribute('aria-pressed', m === activeMode ? 'true' : 'false');
    });
  }

  const onContainerClick = (e) => {
    if (disposed) return;
    const themeBtn = e.target.closest('[data-theme-choice]');
    if (themeBtn) {
      const mode = themeBtn.getAttribute('data-theme-choice');
      store.setTheme(mode);
      syncThemeButtons(mode);
      return;
    }
  };
  container.addEventListener('click', onContainerClick);

  q('#set-disk-watermark').addEventListener('input', (e) => {
    q('#set-disk-watermark-val').textContent = `${e.target.value}%`;
  });

  q('#btn-toggle-key').addEventListener('click', (e) => {
    const inp = q('#set-api-key');
    const isVisible = inp.type === 'password';
    inp.type = isVisible ? 'text' : 'password';
    const btn = e.currentTarget;
    btn.setAttribute('aria-pressed', String(isVisible));
    btn.setAttribute('aria-label', isVisible ? 'Ocultar chave' : 'Mostrar chave');
    btn.innerHTML = icon(isVisible ? 'eye-off' : 'eye', 14);
  });

  function syncApiKeyUi(settingsObj = store.getState().settings || {}) {
    const badge = q('#api-key-status-badge');
    const clearBtn = q('#btn-clear-key');
    const canClear = Boolean(settingsObj.has_api_key && !settingsObj.api_key_from_env);

    if (clearKeyRequested && canClear) {
      if (badge) {
        badge.className = 'badge badge-warning';
        badge.textContent = 'Será removida ao salvar';
      }
      if (clearBtn) {
        clearBtn.hidden = false;
        clearBtn.className = 'btn btn-secondary btn-sm';
        clearBtn.textContent = 'Cancelar remoção';
        clearBtn.setAttribute('aria-pressed', 'true');
      }
      return;
    }

    if (badge) {
      badge.className = `badge ${settingsObj.has_api_key ? 'badge-completed' : 'badge-failed'}`;
      badge.textContent = settingsObj.api_key_from_env
        ? 'Via ENV'
        : settingsObj.has_api_key
          ? `Salva (${settingsObj.api_key_preview || '***'})`
          : 'Sem chave';
    }
    if (clearBtn) {
      clearBtn.hidden = !canClear;
      clearBtn.className = 'btn btn-danger-outline btn-sm';
      clearBtn.textContent = 'Remover chave do cofre';
      clearBtn.setAttribute('aria-pressed', 'false');
    }
  }

  function resetApiKeyVisibility() {
    const inp = q('#set-api-key');
    if (inp) inp.type = 'password';
    const btn = q('#btn-toggle-key');
    if (btn) {
      btn.setAttribute('aria-pressed', 'false');
      btn.setAttribute('aria-label', 'Mostrar chave');
      btn.innerHTML = icon('eye', 14);
    }
  }

  q('#set-api-key').addEventListener('input', (e) => {
    if (e.target.value.trim() && clearKeyRequested) {
      clearKeyRequested = false;
      syncApiKeyUi();
    }
  });

  q('#btn-clear-key').addEventListener('click', () => {
    clearKeyRequested = !clearKeyRequested;
    if (clearKeyRequested) {
      q('#set-api-key').value = '';
      showToast('A chave salva será removida ao salvar as configurações.', 'info', 3000);
    } else {
      showToast('Remoção da chave cancelada.', 'info', 2200);
    }
    syncApiKeyUi();
  });

  q('#btn-test-gemini').addEventListener('click', async () => {
    const btn = q('#btn-test-gemini');
    const msgEl = q('#gemini-test-msg');
    btn.disabled = true;
    msgEl.textContent = 'Validando conexão...';
    try {
      const res = await api.testGemini({
        api_key: q('#set-api-key').value.trim(),
        gemini_model: q('#set-gemini-model').value,
      });
      if (disposed) return;
      if (res.valid) {
        msgEl.textContent = res.message || 'Chave válida!';
        showToast('Conexão com Gemini validada com sucesso!', 'success', 3000);
      } else {
        msgEl.textContent = res.message || 'Chave recusada.';
        showToast(res.message || 'Chave Gemini inválida.', 'error');
      }
    } catch (err) {
      if (!disposed) {
        if (msgEl) msgEl.textContent = err.message || 'Erro de conexão.';
        showToast(err.message || 'Erro ao testar Gemini.', 'error');
      }
    } finally {
      if (!disposed && btn) btn.disabled = false;
    }
  });

  async function refreshWhisperUi(modelName) {
    const seq = ++whisperReqSeq;
    try {
      const stW = await api.getWhisperStatus(modelName);
      if (disposed || seq !== whisperReqSeq) return;
      const txtEl = q('#whisper-status-text');
      if (txtEl) txtEl.textContent = stW.message || stW.status;
      const bar = q('#whisper-dl-progress');
      const dlBtn = q('#btn-download-whisper');
      if (bar) {
        if (stW.status === 'ready') bar.value = 100;
        else if (stW.status === 'downloading') bar.value = Math.round((Number(stW.progress) || 0) * 100);
        else bar.value = 0;
      }
      if (dlBtn) dlBtn.disabled = stW.status === 'downloading';
    } catch (err) {
      if (disposed || seq !== whisperReqSeq) return;
      const txtEl = q('#whisper-status-text');
      if (txtEl) txtEl.textContent = err.message || 'Erro ao consultar cache.';
    }
  }

  q('#set-whisper-model').addEventListener('change', (e) => {
    refreshWhisperUi(e.target.value);
  });

  q('#btn-check-whisper').addEventListener('click', async () => {
    const btn = q('#btn-check-whisper');
    if (!btn || btn.disabled) return;
    btn.disabled = true;
    try {
      await refreshWhisperUi(q('#set-whisper-model').value);
    } finally {
      if (!disposed && btn.isConnected) btn.disabled = false;
    }
  });

  q('#btn-download-whisper').addEventListener('click', async () => {
    const model = q('#set-whisper-model').value;
    const btn = q('#btn-download-whisper');
    const tracker = { model, terminalEvent: null, lastEvent: null };
    activeWhisperDl = tracker;
    btn.disabled = true;
    try {
      const res = await api.downloadWhisper(model);
      if (disposed) return;
      const txtEl = q('#whisper-status-text');
      const bar = q('#whisper-dl-progress');
      const stillSelected = q('#set-whisper-model')?.value === model;
      if (res?.status === 'ready') {
        if (stillSelected) {
          if (txtEl) txtEl.textContent = res.message || `Modelo '${model}' já está em cache e pronto.`;
          if (bar) bar.value = 100;
        }
        btn.disabled = false;
        showToast(res.message || `Modelo Whisper '${model}' já está pronto em cache.`, 'success', 3000);
      } else if (tracker.terminalEvent) {
        const term = tracker.terminalEvent;
        if (stillSelected) {
          if (txtEl) txtEl.textContent = term.message || term.status;
          if (bar) bar.value = term.status === 'ready' ? 100 : Math.round((Number(term.progress) || 0) * 100);
        }
        btn.disabled = false;
      } else {
        if (stillSelected) {
          if (tracker.lastEvent) {
            if (txtEl) txtEl.textContent = tracker.lastEvent.message || tracker.lastEvent.status;
            if (bar) bar.value = Math.round((Number(tracker.lastEvent.progress) || 0) * 100);
          } else {
            if (txtEl) txtEl.textContent = res?.message || `Baixando '${model}'...`;
            if (bar) bar.removeAttribute('value'); // indeterminate until progress arrives
          }
        }
        showToast(`Download do modelo Whisper '${model}' iniciado.`, 'info', 3000);
      }
    } catch (err) {
      if (!disposed) {
        showToast(err.message || 'Erro ao iniciar download do Whisper.', 'error');
        btn.disabled = false;
      }
    } finally {
      if (activeWhisperDl === tracker) activeWhisperDl = null;
    }
  });

  q('#btn-pick-output').addEventListener('click', async () => {
    const btn = q('#btn-pick-output');
    if (btn) btn.disabled = true;
    try {
      const res = await api.pickFolder(q('#set-output-dir').value.trim());
      if (disposed) return;
      if (res?.supported && res?.path) q('#set-output-dir').value = res.path;
      else if (res && res.supported === false) showToast(res.message || 'Seletor nativo disponível apenas na janela desktop.', 'info');
    } catch (err) {
      if (!disposed) showToast(err.message || 'Falha ao selecionar pasta.', 'error');
    } finally {
      if (!disposed && btn) btn.disabled = false;
    }
  });

  q('#btn-pick-temp').addEventListener('click', async () => {
    const btn = q('#btn-pick-temp');
    if (btn) btn.disabled = true;
    try {
      const res = await api.pickFolder(q('#set-temp-dir').value.trim());
      if (disposed) return;
      if (res?.supported && res?.path) q('#set-temp-dir').value = res.path;
      else if (res && res.supported === false) showToast(res.message || 'Seletor nativo disponível apenas na janela desktop.', 'info');
    } catch (err) {
      if (!disposed) showToast(err.message || 'Falha ao selecionar pasta.', 'error');
    } finally {
      if (!disposed && btn) btn.disabled = false;
    }
  });

  q('#btn-pick-ffmpeg')?.addEventListener('click', async () => {
    const btn = q('#btn-pick-ffmpeg');
    if (!btn || btn.disabled) return;
    btn.disabled = true;
    try {
      const res = await api.pickFolder(q('#set-ffmpeg-path').value.trim());
      if (disposed) return;
      if (res?.supported && res?.path) q('#set-ffmpeg-path').value = res.path;
      else if (res && res.supported === false) showToast(res.message || 'Seletor nativo disponível apenas na janela desktop.', 'info');
    } catch (err) {
      if (!disposed) showToast(err.message || 'Falha ao selecionar pasta.', 'error');
    } finally {
      if (!disposed && btn.isConnected) btn.disabled = false;
    }
  });

  q('#btn-refresh-health').addEventListener('click', async () => {
    const btn = q('#btn-refresh-health');
    btn.disabled = true;
    try {
      const nextH = await store.refreshHealth(true);
      if (disposed) return;
      syncHardwareBadgesAndEncoders(nextH);
      renderDiagnostics(nextH);
      showToast('Diagnóstico de sistema atualizado.', 'success', 2400);
    } catch (err) {
      if (!disposed) showToast(err.message || 'Erro ao atualizar diagnóstico.', 'error');
    } finally {
      if (!disposed && btn) btn.disabled = false;
    }
  });

  q('#btn-copy-diag').addEventListener('click', () => {
    const summary = JSON.stringify(store.getState().health || {}, null, 2);
    copyPlainText(summary, q('#btn-copy-diag'));
  });

  q('#btn-export-diagnostics-zip')?.addEventListener('click', async () => {
    const btn = q('#btn-export-diagnostics-zip');
    if (!btn || btn.disabled) return;
    btn.disabled = true;
    try {
      const resp = await fetch(api.exportDiagnosticsUrl(), { credentials: 'same-origin' });
      if (!resp.ok) {
        let errMsg = `Falha ao gerar diagnóstico (HTTP ${resp.status})`;
        try {
          const errBody = await resp.json();
          if (errBody && (errBody.error || errBody.message)) {
            errMsg = errBody.error || errBody.message;
          }
        } catch {
          // fallback para status HTTP
        }
        throw new Error(errMsg);
      }
      const blob = await resp.blob();
      if (disposed) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'autoclip-diagnostics.zip';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      showToast('Pacote de diagnóstico exportado!', 'success', 2400);
    } catch (err) {
      if (!disposed) showToast(err.message || 'Erro ao exportar diagnóstico.', 'error');
    } finally {
      if (!disposed && btn.isConnected) btn.disabled = false;
    }
  });

  q('#settings-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (isSavingSettings) return;
    isSavingSettings = true;
    const saveBtn = q('#btn-save-settings');
    setButtonBusy(saveBtn, true, 'Salvando…');

    try {
      const maxClipsVal = Math.max(1, Math.min(10, Number(q('#set-max-clips').value) || 3));
      const whisperThreadsVal = Math.max(1, Math.min(32, Number(q('#set-whisper-threads').value) || 2));
      const renderThreadsVal = Math.max(1, Math.min(16, Number(q('#set-threads').value) || 2));
      q('#set-max-clips').value = String(maxClipsVal);
      q('#set-whisper-threads').value = String(whisperThreadsVal);
      q('#set-threads').value = String(renderThreadsVal);

      const payload = {
        gemini_model: q('#set-gemini-model').value,
        output_language: q('#set-output-lang').value,
        default_max_clips: maxClipsVal,
        whisper_model: q('#set-whisper-model').value,
        whisper_device: q('#set-whisper-device').value,
        whisper_compute_type: q('#set-whisper-compute').value,
        whisper_language: q('#set-whisper-lang').value,
        whisper_cpu_threads: whisperThreadsVal,
        whisper_beam_size: Math.max(1, Math.min(10, Number(q('#set-whisper-beam')?.value) || 3)),
        output_dir: q('#set-output-dir').value.trim(),
        data_dir: q('#set-temp-dir').value.trim(),
        default_preset: 'default',
        render_encoder: q('#set-encoder').value,
        render_threads: renderThreadsVal,
        ffmpeg_path: q('#set-ffmpeg-path').value.trim(),
        disk_watermark: Number(q('#set-disk-watermark').value) / 100,
        enable_face_tracking: q('#set-face-tracking').checked,
        enable_scene_cut_snap: q('#set-scene-snap').checked,
        enable_parallel_render: q('#set-parallel-render')?.checked ?? true,
        theme: store.getState().theme || 'dark',
        setup_completed: true,
      };

      const newKey = q('#set-api-key').value.trim();
      if (newKey) {
        clearKeyRequested = false;
        payload.gemini_api_key = newKey;
      } else if (clearKeyRequested) {
        payload.clear_gemini_api_key = true;
      }

      const prevEffectiveDataDir =
        store.getState().settings?.effective_data_dir || store.getState().settings?.data_dir || '';

      let updated = null;
      try {
        updated = await api.saveSettings(payload);
        if (disposed) return;
        store.setSettings(updated);
        clearKeyRequested = false;
        const apiKeyInp = q('#set-api-key');
        if (apiKeyInp) {
          apiKeyInp.value = '';
          if (updated) {
            apiKeyInp.placeholder = updated.has_api_key
              ? 'Deixe em branco para manter a chave atual'
              : 'Cole AIzaSy...';
          }
        }
        resetApiKeyVisibility();
        if (updated) {
          const effOut = q('#settings-effective-output');
          if (effOut) effOut.textContent = updated.effective_output_dir || '';
          const outInp = q('#set-output-dir');
          if (outInp) outInp.placeholder = updated.effective_output_dir || '';
          const tempInp = q('#set-temp-dir');
          if (tempInp) tempInp.placeholder = updated.effective_data_dir || '';
          syncApiKeyUi(updated);
        }
        savedSettingsSnapshot = captureSettingsSnapshot();
      } catch (err) {
        if (!disposed) {
          if (clearKeyRequested) {
            clearKeyRequested = false;
            syncApiKeyUi();
          }
          const msg = err instanceof APIRequestError ? err.message : 'Falha ao salvar configurações.';
          showToast(msg, 'error');
        }
        return;
      }

      try {
        await store.syncAfterSettingsChange(updated, {
          prevDataDir: prevEffectiveDataDir,
          forceHealth: true,
        });
        if (disposed) return;
        syncHardwareBadgesAndEncoders(store.getState().health, updated?.render_encoder);
        refreshDefaultPresetSelect();
        renderDiagnostics();
        savedSettingsSnapshot = captureSettingsSnapshot();
        showToast('Configurações salvas e aplicadas.', 'success', 3000);
      } catch {
        if (disposed) return;
        syncHardwareBadgesAndEncoders(store.getState().health, updated?.render_encoder);
        refreshDefaultPresetSelect();
        renderDiagnostics();
        savedSettingsSnapshot = captureSettingsSnapshot();
        showToast('Configurações salvas, mas houve falha ao atualizar o diagnóstico.', 'warning', 3500);
      }
    } finally {
      isSavingSettings = false;
      if (!disposed && saveBtn) setButtonBusy(saveBtn, false);
    }
  });

  const unsubStore = store.subscribe((nextState) => {
    syncThemeButtons(nextState.theme || 'dark');
  });

  const unsubModelDl = store.on('model_download', (ev) => {
    const activeModel = q('#set-whisper-model')?.value;
    const dlBtn = q('#btn-download-whisper');
    if (!ev) return;
    if (activeWhisperDl && ev.model === activeWhisperDl.model) {
      activeWhisperDl.lastEvent = ev;
      if (ev.status === 'ready' || ev.status === 'failed') {
        activeWhisperDl.terminalEvent = ev;
      }
    }
    if (ev.model !== activeModel) {
      if ((ev.status === 'ready' || ev.status === 'failed') && activeModel) {
        refreshWhisperUi(activeModel);
      }
      return;
    }
    const bar = q('#whisper-dl-progress');
    const txt = q('#whisper-status-text');
    if (txt) txt.textContent = ev.message || ev.status;
    if (bar) {
      bar.value = ev.status === 'ready' ? 100 : Math.round((Number(ev.progress) || 0) * 100);
    }
    if (ev.status === 'ready' || ev.status === 'failed') {
      if (dlBtn) dlBtn.disabled = false;
      showToast(ev.message || `Whisper ${ev.status}`, ev.status === 'ready' ? 'success' : 'error');
    }
  });

  renderDiagnostics(h);
  syncAllRangeSliders(container);
  refreshWhisperUi(q('#set-whisper-model').value);

  const clearLeaveGuard = typeof setBeforeLeaveGuard === 'function'
    ? setBeforeLeaveGuard(async () => {
        if (captureSettingsSnapshot() === savedSettingsSnapshot) return true;
        return confirmDialog({
          kicker: 'ALTERAÇÕES PENDENTES',
          title: 'Descartar alterações nas configurações?',
          description: 'Há alterações não salvas nas configurações. Deseja descartá-las?',
          confirmLabel: 'Descartar',
          cancelLabel: 'Continuar editando',
          danger: true,
        });
      })
    : null;

  return () => {
    disposed = true;
    clearLeaveGuard?.();
    container.removeEventListener('click', onContainerClick);
    unsubStore();
    unsubModelDl();
  };
}
