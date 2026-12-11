import { api } from '../api.js';
import { store } from '../store.js';
import {
  assColorToHex,
  confirmDialog,
  escapeHtml,
  hexToAssColor,
  icon,
  setButtonBusy,
  showToast,
  syncAllRangeSliders,
} from '../ui.js';
import { createCropEditor } from '../components/crop-editor.js';

const FONT_SHORTCUTS = [
  { label: 'Montserrat', value: 'Montserrat ExtraBold' },
  { label: 'DejaVu Sans', value: 'DejaVu Sans Bold' },
  { label: 'Arial', value: 'Arial' },
  { label: 'Impact', value: 'Impact' },
];

const COLOR_PRESETS = [
  { name: 'Amber Viral', prim: '#ffffff', hi: '#ffd43b', out: '#000000' },
  { name: 'Broadcast Cyan', prim: '#ffffff', hi: '#38d9f5', out: '#090b10' },
  { name: 'Neon Punch', prim: '#f8fafc', hi: '#4ade80', out: '#000000' },
  { name: 'Clean Podcast', prim: '#f1f5f9', hi: '#fb923c', out: '#0f172a' },
];

const DEFAULT_SUBTITLE_PRESET = {
  font_name: 'Montserrat ExtraBold',
  font_size: 54,
  primary_color: '&H00FFFFFF',
  highlight_color: '&H0000FFFF',
  outline_color: '&H00000000',
  outline_width: 4,
  shadow_depth: 2,
  alignment: 2,
  margin_v: 280,
  words_per_line: 3,
  uppercase: true,
  reveal_mode: 'progressive',
  pause_split_sec: 0.4,
  split_on_punctuation: true,
  max_chars_per_line: 22,
  linger_sec: 0.2,
  active_word_pop: false,
};

function buildDefaultDraft(state) {
  const presets = state.presets || [];
  const baseDefault =
    presets.find((p) => String(p.creator_id || '').toLowerCase() === 'default') || null;
  const schemaSub = state.schemaDefaults?.subtitle_preset || DEFAULT_SUBTITLE_PRESET;
  const base = baseDefault ? JSON.parse(JSON.stringify(baseDefault)) : {
    profile_version: 2,
    creator_id: 'default',
    name: 'Diretor Automático',
    description:
      'Enquadramento inteligente automático (1 pessoa em tela cheia, 2 pessoas divididas sem bordas) com legendas personalizáveis.',
    content_type: 'video',
    platform: 'youtube',
    layout_mode: 'auto_adaptive',
    auto_face_tracking: true,
    tracking_mode: 'follow_speaker',
    auto_relocate_webcam: true,
    scene_adaptive_layout: true,
    multi_cam_behavior: 'auto_split',
    camera_stability: 'tripod',
    no_face_behavior: 'letterbox_blur',
    camera_crop: null,
    camera_2_crop: null,
    gameplay_crop: null,
    enable_cold_open: false,
    subtitle_preset: { ...schemaSub },
  };
  base.creator_id = 'default';
  base.subtitle_preset = {
    ...DEFAULT_SUBTITLE_PRESET,
    ...(base.subtitle_preset || {}),
  };
  return base;
}

export function renderPresets(container, { setBeforeLeaveGuard = null } = {}) {
  let disposed = false;
  let isSaving = false;
  let karaokePlaying = false;
  let previewMode = 'face_tracking_9_16';

  const st = store.getState();
  let draft = buildDefaultDraft(st);
  let savedSnapshot = JSON.stringify(draft.subtitle_preset);

  const sub = draft.subtitle_preset;
  const primHex = assColorToHex(sub.primary_color, '#ffffff');
  const hiHex = assColorToHex(sub.highlight_color, '#ffd43b');
  const outHex = assColorToHex(sub.outline_color, '#000000');

  container.innerHTML = `
    <div class="subtitles-studio-layout">
      <section class="card" aria-labelledby="sub-studio-heading">
        <div class="card-header">
          <div>
            <span class="card-kicker">ESTILO GLOBAL DAS LEGENDAS</span>
            <h2 id="sub-studio-heading" class="card-title">Personalização ASS &amp; Karaokê</h2>
          </div>
          <span class="badge badge-completed">${icon('sparkles', 11)}<span>Diretor Automático v2</span></span>
        </div>

        <form id="subtitles-studio-form" class="stack-md" novalidate>
          <fieldset class="studio-fieldset">
            <legend class="field-label">Tipografia &amp; Quebra de Linha</legend>

            <div class="field">
              <label for="sub-font-name" class="field-label">Fonte das legendas</label>
              <div class="btn-row" style="margin-block-end: 0.45rem;">
                ${FONT_SHORTCUTS.map(
                  (f) =>
                    `<button type="button" class="btn btn-xs btn-secondary" data-font-shortcut="${escapeHtml(f.value)}">${escapeHtml(f.label)}</button>`
                ).join('')}
              </div>
              <input
                id="sub-font-name"
                name="font_name"
                type="text"
                class="input"
                value="${escapeHtml(sub.font_name || 'Montserrat ExtraBold')}"
                autocorrect="off"
                autocapitalize="none"
                spellcheck="false"
              >
            </div>

            <div class="form-row-grid">
              <div class="field">
                <div class="detail-label-row">
                  <label for="sub-font-size" class="field-label">Tamanho da fonte</label>
                  <span id="sub-font-size-val" class="metric-chip tabular">${Number(sub.font_size ?? 54)}px</span>
                </div>
                <input
                  id="sub-font-size"
                  name="font_size"
                  type="range"
                  class="range-slider"
                  min="28"
                  max="92"
                  step="2"
                  value="${Number(sub.font_size ?? 54)}"
                  aria-valuetext="${Number(sub.font_size ?? 54)}px"
                >
              </div>

              <div class="field">
                <div class="detail-label-row">
                  <label for="sub-words-per-line" class="field-label">Palavras por bloco</label>
                  <span id="sub-words-per-line-val" class="metric-chip tabular">${Number(sub.words_per_line ?? 3)} pal.</span>
                </div>
                <input
                  id="sub-words-per-line"
                  name="words_per_line"
                  type="range"
                  class="range-slider"
                  min="1"
                  max="6"
                  step="1"
                  value="${Number(sub.words_per_line ?? 3)}"
                  aria-valuetext="${Number(sub.words_per_line ?? 3)} palavras"
                >
              </div>

              <div class="field">
                <div class="detail-label-row">
                  <label for="sub-max-chars" class="field-label">Máx. caracteres/linha</label>
                  <span id="sub-max-chars-val" class="metric-chip tabular">${Number(sub.max_chars_per_line ?? 22)}</span>
                </div>
                <input
                  id="sub-max-chars"
                  name="max_chars_per_line"
                  type="range"
                  class="range-slider"
                  min="12"
                  max="42"
                  step="1"
                  value="${Number(sub.max_chars_per_line ?? 22)}"
                  aria-valuetext="${Number(sub.max_chars_per_line ?? 22)} caracteres"
                >
              </div>
            </div>

            <label class="row" style="gap: 0.45rem; font-size: 0.8125rem; cursor: pointer;">
              <input id="sub-uppercase" name="uppercase" type="checkbox" ${sub.uppercase !== false ? 'checked' : ''}>
              <span>Exibir texto em CAIXA ALTA</span>
            </label>
          </fieldset>

          <fieldset class="studio-fieldset">
            <legend class="field-label">Cores, Contorno &amp; Sombra</legend>

            <div class="btn-row" style="margin-block-end: 0.55rem;">
              ${COLOR_PRESETS.map(
                (cp, i) =>
                  `<button type="button" class="btn btn-xs btn-secondary" data-color-preset="${i}">${escapeHtml(cp.name)}</button>`
              ).join('')}
            </div>

            <div class="form-row-grid">
              <div class="field">
                <label for="sub-primary-color" class="field-label">Cor base</label>
                <input id="sub-primary-color" name="primary_color" type="color" value="${escapeHtml(primHex)}">
              </div>
              <div class="field">
                <label for="sub-highlight-color" class="field-label">Destaque karaokê</label>
                <input id="sub-highlight-color" name="highlight_color" type="color" value="${escapeHtml(hiHex)}">
              </div>
              <div class="field">
                <label for="sub-outline-color" class="field-label">Cor da borda</label>
                <input id="sub-outline-color" name="outline_color" type="color" value="${escapeHtml(outHex)}">
              </div>
            </div>

            <div class="form-row-grid" style="margin-block-start: 0.5rem;">
              <div class="field">
                <div class="detail-label-row">
                  <label for="sub-outline-width" class="field-label">Espessura da borda</label>
                  <span id="sub-outline-width-val" class="metric-chip tabular">${Number(sub.outline_width ?? 4)}px</span>
                </div>
                <input
                  id="sub-outline-width"
                  name="outline_width"
                  type="range"
                  class="range-slider"
                  min="0"
                  max="8"
                  step="0.5"
                  value="${Number(sub.outline_width ?? 4)}"
                  aria-valuetext="${Number(sub.outline_width ?? 4)}px"
                >
              </div>

              <div class="field">
                <div class="detail-label-row">
                  <label for="sub-shadow-depth" class="field-label">Profundidade da sombra</label>
                  <span id="sub-shadow-depth-val" class="metric-chip tabular">${Number(sub.shadow_depth ?? 2)}px</span>
                </div>
                <input
                  id="sub-shadow-depth"
                  name="shadow_depth"
                  type="range"
                  class="range-slider"
                  min="0"
                  max="6"
                  step="0.5"
                  value="${Number(sub.shadow_depth ?? 2)}"
                  aria-valuetext="${Number(sub.shadow_depth ?? 2)}px"
                >
              </div>
            </div>
          </fieldset>

          <fieldset class="studio-fieldset">
            <legend class="field-label">Posição &amp; Animação ASS</legend>

            <div class="form-row-grid">
              <div class="field">
                <label for="sub-reveal-mode" class="field-label">Animação de destaque</label>
                <select id="sub-reveal-mode" name="reveal_mode" class="select">
                  <option value="progressive" ${sub.reveal_mode === 'progressive' ? 'selected' : ''}>Progressivo (palavra a palavra)</option>
                  <option value="karaoke_fill" ${sub.reveal_mode === 'karaoke_fill' ? 'selected' : ''}>Karaokê preenchido</option>
                  <option value="word_highlight" ${sub.reveal_mode === 'word_highlight' ? 'selected' : ''}>Bloco com palavra ativa</option>
                  <option value="line_static" ${sub.reveal_mode === 'line_static' ? 'selected' : ''}>Bloco estático</option>
                </select>
              </div>

              <div class="field">
                <label for="sub-alignment" class="field-label">Alinhamento vertical</label>
                <select id="sub-alignment" name="alignment" class="select">
                  <option value="2" ${Number(sub.alignment ?? 2) === 2 ? 'selected' : ''}>Inferior central</option>
                  <option value="5" ${Number(sub.alignment ?? 2) === 5 ? 'selected' : ''}>Centro da tela</option>
                  <option value="8" ${Number(sub.alignment ?? 2) === 8 ? 'selected' : ''}>Superior central</option>
                </select>
              </div>
            </div>

            <div class="field">
              <div class="detail-label-row">
                <label for="sub-margin-v" class="field-label">Margem vertical (MarginV)</label>
                <span id="sub-margin-v-val" class="metric-chip tabular">${Number(sub.margin_v ?? 280)}px</span>
              </div>
              <input
                id="sub-margin-v"
                name="margin_v"
                type="range"
                class="range-slider"
                min="60"
                max="640"
                step="10"
                value="${Number(sub.margin_v ?? 280)}"
                aria-valuetext="${Number(sub.margin_v ?? 280)}px"
              >
            </div>

            <label class="row" style="gap: 0.45rem; font-size: 0.8125rem; cursor: pointer;">
              <input id="sub-active-pop" name="active_word_pop" type="checkbox" ${sub.active_word_pop ? 'checked' : ''}>
              <span>Efeito pop na palavra ativa</span>
            </label>
          </fieldset>

          <div class="btn-row" style="justify-content: space-between;">
            <button type="button" id="btn-reset-subtitles" class="btn btn-secondary">
              ${icon('refresh', 14)}
              <span>Restaurar padrão</span>
            </button>
            <button type="submit" id="btn-save-subtitles" class="btn btn-primary">
              ${icon('save', 14)}
              <span class="btn-text">Salvar estilo de legendas</span>
            </button>
          </div>
        </form>
      </section>

      <aside class="card subtitles-preview-card" aria-labelledby="sub-preview-heading">
        <div class="card-header">
          <div>
            <span class="card-kicker">PRÉVIA AO VIVO 9:16</span>
            <h2 id="sub-preview-heading" class="card-title">Simulador de Legendas</h2>
          </div>
          <button type="button" id="btn-toggle-karaoke" class="btn btn-xs btn-secondary" aria-pressed="false">
            ${icon('play', 12)}
            <span>Testar karaokê</span>
          </button>
        </div>

        <div class="stack-sm">
          <div class="tabs-inline" role="tablist" aria-label="Modo de enquadramento da prévia">
            <button type="button" class="tab-chip is-active" data-preview-mode="face_tracking_9_16" role="tab" aria-selected="true">1 Pessoa (9:16)</button>
            <button type="button" class="tab-chip" data-preview-mode="dual_cam_split" role="tab" aria-selected="false">2 Pessoas (50/50)</button>
          </div>

          <div class="field">
            <label for="sub-safe-zone" class="field-label">Guia Safe Zone</label>
            <select id="sub-safe-zone" name="safe_zone" class="select">
              <option value="none">Sem guia</option>
              <option value="tiktok">TikTok Safe Zone</option>
              <option value="reels">Instagram Reels Safe Zone</option>
              <option value="shorts">YouTube Shorts Safe Zone</option>
            </select>
          </div>

          <div class="preview-canvas-wrap" style="display:flex; justify-content:center;">
            <canvas id="subtitles-preview-canvas" width="270" height="480" aria-label="Prévia 9:16 das legendas"></canvas>
          </div>
        </div>
      </aside>
    </div>
  `;

  const q = (sel) => container.querySelector(sel);
  const previewCanvas = q('#subtitles-preview-canvas');

  const editor = createCropEditor({
    stageCanvas: null,
    previewCanvas,
    getPreset: () => draft,
  });
  editor.setPreviewLayoutOverride(previewMode);
  editor.render();

  function syncDraftFromForm() {
    const s = draft.subtitle_preset;
    s.font_name = String(q('#sub-font-name')?.value || '').trim() || 'Montserrat ExtraBold';
    s.font_size = Number(q('#sub-font-size')?.value || 54);
    s.words_per_line = Number(q('#sub-words-per-line')?.value || 3);
    s.max_chars_per_line = Number(q('#sub-max-chars')?.value || 22);
    s.uppercase = Boolean(q('#sub-uppercase')?.checked);
    s.primary_color = hexToAssColor(q('#sub-primary-color')?.value || '#ffffff');
    s.highlight_color = hexToAssColor(q('#sub-highlight-color')?.value || '#ffd43b');
    s.outline_color = hexToAssColor(q('#sub-outline-color')?.value || '#000000');
    s.outline_width = Number(q('#sub-outline-width')?.value ?? 4);
    s.shadow_depth = Number(q('#sub-shadow-depth')?.value ?? 2);
    s.reveal_mode = q('#sub-reveal-mode')?.value || 'progressive';
    s.alignment = Number(q('#sub-alignment')?.value || 2);
    s.margin_v = Number(q('#sub-margin-v')?.value ?? 280);
    s.active_word_pop = Boolean(q('#sub-active-pop')?.checked);

    const fontSizeVal = q('#sub-font-size-val');
    if (fontSizeVal) fontSizeVal.textContent = `${s.font_size}px`;
    const wordsVal = q('#sub-words-per-line-val');
    if (wordsVal) wordsVal.textContent = `${s.words_per_line} pal.`;
    const charsVal = q('#sub-max-chars-val');
    if (charsVal) charsVal.textContent = `${s.max_chars_per_line}`;
    const owVal = q('#sub-outline-width-val');
    if (owVal) owVal.textContent = `${s.outline_width}px`;
    const sdVal = q('#sub-shadow-depth-val');
    if (sdVal) sdVal.textContent = `${s.shadow_depth}px`;
    const mvVal = q('#sub-margin-v-val');
    if (mvVal) mvVal.textContent = `${s.margin_v}px`;

    q('#sub-font-size')?.setAttribute('aria-valuetext', `${s.font_size}px`);
    q('#sub-words-per-line')?.setAttribute('aria-valuetext', `${s.words_per_line} palavras`);
    q('#sub-max-chars')?.setAttribute('aria-valuetext', `${s.max_chars_per_line} caracteres`);
    q('#sub-outline-width')?.setAttribute('aria-valuetext', `${s.outline_width}px`);
    q('#sub-shadow-depth')?.setAttribute('aria-valuetext', `${s.shadow_depth}px`);
    q('#sub-margin-v')?.setAttribute('aria-valuetext', `${s.margin_v}px`);

    syncAllRangeSliders(container);
    editor.render();
  }

  function applySubtitleToForm(nextSub) {
    draft.subtitle_preset = { ...DEFAULT_SUBTITLE_PRESET, ...nextSub };
    const s = draft.subtitle_preset;
    if (q('#sub-font-name')) q('#sub-font-name').value = s.font_name;
    if (q('#sub-font-size')) q('#sub-font-size').value = String(s.font_size);
    if (q('#sub-words-per-line')) q('#sub-words-per-line').value = String(s.words_per_line);
    if (q('#sub-max-chars')) q('#sub-max-chars').value = String(s.max_chars_per_line);
    if (q('#sub-uppercase')) q('#sub-uppercase').checked = s.uppercase !== false;
    if (q('#sub-primary-color')) q('#sub-primary-color').value = assColorToHex(s.primary_color, '#ffffff');
    if (q('#sub-highlight-color')) q('#sub-highlight-color').value = assColorToHex(s.highlight_color, '#ffd43b');
    if (q('#sub-outline-color')) q('#sub-outline-color').value = assColorToHex(s.outline_color, '#000000');
    if (q('#sub-outline-width')) q('#sub-outline-width').value = String(s.outline_width);
    if (q('#sub-shadow-depth')) q('#sub-shadow-depth').value = String(s.shadow_depth);
    if (q('#sub-reveal-mode')) q('#sub-reveal-mode').value = s.reveal_mode || 'progressive';
    if (q('#sub-alignment')) q('#sub-alignment').value = String(s.alignment ?? 2);
    if (q('#sub-margin-v')) q('#sub-margin-v').value = String(s.margin_v ?? 280);
    if (q('#sub-active-pop')) q('#sub-active-pop').checked = Boolean(s.active_word_pop);
    syncDraftFromForm();
  }

  const form = q('#subtitles-studio-form');
  form?.addEventListener('input', syncDraftFromForm);
  form?.addEventListener('change', syncDraftFromForm);

  container.querySelectorAll('[data-font-shortcut]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const val = btn.getAttribute('data-font-shortcut');
      if (q('#sub-font-name') && val) {
        q('#sub-font-name').value = val;
        syncDraftFromForm();
      }
    });
  });

  container.querySelectorAll('[data-color-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.getAttribute('data-color-preset'));
      const cp = COLOR_PRESETS[idx];
      if (!cp) return;
      if (q('#sub-primary-color')) q('#sub-primary-color').value = cp.prim;
      if (q('#sub-highlight-color')) q('#sub-highlight-color').value = cp.hi;
      if (q('#sub-outline-color')) q('#sub-outline-color').value = cp.out;
      syncDraftFromForm();
    });
  });

  container.querySelectorAll('[data-preview-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      previewMode = btn.getAttribute('data-preview-mode') || 'face_tracking_9_16';
      container.querySelectorAll('[data-preview-mode]').forEach((tab) => {
        const active = tab === btn;
        tab.classList.toggle('is-active', active);
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
      });
      editor.setPreviewLayoutOverride(previewMode);
    });
  });

  q('#sub-safe-zone')?.addEventListener('change', (ev) => {
    editor.setOverlayGuide(ev.target.value || 'none');
  });

  q('#btn-toggle-karaoke')?.addEventListener('click', () => {
    karaokePlaying = !karaokePlaying;
    const btn = q('#btn-toggle-karaoke');
    if (btn) {
      btn.setAttribute('aria-pressed', karaokePlaying ? 'true' : 'false');
      btn.innerHTML = `${icon(karaokePlaying ? 'square' : 'play', 12)}<span>${karaokePlaying ? 'Parar karaokê' : 'Testar karaokê'}</span>`;
    }
    editor.setKaraokePlaying(karaokePlaying);
  });

  q('#btn-reset-subtitles')?.addEventListener('click', () => {
    applySubtitleToForm(store.getState().schemaDefaults?.subtitle_preset || DEFAULT_SUBTITLE_PRESET);
    showToast('Legendas restauradas para o padrão.', 'info', 2200);
  });

  form?.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (isSaving) return;
    syncDraftFromForm();
    isSaving = true;
    const saveBtn = q('#btn-save-subtitles');
    setButtonBusy(saveBtn, true, 'Salvando…');
    try {
      const saved = await api.savePreset('default', draft);
      if (disposed) return;
      draft = JSON.parse(JSON.stringify(saved));
      savedSnapshot = JSON.stringify(draft.subtitle_preset);
      await store.refreshPresets();
      showToast('Estilo de legendas salvo com sucesso!', 'success', 2600);
    } catch (err) {
      if (!disposed) showToast(err.message || 'Falha ao salvar estilo de legendas.', 'error');
    } finally {
      isSaving = false;
      if (!disposed) setButtonBusy(saveBtn, false);
    }
  });

  syncAllRangeSliders(container);

  const clearLeaveGuard =
    typeof setBeforeLeaveGuard === 'function'
      ? setBeforeLeaveGuard(async () => {
          if (JSON.stringify(draft.subtitle_preset) === savedSnapshot) return true;
          return confirmDialog({
            kicker: 'ALTERAÇÕES PENDENTES',
            title: 'Descartar alterações nas legendas?',
            description: 'Há alterações não salvas no estilo de legendas. Deseja descartá-las?',
            confirmLabel: 'Descartar',
            cancelLabel: 'Continuar editando',
            danger: true,
          });
        })
      : null;

  return () => {
    disposed = true;
    clearLeaveGuard?.();
    editor.destroy();
  };
}
