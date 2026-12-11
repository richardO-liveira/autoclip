"""Regression tests for Group 4 Audit fixes (Frontend SPA, Flows, Performance & UX)."""

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "src" / "gui" / "web"


def _read_web(rel: str) -> str:
    return (WEB_DIR / rel).read_text(encoding="utf-8")


def test_grupo4_item1_sync_view_mount_and_stale_abort_guards():
    main_js = _read_web("js/main.js")
    clips_js = _read_web("js/views/clips.js")
    ws_js = _read_web("js/views/workspace.js")

    # main.js passes isStale and AbortSignal and aborts prior mount
    assert "currentMountAbort" in main_js
    assert "new AbortController()" in main_js
    assert "meta.render(mainEl, { route, param, setBeforeLeaveGuard, isStale, signal })" in main_js
    assert "signal: mountAbort.signal" in main_js

    # clips.js: synchronous renderClips, mounts shell before async reloadClips()
    assert re.search(r"export function renderClips\(container,\s*\{\s*param = null,\s*isStale = null,\s*signal = null\s*\}", clips_js)
    assert "export async function renderClips" not in clips_js
    assert "const isCancelled = () => disposed || Boolean(isStale?.()) || Boolean(signal?.aborted);" in clips_js
    shell_pos = clips_js.index("container.innerHTML = `")
    reload_call_pos = clips_js.index("reloadClips().then(")
    assert shell_pos < reload_call_pos
    assert "\n  await reloadClips();" not in clips_js[:shell_pos]

    # workspace.js: synchronous renderWorkspace, mounts shell before async syncFromStore(true)
    assert re.search(r"export function renderWorkspace\(container,\s*\{\s*param = null,\s*isStale = null,\s*signal = null\s*\}", ws_js)
    assert "export async function renderWorkspace" not in ws_js
    assert "const isCancelled = () => disposed || Boolean(isStale?.()) || Boolean(signal?.aborted);" in ws_js
    ws_shell_pos = ws_js.index("container.innerHTML = `")
    ws_sync_pos = ws_js.index("syncFromStore(true).catch(")
    assert ws_shell_pos < ws_sync_pos
    assert "await syncFromStore(true);" not in ws_js[:ws_shell_pos]


def test_grupo4_item2_null_camera_crop_fallback_and_blur_dirty_guards():
    presets_js = _read_web("js/views/presets.js")
    crop_js = _read_web("js/components/crop-editor.js")
    ui_js = _read_web("js/ui.js")

    # crop-editor.js still preserves defaultBoxForTarget() & presets.js edits default subtitles
    assert "function defaultBoxForTarget(target, layoutMode)" in crop_js
    for mode in ("split_screen_preset", "pip_overlay", "dual_cam_split", "auto_adaptive"):
        assert mode in crop_js
    assert 'id="subtitles-studio-form"' in presets_js
    assert 'id="sub-font-size"' in presets_js

    # ui.js does not mutate reframeDraft[propKey] on blur unless user edited an input
    assert "let reframeCoordsDirty = false;" in ui_js
    assert "reframeCoordsDirty = false;" in ui_js
    assert "if (!reframeCoordsDirty) return;" in ui_js


def test_grupo4_item3_case_insensitive_creator_id_comparisons():
    presets_js = _read_web("js/views/presets.js")
    store_js = _read_web("js/store.js")

    assert "String(p.creator_id || '').toLowerCase() === 'default'" in presets_js

    saved_block = re.search(r"case 'preset_saved':\s*\{(.*?)break;\s*\}", store_js, re.DOTALL)
    deleted_block = re.search(r"case 'preset_deleted':\s*\{(.*?)break;\s*\}", store_js, re.DOTALL)
    assert saved_block is not None and ".toLowerCase()" in saved_block.group(1)
    assert deleted_block is not None and ".toLowerCase()" in deleted_block.group(1)


def test_grupo4_item4_player_modal_button_races_and_ordering():
    ui_js = _read_web("js/ui.js")

    assert "let isLoadingRawFrame = false;" in ui_js
    assert "let isDetectingFaces = false;" in ui_js
    assert "let isSubmittingReframe = false;" in ui_js
    assert "let isSavingPlayerMeta = false;" in ui_js

    # syncReframeControlsFromDraft respects async loading/detecting/submitting flags
    sync_fn = re.search(r"function syncReframeControlsFromDraft\(clip\)\s*\{(.*?)\n\}", ui_js, re.DOTALL)
    assert sync_fn is not None
    sync_body = sync_fn.group(1)
    assert "isLoadingRawFrame" in sync_body
    assert "isDetectingFaces" in sync_body
    assert "isSubmittingReframe" in sync_body

    # populatePlayerClip calls syncReframeControlsFromDraft(clip) BEFORE loadClipRawStageFrame()
    # and guards raw frame auto-load with !clip.is_rerendering
    pop_fn = re.search(r"function populatePlayerClip\(clip,.*?\)\s*\{(.*?)\n\}", ui_js, re.DOTALL)
    assert pop_fn is not None
    pop_body = pop_fn.group(1)
    assert "clip.can_rerender !== false && !clip.is_rerendering" in pop_body
    assert pop_body.index("syncReframeControlsFromDraft(clip);") < pop_body.index("loadClipRawStageFrame(")

    # #reframe-submit-btn recomputes lock from current activePlayerClip in finally
    sub_block = re.search(
        r"getElementById\('reframe-submit-btn'\)\?\.addEventListener\('click', async \(\) => \{(.*?)\n  \}\);",
        ui_js,
        re.DOTALL,
    )
    assert sub_block is not None
    sub_body = sub_block.group(1)
    assert "finally {" in sub_body
    assert "activePlayerClip.can_rerender !== false" in sub_body
    assert "syncReframeControlsFromDraft(activePlayerClip);" in sub_body

    # #player-edit-form calls updatePlayerDirtyState() in finally whenever dialog is open with activePlayerClip
    form_block = re.search(
        r"editForm\?\.addEventListener\('submit', async \(ev\) => \{(.*?)\n  \}\);",
        ui_js,
        re.DOTALL,
    )
    assert form_block is not None
    form_body = form_block.group(1)
    assert "if (playerDlg?.open && activePlayerClip) {\n        updatePlayerDirtyState();\n      }" in form_body


def test_grupo4_item5_perf_zones_mutations_karaoke_and_sse_reconnect():
    presets_js = _read_web("js/views/presets.js")
    crop_js = _read_web("js/components/crop-editor.js")
    store_js = _read_web("js/store.js")
    clips_js = _read_web("js/views/clips.js")

    # presets.js: Subtitles Studio double-submit guard & reset button
    assert "if (isSaving) return;" in presets_js
    for btn_id in ("#btn-save-subtitles", "#btn-reset-subtitles", "#btn-toggle-karaoke"):
        assert btn_id in presets_js

    # crop-editor.js: tickKaraoke renders only on initial frame, word change, or karaoke_fill
    assert "let wordChanged = false;" in crop_js
    assert "wordChanged || revealMode === 'karaoke_fill'" in crop_js
    assert "revealMode !== 'karaoke_fill'" not in crop_js

    # store.js emits snapshot & sse_reconnected; clips.js reloads on sse_reconnected
    assert "emitCustom('snapshot', { ...data, reconnected });" in store_js
    assert "emitCustom('sse_reconnected', data);" in store_js
    assert "emitCustom('sse_reconnected', { fallback: true });" in store_js
    assert "store.on('sse_reconnected'" in clips_js
    assert "unsubSseReconnected();" in clips_js

    # clips.js refreshJobFilterOptions preserves fallback option; job_deleted clears only matching filterJob
    refresh_fn = re.search(r"function refreshJobFilterOptions\(\)\s*\{(.*?)\n  \}", clips_js, re.DOTALL)
    assert refresh_fn is not None
    rf_body = refresh_fn.group(1)
    assert "if (!hasFilter) filterJob = '';" not in rf_body
    assert "!hasFilter ? `<option value=\"${escapeHtml(filterJob)}\" selected>" in rf_body
    del_block = re.search(r"const unsubDeleted = store\.on\('job_deleted',(.*?)\n  \}\);", clips_js, re.DOTALL)
    assert del_block is not None
    assert "data?.id && filterJob && data.id === filterJob" in del_block.group(1)


def test_grupo4_item6_ux_a11y_settings_and_modal_confirmations():
    ws_js = _read_web("js/views/workspace.js")
    css = _read_web("css/app.css")
    settings_js = _read_web("js/views/settings.js")
    presets_js = _read_web("js/views/presets.js")
    main_js = _read_web("js/main.js")
    ui_js = _read_web("js/ui.js")

    # workspace.js: setProgressRing, pinnedCompletedJobId, retry disable + store lookup, delete finally, Excluir
    assert "setProgressRing(ring, pct, ringPct, `${pct}%`);" in ws_js
    assert "let pinnedCompletedJobId = null;" in ws_js
    assert "pinnedCompletedJobId = curSel.id;" in ws_js
    assert "pinnedCompletedJobId = doneId;" in ws_js
    assert "errSlot.querySelector('#ws-retry-detail-btn')?.addEventListener('click'" in ws_js
    assert "if (!btn || btn.disabled) return;" in ws_js
    assert "const latestJob = (store.getState().jobs || []).find((j) => j.id === job.id);" in ws_js
    assert "deletar" not in ws_js.lower()
    assert "Excluir processamento" in ws_js

    # app.css: disabled form styles inside @layer base, preserving layer order
    assert "@layer reset, tokens, base, components, views, utilities;" in css
    assert "input:disabled,\n  select:disabled,\n  textarea:disabled {" in css
    assert "opacity: 0.52;" in css
    assert "cursor: not-allowed;" in css

    # aria-labels on folder/file pickers & Subtitles Studio preview canvas
    assert 'id="btn-pick-output"' in settings_js and 'aria-label="Escolher pasta de clipes exportados"' in settings_js
    assert 'id="btn-pick-temp"' in settings_js and 'aria-label="Escolher pasta de dados, cache e banco SQLite"' in settings_js
    assert 'id="subtitles-preview-canvas"' in presets_js and 'aria-label="Prévia 9:16 das legendas"' in presets_js

    # settings.js: double-submit guard, ffmpeg picker, ytdlp_ok check, env dir callout
    assert "let isSavingSettings = false;" in settings_js
    assert "if (isSavingSettings) return;" in settings_js
    assert 'id="btn-pick-ffmpeg"' in settings_js
    assert "hd.ytdlp_ok ? `Versão ${hd.ytdlp_version || 'desconhecida'}` : (hd.ytdlp_version || 'Não disponível')" in settings_js
    assert "s.data_dir_from_env || s.output_dir_from_env" in settings_js

    # presets.js: Subtitles Studio syncs range sliders & aria-valuetext
    assert "syncAllRangeSliders(container);" in presets_js
    assert "aria-valuetext" in presets_js

    # main.js: unified SSE closed label & async beforeLeaveGuard
    assert "txt.textContent = 'Desconectado';" in main_js
    assert "hwTxt.textContent = state.sseClosed\n          ? 'Clique para reconectar'" in main_js
    assert "allowLeave = (await beforeLeaveGuard()) !== false;" in main_js

    # ui.js + presets.js + settings.js: reframeDraft dirty check & zero window.confirm() in frontend JS
    assert "isPlayerReframeDirty()" in ui_js
    assert "async function canDiscardPlayerChanges()" in ui_js
    for js_file in (WEB_DIR / "js").rglob("*.js"):
        src = js_file.read_text(encoding="utf-8")
        assert "window.confirm(" not in src, f"Unexpected window.confirm() in {js_file.name}"
