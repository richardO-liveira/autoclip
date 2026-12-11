"""Regression tests for Group 4 fixes (C2, A17-A21, M12-M14, U1-U5)."""

from pathlib import Path
import re

from src.core.presets import is_builtin_preset, is_user_preset
from src.gui.api import APIRouter
from src.gui.job_runner import EventBus, JobRunner

WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "gui" / "web"


def _drain_events(sub):
    out = []
    while not sub.empty():
        ev = sub.get_nowait()
        if ev is not None:
            out.append(ev)
    return out


def test_a19_remove_builtin_override_publishes_preset_saved_and_custom_publishes_deleted(isolated_app_env):
    bus = EventBus()
    sub = bus.subscribe()
    runner = JobRunner(bus)
    router = APIRouter(runner)

    # Save override of built-in default preset
    orig = next(p for p in router.list_presets_detailed() if p["creator_id"] == "default")
    custom_override = {**orig, "name": "Diretor Default Override G4"}
    router.save_preset_payload("default", custom_override)
    assert is_user_preset("default") is True
    _drain_events(sub)

    # Removing built-in override restores built-in and MUST emit preset_saved (not preset_deleted)
    res_builtin = router.remove_preset("default")
    assert res_builtin == {"ok": True, "creator_id": "default"}
    assert is_builtin_preset("default") is True
    assert is_user_preset("default") is False

    events_builtin = _drain_events(sub)
    assert len(events_builtin) == 1
    assert events_builtin[0]["event"] == "preset_saved"
    assert events_builtin[0]["data"]["creator_id"] == "default"
    assert events_builtin[0]["data"]["is_builtin"] is True
    assert events_builtin[0]["data"]["is_user_override"] is False

    # Pure user preset deletion MUST still emit preset_deleted
    router.save_preset_payload(
        None,
        {
            "creator_id": "custom_g4_test",
            "name": "Custom G4 Test",
            "layout_mode": "split_screen_preset",
        },
    )
    _drain_events(sub)

    res_custom = router.remove_preset("custom_g4_test")
    assert res_custom == {"ok": True, "creator_id": "custom_g4_test"}

    events_custom = _drain_events(sub)
    assert len(events_custom) == 1
    assert events_custom[0]["event"] == "preset_deleted"
    assert events_custom[0]["data"] == {"creator_id": "custom_g4_test"}


def test_c2_presets_and_settings_remove_container_click_listener():
    settings_src = (WEB_DIR / "js" / "views" / "settings.js").read_text(encoding="utf-8")
    assert "container.addEventListener('click', onContainerClick)" in settings_src
    assert "container.removeEventListener('click', onContainerClick)" in settings_src
    presets_src = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    assert "editor.destroy();" in presets_src


def test_a17_and_u4_app_css_light_dark_accordions_and_responsive_deck():
    css = (WEB_DIR / "css" / "app.css").read_text(encoding="utf-8")

    # A17: shadow vars inside @supports light-dark block must wrap only <color> values
    supports_idx = css.index("@supports (color: light-dark(")
    supports_section = css[supports_idx:supports_idx + 3500]
    shadow_block = re.search(r"--shadow-panel:(.*?--shadow-elevated:.*?;)", supports_section, re.DOTALL)
    assert shadow_block is not None
    block_text = shadow_block.group(1)
    assert "light-dark(oklch(" in block_text
    assert not re.search(r"light-dark\(\s*0\s+", css)

    # U4: accordion titles share disclosure chevron
    assert ".accordion-summary-title::before" in css
    assert "details[open] > summary .accordion-summary-title::before" in css

    # U4: workspace-deck-left unlocks height and overflow on <=1080px
    mq = re.search(r"@media \(max-width: 1080px\)\s*\{.*?\.workspace-deck-left\s*\{([^}]*)\}", css, re.DOTALL)
    assert mq is not None
    deck_rules = mq.group(1)
    assert "max-block-size: none" in deck_rules
    assert "overflow-y: visible" in deck_rules


def test_a18_settings_js_handles_cached_whisper_ready_and_escaped_options():
    src = (WEB_DIR / "js" / "views" / "settings.js").read_text(encoding="utf-8")
    assert 'id="api-key-status-badge"' in src
    assert "q('#api-key-status-badge')" in src
    assert "escapeHtml(wm)" in src
    assert "if (res?.status === 'ready')" in src
    assert "if (bar) bar.value = 100;" in src


def test_a20_a21_m14_ui_js_player_modal_races_shortcuts_and_dirty_guards():
    src = (WEB_DIR / "js" / "ui.js").read_text(encoding="utf-8")
    assert "ev.ctrlKey || ev.metaKey || ev.altKey" in src
    assert "ev.target.closest('button, summary, a[href]')" in src
    assert "async function canDiscardPlayerChanges()" in src
    assert "dlg === playerDlg && !(await canDiscardPlayerChanges())" in src
    assert "playerDlg?.open && activePlayerClip?.id === clipId" in src
    assert "else if (!reframeDraft.camera_crop)" in src
    assert "loadBtn.textContent = 'Carregando…'" in src
    assert "btn.textContent = 'Detectando…'" in src


def test_m12_and_u5_main_and_store_js_routing_and_health_dedup():
    main_js = (WEB_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert "try {\n      param = decodeURIComponent(rawParam);\n    } catch" in main_js
    cleanup_pos = main_js.index("if (typeof currentCleanup === 'function')")
    vt_pos = main_js.index("document.startViewTransition")
    assert cleanup_pos < vt_pos

    store_js = (WEB_DIR / "js" / "store.js").read_text(encoding="utf-8")
    assert "let pendingHealthRefresh = null;" in store_js
    assert "store.refreshHealth(true)" in store_js


def test_m13_m14_u2_u3_presets_js_sequences_dirty_prompt_and_clamping():
    src = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    assert "confirmDialog(" in src
    assert "setBeforeLeaveGuard" in src
    assert "savedSnapshot" in src


def test_m14_u1_u3_u5_workspace_and_clips_guards():
    ws_js = (WEB_DIR / "js" / "views" / "workspace.js").read_text(encoding="utf-8")
    assert "if (isSubmitting) return;" in ws_js
    assert "deletingJobIds" in ws_js
    assert "inFlightDetailPromise" in ws_js
    assert "loadedDetailForJob !== selectedJobId" not in ws_js
    assert "window.pywebview" in ws_js

    clips_js = (WEB_DIR / "js" / "views" / "clips.js").read_text(encoding="utf-8")
    assert "const hasActiveFilters = Boolean(filterJob || filterStatus || filterSearch.trim());" in clips_js
    assert "let inFlightReload = null;" in clips_js
    assert "let needsAnotherReload = false;" in clips_js
    assert "const curatingClipIds = new Set();" in clips_js
    assert "clips-loading-chip" in clips_js


def test_group1_app_css_hidden_and_indeterminate_progress():
    css = (WEB_DIR / "css" / "app.css").read_text(encoding="utf-8")
    assert "[hidden]" in css
    assert "display: none !important;" in css
    assert "progress.linear-progress:indeterminate" in css
    assert "@keyframes ac-linear-indeterminate" in css


def test_group1_ui_and_main_js_player_copy_navigation_and_ffprobe():
    ui_js = (WEB_DIR / "js" / "ui.js").read_text(encoding="utf-8")
    assert "{ capture: true }" in ui_js
    assert "document.querySelector('dialog[open]') || document.body" in ui_js
    assert "isCurating" in ui_js
    assert "reframeDetectSeq" in ui_js
    assert "preserveMeta" in ui_js
    assert "resetReframeAsyncState" in ui_js
    assert "SINGLE_REGION_MODES" in ui_js

    main_js = (WEB_DIR / "js" / "main.js").read_text(encoding="utf-8")
    stale_pos = main_js.index("if (isStale()) return;")
    title_assign_pos = main_js.index("if (titleEl) titleEl.textContent = meta.title;")
    assert stale_pos < title_assign_pos
    assert "ffprobe_ok" in main_js
    assert "clip_rerender_failed" in main_js


def test_group1_presets_js_thumbnails_races_and_duration_cap():
    src = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    assert "setPreviewLayoutOverride" in src
    assert "face_tracking_9_16" in src
    assert "dual_cam_split" in src


def test_group1_settings_and_store_js_whisper_theme_and_log_order():
    settings_js = (WEB_DIR / "js" / "views" / "settings.js").read_text(encoding="utf-8")
    assert "int8_float16" in settings_js
    assert 'value="default"' in settings_js
    assert "activeWhisperDl" in settings_js
    assert "settings-cuda-badge" in settings_js
    assert "settings-encoder-rec-badge" in settings_js
    assert "syncHardwareBadgesAndEncoders" in settings_js

    store_js = (WEB_DIR / "js" / "store.js").read_text(encoding="utf-8")
    assert "export const MAX_LOGS_PER_JOB" in store_js
    assert "logResetVersionByJob" in store_js
    assert "getJobLogResetVersion" in store_js
    assert "themeSaveTimer" in store_js
    assert store_js.count("dataDirChanged") >= 2


def test_group1_workspace_js_refetch_logs_drawer_and_actions():
    ws_js = (WEB_DIR / "js" / "views" / "workspace.js").read_text(encoding="utf-8")
    assert "needsDetailRefetch" in ws_js
    assert "suppressDrawerToggle" in ws_js
    assert "MAX_LOGS_PER_JOB" in ws_js
    assert "ffprobe_ok" in ws_js
    assert "renderedLogResetVersion" in ws_js
