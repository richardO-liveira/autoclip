"""Regression tests for Group 5 fixes (Performance, Accessibility, Popovers & UX)."""

from contextlib import contextmanager
import json
from pathlib import Path
import re

from src.core.config import get_paths
from src.core.database import get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, SignalsData
from src.gui import api as gui_api
from src.gui import frames
from src.gui.api import APIRouter, clear_signals_cache
from src.gui.job_runner import EventBus, JobRunner

WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "gui" / "web"


def test_g5_has_clip_source_media_skips_probe_and_used_in_serialize(isolated_app_env, tmp_path, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("Duration probing should not run during listing/serialization")

    monkeypatch.setattr(frames, "_infer_trimmed_segment_offset", _boom)
    monkeypatch.setattr(frames, "_probe_media_duration_seconds", _boom)

    raw_seg = tmp_path / "raw_clip.mp4"
    raw_seg.write_bytes(b"\x00\x00\x00\x20ftypisom")
    local_src = tmp_path / "source_vod.mp4"
    local_src.write_bytes(b"\x00\x00\x00\x20ftypmp42")

    job_local = Job(id="job_g5_local", source_url=str(local_src), status=JobStatus.COMPLETED)
    job_remote = Job(id="job_g5_remote", source_url="https://youtube.com/watch?v=dQw4w9WgXcQ", status=JobStatus.COMPLETED)

    clip_with_raw = Clip(
        id="job_g5_remote_clip_1",
        job_id=job_remote.id,
        start_time=10.0,
        end_time=45.0,
        virality_score=88.0,
        raw_segment_path=str(raw_seg),
        status=ClipStatus.RENDERED,
    )
    clip_from_local_job = Clip(
        id="job_g5_local_clip_1",
        job_id=job_local.id,
        start_time=5.0,
        end_time=35.0,
        virality_score=80.0,
        status=ClipStatus.RENDERED,
    )
    clip_missing = Clip(
        id="job_g5_remote_clip_2",
        job_id=job_remote.id,
        start_time=50.0,
        end_time=80.0,
        virality_score=75.0,
        status=ClipStatus.RENDERED,
    )

    assert frames.has_clip_source_media(clip_with_raw, job_remote) is True
    assert frames.has_clip_source_media(clip_from_local_job, job_local) is True
    assert frames.has_clip_source_media(clip_missing, job_remote) is False

    seg_dir = get_paths().jobs_dir / job_remote.id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_raw = seg_dir / "clip_2_raw.mp4"
    seg_raw.write_bytes(b"\x00\x00\x00\x18ftyp")
    assert frames.has_clip_source_media(clip_missing, job_remote) is True

    empty_raw = tmp_path / "empty.mp4"
    empty_raw.write_bytes(b"")
    clip_empty = Clip(
        id="job_g5_remote_clip_3",
        job_id=job_remote.id,
        start_time=1.0,
        end_time=20.0,
        virality_score=70.0,
        raw_segment_path=str(empty_raw),
        status=ClipStatus.RENDERED,
    )
    assert frames.has_clip_source_media(clip_empty, job_remote) is False

    serialized = gui_api._serialize_clip(clip_with_raw, job_remote)
    assert serialized["can_rerender"] is True


def test_g5_signals_cache_uses_json_loads_and_invalidates_on_change(isolated_app_env, monkeypatch):
    clear_signals_cache()

    def _forbid_pydantic(*_args, **_kwargs):
        raise AssertionError("SignalsData.model_validate_json should not be called by get_job_detail")

    monkeypatch.setattr(SignalsData, "model_validate_json", _forbid_pydantic)

    with get_session() as session:
        job = Job(
            id="job_g5_sig",
            source_url="https://youtube.com/watch?v=test_g5",
            status=JobStatus.COMPLETED,
        )
        session.add(job)
        session.commit()

    sig_dir = get_paths().jobs_dir / "job_g5_sig"
    sig_dir.mkdir(parents=True, exist_ok=True)
    sig_file = sig_dir / "signals_normalized.json"
    sig_file.write_text(
        json.dumps(
            {
                "video_id": "test_g5",
                "duration_seconds": 120.0,
                "signals": [
                    {"timestamp": 0.0, "audio_rms_db": -20.0, "vad_probability": 0.2, "heatmap_intensity": 0.1, "composite_hype_score": 0.35},
                    {"timestamp": 60.0, "audio_rms_db": -8.0, "vad_probability": 0.9, "heatmap_intensity": 0.8, "composite_hype_score": 0.82},
                ],
            }
        ),
        encoding="utf-8",
    )

    bus = EventBus()
    runner = JobRunner(bus)
    router = APIRouter(runner)
    try:
        read_calls = 0
        orig_read_text = Path.read_text

        def _counting_read_text(self, *args, **kwargs):
            nonlocal read_calls
            if self == sig_file:
                read_calls += 1
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", _counting_read_text)

        det1 = router.get_job_detail("job_g5_sig")
        assert det1["has_signals"] is True
        assert det1["signals_info"]["point_count"] == 2
        assert det1["signals_info"]["peak_hype_score"] == 0.82
        assert read_calls == 1

        det2 = router.get_job_detail("job_g5_sig")
        assert det2["signals_info"]["peak_hype_score"] == 0.82
        assert read_calls == 1  # Served from LRU cache without re-reading disk

        # Rewrite with different size/content -> cache misses and reflects new peak
        sig_file.write_text(
            json.dumps(
                {
                    "video_id": "test_g5",
                    "duration_seconds": 180.0,
                    "signals": [
                        {"timestamp": 0.0, "audio_rms_db": -20.0, "vad_probability": 0.2, "heatmap_intensity": 0.1, "composite_hype_score": 0.4},
                        {"timestamp": 30.0, "audio_rms_db": -6.0, "vad_probability": 0.95, "heatmap_intensity": 0.9, "composite_hype_score": 0.95},
                        {"timestamp": 90.0, "audio_rms_db": -12.0, "vad_probability": 0.6, "heatmap_intensity": 0.4, "composite_hype_score": 0.55},
                    ],
                }
            ),
            encoding="utf-8",
        )
        det3 = router.get_job_detail("job_g5_sig")
        assert det3["signals_info"]["point_count"] == 3
        assert det3["signals_info"]["peak_hype_score"] == 0.95
        assert read_calls == 2
    finally:
        clear_signals_cache()
        runner.shutdown()


def test_g5_list_clips_and_job_detail_serialize_outside_sqlite_session(isolated_app_env, monkeypatch):
    with get_session() as session:
        job = Job(
            id="job_g5_sess",
            source_url="https://youtube.com/watch?v=sess_g5",
            status=JobStatus.COMPLETED,
        )
        clip = Clip(
            id="job_g5_sess_clip_1",
            job_id=job.id,
            start_time=10.0,
            end_time=40.0,
            virality_score=91.0,
            status=ClipStatus.RENDERED,
        )
        session.add(job)
        session.add(clip)
        session.commit()

    in_session = False
    orig_readonly_session = gui_api.get_readonly_session
    orig_serialize = gui_api._serialize_clip
    serialize_states = []

    @contextmanager
    def _tracked_session():
        nonlocal in_session
        in_session = True
        try:
            with orig_readonly_session() as s:
                yield s
        finally:
            in_session = False

    def _tracked_serialize(*args, **kwargs):
        serialize_states.append(in_session)
        return orig_serialize(*args, **kwargs)

    monkeypatch.setattr(gui_api, "get_readonly_session", _tracked_session)
    monkeypatch.setattr(gui_api, "_serialize_clip", _tracked_serialize)

    bus = EventBus()
    runner = JobRunner(bus)
    router = APIRouter(runner)
    try:
        clips = router.list_clips()
        assert len(clips) == 1
        detail = router.get_job_detail("job_g5_sess")
        assert len(detail["clips"]) == 1
        assert serialize_states == [False, False]
    finally:
        runner.shutdown()


def test_g5_frontend_contracts():
    css = (WEB_DIR / "css" / "app.css").read_text(encoding="utf-8")
    assert ".badge-signal" in css
    assert ".toast-item:popover-open" in css
    assert "anchor-name: --ws-ingest-btn" in css
    assert "position-anchor: --ws-ingest-btn" in css
    assert "@media (max-width: 1380px)" in css
    cam_rule = re.search(r"\.crop-fieldset\.is-cam\s*\{([^}]*)\}", css)
    assert cam_rule is not None and "var(--accent)" in cam_rule.group(1)

    crop_js = (WEB_DIR / "js" / "components" / "crop-editor.js").read_text(encoding="utf-8")
    assert "revealMode !== 'karaoke_fill'" not in crop_js
    assert "blurCacheCanvas" in crop_js
    assert "requestAnimationFrame" in crop_js
    assert "linePos" in crop_js

    api_js = (WEB_DIR / "js" / "api.js").read_text(encoding="utf-8")
    assert "EventSource.CLOSED" in api_js

    store_js = (WEB_DIR / "js" / "store.js").read_text(encoding="utf-8")
    assert "store.refreshHealth(false)" in store_js
    assert "lastSnapshotAt" in store_js

    main_js = (WEB_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert "export function setBeforeLeaveGuard" in main_js
    assert "txt.textContent = 'Desconectado';" in main_js
    assert "boot-retry-btn" in main_js
    assert "autoclip:select-job" in main_js

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    toast_region = re.search(r'<div id="toast-region"[^>]*>', html)
    assert toast_region is not None and "aria-live" not in toast_region.group(0)
    assert '<span class="copy-feedback" role="status"></span>' in html
    assert 'id="reframe-coord-target"' in html
    assert 'id="player-video-error"' in html
    play_btn = re.search(r'<button[^>]*id="player-play-btn"[^>]*>', html)
    assert play_btn is not None and "autofocus" in play_btn.group(0)

    ui_js = (WEB_DIR / "js" / "ui.js").read_text(encoding="utf-8")
    assert "toastDismissFns" in ui_js
    assert "onPlayerClipUpdated = null;" in ui_js
    assert "reframeDraft = null;" in ui_js
    assert "if (!dlg || dlg.open)" in ui_js

    presets_js = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    assert "export function renderPresets(container, { setBeforeLeaveGuard = null } = {})" in presets_js
    assert 'id="subtitles-studio-form"' in presets_js
    assert 'id="subtitles-preview-canvas"' in presets_js

    ws_js = (WEB_DIR / "js" / "views" / "workspace.js").read_text(encoding="utf-8")
    assert "togglePopover({ source: tipBtn })" in ws_js
    assert "deletingJobIds.has(job.id)" in ws_js
    assert "ws-filter-show-all-btn" in ws_js
    assert 'aria-current="true"' in ws_js

    clips_js = (WEB_DIR / "js" / "views" / "clips.js").read_text(encoding="utf-8")
    assert "shortSourceLabel(j.source_url)" in clips_js
    assert "applyClipUpdateInPlace" in clips_js

    settings_js = (WEB_DIR / "js" / "views" / "settings.js").read_text(encoding="utf-8")
    assert "30000" in settings_js
    assert "setBeforeLeaveGuard" in settings_js
