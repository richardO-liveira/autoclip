"""Regression tests for Group 3 Audit fixes (Frontend/SSE Sync & Performance, items 1-10)."""

import builtins
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from src.core.config import PipelineSettings, get_paths
from src.core.database import get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui import api as api_mod
from src.gui import frames as frames_mod
from src.gui import job_runner as jr_mod
from src.gui import settings_store
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "src" / "gui" / "web"


def _http_no_redirect(url: str, *, method: str = "GET", headers: dict | None = None):
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            return None

    opener = urllib.request.build_opener(_NoRedirect())
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


# --- Items 1, 2, 3, 4, 5, 6, 7, 8: Frontend JS contracts ---


def test_group3_items_1_6_7_workspace_detail_sync_posters_and_telemetry():
    ws_js = (WEB_DIR / "js" / "views" / "workspace.js").read_text(encoding="utf-8")

    # Item 1: failed job error_message and last_active_stage trigger detail re-render without updated_at churn
    assert "let renderedDetailError = '';" in ws_js
    assert "let renderedDetailLastActiveStage = '';" in ws_js
    assert "(target?.error_message || '') === renderedDetailError" in ws_js
    assert "(target?.last_active_stage || '') === renderedDetailLastActiveStage" in ws_js
    assert "updated_at) ===" not in ws_js

    # Item 7: FAILED and CANCELLED trigger /api/jobs/{id} telemetry refresh
    tel_match = re.search(r"const TELEMETRY_REFRESH_STAGES = new Set\(\[(.*?)\]\);", ws_js, re.DOTALL)
    assert tel_match is not None
    assert "'FAILED'" in tel_match.group(1)
    assert "'CANCELLED'" in tel_match.group(1)

    # Item 6: persistent poster load/error listeners (no { once: true } on poster error)
    poster_block = re.search(
        r"clipsSlot\.querySelectorAll\('\.clip-poster img'\)\.forEach\((.*?)\n\s{8}\}\);",
        ws_js,
        re.DOTALL,
    )
    assert poster_block is not None
    assert "once: true" not in poster_block.group(1)
    assert "addEventListener('load'" in poster_block.group(1)
    assert "addEventListener('error'" in poster_block.group(1)
    assert "if (!clip.poster_url)" in ws_js


def test_group3_items_2_5_8_main_store_and_settings_contracts():
    main_js = (WEB_DIR / "js" / "main.js").read_text(encoding="utf-8")
    store_js = (WEB_DIR / "js" / "store.js").read_text(encoding="utf-8")
    settings_js = (WEB_DIR / "js" / "views" / "settings.js").read_text(encoding="utf-8")

    # Item 2: SSE disconnected pill triggers direct reconnectSSE() instead of navigating to #settings
    assert "txt.textContent = 'Desconectado';" in main_js
    assert "Clique para reconectar" in main_js
    assert "pill.dataset.sseClosed = 'true'" in main_js
    assert "if (!store.getState().sseClosed) return;" in main_js
    assert "await store.reconnectSSE();" in main_js
    assert "async reconnectSSE()" in store_js
    assert "function connectSSE()" in store_js

    # Item 8: ignoreNextHashChange only armed when hash actually differs and safely cleared
    assert "let ignoreNextHashTarget = '';" in main_js
    assert "function clearIgnoreNextHashChange()" in main_js
    assert "if (window.location.hash !== targetHash)" in main_js
    assert "ignoreNextHashTimer = setTimeout" in main_js

    # Item 5: deduplicated jobs/presets/settings sync between store SSE and settings view
    assert "let pendingJobsRefresh = null;" in store_js
    assert "let pendingPresetsRefresh = null;" in store_js
    assert "syncAfterSettingsChange(" in store_js
    assert "isThemeOnlySettingsChange(" in store_js
    assert "await store.syncAfterSettingsChange(updated" in settings_js


def test_group3_item_3_player_modal_syncs_fields_and_dirty_baseline():
    ui_js = (WEB_DIR / "js" / "ui.js").read_text(encoding="utf-8")
    clip_updated_block = re.search(
        r"store\.on\('clip_updated',\s*\(updated\)\s*=>\s*\{(.*?)\n\s*\}\);",
        ui_js,
        re.DOTALL,
    )
    assert clip_updated_block is not None
    body = clip_updated_block.group(1)
    assert "titleDirty" in body
    assert "captionDirty" in body
    assert "playerOriginalTitle = updated.title_overlay || '';" in body
    assert "playerOriginalCaption = updated.caption_text || '';" in body
    assert "if (titleInput && !titleDirty) titleInput.value = playerOriginalTitle;" in body
    assert "if (captionInput && !captionDirty) captionInput.value = playerOriginalCaption;" in body
    assert "updatePlayerDirtyState();" in body
    assert "document.getElementById('player-title')" in body
    assert "document.getElementById('player-duration')" in body
    assert "document.getElementById('player-viral-ring')" in body
    assert "document.getElementById('player-hook-progress')" in body
    assert "document.getElementById('player-hashtags-list')" in body


def test_group3_items_4_5_6_clips_and_presets_sync_and_sequential_ai():
    clips_js = (WEB_DIR / "js" / "views" / "clips.js").read_text(encoding="utf-8")
    presets_js = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")

    # Item 4: clips.js reloads on settings_updated data_dir/output_dir change & cleans up listener
    assert "store.on('settings_updated'" in clips_js
    assert "unsubSettings();" in clips_js

    # Item 6: clips.js keeps poster error listener active & handles empty poster_url
    poster_block = re.search(
        r"gridHost\.querySelectorAll\('\.clip-poster img'\)\.forEach\((.*?)\n\s{4}\}\);",
        clips_js,
        re.DOTALL,
    )
    assert poster_block is not None
    assert "once: true" not in poster_block.group(1)
    assert "addEventListener('load'" in poster_block.group(1)
    assert "addEventListener('error'" in poster_block.group(1)
    assert "if (!clip.poster_url)" in clips_js

    # Item 4: presets.js now edits global default subtitles with live 9:16 preview & leave guard
    assert 'id="subtitles-studio-form"' in presets_js
    assert 'id="subtitles-preview-canvas"' in presets_js
    assert "api.savePreset('default', draft)" in presets_js
    assert "setBeforeLeaveGuard" in presets_js
    assert "editor.destroy();" in presets_js


# --- Item 5 (Backend): Single-flight deduplication in frames.py and api.py ---


def test_frames_capture_frame_single_flight_deduplicates_concurrent_remote_and_local(
    isolated_app_env, monkeypatch, tmp_path
):
    frames_mod.clear_frame_cache()
    monkeypatch.setattr(frames_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg.exe", "ffprobe.exe"))

    resolve_calls = 0
    capture_calls = 0
    lock = threading.Lock()
    entered_capture = threading.Event()
    release_capture = threading.Event()

    def _fake_resolve(url, ffmpeg_bin):
        nonlocal resolve_calls
        with lock:
            resolve_calls += 1
        return ("https://cdn.example/stream.m3u8", {"User-Agent": "test"})

    def _fake_capture(ffmpeg_bin, target, ts, http_headers=None):
        nonlocal capture_calls
        with lock:
            capture_calls += 1
        entered_capture.set()
        release_capture.wait(timeout=5.0)
        return b"\xff\xd8\xff\xd9-remote-jpeg"

    monkeypatch.setattr(frames_mod, "_resolve_stream_url", _fake_resolve)
    monkeypatch.setattr(frames_mod, "_ffmpeg_capture_jpeg", _fake_capture)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(frames_mod.capture_frame_jpeg, "https://youtube.com/watch?v=sf1", 5.0)
        assert entered_capture.wait(timeout=3.0)
        f2 = pool.submit(frames_mod.capture_frame_jpeg, "https://youtube.com/watch?v=sf1", 5.0)
        time.sleep(0.05)
        release_capture.set()
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert r1 == b"\xff\xd8\xff\xd9-remote-jpeg"
    assert r2 == r1
    assert resolve_calls == 1
    assert capture_calls == 1

    # Also verify local file single-flight and error propagation + recovery
    local_vid = tmp_path / "sample.mp4"
    local_vid.write_bytes(b"mp4-bytes")
    frames_mod.clear_frame_cache()
    entered_capture.clear()
    release_capture.clear()
    fail_once = True
    local_calls = 0

    def _flaky_capture(ffmpeg_bin, target, ts, http_headers=None):
        nonlocal capture_calls, local_calls, fail_once
        with lock:
            local_calls += 1
        entered_capture.set()
        release_capture.wait(timeout=5.0)
        if fail_once:
            fail_once = False
            raise RuntimeError("transient ffmpeg failure")
        return b"\xff\xd8\xff\xd9-local-ok"

    monkeypatch.setattr(frames_mod, "_ffmpeg_capture_jpeg", _flaky_capture)
    with ThreadPoolExecutor(max_workers=2) as pool:
        e1 = pool.submit(frames_mod.capture_frame_jpeg, str(local_vid), 2.0)
        assert entered_capture.wait(timeout=3.0)
        e2 = pool.submit(frames_mod.capture_frame_jpeg, str(local_vid), 2.0)
        time.sleep(0.05)
        release_capture.set()
        with pytest.raises(RuntimeError, match="transient ffmpeg failure"):
            e1.result(timeout=5.0)
        with pytest.raises(RuntimeError, match="transient ffmpeg failure"):
            e2.result(timeout=5.0)

    assert local_calls == 1
    # Subsequent retry must succeed (failed single-flight slot was cleaned up)
    release_capture.set()
    ok = frames_mod.capture_frame_jpeg(str(local_vid), 2.0)
    assert ok == b"\xff\xd8\xff\xd9-local-ok"
    assert local_calls == 2
    frames_mod.clear_frame_cache()


def test_collect_health_single_flight_coalesces_concurrent_probes(isolated_app_env, monkeypatch):
    api_mod.invalidate_health_cache()
    runner = JobRunner(EventBus())

    probe_calls = 0
    probe_lock = threading.Lock()
    entered_probe = threading.Event()
    release_probe = threading.Event()

    monkeypatch.setattr(api_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg.exe", "ffprobe.exe"))
    monkeypatch.setattr(api_mod, "_probe_binary_version", lambda cmd, timeout=5: "ffmpeg 7.0")
    monkeypatch.setattr(api_mod, "_get_inprocess_ytdlp_version", lambda: "2026.01.01")
    monkeypatch.setattr(api_mod, "discover_js_runtime", lambda: ("node", "node.exe"))
    monkeypatch.setattr(api_mod, "_check_webview2", lambda: (True, "130.0"))
    monkeypatch.setattr(api_mod, "is_cuda_whisper_ready", lambda: False)

    def _slow_hw_encoders(ff_path, force_refresh=False):
        nonlocal probe_calls
        with probe_lock:
            probe_calls += 1
        entered_probe.set()
        release_probe.wait(timeout=5.0)
        return {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False}

    monkeypatch.setattr(api_mod, "discover_hw_encoders", _slow_hw_encoders)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(api_mod.collect_health, runner, True)
        assert entered_probe.wait(timeout=3.0)
        f2 = pool.submit(api_mod.collect_health, runner, True)
        time.sleep(0.05)
        release_probe.set()
        h1 = f1.result(timeout=5.0)
        h2 = f2.result(timeout=5.0)

    assert probe_calls == 1
    assert h1["ffmpeg_ok"] is True
    assert h2["ffmpeg_ok"] is True

    # Invalidating cache triggers a fresh probe on next call
    api_mod.invalidate_health_cache()
    h3 = api_mod.collect_health(runner, refresh=False)
    assert probe_calls == 2
    assert h3["hw_encoders"]["recommended"] == "libx264"


# --- Item 9: Managed log handle reuse & SQL COUNT for clips ---


def test_job_runner_append_log_reuses_handle_and_closes_cleanly(isolated_app_env, monkeypatch, tmp_path):
    runner = JobRunner(EventBus())
    job_id = "job_log_handle_reuse"
    log_path = runner._job_log_path(job_id)

    open_count = 0
    real_open = builtins.open

    def _counting_open(file, mode="r", *args, **kwargs):
        nonlocal open_count
        if Path(file) == log_path and "a" in mode:
            open_count += 1
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _counting_open)

    for i in range(25):
        runner._append_log(job_id, "info", f"msg-{i}")

    # Opened once and reused across all 25 appends
    assert open_count == 1
    # Flushed immediately so disk readers see every line right away
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 25
    assert json.loads(lines[-1])["message"] == "msg-24"

    # Trim path closes open handle before atomic_replace_with_retry
    monkeypatch.setattr(jr_mod, "MAX_LOG_FILE_BYTES", 512)
    monkeypatch.setattr(jr_mod, "LOG_FILE_TRIM_KEEP_BYTES", 256)
    runner._append_log(job_id, "info", "x" * 600)
    assert log_path.stat().st_size <= 512
    assert job_id not in runner._log_handles

    # Append again -> reopens handle; then on_data_dir_changed & shutdown close all handles
    runner._append_log(job_id, "info", "after-trim")
    assert job_id in runner._log_handles
    custom_dir = tmp_path / "other_data_dir"
    settings_store.save_settings(settings_store.AppSettings(data_dir=str(custom_dir)))
    runner.on_data_dir_changed()
    assert len(runner._log_handles) == 0

    # Delete job closes handle before rmtree
    del_job_id = "job_log_del"
    with get_session() as session:
        session.add(
            Job(
                id=del_job_id,
                source_url="https://youtube.com/watch?v=del",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.FAILED,
            )
        )
        session.commit()
    runner._append_log(del_job_id, "info", "to-delete")
    assert del_job_id in runner._log_handles
    runner.delete_job(del_job_id)
    assert del_job_id not in runner._log_handles
    assert not (get_paths().jobs_dir / del_job_id).exists()

    # Shutdown closes any remaining handles
    runner._append_log("job_shutdown_close", "info", "bye")
    assert len(runner._log_handles) >= 1
    runner.shutdown()
    assert len(runner._log_handles) == 0


def test_job_runner_counts_clips_with_sql_count(isolated_app_env):
    jr_src = (REPO_ROOT / "src" / "gui" / "job_runner.py").read_text(encoding="utf-8")
    assert "func.count(Clip.id)" in jr_src
    assert "len(session.exec(select(Clip).where(Clip.job_id == job_id)).all())" not in jr_src
    assert "len(cancel_session.exec(select(Clip).where(Clip.job_id == job_id)).all())" not in jr_src
    assert "len(dq_session.exec(select(Clip).where(Clip.job_id == job_id)).all())" not in jr_src

    job_id = "job_count_sql"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=cnt",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        for idx in range(3):
            session.add(
                Clip(
                    id=f"{job_id}_c{idx}",
                    job_id=job_id,
                    start_time=float(idx * 10),
                    end_time=float(idx * 10 + 8),
                    duration_seconds=8.0,
                    virality_score=80.0,
                    hook_strength=0.8,
                    status=ClipStatus.RENDERED,
                )
            )
        session.commit()

    with get_session() as session:
        assert JobRunner._count_job_clips(session, job_id) == 3
        assert JobRunner._count_job_clips(session, "missing_job") == 0


# --- Item 10: HTTP HEAD support & .env.example alignment ---


def test_server_supports_head_without_body_or_nonce_consumption(isolated_app_env):
    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        # HEAD / returns 200 with Content-Length > 0 and empty body
        st_root, hdr_root, body_root = _http_no_redirect(f"{srv.base_url}/", method="HEAD")
        assert st_root == 200
        assert int(hdr_root.get("Content-Length", "0")) > 0
        assert body_root == b""

        # HEAD /api/health requires auth (401) and returns 200 empty body when authenticated
        st_unauth, _, body_unauth = _http_no_redirect(f"{srv.base_url}/api/health", method="HEAD")
        assert st_unauth == 401
        assert body_unauth == b""

        st_health, hdr_health, body_health = _http_no_redirect(
            f"{srv.base_url}/api/health", method="HEAD", headers=tok_hdr
        )
        assert st_health == 200
        assert int(hdr_health.get("Content-Length", "0")) > 0
        assert body_health == b""

        # HEAD /events returns immediately with text/event-stream and does not hang
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3)
        try:
            conn.request("HEAD", "/events", headers={"X-AutoClip-Token": srv.auth_token})
            resp = conn.getresponse()
            raw_sse = resp.read()
            assert resp.status == 200
            assert "text/event-stream" in (resp.getheader("Content-Type") or "")
            assert raw_sse == b""
        finally:
            conn.close()

        # HEAD /media/clip/{id} (full and Range 206) returns headers with empty body
        mp4_path = get_paths().output_dir / "head_test_clip.mp4"
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        mp4_payload = b"0123456789ABCDEF" * 64
        mp4_path.write_bytes(mp4_payload)
        with get_session() as session:
            session.add(
                Job(
                    id="job_head_media",
                    source_url="https://youtube.com/watch?v=head",
                    platform=PlatformType.YOUTUBE,
                    creator_preset_id="default",
                    status=JobStatus.COMPLETED,
                )
            )
            session.add(
                Clip(
                    id="clip_head_1",
                    job_id="job_head_media",
                    start_time=0.0,
                    end_time=10.0,
                    duration_seconds=10.0,
                    virality_score=85.0,
                    hook_strength=0.9,
                    status=ClipStatus.RENDERED,
                    rendered_path=str(mp4_path),
                    file_size_bytes=len(mp4_payload),
                )
            )
            session.commit()

        st_m200, hdr_m200, body_m200 = _http_no_redirect(
            f"{srv.base_url}/media/clip/clip_head_1", method="HEAD", headers=tok_hdr
        )
        assert st_m200 == 200
        assert int(hdr_m200.get("Content-Length", "0")) == len(mp4_payload)
        assert hdr_m200.get("Accept-Ranges") == "bytes"
        assert body_m200 == b""

        st_m206, hdr_m206, body_m206 = _http_no_redirect(
            f"{srv.base_url}/media/clip/clip_head_1",
            method="HEAD",
            headers={**tok_hdr, "Range": "bytes=0-99"},
        )
        assert st_m206 == 206
        assert int(hdr_m206.get("Content-Length", "0")) == 100
        assert hdr_m206.get("Content-Range") == f"bytes 0-99/{len(mp4_payload)}"
        assert body_m206 == b""

        # HEAD /?token=<nonce> must NOT consume single-use bootstrap nonce; subsequent GET succeeds with 302
        nonce = srv._httpd.issue_bootstrap_nonce()
        st_hn, _, _ = _http_no_redirect(f"{srv.base_url}/?token={nonce}", method="HEAD")
        assert st_hn == 200
        st_gn, hdr_gn, _ = _http_no_redirect(f"{srv.base_url}/?token={nonce}", method="GET")
        assert st_gn == 302
        assert "autoclip_session=" in (hdr_gn.get("Set-Cookie") or "")
    finally:
        srv.stop()
        runner.shutdown()


def test_env_example_matches_pipeline_defaults_and_documents_real_vars():
    env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    defaults = PipelineSettings()

    assert f"AUTOCLIP_GEMINI_MODEL={defaults.gemini_model}" in env_text
    assert f"AUTOCLIP_OUTPUT_LANGUAGE={defaults.output_language}" in env_text
    assert f"WHISPER_MODEL={defaults.whisper_model}" in env_text
    assert f"WHISPER_LANGUAGE={defaults.whisper_language}" in env_text
    assert f"WHISPER_DEVICE={defaults.whisper_device}" in env_text
    assert f"WHISPER_COMPUTE_TYPE={defaults.whisper_compute_type}" in env_text
    assert "WHISPER_DEVICE=cpu" not in env_text

    for expected_var in (
        "AUTOCLIP_APP_DIR",
        "AUTOCLIP_DATA_DIR",
        "AUTOCLIP_OUTPUT_DIR",
        "AUTOCLIP_DB_PATH",
        "AUTOCLIP_PRESETS_DIR",
        "AUTOCLIP_COOKIES_FILE",
        "AUTOCLIP_COOKIES_FROM_BROWSER",
        "AUTOCLIP_ALLOW_PRIVATE_URLS",
    ):
        assert expected_var in env_text
