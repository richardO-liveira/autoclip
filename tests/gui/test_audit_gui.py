"""Regression tests for GUI backend audit fixes (job_runner, frames, api, server)."""

import json
import urllib.error
import urllib.request

import pytest

from src.core.config import get_paths
from src.core.database import get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui.api import APIError, APIRouter
from src.gui.frames import resolve_clip_source_media
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer


def _http(url, *, method="GET", headers=None, data=None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _seed_job_and_clip(isolated_app_env, job_id="job_audit1", clip_id="job_audit1_c1", raw_offset=0.0):
    paths = get_paths()
    seg_dir = paths.jobs_dir / job_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw_file = seg_dir / "c1_raw.mp4"
    raw_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=test",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.COMPLETED,
        )
        clip = Clip(
            id=clip_id,
            job_id=job_id,
            start_time=120.0,
            end_time=150.0,
            virality_score=85.0,
            hook_strength=80.0,
            raw_segment_path=str(raw_file),
            raw_offset=raw_offset,
            status=ClipStatus.RENDERED,
        )
        session.add(job)
        session.add(clip)
        session.commit()
    return raw_file


def test_rerender_clip_releases_lock_on_commit_error(isolated_app_env, monkeypatch):
    _seed_job_and_clip(isolated_app_env)
    runner = JobRunner(EventBus())

    class _FailCommitSession:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._s = self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def get(self, *args, **kwargs):
            return self._s.get(*args, **kwargs)

        def add(self, obj):
            return self._s.add(obj)

        def commit(self):
            raise RuntimeError("simulated db commit failure")

    orig_get_session = __import__("src.gui.job_runner", fromlist=["get_session"]).get_session
    monkeypatch.setattr("src.gui.job_runner.get_session", lambda: _FailCommitSession(orig_get_session()))

    with pytest.raises(RuntimeError, match="simulated db commit failure"):
        runner.rerender_clip("job_audit1_c1", {"layout_mode": "face_tracking_9_16"}, lambda c, j: {})

    assert not runner.is_clip_rerendering("job_audit1_c1")
    with runner._rerender_lock:
        assert "job_audit1_c1" not in runner._rerendering_jobs


def test_delete_job_blocked_while_clip_rerendering(isolated_app_env):
    _seed_job_and_clip(isolated_app_env)
    runner = JobRunner(EventBus())

    with runner._rerender_lock:
        runner._rerendering_clips.add("job_audit1_c1")
        runner._rerendering_jobs["job_audit1_c1"] = "job_audit1"

    try:
        with pytest.raises(RuntimeError, match="re-renderização"):
            runner.delete_job("job_audit1")
    finally:
        with runner._rerender_lock:
            runner._rerendering_clips.discard("job_audit1_c1")
            runner._rerendering_jobs.pop("job_audit1_c1", None)


def test_cancel_job_during_worker_startup_aborts_before_popen(isolated_app_env, monkeypatch):
    runner = JobRunner(EventBus())
    with get_session() as session:
        job = Job(
            id="job_cancel_race",
            source_url="https://youtube.com/watch?v=race",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

    with runner._lock:
        runner._active_job_id = "job_cancel_race"

    popen_called = False

    def _fake_popen(*args, **kwargs):
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Popen must not be called when cancelled during startup")

    orig_build_cmd = runner._build_worker_command

    def _cancel_mid_startup(jid: str, mc: int):
        assert runner.cancel_job("job_cancel_race") is True
        return orig_build_cmd(jid, mc)

    monkeypatch.setattr(runner, "_build_worker_command", _cancel_mid_startup)
    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", _fake_popen)

    runner._execute_worker("job_cancel_race", max_clips=3)
    assert popen_called is False

    with get_session() as session:
        db_job = session.get(Job, "job_cancel_race")
        assert db_job is not None
        assert db_job.status == JobStatus.FAILED
        assert "Cancelado" in (db_job.error_message or "")


def test_resolve_clip_source_media_preserves_zero_raw_offset(isolated_app_env):
    raw_file = _seed_job_and_clip(isolated_app_env, raw_offset=0.0)
    with get_session() as session:
        clip = session.get(Clip, "job_audit1_c1")
        job = session.get(Job, "job_audit1")
        # Force fallback path lookup (no raw_segment_path on clip)
        clip.raw_segment_path = None
        resolved = resolve_clip_source_media(clip, job)
        assert resolved is not None
        path, offset = resolved
        assert path == raw_file.resolve()
        assert offset == 0.0


def test_update_settings_blocks_data_dir_change_with_active_job(isolated_app_env, tmp_path):
    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    with runner._lock:
        runner._active_job_id = "job_busy"

    try:
        with pytest.raises(APIError) as exc_info:
            router.update_settings_payload({"data_dir": str(tmp_path / "other_data_dir")})
        assert exc_info.value.status == 409
    finally:
        with runner._lock:
            runner._active_job_id = None


def test_save_preset_invalid_subtitle_returns_422(isolated_app_env):
    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    with pytest.raises(APIError) as exc_info:
        router.save_preset_payload(
            None,
            {
                "creator_id": "bad_sub_preset",
                "name": "Bad Sub",
                "subtitle_preset": {"font_size": "invalid_int"},
            },
        )
    assert exc_info.value.status == 422


def test_server_rejects_null_origin_and_malformed_headers_and_limit(isolated_app_env):
    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        # Origin: null must be rejected with 403 on mutations
        st_null, _, _ = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**tok_hdr, "Origin": "null", "Content-Type": "application/json"},
            data=b"{}",
        )
        assert st_null == 403

        # Malformed limit query param must return 400 (not 500)
        st_lim, _, _ = _http(
            f"{srv.base_url}/api/jobs/job_missing/logs?limit=abc",
            headers=tok_hdr,
        )
        assert st_lim == 400

        # Malformed Content-Length must return 400 (not 500)
        req = urllib.request.Request(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**tok_hdr, "Content-Type": "application/json", "Content-Length": "abc"},
            data=b"{}",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        srv.stop()
        runner.shutdown()


def test_capture_frame_cache_hit_and_invalidation(isolated_app_env, monkeypatch, tmp_path):
    from src.gui import frames as frames_mod

    frames_mod.clear_frame_cache()
    try:
        video_file = tmp_path / "source.mp4"
        video_file.write_bytes(b"fake-video")

        monkeypatch.setattr(frames_mod, "discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
        stream_calls = []
        ffmpeg_calls = []

        def _fake_resolve_stream(url, ff):
            stream_calls.append(url)
            return "https://cdn.example/stream.mp4"

        def _fake_ffmpeg(ff, target, ts):
            ffmpeg_calls.append((target, ts))
            return b"\xff\xd8\xff\xe0" + f"{target}@{ts}".encode("utf-8")

        monkeypatch.setattr(frames_mod, "_resolve_stream_url", _fake_resolve_stream)
        monkeypatch.setattr(frames_mod, "_ffmpeg_capture_jpeg", _fake_ffmpeg)

        # Stream URL capture + face detection at same timestamp -> single yt-dlp + single FFmpeg
        b1 = frames_mod.capture_frame_jpeg("https://youtube.com/watch?v=cachetest", timestamp=5.001)
        b2 = frames_mod.capture_frame_jpeg("https://youtube.com/watch?v=cachetest", timestamp=5.004)
        assert b1 == b2
        assert len(stream_calls) == 1
        assert len(ffmpeg_calls) == 1

        # Clip raw frame cache hit + invalidation on invalidate_clip_poster
        _seed_job_and_clip(isolated_app_env, job_id="job_fcache", clip_id="job_fcache_c1")
        with get_session() as session:
            clip = session.get(Clip, "job_fcache_c1")
            job = session.get(Job, "job_fcache")
            c1 = frames_mod.capture_clip_raw_frame_jpeg(clip, job, timestamp_rel=1.25)
            c2 = frames_mod.capture_clip_raw_frame_jpeg(clip, job, timestamp_rel=1.254)
            assert c1 == c2
            assert len(ffmpeg_calls) == 2

            frames_mod.invalidate_clip_poster("job_fcache_c1")
            frames_mod.capture_clip_raw_frame_jpeg(clip, job, timestamp_rel=1.25)
            assert len(ffmpeg_calls) == 3
    finally:
        frames_mod.clear_frame_cache()


def test_collect_health_caches_whisper_cuda_ready(isolated_app_env, monkeypatch):
    from src.gui import api as api_mod

    api_mod._HEALTH_CACHE["data"] = None
    cuda_probes = []

    def _fake_cuda():
        cuda_probes.append(1)
        return True

    monkeypatch.setattr(api_mod, "is_cuda_whisper_ready", _fake_cuda)
    monkeypatch.setattr(api_mod, "discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(api_mod, "_probe_binary_version", lambda *_a, **_kw: "ffmpeg 7.0")
    monkeypatch.setattr(api_mod, "discover_js_runtime", lambda: ("node", "node.exe"))
    monkeypatch.setattr(api_mod, "_check_webview2", lambda: (True, "120.0"))
    monkeypatch.setattr(
        api_mod,
        "discover_hw_encoders",
        lambda *_a, **_kw: {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False},
    )

    runner = JobRunner(EventBus())
    h1 = api_mod.collect_health(runner, refresh=False)
    h2 = api_mod.collect_health(runner, refresh=False)
    assert h1["whisper_cuda_ready"] is True
    assert h2["whisper_cuda_ready"] is True
    assert len(cuda_probes) == 1

    h3 = api_mod.collect_health(runner, refresh=True)
    assert h3["whisper_cuda_ready"] is True
    assert len(cuda_probes) == 2
