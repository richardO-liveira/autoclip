"""Regression tests for Grupo 1 Audit fixes (GUI backend: C1, C3, A13, A14, M8, M9, M10, M11)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

from src.core.config import get_paths
from src.core.database import get_session, init_db
from src.core.models import (
    Clip,
    ClipStatus,
    Job,
    JobStatus,
    PlatformType,
    StorageItem,
)
from src.gui import app as gui_app
from src.gui import frames, settings_store
from src.gui.api import _HEALTH_CACHE, APIRouter
from src.gui.job_runner import EventBus, JobRunner, _kill_process_tree
from src.gui.server import LocalGUIServer
from src.gui.worker import run_worker


def _http(url: str, *, method: str = "GET", headers: dict | None = None):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


# --- C1: Resuming job whose renders already exist on disk does NOT crash with COMPLETED->DOWNLOADING_AUDIO loop ---

def test_c1_resume_completed_renders_caps_to_rendering_and_finishes(isolated_app_env, monkeypatch):
    job_id = "job_g1_c1_loop"
    paths = get_paths()
    job_dir = paths.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    rendered_file = paths.output_dir / f"{job_id}_c1.mp4"
    rendered_file.parent.mkdir(parents=True, exist_ok=True)
    rendered_file.write_bytes(b"rendered-mp4-bytes" * 100)
    (job_dir / "audio.m4a").write_bytes(b"a" * 2048)

    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=c1loop",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.FAILED,
            )
        )
        session.commit()

    monkeypatch.setattr("src.gui.job_runner.determine_resume_state", lambda *a, **kw: JobStatus.COMPLETED)
    runner = JobRunner(EventBus())
    with runner._lock:
        runner._active_job_id = "busy_other"  # force queued path without spawning background subprocess
    resumed = runner.resume_job(job_id)
    assert resumed.status == JobStatus.QUEUED
    assert runner._read_job_meta(job_id).get("pending_resume_stage") == JobStatus.RENDERING.value

    # Also simulate legacy gui_meta with pending_resume_stage='COMPLETED': worker caps it to RENDERING
    meta_file = job_dir / "gui_meta.json"
    meta_file.write_text(json.dumps({"pending_resume_stage": "COMPLETED"}), encoding="utf-8")
    monkeypatch.setattr("src.gui.worker.determine_resume_state", lambda *a, **kw: JobStatus.COMPLETED)

    observed_statuses = []

    class _FakePipeline:
        def __init__(self, job, session, **_kw):
            observed_statuses.append(job.status)
            self.job = job
            self.session = session

        def run(self, max_clips=3):
            self.job.status = JobStatus.COMPLETED
            self.session.add(self.job)
            self.session.commit()
            return [rendered_file]

    monkeypatch.setattr("src.gui.worker.AutoClipPipeline", _FakePipeline)
    rc = run_worker(job_id, max_clips=1)
    assert rc == 0
    assert observed_statuses == [JobStatus.RENDERING]


# --- C3: Clearing data_dir back to "" switches SQLite engine cleanly ---

def test_c3_clearing_custom_data_dir_back_to_default_resets_engine(isolated_app_env, tmp_path):
    custom_dir = tmp_path / "custom_data"
    assert settings_store.save_settings(settings_store.AppSettings(data_dir=str(custom_dir)))
    assert get_paths().db_path == custom_dir / "autoclip.db"

    with get_session() as s:
        s.add(Job(id="job_in_custom", source_url="https://youtu.be/custom", platform=PlatformType.YOUTUBE))
        s.commit()

    # Clear data_dir back to ""
    settings_store.save_settings(settings_store.AppSettings(data_dir=""))
    default_db = isolated_app_env["app_dir"] / "autoclip.db"
    assert get_paths().db_path == default_db

    # Engine must now query default DB, NOT custom_dir/autoclip.db
    with get_session() as s2:
        assert s2.get(Job, "job_in_custom") is None
        s2.add(Job(id="job_in_default", source_url="https://youtu.be/def", platform=PlatformType.YOUTUBE))
        s2.commit()
    with get_session() as s3:
        assert s3.get(Job, "job_in_default") is not None


# --- A13: _run_self_test does NOT call runner.start() or fail/dequeue live jobs ---

def test_a13_self_test_preserves_live_active_and_queued_jobs(isolated_app_env, monkeypatch):
    with get_session() as s:
        s.add(Job(id="job_live_run", source_url="https://youtu.be/r", platform=PlatformType.YOUTUBE, status=JobStatus.RENDERING))
        s.add(Job(id="job_live_q", source_url="https://youtu.be/q", platform=PlatformType.YOUTUBE, status=JobStatus.QUEUED))
        s.commit()

    monkeypatch.setattr("src.analyzers.face_tracker.UltraFaceDetector.get_default", classmethod(lambda cls: type("_D", (), {"available": True})()))
    monkeypatch.setattr("src.analyzers.face_embedder.FaceEmbedder.get_default", classmethod(lambda cls: type("_E", (), {"onnx_available": True})()))
    monkeypatch.setattr("src.gui.api.discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr("src.gui.api.discover_hw_encoders", lambda *a, **kw: {"recommended": "libx264", "available": ["libx264"]})

    rc = gui_app._run_self_test()
    assert rc == 0

    with get_session() as s:
        assert s.get(Job, "job_live_run").status == JobStatus.RENDERING
        assert s.get(Job, "job_live_q").status == JobStatus.QUEUED


# --- A14: poster lock + killpg PGID guard ---

def test_a14_poster_invalidation_acquires_lock_and_kill_process_tree_checks_pgid(isolated_app_env, monkeypatch):
    used_lock = []
    orig_get_lock = frames._get_poster_lock

    def _spy_lock(cid):
        used_lock.append(cid)
        return orig_get_lock(cid)

    monkeypatch.setattr(frames, "_get_poster_lock", _spy_lock)
    frames.invalidate_clip_poster("clip_lock_test")
    assert used_lock == ["clip_lock_test"]

    # POSIX PGID safety guard test (simulated under linux branch)
    killpg_calls = []
    killed = {"flag": False}

    class _Proc:
        pid = 4242

        def poll(self):
            return None if not killed["flag"] else -9

        def kill(self):
            killed["flag"] = True

    monkeypatch.setattr("src.gui.job_runner.sys.platform", "linux")
    monkeypatch.setattr("src.gui.job_runner.os.getpgid", lambda pid: 777, raising=False)
    monkeypatch.setattr("src.gui.job_runner.os.getpgrp", lambda: 777, raising=False)
    monkeypatch.setattr("src.gui.job_runner.os.killpg", lambda pgid, sig: killpg_calls.append(pgid), raising=False)

    _kill_process_tree(_Proc())
    assert killpg_calls == []
    assert killed["flag"] is True


# --- M8: WinError 32 guard in resume_job + approved/ cleanup + get_logs retains disk history ---

def test_m8_resume_job_locked_render_aborts_before_deleting_upstream_and_preserves_disk_logs(
    isolated_app_env, monkeypatch
):
    job_id = "job_g1_m8"
    paths = get_paths()
    job_dir = paths.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    audio_file = job_dir / "audio.m4a"
    audio_file.write_bytes(b"audio-bytes")
    approved_dir = paths.output_dir / "approved"
    approved_dir.mkdir(parents=True, exist_ok=True)
    approved_mp4 = approved_dir / f"{job_id}_c1.mp4"
    approved_mp4.write_bytes(b"mp4-bytes")

    # Pre-existing disk logs from previous run before restart
    (job_dir / "gui.log").write_text(
        json.dumps({"ts": "2026-01-01T00:00:00Z", "level": "info", "message": "historical line"}) + "\n",
        encoding="utf-8",
    )

    with get_session() as s:
        s.add(
            Job(
                id=job_id,
                source_url="https://youtu.be/m8",
                platform=PlatformType.YOUTUBE,
                status=JobStatus.FAILED,
            )
        )
        s.add(
            Clip(
                id=f"{job_id}_c1",
                job_id=job_id,
                start_time=0.0,
                end_time=10.0,
                virality_score=80.0,
                rendered_path=str(approved_mp4),
                status=ClipStatus.APPROVED,
            )
        )
        s.commit()

    runner = JobRunner(EventBus())

    orig_unlink = Path.unlink

    def _fail_locked_mp4(self, missing_ok=False):
        if self == approved_mp4:
            raise PermissionError(32, "locked by player")
        return orig_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", _fail_locked_mp4)
        with pytest.raises(RuntimeError, match="uso por outro programa"):
            runner.resume_job(job_id, from_stage="DOWNLOADING_AUDIO")

    # Upstream audio.m4a must NOT have been wiped when render unlink failed
    assert audio_file.is_file()

    # After unlocking, resume removes approved/ MP4 and preserves historical disk logs in memory!
    with runner._lock:
        runner._active_job_id = "busy"
    runner.resume_job(job_id, from_stage="DOWNLOADING_AUDIO")
    assert not approved_mp4.exists()
    logs = runner.get_logs(job_id)
    assert any("historical line" in entry.get("message", "") for entry in logs)
    assert any("Retomando job" in entry.get("message", "") for entry in logs)


# --- M9: Trimmed segment with zero raw_offset probes duration safely ---

def test_m9_resolve_clip_source_media_infers_offset_only_for_short_trimmed_segments(
    isolated_app_env, monkeypatch
):
    paths = get_paths()
    seg_dir = paths.jobs_dir / "job_m9" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw_file = seg_dir / "c1_raw.mp4"
    raw_file.write_bytes(b"fake-trimmed-mp4")

    job = Job(id="job_m9", source_url="https://youtu.be/m9", platform=PlatformType.YOUTUBE)
    clip = Clip(
        id="job_m9_c1",
        job_id="job_m9",
        start_time=120.0,
        end_time=150.0,
        virality_score=85.0,
        raw_segment_path=str(raw_file),
        raw_offset=0.0,
        status=ClipStatus.RENDERED,
    )

    # Trimmed 34s video with start_time=120.0 -> infers 118.0
    monkeypatch.setattr(frames, "_probe_media_duration_seconds", lambda _p: 34.0)
    resolved_short = frames.resolve_clip_source_media(clip, job)
    assert resolved_short == (raw_file.resolve(), 118.0)

    # Full-length video (>= start_time) or unprobeable stub -> keeps 0.0
    monkeypatch.setattr(frames, "_probe_media_duration_seconds", lambda _p: 300.0)
    assert frames.resolve_clip_source_media(clip, job) == (raw_file.resolve(), 0.0)
    monkeypatch.setattr(frames, "_probe_media_duration_seconds", lambda _p: None)
    assert frames.resolve_clip_source_media(clip, job) == (raw_file.resolve(), 0.0)


# --- M10: _serve_sse pre-header error returns clean 500 JSON; invalid static path returns 404 ---

def test_m10_server_static_invalid_path_and_sse_pre_header_error(isolated_app_env, monkeypatch):
    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        status_bad, _, _ = _http(f"{srv.base_url}/%00")
        assert status_bad == 404

        monkeypatch.setattr(srv.router, "list_jobs", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db down")))
        status_sse, hdrs_sse, body_sse = _http(
            f"{srv.base_url}/events",
            headers={"X-AutoClip-Token": srv.auth_token},
        )
        assert status_sse == 500
        assert "application/json" in hdrs_sse.get("Content-Type", "")
        assert "db down" in json.loads(body_sse.decode("utf-8"))["error"]
    finally:
        srv.stop()


# --- M11: AppSettings validates device/compute/encoder, busy-check includes _resuming_ids, finally invalidates health ---

def test_m11_settings_validation_busy_check_and_keyring_error_health_invalidation(
    isolated_app_env, tmp_path, monkeypatch
):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        settings_store.AppSettings(whisper_device="tpu")
    with pytest.raises(ValidationError):
        settings_store.AppSettings(whisper_compute_type="int4")
    with pytest.raises(ValidationError):
        settings_store.AppSettings(render_encoder="vp9_magic")

    runner = JobRunner(EventBus())
    with runner._lock:
        runner._resuming_ids.add("job_resuming")
    assert runner.has_pending_or_active_jobs() is True
    with runner._lock:
        runner._resuming_ids.clear()

    router = APIRouter(runner)
    with _HEALTH_CACHE_LOCK_HELPER():
        pass
    _HEALTH_CACHE["data"] = {"stale": True}
    monkeypatch.setattr("src.gui.api.set_gemini_api_key", lambda _k: (_ for _ in ()).throw(RuntimeError("vault locked")))

    new_dir = tmp_path / "m11_data"
    with pytest.raises(Exception) as exc_info:
        router.update_settings_payload({"data_dir": str(new_dir), "gemini_api_key": "AIza_test_key_1234567890"})
    assert getattr(exc_info.value, "status", None) == 503
    assert _HEALTH_CACHE["data"] is None


class _HEALTH_CACHE_LOCK_HELPER:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_g3_completed_job_survives_nonzero_worker_exit(isolated_app_env, tmp_path, monkeypatch):
    job_id = "job_g3_rc_nonzero"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=done",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.QUEUED,
            )
        )
        session.commit()

    script = tmp_path / "teardown_fail_worker.py"
    script.write_text(
        """
import sys
from src.core.database import get_session
from src.core.models import Job, JobStatus
job_id = sys.argv[1]
with get_session() as s:
    j = s.get(Job, job_id)
    j.status = JobStatus.COMPLETED
    s.add(j)
    s.commit()
sys.exit(1)
""",
        encoding="utf-8",
    )
    runner = JobRunner(EventBus())
    monkeypatch.setattr(runner, "_build_worker_command", lambda jid, mc: [sys.executable, str(script), jid])
    runner._execute_worker(job_id, 1)

    with get_session() as session:
        j = session.get(Job, job_id)
        assert j is not None
        assert j.status == JobStatus.COMPLETED


def test_g3_load_settings_retries_transient_permission_error(isolated_app_env, monkeypatch):
    saved = settings_store.save_settings(settings_store.AppSettings(whisper_model="medium"))
    assert saved.whisper_model == "medium"
    settings_path = settings_store._settings_file_path()
    real_read_text = Path.read_text
    attempts = {"n": 0}

    def _flaky_read_text(self, *args, **kwargs):
        if self == settings_path and attempts["n"] < 2:
            attempts["n"] += 1
            raise PermissionError(32, "sharing violation")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _flaky_read_text)
    loaded = settings_store.load_settings()
    assert loaded.whisper_model == "medium"
    assert not settings_path.with_suffix(".json.bak").exists()


def test_g3_delete_job_poster_oserror_outside_tx_and_locked_clip_raises_409(
    isolated_app_env, tmp_path, monkeypatch
):
    runner = JobRunner(EventBus())

    # 1) Locked MP4 when delete_clips=True raises RuntimeError BEFORE DB commit
    job_locked = "job_g3_locked_mp4"
    locked_mp4 = isolated_app_env["output_dir"] / f"{job_locked}_c1.mp4"
    locked_mp4.parent.mkdir(parents=True, exist_ok=True)
    locked_mp4.write_bytes(b"locked")
    with get_session() as session:
        session.add(Job(id=job_locked, source_url="https://youtu.be/lk", status=JobStatus.COMPLETED))
        session.add(
            Clip(
                id=f"{job_locked}_c1",
                job_id=job_locked,
                start_time=0.0,
                end_time=5.0,
                virality_score=80.0,
                rendered_path=str(locked_mp4),
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    real_unlink = Path.unlink

    def _locked_unlink(self, *args, **kwargs):
        if self == locked_mp4:
            raise PermissionError("in use")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _locked_unlink)
    with pytest.raises(RuntimeError, match="outro programa"):
        runner.delete_job(job_locked, delete_clips=True)
    with get_session() as session:
        assert session.get(Job, job_locked) is not None
        assert session.get(Clip, f"{job_locked}_c1") is not None

    monkeypatch.setattr(Path, "unlink", real_unlink)

    # 2) Poster OSError happens outside SQLite tx and never prevents DB deletion
    job_poster = "job_g3_poster_err"
    with get_session() as session:
        session.add(Job(id=job_poster, source_url="https://youtu.be/pe", status=JobStatus.COMPLETED))
        session.add(
            Clip(
                id=f"{job_poster}_c1",
                job_id=job_poster,
                start_time=0.0,
                end_time=5.0,
                virality_score=80.0,
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()
    monkeypatch.setattr(
        "src.gui.job_runner.invalidate_clip_poster",
        lambda _cid: (_ for _ in ()).throw(OSError("poster locked")),
    )
    runner.delete_job(job_poster, delete_clips=False)
    with get_session() as session:
        assert session.get(Job, job_poster) is None


def test_g3_gui_log_trim_utf8_and_cancel_during_resume(isolated_app_env, monkeypatch):
    import threading
    import src.gui.job_runner as jr_mod

    runner = JobRunner(EventBus())
    job_id = "job_g3_log"
    log_path = runner._job_log_path(job_id)

    # Write UTF-8 multi-byte chars with no newline so trim cuts mid-sequence and uses replace
    monkeypatch.setattr(jr_mod, "MAX_LOG_FILE_BYTES", 100)
    monkeypatch.setattr(jr_mod, "LOG_FILE_TRIM_KEEP_BYTES", 50)
    payload_bytes = ("é" * 80).encode("utf-8")
    log_path.write_bytes(payload_bytes)
    runner._trim_log_file_if_needed(log_path, len(payload_bytes))
    entries = runner._read_disk_logs(job_id)
    assert len(entries) == 1
    assert isinstance(entries[0]["message"], str)

    # cancel_job while job is in _resuming_ids aborts enqueue cleanly
    resume_job_id = "job_g3_cancel_resume"
    with get_session() as session:
        session.add(Job(id=resume_job_id, source_url="https://youtu.be/cr", status=JobStatus.FAILED))
        session.commit()

    entered = threading.Event()
    release = threading.Event()

    def _blocking_determine(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return JobStatus.LLM_SCORING

    monkeypatch.setattr("src.gui.job_runner.determine_resume_state", _blocking_determine)
    res_holder = []
    t = threading.Thread(target=lambda: res_holder.append(runner.resume_job(resume_job_id)))
    t.start()
    assert entered.wait(timeout=3.0)
    assert runner.cancel_job(resume_job_id) is True
    release.set()
    t.join(timeout=5.0)

    assert len(res_holder) == 1
    assert res_holder[0].status == JobStatus.FAILED
    with runner._lock:
        assert resume_job_id not in runner._queued_ids

    # EventBus.publish after shutdown does not push events
    bus = EventBus()
    q = bus.subscribe()
    bus.shutdown()
    assert q.get_nowait() is None
    bus.publish("job_created", {"id": "ignored"})
    assert q.empty()
