"""Phase 4B / 5B tests for stage-aware resume, diagnostics export, bootstrap schema, probe cache, fast blur, and adaptive vision."""

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest
from sqlmodel import Session, select

from src.analyzers import face_tracker
from src.analyzers.face_tracker import FaceBox
from src.analyzers.webcam_detector import annotate_faces_with_webcam_and_identity
from src.core.config import get_paths
from src.core.database import get_readonly_session, get_session
from src.core.models import Job, JobStatus, PlatformType
from src.gui.api import APIRouter
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer
from src.video_engine import renderer as renderer_mod
from src.video_engine.renderer import (
    _probe_media_stream_and_duration,
    build_irl_letterbox_blur_filtergraph,
    build_pip_overlay_filtergraph,
    clear_media_probe_cache,
)


def _http(url: str, *, method: str = "GET", headers: dict | None = None, data: bytes | None = None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _seed_job(job_id: str, status: JobStatus = JobStatus.FAILED) -> None:
    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=phase4btest",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=status,
        )
        session.add(job)
        session.commit()


def test_resume_job_from_stage_cleans_downstream_and_rejects_invalid_stage(isolated_app_env):
    job_id = "job_p4b_resume"
    _seed_job(job_id, status=JobStatus.FAILED)
    paths = get_paths()
    job_dir = paths.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Upstream artifacts (must be preserved for from_stage="LLM_SCORING")
    audio_file = job_dir / "audio.m4a"
    signals_file = job_dir / "signals_normalized.json"
    trans_file = job_dir / "transcription_words.json"
    audio_file.write_bytes(b"audio-bytes")
    signals_file.write_text('{"signals": []}', encoding="utf-8")
    trans_file.write_text('{"words": []}', encoding="utf-8")

    # Downstream artifacts (must be removed)
    llm_file = job_dir / "llm_candidates.json"
    llm_file.write_text("[]", encoding="utf-8")
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "c1_raw.mp4").write_bytes(b"seg")
    ren_dir = job_dir / "rendered"
    ren_dir.mkdir(parents=True, exist_ok=True)
    (ren_dir / "c1.mp4").write_bytes(b"ren")

    runner = JobRunner(EventBus())
    with pytest.raises(ValueError, match="inválido"):
        runner.resume_job(job_id, from_stage="NOT_A_STAGE")

    # Also verify HTTP 400 on /api/jobs/{id}/resume with invalid from_stage
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {
            "X-AutoClip-Token": srv.auth_token,
            "Content-Type": "application/json",
        }
        status, _hdrs, body = _http(
            f"{srv.base_url}/api/jobs/{job_id}/resume",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({"from_stage": "INVALID_STAGE"}).encode("utf-8"),
        )
        assert status == 400
        assert "inválido" in json.loads(body.decode("utf-8"))["error"]
    finally:
        srv.stop()

    resumed = runner.resume_job(job_id, from_stage="LLM_SCORING")
    assert resumed.status == JobStatus.QUEUED
    assert runner._read_job_meta(job_id).get("pending_resume_stage") == "LLM_SCORING"
    assert audio_file.is_file()
    assert signals_file.is_file()
    assert trans_file.is_file()
    assert not llm_file.exists()
    assert not seg_dir.exists()
    assert not ren_dir.exists()


def test_last_active_stage_persisted_on_worker_failure_and_exposed_in_api(isolated_app_env, monkeypatch):
    job_id = "job_p4b_stage"
    _seed_job(job_id, status=JobStatus.QUEUED)

    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    progress_line = (
        '@@AC@@{"type": "progress", "job_id": "job_p4b_stage", "stage": "TRANSCRIBING", '
        '"stage_progress": 0.42, "overall_progress": 0.376, "message": "Transcrevendo..."}\n'
    )

    class _FakeFailedProc:
        pid = 54321

        def __init__(self):
            self.stdout = io.StringIO(progress_line)

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *_a, **_kw: _FakeFailedProc())

    runner._execute_worker(job_id, max_clips=3)

    meta = runner._read_job_meta(job_id)
    assert meta.get("last_active_stage") == "TRANSCRIBING"
    assert pytest.approx(float(meta.get("last_stage_progress", 0.0)), abs=1e-4) == 0.42

    jobs = router.list_jobs()
    match = next(j for j in jobs if j["id"] == job_id)
    assert match["last_active_stage"] == "TRANSCRIBING"
    assert pytest.approx(float(match["last_stage_progress"]), abs=1e-4) == 0.42

    detail = router.get_job_detail(job_id)
    assert detail["last_active_stage"] == "TRANSCRIBING"
    assert pytest.approx(float(detail["last_stage_progress"]), abs=1e-4) == 0.42


def test_diagnostics_export_returns_masked_zip_and_bootstrap_includes_schema_defaults(isolated_app_env):
    job_id = "job_p4b_diag"
    _seed_job(job_id, status=JobStatus.FAILED)
    paths = get_paths()
    job_dir = paths.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    fake_google_key = "AIzaSyDummySecretKeyValue12345678901234567"
    (job_dir / "gui.log").write_text(
        f"[info] Attempting request with key {fake_google_key} and Bearer tok_abcdefghijklmnop\n",
        encoding="utf-8",
    )

    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        # 1. GET /api/diagnostics/export
        status, headers, raw_zip = _http(
            f"{srv.base_url}/api/diagnostics/export?job_id={job_id}",
            headers=tok_hdr,
        )
        assert status == 200
        ct = headers.get("Content-Type") or headers.get("content-type") or ""
        assert ct.startswith("application/zip")

        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            names = set(zf.namelist())
            assert {"health.json", "settings.json", "jobs.json", f"jobs/{job_id}/gui.log"}.issubset(names)
            log_text = zf.read(f"jobs/{job_id}/gui.log").decode("utf-8")
            assert fake_google_key not in log_text
            assert "[MASKED_API_KEY]" in log_text
            assert "tok_abcdefghijklmnop" not in log_text

        # 2. GET /api/bootstrap
        b_status, _bh, b_raw = _http(f"{srv.base_url}/api/bootstrap", headers=tok_hdr)
        assert b_status == 200
        bootstrap = json.loads(b_raw.decode("utf-8"))
        sd = bootstrap["schema_defaults"]
        assert isinstance(sd["subtitle_preset"], dict)
        assert sd["min_virality_score"] == 75.0
        assert "small" in sd["whisper_models"]
        assert "gemini-4-hydrogen" in sd["gemini_models"]
        assert "gemini-4-carbon" in sd["gemini_models"]
        assert "gemini-4-argon" in sd["gemini_models"]
    finally:
        srv.stop()


def test_probe_media_stream_and_duration_caches_per_file_stat(tmp_path, monkeypatch):
    clear_media_probe_cache()
    try:
        sample = tmp_path / "sample.mp4"
        sample.write_bytes(b"fake-video-bytes")

        monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
        run_mock = MagicMock(
            return_value=SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "streams": [
                            {"codec_type": "video", "width": 1920, "height": 1080, "duration": "12.5"},
                            {"codec_type": "audio"},
                        ],
                        "format": {"duration": "12.5"},
                    }
                ),
            )
        )
        monkeypatch.setattr(renderer_mod.subprocess, "run", run_mock)

        first = _probe_media_stream_and_duration(sample, ffprobe_path="ffprobe")
        second = _probe_media_stream_and_duration(sample, ffprobe_path="ffprobe")

        assert first == (1920, 1080, True, 12.5)
        assert second == (1920, 1080, True, 12.5)
        assert run_mock.call_count == 1
    finally:
        clear_media_probe_cache()


def test_fast_blur_filtergraphs_use_quarter_res_bilinear_boxblur():
    expected_snippet = "scale=360:640:flags=bilinear,gblur=sigma=18,scale=1080:1920:flags=lanczos+accurate_rnd+full_chroma_int"
    irl_fg = build_irl_letterbox_blur_filtergraph()
    pip_fg = build_pip_overlay_filtergraph()
    assert expected_snippet in irl_fg
    assert expected_snippet in pip_fg


def test_adaptive_vision_static_fps_clamp_and_single_face_embedder_skip(tmp_path, monkeypatch):
    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"fake")

    seen_fps: list[float] = []

    def _fake_iter_frames(_path, start_time=0.0, end_time=None, sample_fps=8.0):
        seen_fps.append(float(sample_fps))
        return iter([])

    monkeypatch.setattr(face_tracker, "iter_sampled_video_frames", _fake_iter_frames)
    fake_det = MagicMock()
    fake_det.available = False

    face_tracker.analyze_video_segment_vision(
        dummy_video,
        start_time=0.0,
        end_time=5.0,
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        sample_fps=6.0,
        detector=fake_det,
        tracking_mode="static",
    )
    assert len(seen_fps) == 1
    assert seen_fps[0] <= 2.0

    # MobileFaceNet skip: <= 1 face per frame and reference_embeddings=None
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(3)]
    faces_per_frame = [[FaceBox(x1=0.4, y1=0.2, x2=0.6, y2=0.5, score=0.95)] for _ in range(3)]
    mock_embedder = MagicMock()
    annotate_faces_with_webcam_and_identity(
        frames,
        faces_per_frame,
        reference_embeddings=None,
        embedder=mock_embedder,
    )
    assert mock_embedder.embed_face.call_count == 0


def test_get_readonly_session_queries_without_commit(isolated_app_env, monkeypatch):
    _seed_job("job_p4b_ro_1", status=JobStatus.COMPLETED)

    commit_calls = []
    rollback_calls = []
    orig_commit = Session.commit
    orig_rollback = Session.rollback

    def _spy_commit(self, *args, **kwargs):
        commit_calls.append(self)
        return orig_commit(self, *args, **kwargs)

    def _spy_rollback(self, *args, **kwargs):
        rollback_calls.append(self)
        return orig_rollback(self, *args, **kwargs)

    monkeypatch.setattr(Session, "commit", _spy_commit)
    monkeypatch.setattr(Session, "rollback", _spy_rollback)

    with get_readonly_session() as session:
        jobs = session.exec(select(Job).where(Job.id == "job_p4b_ro_1")).all()
        assert len(jobs) == 1
        assert jobs[0].id == "job_p4b_ro_1"
        assert jobs[0].status == JobStatus.COMPLETED

    assert len(commit_calls) == 0
    assert len(rollback_calls) == 0

    with pytest.raises(RuntimeError, match="readonly failure"):
        with get_readonly_session() as session:
            session.exec(select(Job)).all()
            raise RuntimeError("readonly failure")

    assert len(commit_calls) == 0
    assert len(rollback_calls) == 1


def test_resume_job_when_queue_busy_stays_queued_and_survives_reconcile(isolated_app_env):
    job_id = "job_p4b_busy_resume"
    _seed_job(job_id, status=JobStatus.FAILED)

    runner = JobRunner(EventBus())
    with runner._lock:
        runner._active_job_id = "other_running_job"

    resumed = runner.resume_job(job_id, from_stage="LLM_SCORING")
    assert resumed.status == JobStatus.QUEUED
    assert runner._read_job_meta(job_id).get("pending_resume_stage") == "LLM_SCORING"

    meta_file = get_paths().jobs_dir / job_id / "gui_meta.json"
    assert json.loads(meta_file.read_text(encoding="utf-8")).get("pending_resume_stage") == "LLM_SCORING"

    with runner._lock:
        assert job_id in runner._queued_ids
        runner._active_job_id = None
        runner._queue.clear()
        runner._queued_ids.clear()

    runner.reconcile_interrupted_jobs()

    with get_readonly_session() as session:
        persisted = session.get(Job, job_id)
        assert persisted is not None
        assert persisted.status == JobStatus.QUEUED

    with runner._lock:
        assert job_id in runner._queued_ids
        assert any(jid == job_id for jid, _ in runner._queue)

    # Also verify auto-determined resume target persists pending_resume_stage when queue is busy
    auto_job_id = "job_p4b_busy_auto_resume"
    _seed_job(auto_job_id, status=JobStatus.FAILED)
    auto_job_dir = get_paths().jobs_dir / auto_job_id
    auto_job_dir.mkdir(parents=True, exist_ok=True)
    (auto_job_dir / "audio.m4a").write_bytes(b"audio-bytes")
    (auto_job_dir / "signals_normalized.json").write_text('{"signals": [1]}', encoding="utf-8")

    auto_resumed = runner.resume_job(auto_job_id)
    assert auto_resumed.status == JobStatus.QUEUED
    assert runner._read_job_meta(auto_job_id).get("pending_resume_stage") == JobStatus.TRANSCRIBING.value
