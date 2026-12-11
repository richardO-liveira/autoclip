"""Regression tests for Wave 3A (job_runner, worker, app)."""

from contextlib import contextmanager
import io
import json
from pathlib import Path
import pytest

from src.core.config import get_paths
from src.core.database import get_session, init_db, reset_engine
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui import app as gui_app
from src.gui.job_runner import EventBus, JobRunner


def _setup_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(tmp_path / "output"))
    reset_engine()
    init_db()


def test_browser_mode_respects_single_instance_lock(monkeypatch, capsys) -> None:
    @contextmanager
    def _fake_lock():
        yield False

    monkeypatch.setattr(gui_app, "_single_instance_lock", _fake_lock)
    rc = gui_app._run_browser_mode(port=0, open_browser=False, print_url=False)
    captured = capsys.readouterr()
    assert rc == 1
    assert "já está aberto" in captured.err


def test_late_cancel_does_not_overwrite_completed_job(monkeypatch, tmp_path: Path) -> None:
    _setup_env(monkeypatch, tmp_path)
    job_id = "job_late_cancel"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://example.com/v",
                platform=PlatformType.YOUTUBE,
                status=JobStatus.RENDERING,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())

    class _FakeProc:
        pid = 12345
        stdout = io.StringIO("")

        def wait(self) -> int:
            with get_session() as session:
                j = session.get(Job, job_id)
                j.status = JobStatus.COMPLETED
                session.add(j)
                session.commit()
            runner.cancel_job(job_id)
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _FakeProc())

    with runner._lock:
        runner._active_job_id = job_id
    runner._execute_worker(job_id, max_clips=3)

    with get_session() as session:
        j = session.get(Job, job_id)
        assert j is not None
        assert j.status == JobStatus.COMPLETED


def test_rerender_and_resume_mutual_exclusion(monkeypatch, tmp_path: Path) -> None:
    _setup_env(monkeypatch, tmp_path)
    job_id = "job_mutex"
    clip_id = "clip_mutex"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://example.com/v",
                platform=PlatformType.YOUTUBE,
                status=JobStatus.FAILED,
            )
        )
        session.add(
            Clip(
                id=clip_id,
                job_id=job_id,
                start_time=0.0,
                end_time=10.0,
                virality_score=80.0,
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())

    with runner._lock:
        runner._queued_ids.add(job_id)
    with pytest.raises(RuntimeError, match="fila"):
        runner.rerender_clip(clip_id, {}, lambda c, j: {})
    with runner._lock:
        runner._queued_ids.discard(job_id)

    with runner._rerender_lock:
        runner._rerendering_jobs[clip_id] = job_id
    with pytest.raises(RuntimeError, match="re-renderização"):
        runner.resume_job(job_id)


def test_enqueue_and_cancel_update_progress_and_clips_count(monkeypatch, tmp_path: Path) -> None:
    _setup_env(monkeypatch, tmp_path)
    runner = JobRunner(EventBus())
    sub = runner.bus.subscribe()
    try:
        job = runner.enqueue_job("https://example.com/v", preset_id="default", max_clips=2)
        ev_created = None
        for _ in range(5):
            ev = sub.get(timeout=1.0)
            if ev["event"] == "job_created":
                ev_created = ev
                break
        assert ev_created is not None
        assert ev_created["data"]["progress_message"] == "Na fila de processamento..."

        with get_session() as session:
            session.add(
                Clip(
                    id="clip_q1",
                    job_id=job.id,
                    start_time=0.0,
                    end_time=10.0,
                    virality_score=90.0,
                    status=ClipStatus.RENDERED,
                )
            )
            session.commit()

        assert runner.cancel_job(job.id) is True
        # Drain until job_updated from cancel
        updated = None
        for _ in range(5):
            ev = sub.get(timeout=1.0)
            if ev["event"] == "job_updated" and ev["data"]["status"] == "FAILED":
                updated = ev["data"]
                break
        assert updated is not None
        assert updated["clips_count"] == 1
        assert "Cancelado" in updated["progress_message"]
    finally:
        runner.bus.unsubscribe(sub)


def test_resume_does_not_mark_completed_before_worker(monkeypatch, tmp_path: Path) -> None:
    _setup_env(monkeypatch, tmp_path)
    job_id = "job_resume_comp"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://example.com/v",
                platform=PlatformType.YOUTUBE,
                status=JobStatus.FAILED,
            )
        )
        session.commit()

    monkeypatch.setattr("src.gui.job_runner.determine_resume_state", lambda *a, **kw: JobStatus.COMPLETED)
    runner = JobRunner(EventBus())
    resumed = runner.resume_job(job_id)
    assert resumed.status == JobStatus.QUEUED
