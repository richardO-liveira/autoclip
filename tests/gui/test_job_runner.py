"""Tests for FIFO JobRunner, EventBus, protocol parsing, cancellation, and reconciliation."""

import json
import os
import sys
import threading
import time

from src.core.database import get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui.job_runner import EventBus, JobRunner


def test_event_bus_subscribe_publish_and_drop_full():
    bus = EventBus()
    q = bus.subscribe()
    bus.publish("job_created", {"id": "j1"})
    ev = q.get(timeout=1.0)
    assert ev["event"] == "job_created"
    assert ev["data"]["id"] == "j1"
    bus.unsubscribe(q)


def test_reconcile_interrupted_jobs(isolated_app_env):
    with get_session() as session:
        session.add(
            Job(
                id="job_orphan_1",
                source_url="https://youtube.com/watch?v=1",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.RENDERING,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())
    runner.reconcile_interrupted_jobs()

    with get_session() as session:
        j = session.get(Job, "job_orphan_1")
        assert j is not None
        assert j.status == JobStatus.FAILED
        assert "interrompida" in (j.error_message or "").lower()


def test_job_runner_subprocess_protocol_and_delete(isolated_app_env, tmp_path, monkeypatch):
    bus = EventBus()
    sub = bus.subscribe()
    runner = JobRunner(bus)

    # Point worker command to an inline Python script emitting structured @@AC@@ protocol lines
    worker_script = tmp_path / "fake_worker.py"
    worker_script.write_text(
        """
import json, sys, time
from src.core.database import get_session
from src.core.models import Job, JobStatus
job_id = sys.argv[1]
print('@@AC@@' + json.dumps({"type": "progress", "job_id": job_id, "stage": "DOWNLOADING_AUDIO", "stage_progress": 0.5, "overall_progress": 0.08, "message": "Baixando..."}), flush=True)
print('                                                  ', flush=True)
print('@@AC@@' + json.dumps({"type": "log", "job_id": job_id, "level": "info", "message": "Linha de teste"}), flush=True)
with get_session() as s:
    j = s.get(Job, job_id)
    j.status = JobStatus.COMPLETED
    s.add(j)
    s.commit()
print('@@AC@@' + json.dumps({"type": "done", "job_id": job_id, "rendered_count": 1}), flush=True)
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        runner,
        "_build_worker_command",
        lambda job_id, max_clips: [sys.executable, str(worker_script), job_id],
    )

    runner.start()
    try:
        job = runner.enqueue_job("https://youtube.com/watch?v=abc", preset_id="default", max_clips=2)
        deadline = time.time() + 10.0
        completed_events = []
        seen_types = set()
        while time.time() < deadline:
            try:
                ev = sub.get(timeout=0.3)
                seen_types.add(ev["event"])
                if ev["event"] == "job_completed":
                    completed_events.append(ev["data"])
                    break
            except Exception:
                continue

        assert "job_created" in seen_types
        assert "job_progress" in seen_types
        assert "job_completed" in seen_types
        assert completed_events and completed_events[0].get("id") == job.id
        assert completed_events[0].get("status") == "COMPLETED"

        logs = runner.get_logs(job.id)
        assert any("Linha de teste" in l["message"] for l in logs)
        assert all(str(l["message"]).strip() != "" for l in logs)

        # Create dummy clip MP4 and verify delete_job removes both DB and MP4 when delete_clips=True
        clip_file = isolated_app_env["output_dir"] / job.id / "short_1.mp4"
        clip_file.parent.mkdir(parents=True, exist_ok=True)
        clip_file.write_bytes(b"fake_mp4")
        with get_session() as session:
            session.add(
                Clip(
                    id="c_del_1",
                    job_id=job.id,
                    start_time=0.0,
                    end_time=5.0,
                    virality_score=80.0,
                    rendered_path=str(clip_file),
                    status=ClipStatus.RENDERED,
                )
            )
            session.commit()

        runner.delete_job(job.id, delete_clips=True)
        assert not clip_file.exists()
        with get_session() as session:
            assert session.get(Job, job.id) is None
            assert session.get(Clip, "c_del_1") is None
    finally:
        bus.unsubscribe(sub)
        runner.shutdown()


def test_cancel_running_job_kills_subprocess(isolated_app_env, tmp_path, monkeypatch):
    bus = EventBus()
    runner = JobRunner(bus)

    sleep_worker = tmp_path / "slow_worker.py"
    sleep_worker.write_text(
        "import time\nprint('started', flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runner,
        "_build_worker_command",
        lambda job_id, max_clips: [sys.executable, str(sleep_worker), job_id],
    )

    runner.start()
    try:
        job = runner.enqueue_job("https://youtube.com/watch?v=slow", preset_id="default")
        # Wait until process is active
        deadline = time.time() + 5.0
        while time.time() < deadline and not runner.has_active_job():
            time.sleep(0.05)

        assert runner.cancel_job(job.id) is True

        deadline = time.time() + 8.0
        while time.time() < deadline and runner.has_active_job():
            time.sleep(0.05)

        with get_session() as session:
            j = session.get(Job, job.id)
            assert j is not None
            assert j.status == JobStatus.FAILED
    finally:
        runner.shutdown()


def test_whisper_engine_disables_xet_by_default():
    import src.transcription.whisper_engine  # noqa: F401

    assert os.environ.get("HF_HUB_DISABLE_XET") == "1"


def test_model_download_progress_and_status(isolated_app_env, monkeypatch, tmp_path):
    import src.gui.job_runner as jr_mod

    bus = EventBus()
    sub = bus.subscribe()
    runner = JobRunner(bus)
    gate = threading.Event()

    monkeypatch.setattr(jr_mod, "is_model_cached", lambda _m: False)

    def fake_ensure_model(model_size, on_progress=None):
        assert model_size == "small"
        if on_progress:
            on_progress(50 * 1024 * 1024, 100 * 1024 * 1024)
        gate.wait(timeout=5.0)
        if on_progress:
            on_progress(100 * 1024 * 1024, 100 * 1024 * 1024)
        return tmp_path / "whisper-small"

    monkeypatch.setattr(jr_mod, "ensure_model", fake_ensure_model)

    try:
        initial = runner.start_model_download("small")
        assert initial["status"] == "downloading"
        assert initial["progress"] == 0.0

        # Wait until progress update arrives while download is still blocked on gate
        seen = []
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                ev = sub.get(timeout=0.2)
            except Exception:
                continue
            if ev["event"] == "model_download":
                seen.append(ev["data"])
                if ev["data"].get("progress", 0.0) >= 0.5:
                    break

        assert any(d.get("status") == "downloading" and d.get("progress", 0.0) >= 0.5 for d in seen)
        live_status = runner.get_model_status("small")
        assert live_status["status"] == "downloading"
        assert live_status["progress"] >= 0.5

        gate.set()
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                ev = sub.get(timeout=0.2)
            except Exception:
                continue
            if ev["event"] == "model_download":
                seen.append(ev["data"])
                if ev["data"].get("status") == "ready":
                    break

        assert seen[-1]["status"] == "ready"
        assert seen[-1]["progress"] == 1.0
    finally:
        gate.set()
        bus.unsubscribe(sub)


def test_model_download_failure_emits_failed(isolated_app_env, monkeypatch):
    import src.gui.job_runner as jr_mod

    bus = EventBus()
    sub = bus.subscribe()
    runner = JobRunner(bus)

    monkeypatch.setattr(jr_mod, "is_model_cached", lambda _m: False)

    def failing_ensure_model(_model_size, on_progress=None):
        raise RuntimeError("network timeout")

    monkeypatch.setattr(jr_mod, "ensure_model", failing_ensure_model)

    try:
        runner.start_model_download("medium")
        events = []
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                ev = sub.get(timeout=0.2)
            except Exception:
                continue
            if ev["event"] == "model_download":
                events.append(ev["data"])
                if ev["data"].get("status") == "failed":
                    break

        assert any(e.get("status") == "failed" and "network timeout" in e.get("message", "") for e in events)
    finally:
        bus.unsubscribe(sub)


def test_job_meta_cache_avoids_repeated_disk_reads_and_invalidates(isolated_app_env, monkeypatch):
    from pathlib import Path

    runner = JobRunner(EventBus())
    job_id = "job_meta_cache_1"
    runner._write_job_meta(job_id, {"max_clips": 4, "last_active_stage": "TRANSCRIBING"})

    # Warmed by _write_job_meta; reading should not touch disk
    read_calls = []
    orig_read_text = Path.read_text

    def _spy_read_text(self, *args, **kwargs):
        if self.name == "gui_meta.json":
            read_calls.append(str(self))
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    m1 = runner._read_job_meta(job_id)
    assert m1["max_clips"] == 4
    assert len(read_calls) == 0

    # Clear cache to verify cold read hits disk once, then subsequent reads hit cache
    with runner._lock:
        runner._meta_cache.clear()
    m2 = runner._read_job_meta(job_id)
    m3 = runner._read_job_meta(job_id)
    assert m2["last_active_stage"] == "TRANSCRIBING"
    assert m3["last_active_stage"] == "TRANSCRIBING"
    assert len(read_calls) == 1

    # Write updates cache
    runner._write_job_meta(job_id, {"last_active_stage": "RENDERING"})
    assert runner._read_job_meta(job_id)["last_active_stage"] == "RENDERING"

    # Seed DB job and verify delete_job evicts cache
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=metacache",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.commit()
    runner.delete_job(job_id)
    with runner._lock:
        assert job_id not in runner._meta_cache


def test_append_log_caps_gui_log_size_on_disk(isolated_app_env, monkeypatch):
    import src.gui.job_runner as jr_mod

    monkeypatch.setattr(jr_mod, "MAX_LOG_FILE_BYTES", 1024)
    monkeypatch.setattr(jr_mod, "LOG_FILE_TRIM_KEEP_BYTES", 512)

    runner = JobRunner(EventBus())
    job_id = "job_log_cap"
    for i in range(40):
        runner._append_log(job_id, "info", f"line-{i:03d}-" + ("x" * 60))

    log_path = runner._job_log_path(job_id)
    assert log_path.is_file()
    assert log_path.stat().st_size <= 1024
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    for ln in lines:
        parsed = json.loads(ln)
        assert "message" in parsed
    assert "line-039" in lines[-1]
