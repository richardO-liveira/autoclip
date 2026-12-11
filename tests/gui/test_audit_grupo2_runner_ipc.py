"""Audit Grupo 2 tests: JobRunner concurrency races and @@AC@@ Worker IPC hardening."""

import io
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from src.core.config import get_paths
from src.core.database import get_readonly_session, get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui import job_runner as job_runner_mod
from src.gui import worker as worker_mod
from src.gui.job_runner import EventBus, JobRunner, _kill_process_tree


def _seed_job(
    job_id: str,
    status: JobStatus = JobStatus.FAILED,
    *,
    source_url: str = "https://youtube.com/watch?v=auditg2",
) -> None:
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url=source_url,
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=status,
            )
        )
        session.commit()


def _seed_clip_with_raw(job_id: str, clip_id: str) -> None:
    paths = get_paths()
    seg_dir = paths.jobs_dir / job_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw_file = seg_dir / f"{clip_id}_raw.mp4"
    raw_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=auditg2clip",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id=clip_id,
                job_id=job_id,
                start_time=5.0,
                end_time=20.0,
                virality_score=85.0,
                raw_segment_path=str(raw_file),
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()


def test_item1_resume_clears_resuming_ids_atomically_before_publish(isolated_app_env, monkeypatch) -> None:
    job_id = "job_g2_atomic_resume"
    _seed_job(job_id, status=JobStatus.FAILED)

    runner = JobRunner(EventBus())
    observed = []
    orig_publish = runner.bus.publish

    def _spy_publish(event_type: str, data: dict) -> None:
        if event_type == "job_updated" and data.get("id") == job_id:
            with runner._lock:
                observed.append(
                    {
                        "in_resuming": job_id in runner._resuming_ids,
                        "in_queued": job_id in runner._queued_ids,
                    }
                )
        orig_publish(event_type, data)

    monkeypatch.setattr(runner.bus, "publish", _spy_publish)
    resumed = runner.resume_job(job_id, from_stage="LLM_SCORING")

    assert resumed.status == JobStatus.QUEUED
    assert observed == [{"in_resuming": False, "in_queued": True}]


def test_item1_cancel_job_checks_active_before_resuming_and_kills_proc(isolated_app_env, monkeypatch) -> None:
    job_id = "job_g2_cancel_active_race"
    _seed_job(job_id, status=JobStatus.RENDERING)

    runner = JobRunner(EventBus())
    killed: list[object] = []
    monkeypatch.setattr(job_runner_mod, "_kill_process_tree", lambda p: killed.append(p))

    fake_proc = SimpleNamespace(pid=77711, poll=lambda: None)
    with runner._lock:
        runner._active_job_id = job_id
        runner._active_proc = fake_proc
        # Simulate transient overlap where _resuming_ids still holds job_id
        runner._resuming_ids.add(job_id)

    ok = runner.cancel_job(job_id)
    assert ok is True
    assert killed == [fake_proc]
    with runner._lock:
        assert job_id in runner._cancelled_ids


def test_item2_cancel_rerender_during_commit_aborts_before_publish_and_submit(
    isolated_app_env, monkeypatch
) -> None:
    job_id = "job_g2_rr_commit"
    clip_id = "clip_g2_rr_commit"
    _seed_clip_with_raw(job_id, clip_id)

    runner = JobRunner(EventBus())
    sub = runner.bus.subscribe()
    entered_override = threading.Event()
    allow_commit = threading.Event()
    submitted: list[object] = []
    monkeypatch.setattr(runner._rerender_executor, "submit", lambda *a, **kw: submitted.append(a))

    orig_set_override = Clip.set_render_override

    def _blocking_set_override(self, override):
        entered_override.set()
        assert allow_commit.wait(timeout=5.0)
        return orig_set_override(self, override)

    monkeypatch.setattr(Clip, "set_render_override", _blocking_set_override)

    result_holder: list[dict] = []
    err_holder: list[BaseException] = []

    def _run_rr() -> None:
        try:
            result_holder.append(
                runner.rerender_clip(clip_id, {"layout_mode": "face_tracking_9_16"}, lambda c, j: {"id": c.id})
            )
        except BaseException as exc:
            err_holder.append(exc)

    try:
        t = threading.Thread(target=_run_rr)
        t.start()
        assert entered_override.wait(timeout=3.0)

        assert runner.cancel_rerender(clip_id) is True
        allow_commit.set()
        t.join(timeout=5.0)

        assert not err_holder
        assert len(result_holder) == 1
        assert result_holder[0]["status"] == "cancelled"
        assert result_holder[0]["cancelled"] is True
        assert submitted == []
        assert runner.is_clip_rerendering(clip_id) is False

        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
        assert not any(e["event"] == "clip_rerendering" for e in events)
        assert any(e["event"] == "clip_rerender_cancelled" for e in events)
    finally:
        allow_commit.set()
        runner.bus.unsubscribe(sub)
        runner.shutdown()


def test_item2_cancel_rerender_between_publish_and_submit_aborts_submit(
    isolated_app_env, monkeypatch
) -> None:
    job_id = "job_g2_rr_pub"
    clip_id = "clip_g2_rr_pub"
    _seed_clip_with_raw(job_id, clip_id)

    runner = JobRunner(EventBus())
    sub = runner.bus.subscribe()
    submitted: list[object] = []
    monkeypatch.setattr(runner._rerender_executor, "submit", lambda *a, **kw: submitted.append(a))

    orig_publish = runner.bus.publish

    def _cancel_on_rerendering(event_type: str, data: dict) -> None:
        orig_publish(event_type, data)
        if event_type == "clip_rerendering" and data.get("id") == clip_id:
            assert runner.cancel_rerender(clip_id) is True

    monkeypatch.setattr(runner.bus, "publish", _cancel_on_rerendering)

    try:
        res = runner.rerender_clip(clip_id, {"layout_mode": "face_tracking_9_16"}, lambda c, j: {"id": c.id})
        assert res["status"] == "cancelled"
        assert res["cancelled"] is True
        assert submitted == []
        assert runner.is_clip_rerendering(clip_id) is False

        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
        names = [e["event"] for e in events]
        assert "clip_rerendering" in names
        assert "clip_rerender_cancelled" in names
        assert names.index("clip_rerendering") < names.index("clip_rerender_cancelled")
    finally:
        runner.bus.unsubscribe(sub)
        runner.shutdown()


def test_item3_cancel_job_acquires_data_dir_read_lock(isolated_app_env) -> None:
    runner = JobRunner(EventBus())
    job = runner.enqueue_job("https://youtube.com/watch?v=locktest", preset_id="default", max_clips=2)

    done_ev = threading.Event()
    results: list[bool] = []

    def _do_cancel() -> None:
        results.append(runner.cancel_job(job.id))
        done_ev.set()

    with runner._data_dir_lock.write_lock():
        t = threading.Thread(target=_do_cancel)
        t.start()
        assert not done_ev.wait(timeout=0.2)

    assert done_ev.wait(timeout=3.0)
    t.join(timeout=3.0)
    assert results == [True]
    with get_readonly_session() as session:
        persisted = session.get(Job, job.id)
        assert persisted is not None
        assert persisted.status == JobStatus.FAILED


def test_item4_rerender_clip_skips_heavy_resolve_under_global_lock(isolated_app_env, monkeypatch) -> None:
    job_id = "job_g2_noprobe"
    clip_id = "clip_g2_noprobe"
    _seed_clip_with_raw(job_id, clip_id)

    runner = JobRunner(EventBus())
    submitted: list[tuple] = []
    monkeypatch.setattr(runner._rerender_executor, "submit", lambda *a: submitted.append(a))
    monkeypatch.setattr(
        job_runner_mod,
        "resolve_clip_source_media",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolve_clip_source_media called under lock")),
    )
    monkeypatch.setattr(
        "src.gui.frames._probe_media_duration_seconds",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("PyAV probe called under lock")),
    )

    try:
        res = runner.rerender_clip(clip_id, {"layout_mode": "face_tracking_9_16"}, lambda c, j: {"id": c.id})
        assert res["status"] == "rerendering"
        assert len(submitted) == 1
    finally:
        runner.shutdown()


def test_item5_resume_job_idle_queue_always_stays_queued_and_worker_transitions(
    isolated_app_env, monkeypatch
) -> None:
    job_id = "job_g2_idle_resume"
    _seed_job(job_id, status=JobStatus.FAILED)
    job_dir = get_paths().jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "audio.m4a").write_bytes(b"audio-bytes")
    (job_dir / "signals_normalized.json").write_text('{"signals": [1]}', encoding="utf-8")

    runner = JobRunner(EventBus())
    resumed = runner.resume_job(job_id)
    assert resumed.status == JobStatus.QUEUED
    assert runner._read_job_meta(job_id).get("pending_resume_stage") == JobStatus.TRANSCRIBING.value

    with get_readonly_session() as session:
        persisted = session.get(Job, job_id)
        assert persisted is not None
        assert persisted.status == JobStatus.QUEUED

    # Clear in-memory queue and simulate app restart reconciliation
    with runner._lock:
        runner._queue.clear()
        runner._queued_ids.clear()

    runner.reconcile_interrupted_jobs()
    with get_readonly_session() as session:
        after_reconcile = session.get(Job, job_id)
        assert after_reconcile is not None
        assert after_reconcile.status == JobStatus.QUEUED

    # Now verify explicit from_stage on idle queue also remains QUEUED and worker transitions it
    job_id_llm = "job_g2_idle_resume_llm"
    _seed_job(job_id_llm, status=JobStatus.FAILED)
    llm_dir = get_paths().jobs_dir / job_id_llm
    llm_dir.mkdir(parents=True, exist_ok=True)
    resumed_llm = runner.resume_job(job_id_llm, from_stage="LLM_SCORING")
    assert resumed_llm.status == JobStatus.QUEUED
    assert runner._read_job_meta(job_id_llm).get("pending_resume_stage") == JobStatus.LLM_SCORING.value

    observed_statuses: list[JobStatus] = []

    class _FakePipeline:
        def __init__(self, job, session, **_kw):
            observed_statuses.append(job.status)
            self.job = job
            self.session = session

        def run(self, max_clips=3):
            self.job.status = JobStatus.COMPLETED
            self.session.add(self.job)
            self.session.commit()
            return []

    monkeypatch.setattr(worker_mod, "AutoClipPipeline", _FakePipeline)
    monkeypatch.setattr(worker_mod, "determine_resume_state", lambda *a, **kw: JobStatus.DOWNLOADING_AUDIO)
    rc = worker_mod.run_worker(job_id_llm, max_clips=2)
    assert rc == 0
    assert observed_statuses == [JobStatus.LLM_SCORING]
    meta_on_disk = json.loads((llm_dir / "gui_meta.json").read_text(encoding="utf-8"))
    assert meta_on_disk.get("pending_resume_stage") is None


def test_item6_worker_emit_single_stdout_write_and_flush(monkeypatch) -> None:
    writes: list[str] = []
    flushes: list[int] = []

    class _SpyStdout:
        def write(self, s: str) -> int:
            writes.append(s)
            return len(s)

        def flush(self) -> None:
            flushes.append(1)

    monkeypatch.delenv("AUTOCLIP_EVENTS_FILE", raising=False)
    monkeypatch.setattr(sys, "stdout", _SpyStdout())

    payload = {"type": "log", "job_id": "j_emit", "message": "olá"}
    worker_mod._emit(payload)

    assert len(writes) == 1
    assert writes[0] == f'@@AC@@{json.dumps(payload, ensure_ascii=False)}\n'
    assert len(flushes) == 1


def test_item6_execute_worker_rightmost_prefix_and_whitespace_skip(isolated_app_env, monkeypatch) -> None:
    job_id = "job_g2_rightmost"
    _seed_job(job_id, status=JobStatus.QUEUED)

    runner = JobRunner(EventBus())
    valid_prog = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "TRANSCRIBING",
            "stage_progress": 0.5,
            "overall_progress": 0.4,
            "message": "ok",
        }
    )
    valid_done = json.dumps({"type": "done", "job_id": job_id, "rendered_count": 1})

    class _FakeProc:
        pid = 31337

        def __init__(self):
            self.stdout = io.StringIO(
                "   \t   \n"
                f"c-noise @@AC@@broken mid @@AC@@{valid_prog}\n"
                "unparseable @@AC@@not-json-at-all\n"
                f"@@AC@@{valid_done}\n"
            )

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _FakeProc())
    runner._execute_worker(job_id, max_clips=1)

    with runner._lock:
        prog = runner._progress.get(job_id)
    assert prog is not None
    assert prog["stage"] == "FAILED"  # exited 0 without DB COMPLETED transition
    meta = runner._read_job_meta(job_id)
    assert meta.get("last_active_stage") == "TRANSCRIBING"
    assert pytest.approx(float(meta.get("last_stage_progress", 0.0)), abs=1e-4) == 0.5

    logs = runner.get_logs(job_id)
    msgs = [entry["message"] for entry in logs]
    assert all(m.strip() != "" for m in msgs)
    assert "c-noise @@AC@@broken mid" in msgs
    assert "unparseable @@AC@@not-json-at-all" in msgs


def test_item6_execute_worker_rejects_missing_or_mismatched_job_id(isolated_app_env, monkeypatch) -> None:
    job_id = "job_g2_target"
    _seed_job(job_id, status=JobStatus.QUEUED)

    runner = JobRunner(EventBus())
    sub = runner.bus.subscribe()

    forged_no_id = json.dumps(
        {
            "type": "progress",
            "stage": "RENDERING",
            "stage_progress": 0.99,
            "overall_progress": 0.99,
            "message": "forged-no-id",
        }
    )
    forged_other_id = json.dumps(
        {
            "type": "error",
            "job_id": "other_job",
            "message": "forged-error",
        }
    )
    forged_non_str = json.dumps(
        {
            "type": "log",
            "job_id": 12345,
            "level": "error",
            "message": "forged-log",
        }
    )
    legit_prog = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "DOWNLOADING_AUDIO",
            "stage_progress": 0.25,
            "overall_progress": 0.08,
            "message": "legit-audio",
        }
    )

    class _FakeProc:
        pid = 41414

        def __init__(self, env: dict):
            self.stdout = io.StringIO(
                f"@@AC@@{legit_prog}\n"
                f"@@AC@@{forged_no_id}\n"
                f"@@AC@@{forged_other_id}\n"
                f"@@AC@@{forged_non_str}\n"
            )
            ev_path = get_paths().jobs_dir / job_id / "worker_events.jsonl"
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            ev_path.write_text(f"{forged_no_id}\n{forged_other_id}\n", encoding="utf-8")

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _FakeProc(kw["env"]))

    try:
        runner._execute_worker(job_id, max_clips=1)
        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
    finally:
        runner.bus.unsubscribe(sub)

    progress_events = [e for e in events if e["event"] == "job_progress"]
    assert len(progress_events) == 1
    assert progress_events[0]["data"]["stage"] == "DOWNLOADING_AUDIO"

    logs = runner.get_logs(job_id)
    assert not any("forged" in entry["message"] for entry in logs)

    meta = runner._read_job_meta(job_id)
    assert meta.get("last_active_stage") == "DOWNLOADING_AUDIO"
    assert pytest.approx(float(meta.get("last_stage_progress", 0.0)), abs=1e-4) == 0.25

    with get_readonly_session() as session:
        job = session.get(Job, job_id)
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.error_message == "Worker encerrou com código 1."


def test_item6_events_file_fallback_recovers_progress_monotonically_without_stale_sse(
    isolated_app_env, monkeypatch
) -> None:
    job_id = "job_g2_fb_prog"
    _seed_job(job_id, status=JobStatus.QUEUED)

    runner = JobRunner(EventBus())
    sub = runner.bus.subscribe()

    stdout_prog = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "LLM_SCORING",
            "stage_progress": 0.50,
            "overall_progress": 0.62,
            "message": "stdout scoring",
            "ts": "2026-11-29T00:00:01Z",
        }
    )
    fb_older_stage = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "DOWNLOADING_AUDIO",
            "stage_progress": 0.90,
            "overall_progress": 0.10,
            "message": "older audio",
            "ts": "2026-11-29T00:00:00Z",
        }
    )
    fb_same_stage_lower = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "LLM_SCORING",
            "stage_progress": 0.30,
            "overall_progress": 0.60,
            "message": "older scoring",
            "ts": "2026-11-29T00:00:00Z",
        }
    )
    fb_newer_stage = json.dumps(
        {
            "type": "progress",
            "job_id": job_id,
            "stage": "RENDERING",
            "stage_progress": 0.75,
            "overall_progress": 0.92,
            "message": "dropped rendering",
            "ts": "2026-11-29T00:00:02Z",
        }
    )

    class _FakeProc:
        pid = 51515

        def __init__(self, env: dict):
            self.stdout = io.StringIO(f"@@AC@@{stdout_prog}\n")
            ev_path = get_paths().jobs_dir / job_id / "worker_events.jsonl"
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            ev_path.write_text(
                f"{fb_older_stage}\n{fb_same_stage_lower}\n{fb_newer_stage}\n",
                encoding="utf-8",
            )

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _FakeProc(kw["env"]))

    try:
        runner._execute_worker(job_id, max_clips=1)
        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
    finally:
        runner.bus.unsubscribe(sub)

    progress_events = [e for e in events if e["event"] == "job_progress"]
    assert len(progress_events) == 1
    assert progress_events[0]["data"]["stage"] == "LLM_SCORING"

    meta = runner._read_job_meta(job_id)
    assert meta.get("last_active_stage") == "RENDERING"
    assert pytest.approx(float(meta.get("last_stage_progress", 0.0)), abs=1e-4) == 0.75


def test_item6_kill_process_tree_passes_sanitized_env(monkeypatch) -> None:
    if sys.platform != "win32":
        pytest.skip("taskkill sanitization check applies on Windows")

    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-google-key")

    captured_kwargs: dict = {}

    def _fake_run(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr("src.gui.job_runner.subprocess.run", _fake_run)
    fake_proc = SimpleNamespace(pid=98765, poll=lambda: None, kill=lambda: None)
    _kill_process_tree(fake_proc)

    assert "env" in captured_kwargs
    assert "GEMINI_API_KEY" not in captured_kwargs["env"]
    assert "GOOGLE_API_KEY" not in captured_kwargs["env"]
