"""Regression tests for Group 1 audit fixes (C1, A6, A7, A8, A9, M7, M8, M9, M10)."""

import http.client
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from src.core.config import get_paths
from src.core.database import get_session
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui.api import APIError, APIRouter
from src.gui.app import _attach_completion_notifier
from src.gui.job_runner import EventBus, JobRunner, _kill_process_tree
from src.gui.server import COOKIE_NAME, LocalGUIServer
from src.gui.settings_store import get_gemini_api_key, set_gemini_api_key
from src.video_engine.renderer import VideoRenderEngine


def _http(url, *, method="GET", headers=None, data=None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _seed_completed_job_with_clip(isolated_app_env, job_id="job_g1_c1", clip_id="job_g1_c1_1"):
    paths = get_paths()
    seg_dir = paths.jobs_dir / job_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw_file = seg_dir / "c1_raw.mp4"
    raw_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    out_dir = paths.output_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_file = out_dir / f"{job_id}_clip1.mp4"
    rendered_file.write_bytes(b"rendered-mp4-data")

    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=g1test",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.COMPLETED,
        )
        clip = Clip(
            id=clip_id,
            job_id=job_id,
            start_time=10.0,
            end_time=40.0,
            virality_score=88.0,
            hook_strength=82.0,
            raw_segment_path=str(raw_file),
            rendered_path=str(rendered_file),
            status=ClipStatus.RENDERED,
        )
        session.add(job)
        session.add(clip)
        session.commit()
    return raw_file, rendered_file


def test_c1_resume_completed_job_returns_409_and_preserves_clips(isolated_app_env):
    raw_file, rendered_file = _seed_completed_job_with_clip(isolated_app_env)
    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {
            "X-AutoClip-Token": srv.auth_token,
            "Content-Type": "application/json",
        }
        status, _, body = _http(
            f"{srv.base_url}/api/jobs/job_g1_c1/resume",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({"from_stage": "DOWNLOADING_AUDIO"}).encode("utf-8"),
        )
        assert status == 409
        assert "concluído" in json.loads(body.decode("utf-8"))["error"]

        status_auto, _, _ = _http(
            f"{srv.base_url}/api/jobs/job_g1_c1/resume",
            method="POST",
            headers=tok_hdr,
            data=b"{}",
        )
        assert status_auto == 409
    finally:
        srv.stop()

    assert raw_file.is_file()
    assert rendered_file.is_file()
    with get_session() as session:
        job = session.get(Job, "job_g1_c1")
        clip = session.get(Clip, "job_g1_c1_1")
        assert job is not None and job.status == JobStatus.COMPLETED
        assert clip is not None and clip.rendered_path == str(rendered_file)


def test_a6_concurrent_resume_and_delete_prevent_toctou_double_enqueue(isolated_app_env, monkeypatch):
    job_id = "job_g1_a6"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=a6",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.FAILED,
            )
        )
        session.commit()

    entered = threading.Event()
    release = threading.Event()

    def _blocking_determine(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return JobStatus.LLM_SCORING

    monkeypatch.setattr("src.gui.job_runner.determine_resume_state", _blocking_determine)
    runner = JobRunner(EventBus())

    results = []
    errors = []

    def _run_resume():
        try:
            results.append(runner.resume_job(job_id))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run_resume)
    t1.start()
    assert entered.wait(timeout=3.0)

    # Concurrent resume_job and delete_job must both be rejected while t1 is resuming
    with pytest.raises(RuntimeError, match="fila|execução"):
        runner.resume_job(job_id)
    with pytest.raises(RuntimeError, match="Cancele|execução"):
        runner.delete_job(job_id)

    release.set()
    t1.join(timeout=5.0)

    assert len(results) == 1
    assert not errors
    with runner._lock:
        queued_matches = [jid for jid, _ in runner._queue if jid == job_id]
        assert queued_matches == [job_id]
        assert job_id not in runner._resuming_ids


def test_a7_kill_process_tree_falls_back_on_nonzero_and_execute_worker_cleans_up(isolated_app_env, monkeypatch):
    # Part 1: _kill_process_tree calls proc.kill() if taskkill exits non-zero while process still alive
    killed = {"flag": False}

    class _AliveProc:
        pid = 99999

        def poll(self):
            return None if not killed["flag"] else -9

        def kill(self):
            killed["flag"] = True

    if sys.platform == "win32":
        monkeypatch.setattr(
            "src.gui.job_runner.subprocess.run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], returncode=128),
        )
    else:
        monkeypatch.setattr("src.gui.job_runner.os.getpgid", lambda pid: (_ for _ in ()).throw(OSError("no pg")))

    _kill_process_tree(_AliveProc())
    assert killed["flag"] is True

    # Part 2: _execute_worker kills proc & closes stdout if an exception happens mid-loop
    job_id = "job_g1_a7"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=a7",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.QUEUED,
            )
        )
        session.commit()

    class _ExplodingStdout:
        def __init__(self):
            self.closed = False

        def __iter__(self):
            yield "line 1\n"
            raise RuntimeError("boom reading stdout")

        def close(self):
            self.closed = True

    class _FakePopen:
        def __init__(self):
            self.pid = 54321
            self.stdout = _ExplodingStdout()
            self.returncode = None
            self.killed = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    fake_proc = _FakePopen()
    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr("src.gui.job_runner._kill_process_tree", lambda p: p.kill())

    runner = JobRunner(EventBus())
    with pytest.raises(RuntimeError, match="boom reading stdout"):
        runner._execute_worker(job_id, max_clips=2)

    assert fake_proc.killed is True
    assert fake_proc.stdout.closed is True


def test_a8_rerender_proc_tracking_and_shutdown_terminates_active_rerender(isolated_app_env, monkeypatch, tmp_path):
    _seed_completed_job_with_clip(isolated_app_env, job_id="job_g1_a8", clip_id="job_g1_a8_1")

    # 1. Verify VideoRenderEngine.on_proc_created reports proc lifecycle
    events = []
    started = threading.Event()
    allow_exit = threading.Event()

    class _FakeRerenderProc:
        pid = 42424

        def __init__(self):
            self.returncode = None
            self.stdout = None
            self.stderr = None
            self.killed = False

        def poll(self):
            return self.returncode

        def communicate(self, timeout=None):
            started.set()
            allow_exit.wait(timeout=5.0)
            if self.returncode is None:
                self.returncode = 0
            return "", ""

        def kill(self):
            self.killed = True
            self.returncode = -9
            allow_exit.set()

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = -9
            return self.returncode

    fake_proc = _FakeRerenderProc()
    monkeypatch.setattr("src.video_engine.renderer.subprocess.Popen", lambda *a, **kw: fake_proc)

    engine = VideoRenderEngine(on_proc_created=lambda p: events.append(p))
    res = engine._exec_ffmpeg(["ffmpeg"], tmp_path, 5.0, "c1", tmp_path / "out.mp4")
    assert res.returncode == 0
    assert events == [fake_proc, None]

    # 2. Verify JobRunner.has_active_rerenders & shutdown kills active rerender proc
    runner = JobRunner(EventBus())
    assert runner.has_active_rerenders() is False

    allow_exit.clear()
    started.clear()
    fake_proc2 = _FakeRerenderProc()
    monkeypatch.setattr("src.video_engine.renderer.subprocess.Popen", lambda *a, **kw: fake_proc2)
    monkeypatch.setattr("src.gui.job_runner._kill_process_tree", lambda p: p.kill())

    def _run_slow_rerender(self, **kwargs):
        self._exec_ffmpeg(["ffmpeg"], tmp_path, 5.0, "job_g1_a8_1", tmp_path / "x.mp4")
        raise RuntimeError("terminated")

    monkeypatch.setattr(VideoRenderEngine, "render_clip", _run_slow_rerender)
    monkeypatch.setattr("src.gui.job_runner.VideoRenderEngine", VideoRenderEngine)

    runner.rerender_clip("job_g1_a8_1", {"layout_mode": "face_tracking_9_16"}, lambda c, j: {"id": c.id})
    assert runner.has_active_rerenders() is True
    assert started.wait(timeout=3.0)

    runner.shutdown()
    assert fake_proc2.killed is True
    assert runner.has_active_rerenders() is False


def test_a9_eventbus_shutdown_on_full_queue_and_notifier_clean_exit():
    bus = EventBus()
    full_q = bus.subscribe()
    for i in range(500):
        full_q.put_nowait({"event": "spam", "data": {"i": i}})
    assert full_q.full()

    bus.shutdown()

    # Drain until sentinel None arrives
    seen_none = False
    while not full_q.empty():
        if full_q.get_nowait() is None:
            seen_none = True
            break
    assert seen_none is True

    # Notifier thread must exit cleanly on EventBus.shutdown() without raising AttributeError
    runner = JobRunner(EventBus())
    errors = []
    orig_excepthook = threading.excepthook

    def _capture_hook(args):
        errors.append(args.exc_value)

    threading.excepthook = _capture_hook
    try:
        _attach_completion_notifier(runner)
        time.sleep(0.05)
        runner.bus.shutdown()
        time.sleep(0.15)
    finally:
        threading.excepthook = orig_excepthook

    assert errors == []


def test_m7_clip_updated_published_after_clearing_rerendering_state(isolated_app_env, monkeypatch, tmp_path):
    _seed_completed_job_with_clip(isolated_app_env, job_id="job_g1_m7", clip_id="job_g1_m7_1")

    class _InstantEngine:
        def __init__(self, **kwargs):
            self.on_proc_created = None

        def render_clip(self, **kwargs):
            out = kwargs["output_path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"ok-mp4")
            return type(
                "_Res",
                (),
                {"output_path": out, "file_size_bytes": 6, "metrics": {}},
            )()

    monkeypatch.setattr("src.gui.job_runner.VideoRenderEngine", _InstantEngine)
    monkeypatch.setattr("src.gui.job_runner.invalidate_clip_poster", lambda cid: None)

    runner = JobRunner(EventBus())
    observed_during_publish = []
    orig_publish = runner.bus.publish

    def _spy_publish(event_type, data):
        if event_type == "clip_updated":
            observed_during_publish.append(runner.is_clip_rerendering("job_g1_m7_1"))
        return orig_publish(event_type, data)

    monkeypatch.setattr(runner.bus, "publish", _spy_publish)

    with runner._rerender_lock:
        runner._rerendering_clips.add("job_g1_m7_1")
        runner._rerendering_jobs["job_g1_m7_1"] = "job_g1_m7"

    from src.core.models import ClipRenderOverride

    runner._run_rerender_worker("job_g1_m7_1", ClipRenderOverride(), lambda c, j: {"id": c.id})
    assert observed_during_publish == [False]


def test_m8_cookie_parsing_with_sibling_cookies_and_keepalive_guard(isolated_app_env):
    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        # 1. Sibling localhost cookie with ':' '/' '@' must not break autoclip_session extraction
        st_ok, _, _ = _http(
            f"{srv.base_url}/api/health",
            headers={"Cookie": f"dev_other=foo:bar/baz@qux; {COOKIE_NAME}={srv.auth_token}; extra=1"},
        )
        assert st_ok == 200

        # 2. Rejected 401 POST must close HTTP/1.1 keep-alive connection cleanly instead of leaving unread body
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.request("POST", "/api/jobs", body=b'{"source_url":"x"}', headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 401
            assert (resp.getheader("Connection") or "").lower() == "close"
        finally:
            conn.close()

        # 3. Transfer-Encoding: chunked must be rejected with 411 and close connection
        conn2 = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn2.putrequest("POST", "/api/jobs")
            conn2.putheader("X-AutoClip-Token", srv.auth_token)
            conn2.putheader("Transfer-Encoding", "chunked")
            conn2.endheaders(b"2\r\n{}\r\n0\r\n\r\n")
            resp2 = conn2.getresponse()
            resp2.read()
            assert resp2.status == 411
            assert (resp2.getheader("Connection") or "").lower() == "close"
        finally:
            conn2.close()
    finally:
        srv.stop()


def test_m9_cancel_unknown_worker_rc0_nonterminal_and_nonfinite_inputs(isolated_app_env, monkeypatch):
    runner = JobRunner(EventBus())
    # 1. cancel_job on non-active/unknown job must not pollute _cancelled_ids
    assert runner.cancel_job("does_not_exist") is False
    with runner._lock:
        assert "does_not_exist" not in runner._cancelled_ids

    # 2. Worker exiting rc=0 while job still in RENDERING marks it FAILED
    job_id = "job_g1_m9"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=m9",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.RENDERING,
            )
        )
        session.commit()

    class _SilentZeroProc:
        pid = 12345
        stdout = iter([])
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _SilentZeroProc())
    runner._execute_worker(job_id, max_clips=2)
    with get_session() as session:
        job = session.get(Job, job_id)
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert "sem concluir" in (job.error_message or "")

    # 3. Non-finite Inf/NaN numbers in preset/rerender must not raise OverflowError -> 500
    router = APIRouter(runner)
    with pytest.raises(APIError) as exc_info:
        router.save_preset_payload(
            "g1_inf_test",
            {
                "creator_id": "g1_inf_test",
                "name": "Inf Test",
                "camera_crop": {"x": float("inf"), "y": 0, "width": 400, "height": 400},
                "subtitle_preset": {"outline_width": float("inf")},
            },
        )
    assert exc_info.value.status == 422

    saved = router.save_preset_payload(
        "g1_inf_crop_only",
        {
            "creator_id": "g1_inf_crop_only",
            "name": "Inf Crop",
            "camera_crop": {"x": float("inf"), "y": float("nan"), "width": 400, "height": 400},
        },
    )
    assert saved["camera_crop"]["x"] == 0
    assert saved["camera_crop"]["y"] == 0


def test_m10_settings_failure_preserves_keyring_and_data_dir_switch_clears_caches(isolated_app_env, monkeypatch, tmp_path):
    set_gemini_api_key("AIza_existing_secret_key_123456")
    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    # 1. If save_settings fails, existing keyring secret must NOT be deleted/changed
    with monkeypatch.context() as mp:
        mp.setattr("src.gui.api.save_settings", lambda s: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            router.update_settings_payload({"clear_gemini_api_key": True})
    assert get_gemini_api_key() == "AIza_existing_secret_key_123456"

    # 2. Verify data_dir switch clears caches & reconciles new DB
    with runner._lock:
        runner._log_paths["old_job"] = Path("old/gui.log")
        runner._meta_cache["old_job"] = {"max_clips": 3}
        runner._logs["old_job"] = [{"msg": "stale"}]
        runner._progress["old_job"] = {"stage": "RENDERING"}

    new_data_dir = tmp_path / "new_app_data"
    router.update_settings_payload({"data_dir": str(new_data_dir)})

    with runner._lock:
        assert runner._log_paths == {}
        assert runner._meta_cache == {}
        assert runner._logs == {}
        assert runner._progress == {}


def test_g4_transfer_encoding_non_chunked_and_dir_validation(isolated_app_env, monkeypatch, tmp_path):
    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/jobs")
            conn.putheader("X-AutoClip-Token", srv.auth_token)
            conn.putheader("Transfer-Encoding", "gzip")
            conn.endheaders(b"{}")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 411
            assert (resp.getheader("Connection") or "").lower() == "close"
        finally:
            conn.close()
    finally:
        srv.stop()

    router = APIRouter(runner)
    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("hi", encoding="utf-8")

    save_calls = []
    monkeypatch.setattr("src.gui.api.save_settings", lambda s: save_calls.append(s) or s)

    for bad_payload in (
        {"data_dir": "relative/path"},
        {"output_dir": "relative/out"},
        {"data_dir": r"\\server\share\data"},
        {"output_dir": str(existing_file)},
    ):
        with pytest.raises(APIError) as exc_info:
            router.update_settings_payload(bad_payload)
        assert exc_info.value.status == 400
    assert save_calls == []
