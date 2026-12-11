"""Phase 4 resilience tests for GUI worker, JobRunner, settings_store, server/API, and presets.js."""

import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import pytest

from src.core.config import get_paths
from src.core.database import get_session
from src.core.models import Clip, ClipRenderOverride, ClipStatus, Job, JobStatus, PlatformType
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer
from src.gui.settings_store import AppSettings, _settings_file_path, load_settings, save_settings


def _http(url: str, *, method: str = "GET", headers: dict | None = None, data: bytes | None = None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _seed_job(job_id: str, status: JobStatus = JobStatus.QUEUED, retry_count: int = 0) -> None:
    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=phase4test",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=status,
            retry_count=retry_count,
        )
        session.add(job)
        session.commit()


def test_dispatch_loop_survives_popen_oserror_and_continues(isolated_app_env, monkeypatch):
    _seed_job("job_p4_fail", status=JobStatus.QUEUED)
    _seed_job("job_p4_ok", status=JobStatus.QUEUED)

    bus = EventBus()
    sub = bus.subscribe()
    runner = JobRunner(bus)

    popen_calls = []

    class _FakeProc:
        pid = 99999

        def __init__(self):
            self.stdout = io.StringIO('@@AC@@{"type": "done", "job_id": "job_p4_ok", "rendered_count": 0}\n')

        def wait(self, timeout=None):
            return 0

    def _fake_popen(cmd, *args, **kwargs):
        popen_calls.append(cmd)
        if len(popen_calls) == 1:
            raise OSError("simulated spawn failure")
        return _FakeProc()

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", _fake_popen)

    runner.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with runner._lock:
                done = len(popen_calls) >= 2 and runner._active_job_id is None and not runner._queue
            if done:
                break
            time.sleep(0.05)
    finally:
        runner.shutdown()

    assert len(popen_calls) == 2

    with get_session() as session:
        failed_job = session.get(Job, "job_p4_fail")
        assert failed_job is not None
        assert failed_job.status == JobStatus.FAILED
        assert "simulated spawn failure" in (failed_job.error_message or "")

    events = []
    while not sub.empty():
        events.append(sub.get_nowait())
    bus.unsubscribe(sub)

    assert any(
        ev.get("event") == "job_updated"
        and ev.get("data", {}).get("id") == "job_p4_fail"
        and ev.get("data", {}).get("status") == JobStatus.FAILED.value
        for ev in events
    )


def test_execute_worker_recovers_noisy_protocol_and_fails_on_nonzero_rc(isolated_app_env, monkeypatch):
    _seed_job("job_p4_proto", status=JobStatus.ANALYZING_SIGNALS, retry_count=0)
    runner = JobRunner(EventBus())

    class _NoisyFailProc:
        pid = 88888

        def __init__(self):
            self.stdout = io.StringIO(
                'libx264 C-noise @@AC@@{"type": "progress", "job_id": "job_p4_proto", "stage": "TRANSCRIBING", '
                '"stage_progress": "bad-float", "overall_progress": null, "message": "ok"}\n'
                '@@AC@@{"type": "error", "job_id": "job_p4_proto", "message": "boom"}\n'
            )

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", lambda *a, **kw: _NoisyFailProc())

    runner._execute_worker("job_p4_proto", max_clips=3)

    with runner._lock:
        prog = runner._progress.get("job_p4_proto")
    assert prog is not None
    assert prog["stage"] == "FAILED"
    assert prog["stage_progress"] == 0.0
    assert prog["overall_progress"] == 0.0
    assert prog["message"] == "boom"

    logs = runner.get_logs("job_p4_proto")
    assert any("libx264 C-noise" in entry["message"] for entry in logs)

    with get_session() as session:
        job = session.get(Job, "job_p4_proto")
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.retry_count == 1
        assert job.error_message == "boom"


def test_rerender_worker_loads_normalized_vad_and_respects_face_tracking_setting(isolated_app_env, monkeypatch):
    paths = get_paths()
    job_id = "job_p4_rerender"
    clip_id = "job_p4_rerender_c1"
    seg_dir = paths.jobs_dir / job_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw_file = seg_dir / "c1_raw.mp4"
    raw_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    norm_sig = paths.jobs_dir / job_id / "signals_normalized.json"
    norm_sig.write_text(
        json.dumps(
            {
                "sampling_rate_hz": 1.0,
                "signals": [
                    {"timestamp": 11.0, "vad_probability": 0.1},
                    {"timestamp": 12.0, "vad_probability": 0.9},
                    {"timestamp": 13.0, "vad_probability": 0.85},
                    {"timestamp": 14.0, "vad_probability": 0.7},
                    {"timestamp": 15.0, "vad_probability": 0.1},
                ],
            }
        ),
        encoding="utf-8",
    )

    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=rerender",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.COMPLETED,
            signals_path=None,
        )
        clip = Clip(
            id=clip_id,
            job_id=job_id,
            start_time=10.0,
            end_time=25.0,
            virality_score=82.0,
            hook_strength=80.0,
            raw_segment_path=str(raw_file),
            raw_offset=0.0,
            status=ClipStatus.RENDERED,
        )
        session.add(job)
        session.add(clip)
        session.commit()

    save_settings(AppSettings(enable_face_tracking=False))

    runner = JobRunner(EventBus())
    with runner._lock:
        runner._active_job_id = job_id
    with pytest.raises(RuntimeError, match="Aguarde o job ativo"):
        runner.rerender_clip(clip_id, {"layout_mode": "face_tracking_9_16"}, lambda c, j: {})
    with runner._lock:
        runner._active_job_id = None

    captured: dict = {}

    class _SpyRenderEngine:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def render_clip(self, **kwargs):
            captured["render"] = kwargs
            out_path = kwargs["output_path"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"mp4bytes")
            return type(
                "_FakeRenderResult",
                (),
                {"output_path": out_path, "file_size_bytes": 8, "metrics": {"subtitles_burned": True}},
            )()

    monkeypatch.setattr("src.gui.job_runner.VideoRenderEngine", _SpyRenderEngine)

    runner._run_rerender_worker(
        clip_id,
        ClipRenderOverride(layout_mode="face_tracking_9_16"),
        lambda c, j: {"id": c.id},
    )

    assert captured["init"]["enable_face_tracking"] is False
    assert captured["render"]["vad_intervals"] == [(2.0, 5.0)]


def test_load_settings_backs_up_corrupted_file_and_returns_defaults(isolated_app_env):
    settings_path = _settings_file_path()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text("{corrupted json", encoding="utf-8")

    loaded = load_settings()

    assert loaded == AppSettings()
    bak_path = settings_path.with_suffix(".json.bak")
    assert bak_path.is_file()
    assert bak_path.read_text(encoding="utf-8") == "{corrupted json"


def test_server_validation_nan_range_and_whisper_model(isolated_app_env):
    paths = get_paths()
    job_id = "job_p4_http"
    clip_id = "job_p4_http_c1"
    out_dir = paths.output_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_file = out_dir / f"{clip_id}.mp4"
    mp4_file.write_bytes(b"0123456789abcdef")

    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=http",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id=clip_id,
                job_id=job_id,
                start_time=0.0,
                end_time=10.0,
                virality_score=80.0,
                hook_strength=75.0,
                rendered_path=str(mp4_file),
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        st_nan_get, _, _ = _http(f"{srv.base_url}/api/clips/{clip_id}/raw-frame?t=nan", headers=tok_hdr)
        assert st_nan_get == 400

        st_nan_post, _, _ = _http(
            f"{srv.base_url}/api/frames/capture",
            method="POST",
            headers={**tok_hdr, "Content-Type": "application/json"},
            data=b'{"source":"video.mp4","timestamp":NaN}',
        )
        assert st_nan_post == 400

        st_range_empty, _, _ = _http(
            f"{srv.base_url}/media/clip/{clip_id}",
            headers={**tok_hdr, "Range": "bytes=-"},
        )
        assert st_range_empty == 416

        st_range_multi, _, _ = _http(
            f"{srv.base_url}/media/clip/{clip_id}",
            headers={**tok_hdr, "Range": "bytes=0-1,2-3"},
        )
        assert st_range_multi == 416

        st_ws_get, _, _ = _http(
            f"{srv.base_url}/api/settings/whisper-status?model=invalid_model_xyz",
            headers=tok_hdr,
        )
        assert st_ws_get == 400

        st_ws_post, _, _ = _http(
            f"{srv.base_url}/api/settings/download-whisper",
            method="POST",
            headers={**tok_hdr, "Content-Type": "application/json"},
            data=b'{"model":"invalid_model_xyz"}',
        )
        assert st_ws_post == 400
    finally:
        srv.stop()
        runner.shutdown()


def test_presets_js_min_score_slider_synced_to_0_100():
    presets_js = Path(__file__).resolve().parents[2] / "src" / "gui" / "web" / "js" / "views" / "presets.js"
    content = presets_js.read_text(encoding="utf-8")

    assert 'id="sub-font-size"' in content
    assert 'min="28"' in content
    assert 'max="92"' in content
    assert 'aria-valuetext=' in content
    assert "syncAllRangeSliders(container)" in content
