"""Regression tests for Group 1 (Security & Backend Stability) audit fixes."""

import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import urllib.error

import pytest
from sqlalchemy import text

from src.analyzers import pcm_stream
from src.core.config import get_paths
from src.core.database import get_engine, get_session, init_db
from src.core.models import Clip, ClipStatus, CreatorPreset, Job, JobStatus, PlatformType
from src.core.presets import list_presets, load_preset, resolve_preset_id, save_preset
from src.core.security import (
    sanitize_json_floats,
    sanitized_subprocess_env,
    validate_public_http_url,
)
from src.gui import api as api_mod
from src.gui import frames as frames_mod
from src.gui import job_runner as job_runner_mod
from src.gui import settings_store
from src.gui import worker as worker_mod
from src.gui.api import APIError, APIRouter
from src.gui.job_runner import JobRunner
from src.gui.server import LocalGUIServer
from src.gui.settings_store import AppSettings, load_settings, save_settings
from src.ingestors import ytdlp_ingestor
from src.video_engine import hw_accel, renderer


def _strict_json_loads(raw: bytes | str) -> object:
    def _reject(token: str) -> object:
        raise ValueError(f"Non-standard JSON constant rejected: {token}")

    text_val = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text_val, parse_constant=_reject)


# ---------------------------------------------------------------------------
# 1. SSRF fail-closed DNS, IPv6 Zone ID, AUTOCLIP_ALLOW_PRIVATE_URLS, redirects
# ---------------------------------------------------------------------------


def test_g1_1_ssrf_dns_fail_closed_and_ipv6_zone_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOCLIP_ALLOW_PRIVATE_URLS", raising=False)

    # DNS failure must fail closed (both security helper and frames.py)
    def _dns_fail(*_args, **_kwargs):
        raise OSError("Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", _dns_fail)
    with pytest.raises(ValueError, match="resolver"):
        validate_public_http_url("https://nonexistent.example.invalid/video.mp4")
    with pytest.raises(ValueError, match="resolver"):
        frames_mod._assert_public_http_url("https://nonexistent.example.invalid/video.mp4")
    with pytest.raises(APIError) as exc_info:
        api_mod._validate_remote_url("https://nonexistent.example.invalid/video.mp4")
    assert exc_info.value.status == 400

    # IPv6 zone IDs (link-local, loopback, IPv4-mapped) must be stripped and blocked
    for bad_url in (
        "http://[fe80::1%25eth0]/video.mp4",
        "http://[::1%25lo]/video.mp4",
        "http://[::ffff:127.0.0.1%251]/video.mp4",
        "http://[::ffff:10.0.0.1]/video.mp4",
    ):
        with pytest.raises(ValueError, match="privados|loopback|locais"):
            validate_public_http_url(bad_url)
        with pytest.raises(ValueError, match="privados|loopback|locais"):
            frames_mod._assert_public_http_url(bad_url)
        with pytest.raises(APIError) as api_err:
            api_mod._validate_remote_url(bad_url)
        assert api_err.value.status == 400


def test_g1_1_allow_private_urls_consistent_between_api_and_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOCLIP_ALLOW_PRIVATE_URLS", "1")
    url = "http://127.0.0.1:8080/local-stream.mp4"
    assert frames_mod._assert_public_http_url(url) == url
    assert api_mod._validate_remote_url(url) == url


def test_g1_1_redirect_revalidation_blocks_private_and_non_http_before_ytdlp_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTOCLIP_ALLOW_PRIVATE_URLS", raising=False)

    def _public_dns(host, port, *_args, **_kwargs):
        if host == "public.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))]
        raise OSError(f"Unexpected DNS lookup for {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _public_dns)

    class _FakeResp:
        def __init__(self, status: int = 200) -> None:
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _make_redirect_opener(location: str):
        class _FakeOpener:
            def open(self, req, timeout=5.0):  # noqa: ARG002
                raise urllib.error.HTTPError(
                    req.full_url,
                    302,
                    "Found",
                    hdrs={"Location": location},  # type: ignore[arg-type]
                    fp=io.BytesIO(b""),
                )

        return lambda *_a, **_kw: _FakeOpener()

    ytdlp_called = False
    ffmpeg_called = False

    class _SentinelYDL:
        def __init__(self, *_a, **_kw):
            nonlocal ytdlp_called
            ytdlp_called = True

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _sentinel_ffmpeg(*_a, **_kw):
        nonlocal ffmpeg_called
        ffmpeg_called = True
        raise AssertionError("FFmpeg must not be invoked when redirect is blocked")

    monkeypatch.setattr("yt_dlp.YoutubeDL", _SentinelYDL)
    monkeypatch.setattr(frames_mod, "_ffmpeg_capture_jpeg", _sentinel_ffmpeg)
    monkeypatch.setattr(frames_mod, "discover_ffmpeg", lambda *_a, **_kw: ("ffmpeg.exe", "ffprobe.exe"))

    # 1. Redirect to loopback IP must block before yt-dlp/ffmpeg
    monkeypatch.setattr(
        "urllib.request.build_opener",
        _make_redirect_opener("http://127.0.0.1:8080/internal"),
    )
    with pytest.raises(ValueError, match="privados|loopback|locais"):
        frames_mod.capture_frame_jpeg("https://public.example.com/watch?v=1")
    assert ytdlp_called is False
    assert ffmpeg_called is False

    # 2. Redirect to file:// scheme must block
    monkeypatch.setattr(
        "urllib.request.build_opener",
        _make_redirect_opener("file:///C:/Windows/win.ini"),
    )
    with pytest.raises(ValueError, match="HTTP/HTTPS|inválida"):
        validate_public_http_url("https://public.example.com/watch?v=1", check_redirects=True)

    # 3. Excessive redirect loop must block
    monkeypatch.setattr(
        "urllib.request.build_opener",
        _make_redirect_opener("https://public.example.com/loop"),
    )
    with pytest.raises(ValueError, match="redirecionamentos"):
        validate_public_http_url(
            "https://public.example.com/start",
            check_redirects=True,
            max_redirects=2,
        )

    # 4. Valid public redirect chain succeeds and returns final URL
    class _ValidHopOpener:
        def open(self, req, timeout=5.0):  # noqa: ARG002
            if req.full_url.endswith("/hop1"):
                raise urllib.error.HTTPError(
                    req.full_url,
                    302,
                    "Found",
                    hdrs={"Location": "https://public.example.com/final.mp4"},  # type: ignore[arg-type]
                    fp=io.BytesIO(b""),
                )
            return _FakeResp(200)

    monkeypatch.setattr("urllib.request.build_opener", lambda *_a, **_kw: _ValidHopOpener())
    final_url = validate_public_http_url("https://public.example.com/hop1", check_redirects=True)
    assert final_url == "https://public.example.com/final.mp4"


# ---------------------------------------------------------------------------
# 2. GEMINI_API_KEY must not leak into worker or external subprocess envs
# ---------------------------------------------------------------------------


def test_g1_2_execute_worker_does_not_inject_gemini_api_key_in_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    init_db()
    runner = JobRunner()
    with get_session() as session:
        session.add(
            Job(
                id="job_no_env_key",
                source_url="https://youtu.be/test123",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.QUEUED,
            )
        )
        session.commit()

    captured_env: dict[str, str] = {}

    class _FakeProc:
        pid = 99999
        stdout = io.StringIO(
            '@@AC@@{"type":"done","job_id":"job_no_env_key","rendered_count":0,"rendered_paths":[]}\n'
        )

        def poll(self):
            return 0

        def wait(self, timeout=None):  # noqa: ARG002
            return 0

    def _fake_popen(cmd, **kwargs):  # noqa: ARG001
        captured_env.update(kwargs.get("env") or {})
        return _FakeProc()

    monkeypatch.setattr(job_runner_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(job_runner_mod, "_assign_proc_to_job_object", lambda *_a: None)

    runner._execute_worker("job_no_env_key", max_clips=2)
    assert "GEMINI_API_KEY" not in captured_env
    assert "GOOGLE_API_KEY" not in captured_env
    assert "AUTOCLIP_EVENTS_FILE" in captured_env


def test_g1_2_worker_reads_keyring_and_strips_env_during_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "AIzaTestKeyForWorkerIsolation1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-secret-should-be-stripped")
    init_db()
    with get_session() as session:
        session.add(
            Job(
                id="job_worker_env",
                source_url="https://youtu.be/abc",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.QUEUED,
            )
        )
        session.commit()

    observed: dict[str, object] = {}

    class _FakePipeline:
        def __init__(self, *, gemini_api_key=None, **_kwargs):
            observed["passed_key"] = gemini_api_key

        def run(self, max_clips=3):  # noqa: ARG002
            observed["env_gemini"] = os.environ.get("GEMINI_API_KEY")
            observed["env_google"] = os.environ.get("GOOGLE_API_KEY")
            return []

    monkeypatch.setattr(worker_mod, "AutoClipPipeline", _FakePipeline)
    rc = worker_mod.run_worker("job_worker_env", max_clips=1)
    assert rc == 0
    assert observed["passed_key"] == secret
    assert observed["env_gemini"] is None
    assert observed["env_google"] is None
    # Parent environment is restored cleanly for in-process callers
    assert os.environ.get("GEMINI_API_KEY") == secret


def test_g1_2_external_subprocesses_receive_sanitized_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSecret123456789012345678901234567890")
    monkeypatch.setenv("GOOGLE_API_KEY", "GoogleSecret1234567890")

    clean_env = sanitized_subprocess_env()
    assert "GEMINI_API_KEY" not in clean_env
    assert "GOOGLE_API_KEY" not in clean_env

    # ytdlp_ingestor._ffprobe_local_metadata
    seen_envs: list[dict[str, str]] = []
    media_file = tmp_path / "sample.mp4"
    media_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    def _fake_ffprobe_run(cmd, **kwargs):  # noqa: ARG001
        seen_envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"format": {"duration": "10.0"}, "streams": []}),
            stderr="",
        )

    monkeypatch.setattr(ytdlp_ingestor.subprocess, "run", _fake_ffprobe_run)
    ytdlp_ingestor._ffprobe_local_metadata(media_file)

    # frames._ffmpeg_capture_jpeg
    def _fake_frames_run(cmd, **kwargs):  # noqa: ARG001
        seen_envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"\xff\xd8\xff\xd9", stderr=b"")

    monkeypatch.setattr(frames_mod.subprocess, "run", _fake_frames_run)
    frames_mod._ffmpeg_capture_jpeg("ffmpeg", str(media_file), 1.0)

    # hw_accel._probe_single_encoder
    def _fake_hw_run(cmd, **kwargs):  # noqa: ARG001
        seen_envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(hw_accel.subprocess, "run", _fake_hw_run)
    hw_accel._probe_single_encoder("ffmpeg", "h264_nvenc")

    # renderer._run_ffmpeg_subprocess
    def _fake_renderer_run(cmd, **kwargs):  # noqa: ARG001
        seen_envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(renderer.subprocess, "run", _fake_renderer_run)
    renderer.VideoRenderEngine._run_ffmpeg_subprocess(
        ["ffmpeg"], tmp_path, 10.0, "c1", tmp_path / "out.part.mp4"
    )

    # pcm_stream.stream_ffmpeg_pcm_chunks
    audio_file = tmp_path / "audio.m4a"
    audio_file.write_bytes(b"audio")

    class _FakePcmProc:
        returncode = 0
        stdout = io.BytesIO(b"")
        stderr = io.BytesIO(b"")

        def poll(self):
            return 0

        def wait(self, timeout=None):  # noqa: ARG002
            return 0

    def _fake_pcm_popen(cmd, **kwargs):  # noqa: ARG001
        seen_envs.append(dict(kwargs.get("env") or {}))
        return _FakePcmProc()

    monkeypatch.setattr(pcm_stream.subprocess, "Popen", _fake_pcm_popen)
    list(pcm_stream.stream_ffmpeg_pcm_chunks(audio_file, chunk_bytes=1024))

    assert len(seen_envs) == 5
    for env_dict in seen_envs:
        assert "GEMINI_API_KEY" not in env_dict
        assert "GOOGLE_API_KEY" not in env_dict


# ---------------------------------------------------------------------------
# 3. Race condition between delete_job() and data_dir switch
# ---------------------------------------------------------------------------


def test_g1_3_delete_job_acquires_data_dir_read_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init_db()
    runner = JobRunner()
    router = APIRouter(runner)
    with get_session() as session:
        session.add(
            Job(
                id="job_race_del",
                source_url="https://youtu.be/race",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.FAILED,
            )
        )
        session.commit()

    entered_delete = threading.Event()
    release_delete = threading.Event()
    settings_done = threading.Event()
    errors: list[BaseException] = []

    orig_delete_locked = runner._delete_job_locked

    def _slow_delete_locked(job_id: str, delete_clips: bool = False) -> None:
        entered_delete.set()
        assert release_delete.wait(timeout=5.0)
        orig_delete_locked(job_id, delete_clips=delete_clips)

    monkeypatch.setattr(runner, "_delete_job_locked", _slow_delete_locked)

    new_data_dir = tmp_path / "new_data_dir"
    new_data_dir.mkdir(parents=True, exist_ok=True)

    def _run_delete() -> None:
        try:
            runner.delete_job("job_race_del")
        except BaseException as exc:
            errors.append(exc)

    def _run_data_dir_switch() -> None:
        try:
            router.update_settings_payload({"data_dir": str(new_data_dir)})
        except BaseException as exc:
            errors.append(exc)
        finally:
            settings_done.set()

    t_del = threading.Thread(target=_run_delete)
    t_del.start()
    assert entered_delete.wait(timeout=3.0)

    t_set = threading.Thread(target=_run_data_dir_switch)
    t_set.start()

    # While delete_job holds _data_dir_lock.read_lock(), update_settings_payload's write_lock() must block.
    assert not settings_done.wait(timeout=0.15)

    release_delete.set()
    t_del.join(timeout=5.0)
    t_set.join(timeout=5.0)

    assert not errors
    assert settings_done.is_set()
    assert get_paths().data_dir == new_data_dir.resolve()


# ---------------------------------------------------------------------------
# 4. Transactional settings + keyring save
# ---------------------------------------------------------------------------


def test_g1_4_update_settings_is_transactional_with_keyring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    init_db()
    runner = JobRunner()
    router = APIRouter(runner)

    initial = AppSettings(gemini_model="gemini-4-hydrogen", default_max_clips=3)
    save_settings(initial)
    settings_file = settings_store._settings_file_path()
    initial_disk = settings_file.read_text(encoding="utf-8")

    published: list[tuple[str, dict]] = []
    monkeypatch.setattr(runner.bus, "publish", lambda ev, data: published.append((ev, data)))
    data_dir_changed_calls = []
    monkeypatch.setattr(runner, "on_data_dir_changed", lambda: data_dir_changed_calls.append(True))

    # Case A: keyring failure -> HTTP 503, settings.json untouched, no SSE event
    monkeypatch.setattr(api_mod, "get_stored_gemini_api_key", lambda: "old-stored-key")
    monkeypatch.setattr(
        api_mod,
        "set_gemini_api_key",
        lambda _k: (_ for _ in ()).throw(RuntimeError("Credential Manager unavailable")),
    )
    with pytest.raises(APIError) as exc_info:
        router.update_settings_payload({"default_max_clips": 7, "gemini_api_key": "new-key-123"})
    assert exc_info.value.status == 503
    assert settings_file.read_text(encoding="utf-8") == initial_disk
    assert load_settings().default_max_clips == 3
    assert published == []
    assert data_dir_changed_calls == []

    # Case B: save_settings fails after keyring update -> keyring rolls back to previous value
    keyring_state = {"key": "old-stored-key"}

    def _mock_get_stored() -> str | None:
        return keyring_state["key"]

    def _mock_set_key(val: str) -> None:
        keyring_state["key"] = val

    def _mock_del_key() -> None:
        keyring_state["key"] = None

    monkeypatch.setattr(api_mod, "get_stored_gemini_api_key", _mock_get_stored)
    monkeypatch.setattr(api_mod, "set_gemini_api_key", _mock_set_key)
    monkeypatch.setattr(api_mod, "delete_gemini_api_key", _mock_del_key)
    monkeypatch.setattr(api_mod, "save_settings", lambda _s: (_ for _ in ()).throw(OSError("Disk full")))

    with pytest.raises(OSError, match="Disk full"):
        router.update_settings_payload({"default_max_clips": 5, "gemini_api_key": "brand-new-key"})
    assert keyring_state["key"] == "old-stored-key"

    # Case C: 409 conflict on data_dir change must NOT mutate keyring
    monkeypatch.setattr(runner, "has_pending_or_active_jobs", lambda: True)
    with pytest.raises(APIError) as conflict_err:
        router.update_settings_payload(
            {"data_dir": str(tmp_path / "blocked_dir"), "gemini_api_key": "should-not-write"}
        )
    assert conflict_err.value.status == 409
    assert keyring_state["key"] == "old-stored-key"


# ---------------------------------------------------------------------------
# 5. Non-finite float sanitization across REST JSON and SSE
# ---------------------------------------------------------------------------


def test_g1_5_nonfinite_floats_sanitized_in_rest_and_sse(tmp_path: Path) -> None:
    assert sanitize_json_floats({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5]}) == {
        "a": None,
        "b": [None, None, 1.5],
    }

    init_db()
    runner = JobRunner()
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        # Seed normal rows then inject NaN/Infinity via raw SQLite SQL
        with get_session() as session:
            session.add(
                Job(
                    id="job_nan",
                    source_url="https://youtu.be/nan",
                    platform=PlatformType.YOUTUBE,
                    creator_preset_id="default",
                    status=JobStatus.COMPLETED,
                    duration_seconds=10.0,
                )
            )
            session.add(
                Clip(
                    id="clip_nan_1",
                    job_id="job_nan",
                    start_time=1.0,
                    end_time=15.0,
                    virality_score=85.0,
                    hook_strength=0.8,
                    status=ClipStatus.RENDERED,
                    render_meta_json='{"primary_lock_ratio": NaN, "scene_cuts": 2}',
                )
            )
            session.commit()

        engine = get_engine()
        with engine.begin() as conn:
            conn.execute(text("UPDATE jobs SET duration_seconds = 9e999 WHERE id = 'job_nan'"))
            conn.execute(
                text(
                    "UPDATE clips SET start_time = 9e999, end_time = -9e999, "
                    "virality_score = -9e999, hook_strength = 9e999 WHERE id = 'clip_nan_1'"
                )
            )

        runner._progress["job_nan"] = {
            "stage": "completed",
            "stage_progress": float("nan"),
            "overall_progress": float("inf"),
            "message": "ok",
        }
        job_dir = get_paths().jobs_dir / "job_nan"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "llm_candidates.json").write_text(
            '[{"clip_id": "c1", "virality_score": NaN}]',
            encoding="utf-8",
        )

        headers = {"X-AutoClip-Token": server.auth_token}
        for endpoint in (
            "/api/bootstrap",
            "/api/jobs",
            "/api/clips",
            "/api/jobs/job_nan",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
            conn.request("GET", endpoint, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            assert resp.status == 200, f"{endpoint} failed: {body!r}"
            parsed = _strict_json_loads(body)
            assert parsed is not None

        # Verify SSE /events delivers valid snapshot and sanitizes live non-finite event payloads
        sse_conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        sse_conn.request("GET", "/events", headers=headers)
        sse_resp = sse_conn.getresponse()
        assert sse_resp.status == 200

        def _read_sse_event() -> tuple[str, object]:
            ev_name = ""
            ev_data = ""
            while True:
                raw_line = sse_resp.fp.readline()
                assert raw_line, "SSE stream closed unexpectedly"
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line == "":
                    if ev_data:
                        return ev_name, _strict_json_loads(ev_data)
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    ev_data = line[5:].strip()

        snap_name, snap_data = _read_sse_event()
        assert snap_name == "snapshot"
        assert isinstance(snap_data, dict)

        runner.bus.publish(
            "job_progress",
            {
                "job_id": "job_nan",
                "stage_progress": float("nan"),
                "overall_progress": float("inf"),
            },
        )
        ev_name, ev_data = _read_sse_event()
        assert ev_name == "job_progress"
        assert ev_data == {"job_id": "job_nan", "stage_progress": None, "overall_progress": None}
        sse_conn.close()
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 6. Case-insensitive preset_id resolution
# ---------------------------------------------------------------------------


def test_g1_6_case_insensitive_preset_id_lookup_and_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_presets = tmp_path / "presets"
    user_presets.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUTOCLIP_PRESETS_DIR", str(user_presets))
    monkeypatch.setattr(api_mod, "collect_health", lambda *_a, **_kw: {"ready": True})

    save_preset(CreatorPreset(creator_id="MyPreset", name="My Preset"))
    assert "MyPreset" in list_presets()
    assert resolve_preset_id("mypreset") == "MyPreset"
    assert resolve_preset_id("MYPRESET") == "MyPreset"
    assert resolve_preset_id("DEFAULT") == "default"
    assert load_preset("mypreset").creator_id == "MyPreset"

    init_db()
    runner = JobRunner()
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        headers = {
            "X-AutoClip-Token": server.auth_token,
            "Content-Type": "application/json",
        }

        # GET /api/presets/mypreset & /api/presets/DEFAULT
        for path, expected_id in (("/api/presets/mypreset", "MyPreset"), ("/api/presets/DEFAULT", "default")):
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
            conn.request("GET", path, headers={"X-AutoClip-Token": server.auth_token})
            resp = conn.getresponse()
            body = _strict_json_loads(resp.read())
            conn.close()
            assert resp.status == 200
            assert isinstance(body, dict)
            assert body["creator_id"] == expected_id

        # POST /api/jobs with lowercase preset_id resolves to canonical "MyPreset"
        video_file = tmp_path / "local_clip.mp4"
        video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request(
            "POST",
            "/api/jobs",
            body=json.dumps({"source_url": str(video_file), "preset_id": "mypreset"}),
            headers=headers,
        )
        resp = conn.getresponse()
        created = _strict_json_loads(resp.read())
        conn.close()
        assert resp.status == 201
        assert isinstance(created, dict)
        assert created["creator_preset_id"] == "MyPreset"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 7. Windows Explorer reveal with commas in path
# ---------------------------------------------------------------------------


def test_g1_7_reveal_clip_handles_commas_in_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init_db()
    runner = JobRunner()
    router = APIRouter(runner)

    comma_dir = tmp_path / "output, folder"
    comma_dir.mkdir(parents=True, exist_ok=True)
    clip_file = comma_dir / "clip, part 1, final.mp4"
    clip_file.write_bytes(b"mp4")

    with get_session() as session:
        session.add(
            Job(
                id="job_comma",
                source_url="https://youtu.be/comma",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id="clip_comma_1",
                job_id="job_comma",
                start_time=0.0,
                end_time=10.0,
                virality_score=90.0,
                rendered_path=str(clip_file),
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    monkeypatch.setattr(api_mod.sys, "platform", "win32")

    # Primary Shell API path succeeds without spawning explorer.exe
    shell_targets: list[str] = []
    popen_calls: list[tuple[object, dict]] = []
    monkeypatch.setattr(api_mod, "_reveal_via_shell_api", lambda p: shell_targets.append(p) or True)
    monkeypatch.setattr(api_mod.subprocess, "Popen", lambda arg, **kw: popen_calls.append((arg, kw)))

    res = router.reveal_clip("clip_comma_1")
    assert res["ok"] is True
    assert shell_targets == [str(clip_file.resolve())]
    assert popen_calls == []

    # Fallback path quotes /select,"<path>" as a verbatim command string and sanitizes env
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaShouldNotLeakToExplorer1234567890")
    monkeypatch.setattr(api_mod, "_reveal_via_shell_api", lambda _p: False)
    res_fb = router.reveal_clip("clip_comma_1")
    assert res_fb["ok"] is True
    assert len(popen_calls) == 1
    cmd_arg, kw_arg = popen_calls[0]
    assert isinstance(cmd_arg, str)
    assert cmd_arg == f'explorer.exe /select,"{clip_file.resolve()}"'
    assert "GEMINI_API_KEY" not in (kw_arg.get("env") or {})
