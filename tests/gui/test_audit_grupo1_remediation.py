"""Regression tests for Grupo 1 of the AutoClip technical audit remediation."""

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
import zipfile

import pytest

from src.core.config import _read_bootstrap_dirs, get_paths
from src.gui import app as gui_app
from src.gui import frames, server as gui_server, settings_store
from src.gui.api import APIError, APIRouter, _validate_optional_dir_path
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import AutoClipRequestHandler, LocalGUIServer
from src.ingestors import heatmap_extractor, ytdlp_ingestor


# ---------------------------------------------------------------------------
# 1. Static server UNC / traversal blocking BEFORE Path.resolve()
# ---------------------------------------------------------------------------


def test_serve_static_blocks_unc_and_traversal_before_resolve(isolated_app_env, tmp_path, monkeypatch):
    static_root = tmp_path / "web"
    static_root.mkdir()
    (static_root / "index.html").write_text("<html><head><meta name='color-scheme' content='dark'></head></html>", encoding="utf-8")

    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0, static_dir=static_root)
    srv.start()
    resolve_calls: list[str] = []
    orig_resolve = Path.resolve

    def spy_resolve(self, strict=False):
        resolve_calls.append(str(self))
        return orig_resolve(self, strict=strict)

    try:
        monkeypatch.setattr(Path, "resolve", spy_resolve)
        malicious_paths = [
            "/%5C%5Cattacker.com%5Cshare%5Cx",
            "/%2F%2Fattacker.com%2Fshare%2Fx",
            "/%5Cfoo",
            "/../secret.txt",
            "/sub/../../secret.txt",
            "/C:foo",
            "/index.html%00.js",
        ]
        for path in malicious_paths:
            resolve_calls.clear()
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{srv.port}"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 404, f"Expected 404 for {path}, got {resp.status}"
            assert not any("attacker.com" in c or ".." in c or "C:" in c for c in resolve_calls), (
                f"Path.resolve was called on dangerous path {path}: {resolve_calls}"
            )
    finally:
        srv.stop()
        runner.shutdown()


# ---------------------------------------------------------------------------
# 2. Stale ffmpeg_path must NOT discard settings.json
# ---------------------------------------------------------------------------


def test_stale_ffmpeg_path_preserves_settings_and_no_backup_wipe(isolated_app_env, tmp_path):
    app_dir = isolated_app_env["app_dir"]
    custom_data = tmp_path / "custom_data"
    custom_out = tmp_path / "custom_out"
    custom_data.mkdir()
    custom_out.mkdir()

    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    stale_ffmpeg = str(tmp_path / "WinGet" / "Gyan.FFmpeg_8.0" / "bin" / exe_name)

    settings_path = app_dir / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "whisper_model": "medium",
                "data_dir": str(custom_data),
                "output_dir": str(custom_out),
                "ffmpeg_path": stale_ffmpeg,
                "setup_completed": True,
            }
        ),
        encoding="utf-8",
    )

    loaded = settings_store.load_settings()
    assert loaded.whisper_model == "medium"
    assert loaded.data_dir == str(custom_data)
    assert loaded.output_dir == str(custom_out)
    assert loaded.ffmpeg_path == stale_ffmpeg
    assert loaded.setup_completed is True
    assert not settings_path.with_suffix(".json.bak").exists()

    # Updating an unrelated setting must succeed without failing on untouched stale ffmpeg_path
    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    pub = router.update_settings_payload({"whisper_model": "large-v3"})
    assert pub["whisper_model"] == "large-v3"
    assert pub["data_dir"] == str(custom_data)
    assert pub["output_dir"] == str(custom_out)

    # Explicitly setting a non-existent ffmpeg_path on write must return HTTP 422
    with pytest.raises(APIError) as exc_info:
        router.update_settings_payload({"ffmpeg_path": str(tmp_path / "missing" / exe_name)})
    assert exc_info.value.status == 422


def test_load_settings_clears_only_structurally_invalid_ffmpeg_path(isolated_app_env, tmp_path):
    app_dir = isolated_app_env["app_dir"]
    custom_data = tmp_path / "kept_data"
    custom_data.mkdir()
    settings_path = app_dir / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "whisper_model": "base",
                "data_dir": str(custom_data),
                "ffmpeg_path": r"\\attacker\share\ffmpeg.exe",
                "setup_completed": True,
            }
        ),
        encoding="utf-8",
    )

    loaded = settings_store.load_settings()
    assert loaded.whisper_model == "base"
    assert loaded.data_dir == str(custom_data)
    assert loaded.ffmpeg_path == ""
    assert loaded.setup_completed is True
    assert not settings_path.with_suffix(".json.bak").exists()


# ---------------------------------------------------------------------------
# 3. UNC / mixed-slash / file:// bypass closure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_source",
    [
        r"\\attacker\share\video.mp4",
        r"//attacker/share/video.mp4",
        r"/\attacker\share\video.mp4",
        r"\/attacker/share/video.mp4",
        "file:////attacker/share/a.mp4",
        "file:///%5C%5Cattacker%5Cshare%5Ca.mp4",
        "file://attacker/share/a.mp4",
        "file:///%2F%5Cattacker%5Cshare%5Ca.mp4",
        "file:///C:/temp/a%00.mp4",
    ],
)
def test_resolve_local_file_path_rejects_unc_and_mixed_slashes(bad_source):
    assert ytdlp_ingestor.resolve_local_file_path(bad_source) is None


@pytest.mark.parametrize(
    "bad_dir",
    [
        r"\\server\share\dir",
        "//server/share/dir",
        r"/\server\share\dir",
        r"\/server/share/dir",
    ],
)
def test_dir_and_ffmpeg_validators_reject_unc_and_mixed_slashes(bad_dir):
    from pydantic import ValidationError

    with pytest.raises(APIError) as api_exc:
        _validate_optional_dir_path(bad_dir, "data_dir")
    assert api_exc.value.status == 400

    with pytest.raises(ValidationError):
        settings_store.AppSettings(ffmpeg_path=bad_dir)


# ---------------------------------------------------------------------------
# 4. Locking for update_settings_payload and remove_preset
# ---------------------------------------------------------------------------


def test_update_settings_payload_prevents_lost_update_and_409_race(isolated_app_env, tmp_path):
    new_data = tmp_path / "new_data"
    new_data.mkdir()

    class TrackingRWLock:
        def __init__(self):
            self._lock = threading.Lock()
            self.write_entries = 0

        def write_lock(self):
            outer = self

            class _Ctx:
                def __enter__(self):
                    outer._lock.acquire()
                    outer.write_entries += 1

                def __exit__(self, *args):
                    outer._lock.release()

            return _Ctx()

    runner = JobRunner(EventBus())
    rw = TrackingRWLock()
    runner._data_dir_lock = rw
    router = APIRouter(runner)

    # 1) Concurrent updates of independent fields must not lose either update
    errors: list[BaseException] = []

    def update_a():
        try:
            router.update_settings_payload({"whisper_model": "base"})
        except BaseException as exc:
            errors.append(exc)

    def update_b():
        try:
            router.update_settings_payload({"default_max_clips": 7})
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=update_a)
    t2 = threading.Thread(target=update_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors
    reloaded = settings_store.load_settings()
    assert reloaded.whisper_model == "base"
    assert reloaded.default_max_clips == 7
    assert rw.write_entries == 2

    # 2) Active job check runs inside the write lock and raises 409
    runner.has_pending_or_active_jobs = lambda: True  # type: ignore[method-assign]
    with pytest.raises(APIError) as exc_info:
        router.update_settings_payload({"data_dir": str(new_data)})
    assert exc_info.value.status == 409
    assert rw.write_entries == 3


def test_remove_preset_acquires_write_lock_for_default_preset(isolated_app_env, monkeypatch):
    entered = {"count": 0}

    class SpyLock:
        def write_lock(self):
            class _Ctx:
                def __enter__(self):
                    entered["count"] += 1

                def __exit__(self, *args):
                    pass

            return _Ctx()

    runner = JobRunner(EventBus())
    runner._data_dir_lock = SpyLock()
    router = APIRouter(runner)

    router.save_preset_payload(
        "my_custom_preset",
        {"creator_id": "my_custom_preset", "name": "My Custom Preset"},
    )
    settings_store.save_settings(settings_store.AppSettings(default_preset="my_custom_preset"))

    res = router.remove_preset("my_custom_preset")
    assert res == {"ok": True, "creator_id": "my_custom_preset"}
    assert entered["count"] == 1
    assert settings_store.load_settings().default_preset == "default"


# ---------------------------------------------------------------------------
# 5. Secret redaction & env flags
# ---------------------------------------------------------------------------


def test_secret_redaction_and_env_flags(isolated_app_env, tmp_path, monkeypatch):
    # Short key (<16) returns "****"
    settings_store.set_gemini_api_key("short-key-123")
    pub_short = settings_store.settings_public_dict()
    assert pub_short["api_key_preview"] == "****"

    # Long key (>=16) returns 4...4
    settings_store.set_gemini_api_key("AIzaSyLongSecretKey987654")
    pub_long = settings_store.settings_public_dict()
    assert pub_long["api_key_preview"] == "AIza...7654"

    # ENV flags for data_dir / output_dir
    assert pub_long["data_dir_from_env"] is False
    assert pub_long["output_dir_from_env"] is True  # set by isolated_app_env
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "env_data"))
    pub_env = settings_store.settings_public_dict()
    assert pub_env["data_dir_from_env"] is True
    monkeypatch.delenv("AUTOCLIP_DATA_DIR", raising=False)

    # export_diagnostics_zip omits api_key_preview
    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    raw_zip = router.export_diagnostics_zip()
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        raw_diag_settings = zf.read("settings.json").decode("utf-8")
    assert "api_key_preview" not in raw_diag_settings
    assert "AIza" not in raw_diag_settings
    assert "7654" not in raw_diag_settings
    assert '"data_dir_from_env": false' in raw_diag_settings


def test_notify_windows_sanitizes_env(monkeypatch):
    captured: dict = {}

    class DummyProc:
        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        captured["env"] = kwargs.get("env", {})
        return DummyProc()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTopSecretEnvKey123456789012345")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyAnotherSecret1234567890123456")
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    gui_app._notify_windows("Title", "Body")
    assert "GEMINI_API_KEY" not in captured["env"]
    assert "GOOGLE_API_KEY" not in captured["env"]
    assert captured["env"]["AC_NOTIFY_TITLE"] == "Title"
    assert captured["env"]["AC_NOTIFY_MSG"] == "Body"


def test_ingestor_and_heatmap_mask_secrets(tmp_path, monkeypatch, caplog):
    secret_url = "https://user:supersecret@example.com/watch?v=1&token=mysecretvalue123"
    err = Exception(f"Download failed for {secret_url} Authorization: Bearer tok_abc123456789")
    classified = ytdlp_ingestor._classify_ytdlp_error(err, "default", ytdlp_ingestor.IngestionError)
    msg = str(classified)
    assert "supersecret" not in msg
    assert "mysecretvalue123" not in msg
    assert "tok_abc123456789" not in msg

    # ffprobe stderr secret masking
    fake_file = tmp_path / "video.mp4"
    fake_file.write_bytes(b"stub")
    monkeypatch.setattr(
        ytdlp_ingestor.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="Failed opening https://u:pass12345@host/video?api_key=AIzaSySecretKey12345678901234567890123",
        ),
    )
    with pytest.raises(ytdlp_ingestor.IngestionError) as exc_info:
        ytdlp_ingestor._ffprobe_local_metadata(fake_file)
    assert "pass12345" not in str(exc_info.value)
    assert "AIzaSySecretKey" not in str(exc_info.value)

    # heatmap_extractor warning masking
    import yt_dlp

    class BadYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            raise RuntimeError(f"boom on {url} key=AIzaSySecretKey12345678901234567890123")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", BadYDL)
    with caplog.at_level("WARNING"):
        res = heatmap_extractor.extract_youtube_heatmap(secret_url)
    assert res == []
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "supersecret" not in log_text
    assert "mysecretvalue123" not in log_text
    assert "AIzaSySecretKey" not in log_text


# ---------------------------------------------------------------------------
# 6. Consistent tilde (~) expansion in data_dir / output_dir
# ---------------------------------------------------------------------------


def test_tilde_expansion_in_settings_and_bootstrap(isolated_app_env, tmp_path, monkeypatch):
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv("AUTOCLIP_OUTPUT_DIR", raising=False)

    # Ensure CWD does not get a literal "~" folder
    cwd_work = tmp_path / "cwd_work"
    cwd_work.mkdir()
    monkeypatch.chdir(cwd_work)

    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    pub = router.update_settings_payload(
        {
            "data_dir": "~/ac_data",
            "output_dir": "~/ac_out",
        }
    )
    expected_data = str(fake_home / "ac_data")
    expected_out = str(fake_home / "ac_out")
    assert pub["data_dir"] == expected_data
    assert pub["output_dir"] == expected_out
    assert (fake_home / "ac_data").is_dir()
    assert (fake_home / "ac_out").is_dir()
    assert not (cwd_work / "~").exists()

    # Also verify _read_bootstrap_dirs expands raw "~" written manually
    settings_path = isolated_app_env["app_dir"] / "settings.json"
    settings_path.write_text(
        json.dumps({"data_dir": "~/boot_data", "output_dir": "~/boot_out"}),
        encoding="utf-8",
    )
    b_data, b_out = _read_bootstrap_dirs(settings_path)
    assert b_data == fake_home / "boot_data"
    assert b_out == fake_home / "boot_out"
    paths = get_paths()
    assert paths.data_dir == fake_home / "boot_data"
    assert paths.output_dir == fake_home / "boot_out"


# ---------------------------------------------------------------------------
# 7. HTTP / API hardening & cross-origin redirect header stripping
# ---------------------------------------------------------------------------


def test_server_http_500_and_read_timeout_close_keepalive(isolated_app_env, monkeypatch):
    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        # 500 error closes connection
        monkeypatch.setattr(srv.router, "list_jobs", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        conn.request(
            "GET",
            "/api/jobs",
            headers={
                "Host": f"127.0.0.1:{srv.port}",
                "X-AutoClip-Token": srv.auth_token,
                "Connection": "keep-alive",
            },
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 500
        assert (resp.getheader("Connection") or "").lower() == "close"
        conn.close()
    finally:
        srv.stop()
        runner.shutdown()

    # _read_json_body TimeoutError / OSError sets close_connection = True
    for exc_cls, expected_status in ((TimeoutError, 408), (OSError, 400)):
        handler = AutoClipRequestHandler.__new__(AutoClipRequestHandler)
        handler.close_connection = False
        handler.headers = {"Content-Length": "10"}  # type: ignore[assignment]

        class FailingRfile:
            def read(self, n):
                raise exc_cls("read error")

        handler.rfile = FailingRfile()  # type: ignore[assignment]
        with pytest.raises(APIError) as exc_info:
            handler._read_json_body()
        assert exc_info.value.status == expected_status
        assert handler.close_connection is True


def test_serve_clip_media_range_on_zero_byte_file_returns_416(isolated_app_env, tmp_path):
    from src.core.database import get_session
    from src.core.models import Clip, Job

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")

    with get_session() as session:
        job = Job(id="job_zero", source_url="https://example.com/v")
        clip = Clip(
            id="clip_zero",
            job_id="job_zero",
            start_time=0.0,
            end_time=5.0,
            virality_score=80.0,
            hook_strength=80.0,
            rendered_path=str(empty_mp4),
        )
        session.add(job)
        session.add(clip)
        session.commit()

    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        conn.request(
            "GET",
            "/media/clip/clip_zero",
            headers={
                "Host": f"127.0.0.1:{srv.port}",
                "X-AutoClip-Token": srv.auth_token,
                "Range": "bytes=0-10",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 416
        assert resp.getheader("Content-Range") == "bytes */0"
    finally:
        srv.stop()
        runner.shutdown()


def test_port_80_host_and_origin_without_port_accepted():
    handler = AutoClipRequestHandler.__new__(AutoClipRequestHandler)
    handler.server = SimpleNamespace(server_port=80)  # type: ignore[assignment]

    for host in ("127.0.0.1", "localhost", "127.0.0.1:80", "localhost:80"):
        handler.headers = {"Host": host}  # type: ignore[assignment]
        assert handler._check_host_header() is True

    for origin in ("http://127.0.0.1", "http://localhost", "http://127.0.0.1:80", "http://localhost:80"):
        handler.headers = {"Origin": origin}  # type: ignore[assignment]
        assert handler._check_origin_for_mutation() is True


@pytest.mark.parametrize("bad_val", ["--1", "²", "abc"])
def test_border_style_invalid_strings_return_422_not_500(isolated_app_env, bad_val):
    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    with pytest.raises(APIError) as exc_preset:
        router.save_preset_payload(
            "bad_border",
            {"creator_id": "bad_border", "subtitle_preset": {"border_style": bad_val}},
        )
    assert exc_preset.value.status == 422

    with pytest.raises(APIError) as exc_rerender:
        router.rerender_clip("nonexistent_clip", {"subtitle_border_style": bad_val})
    assert exc_rerender.value.status == 422


def test_resolve_stream_url_strips_sensitive_headers_on_cross_origin_redirect(monkeypatch):
    import yt_dlp

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return {
                "url": "https://cdn-a.example.com/media.mp4",
                "http_headers": {
                    "authorization": "Bearer secret",
                    "Cookie": "sid=xyz",
                    "User-Agent": "CustomUA/1.0",
                },
            }

    def fake_validate(raw_url, *, check_redirects=False, headers=None):
        if raw_url.startswith("https://cdn-a.example.com"):
            return "https://cdn-b.otherdomain.com/media.mp4"
        return raw_url

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(frames, "_assert_public_http_url", fake_validate)
    monkeypatch.setattr(frames, "discover_js_runtime", lambda: (None, None))

    resolved_url, out_headers = frames._resolve_stream_url("https://example.com/watch", "ffmpeg")
    assert resolved_url == "https://cdn-b.otherdomain.com/media.mp4"
    assert "authorization" not in {k.lower() for k in out_headers}
    assert "cookie" not in {k.lower() for k in out_headers}
    assert out_headers.get("User-Agent") == "CustomUA/1.0"
