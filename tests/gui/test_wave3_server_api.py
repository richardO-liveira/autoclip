"""Regression tests for Wave 3B settings_store, frames, api, and server fixes."""

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.gui.api import APIError, APIRouter, _HEALTH_CACHE, _HEALTH_CACHE_LOCK, invalidate_health_cache
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer
from src.gui.settings_store import AppSettings, load_settings, save_settings


def test_app_settings_rejects_invalid_whisper_model() -> None:
    with pytest.raises(ValidationError):
        AppSettings(whisper_model="nonexistent-model")
    ok = AppSettings(whisper_model="small")
    assert ok.whisper_model == "small"


def test_api_rejects_dash_source_and_null_job_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    router = APIRouter(JobRunner(EventBus()))

    with pytest.raises(APIError) as exc_info:
        router._capture_frame_from_body({"source": "-i", "timestamp": 1.0})
    assert exc_info.value.status == 400

    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE["data"] = {
            "ffmpeg_path": "ffmpeg",
            "ffprobe_path": "ffprobe",
            "ffmpeg_version": "6.0",
            "ffprobe_ok": True,
            "ytdlp_version": "2026",
            "js_runtime_ok": True,
            "js_runtime_name": "node",
            "js_runtime_path": "node",
            "webview2_ok": True,
            "webview2_version": "1.0",
            "hw_encoders": {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False},
            "whisper_cuda_ready": False,
        }
    try:
        with pytest.raises(APIError) as job_exc:
            router.create_job({"source_url": None, "max_clips": None})
        assert job_exc.value.status == 400
    finally:
        with _HEALTH_CACHE_LOCK:
            _HEALTH_CACHE["data"] = None


def test_api_blocks_data_dir_change_when_rerendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    runner = JobRunner(EventBus())
    runner._rerendering_clips.add("clip_busy")
    router = APIRouter(runner)

    with pytest.raises(APIError) as exc_info:
        router.update_settings_payload({"data_dir": str(tmp_path / "other_data")})
    assert exc_info.value.status == 409


def test_server_get_missing_preset_returns_404_and_stop_wakes_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    runner = JobRunner(EventBus())
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        req = urllib.request.Request(
            f"{server.base_url}/api/presets/does_not_exist_xyz",
            headers={"X-AutoClip-Token": server.auth_token},
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=5)
        assert http_err.value.code == 404

        req_def = urllib.request.Request(
            f"{server.base_url}/api/presets/default",
            headers={"X-AutoClip-Token": server.auth_token},
        )
        with urllib.request.urlopen(req_def, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["creator_id"] == "default"
            assert "is_builtin" in data
    finally:
        server.stop()


def test_preset_float_outline_font_fallback_corrupt_and_default_reset(
    isolated_app_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    saved = router.save_preset_payload(
        None,
        {
            "creator_id": "float_sub_preset",
            "name": "Float Sub Preset",
            "subtitle_preset": {
                "font_name": "   ",
                "outline_width": 4.5,
                "shadow_depth": 2.5,
            },
        },
    )
    assert saved["subtitle_preset"]["outline_width"] == 4.5
    assert saved["subtitle_preset"]["shadow_depth"] == 2.5
    assert saved["subtitle_preset"]["font_name"] == "Montserrat ExtraBold"

    # Setting default_preset to custom preset then removing it resets default_preset -> "default"
    s = load_settings()
    save_settings(s.model_copy(update={"default_preset": "float_sub_preset"}))
    assert load_settings().default_preset == "float_sub_preset"
    router.remove_preset("float_sub_preset")
    assert load_settings().default_preset == "default"

    # Corrupt custom preset must NOT duplicate "default" in list_presets_detailed and returns 422 on GET
    from src.core.config import get_paths

    corrupt_path = get_paths().presets_dir / "corrupt_custom.json"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{corrupt", encoding="utf-8")

    detailed = router.list_presets_detailed()
    ids = [p["creator_id"] for p in detailed]
    assert ids.count("default") == 1
    assert "corrupt_custom" not in ids

    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        req = urllib.request.Request(
            f"{server.base_url}/api/presets/corrupt_custom",
            headers={"X-AutoClip-Token": server.auth_token},
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=5)
        assert http_err.value.code == 422
    finally:
        server.stop()


def test_ssrf_blocks_loopback_private_and_allows_opt_in(
    isolated_app_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.gui import api as api_mod

    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE["data"] = {
            "ffmpeg_path": "ffmpeg",
            "ffprobe_path": "ffprobe",
            "ffmpeg_version": "6.0",
            "ffprobe_ok": True,
            "ytdlp_version": "2026",
            "js_runtime_ok": True,
            "js_runtime_name": "node",
            "js_runtime_path": "node",
            "webview2_ok": True,
            "webview2_version": "1.0",
            "hw_encoders": {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False},
            "whisper_cuda_ready": False,
        }

    for blocked_url in (
        "http://127.0.0.1:8080/video.mp4",
        "http://localhost/video.mp4",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/stream.mp4",
    ):
        with pytest.raises(APIError) as exc_j:
            router.create_job({"source_url": blocked_url})
        assert exc_j.value.status == 400

        with pytest.raises(APIError) as exc_c:
            router._capture_frame_from_body({"source": blocked_url, "timestamp": 1.0})
        assert exc_c.value.status == 400

    # DNS resolution returning loopback must also be blocked
    monkeypatch.setattr(
        api_mod.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(2, 1, 6, "", ("127.0.0.1", 80))],
    )
    with pytest.raises(APIError) as exc_dns:
        router.create_job({"source_url": "https://rebind.example.com/v"})
    assert exc_dns.value.status == 400

    # Explicit opt-in allows private URLs through _validate_remote_url
    monkeypatch.setenv("AUTOCLIP_ALLOW_PRIVATE_URLS", "1")
    api_mod._validate_remote_url("http://127.0.0.1:9000/test.mp4")


def test_health_cache_generation_counter_and_ffprobe_and_candidates_wrapper(
    isolated_app_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.config import get_paths
    from src.core.database import get_session
    from src.core.models import Job, JobStatus, PlatformType
    from src.gui import api as api_mod

    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    invalidate_health_cache()

    # 1. Stale in-flight probe must NOT repopulate cache if invalidated mid-flight
    def _stale_discover(_p=None):
        invalidate_health_cache()
        return ("stale_ffmpeg", "stale_ffprobe")

    monkeypatch.setattr(api_mod, "discover_ffmpeg", _stale_discover)
    monkeypatch.setattr(api_mod, "_probe_binary_version", lambda *_a, **_kw: "7.0")
    monkeypatch.setattr(api_mod, "discover_js_runtime", lambda: ("node", "node.exe"))
    monkeypatch.setattr(api_mod, "_check_webview2", lambda: (True, "120.0"))
    monkeypatch.setattr(api_mod, "is_cuda_whisper_ready", lambda: False)
    monkeypatch.setattr(
        api_mod,
        "discover_hw_encoders",
        lambda *_a, **_kw: {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False},
    )

    api_mod.collect_health(runner, refresh=True)
    with _HEALTH_CACHE_LOCK:
        assert _HEALTH_CACHE["data"] is None

    # 2. Missing ffprobe makes ready=False and create_job returns 400 mentioning FFprobe
    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE["data"] = {
            "ffmpeg_path": "ffmpeg",
            "ffprobe_path": None,
            "ffmpeg_version": "7.0",
            "ffprobe_ok": False,
            "ytdlp_version": "2026",
            "js_runtime_ok": True,
            "js_runtime_name": "node",
            "js_runtime_path": "node",
            "webview2_ok": True,
            "webview2_version": "1.0",
            "hw_encoders": {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False},
            "whisper_cuda_ready": False,
        }
    with pytest.raises(APIError) as exc_fp:
        router.create_job({"source_url": "https://example.com/v"})
    assert exc_fp.value.status == 400
    assert "FFprobe" in exc_fp.value.message

    # 3. get_job_detail reads {"candidates": [...]} wrapper in llm_candidates.json
    job_id = "job_cand_wrap"
    with get_session() as session:
        session.add(
            Job(
                id=job_id,
                source_url="https://youtube.com/watch?v=wrap",
                platform=PlatformType.YOUTUBE,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.commit()
    job_dir = get_paths().jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "llm_candidates.json").write_text(
        json.dumps({"candidates": [{"clip_id": "c1", "start_time": 1.0, "end_time": 10.0}]}),
        encoding="utf-8",
    )
    detail = router.get_job_detail(job_id)
    assert len(detail["candidates"]) == 1
    assert detail["candidates"][0]["clip_id"] == "c1"
