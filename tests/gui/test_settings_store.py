"""Tests for settings persistence, Credential Manager abstraction, and secret masking."""

from src.gui import settings_store
from src.gui.api import APIRouter
from src.gui.job_runner import EventBus, JobRunner


def test_settings_defaults_and_atomic_roundtrip(isolated_app_env):
    s = settings_store.load_settings()
    assert s.whisper_model == "small"
    assert s.whisper_language == "auto"
    assert s.output_language == "pt-br"
    assert s.gemini_model == "gemini-4-hydrogen"

    s.whisper_model = "base"
    s.default_max_clips = 5
    s.output_language = "en"
    settings_store.save_settings(s)

    reloaded = settings_store.load_settings()
    assert reloaded.whisper_model == "base"
    assert reloaded.default_max_clips == 5
    assert reloaded.output_language == "en"


def test_keyring_storage_and_env_override(isolated_app_env, monkeypatch):
    assert settings_store.get_gemini_api_key() is None
    settings_store.set_gemini_api_key("AIzaSyFakeTestSecretKey1234567890")
    assert settings_store.get_gemini_api_key() == "AIzaSyFakeTestSecretKey1234567890"

    pub = settings_store.settings_public_dict()
    assert pub["has_api_key"] is True
    assert pub["api_key_from_env"] is False
    assert pub["api_key_preview"] == "AIza...7890"
    assert "FakeTestSecret" not in pub["api_key_preview"]
    assert "gemini_api_key" not in pub

    # Environment variable takes precedence
    monkeypatch.setenv("GEMINI_API_KEY", "env-override-key-9999")
    assert settings_store.get_gemini_api_key() == "env-override-key-9999"
    pub_env = settings_store.settings_public_dict()
    assert pub_env["api_key_from_env"] is True
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Clear key via APIRouter payload
    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    router.update_settings_payload({"clear_gemini_api_key": True})
    assert settings_store.get_gemini_api_key() is None


def test_settings_whisper_beam_size_and_parallel_render_roundtrip(isolated_app_env):
    import pytest
    from pydantic import ValidationError
    from src.core.config import default_cpu_threads

    s = settings_store.load_settings()
    assert s.whisper_beam_size == 3
    assert s.enable_parallel_render is True
    assert s.whisper_device == "auto"
    assert s.whisper_cpu_threads == default_cpu_threads()
    assert s.render_threads == default_cpu_threads()

    s.whisper_beam_size = 5
    s.enable_parallel_render = False
    settings_store.save_settings(s)

    reloaded = settings_store.load_settings()
    assert reloaded.whisper_beam_size == 5
    assert reloaded.enable_parallel_render is False

    ps = reloaded.to_pipeline_settings()
    assert ps.whisper_beam_size == 5
    assert ps.enable_parallel_render is False

    with pytest.raises(ValidationError):
        settings_store.AppSettings(whisper_beam_size=0)
    with pytest.raises(ValidationError):
        settings_store.AppSettings(whisper_beam_size=11)


def test_settings_theme_ffmpeg_path_gemini_model_and_default_preset_validation(isolated_app_env, tmp_path):
    import os
    import pytest
    from pydantic import ValidationError

    # Theme persistence and public dict exposure
    s = settings_store.load_settings()
    assert s.theme == "dark"
    s.theme = "light"
    settings_store.save_settings(s)
    assert settings_store.load_settings().theme == "light"
    assert settings_store.settings_public_dict()["theme"] == "light"

    with pytest.raises(ValidationError):
        settings_store.AppSettings(theme="neon")

    # ffmpeg_path validation: empty, existing dir, valid executable name accepted
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ff_dir = tmp_path / "ffbin"
    ff_dir.mkdir()
    ff_exe = ff_dir / exe_name
    ff_exe.write_bytes(b"stub")
    wrong_exe = ff_dir / "cmd.exe"
    wrong_exe.write_bytes(b"stub")

    assert settings_store.AppSettings(ffmpeg_path="  ").ffmpeg_path == ""
    assert settings_store.AppSettings(ffmpeg_path=f" {ff_dir} ").ffmpeg_path == str(ff_dir)
    assert settings_store.AppSettings(ffmpeg_path=str(ff_exe)).ffmpeg_path == str(ff_exe)
    # Non-existent ffmpeg.exe is structurally allowed on AppSettings so stale WinGet paths don't wipe settings.json
    missing_ff = str(tmp_path / "does_not_exist" / exe_name)
    assert settings_store.AppSettings(ffmpeg_path=missing_ff).ffmpeg_path == missing_ff

    for bad_ff in (
        r"\\server\share\ffmpeg.exe",
        r"/\server\share\ffmpeg.exe",
        r"\/server/share/ffmpeg.exe",
        str(wrong_exe),
    ):
        with pytest.raises(ValidationError):
            settings_store.AppSettings(ffmpeg_path=bad_ff)

    # Write-time existence check happens in APIRouter.update_settings_payload
    from src.gui.api import APIError

    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    with pytest.raises(APIError) as exc_info:
        router.update_settings_payload({"ffmpeg_path": missing_ff})
    assert exc_info.value.status == 422

    # gemini_model and default_preset validation
    with pytest.raises(ValidationError):
        settings_store.AppSettings(gemini_model="   ")
    with pytest.raises(ValidationError):
        settings_store.AppSettings(default_preset="../escape")
