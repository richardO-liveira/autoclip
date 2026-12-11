"""Tests for config path discovery, built-in vs user presets, fonts, and secret redaction."""

import pytest

from src.core.config import bundled_fonts_dir, discover_ffmpeg, get_paths
from src.core.models import CreatorPreset, LayoutMode
from src.core.presets import (
    delete_preset,
    is_builtin_preset,
    is_user_preset,
    list_presets,
    load_preset,
    sanitize_preset_name,
    save_preset,
)
from src.core.security import mask_secrets


def test_bundled_fonts_and_ffmpeg_discovery():
    fdir = bundled_fonts_dir()
    assert (fdir / "Montserrat-ExtraBold.ttf").is_file()
    assert (fdir / "OFL.txt").is_file()

    ff, fp = discover_ffmpeg()
    assert ff and fp


def test_presets_merge_override_and_restore(isolated_app_env):
    names = list_presets()
    assert names == ["default"]
    assert "ishowspeed" not in names
    assert is_builtin_preset("default") is True
    assert is_user_preset("default") is False
    with pytest.raises(ValueError):
        delete_preset("default")

    # Override built-in default preset cleanly in user directory (Auto Director v2 keeps subtitle edits)
    orig = load_preset("default")
    custom = orig.model_copy(
        update={
            "subtitle_preset": orig.subtitle_preset.model_copy(update={"font_size": 62}),
            "min_virality_score": 82.0,
        }
    )
    save_preset(custom)
    assert is_user_preset("default") is True
    assert load_preset("default").subtitle_preset.font_size == 62

    # Deleting override restores built-in without losing it
    assert delete_preset("default") is True
    assert is_user_preset("default") is False
    assert load_preset("default").subtitle_preset.font_size == orig.subtitle_preset.font_size

    # Pure user preset lifecycle
    mine = CreatorPreset(
        creator_id="canal_teste",
        name="Canal Teste",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
    )
    save_preset(mine)
    assert "canal_teste" in list_presets()
    assert delete_preset("canal_teste") is True
    assert "canal_teste" not in list_presets()


def test_preset_name_traversal_blocked():
    with pytest.raises(ValueError):
        sanitize_preset_name("../escape")
    with pytest.raises(ValueError):
        sanitize_preset_name("bad/name")


def test_mask_secrets_redacts_api_keys_and_tokens():
    sample = (
        "Failed GET https://api.example.com?key=AIzaSySecret1234567890ABCDEFGHIJKLMNO "
        "Bearer eyJhbGciOiJIUzI1NiJ9_secret_token"
    )
    masked = mask_secrets(sample)
    assert "AIzaSySecret1234567890" not in masked
    assert "eyJhbGciOiJIUzI1NiJ9" not in masked
    assert "[MASKED" in masked


def test_isolated_paths_point_to_temp(isolated_app_env):
    paths = get_paths()
    assert paths.data_dir == isolated_app_env["app_dir"]
    assert paths.output_dir == isolated_app_env["output_dir"]
