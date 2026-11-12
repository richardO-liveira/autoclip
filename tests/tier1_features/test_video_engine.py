"""Tier 1: Feature Coverage - Video Engine Filtergraph & Render Tests.

Verifies:
1. Filtergraph mathematical correction: asserts crop=w=972:h=1080:x=474:y=0, scale=1080:1200,
   setsar=1:1, setdar=9/16 and never buggy crop=w=1080:h=1200.
2. FFmpeg split-screen render execution: runs full single-pass render on synthetic stream
   and verifies resulting 9:16 vertical MP4 passes ShortsValidator.
3. Loudnorm filter parameters: integrated loudness achieves -14.0 +- 1.5 LUFS and True Peak <= -1.0 dBTP.
"""

from pathlib import Path
import subprocess
import pytest

from src.core.models import (
    ClipCandidate,
    SubtitlePreset,
    TranscriptionWord,
)
from src.video_engine.renderer import build_corrected_split_filtergraph
from src.subtitles.ass_generator import compile_ass_subtitles as compile_test_ass
from tests.validators.shorts_validator import ShortsValidator, assert_valid_short


def test_filtergraph_mathematical_correction():
    """Asserts filtergraph for 1080p source contains crop 972x1080 and never buggy crop 1080x1200."""
    fg = build_corrected_split_filtergraph(
        source_width=1920,
        source_height=1080,
        top_crop=(1440, 600, 480, 480),
        target_width=1080,
        target_height=1920,
        facecam_h=720,
        gameplay_h=1200,
    )

    # Invariants verification
    assert "crop=w=972:h=1080:x=474:y=0" in fg, "Missing mathematically correct gameplay crop"
    assert "scale=1080:1200" in fg, "Missing gameplay scale to 1080x1200"
    assert "setsar=1:1" in fg, "Missing square pixel SAR 1:1"
    assert "setdar=9/16" in fg, "Missing vertical 9:16 DAR"
    assert "vstack=inputs=2" in fg, "Missing vstack layer combination"

    # Regression check: verify buggy crop is strictly absent
    assert "crop=w=1080:h=1200" not in fg, "Buggy crop 1080x1200 found; exceeds source height 1080!"
    assert "crop=1080:1200" not in fg, "Buggy crop 1080x1200 found!"


def test_ffmpeg_split_screen_render_execution(
    synthetic_stream_path: Path,
    mock_words: list[TranscriptionWord],
    tmp_path: Path,
):
    """Executes filtergraph against synthetic stream and validates resulting MP4 using ShortsValidator."""
    rendered_short = tmp_path / "test_split_render.mp4"
    ass_path = tmp_path / "subtitles.ass"

    # 1. Compile sample subtitles
    clip = ClipCandidate(
        clip_id="test_split_render",
        start_time=15.0,
        end_time=30.0,
        virality_score=95.0,
        suggested_title_overlay="SPEED CLIMAX",
        caption_text="Unbelievable clip",
    )
    preset = SubtitlePreset()
    compile_test_ass(mock_words, clip, preset, ass_path)

    # 2. Build filtergraph
    base_fg = build_corrected_split_filtergraph(
        source_width=1920,
        source_height=1080,
        top_crop=(1440, 600, 480, 480),
        target_width=1080,
        target_height=1920,
    )

    # Subtitle burn-in via libass and audio normalization via loudnorm
    full_filtergraph = f"{base_fg};[outv]ass={ass_path}[vout];[0:a]loudnorm=I=-14.0:LRA=7.0:TP=-1.5[aout]"

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        "10.0",
        "-t",
        "15.0",
        "-i",
        str(synthetic_stream_path),
        "-filter_complex",
        full_filtergraph,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(rendered_short),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"FFmpeg render failed:\n{res.stderr[-800:]}"
    assert rendered_short.is_file()

    # 3. Validate with ShortsValidator
    validator = ShortsValidator()
    report = validator.validate_short(
        rendered_short,
        check_subtitles=True,
        check_file_size=False,  # 15s ultrafast synthetic clip
    )
    assert report.is_valid, f"Rendered short failed validation:\n{report.summary()}"


def test_loudnorm_filter_parameters(synthetic_stream_path: Path, tmp_path: Path):
    """Asserts integrated loudness achieves -14.0 +- 1.5 LUFS and True Peak <= -1.0 dBTP."""
    loud_test_mp4 = tmp_path / "loudnorm_check.mp4"

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        "10.0",
        "-t",
        "15.0",
        "-i",
        str(synthetic_stream_path),
        "-filter_complex",
        "[0:v]scale=1080:1920,setsar=1:1,setdar=9/16[v];[0:a]loudnorm=I=-14.0:LRA=7.0:TP=-1.5[a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(loud_test_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0

    validator = ShortsValidator()
    input_i, input_tp, input_lra = validator.measure_audio_loudness(loud_test_mp4)

    # Invariants verification
    assert -15.5 <= input_i <= -12.5, (
        f"Loudness {input_i:.2f} LUFS outside target range [-15.5, -12.5]"
    )
    assert input_tp <= -1.0, f"True Peak {input_tp:.2f} dBTP exceeds limit -1.0 dBTP"
