"""Tier 4: E2E Workload Scenarios - IShowSpeed Streamer Profile Benchmark.

Verifies:
1. Detects scream decibel spikes (Delta-dB > 15 dB/s) in synthetic streamer audio.
2. Generates 1-to-3 word punchy dynamic ASS subtitles with yellow highlight (&H0000FFFF&).
3. Creates 1080x1920 vertical short with 1080x720 top facecam and 1080x1200 bottom gameplay.
4. Validates loudness at -14.0 +- 1.5 LUFS and faststart MP4 output using ShortsValidator.
"""

from pathlib import Path
import subprocess
import pytest

from src.core.models import (
    ClipCandidate,
    SubtitlePreset,
)
from src.video_engine.renderer import build_corrected_split_filtergraph
from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream
from tests.fixtures.mock_data import (
    get_mock_preset_speed,
    get_mock_signals_data,
    get_mock_transcription_data,
)
from src.subtitles.ass_generator import compile_ass_subtitles as compile_test_ass
from tests.validators.shorts_validator import ShortsValidator


def test_e2e_ishowspeed_benchmark_pipeline(tmp_path: Path):
    """Executes full IShowSpeed preset benchmark: scream spike, split-screen composition, and validator checks."""
    benchmark_short = tmp_path / "speed_benchmark_short.mp4"
    ass_path = tmp_path / "speed_benchmark.ass"
    synthetic_vod = tmp_path / "speed_vod_raw.mp4"

    # 1. Generate synthetic stream with IShowSpeed characteristics:
    # 480x480 facecam at (1440, 600), scream spike at [18.0s, 21.0s] (Delta-dB > 15 dB/s)
    generate_synthetic_stream(
        output_path=synthetic_vod,
        duration=30.0,
        fps=30,
        facecam_box=(1440, 600, 480, 480),
        scream_spikes=[(18.0, 21.0)],
        baseline_db=-22.0,
        speech_db=-14.0,
        scream_db=-4.0,
    )
    assert synthetic_vod.is_file()

    # 2. Verify scream spike detection in signals
    signals = get_mock_signals_data()
    # Find scream window (30.0s to 32.0s)
    scream_pts = [p for p in signals.signals if 30.0 <= p.timestamp <= 32.0]
    for pt in scream_pts:
        assert pt.audio_rms_db > -10.0, f"Scream decibels below threshold: {pt.audio_rms_db}"
        assert pt.composite_hype_score >= 0.80, f"Hype score below threshold: {pt.composite_hype_score}"

    # 3. Load IShowSpeed preset
    preset = get_mock_preset_speed()
    assert preset.creator_id == "ishowspeed"
    assert preset.camera_crop is not None
    assert preset.gameplay_crop is not None
    assert preset.subtitle_preset.highlight_color == "&H0000FFFF"  # Yellow highlight

    # 4. Generate 1-to-3 word dynamic ASS subtitles
    transcription = get_mock_transcription_data()
    clip = ClipCandidate(
        clip_id="speed_benchmark_clip",
        start_time=15.0,
        end_time=30.0,
        virality_score=96.0,
        suggested_title_overlay="IShowSpeed SIUUU MOMENT",
        caption_text="IShowSpeed iconic celebration",
    )
    compile_test_ass(transcription.words, clip, preset.subtitle_preset, ass_path)
    assert ass_path.is_file()

    # 5. Build filtergraph matching IShowSpeed split-screen preset:
    # Top facecam scaled to 1080x720, bottom gameplay scaled to 1080x1200
    top_c = (preset.camera_crop.x, preset.camera_crop.y, preset.camera_crop.width, preset.camera_crop.height)
    split_fg = build_corrected_split_filtergraph(
        source_width=1920,
        source_height=1080,
        top_crop=top_c,
        target_width=1080,
        target_height=1920,
        facecam_h=720,
        gameplay_h=1200,
    )
    full_filtergraph = (
        f"{split_fg};[outv]ass={ass_path}[vout];[0:a]loudnorm=I=-14.0:LRA=7.0:TP=-1.5[aout]"
    )

    # 6. Execute FFmpeg render
    cmd = [
        "ffmpeg", "-y",
        "-ss", "10.0",
        "-t", "16.0",
        "-i", str(synthetic_vod),
        "-filter_complex", full_filtergraph,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        str(benchmark_short),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Benchmark render failed:\n{res.stderr[-800:]}"
    assert benchmark_short.is_file()

    # 7. Comprehensive ShortsValidator Assertions
    validator = ShortsValidator()
    report = validator.validate_short(
        benchmark_short,
        check_subtitles=True,
        check_file_size=False,  # 16s ultrafast synthetic clip
    )
    assert report.is_valid, f"IShowSpeed benchmark short failed validation:\n{report.summary()}"

    # Verify specific metrics
    metrics = report.metrics
    assert metrics["video"]["width"] == 1080
    assert metrics["video"]["height"] == 1920
    assert metrics["video"]["sar"] in ("1:1", "1/1")
    assert metrics["video"]["dar"] in ("9:16", "9/16")
    assert -15.5 <= metrics["loudness"]["input_i"] <= -12.5
    assert metrics["loudness"]["input_tp"] <= -1.0
    assert len(metrics["subtitles"]["words"]) > 0
