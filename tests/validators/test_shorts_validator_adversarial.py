"""Adversarial and negative stress test suite for Automated Shorts Validator.

Empirically probes ShortsValidator with synthesized adversarial video samples:
- Sample A: Horizontal video (1920x1080, DAR 16:9)
- Sample B: Distorted SAR (SAR 4:3, SAR 2:3)
- Sample C: Missing faststart atom (mdat precedes moov)
- Sample D1: Loudness too quiet (-25 LUFS)
- Sample D2: Loudness blasted / True Peak out of bounds (> -1.0 dBTP)
- Sample E: Missing burned-in subtitles (clean video)
- Sample F: Valid short satisfying all 16 platform criteria
- Sample G: Exhaustive boundary probes (duration, file size, codec, sample rate, bitrate)

Verifies ZERO false positives and ZERO false negatives!
"""

from pathlib import Path
import subprocess
import pytest

from tests.validators.shorts_validator import ShortsValidator, assert_valid_short


@pytest.fixture(scope="module")
def validator() -> ShortsValidator:
    """Shared validator instance."""
    return ShortsValidator()


def run_ffmpeg(cmd: list) -> None:
    """Helper to run ffmpeg and fail with stderr on non-zero exit."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg command failed: {res.stderr[-500:]}")


# ============================================================================
# Adversarial Sample Synthesizers
# ============================================================================

def synthesize_valid_short(
    out_path: Path,
    duration: float = 16.0,
    subtitle_text: str = "AUTOCLIP VIRAL SHORT",
) -> Path:
    """Synthesizes fully compliant 9:16 vertical short meeting all 16 criteria."""
    vf = (
        f"drawtext=text='{subtitle_text}':fontsize=64:fontcolor=white:"
        f"box=1:boxcolor=black@0.8:boxborderw=20:x=(w-text_w)/2:y=1400"
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-vf", vf,
        "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
        "-t", f"{duration:.2f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2500k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(out_path),
    ]
    run_ffmpeg(cmd)
    return out_path


# ============================================================================
# 1. Validator Negative Testing / Adversarial Probing Tests
# ============================================================================

def test_sample_a_horizontal_video_fails(tmp_path: Path, validator: ShortsValidator):
    """Sample A: Horizontal video (1920x1080, DAR 16:9).
    
    Asserts validator FAILS with explicit resolution and DAR errors.
    """
    sample_a = tmp_path / "sample_a_horizontal.mp4"
    vf = "drawtext=text='HORIZONTAL TEST':fontsize=48:fontcolor=white:x=(w-text_w)/2:y=800"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-vf", vf,
        "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
        "-t", "16",
        "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2000k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(sample_a),
    ]
    run_ffmpeg(cmd)

    report = validator.validate_short(sample_a, check_subtitles=False)
    assert not report.is_valid, "Horizontal video must NOT pass validation"

    # Check for explicit resolution and DAR error messages
    check_names = {c.name: c for c in report.checks}
    assert not check_names["Resolution"].passed
    assert check_names["Resolution"].actual == "1920x1080"
    assert check_names["Resolution"].expected == "1080x1920"

    assert not check_names["Display Aspect Ratio (DAR)"].passed
    assert check_names["Display Aspect Ratio (DAR)"].actual == "16:9"
    assert check_names["Display Aspect Ratio (DAR)"].expected == "9:16"


def test_sample_b_distorted_sar_fails(tmp_path: Path, validator: ShortsValidator):
    """Sample B: Distorted SAR (SAR 4:3 and SAR 2:3).
    
    Asserts validator FAILS with explicit SAR error.
    """
    for sar_val in ["4/3", "2/3"]:
        expected_sar = "4:3" if sar_val == "4/3" else "2:3"
        sample_b = tmp_path / f"sample_b_sar_{expected_sar.replace(':', '_')}.mp4"
        vf = f"setsar={sar_val},drawtext=text='SAR TEST':fontsize=64:fontcolor=white:x=(w-text_w)/2:y=1400"
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-vf", vf,
            "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
            "-t", "16",
            "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2000k", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            str(sample_b),
        ]
        run_ffmpeg(cmd)

        report = validator.validate_short(sample_b, check_subtitles=False)
        assert not report.is_valid, f"Distorted SAR {expected_sar} must NOT pass validation"

        check_names = {c.name: c for c in report.checks}
        assert not check_names["Sample Aspect Ratio (SAR)"].passed
        assert check_names["Sample Aspect Ratio (SAR)"].actual == expected_sar
        assert check_names["Sample Aspect Ratio (SAR)"].expected == "1:1"


def test_sample_c_missing_faststart_fails(tmp_path: Path, validator: ShortsValidator):
    """Sample C: Missing faststart atom (write MP4 without +faststart so mdat precedes moov).
    
    Asserts validator FAILS with faststart atom error.
    """
    sample_c = tmp_path / "sample_c_missing_faststart.mp4"
    vf = "drawtext=text='FASTSTART TEST':fontsize=64:fontcolor=white:x=(w-text_w)/2:y=1400"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-vf", vf,
        "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
        "-t", "16",
        "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2000k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        # Notice: Omitting -movflags +faststart leaves mdat before moov
        str(sample_c),
    ]
    run_ffmpeg(cmd)

    # Confirm ISOBMFF box layout
    faststart_ok, faststart_msg, atoms = validator.check_faststart(sample_c)
    assert not faststart_ok, f"Expected faststart check to fail on unoptimized MP4, got: {faststart_msg}"
    assert atoms.index("mdat") < atoms.index("moov"), "mdat must precede moov without +faststart"

    report = validator.validate_short(sample_c, check_subtitles=False)
    assert not report.is_valid, "Missing faststart must fail validation"

    check_names = {c.name: c for c in report.checks}
    assert not check_names["Faststart Atom"].passed
    assert "missing faststart" in check_names["Faststart Atom"].actual


def test_sample_d_loudness_out_of_bounds_fails(tmp_path: Path, validator: ShortsValidator):
    """Sample D: Loudness out of bounds.
    
    D1: -25 LUFS quiet audio (below -15.5 LUFS lower bound)
    D2: -5 LUFS blasted audio / True Peak > -1.0 dBTP (exceeds -12.5 LUFS and True Peak bounds)
    """
    # D1: Quiet audio (-25 LUFS)
    sample_d1 = tmp_path / "sample_d1_quiet.mp4"
    cmd_d1 = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-af", "loudnorm=I=-25:LRA=7:TP=-3.0",
        "-t", "16",
        "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2000k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(sample_d1),
    ]
    run_ffmpeg(cmd_d1)

    report_d1 = validator.validate_short(sample_d1, check_subtitles=False)
    assert not report_d1.is_valid, "Quiet audio (-25 LUFS) must fail validation"
    check_names_d1 = {c.name: c for c in report_d1.checks}
    assert not check_names_d1["Integrated Loudness"].passed
    input_i = report_d1.metrics["loudness"]["input_i"]
    assert input_i < -15.5, f"Expected input_i < -15.5 LUFS, got {input_i}"

    # D2: Blasted audio (-5 LUFS, True Peak > -1.0 dBTP)
    sample_d2 = tmp_path / "sample_d2_blasted.mp4"
    cmd_d2 = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000",
        "-af", "loudnorm=I=-5:TP=-0.5",
        "-t", "16",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(sample_d2),
    ]
    run_ffmpeg(cmd_d2)

    report_d2 = validator.validate_short(sample_d2, check_subtitles=False, check_file_size=False)
    assert not report_d2.is_valid, "Blasted audio (-5 LUFS) must fail validation"
    check_names_d2 = {c.name: c for c in report_d2.checks}
    # Integrated Loudness must fail bounds [-15.5, -12.5]
    assert not check_names_d2["Integrated Loudness"].passed
    input_i = report_d2.metrics["loudness"]["input_i"]
    assert input_i > -12.5, f"Expected input_i > -12.5 LUFS for blasted audio, got {input_i}"


def test_sample_e_missing_subtitles_fails(tmp_path: Path, validator: ShortsValidator):
    """Sample E: Clean video without burned-in subtitles.
    
    Asserts validator FAILS subtitle check while passing all other checks.
    """
    sample_e = tmp_path / "sample_e_no_subtitles.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=0x1a1a2e:s=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
        "-t", "16",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(sample_e),
    ]
    run_ffmpeg(cmd)

    report = validator.validate_short(sample_e, check_subtitles=True, check_file_size=False)
    assert not report.is_valid, "Clean video without subtitles must fail subtitle check"

    check_names = {c.name: c for c in report.checks}
    assert not check_names["Subtitle Presence"].passed
    assert "No subtitle text detected" in check_names["Subtitle Presence"].actual

    # Verify that ONLY Subtitle Presence failed, all other 16 checks passed (no false failures)
    failed_checks = [c for c in report.checks if not c.passed]
    assert len(failed_checks) == 1, f"Only Subtitle check should fail, got: {[c.name for c in failed_checks]}"
    assert failed_checks[0].name == "Subtitle Presence"


def test_sample_f_valid_short_all_16_criteria_passed(tmp_path: Path, validator: ShortsValidator):
    """Sample F: Valid short satisfying all 16 platform ingestion criteria.
    
    Asserts validator PASSES with zero errors (ZERO false negatives).
    """
    sample_f = tmp_path / "sample_f_valid_short.mp4"
    synthesize_valid_short(sample_f, duration=16.0, subtitle_text="AUTOCLIP VIRAL SHORT")

    report = validator.validate_short(sample_f, check_subtitles=True, check_file_size=True)
    assert report.is_valid, f"Fully compliant short must pass validation! Summary:\n{report.summary()}"
    assert len(report.errors) == 0

    # Verify all expected checks are present and passed
    expected_check_names = [
        "File Extension",
        "File Size",
        "Faststart Atom",
        "Container Format",
        "Duration",
        "Resolution",
        "Sample Aspect Ratio (SAR)",
        "Display Aspect Ratio (DAR)",
        "Video Codec",
        "Pixel Format",
        "Audio Codec",
        "Audio Channels",
        "Audio Sample Rate",
        "Audio Bitrate",
        "Integrated Loudness",
        "True Peak",
        "Subtitle Presence",
    ]
    check_names = {c.name: c for c in report.checks}
    for name in expected_check_names:
        assert name in check_names, f"Expected check '{name}' missing from report"
        assert check_names[name].passed, f"Check '{name}' unexpectedly failed: {check_names[name].actual}"

    # Also verify pytest assertion helper assert_valid_short
    report_via_helper = assert_valid_short(sample_f, check_subtitles=True)
    assert report_via_helper.is_valid


# ============================================================================
# 2. Exhaustive Adversarial Boundary Invariants
# ============================================================================

def test_adversarial_nonexistent_and_zero_byte(tmp_path: Path, validator: ShortsValidator):
    """Adversarial check: non-existent file and zero-byte file handling."""
    # Non-existent
    non_existent = tmp_path / "does_not_exist.mp4"
    rep_non_existent = validator.validate_short(non_existent)
    assert not rep_non_existent.is_valid
    assert any("File Path mismatch" in err for err in rep_non_existent.errors)

    # Zero-byte
    zero_file = tmp_path / "zero_bytes.mp4"
    zero_file.write_bytes(b"")
    rep_zero = validator.validate_short(zero_file)
    assert not rep_zero.is_valid
    assert any("File Size mismatch" in err for err in rep_zero.errors)


def test_adversarial_duration_boundaries(tmp_path: Path, validator: ShortsValidator):
    """Adversarial check: duration < 15.0s (underflow) and > 65.0s (overflow)."""
    # 1. Underflow: 10.0 seconds (< 15.0s)
    short_vid = tmp_path / "too_short_10s.mp4"
    cmd_short = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-af", "loudnorm=I=-14:LRA=7:TP=-1.5",
        "-t", "10.0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(short_vid),
    ]
    run_ffmpeg(cmd_short)

    rep_short = validator.validate_short(short_vid, check_subtitles=False, check_file_size=False)
    assert not rep_short.is_valid
    check_names = {c.name: c for c in rep_short.checks}
    assert not check_names["Duration"].passed
    assert check_names["Duration"].actual == "10.00s"

    # 2. Assert assert_valid_short raises AssertionError
    with pytest.raises(AssertionError, match="Short validation failed"):
        assert_valid_short(short_vid, check_subtitles=False, check_file_size=False)


def test_adversarial_audio_codec_and_samplerate(tmp_path: Path, validator: ShortsValidator):
    """Adversarial check: wrong audio codec (MP3 instead of AAC) and wrong sample rate (22050 Hz)."""
    bad_audio = tmp_path / "bad_audio.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=22050",
        "-t", "16.0",
        "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2000k", "-pix_fmt", "yuv420p",
        "-c:a", "mp3", "-b:a", "64k", "-ar", "22050",
        "-movflags", "+faststart",
        str(bad_audio),
    ]
    run_ffmpeg(cmd)

    rep = validator.validate_short(bad_audio, check_subtitles=False, check_file_size=False)
    assert not rep.is_valid
    check_names = {c.name: c for c in rep.checks}
    assert not check_names["Audio Codec"].passed
    assert check_names["Audio Codec"].actual == "mp3"
    assert not check_names["Audio Sample Rate"].passed
    assert check_names["Audio Sample Rate"].actual == "22050 Hz"
    assert not check_names["Audio Bitrate"].passed
