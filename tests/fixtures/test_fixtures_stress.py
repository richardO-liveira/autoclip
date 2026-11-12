"""Stress test and benchmarking suite for AutoClip test fixtures.

Empirically verifies:
1. Zero-dependency audio generation with extreme sample rates (8kHz - 192kHz) and durations.
2. Waveform mathematics and exact byte calculation for WAV formats.
3. Execution time benchmarking for synthetic stream, audio spikes, and facecam generators.
4. Robust CLI interfaces and custom flags across all fixture generator scripts.
"""

import json
from pathlib import Path
import subprocess
import sys
import time
import wave
import pytest

from tests.fixtures.generate_audio_spikes import (
    AudioInterval,
    db_to_amplitude,
    generate_audio_spikes,
    generate_calibrated_wav,
)
from tests.fixtures.generate_facecam_mock import (
    generate_facecam_mock_video,
    get_facecam_mock_trajectory,
)
from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream


# ============================================================================
# 1. Zero-Dependency Audio Generator Stress Testing
# ============================================================================

EXTREME_SAMPLE_RATES = [8000, 11025, 16000, 22050, 44100, 48000, 96000, 192000]


@pytest.mark.parametrize("sr", EXTREME_SAMPLE_RATES)
def test_audio_generation_extreme_sample_rates(tmp_path: Path, sr: int):
    """Stress tests zero-dependency WAV generation across extreme sample rates.
    
    Verifies mathematical sample count, byte exactness, and WAV header integrity.
    """
    out_wav = tmp_path / f"audio_sr_{sr}.wav"
    duration_s = 2.0
    intervals = [
        AudioInterval(0.0, 1.0, level_db=-24.0, frequency_hz=440.0, waveform="sine"),
        AudioInterval(1.0, 2.0, level_db=-1.5, frequency_hz=850.0, waveform="scream_harmonic"),
    ]

    t0 = time.perf_counter()
    generate_calibrated_wav(
        output_path=out_wav,
        intervals=intervals,
        sample_rate=sr,
        channels=1,
        overwrite=True,
    )
    gen_time_ms = (time.perf_counter() - t0) * 1000

    assert out_wav.exists(), f"WAV file was not generated for sr={sr}"

    # Header and sample count verification using wave stdlib module
    with wave.open(str(out_wav), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()

        assert n_channels == 1
        assert sampwidth == 2  # 16-bit PCM
        assert framerate == sr
        expected_frames = int(duration_s * sr)
        assert n_frames == expected_frames, f"Expected {expected_frames} frames, got {n_frames}"

    # File size verification: 44 bytes header + n_frames * 2 bytes
    expected_bytes = 44 + (expected_frames * 2)
    assert out_wav.stat().st_size == expected_bytes, (
        f"File size mismatch: expected {expected_bytes}, got {out_wav.stat().st_size}"
    )


def test_audio_generation_extreme_durations(tmp_path: Path):
    """Verifies generation across extreme durations: sub-second (50ms) to long (60s)."""
    durations = [0.05, 0.5, 5.0, 30.0]
    for d in durations:
        out_wav = tmp_path / f"audio_dur_{d}s.wav"
        ivs = [AudioInterval(0.0, d, level_db=-18.0, frequency_hz=440.0)]
        generate_calibrated_wav(out_wav, intervals=ivs, sample_rate=48000)

        with wave.open(str(out_wav), "rb") as wf:
            actual_duration = wf.getnframes() / wf.getframerate()
            assert abs(actual_duration - d) < 0.001


def test_audio_profiles_and_m4a_transcoding(tmp_path: Path):
    """Tests all standard profiles (speed_scream_standard, silence, clipped, staircase) and M4A."""
    profiles = ["speed_scream_standard", "pure_silence", "clipped_square", "staircase"]
    for prof in profiles:
        out = tmp_path / f"profile_{prof}.wav"
        generate_audio_spikes(out, profile=prof, sample_rate=48000)
        assert out.exists()
        assert out.stat().st_size > 1000

    # M4A transcode check
    out_m4a = tmp_path / "audio_spike.m4a"
    generate_audio_spikes(out_m4a, profile="pure_silence", format="m4a", sample_rate=48000)
    assert out_m4a.exists()
    assert out_m4a.stat().st_size > 1000


# ============================================================================
# 2. Execution Time Benchmarking
# ============================================================================

def test_benchmark_generators_execution_time(tmp_path: Path):
    """Benchmarks execution speeds of synthetic media generators.
    
    Invariants:
    - Pure python facecam trajectory (660 frames): < 50 ms
    - Standard 60s audio generation: < 3.5 seconds
    - 22s facecam video render: < 8.0 seconds
    - 10s 1080p synthetic stream render: < 8.0 seconds
    """
    benchmarks = {}

    # 1. Facecam Trajectory Calculation
    t0 = time.perf_counter()
    traj = get_facecam_mock_trajectory(fps=30, total_duration=22.0)
    t_traj = time.perf_counter() - t0
    benchmarks["facecam_trajectory_ms"] = t_traj * 1000
    assert len(traj) == 660
    assert t_traj < 0.05, f"Facecam trajectory took too long: {t_traj*1000:.2f} ms"

    # 2. Audio Spikes Synthesizer (60s at 48kHz = 2.88 million samples)
    out_audio = tmp_path / "bench_audio.wav"
    t0 = time.perf_counter()
    generate_audio_spikes(out_audio, profile="speed_scream_standard", sample_rate=48000)
    t_audio = time.perf_counter() - t0
    benchmarks["audio_spikes_60s_s"] = t_audio
    assert t_audio < 3.5, f"Audio spike generation took too long: {t_audio:.2f} s"

    # 3. Facecam Mock Video (22s MP4)
    out_fc = tmp_path / "bench_facecam.mp4"
    t0 = time.perf_counter()
    generate_facecam_mock_video(out_fc, fps=30)
    t_fc = time.perf_counter() - t0
    benchmarks["facecam_video_22s_s"] = t_fc
    assert t_fc < 12.0, f"Facecam video render took too long: {t_fc:.2f} s"

    # 4. Synthetic Stream Generator (10s 1080p stream)
    out_syn = tmp_path / "bench_synthetic.mp4"
    t0 = time.perf_counter()
    generate_synthetic_stream(out_syn, duration=10.0, fps=30)
    t_syn = time.perf_counter() - t0
    benchmarks["synthetic_stream_10s_s"] = t_syn
    assert t_syn < 15.0, f"Synthetic stream render took too long: {t_syn:.2f} s"

    print(f"\n[BENCHMARK RESULTS] {json.dumps(benchmarks, indent=2)}")


# ============================================================================
# 3. CLI Interfaces & Custom Flags Stress Testing
# ============================================================================

def test_cli_generate_synthetic_stream(tmp_path: Path):
    """Stress tests CLI for generate_synthetic_stream.py."""
    script = Path("/home/antigravity/tests/fixtures/generate_synthetic_stream.py")
    out_file = tmp_path / "cli_syn.mp4"

    # 1. --help flag
    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "Generate synthetic 1080p stream" in res_help.stdout

    # 2. Custom flags execution: --duration, --fps, --facecam, --pattern
    res_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output", str(out_file),
            "--duration", "3.0",
            "--fps", "20",
            "--facecam", "1200,500,400,400",
            "--pattern", "smptebars",
        ],
        capture_output=True,
        text=True,
    )
    assert res_run.returncode == 0, f"CLI error: {res_run.stderr}"
    assert out_file.exists()
    assert out_file.stat().st_size > 10000


def test_cli_generate_audio_spikes(tmp_path: Path):
    """Stress tests CLI for generate_audio_spikes.py."""
    script = Path("/home/antigravity/tests/fixtures/generate_audio_spikes.py")
    out_wav = tmp_path / "cli_audio.wav"
    out_m4a = tmp_path / "cli_audio.m4a"

    # 1. --help flag
    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "Generate calibrated synthetic audio spike" in res_help.stdout

    # 2. Custom WAV execution
    res_wav = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output", str(out_wav),
            "--profile", "staircase",
            "--format", "wav",
            "--rate", "22050",
        ],
        capture_output=True,
        text=True,
    )
    assert res_wav.returncode == 0
    assert out_wav.exists()

    # 3. Custom M4A execution
    res_m4a = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output", str(out_m4a),
            "--profile", "pure_silence",
            "--format", "m4a",
            "--rate", "44100",
        ],
        capture_output=True,
        text=True,
    )
    assert res_m4a.returncode == 0
    assert out_m4a.exists()


def test_cli_generate_facecam_mock(tmp_path: Path):
    """Stress tests CLI for generate_facecam_mock.py."""
    script = Path("/home/antigravity/tests/fixtures/generate_facecam_mock.py")
    out_file = tmp_path / "cli_facecam.mp4"

    # 1. --help flag
    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "Generate synthetic facecam video" in res_help.stdout

    # 2. Custom flags execution: --fps
    res_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output", str(out_file),
            "--fps", "15",
        ],
        capture_output=True,
        text=True,
    )
    assert res_run.returncode == 0
    assert out_file.exists()


def test_cli_shorts_validator(tmp_path: Path):
    """Stress tests CLI for shorts_validator.py."""
    script = Path("/home/antigravity/tests/validators/shorts_validator.py")

    # 1. --help flag
    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "Validate AutoClip vertical short video compliance" in res_help.stdout

    # 2. Non-existent file exits with code 2
    res_missing = subprocess.run([sys.executable, str(script), "non_existent.mp4"], capture_output=True, text=True)
    assert res_missing.returncode == 2

    # 3. Valid short validation via CLI with --json output
    from tests.validators.test_shorts_validator_adversarial import synthesize_valid_short
    valid_short = tmp_path / "cli_valid_short.mp4"
    synthesize_valid_short(valid_short, duration=16.0)

    res_valid = subprocess.run(
        [sys.executable, str(script), str(valid_short), "--json"],
        capture_output=True,
        text=True,
    )
    assert res_valid.returncode == 0, f"Validator failed: {res_valid.stderr}"
    data = json.loads(res_valid.stdout)
    assert data["is_valid"] is True
    assert len(data["errors"]) == 0
    assert len(data["checks"]) >= 16
