"""Tier 2: Boundary & Edge Cases - White Noise and 0 dBFS Clipped Audio.

Verifies:
- 100% clipped square wave / full scale white noise (0 dBFS).
- Audio energy analyzer clamps decibels cleanly without inf, -inf, or NaN.
- Signal normalizer clamps score cleanly to 1.0 without overflow.
"""

import math
from pathlib import Path
import pytest
from src.analyzers.audio_analyzer import compute_audio_rms_db
from src.analyzers.signal_fusion import compute_composite_hype_score
from tests.fixtures.generate_audio_spikes import generate_audio_spikes
from tests.tier1_features.test_analyzers_signals import read_wav_samples_in_range


def test_boundary_clipped_audio_0dbfs(tmp_path: Path):
    """Asserts clipped square wave produces cleanly clamped 0 dBFS and composite hype 1.0."""
    square_wav = tmp_path / "clipped_square.wav"
    generate_audio_spikes(square_wav, profile="clipped_square", format="wav")

    # Read samples from middle of 10s audio
    samples = read_wav_samples_in_range(square_wav, 2.0, 8.0)
    assert len(samples) > 0

    # Calculate decibels
    db = compute_audio_rms_db(samples)

    # Invariants verification
    assert not math.isnan(db), "RMS calculation returned NaN on clipped audio"
    assert not math.isinf(db), "RMS calculation returned inf on clipped audio"
    assert -0.5 <= db <= 0.0, f"Expected 0 dBFS clipped level, got {db:.2f} dBFS"

    # Verify signal normalizer
    hype_score = compute_composite_hype_score(
        audio_rms_db=db,
        vad_probability=1.0,
        heatmap_intensity=1.0,
    )
    assert not math.isnan(hype_score)
    assert not math.isinf(hype_score)
    assert hype_score == 1.0, f"Expected clamped 1.0 composite hype, got {hype_score}"


def test_boundary_zero_amplitude_silence_clamps_to_minus_90():
    """Asserts digital zero amplitude does not divide by zero and clamps to -90.0 dBFS."""
    zero_samples = [0] * 48000
    db = compute_audio_rms_db(zero_samples)

    assert not math.isnan(db)
    assert not math.isinf(db)
    assert db == -90.0, f"Expected digital zero to clamp to -90.0 dBFS, got {db}"

    hype_score = compute_composite_hype_score(
        audio_rms_db=db,
        vad_probability=0.0,
        heatmap_intensity=0.0,
    )
    assert hype_score == 0.0, f"Expected 0.0 hype score for pure silence, got {hype_score}"


def test_boundary_clipped_audio_analyzer_module(tmp_path: Path):
    """Asserts compute_audio_rms_curve and fuse_multimodal_signals cleanly handle 0 dBFS clipped square wave."""
    from src.analyzers.audio_analyzer import compute_audio_rms_curve
    from src.analyzers.signal_fusion import fuse_multimodal_signals

    square_wav = tmp_path / "square_analyzer.wav"
    generate_audio_spikes(square_wav, profile="clipped_square", format="wav")

    curve = compute_audio_rms_curve(square_wav)
    assert len(curve) > 0

    for db in curve:
        assert not math.isnan(db)
        assert not math.isinf(db)
        assert -0.5 <= db <= 0.0, f"Expected 0 dBFS clipped level, got {db}"

    # Fuse with full VAD and heatmap
    fused = fuse_multimodal_signals(
        audio_rms=curve,
        vad_intervals=[(0.0, 10.0)],
        heatmap=[{"timestamp": 5.0, "intensity": 1.0}],
        duration=10.0,
    )

    for pt in fused.signals:
        assert not math.isnan(pt.composite_hype_score)
        assert not math.isinf(pt.composite_hype_score)
        assert pt.composite_hype_score == 1.0

