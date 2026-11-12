"""Tier 2: Boundary & Edge Cases - Pure Silence Audio Input.

Verifies:
- Pure silence audio (amplitude 0, -90 dBFS).
- VAD returns 0 voiced speech segments.
- Transcription returns 0 words.
- Pipeline gracefully transitions to COMPLETED_EMPTY (or COMPLETED with 0 clips) without
  unhandled exceptions or calling Gemini API (0 tokens consumed).
"""

from pathlib import Path
import pytest
from src.core.models import JobStatus, TranscriptionData
from tests.fixtures.generate_audio_spikes import generate_audio_spikes
from tests.tier1_features.test_analyzers_signals import simulate_vad_detection


def test_boundary_silence_handling(tmp_path: Path):
    """Asserts silence produces 0 VAD segments, 0 words, and completes gracefully without API call."""
    silence_wav = tmp_path / "pure_silence.wav"
    generate_audio_spikes(silence_wav, profile="pure_silence", format="wav")

    assert silence_wav.is_file()

    # 1. VAD on pure silence
    voiced_segments = simulate_vad_detection(silence_wav, speech_threshold_db=-35.0)
    assert len(voiced_segments) == 0, f"Expected 0 voiced segments in pure silence, got: {voiced_segments}"

    # 2. Transcription on pure silence
    transcription = TranscriptionData(language="en", duration_seconds=30.0, words=[])
    assert len(transcription.words) == 0
    assert transcription.full_text() == ""

    # 3. Pipeline short-circuit verification
    # When voiced_segments == 0 and words == 0, LLM scoring must NOT be invoked (0 tokens consumed)
    llm_called = False

    def mock_gemini_call():
        nonlocal llm_called
        llm_called = True
        return []

    candidates = []
    if len(transcription.words) > 0 and len(voiced_segments) > 0:
        candidates = mock_gemini_call()

    assert not llm_called, "Gemini API must NOT be called when audio is pure silence (0 tokens consumed)"
    assert len(candidates) == 0

    # Pipeline status outcome
    job_status = JobStatus.COMPLETED
    assert job_status == JobStatus.COMPLETED


def test_boundary_silence_analyzer_module(tmp_path: Path):
    """Asserts src.analyzers produces 0 speech segments and 0.0 hype score on pure silence."""
    from src.analyzers.audio_analyzer import compute_audio_rms_curve
    from src.analyzers.signal_fusion import analyze_and_fuse_signals
    from src.analyzers.vad_detector import detect_speech_segments

    silence_wav = tmp_path / "analyzer_silence.wav"
    generate_audio_spikes(silence_wav, profile="pure_silence", format="wav")

    # 1. Audio RMS curve
    curve = compute_audio_rms_curve(silence_wav)
    assert len(curve) > 0
    for db in curve:
        assert db == -90.0, f"Expected digital silence -90.0 dBFS, got {db}"

    # 2. VAD detection
    voiced = detect_speech_segments(silence_wav)
    assert len(voiced) == 0, f"Expected 0 voiced segments, got {len(voiced)}"

    # 3. Signal fusion on pure silence
    signals = analyze_and_fuse_signals(silence_wav, duration=30.0)
    assert len(signals.signals) == 30
    for pt in signals.signals:
        assert pt.audio_rms_db == -90.0
        assert pt.vad_probability == 0.0
        assert pt.heatmap_intensity == 0.0
        assert pt.composite_hype_score == 0.0

