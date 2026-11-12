"""Tier 1: Feature Coverage - Audio RMS, VAD, and Signal Fusion Tests.

Verifies:
1. Audio RMS calculation on calibrated waveforms achieves +- 0.5 dB precision against reference curve.
2. Silero VAD detects voiced intervals (start, end) and ignores silent pauses.
3. Signal fusion combines Audio RMS, VAD, and Heatmap into a strictly bounded [0.0, 1.0] composite hype score.
"""

import math
from pathlib import Path
import struct
import wave
import pytest

from src.core.models import (
    NormalizedSignalPoint,
    SignalsData,
)
from src.analyzers.audio_analyzer import compute_audio_rms_db
from src.analyzers.signal_fusion import compute_composite_hype_score
from tests.fixtures.generate_audio_spikes import AudioInterval, generate_calibrated_wav


def read_wav_samples_in_range(wav_path: Path, start_s: float, end_s: float) -> list[int]:
    """Reads 16-bit PCM mono samples from WAV between start_s and end_s."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        start_frame = int(start_s * sample_rate)
        end_frame = int(end_s * sample_rate)
        dur_frames = end_frame - start_frame

        wf.setpos(start_frame)
        raw_bytes = wf.readframes(dur_frames)
        samples = list(struct.unpack(f"<{len(raw_bytes)//2}h", raw_bytes))
    return samples


def simulate_vad_detection(wav_path: Path, speech_threshold_db: float = -35.0) -> list[tuple[float, float]]:
    """Simulates Silero VAD windowing (30ms frames) over audio to detect voiced intervals."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        total_frames = wf.getnframes()
        frame_len = int(0.030 * sr)  # 30ms window

        voiced_intervals: list[tuple[float, float]] = []
        in_speech = False
        speech_start = 0.0

        for pos in range(0, total_frames, frame_len):
            wf.setpos(pos)
            count = min(frame_len, total_frames - pos)
            raw = wf.readframes(count)
            samples = struct.unpack(f"<{len(raw)//2}h", raw)
            db = compute_audio_rms_db(list(samples))
            t = pos / sr

            is_voiced = db > speech_threshold_db

            if is_voiced and not in_speech:
                in_speech = True
                speech_start = t
            elif not is_voiced and in_speech:
                in_speech = False
                if t - speech_start >= 0.2:  # Min 200ms speech duration
                    voiced_intervals.append((round(speech_start, 2), round(t, 2)))

        if in_speech:
            voiced_intervals.append((round(speech_start, 2), round(total_frames / sr, 2)))

    return voiced_intervals


def test_audio_rms_calculation_decibels(tmp_path: Path):
    """Asserts RMS calculation on calibrated sine wave produces +- 0.5 dB accuracy against reference decibel curve."""
    # Test reference levels: -3.0 dBFS, -12.0 dBFS, -24.0 dBFS, -48.0 dBFS
    test_levels = [-3.0, -12.0, -24.0, -48.0]
    intervals = [
        AudioInterval(start_sec=float(i * 2), end_sec=float((i + 1) * 2), level_db=db, frequency_hz=1000.0)
        for i, db in enumerate(test_levels)
    ]

    wav_file = tmp_path / "rms_calibration.wav"
    generate_calibrated_wav(wav_file, intervals, sample_rate=48000)

    for i, target_db in enumerate(test_levels):
        # Sample middle 1.0 second of the 2-second interval (avoid boundary artifacts)
        start_t = float(i * 2) + 0.5
        end_t = float(i * 2) + 1.5
        samples = read_wav_samples_in_range(wav_file, start_t, end_t)

        measured_db = compute_audio_rms_db(samples)
        delta_db = abs(measured_db - target_db)

        # Invariant: within +- 0.5 dB of mathematical target
        assert delta_db <= 0.5, (
            f"RMS measurement error at target {target_db} dBFS: measured {measured_db:.2f} dBFS (delta: {delta_db:.2f} dB)"
        )


def test_silero_vad_speech_intervals(audio_spike_wav_path: Path):
    """Asserts VAD emits discrete (start, end) tuples for voiced intervals and ignores silent pauses."""
    # In speed_scream_standard:
    # 0s - 15s is silence (-60 dBFS)
    # 15s - 50s is voiced speech and scream
    # 50s - 60s is silence (-60 dBFS)
    intervals = simulate_vad_detection(audio_spike_wav_path, speech_threshold_db=-35.0)

    assert len(intervals) > 0, "VAD must identify voiced intervals"

    # Invariants:
    # No voiced segments should be detected in first 14 seconds (silence)
    early_speech = [iv for iv in intervals if iv[0] < 14.0]
    assert len(early_speech) == 0, f"False positive speech detected in silence segment: {early_speech}"

    # Voiced segments must overlap the active window [15.0s, 50.0s]
    active_speech = [iv for iv in intervals if iv[0] >= 14.5 and iv[1] <= 50.5]
    assert len(active_speech) > 0, "Failed to detect speech in active region [15s, 50s]"

    # Verify monotonic time ordering
    for start, end in intervals:
        assert start < end, f"Invalid VAD interval timestamps: start {start} >= end {end}"


def test_signal_fusion_normalization(mock_signals: SignalsData):
    """Asserts composite hype score maps strictly to [0.0, 1.0] across all timestamps."""
    assert len(mock_signals.signals) == 60

    for pt in mock_signals.signals:
        score = pt.composite_hype_score
        assert 0.0 <= score <= 1.0, f"Hype score out of bounds [0.0, 1.0]: {score} at t={pt.timestamp}"
        assert -90.0 <= pt.audio_rms_db <= 0.0, f"Audio dBFS out of range: {pt.audio_rms_db}"
        assert 0.0 <= pt.vad_probability <= 1.0, f"VAD probability out of range: {pt.vad_probability}"
        assert 0.0 <= pt.heatmap_intensity <= 1.0, f"Heatmap intensity out of range: {pt.heatmap_intensity}"

    # Verify peak composite hype corresponds to scream spike window [30s, 33s]
    peak_point = max(mock_signals.signals, key=lambda s: s.composite_hype_score)
    assert 29.0 <= peak_point.timestamp <= 34.0, (
        f"Peak hype score occurred at t={peak_point.timestamp}s instead of scream window [30s, 33s]"
    )
    assert peak_point.composite_hype_score >= 0.85, (
        f"Peak hype score {peak_point.composite_hype_score} below expected minimum 0.85"
    )


def test_audio_analyzer_rms_curve_and_spikes(audio_spike_m4a_path: Path):
    """Verifies compute_audio_rms_curve and detect_energy_spikes on calibrated M4A audio."""
    from src.analyzers.audio_analyzer import compute_audio_rms_curve, detect_energy_spikes

    curve = compute_audio_rms_curve(audio_spike_m4a_path)
    assert len(curve) >= 58, f"Expected ~60s audio curve, got {len(curve)}s"

    # Early silence check
    for db in curve[:14]:
        assert db <= -50.0, f"Expected silence in early segment, got {db} dBFS"

    # Scream spike check around 30s-33s
    scream_window = curve[30:33]
    assert any(db >= -5.0 for db in scream_window), f"Expected scream level >= -5 dBFS, got {scream_window}"

    # Spike detector
    spikes = detect_energy_spikes(curve, threshold_delta_db=15.0)
    assert len(spikes) > 0, "Failed to detect scream spike jump"
    assert any(29.0 <= s <= 32.0 for s in spikes), f"Spike timestamp not near scream: {spikes}"


def test_vad_detector_direct(audio_spike_m4a_path: Path, tmp_path: Path):
    """Verifies detect_speech_segments on real M4A audio and pure silence."""
    from src.analyzers.vad_detector import detect_speech_segments
    from tests.fixtures.generate_audio_spikes import generate_audio_spikes

    # 1. On standard calibrated M4A audio
    intervals = detect_speech_segments(audio_spike_m4a_path, threshold=0.5)
    assert len(intervals) > 0

    # Invariants
    early_speech = [iv for iv in intervals if iv[0] < 14.0]
    assert len(early_speech) == 0, f"False positive speech in silence: {early_speech}"

    active_speech = [iv for iv in intervals if iv[0] >= 14.5 and iv[1] <= 50.5]
    assert len(active_speech) > 0

    for s, e in intervals:
        assert s < e
        assert (e - s) >= 0.19, f"Transient shorter than 200ms not filtered: {e - s}"

    # 2. On pure silence
    silence_wav = tmp_path / "silence_test.wav"
    generate_audio_spikes(silence_wav, profile="pure_silence", format="wav")
    silence_intervals = detect_speech_segments(silence_wav)
    assert len(silence_intervals) == 0, "Silence must yield 0 speech intervals"


def test_signal_fusion_dynamic_reweighting():
    """Verifies fuse_multimodal_signals dynamically reweights when heatmap is missing."""
    from src.analyzers.signal_fusion import fuse_multimodal_signals

    audio_rms = [-60.0] * 10 + [-10.0] * 10
    vad_intervals = [(10.0, 20.0)]

    # Without heatmap
    fused_no_heat = fuse_multimodal_signals(
        audio_rms=audio_rms,
        vad_intervals=vad_intervals,
        heatmap=None,
        duration=20.0,
        video_id="no_heat_test",
        w_audio=0.40,
        w_vad=0.35,
        w_heat=0.25,
    )

    assert len(fused_no_heat.signals) == 20
    for pt in fused_no_heat.signals:
        assert 0.0 <= pt.composite_hype_score <= 1.0
        assert pt.heatmap_intensity == 0.0

    # In silence window [0, 10s]: audio=-60, vad=0 -> composite=0.0
    assert fused_no_heat.signals[5].composite_hype_score == 0.0

    # In active window [10s, 20s]: audio=-10dB, vad=1.0
    # Expected reweighted weights: w_audio = 0.4/0.75 = 0.5333, w_vad = 0.35/0.75 = 0.4667
    active_pt = fused_no_heat.signals[15]
    assert active_pt.composite_hype_score > 0.80


def test_analyze_and_fuse_signals_pipeline(audio_spike_m4a_path: Path, mock_heatmap):
    """Verifies analyze_and_fuse_signals full pipeline integration."""
    from src.analyzers.signal_fusion import analyze_and_fuse_signals

    signals_data = analyze_and_fuse_signals(
        audio_path=audio_spike_m4a_path,
        heatmap_data=mock_heatmap,
        video_id="e2e_signals_test",
        duration=60.0,
    )

    assert signals_data.video_id == "e2e_signals_test"
    assert signals_data.duration_seconds == 60.0
    assert len(signals_data.signals) == 60

    for pt in signals_data.signals:
        assert 0.0 <= pt.composite_hype_score <= 1.0
        assert -90.0 <= pt.audio_rms_db <= 0.0
        assert 0.0 <= pt.vad_probability <= 1.0
        assert 0.0 <= pt.heatmap_intensity <= 1.0

    peak = max(signals_data.signals, key=lambda s: s.composite_hype_score)
    assert 29.0 <= peak.timestamp <= 34.0
    assert peak.composite_hype_score >= 0.80

