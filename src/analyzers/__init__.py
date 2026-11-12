"""AutoClip Signal Analysis Module."""

from src.analyzers.audio_analyzer import (
    compute_audio_rms_curve,
    compute_audio_rms_db,
    detect_energy_spikes,
)
from src.analyzers.signal_fusion import (
    analyze_and_fuse_signals,
    compute_composite_hype_score,
    fuse_multimodal_signals,
)
from src.analyzers.vad_detector import detect_speech_segments

__all__ = [
    "compute_audio_rms_db",
    "compute_audio_rms_curve",
    "detect_energy_spikes",
    "detect_speech_segments",
    "compute_composite_hype_score",
    "fuse_multimodal_signals",
    "analyze_and_fuse_signals",
]
