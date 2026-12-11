"""Audio Energy & Decibel RMS Analyzer for AutoClip.

Computes chunked per-second calibrated dBFS curves adhering to AES17 broadcast standards.
Features streaming decoding via FFmpeg PCM pipe to guarantee < 350MB RAM footprint
for streams of arbitrary length.
"""

import math
from pathlib import Path
import subprocess  # Retained for test monkeypatch compatibility on audio_analyzer.subprocess
from typing import List, Optional, Sequence, Union

import numpy as np

from src.analyzers.pcm_stream import stream_ffmpeg_pcm_chunks


def compute_audio_rms_db(
    pcm_samples: Union[Sequence[int], np.ndarray],
    max_amplitude: int = 32767,
    aes17: bool = True,
) -> float:
    """Calculate RMS decibels relative to full scale (dBFS) for 16-bit PCM samples.

    AES17 standard references 0 dBFS to a full-scale sine wave (max_amplitude / sqrt(2)).
    Clamps pure digital silence to -90.0 dBFS and handles 0 dBFS clipped signals cleanly.

    Args:
        pcm_samples: 16-bit integer PCM audio samples.
        max_amplitude: Maximum peak amplitude for 16-bit signed audio (32767).
        aes17: Whether to use AES17 standard (sine peak = 0 dBFS).

    Returns:
        Decibel value clamped strictly to [-90.0, 0.0] dBFS.
    """
    if max_amplitude <= 0:
        raise ValueError(f"max_amplitude must be positive, got {max_amplitude}")
    if len(pcm_samples) == 0:
        return -90.0

    if isinstance(pcm_samples, np.ndarray):
        if pcm_samples.dtype != np.float64:
            arr = pcm_samples.astype(np.float64)
        else:
            arr = pcm_samples
        mean_sq = float(np.mean(arr ** 2))
    else:
        # Sequence of integers
        sum_sq = sum(s * s for s in pcm_samples)
        mean_sq = sum_sq / len(pcm_samples)

    if math.isnan(mean_sq) or mean_sq <= 1e-18:
        return -90.0

    rms = math.sqrt(mean_sq)
    if rms <= 1e-9:
        return -90.0

    ref = (max_amplitude / math.sqrt(2.0)) if aes17 else float(max_amplitude)
    ratio = rms / ref
    if ratio <= 0.0:
        return -90.0

    db = 20.0 * math.log10(ratio)
    if math.isnan(db) or math.isinf(db):
        return -90.0 if math.isinf(db) and db < 0 else 0.0

    # Strict clamp to [-90.0, 0.0] dBFS
    return max(-90.0, min(0.0, round(db, 2)))


def compute_audio_rms_curve(
    audio_path: Union[str, Path],
    sample_rate_hz: int = 16000,
    ffmpeg_path: Optional[str] = None,
) -> List[float]:
    """Computes per-second calibrated dBFS RMS curve using streaming FFmpeg PCM decoding.

    Maintains a low memory footprint (< 350MB RAM) regardless of stream length.

    Args:
        audio_path: Path to source audio or video container (.m4a, .wav, .mp4, etc.).
        sample_rate_hz: Sampling rate for streaming downmix (default: 16000 Hz).
        ffmpeg_path: Optional explicit FFmpeg binary path.

    Returns:
        List of per-second decibel values in [-90.0, 0.0] dBFS.
    """
    if int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    bytes_per_sample = 2  # 16-bit PCM
    one_second_bytes = sample_rate_hz * bytes_per_sample

    curve: List[float] = []
    for chunk in stream_ffmpeg_pcm_chunks(
        p,
        chunk_bytes=one_second_bytes,
        sample_rate_hz=sample_rate_hz,
        error_context="audio",
        ffmpeg_path=ffmpeg_path,
    ):
        samples = np.frombuffer(chunk, dtype=np.int16)
        if len(samples) == 0:
            continue
        curve.append(compute_audio_rms_db(samples))

    return curve
