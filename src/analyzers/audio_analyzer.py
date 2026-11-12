"""Audio Energy & Decibel RMS Analyzer for AutoClip.

Computes chunked per-second calibrated dBFS curves adhering to AES17 broadcast standards.
Features streaming decoding via FFmpeg PCM pipe to guarantee < 350MB RAM footprint
for streams of arbitrary length.
"""

import math
from pathlib import Path
import subprocess
from typing import List, Sequence, Union

import numpy as np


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
) -> List[float]:
    """Computes per-second calibrated dBFS RMS curve using streaming FFmpeg PCM decoding.

    Maintains a low memory footprint (< 350MB RAM) regardless of stream length.

    Args:
        audio_path: Path to source audio or video container (.m4a, .wav, .mp4, etc.).
        sample_rate_hz: Sampling rate for streaming downmix (default: 16000 Hz).

    Returns:
        List of per-second decibel values in [-90.0, 0.0] dBFS.
    """
    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    bytes_per_sample = 2  # 16-bit PCM
    one_second_bytes = sample_rate_hz * bytes_per_sample

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(p),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate_hz),
        "-",
    ]

    curve: List[float] = []

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(one_second_bytes)
            if not chunk:
                break

            # Truncate odd bytes to avoid ValueError in np.frombuffer (MÉDIO-02)
            if len(chunk) % 2 != 0:
                chunk = chunk[:(len(chunk) // 2) * 2]

            if not chunk:
                break

            samples = np.frombuffer(chunk, dtype=np.int16)
            if len(samples) == 0:
                break

            db = compute_audio_rms_db(samples)
            curve.append(db)
    finally:
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        proc.wait()

    return curve


def detect_energy_spikes(
    decibel_curve: List[float],
    threshold_delta_db: float = 15.0,
) -> List[float]:
    """Detect timestamps where sudden acoustic energy jumps occur (Delta-dB >= threshold).

    Args:
        decibel_curve: List of per-second decibel values.
        threshold_delta_db: Minimum dB increase between consecutive seconds to register a spike.

    Returns:
        List of timestamps (seconds) where spikes were detected.
    """
    if len(decibel_curve) < 2:
        return []

    spikes: List[float] = []

    for t in range(1, len(decibel_curve)):
        prev_db = decibel_curve[t - 1]
        curr_db = decibel_curve[t]

        # 1. Direct consecutive second jump with minimum audible floor (-45.0 dBFS)
        delta = curr_db - prev_db
        if delta >= threshold_delta_db and curr_db >= -45.0:
            spikes.append(float(t))
            continue

        # 2. Jump relative to 2-second preceding baseline for multi-second attacks
        if t >= 2:
            baseline = min(decibel_curve[t - 2], decibel_curve[t - 1])
            if (curr_db - baseline) >= threshold_delta_db and curr_db >= -20.0:
                if not spikes or (t - spikes[-1]) > 1.0:
                    spikes.append(float(t))

    return spikes
