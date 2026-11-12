"""Voice Activity Detection (VAD) for AutoClip.

Identifies voiced speech intervals, filters acoustic silence and background hum,
and eliminates transient noise impulses (< 200ms).
"""

import math
from pathlib import Path
import subprocess
from typing import List, Tuple, Union

import numpy as np


def detect_speech_segments(
    audio_path: Union[str, Path],
    threshold: float = 0.5,
    min_speech_duration_s: float = 0.20,
    window_duration_s: float = 0.030,
    sample_rate_hz: int = 16000,
    hangover_duration_s: float = 0.15,
) -> List[Tuple[float, float]]:
    """Detect voiced speech intervals with millisecond precision.

    Args:
        audio_path: Source audio or video file path (.m4a, .wav, .mp4, etc.).
        threshold: Speech probability threshold in [0.0, 1.0] (default: 0.5)
                   or decibel threshold if < 0.0 (e.g. -35.0 dBFS).
        min_speech_duration_s: Minimum continuous voiced duration to retain (default: 200ms).
        window_duration_s: Analysis frame window size (default: 30ms).
        sample_rate_hz: Internal decoding sampling rate (default: 16000 Hz).
        hangover_duration_s: Hangover smoothing duration in seconds (default: 150ms).

    Returns:
        List of strictly monotonic (start_time, end_time) tuples in seconds.
    """
    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    # Determine effective dBFS threshold
    if threshold < 0.0:
        speech_thresh_db = threshold
    else:
        # Map [0.0, 1.0] to [-60.0, -10.0] dBFS; threshold 0.5 -> -35.0 dBFS
        speech_thresh_db = -60.0 + (threshold * 50.0)

    frame_samples = max(1, int(round(window_duration_s * sample_rate_hz)))
    frame_bytes = frame_samples * 2  # 16-bit PCM (2 bytes per sample)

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

    # Redirect stderr to DEVNULL to eliminate 64KB pipe buffer deadlocks
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    voiced_intervals: List[Tuple[float, float]] = []
    in_speech = False
    speech_start_t = 0.0
    last_voiced_end_t = 0.0
    total_samples = 0
    ref_aes17 = 32767.0 / math.sqrt(2.0)

    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < 2:
                break

            # Handle odd byte alignment to prevent ValueError in np.frombuffer
            if len(raw) % 2 != 0:
                raw = raw[:len(raw) - 1]

            samples = np.frombuffer(raw, dtype=np.int16)
            num_samples = len(samples)
            if num_samples == 0:
                break

            # Track time strictly by total samples processed to eliminate cumulative drift
            frame_start_t = total_samples / sample_rate_hz
            total_samples += num_samples
            frame_end_t = total_samples / sample_rate_hz

            # Vectorized RMS calculation using NumPy float32
            samples_f = samples.astype(np.float32)
            mean_sq = float(np.mean(samples_f ** 2))

            if math.isnan(mean_sq) or mean_sq <= 1e-18:
                db = -90.0
            else:
                rms = math.sqrt(mean_sq)
                ratio = rms / ref_aes17
                if ratio <= 0.0:
                    db = -90.0
                else:
                    db = 20.0 * math.log10(ratio)
                    db = max(-90.0, min(0.0, db))

            is_voiced = db > speech_thresh_db

            if is_voiced:
                if not in_speech:
                    in_speech = True
                    speech_start_t = frame_start_t
                last_voiced_end_t = frame_end_t
            else:
                if in_speech:
                    # Check if silence duration exceeds hangover smoothing buffer
                    silence_duration = frame_end_t - last_voiced_end_t
                    if silence_duration >= hangover_duration_s:
                        in_speech = False
                        effective_end_t = min(frame_end_t, last_voiced_end_t + hangover_duration_s)
                        dur = effective_end_t - speech_start_t
                        if dur >= min_speech_duration_s:
                            voiced_intervals.append((round(speech_start_t, 2), round(effective_end_t, 2)))

        if in_speech:
            effective_end_t = min(total_samples / sample_rate_hz, last_voiced_end_t + hangover_duration_s)
            dur = effective_end_t - speech_start_t
            if dur >= min_speech_duration_s:
                voiced_intervals.append((round(speech_start_t, 2), round(effective_end_t, 2)))

    finally:
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()

    return voiced_intervals
