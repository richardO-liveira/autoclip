"""Voice Activity Detection (VAD) for AutoClip.

Identifies voiced speech intervals, filters acoustic silence and background hum,
and eliminates transient noise impulses (< 200ms).
"""

import math
from pathlib import Path
import subprocess  # Retained for test monkeypatch compatibility on vad_detector.subprocess
from typing import List, Optional, Tuple, Union

import numpy as np

from src.analyzers.pcm_stream import stream_ffmpeg_pcm_chunks

_REF_AES17 = 32767.0 / math.sqrt(2.0)


class _VadStateTracker:
    """Streaming frame-level hangover VAD tracker shared by standalone and fused passes."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_s: float = 0.20,
        sample_rate_hz: int = 16000,
        hangover_duration_s: float = 0.15,
    ) -> None:
        if int(sample_rate_hz) <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        if threshold < 0.0:
            self.speech_thresh_db = threshold
        else:
            self.speech_thresh_db = -60.0 + (threshold * 50.0)
        self.min_speech_duration_s = min_speech_duration_s
        self.sample_rate_hz = int(sample_rate_hz)
        self.hangover_duration_s = hangover_duration_s
        self.voiced_intervals: List[Tuple[float, float]] = []
        self.in_speech = False
        self.speech_start_t = 0.0
        self.last_voiced_end_t = 0.0
        self.total_samples = 0

    def process_frame(self, samples: np.ndarray) -> None:
        num_samples = len(samples)
        if num_samples == 0:
            return
        frame_start_t = self.total_samples / self.sample_rate_hz
        self.total_samples += num_samples
        frame_end_t = self.total_samples / self.sample_rate_hz

        samples_f = samples.astype(np.float32)
        mean_sq = float(np.mean(samples_f ** 2))

        if math.isnan(mean_sq) or mean_sq <= 1e-18:
            db = -90.0
        else:
            rms = math.sqrt(mean_sq)
            ratio = rms / _REF_AES17
            if ratio <= 0.0:
                db = -90.0
            else:
                db = max(-90.0, min(0.0, 20.0 * math.log10(ratio)))

        if db > self.speech_thresh_db:
            if not self.in_speech:
                self.in_speech = True
                self.speech_start_t = frame_start_t
            self.last_voiced_end_t = frame_end_t
        elif self.in_speech:
            silence_duration = frame_end_t - self.last_voiced_end_t
            if silence_duration >= self.hangover_duration_s:
                self.in_speech = False
                effective_end_t = min(frame_end_t, self.last_voiced_end_t + self.hangover_duration_s)
                if (self.last_voiced_end_t - self.speech_start_t) >= self.min_speech_duration_s:
                    self.voiced_intervals.append((round(self.speech_start_t, 2), round(effective_end_t, 2)))

    def finalize(self) -> List[Tuple[float, float]]:
        if self.in_speech:
            effective_end_t = min(
                self.total_samples / self.sample_rate_hz,
                self.last_voiced_end_t + self.hangover_duration_s,
            )
            if (self.last_voiced_end_t - self.speech_start_t) >= self.min_speech_duration_s:
                self.voiced_intervals.append((round(self.speech_start_t, 2), round(effective_end_t, 2)))
            self.in_speech = False
        return self.voiced_intervals


def detect_speech_segments(
    audio_path: Union[str, Path],
    threshold: float = 0.5,
    min_speech_duration_s: float = 0.20,
    window_duration_s: float = 0.030,
    sample_rate_hz: int = 16000,
    hangover_duration_s: float = 0.15,
    ffmpeg_path: Optional[str] = None,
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
        ffmpeg_path: Optional explicit FFmpeg binary path.

    Returns:
        List of strictly monotonic (start_time, end_time) tuples in seconds.
    """
    if int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    frame_samples = max(1, int(round(window_duration_s * sample_rate_hz)))
    frame_bytes = frame_samples * 2  # 16-bit PCM (2 bytes per sample)

    tracker = _VadStateTracker(
        threshold=threshold,
        min_speech_duration_s=min_speech_duration_s,
        sample_rate_hz=sample_rate_hz,
        hangover_duration_s=hangover_duration_s,
    )

    for raw in stream_ffmpeg_pcm_chunks(
        p,
        chunk_bytes=frame_bytes,
        sample_rate_hz=sample_rate_hz,
        error_context="VAD",
        ffmpeg_path=ffmpeg_path,
    ):
        samples = np.frombuffer(raw, dtype=np.int16)
        if len(samples) == 0:
            continue
        tracker.process_frame(samples)

    return tracker.finalize()
