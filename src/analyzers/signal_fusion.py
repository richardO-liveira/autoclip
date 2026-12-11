"""Multi-Modal Signal Fusion for AutoClip.

Combines calibrated Audio RMS, VAD speech density, and YouTube Most Replayed heatmap curves
into a strictly normalized [0.0, 1.0] composite hype curve. Supports dynamic weight redistribution
when heatmap data is unavailable.
"""

import logging
import math
from pathlib import Path
import subprocess  # Retained for test monkeypatch compatibility on signal_fusion.subprocess
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.analyzers.audio_analyzer import compute_audio_rms_db
from src.analyzers.pcm_stream import stream_ffmpeg_pcm_chunks
from src.analyzers.vad_detector import _VadStateTracker
from src.core.models import NormalizedSignalPoint, SignalsData

logger = logging.getLogger(__name__)


def compute_composite_hype_score(
    audio_rms_db: float,
    vad_probability: float,
    heatmap_intensity: float,
    w_audio: float = 0.40,
    w_vad: float = 0.35,
    w_heat: float = 0.25,
) -> float:
    """Compute normalized composite hype score in range [0.0, 1.0] for a single sample point.

    Args:
        audio_rms_db: Audio level relative to full scale (-90.0 to 0.0 dBFS).
        vad_probability: Voiced probability or speech overlap [0.0, 1.0].
        heatmap_intensity: Audience engagement intensity [0.0, 1.0].
        w_audio: Weight assigned to audio energy (default: 0.40).
        w_vad: Weight assigned to speech presence (default: 0.35).
        w_heat: Weight assigned to heatmap (default: 0.25).

    Returns:
        Composite score strictly bounded in [0.0, 1.0].
    """
    # Sanitize inputs against NaN and Inf
    try:
        a_db = float(audio_rms_db)
        if math.isnan(a_db) or math.isinf(a_db):
            norm_audio = 0.0
        else:
            # Normalize audio dB: -60 dBFS -> 0.0, 0 dBFS -> 1.0
            norm_audio = max(0.0, min(1.0, (a_db - (-60.0)) / (0.0 - (-60.0))))
    except (ValueError, TypeError):
        norm_audio = 0.0

    try:
        v_prob = float(vad_probability)
        if math.isnan(v_prob) or math.isinf(v_prob):
            norm_vad = 0.0
        else:
            norm_vad = max(0.0, min(1.0, v_prob))
    except (ValueError, TypeError):
        norm_vad = 0.0

    try:
        h_int = float(heatmap_intensity)
        if math.isnan(h_int) or math.isinf(h_int):
            norm_heat = 0.0
        else:
            norm_heat = max(0.0, min(1.0, h_int))
    except (ValueError, TypeError):
        norm_heat = 0.0

    composite = (w_audio * norm_audio) + (w_vad * norm_vad) + (w_heat * norm_heat)
    if math.isnan(composite) or math.isinf(composite):
        return 0.0
    return round(max(0.0, min(1.0, composite)), 4)


def _interpolate_heatmap(heatmap_points: List[Dict[str, Any]], target_t: float) -> float:
    """Extract and linearly interpolate heatmap intensity at target timestamp."""
    if not heatmap_points:
        return 0.0

    times: List[float] = []
    intensities: List[float] = []

    for p in heatmap_points:
        if not isinstance(p, dict):
            continue
        t_val = p.get("timestamp")
        if t_val is None:
            t_val = p.get("start_time")
        if t_val is None:
            t_val = p.get("timestamp_sec")

        val = p.get("intensity")
        if val is None:
            val = p.get("value")
        if val is None:
            val = p.get("intensity_0_to_1")

        if t_val is not None and val is not None:
            try:
                ft = float(t_val)
                fv = float(val)
                if not (math.isnan(ft) or math.isinf(ft) or math.isnan(fv) or math.isinf(fv)):
                    times.append(ft)
                    intensities.append(fv)
            except (ValueError, TypeError):
                continue

    if not times:
        return 0.0

    if len(times) == 1:
        return max(0.0, min(1.0, intensities[0]))

    # Sort times and intensities together
    sorted_pairs = sorted(zip(times, intensities), key=lambda x: x[0])
    s_times = np.array([p[0] for p in sorted_pairs], dtype=np.float64)
    s_vals = np.array([p[1] for p in sorted_pairs], dtype=np.float64)

    interp_val = float(np.interp(target_t, s_times, s_vals, left=s_vals[0], right=s_vals[-1]))
    if math.isnan(interp_val) or math.isinf(interp_val):
        return 0.0
    return max(0.0, min(1.0, interp_val))


def _extract_and_interpolate_heatmap_vectorized(
    heatmap_points: Optional[List[Dict[str, Any]]],
    timestamps: np.ndarray,
) -> np.ndarray:
    """Vectorized linear interpolation of heatmap intensity across all timestamps."""
    n_points = len(timestamps)
    if not heatmap_points:
        return np.zeros(n_points, dtype=np.float64)

    times: List[float] = []
    intensities: List[float] = []

    for p in heatmap_points:
        if not isinstance(p, dict):
            continue
        t_val = p.get("timestamp")
        if t_val is None:
            t_val = p.get("start_time")
        if t_val is None:
            t_val = p.get("timestamp_sec")

        val = p.get("intensity")
        if val is None:
            val = p.get("value")
        if val is None:
            val = p.get("intensity_0_to_1")

        if t_val is not None and val is not None:
            try:
                ft = float(t_val)
                fv = float(val)
                if not (math.isnan(ft) or math.isinf(ft) or math.isnan(fv) or math.isinf(fv)):
                    times.append(ft)
                    intensities.append(fv)
            except (ValueError, TypeError):
                continue

    if not times:
        return np.zeros(n_points, dtype=np.float64)

    if len(times) == 1:
        val_clamped = max(0.0, min(1.0, intensities[0]))
        return np.full(n_points, val_clamped, dtype=np.float64)

    sorted_pairs = sorted(zip(times, intensities), key=lambda x: x[0])
    s_times = np.array([p[0] for p in sorted_pairs], dtype=np.float64)
    s_vals = np.array([p[1] for p in sorted_pairs], dtype=np.float64)

    interp_vals = np.interp(timestamps, s_times, s_vals, left=s_vals[0], right=s_vals[-1])
    interp_vals = np.nan_to_num(interp_vals, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(interp_vals, 0.0, 1.0)


def _compute_vad_overlaps_vectorized(
    vad_intervals: List[Tuple[float, float]],
    total_seconds: int,
) -> np.ndarray:
    """Compute per-second VAD speech overlap in [0.0, 1.0] using vectorized interval mapping."""
    if total_seconds <= 0:
        return np.zeros(0, dtype=np.float64)
    overlap = np.zeros(total_seconds, dtype=np.float64)
    if not vad_intervals:
        return overlap

    try:
        vad_arr = np.array(vad_intervals, dtype=np.float64)
    except (ValueError, TypeError):
        return overlap

    if vad_arr.ndim != 2 or vad_arr.shape[1] < 2:
        return overlap

    vad_arr = np.nan_to_num(vad_arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Filter valid intervals with end > start and end > 0
    valid_mask = (vad_arr[:, 1] > vad_arr[:, 0]) & (vad_arr[:, 1] > 0.0)
    if not np.any(valid_mask):
        return overlap

    valid_intervals = vad_arr[valid_mask]
    starts = np.clip(valid_intervals[:, 0], 0.0, float(total_seconds))
    ends = np.clip(valid_intervals[:, 1], 0.0, float(total_seconds))
    keep = ends > starts
    if not np.any(keep):
        return overlap

    starts = starts[keep]
    ends = ends[keep]
    order = np.argsort(starts, kind="mergesort")
    starts_s = starts[order]
    ends_s = ends[order]
    merged_starts: List[float] = []
    merged_ends: List[float] = []
    for st, en in zip(starts_s.tolist(), ends_s.tolist()):
        if merged_starts and st <= merged_ends[-1]:
            if en > merged_ends[-1]:
                merged_ends[-1] = en
        else:
            merged_starts.append(st)
            merged_ends.append(en)
    starts = np.asarray(merged_starts, dtype=np.float64)
    ends = np.asarray(merged_ends, dtype=np.float64)

    s_idx = np.floor(starts).astype(np.int64)
    e_idx = np.floor(ends).astype(np.int64)

    same_mask = s_idx == e_idx
    if np.any(same_mask):
        bins = s_idx[same_mask]
        vals = ends[same_mask] - starts[same_mask]
        in_bounds = (bins >= 0) & (bins < total_seconds)
        if np.any(in_bounds):
            np.add.at(overlap, bins[in_bounds], vals[in_bounds])

    diff_mask = ~same_mask
    if np.any(diff_mask):
        si = s_idx[diff_mask]
        ei = e_idx[diff_mask]
        s_d = starts[diff_mask]
        e_d = ends[diff_mask]

        left_valid = (si >= 0) & (si < total_seconds)
        if np.any(left_valid):
            np.add.at(overlap, si[left_valid], (si[left_valid] + 1.0) - s_d[left_valid])

        right_valid = (ei >= 0) & (ei < total_seconds) & (e_d > ei)
        if np.any(right_valid):
            np.add.at(overlap, ei[right_valid], e_d[right_valid] - ei[right_valid])

        full_start = np.clip(si + 1, 0, total_seconds)
        full_end = np.clip(ei, 0, total_seconds)
        full_valid = full_end > full_start
        if np.any(full_valid):
            diff_arr = np.zeros(total_seconds + 1, dtype=np.float64)
            np.add.at(diff_arr, full_start[full_valid], 1.0)
            np.add.at(diff_arr, full_end[full_valid], -1.0)
            overlap += np.cumsum(diff_arr[:-1])

    overlap = np.nan_to_num(overlap, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(overlap, 0.0, 1.0)


def _has_valid_heatmap_points(heatmap_points: Optional[List[Dict[str, Any]]]) -> bool:
    """Return True if at least one heatmap point contains a finite timestamp and intensity."""
    if not heatmap_points:
        return False
    for p in heatmap_points:
        if not isinstance(p, dict):
            continue
        t_val = p.get("timestamp")
        if t_val is None:
            t_val = p.get("start_time")
        if t_val is None:
            t_val = p.get("timestamp_sec")
        val = p.get("intensity")
        if val is None:
            val = p.get("value")
        if val is None:
            val = p.get("intensity_0_to_1")
        if t_val is not None and val is not None:
            try:
                ft = float(t_val)
                fv = float(val)
                if math.isfinite(ft) and math.isfinite(fv):
                    return True
            except (ValueError, TypeError):
                continue
    return False


def fuse_multimodal_signals(
    audio_rms: List[float],
    vad_intervals: List[Tuple[float, float]],
    heatmap: Optional[List[Dict[str, Any]]],
    duration: float,
    video_id: str = "default_video",
    w_audio: float = 0.40,
    w_vad: float = 0.35,
    w_heat: float = 0.25,
) -> SignalsData:
    """Fuse audio energy, VAD speech density, and audience heatmap into per-second normalized points.

    When heatmap is missing or empty, dynamically reweights:
        w_audio = w_audio / (w_audio + w_vad)
        w_vad = w_vad / (w_audio + w_vad)
        w_heat = 0.0

    Args:
        audio_rms: Per-second list of audio RMS in dBFS.
        vad_intervals: List of (start_sec, end_sec) voiced intervals.
        heatmap: Optional list of YouTube heatmap point dictionaries.
        duration: Stream duration in seconds.
        video_id: Video identifier.
        w_audio: Audio weight (default: 0.40).
        w_vad: Weight assigned to speech presence (default: 0.35).
        w_heat: Heatmap weight (default: 0.25).

    Returns:
        SignalsData containing normalized signal points for each second.
    """
    # Dynamic reweighting if heatmap is missing, empty, or contains no valid points
    has_heatmap = _has_valid_heatmap_points(heatmap)
    if not has_heatmap:
        denom = w_audio + w_vad
        if denom > 0:
            w_audio = w_audio / denom
            w_vad = w_vad / denom
        else:
            w_audio = 0.5
            w_vad = 0.5
        w_heat = 0.0

    safe_duration = float(duration) if (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0.0) else (
        float(len(audio_rms)) if audio_rms else 0.0
    )
    total_seconds = max(1, int(math.ceil(safe_duration)))
    timestamps = np.arange(total_seconds, dtype=np.float64)

    # 1. Vectorized Audio RMS
    audio_arr = np.full(total_seconds, -90.0, dtype=np.float64)
    if audio_rms:
        n_copy = min(len(audio_rms), total_seconds)
        audio_arr[:n_copy] = np.array(audio_rms[:n_copy], dtype=np.float64)

    audio_arr = np.nan_to_num(audio_arr, nan=-90.0, posinf=0.0, neginf=-90.0)
    norm_audio = np.clip((audio_arr - (-60.0)) / (0.0 - (-60.0)), 0.0, 1.0)
    norm_audio = np.nan_to_num(norm_audio, nan=0.0, posinf=1.0, neginf=0.0)

    # 2. Vectorized VAD overlap duration in [t, t+1.0]
    norm_vad = _compute_vad_overlaps_vectorized(vad_intervals, total_seconds)

    # 3. Vectorized Heatmap intensity
    if has_heatmap:
        norm_heat = _extract_and_interpolate_heatmap_vectorized(heatmap, timestamps)
    else:
        norm_heat = np.zeros(total_seconds, dtype=np.float64)

    # 4. Vectorized Composite hype score
    composite = (w_audio * norm_audio) + (w_vad * norm_vad) + (w_heat * norm_heat)
    composite = np.nan_to_num(composite, nan=0.0, posinf=1.0, neginf=0.0)
    clamped_composite = np.clip(composite, 0.0, 1.0)

    # Pre-round arrays for fast point assembly
    rounded_db = np.round(audio_arr, 2)
    rounded_vad = np.round(norm_vad, 4)
    rounded_heat = np.round(norm_heat, 4)
    rounded_comp = np.round(clamped_composite, 4)

    points: List[NormalizedSignalPoint] = [
        NormalizedSignalPoint(
            timestamp=float(t),
            audio_rms_db=float(rounded_db[t]),
            vad_probability=float(rounded_vad[t]),
            heatmap_intensity=float(rounded_heat[t]),
            composite_hype_score=float(rounded_comp[t]),
        )
        for t in range(total_seconds)
    ]

    return SignalsData(
        video_id=video_id,
        duration_seconds=safe_duration,
        sampling_rate_hz=1.0,
        signals=points,
    )


def analyze_audio_and_vad_single_pass(
    audio_path: Union[str, Path],
    sample_rate_hz: int = 16000,
    window_duration_s: float = 0.030,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[List[float], List[Tuple[float, float]]]:
    """Compute per-second dBFS RMS curve and VAD speech intervals in one FFmpeg PCM decode."""
    if int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    frame_samples = max(1, int(round(window_duration_s * sample_rate_hz)))
    frame_bytes = frame_samples * 2
    sec_bytes = sample_rate_hz * 2

    tracker = _VadStateTracker(sample_rate_hz=sample_rate_hz)
    rms_curve: List[float] = []
    sec_buf = bytearray()

    for raw in stream_ffmpeg_pcm_chunks(
        p,
        chunk_bytes=frame_bytes,
        sample_rate_hz=sample_rate_hz,
        error_context="single-pass audio",
        ffmpeg_path=ffmpeg_path,
    ):
        samples = np.frombuffer(raw, dtype=np.int16)
        if len(samples) == 0:
            continue
        tracker.process_frame(samples)

        sec_buf.extend(raw)
        while len(sec_buf) >= sec_bytes:
            sec_chunk = bytes(sec_buf[:sec_bytes])
            del sec_buf[:sec_bytes]
            rms_curve.append(compute_audio_rms_db(np.frombuffer(sec_chunk, dtype=np.int16)))

    if len(sec_buf) >= 2:
        even_len = (len(sec_buf) // 2) * 2
        rms_curve.append(compute_audio_rms_db(np.frombuffer(bytes(sec_buf[:even_len]), dtype=np.int16)))

    return rms_curve, tracker.finalize()


def analyze_and_fuse_signals(
    audio_path: Union[str, Path],
    heatmap_data: Optional[List[Dict[str, Any]]] = None,
    video_id: str = "default",
    duration: Optional[float] = None,
    ffmpeg_path: Optional[str] = None,
) -> SignalsData:
    """Unified pipeline function: computes audio RMS, VAD speech intervals, and fuses signals."""
    p = Path(audio_path).resolve()
    try:
        audio_rms, vad_intervals = analyze_audio_and_vad_single_pass(p, ffmpeg_path=ffmpeg_path)
    except RuntimeError as exc:
        msg_low = str(exc).lower()
        if any(tok in msg_low for tok in ("does not contain any stream", "output file is empty", "stream specifier")):
            logger.warning("Áudio ausente/ilegível em %s (%s); usando trilha silenciosa.", p.name, exc)
            n_pts = max(1, int(math.ceil(duration if (duration and math.isfinite(duration) and duration > 0) else 30.0)))
            audio_rms = [-90.0] * n_pts
            vad_intervals = []
        else:
            raise

    actual_duration = (
        float(duration)
        if (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0.0)
        else float(len(audio_rms))
    )

    return fuse_multimodal_signals(
        audio_rms=audio_rms,
        vad_intervals=vad_intervals,
        heatmap=heatmap_data,
        duration=actual_duration,
        video_id=video_id,
    )
