"""Multi-Modal Signal Fusion for AutoClip.

Combines calibrated Audio RMS, VAD speech density, and YouTube Most Replayed heatmap curves
into a strictly normalized [0.0, 1.0] composite hype curve. Supports dynamic weight redistribution
when heatmap data is unavailable.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.analyzers.audio_analyzer import compute_audio_rms_curve
from src.analyzers.vad_detector import detect_speech_segments
from src.core.models import NormalizedSignalPoint, SignalsData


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
    overlap = np.zeros(total_seconds, dtype=np.float64)
    if not vad_intervals or total_seconds <= 0:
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
    for s, e in valid_intervals:
        t_start = max(0, int(math.floor(s)))
        t_end = min(total_seconds, int(math.ceil(e)))
        if t_start >= total_seconds or t_end <= 0:
            continue

        ts = np.arange(t_start, t_end, dtype=np.float64)
        inter_starts = np.maximum(ts, s)
        inter_ends = np.minimum(ts + 1.0, e)
        diffs = inter_ends - inter_starts
        valid_diffs = diffs > 0.0
        if np.any(valid_diffs):
            overlap[t_start:t_end] += np.where(valid_diffs, diffs, 0.0)

    overlap = np.nan_to_num(overlap, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(overlap, 0.0, 1.0)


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
    # Dynamic reweighting if heatmap is missing or empty
    has_heatmap = bool(heatmap and len(heatmap) > 0)
    if not has_heatmap:
        denom = w_audio + w_vad
        if denom > 0:
            w_audio = w_audio / denom
            w_vad = w_vad / denom
        else:
            w_audio = 0.5
            w_vad = 0.5
        w_heat = 0.0

    total_seconds = max(1, int(math.ceil(duration)))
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
            chat_density=0.0,
            composite_hype_score=float(rounded_comp[t]),
        )
        for t in range(total_seconds)
    ]

    return SignalsData(
        video_id=video_id,
        duration_seconds=float(duration),
        sampling_rate_hz=1.0,
        signals=points,
    )


def analyze_and_fuse_signals(
    audio_path: Union[str, Path],
    heatmap_data: Optional[List[Dict[str, Any]]] = None,
    video_id: str = "default",
    duration: Optional[float] = None,
) -> SignalsData:
    """Unified pipeline function: computes audio RMS, VAD speech intervals, and fuses signals.

    Args:
        audio_path: Path to source audio file.
        heatmap_data: Optional pre-extracted heatmap points.
        video_id: Video identifier.
        duration: Optional known duration. If None, derived from audio analysis.

    Returns:
        Populated SignalsData object.
    """
    p = Path(audio_path).resolve()
    audio_rms = compute_audio_rms_curve(p)
    vad_intervals = detect_speech_segments(p)

    actual_duration = duration if duration is not None else float(len(audio_rms))

    return fuse_multimodal_signals(
        audio_rms=audio_rms,
        vad_intervals=vad_intervals,
        heatmap=heatmap_data,
        duration=actual_duration,
        video_id=video_id,
    )
