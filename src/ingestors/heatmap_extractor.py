"""YouTube Most Replayed / Heatmap Extractor.

Extracts normalized heatmap points indicating audience engagement over time.
Supports both direct yt-dlp metadata extraction and standalone URL scraping.
"""

import logging
import math
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def _extract_raw_points_list(data: Any) -> Optional[List[Any]]:
    """Recursively search for a list of heatmap points in nested dictionary payloads."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("heatmap", "heatmap_points", "markers", "points"):
            if key in data:
                val = data[key]
                if isinstance(val, list):
                    return val
                if isinstance(val, dict):
                    extracted = _extract_raw_points_list(val)
                    if extracted is not None:
                        return extracted
    return None


def extract_youtube_heatmap(
    url: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Extract and normalize the YouTube 'Most Replayed' heatmap curve.

    Args:
        url: The video URL or identifier.
        metadata: Optional pre-fetched yt-dlp metadata dictionary.

    Returns:
        List of dictionaries with keys:
            - 'timestamp': float (start or center time in seconds)
            - 'timestamp_sec': float (alias for timestamp)
            - 'start_time': float (start time of interval)
            - 'end_time': float (end time of interval)
            - 'intensity': float (normalized [0.0, 1.0])
            - 'intensity_0_to_1': float (alias for intensity)
            - 'value': float (alias for intensity)
        Returns [] if no heatmap exists, on error, or for synthetic/local streams.
    """
    raw_points = None

    # 1. Check if metadata already contains heatmap
    if metadata:
        raw_points = _extract_raw_points_list(metadata)

    # 2. If not in metadata and URL is a real remote stream, query yt-dlp
    if raw_points is None and url:
        parsed = urlparse(url)
        if not parsed.scheme or parsed.scheme not in ("http", "https"):
            return []

        try:
            import yt_dlp

            ydl_opts = {
                "skip_download": True,
                "extract_flat": False,
                "quiet": True,
                "no_warnings": True,
                "extractor_args": {"youtube": {"player_client": ["ios", "android"]}},
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info and isinstance(info, dict):
                    raw_points = _extract_raw_points_list(info)
        except Exception as e:
            logger.warning("Could not extract heatmap via yt-dlp for %s: %s", url, e)
            return []

    if not raw_points or not isinstance(raw_points, list):
        return []

    # 3. Normalize all points to standardized format
    normalized: List[Dict[str, Any]] = []
    for item in raw_points:
        if not isinstance(item, dict):
            continue

        # Extract start/end time or timestamp
        start_time: Optional[float] = None
        end_time: Optional[float] = None

        if "start_time" in item:
            try:
                start_time = float(item["start_time"])
            except (ValueError, TypeError):
                pass
        elif "startMillis" in item:
            try:
                start_time = float(item["startMillis"]) / 1000.0
            except (ValueError, TypeError):
                pass
        elif "timestamp" in item:
            try:
                start_time = float(item["timestamp"])
            except (ValueError, TypeError):
                pass
        elif "timestamp_sec" in item:
            try:
                start_time = float(item["timestamp_sec"])
            except (ValueError, TypeError):
                pass

        if start_time is None or math.isnan(start_time) or math.isinf(start_time):
            continue

        if "end_time" in item:
            try:
                end_time = float(item["end_time"])
            except (ValueError, TypeError):
                pass
        elif "durationMillis" in item:
            try:
                end_time = start_time + float(item["durationMillis"]) / 1000.0
            except (ValueError, TypeError):
                pass
        elif "duration" in item:
            try:
                end_time = start_time + float(item["duration"])
            except (ValueError, TypeError):
                pass

        if end_time is None or math.isnan(end_time) or math.isinf(end_time) or end_time < start_time:
            end_time = start_time + 1.0

        # Extract intensity value
        intensity_val: float = 0.0
        if "value" in item:
            try:
                intensity_val = float(item["value"])
            except (ValueError, TypeError):
                pass
        elif "intensity" in item:
            try:
                intensity_val = float(item["intensity"])
            except (ValueError, TypeError):
                pass
        elif "intensity_0_to_1" in item:
            try:
                intensity_val = float(item["intensity_0_to_1"])
            except (ValueError, TypeError):
                pass
        elif "intensityScoreNormalized" in item:
            try:
                intensity_val = float(item["intensityScoreNormalized"])
            except (ValueError, TypeError):
                pass

        # Sanitize NaNs and Infs to 0.0 before clamping (CRÍTICO-07)
        if math.isnan(intensity_val) or math.isinf(intensity_val):
            intensity_val = 0.0

        # Clamp intensity to [0.0, 1.0]
        clamped_intensity = round(max(0.0, min(1.0, intensity_val)), 4)

        normalized.append(
            {
                "timestamp": round(start_time, 3),
                "timestamp_sec": round(start_time, 3),
                "start_time": round(start_time, 3),
                "end_time": round(end_time, 3),
                "intensity": clamped_intensity,
                "intensity_0_to_1": clamped_intensity,
                "value": clamped_intensity,
            }
        )

    # Sort chronologically
    normalized.sort(key=lambda p: p["start_time"])
    return normalized
