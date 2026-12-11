"""YouTube Most Replayed / Heatmap Extractor.

Extracts normalized heatmap points indicating audience engagement over time.
Supports both direct yt-dlp metadata extraction and standalone URL scraping.
"""

import logging
import math
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from src.core.security import mask_secrets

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

    # 2. If metadata was not provided and URL is a real remote stream, query yt-dlp
    if raw_points is None and metadata is None and url:
        parsed = urlparse(url)
        if not parsed.scheme or parsed.scheme not in ("http", "https"):
            return []

        try:
            import yt_dlp
            from src.ingestors.ytdlp_ingestor import _build_base_ydl_opts

            ydl_opts = _build_base_ydl_opts()
            ydl_opts.update(
                {
                    "skip_download": True,
                    "extract_flat": False,
                    "socket_timeout": 20,
                }
            )
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info and isinstance(info, dict):
                    raw_points = _extract_raw_points_list(info)
        except Exception as e:
            logger.warning(
                "Could not extract heatmap via yt-dlp for %s: %s",
                mask_secrets(url),
                mask_secrets(str(e)),
            )
            return []

    if not raw_points or not isinstance(raw_points, list):
        return []

    # 3. Normalize all points to standardized format
    normalized: List[Dict[str, Any]] = []
    def _first_float(d: Dict[str, Any], key_scales: List[tuple[str, float]]) -> Optional[float]:
        for key, scale in key_scales:
            raw = d.get(key)
            if raw is None:
                continue
            try:
                val = float(raw) * scale
            except (ValueError, TypeError):
                continue
            if math.isfinite(val):
                return val
        return None

    for item in raw_points:
        if not isinstance(item, dict):
            continue

        start_time = _first_float(
            item,
            [("start_time", 1.0), ("startMillis", 0.001), ("timestamp", 1.0), ("timestamp_sec", 1.0)],
        )
        if start_time is None:
            continue

        end_time = _first_float(item, [("end_time", 1.0)])
        if end_time is None:
            dur = _first_float(item, [("durationMillis", 0.001), ("duration", 1.0)])
            if dur is not None:
                end_time = start_time + dur

        if end_time is None or end_time < start_time:
            end_time = start_time + 1.0

        intensity_val = _first_float(
            item,
            [
                ("value", 1.0),
                ("intensity", 1.0),
                ("intensity_0_to_1", 1.0),
                ("intensityScoreNormalized", 1.0),
            ],
        )
        if intensity_val is None:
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
