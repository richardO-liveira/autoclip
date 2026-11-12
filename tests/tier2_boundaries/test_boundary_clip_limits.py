"""Tier 2: Boundary & Edge Cases - Stream Edge Margin Clamping.

Verifies:
- Clip requested at stream start (t=0.5s): safety margin (t - 2.0s) clamps to 0.0s (no negative seek).
- Clip requested at stream end (t=T_vod - 0.5s): safety margin (t + 2.0s) clamps to T_vod (no seek past EOF).
"""

import pytest
from src.core.models import ClipCandidate
from tests.fixtures.mock_gemini_responses import get_boundary_end_response, get_boundary_start_response


def calculate_surgical_download_window(
    clip: ClipCandidate,
    vod_duration: float,
    safety_margin_s: float = 2.0,
) -> tuple[float, float]:
    """Calculates surgical download time range with boundary margin clamping."""
    effective_start = clip.start_time
    if clip.has_cold_open and clip.cold_open_start is not None:
        effective_start = min(effective_start, clip.cold_open_start)

    effective_end = clip.end_time

    # Clamp start to 0.0s (prevent negative ffmpeg seek)
    seek_start = max(0.0, effective_start - safety_margin_s)

    # Clamp end to vod_duration (prevent seeking past EOF)
    seek_end = min(vod_duration, effective_end + safety_margin_s)

    return seek_start, seek_end


def test_boundary_clip_start_margin_clamping():
    """Asserts clip starting at t=0.5s clamps start window to 0.0s instead of -1.5s."""
    resp = get_boundary_start_response()
    cand = resp.candidates[0]

    seek_start, seek_end = calculate_surgical_download_window(
        clip=cand,
        vod_duration=600.0,
        safety_margin_s=2.0,
    )

    # Invariants verification
    assert seek_start == 0.0, f"Expected 0.0s clamped start, got {seek_start}"
    assert seek_end == cand.end_time + 2.0
    assert seek_start <= cand.start_time


def test_boundary_clip_end_margin_clamping():
    """Asserts clip ending near VOD end clamps download end to VOD duration."""
    vod_duration = 600.0
    resp = get_boundary_end_response(vod_duration=vod_duration)
    cand = resp.candidates[0]

    seek_start, seek_end = calculate_surgical_download_window(
        clip=cand,
        vod_duration=vod_duration,
        safety_margin_s=2.0,
    )

    # Invariants verification
    assert seek_end == vod_duration, f"Expected clamped end {vod_duration}, got {seek_end}"
    assert seek_start == cand.start_time - 2.0
    assert seek_end >= cand.end_time
