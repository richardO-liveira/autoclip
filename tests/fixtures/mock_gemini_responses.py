"""Mock LLM responses, edge cases, and schema violation payloads for Gemini API testing."""

from typing import Any, Dict, List, Tuple
from src.core.models import ClipCandidate, ViralClipsResponse


def get_valid_speed_response() -> ViralClipsResponse:
    """Returns standard high-virality (95) Speed reaction short with cold open hook."""
    return ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=60.0,
        candidates=[
            ClipCandidate(
                clip_id="speed_climax_01",
                start_time=15.0,
                end_time=50.0,
                cold_open_start=30.0,
                cold_open_end=32.5,
                virality_score=95.0,
                hook_strength=98.0,
                suggested_title_overlay="SPEED UNREAL MOMENT!",
                caption_text="IShowSpeed goes completely crazy during live pack opening!",
                hashtags=["#ishowspeed", "#speed", "#viral", "#gaming", "#reaction"],
                reasoning="Peak scream spike at t=30s with instant energetic reaction and memorable quotes.",
            )
        ],
    )


def get_overlapping_responses_for_iou() -> Tuple[ViralClipsResponse, ViralClipsResponse]:
    """Returns two window responses with IoU = 0.636 >= 0.40 to test temporal merge.

    Window 1: [100.0, 145.0] (45s)
    Window 2: [110.0, 155.0] (45s)
    Intersection: [110.0, 145.0] (35s)
    Union: [100.0, 155.0] (55s)
    IoU: 35 / 55 = 0.636 >= 0.40
    """
    w1 = ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=900.0,
        candidates=[
            ClipCandidate(
                clip_id="cand_win1_01",
                start_time=100.0,
                end_time=145.0,
                virality_score=88.0,
                hook_strength=85.0,
                suggested_title_overlay="PART 1 REACTION",
                caption_text="Window 1 detected reaction",
                hashtags=["#speed", "#gaming"],
                reasoning="Energy building up to climax.",
            )
        ],
    )
    w2 = ViralClipsResponse(
        window_index=1,
        analyzed_duration_seconds=900.0,
        candidates=[
            ClipCandidate(
                clip_id="cand_win2_01",
                start_time=110.0,
                end_time=155.0,
                virality_score=92.0,
                hook_strength=90.0,
                suggested_title_overlay="PART 2 CLIMAX",
                caption_text="Window 2 detected reaction",
                hashtags=["#speed", "#viral"],
                reasoning="Climax continuation and aftermath.",
            )
        ],
    )
    return w1, w2


def get_distinct_responses_low_iou() -> Tuple[ViralClipsResponse, ViralClipsResponse]:
    """Returns two window responses with IoU < 0.40 that must NOT be merged.

    Clip 1: [100.0, 130.0] (30s)
    Clip 2: [125.0, 160.0] (35s)
    Intersection: [125.0, 130.0] (5s)
    Union: [100.0, 160.0] (60s)
    IoU: 5 / 60 = 0.083 < 0.40
    """
    w1 = ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=900.0,
        candidates=[
            ClipCandidate(
                clip_id="distinct_01",
                start_time=100.0,
                end_time=130.0,
                virality_score=80.0,
                suggested_title_overlay="CLIP ONE",
                caption_text="First event",
                hashtags=["#one"],
            )
        ],
    )
    w2 = ViralClipsResponse(
        window_index=1,
        analyzed_duration_seconds=900.0,
        candidates=[
            ClipCandidate(
                clip_id="distinct_02",
                start_time=125.0,
                end_time=160.0,
                virality_score=85.0,
                suggested_title_overlay="CLIP TWO",
                caption_text="Second separate event",
                hashtags=["#two"],
            )
        ],
    )
    return w1, w2


def get_empty_candidates_response() -> ViralClipsResponse:
    """Returns empty candidate list."""
    return ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=900.0,
        candidates=[],
    )


def get_boundary_start_response() -> ViralClipsResponse:
    """Candidate starting at t=0.5s to test margin clamp (t - 2s -> 0.0s)."""
    return ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=600.0,
        candidates=[
            ClipCandidate(
                clip_id="boundary_start_01",
                start_time=0.5,
                end_time=30.0,
                virality_score=82.0,
                suggested_title_overlay="OPENING HOOK",
                caption_text="Stream starts immediately with action",
                hashtags=["#streamstart"],
            )
        ],
    )


def get_boundary_end_response(vod_duration: float = 600.0) -> ViralClipsResponse:
    """Candidate ending near t=vod_duration to test end margin clamp (t + 2s -> vod_duration)."""
    return ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=vod_duration,
        candidates=[
            ClipCandidate(
                clip_id="boundary_end_01",
                start_time=vod_duration - 35.0,
                end_time=vod_duration - 0.5,
                virality_score=84.0,
                suggested_title_overlay="STREAM ENDING FINALE",
                caption_text="Final moments of the stream",
                hashtags=["#finale"],
            )
        ],
    )


def get_malformed_json_str() -> str:
    """Unclosed malformed JSON string."""
    return '{"window_index": 0, "analyzed_duration_seconds": 60.0, "candidates": [{"clip_id": "bad"'


def get_schema_violation_missing_fields_dict() -> Dict[str, Any]:
    """Missing mandatory fields: start_time and end_time."""
    return {
        "window_index": 0,
        "analyzed_duration_seconds": 60.0,
        "candidates": [
            {
                "clip_id": "missing_times",
                "virality_score": 90.0,
                "suggested_title_overlay": "TITLE ONLY",
                "caption_text": "Missing time bounds",
            }
        ],
    }


def get_schema_violation_out_of_bounds_dict() -> Dict[str, Any]:
    """Virality score 150 (> 100) or end_time < start_time."""
    return {
        "window_index": 0,
        "analyzed_duration_seconds": 60.0,
        "candidates": [
            {
                "clip_id": "out_of_bounds",
                "start_time": 40.0,
                "end_time": 20.0,  # Negative duration
                "virality_score": 150.0,  # > 100
                "suggested_title_overlay": "A" * 120,  # > 50 chars
                "caption_text": "Illegal fields",
                "hashtags": [],
            }
        ],
    }
