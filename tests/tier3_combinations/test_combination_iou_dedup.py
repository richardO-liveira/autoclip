"""Tier 3: Combinations & Stress - Temporal IoU Deduplication Tests.

Verifies:
1. Overlapping candidates across sliding windows with IoU >= 0.40 are merged into a continuous clip:
   - Window 1: [100.0, 145.0] (45s)
   - Window 2: [110.0, 155.0] (45s)
   - Intersection: [110.0, 145.0] (35s), Union: [100.0, 155.0] (55s)
   - IoU: 35 / 55 = 0.636 >= 0.40 -> Merged into [100.0, 155.0].
2. Overlapping candidates with IoU < 0.40 are kept as separate distinct clips.
"""

import pytest
from src.core.models import ClipCandidate
from src.llm_engine.chunker import (
    calculate_temporal_iou,
    merge_overlapping_clips,
)
from tests.fixtures.mock_gemini_responses import (
    get_distinct_responses_low_iou,
    get_overlapping_responses_for_iou,
)


def test_iou_calculation_mathematics():
    """Asserts calculate_temporal_iou computes exact intersection over union."""
    # Disjoint intervals
    assert calculate_temporal_iou(0.0, 10.0, 15.0, 25.0) == 0.0

    # Exact matching intervals
    assert calculate_temporal_iou(10.0, 40.0, 10.0, 40.0) == 1.0

    # Specification example: [100, 145] and [110, 155]
    # Intersection = 35, Union = 55 -> 35/55 = 0.63636...
    iou = calculate_temporal_iou(100.0, 145.0, 110.0, 155.0)
    assert iou == pytest.approx(35.0 / 55.0, abs=1e-4)


def test_combination_iou_dedup_merge_above_threshold():
    """Asserts candidates with IoU >= 0.40 are merged into continuous clip preserving virality."""
    w1, w2 = get_overlapping_responses_for_iou()
    all_candidates = w1.candidates + w2.candidates
    assert len(all_candidates) == 2

    # Execute deduplication merge
    merged = merge_overlapping_clips(all_candidates, iou_threshold=0.40)

    # Invariants verification
    assert len(merged) == 1, f"Expected 1 merged clip, got {len(merged)}"
    merged_clip = merged[0]

    assert merged_clip.start_time == 100.0
    assert merged_clip.end_time == 155.0
    assert merged_clip.duration == 55.0

    # Highest virality score (92 > 88) preserved
    assert merged_clip.virality_score == 92.0
    # Combined hashtags preserved
    assert set(merged_clip.hashtags) == {"#speed", "#gaming", "#viral"}


def test_combination_iou_dedup_keep_separate_below_threshold():
    """Asserts candidates with IoU < 0.40 remain separate individual clips."""
    w1, w2 = get_distinct_responses_low_iou()
    candidates = w1.candidates + w2.candidates
    assert len(candidates) == 2

    c1, c2 = candidates[0], candidates[1]
    iou = calculate_temporal_iou(c1.start_time, c1.end_time, c2.start_time, c2.end_time)
    assert iou < 0.40, f"Expected IoU < 0.40, got {iou}"

    merged = merge_overlapping_clips(candidates, iou_threshold=0.40)

    # Invariants verification
    assert len(merged) == 2, f"Expected 2 separate clips, got {len(merged)}"
    assert merged[0].clip_id == c1.clip_id
    assert merged[1].clip_id == c2.clip_id
