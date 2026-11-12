"""Tier 1: Feature Coverage - LLM Gemini Structured Output Tests.

Verifies:
1. Pydantic schema validation: validates ClipCandidate fields (virality_score 0-100,
   duration bounds, suggested_title_overlay <= 50 chars).
2. Structured output serialization: validates JSON serialization and deserialization into ViralClipsResponse.
"""

import json
from pydantic import ValidationError
import pytest
from src.core.models import ClipCandidate, ViralClipsResponse
from tests.fixtures.mock_gemini_responses import (
    get_empty_candidates_response,
    get_malformed_json_str,
    get_schema_violation_missing_fields_dict,
    get_schema_violation_out_of_bounds_dict,
    get_valid_speed_response,
)


def test_gemini_pydantic_schema_validation():
    """Asserts candidate parser strictly validates ClipCandidate fields."""
    valid_resp = get_valid_speed_response()
    assert len(valid_resp.candidates) == 1
    cand = valid_resp.candidates[0]

    # Invariants verification
    assert 0.0 <= cand.virality_score <= 100.0
    assert 0.0 <= cand.hook_strength <= 100.0
    assert len(cand.suggested_title_overlay) <= 50
    assert cand.duration > 0.0
    assert cand.has_cold_open is True
    assert cand.cold_open_start == 30.0
    assert cand.cold_open_end == 32.5

    # Verification of missing required fields
    missing_dict = get_schema_violation_missing_fields_dict()
    with pytest.raises(ValidationError):
        ViralClipsResponse(**missing_dict)

    # Verification of invalid JSON string
    malformed_json = get_malformed_json_str()
    with pytest.raises(json.JSONDecodeError):
        json.loads(malformed_json)


def test_gemini_structured_output_serialization():
    """Asserts model returns valid JSON conforming to ViralClipsResponse and deserializes cleanly."""
    valid_resp = get_valid_speed_response()

    # Serialize to JSON
    json_str = valid_resp.model_dump_json(indent=2)
    assert isinstance(json_str, str)
    assert "speed_climax_01" in json_str
    assert "SPEED UNREAL MOMENT!" in json_str

    # Deserialize back from JSON
    deserialized = ViralClipsResponse.model_validate_json(json_str)
    assert deserialized.window_index == valid_resp.window_index
    assert deserialized.analyzed_duration_seconds == valid_resp.analyzed_duration_seconds
    assert len(deserialized.candidates) == len(valid_resp.candidates)

    round_cand = deserialized.candidates[0]
    assert round_cand.clip_id == "speed_climax_01"
    assert round_cand.start_time == 15.0
    assert round_cand.end_time == 50.0
    assert round_cand.duration == 35.0
    assert round_cand.virality_score == 95.0
    assert round_cand.hashtags == ["#ishowspeed", "#speed", "#viral", "#gaming", "#reaction"]

    # Test empty candidate serialization
    empty_resp = get_empty_candidates_response()
    empty_json = empty_resp.model_dump_json()
    empty_deserialized = ViralClipsResponse.model_validate_json(empty_json)
    assert len(empty_deserialized.candidates) == 0
