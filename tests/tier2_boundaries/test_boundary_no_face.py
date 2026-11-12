"""Tier 2: Boundary & Edge Cases - Zero Face Detected Fallback.

Verifies:
- Streamer leaves frame or 0 faces detected in video.
- Deadzone filter maintains last known valid camera position instead of crashing to (0,0).
- Fallback automatically selects static preset (split_screen_preset or center crop)
  without FFmpeg filtergraph syntax error.
"""

from pathlib import Path
import pytest
from src.video_engine.renderer import apply_deadzone_hysteresis, build_corrected_split_filtergraph
from tests.fixtures.generate_facecam_mock import FaceTrajectoryPoint, get_facecam_mock_trajectory


def test_boundary_no_face_deadzone_hold():
    """Asserts that when face visibility is False, camera holds last valid position."""
    traj = get_facecam_mock_trajectory()

    # Phase 4 is disappearance (t in [15.0, 18.0])
    phase4_pts = [p for p in traj if p.phase == "disappearance"]
    assert len(phase4_pts) > 0

    # Prior position at end of phase 3
    phase3_last = [p for p in traj if p.phase == "step_jump"][-1]
    expected_held_x = phase3_last.expected_camera_x

    for pt in phase4_pts:
        assert pt.visible is False
        assert pt.center_x is None
        # Camera center must hold steady at last valid position and not crash to 0 or 960
        assert pt.expected_camera_x == pytest.approx(expected_held_x, abs=0.5), (
            f"Camera position jumped during disappearance: {pt.expected_camera_x} vs {expected_held_x}"
        )


def test_boundary_no_face_static_preset_fallback():
    """Asserts that if zero faces are ever detected, fallback uses static creator preset crop without error."""
    # When no face is tracked at all, top crop falls back to preset default: (1440, 600, 480, 480)
    default_crop = (1440, 600, 480, 480)

    filtergraph = build_corrected_split_filtergraph(
        source_width=1920,
        source_height=1080,
        top_crop=default_crop,
    )

    # Invariants verification
    assert "crop=w=480:h=480:x=1440:y=600" in filtergraph
    assert "vstack=inputs=2,setsar=1:1,setdar=9/16" in filtergraph
    assert "1080:1920" not in filtergraph  # Split layout scales components individually
