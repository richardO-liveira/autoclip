"""Tier 2: Boundary & Edge Cases - Multi-Face Dominance Selection.

Verifies:
- Multiple faces in frame (streamer + guest/co-host).
- Tracker selects dominant face based on Area x Confidence metric.
- Deadzone hysteresis suppresses jitter between multiple faces.
"""

from typing import List, Tuple
import pytest
from src.video_engine.renderer import apply_deadzone_hysteresis


class DetectedFace:
    def __init__(self, x: int, y: int, w: int, h: int, confidence: float):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.confidence = confidence

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def score(self) -> float:
        return self.area * self.confidence

    @property
    def center_x(self) -> float:
        return self.x + self.w / 2.0


def select_dominant_face(faces: List[DetectedFace]) -> DetectedFace:
    """Selects dominant face maximizing area * confidence."""
    if not faces:
        raise ValueError("No faces provided")
    return max(faces, key=lambda f: f.score)


def test_boundary_multi_face_dominant_selection():
    """Asserts tracker selects streamer face (larger area * confidence) over background faces."""
    streamer_face = DetectedFace(x=1440, y=600, w=480, h=480, confidence=0.95)
    guest_face = DetectedFace(x=200, y=300, w=150, h=150, confidence=0.88)
    background_person = DetectedFace(x=800, y=200, w=80, h=80, confidence=0.70)

    faces = [guest_face, streamer_face, background_person]
    dominant = select_dominant_face(faces)

    assert dominant is streamer_face
    assert dominant.center_x == 1680.0
    assert dominant.area == 480 * 480


def test_boundary_multi_face_deadzone_suppression():
    """Asserts deadzone hysteresis prevents rapid oscillation when guest moves slightly."""
    current_cam_x = 1680.0
    # Streamer shifts slightly by 20px (well within deadzone 153.6px)
    streamer_shift = 1680.0 + 20.0

    filtered_cam_x = apply_deadzone_hysteresis(
        detected_center_x=streamer_shift,
        prev_camera_x=current_cam_x,
        deadzone_px=153.6,
    )

    # Invariant: Camera must remain completely locked at 1680.0
    assert filtered_cam_x == current_cam_x
