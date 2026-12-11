"""Regression tests for unique internal pad labels in multi-segment filtergraphs."""

import re
from collections import Counter

from src.analyzers.webcam_detector import SceneCropDecision
from src.core.models import CreatorPreset, CropBox, LayoutMode
from src.video_engine.renderer import SceneRenderSegment, VideoRenderEngine


def _extract_output_pads(filtergraph: str) -> list[str]:
    """Extract all output pad labels produced by filter chains in a filtergraph."""
    pads: list[str] = []
    for chain in filtergraph.split(";"):
        m = re.search(r"((?:\[[A-Za-z0-9_:]+\])+)\s*$", chain.strip())
        if m:
            pads.extend(re.findall(r"\[([A-Za-z0-9_:]+)\]", m.group(1)))
    return pads


def test_multisegment_filtergraph_has_no_duplicate_output_pads() -> None:
    engine = VideoRenderEngine()
    preset = CreatorPreset(
        creator_id="test_creator",
        name="Test Creator",
        layout_mode=LayoutMode.AUTO_ADAPTIVE,
        camera_crop=CropBox(x=1400, y=600, width=480, height=480),
        gameplay_crop=CropBox(x=0, y=0, width=972, height=1080),
    )

    segments = [
        SceneRenderSegment(
            start_rel=0.0,
            end_rel=3.0,
            decision=SceneCropDecision(
                layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
                camera_crop=CropBox(x=1400, y=600, width=480, height=480),
                gameplay_crop=CropBox(x=0, y=0, width=972, height=1080),
            ),
            crops_in_source_space=True,
        ),
        SceneRenderSegment(
            start_rel=3.0,
            end_rel=8.0,
            decision=SceneCropDecision(
                layout_mode=LayoutMode.PIP_OVERLAY,
                camera_crop=CropBox(x=40, y=60, width=400, height=300),
                pip_position="top_left",
            ),
            crops_in_source_space=True,
        ),
        SceneRenderSegment(
            start_rel=8.0,
            end_rel=12.0,
            decision=SceneCropDecision(
                layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
            ),
            crops_in_source_space=True,
        ),
        SceneRenderSegment(
            start_rel=12.0,
            end_rel=16.0,
            decision=SceneCropDecision(
                layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                camera_crop=CropBox(x=40, y=120, width=500, height=400),
                camera_2_crop=CropBox(x=1200, y=120, width=500, height=400),
                gameplay_crop=CropBox(x=400, y=540, width=972, height=540),
            ),
            crops_in_source_space=True,
        ),
    ]

    fg, audio_label = engine.build_multisegment_filtergraph(
        segments=segments,
        base_preset=preset,
        source_w=1920,
        source_h=1080,
        has_audio=True,
    )

    assert audio_label == "[cata_ms]"
    out_pads = _extract_output_pads(fg)
    counts = Counter(out_pads)
    duplicates = {pad: cnt for pad, cnt in counts.items() if cnt > 1}
    assert not duplicates, f"Duplicate output pad labels in filtergraph: {duplicates}"
