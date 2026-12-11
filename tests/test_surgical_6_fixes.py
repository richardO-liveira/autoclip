"""Regression tests for the surgical 6-fix package across renderer, vision, LLM, and ingestion."""

import json
import math
from pathlib import Path

import pytest

from src.analyzers.face_tracker import CropKeyframe, FaceBox, VisionAnalysis
from src.analyzers.layout_advisor import suggest_layout_from_faces
from src.core.models import (
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    LayoutMode,
    TrackingMode,
)
from src.ingestors import ytdlp_ingestor
from src.llm_engine.gemini_client import GeminiScoringClient
from src.video_engine import renderer as renderer_mod
from src.video_engine.renderer import VideoRenderEngine, _apply_render_override


# ============================================================================
# Fix 1: Face tracking must not be discarded when preset.camera_crop is set
# ============================================================================


def test_fix1_face_tracking_9_16_with_camera_crop_not_collapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")

    suggestion = suggest_layout_from_faces(
        [FaceBox(0.45, 0.20, 0.65, 0.55, score=0.95)],
        source_width=1920,
        source_height=1080,
    )
    assert suggestion["layout_mode"] == LayoutMode.FACE_TRACKING_9_16.value
    assert suggestion["camera_crop"] is not None

    # Moving subject across the full 16:9 frame while preset.camera_crop is populated
    monkeypatch.setattr(
        renderer_mod,
        "analyze_video_segment_vision",
        lambda **kwargs: VisionAnalysis(
            scene_cuts=[],
            keyframes=[
                CropKeyframe(0.0, 120, 0, 608, 1080, False),
                CropKeyframe(1.0, 960, 0, 608, 1080, False),
            ],
            faces_detected_count=2,
            sampled_faces=[
                (0.0, [FaceBox(0.18, 0.20, 0.30, 0.50, 0.95)]),
                (1.0, [FaceBox(0.62, 0.20, 0.74, 0.50, 0.95)]),
            ],
        ),
    )

    engine = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="ft_cam",
        name="FT Cam",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        camera_crop=CropBox(**suggestion["camera_crop"]),
        auto_face_tracking=True,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    clip = ClipCandidate(clip_id="c_fix1_ft", start_time=0.0, end_time=3.0)
    cmd_name, init_crop, _, _, _ = engine._compute_tracking_plan(
        src_abs=src_mp4,
        clip=clip,
        preset=preset,
        source_w=1920,
        source_h=1080,
        work_dir=tmp_path,
        use_cold_open=False,
        co_start=None,
        co_end=None,
        cold_open_dur=0.0,
    )
    assert cmd_name == "c_fix1_ft_track.cmd"
    assert init_crop == (120, 0, 608, 1080)
    cmd_text = (tmp_path / cmd_name).read_text(encoding="utf-8")
    assert "x 120" in cmd_text
    assert "x 960" in cmd_text


@pytest.mark.parametrize(
    "layout_mode",
    [LayoutMode.SPLIT_SCREEN_PRESET, LayoutMode.PIP_OVERLAY],
)
def test_fix1_subframe_layout_with_equal_camera_crop_dims_does_not_lock_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout_mode: LayoutMode
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")

    # Keyframes have the exact same width/height as preset.camera_crop (480x360)
    monkeypatch.setattr(
        renderer_mod,
        "analyze_video_segment_vision",
        lambda **kwargs: VisionAnalysis(
            scene_cuts=[],
            keyframes=[
                CropKeyframe(0.0, 1300, 500, 480, 360, False),
                CropKeyframe(1.0, 140, 120, 480, 360, False),
            ],
            faces_detected_count=2,
            sampled_faces=[
                (0.0, [FaceBox(0.75, 0.60, 0.85, 0.80, 0.95)]),
                (1.0, [FaceBox(0.15, 0.25, 0.25, 0.45, 0.95)]),
            ],
        ),
    )

    engine = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="sub_eq",
        name="Sub Eq",
        layout_mode=layout_mode,
        camera_crop=CropBox(x=1300, y=500, width=480, height=360),
        auto_face_tracking=True,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    clip = ClipCandidate(clip_id=f"c_eq_{layout_mode.value}", start_time=0.0, end_time=3.0)
    cmd_name, init_crop, _, _, _ = engine._compute_tracking_plan(
        src_abs=src_mp4,
        clip=clip,
        preset=preset,
        source_w=1920,
        source_h=1080,
        work_dir=tmp_path,
        use_cold_open=False,
        co_start=None,
        co_end=None,
        cold_open_dur=0.0,
    )
    assert cmd_name is not None
    assert init_crop == (1300, 500, 480, 360)
    cmd_text = (tmp_path / cmd_name).read_text(encoding="utf-8")
    assert "x 140" in cmd_text
    assert "y 120" in cmd_text


# ============================================================================
# Fix 2: tracking_mode override activates tracking when auto_face_tracking is None
# ============================================================================


@pytest.mark.parametrize("target_mode", [TrackingMode.FOLLOW_SPEAKER, TrackingMode.LOCK_PRIMARY])
def test_fix2_tracking_mode_override_enables_tracking_when_auto_is_none(
    target_mode: TrackingMode,
) -> None:
    preset = CreatorPreset(
        creator_id="default_none",
        name="Default None",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1400, y=600, width=480, height=360),
        auto_face_tracking=None,
        tracking_mode=TrackingMode.STATIC,
    )
    assert preset.auto_face_tracking is None
    assert preset.should_use_face_tracking() is False

    eff = _apply_render_override(preset, ClipRenderOverride(tracking_mode=target_mode))
    assert eff.auto_face_tracking is True
    assert eff.tracking_mode == target_mode
    assert eff.should_use_face_tracking() is True
    assert eff.effective_tracking_mode() == target_mode


def test_fix2_tracking_mode_static_override_still_disables_tracking() -> None:
    preset = CreatorPreset(
        creator_id="none_to_static",
        name="None to Static",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        auto_face_tracking=None,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
    )
    eff = _apply_render_override(preset, ClipRenderOverride(tracking_mode=TrackingMode.STATIC))
    assert eff.auto_face_tracking is False
    assert eff.should_use_face_tracking() is False


# ============================================================================
# Fix 3: HTTP 503 / 5xx & fragment errors not misclassified as VideoNotFoundError
# ============================================================================


@pytest.mark.parametrize(
    "err_text",
    [
        "ERROR: [youtube] abc123: HTTP Error 503: Service Unavailable",
        "ERROR: unable to download video data: HTTP Error 503: Service Unavailable",
        "ERROR: 503 Service Unavailable",
        "ERROR: HTTP Error 502: Bad Gateway",
        "ERROR: HTTP Error 500: Internal Server Error",
        "ERROR: 504 Gateway Timeout",
        "ERROR: fragment 12 not found, skipping",
    ],
)
def test_fix3_5xx_and_fragment_errors_are_retryable_not_fatal(err_text: str) -> None:
    classified = ytdlp_ingestor._classify_ytdlp_error(
        RuntimeError(err_text),
        "default",
        ytdlp_ingestor.IngestionError,
    )
    assert not isinstance(classified, ytdlp_ingestor.VideoNotFoundError)
    if "not found" not in err_text.lower():
        assert isinstance(classified, ytdlp_ingestor._RetryableExtractionError)


def test_fix3_rate_limit_and_format_errors_precede_fatal_terms() -> None:
    rl = ytdlp_ingestor._classify_ytdlp_error(
        RuntimeError("ERROR: HTTP Error 429: Too Many Requests (unavailable)"),
        "default",
        ytdlp_ingestor.IngestionError,
    )
    assert isinstance(rl, ytdlp_ingestor.RateLimitOrForbiddenError)

    fmt = ytdlp_ingestor._classify_ytdlp_error(
        RuntimeError("ERROR: [youtube] xyz: Requested format is not available"),
        "web_creator",
        ytdlp_ingestor.IngestionError,
    )
    assert isinstance(fmt, ytdlp_ingestor._RetryableExtractionError)


@pytest.mark.parametrize(
    "fatal_text",
    [
        "ERROR: [youtube] abc: Video unavailable",
        "ERROR: [youtube] abc: Video is unavailable",
        "ERROR: [youtube] abc: This video is private",
        "ERROR: [youtube] abc: This video has been removed for violating Terms of Service",
        "ERROR: [youtube] abc: Video not found",
    ],
)
def test_fix3_real_unavailable_and_private_videos_remain_fatal(fatal_text: str) -> None:
    classified = ytdlp_ingestor._classify_ytdlp_error(
        RuntimeError(fatal_text),
        "default",
        ytdlp_ingestor.IngestionError,
    )
    assert isinstance(classified, ytdlp_ingestor.VideoNotFoundError)


# ============================================================================
# Fix 4: Preserve valid Gemini candidates with 0/0 or partial cold_open fields
# ============================================================================


def test_fix4_parse_structured_response_sanitizes_invalid_cold_open_fields() -> None:
    raw = json.dumps(
        {
            "window_index": 2,
            "analyzed_duration_seconds": 120.0,
            "candidates": [
                {
                    "clip_id": "zero_co",
                    "start_time": 10.0,
                    "end_time": 45.0,
                    "cold_open_start": 0,
                    "cold_open_end": 0,
                    "virality_score": 88.0,
                },
                {
                    "clip_id": "partial_co",
                    "start_time": 50.0,
                    "end_time": 85.0,
                    "cold_open_start": 60.0,
                    "virality_score": 84.0,
                },
                {
                    "clip_id": "inverted_co",
                    "start_time": 90.0,
                    "end_time": 125.0,
                    "cold_open_start": 105.0,
                    "cold_open_end": 100.0,
                    "virality_score": 82.0,
                },
                {
                    "clip_id": "negative_co",
                    "start_time": 130.0,
                    "end_time": 165.0,
                    "cold_open_start": -1.5,
                    "cold_open_end": 2.0,
                    "virality_score": 81.0,
                },
                {
                    "clip_id": "nan_co",
                    "start_time": 170.0,
                    "end_time": 205.0,
                    "cold_open_start": "NaN",
                    "cold_open_end": 180.0,
                    "virality_score": 80.0,
                },
                {
                    "clip_id": "valid_co",
                    "start_time": 210.0,
                    "end_time": 250.0,
                    "cold_open_start": 235.0,
                    "cold_open_end": 237.5,
                    "virality_score": 92.0,
                },
                {
                    "clip_id": "bad_main_interval",
                    "start_time": 300.0,
                    "end_time": 290.0,
                    "cold_open_start": 0,
                    "cold_open_end": 0,
                    "virality_score": 99.0,
                },
            ],
        }
    )

    parsed = GeminiScoringClient._parse_structured_response(raw)
    by_id = {c.clip_id: c for c in parsed.candidates}

    assert set(by_id.keys()) == {
        "zero_co",
        "partial_co",
        "inverted_co",
        "negative_co",
        "nan_co",
        "valid_co",
    }
    for cid in ("zero_co", "partial_co", "inverted_co", "negative_co", "nan_co"):
        assert by_id[cid].cold_open_start is None
        assert by_id[cid].cold_open_end is None
        assert math.isfinite(by_id[cid].duration)

    assert by_id["valid_co"].cold_open_start == 235.0
    assert by_id["valid_co"].cold_open_end == 237.5


# ============================================================================
# Fix 5: Semi-open [s, e) sample partitioning prevents frame leakage across cuts
# ============================================================================


def test_fix5_build_intervals_for_vis_prevents_adjacent_scene_frame_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scene 0 [0.0, 5.0) has a webcam face; Scene 1 [5.0, 10.0] has NO face (IRL letterbox blur).
    # Samples near the boundary (4.95, 5.0, 5.05) must not leak across the cut at t=5.0.
    webcam_face = FaceBox(0.05, 0.05, 0.16, 0.22, score=0.95)
    guest_face = FaceBox(0.45, 0.25, 0.65, 0.60, score=0.95)

    captured_samples: list[list[tuple[float, list[FaceBox]]]] = []
    captured_motions: list[object] = []
    orig_build_track = renderer_mod.build_crop_track

    def _spy_build_crop_track(*args, **kwargs):
        captured_samples.append(list(kwargs.get("sampled_faces", [])))
        captured_motions.append(kwargs.get("sampled_motion_centers"))
        return orig_build_track(*args, **kwargs)

    monkeypatch.setattr(renderer_mod, "build_crop_track", _spy_build_crop_track)

    vis = VisionAnalysis(
        scene_cuts=[5.0],
        keyframes=[],
        sampled_faces=[
            (0.0, [webcam_face]),
            (2.5, [webcam_face]),
            (4.95, [webcam_face]),
            (5.0, [guest_face]),
            (5.05, [guest_face]),
            (7.5, [guest_face]),
            (10.0, [guest_face]),
        ],
        sampled_motion_centers=[
            (0.0, (0.10, 0.10)),
            (4.95, (0.12, 0.12)),
            (5.0, (0.55, 0.45)),
            (5.05, (0.56, 0.45)),
            (10.0, (0.58, 0.45)),
        ],
    )

    eng = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="p_leak",
        name="P Leak",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        auto_face_tracking=True,
        scene_adaptive_layout=True,
        auto_relocate_webcam=False,
    )
    segs = eng._build_intervals_for_vis(
        vis=vis,
        seg_duration=10.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=preset,
        work_dir=tmp_path,
        clip_id="leak_test",
        seg_prefix="sc",
    )

    assert len(segs) == 2
    assert len(captured_samples) == 2

    seg0_ts = [t for t, _ in captured_samples[0]]
    seg1_ts = [t for t, _ in captured_samples[1]]
    assert seg0_ts == [0.0, 2.5, 4.95]
    assert seg1_ts == [0.0, 0.05, 2.5, 5.0]

    assert captured_motions[0] == [(0.0, (0.10, 0.10)), (4.95, (0.12, 0.12))]
    assert captured_motions[1] == [(0.0, (0.55, 0.45)), (0.05, (0.56, 0.45)), (5.0, (0.58, 0.45))]


def test_fix5_build_intervals_for_vis_uses_tolerance_fallback_only_when_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    face = FaceBox(0.45, 0.25, 0.65, 0.60, score=0.95)
    captured_samples: list[list[tuple[float, list[FaceBox]]]] = []
    orig_build_track = renderer_mod.build_crop_track

    def _spy_build_crop_track(*args, **kwargs):
        captured_samples.append(list(kwargs.get("sampled_faces", [])))
        return orig_build_track(*args, **kwargs)

    monkeypatch.setattr(renderer_mod, "build_crop_track", _spy_build_crop_track)

    # Segment 1 [5.0, 10.0] has zero samples inside [5.0, 10.0], only one at 4.95 (within 0.08s)
    vis = VisionAnalysis(
        scene_cuts=[5.0],
        keyframes=[],
        sampled_faces=[
            (0.0, [face]),
            (4.95, [face]),
        ],
    )
    eng = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="p_fb",
        name="P FB",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        auto_face_tracking=True,
        scene_adaptive_layout=True,
        auto_relocate_webcam=False,
    )
    segs = eng._build_intervals_for_vis(
        vis=vis,
        seg_duration=10.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=preset,
        work_dir=tmp_path,
        clip_id="fb_test",
        seg_prefix="sc",
    )
    assert len(segs) >= 1
    assert captured_samples[1] == [(0.0, [face])]


# ============================================================================
# Fix 6: Main clip vision runs before cold open and seeds primary_embedding
# ============================================================================


def test_fix6_main_vision_runs_before_cold_open_and_seeds_reference_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")

    main_emb = [0.1, 0.2, 0.3, 0.4]
    co_emb = [0.9, 0.1, 0.0, 0.0]
    calls: list[dict] = []

    def _fake_analyze(**kwargs):
        calls.append(dict(kwargs))
        if kwargs["start_time"] == 100.0:
            return VisionAnalysis(
                scene_cuts=[12.0],
                keyframes=[
                    CropKeyframe(0.0, 400, 0, 608, 1080, False),
                    CropKeyframe(2.0, 520, 0, 608, 1080, False),
                ],
                faces_detected_count=2,
                primary_embedding=main_emb,
            )
        return VisionAnalysis(
            scene_cuts=[1.0],
            keyframes=[
                CropKeyframe(0.0, 200, 0, 608, 1080, False),
                CropKeyframe(1.0, 260, 0, 608, 1080, False),
            ],
            faces_detected_count=2,
            primary_embedding=co_emb,
        )

    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", _fake_analyze)

    engine = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="co_order",
        name="CO Order",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        tracking_mode=TrackingMode.LOCK_PRIMARY,
        auto_face_tracking=True,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    clip = ClipCandidate(
        clip_id="c_fix6",
        start_time=100.0,
        end_time=140.0,
        cold_open_start=125.0,
        cold_open_end=127.5,
    )

    cmd_name, init_crop, cuts_total, co_vis, main_vis = engine._compute_tracking_plan(
        src_abs=src_mp4,
        clip=clip,
        preset=preset,
        source_w=1920,
        source_h=1080,
        work_dir=tmp_path,
        use_cold_open=True,
        co_start=125.0,
        co_end=127.5,
        cold_open_dur=2.5,
        vad_intervals=[(24.0, 28.0)],
    )

    assert len(calls) == 2
    # Main clip analyzed first without cold-open contamination
    assert calls[0]["start_time"] == 100.0
    assert calls[0]["end_time"] == 140.0
    assert calls[0]["reference_embeddings"] is None
    assert calls[0]["vad_intervals"] == [(124.0, 128.0)]

    # Cold open analyzed second using main_vis.primary_embedding and overlapped co_vad
    assert calls[1]["start_time"] == 125.0
    assert calls[1]["end_time"] == 127.5
    assert calls[1]["reference_embeddings"] == [main_emb]
    assert calls[1]["vad_intervals"] == [(125.0, 127.5)]

    assert cuts_total == 2
    assert main_vis is not None and main_vis.primary_embedding == main_emb
    assert co_vis is not None and co_vis.primary_embedding == co_emb
    assert cmd_name == "c_fix6_track.cmd"
    assert init_crop == (200, 0, 608, 1080)

    cmd_lines = (tmp_path / cmd_name).read_text(encoding="utf-8").splitlines()
    # Chronological order: cold open (0.000, 1.000) followed by main clip shifted by +2.500s
    expected_prefixes = [
        "0.000 [enter] crop@track x 200",
        "1.000 [enter] crop@track x 260",
        "2.500 [enter] crop@track x 400",
        "4.500 [enter] crop@track x 520",
    ]
    indices = [
        next((i for i, ln in enumerate(cmd_lines) if ln.startswith(pref)), -1)
        for pref in expected_prefixes
    ]
    assert all(idx >= 0 for idx in indices), f"Missing expected lines in {cmd_lines}"
    assert indices == sorted(indices) and len(set(indices)) == 4
