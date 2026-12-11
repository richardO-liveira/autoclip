"""Unit and integration tests for the IRL Studio Profile (models, ASS, vision, renderer, GUI API)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from src.analyzers.face_tracker import (
    FaceBox,
    VisionAnalysis,
    build_crop_track,
    compute_motion_saliency_center,
)
from src.analyzers.layout_advisor import suggest_layout_from_faces
from src.analyzers.webcam_detector import SceneCropDecision, resolve_scene_crops
from src.core.config import discover_ffmpeg, get_paths
from src.core.database import get_session, init_db, reset_engine
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipRenderOverride,
    ClipStatus,
    CreatorPreset,
    CropBox,
    IrlFocusMode,
    Job,
    JobStatus,
    LayoutMode,
    NoFaceBehavior,
    PlatformType,
    SubtitlePreset,
    TrackingMode,
    TranscriptionWord,
)
from src.core.presets import is_builtin_preset, is_user_preset, list_presets, load_preset
from src.gui.api import _HEALTH_CACHE, APIError, APIRouter
from src.gui.job_runner import EventBus, JobRunner
from src.subtitles.ass_generator import compile_ass_subtitles
from src.video_engine.renderer import (
    SceneRenderSegment,
    VideoRenderEngine,
    _apply_render_override,
    build_filtergraph,
    build_irl_letterbox_blur_filtergraph,
    probe_video_dimensions,
)


@pytest.fixture
def isolated_app_env(tmp_path, monkeypatch):
    """Isolate app dirs, SQLite engine, keyring store, and health cache."""
    app_dir = tmp_path / "app_data"
    out_dir = tmp_path / "videos_out"
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(app_dir))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(out_dir))
    monkeypatch.delenv("AUTOCLIP_STORAGE_DIR", raising=False)

    vault: dict[tuple[str, str], str] = {}
    fake_keyring = SimpleNamespace(
        get_password=lambda svc, usr: vault.get((svc, usr)),
        set_password=lambda svc, usr, val: vault.__setitem__((svc, usr), val),
        delete_password=lambda svc, usr: vault.pop((svc, usr), None),
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)

    reset_engine()
    _HEALTH_CACHE["data"] = None
    init_db()
    yield {"app_dir": app_dir, "output_dir": out_dir, "vault": vault}
    reset_engine()
    _HEALTH_CACHE["data"] = None


def _create_sample_mp4(ffmpeg_bin: str, out_path: Path, duration_s: float = 4.0) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            f"{duration_s:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def _parse_ass_style_map(ass_text: str) -> dict[str, str]:
    fmt_cols: list[str] = []
    style_vals: list[str] = []
    in_styles = False
    for line in ass_text.splitlines():
        s = line.strip()
        if s == "[V4+ Styles]":
            in_styles = True
            continue
        if in_styles and s.startswith("["):
            break
        if in_styles and s.startswith("Format:"):
            fmt_cols = [c.strip() for c in s.split(":", 1)[1].split(",")]
        elif in_styles and s.startswith("Style:"):
            style_vals = [v.strip() for v in s.split(":", 1)[1].split(",")]
            break
    assert fmt_cols and len(fmt_cols) == len(style_vals)
    return dict(zip(fmt_cols, style_vals))


# ============================================================================
# 1. Presets, Models & Tracking Mode Matrix
# ============================================================================


def test_irl_studio_builtin_preset_and_models(isolated_app_env):
    names = list_presets()
    assert "default" in names
    assert is_builtin_preset("default") is True
    assert is_user_preset("default") is False

    preset = CreatorPreset(
        creator_id="irl_studio",
        name="IRL Studio",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        irl_focus_mode=IrlFocusMode.AUTO,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
        nle_framing_template_id="irl_hybrid_auto",
        auto_relocate_webcam=False,
        scene_adaptive_layout=True,
        subtitle_preset=SubtitlePreset(
            border_style=3,
            back_color="&H66000000",
            margin_l=48,
            margin_r=48,
            margin_v=340,
            reveal_mode="progressive_center",
            active_word_pop=True,
            nle_template_id="irl_pill_box",
        ),
    )
    assert preset.creator_id == "irl_studio"
    assert preset.layout_mode == LayoutMode.IRL_ADAPTIVE
    assert preset.tracking_mode == TrackingMode.FOLLOW_SPEAKER
    assert preset.irl_focus_mode == IrlFocusMode.AUTO
    assert preset.no_face_behavior == NoFaceBehavior.LETTERBOX_BLUR
    assert preset.nle_framing_template_id == "irl_hybrid_auto"
    assert preset.auto_relocate_webcam is False
    assert preset.scene_adaptive_layout is True
    assert preset.camera_crop is None
    assert preset.gameplay_crop is None

    sub = preset.subtitle_preset
    assert sub.border_style == 3
    assert sub.back_color == "&H66000000"
    assert sub.margin_l == 48
    assert sub.margin_r == 48
    assert sub.margin_v == 340
    assert sub.reveal_mode == "progressive_center"
    assert sub.active_word_pop is True
    assert sub.nle_template_id == "irl_pill_box"

    assert preset.should_use_face_tracking() is True
    assert preset.effective_tracking_mode() == TrackingMode.FOLLOW_SPEAKER

    # Default SubtitlePreset backward compatibility + field validation
    default_sub = SubtitlePreset()
    assert default_sub.border_style == 1
    assert default_sub.back_color == "&H80000000"
    assert default_sub.margin_l == 40
    assert default_sub.margin_r == 40
    assert default_sub.nle_template_id is None

    with pytest.raises(ValidationError):
        SubtitlePreset(border_style=2)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SubtitlePreset(margin_l=5)
    with pytest.raises(ValidationError):
        SubtitlePreset(margin_r=350)

    # should_use_face_tracking() & effective_tracking_mode() matrix
    wide_preset = CreatorPreset(
        creator_id="irl_wide",
        name="IRL Wide",
        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_face_tracking=True,
    )
    assert wide_preset.should_use_face_tracking() is False

    irl_static = CreatorPreset(
        creator_id="irl_static",
        name="IRL Static",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        tracking_mode=TrackingMode.STATIC,
        auto_face_tracking=True,
    )
    assert irl_static.should_use_face_tracking() is False
    assert irl_static.effective_tracking_mode() == TrackingMode.STATIC

    irl_exempt = CreatorPreset(
        creator_id="irl_exempt",
        name="IRL Exempt",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_face_tracking=False,
    )
    assert irl_exempt.should_use_face_tracking() is True
    assert irl_exempt.effective_tracking_mode() == TrackingMode.FOLLOW_SPEAKER

    legacy_split = CreatorPreset(
        creator_id="legacy_split",
        name="Legacy Split",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        tracking_mode=TrackingMode.LOCK_PRIMARY,
        auto_face_tracking=False,
    )
    assert legacy_split.effective_tracking_mode() == TrackingMode.STATIC


# ============================================================================
# 2. ASS Subtitle Compilation with BorderStyle=3 & Custom Box Margins
# ============================================================================


def test_compile_ass_subtitles_border_style_3_and_margins(tmp_path):
    clip = ClipCandidate(clip_id="irl_sub_1", start_time=0.0, end_time=4.0)
    words = [
        TranscriptionWord(word="olha", start=0.20, end=0.50),
        TranscriptionWord(word="esse", start=0.52, end=0.80),
        TranscriptionWord(word="momento", start=0.82, end=1.25),
    ]

    pill_sub = SubtitlePreset(
        border_style=3,
        back_color="&H66000000",
        outline_color="&H00112233",
        outline_width=4,
        shadow_depth=0,
        margin_l=48,
        margin_r=48,
        margin_v=340,
        reveal_mode="progressive_center",
        active_word_pop=True,
        nle_template_id="irl_pill_box",
    )
    ass_box = tmp_path / "pill_box.ass"
    compile_ass_subtitles(words, clip, pill_sub, ass_box)
    box_text = ass_box.read_text(encoding="utf-8")
    style_box = _parse_ass_style_map(box_text)

    assert style_box["BorderStyle"] == "3"
    # In BorderStyle=3, OutlineColour carries the opaque box fill color
    assert style_box["OutlineColour"] == "&H66000000"
    assert style_box["BackColour"] == "&H66000000"
    assert style_box["MarginL"] == "48"
    assert style_box["MarginR"] == "48"
    assert style_box["MarginV"] == "340"
    assert "Dialogue: 0," in box_text

    classic_sub = SubtitlePreset(
        border_style=1,
        back_color="&H80000000",
        outline_color="&H00112233",
        margin_l=64,
        margin_r=72,
    )
    ass_classic = tmp_path / "classic.ass"
    compile_ass_subtitles(words, clip, classic_sub, ass_classic)
    style_classic = _parse_ass_style_map(ass_classic.read_text(encoding="utf-8"))
    assert style_classic["BorderStyle"] == "1"
    assert style_classic["OutlineColour"] == "&H00112233"
    assert style_classic["BackColour"] == "&H80000000"
    assert style_classic["MarginL"] == "64"
    assert style_classic["MarginR"] == "72"


# ============================================================================
# 3. Motion Saliency & IRL Crop Tracking
# ============================================================================


def test_compute_motion_saliency_center_static_shake_and_object():
    base = np.full((90, 160), 40, dtype=np.uint8)

    assert compute_motion_saliency_center(None, base) is None
    assert compute_motion_saliency_center(base, base.copy()) is None

    # Global uniform brightness shift / camera exposure change -> median compensated -> None
    global_shift = np.clip(base.astype(np.int32) + 45, 0, 255).astype(np.uint8)
    assert compute_motion_saliency_center(base, global_shift) is None

    # Global shake affecting >65% of pixels -> rejected -> None
    rng = np.random.default_rng(42)
    shake = rng.integers(0, 255, size=(90, 160), dtype=np.uint8)
    assert compute_motion_saliency_center(base, shake) is None

    # Localized moving object in bottom-right (~5% of frame pixels)
    moving = base.copy()
    moving[55:80, 120:148] = 220
    center = compute_motion_saliency_center(base, moving)
    assert center is not None
    cx, cy = center
    assert 0.78 <= cx <= 0.90
    assert 0.68 <= cy <= 0.82

    # Localized motion near top-left corner is clamped >= 0.05
    corner_moving = base.copy()
    corner_moving[0:12, 0:20] = 230
    corner_center = compute_motion_saliency_center(base, corner_moving)
    assert corner_center is not None
    assert corner_center[0] >= 0.05 and corner_center[1] >= 0.05


def test_build_crop_track_irl_behaviors():
    # 1. no_face_behavior="motion_saliency" tracks localized motion smoothly
    sampled_no_face = [(i * 0.5, []) for i in range(5)]
    motion_right = [
        (0.0, None),
        (0.5, (0.85, 0.50)),
        (1.0, (0.85, 0.50)),
        (1.5, (0.85, 0.50)),
        (2.0, (0.85, 0.50)),
    ]
    kfs_motion = build_crop_track(
        sampled_faces=sampled_no_face,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        no_face_behavior="motion_saliency",
        sampled_motion_centers=motion_right,
    )
    assert len(kfs_motion) == 5
    # Frame 0 has None motion -> centered x=656; subsequent frames pan monotonically right
    assert kfs_motion[0].x == 656
    assert kfs_motion[0].x < kfs_motion[1].x < kfs_motion[2].x < kfs_motion[4].x
    assert all(kf.x % 2 == 0 and 0 <= kf.x <= (1920 - 608) for kf in kfs_motion)

    # 2. no_face_behavior="center_wide" drifts smoothly back to center and snaps on scene cut
    left_face = FaceBox(x1=0.06, y1=0.20, x2=0.22, y2=0.55, score=0.95)
    sampled_drift = [
        (0.0, [left_face]),
        (0.5, [left_face]),
        (1.0, []),
        (1.5, []),
        (3.1, []),
    ]
    kfs_center = build_crop_track(
        sampled_faces=sampled_drift,
        scene_cuts=[3.0],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        no_face_behavior="center_wide",
    )
    assert kfs_center[0].x < 100
    assert kfs_center[1].x < kfs_center[2].x < kfs_center[3].x < 656
    assert kfs_center[4].is_cut is True
    assert kfs_center[4].x == 656

    # 3. irl_focus_mode="object_motion" prefers motion over tiny background face (<0.035 area)
    #    but follows prominent close-up face (>=0.035 area)
    tiny_bg_face = FaceBox(x1=0.10, y1=0.20, x2=0.18, y2=0.35, score=0.90)  # area = 0.012
    closeup_face = FaceBox(x1=0.08, y1=0.20, x2=0.30, y2=0.58, score=0.95)  # area = 0.0836
    sampled_obj = [
        (0.0, [tiny_bg_face]),
        (0.5, [tiny_bg_face]),
        (1.0, [closeup_face]),
    ]
    motion_obj = [
        (0.0, (0.85, 0.50)),
        (0.5, (0.85, 0.50)),
        (1.0, (0.85, 0.50)),
    ]
    kfs_obj = build_crop_track(
        sampled_faces=sampled_obj,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        irl_focus_mode="object_motion",
        sampled_motion_centers=motion_obj,
    )
    # First two frames track the right-hand motion target (~1312px) rather than left tiny face
    assert kfs_obj[0].x > 1100
    assert kfs_obj[1].x > 1100
    # Once prominent close-up face on left appears, crop pans left toward it
    assert kfs_obj[2].x < kfs_obj[1].x


# ============================================================================
# 4. Scene Crop Resolution & Layout Advisor (prefer_irl)
# ============================================================================


def test_resolve_scene_crops_irl_and_suggest_layout_prefer_irl():
    # IRL_LETTERBOX_BLUR preserves full/custom camera_crop and clears gameplay_crop
    wide_preset = CreatorPreset(
        creator_id="wide",
        name="Wide",
        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
        camera_crop=CropBox(x=0, y=0, width=1920, height=1080),
        gameplay_crop=CropBox(x=200, y=0, width=900, height=1080),
    )
    dec_wide = resolve_scene_crops([[]], [], 1920, 1080, wide_preset)
    assert dec_wide.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR
    assert dec_wide.gameplay_crop is None
    assert dec_wide.camera_crop == CropBox(x=0, y=0, width=1920, height=1080)

    # IRL_ADAPTIVE + no_face_behavior=LETTERBOX_BLUR switches on empty or sparse (<25%) faces
    irl_preset = CreatorPreset(
        creator_id="irl",
        name="IRL",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        irl_focus_mode=IrlFocusMode.AUTO,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
        camera_crop=CropBox(x=656, y=0, width=608, height=1080),
    )
    face = FaceBox(x1=0.40, y1=0.20, x2=0.60, y2=0.55, score=0.95)
    assert resolve_scene_crops([[], [], []], [], 1920, 1080, irl_preset).layout_mode == LayoutMode.IRL_LETTERBOX_BLUR
    assert resolve_scene_crops([[face], [], [], [], []], [], 1920, 1080, irl_preset).layout_mode == LayoutMode.IRL_LETTERBOX_BLUR
    assert resolve_scene_crops([[face], [face], [face]], [], 1920, 1080, irl_preset).layout_mode == LayoutMode.FACE_TRACKING_9_16

    # Override to FACE_FIRST keeps 9:16 even with sparse faces
    ov_face_first = ClipRenderOverride(irl_focus_mode=IrlFocusMode.FACE_FIRST)
    assert (
        resolve_scene_crops([[face], [], [], [], []], [], 1920, 1080, irl_preset, override=ov_face_first).layout_mode
        == LayoutMode.FACE_TRACKING_9_16
    )

    # Override to ENVIRONMENT_WIDE forces IRL_LETTERBOX_BLUR even with faces
    ov_env = ClipRenderOverride(irl_focus_mode=IrlFocusMode.ENVIRONMENT_WIDE)
    assert (
        resolve_scene_crops([[face], [face]], [], 1920, 1080, irl_preset, override=ov_env).layout_mode
        == LayoutMode.IRL_LETTERBOX_BLUR
    )

    # OBJECT_MOTION avoids letterbox fallback when no faces are visible
    ov_obj = ClipRenderOverride(irl_focus_mode=IrlFocusMode.OBJECT_MOTION)
    assert (
        resolve_scene_crops([[], []], [], 1920, 1080, irl_preset, override=ov_obj).layout_mode
        == LayoutMode.FACE_TRACKING_9_16
    )

    # suggest_layout_from_faces(..., prefer_irl=...)
    empty_std = suggest_layout_from_faces([], prefer_irl=False)
    assert empty_std["layout_mode"] == "face_tracking_9_16"
    assert empty_std["suggested_irl_mode"] == "irl_adaptive"
    assert empty_std["gameplay_crop"] is None

    empty_irl = suggest_layout_from_faces([], prefer_irl=True)
    assert empty_irl["layout_mode"] == "irl_adaptive"
    assert empty_irl["gameplay_crop"] is None

    talking_head = [FaceBox(x1=0.35, y1=0.15, x2=0.65, y2=0.65, score=0.96)]
    head_irl = suggest_layout_from_faces(talking_head, prefer_irl=True)
    assert head_irl["layout_mode"] == "irl_adaptive"
    assert head_irl["gameplay_crop"] is None

    corner_webcam = [FaceBox(x1=0.04, y1=0.06, x2=0.14, y2=0.22, score=0.92)]
    webcam_irl = suggest_layout_from_faces(corner_webcam, prefer_irl=True)
    assert webcam_irl["layout_mode"] == "split_screen_preset"
    assert webcam_irl["gameplay_crop"] is not None


# ============================================================================
# 5. Renderer Filtergraphs, Overrides & Multisegment Pipeline
# ============================================================================


def test_renderer_irl_filtergraphs_override_and_multisegment():
    fg_lb_full = build_irl_letterbox_blur_filtergraph(1920, 1080)
    assert "gblur=sigma=18" in fg_lb_full
    assert "eq=brightness=-0.12:saturation=0.92" in fg_lb_full
    assert "overlay=(W-w)/2:(H-h)/2" in fg_lb_full
    assert "setdar=9/16[outv]" in fg_lb_full
    assert "[cam]" not in fg_lb_full

    fg_lb_crop = build_irl_letterbox_blur_filtergraph(1920, 1080, crop_box=(160, 0, 1600, 900))
    assert "crop=w=1600:h=900:x=160:y=0" in fg_lb_crop

    wide_preset = CreatorPreset(
        creator_id="wide_fg",
        name="Wide FG",
        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
    )
    assert "gblur=sigma=18" in build_filtergraph(wide_preset, 1920, 1080)

    irl_preset = CreatorPreset(
        creator_id="irl_fg",
        name="IRL FG",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
    )
    fg_adaptive = build_filtergraph(irl_preset, 1920, 1080, track_cmd_filename="track.cmd")
    assert "sendcmd=f='track.cmd'" in fg_adaptive
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in fg_adaptive
    assert "vstack" not in fg_adaptive

    # _apply_render_override merges IRL + NLE subtitle fields without mutating original
    base_split = CreatorPreset(
        creator_id="base_split",
        name="Base Split",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1380, y=600, width=480, height=320),
        gameplay_crop=CropBox(x=474, y=0, width=972, height=1080),
        auto_face_tracking=False,
    )
    ov = ClipRenderOverride(
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        irl_focus_mode=IrlFocusMode.OBJECT_MOTION,
        no_face_behavior=NoFaceBehavior.MOTION_SALIENCY,
        subtitle_border_style=3,
        subtitle_back_color="&H55000000",
    )
    eff = _apply_render_override(base_split, ov)
    assert base_split.layout_mode == LayoutMode.SPLIT_SCREEN_PRESET
    assert base_split.camera_crop is not None
    assert eff.layout_mode == LayoutMode.IRL_ADAPTIVE
    assert eff.camera_crop is None
    assert eff.gameplay_crop is None
    assert eff.auto_face_tracking is True
    assert eff.irl_focus_mode == IrlFocusMode.OBJECT_MOTION
    assert eff.no_face_behavior == NoFaceBehavior.MOTION_SALIENCY
    assert eff.subtitle_preset.border_style == 3
    assert eff.subtitle_preset.back_color == "&H55000000"

    # Mixed multisegment filtergraph: FACE_TRACKING_9_16 + IRL_LETTERBOX_BLUR
    engine = VideoRenderEngine(threads=2)
    seg0 = SceneRenderSegment(
        start_rel=0.0,
        end_rel=2.0,
        decision=SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16),
        track_cmd_filename="clip_sc_0.cmd",
        initial_crop_override=(656, 0, 608, 1080),
        track_filter_name="crop@track_sc_0",
    )
    seg1 = SceneRenderSegment(
        start_rel=2.0,
        end_rel=4.0,
        decision=SceneCropDecision(layout_mode=LayoutMode.IRL_LETTERBOX_BLUR),
    )
    ms_fg, audio_lbl = engine.build_multisegment_filtergraph(
        [seg0, seg1],
        irl_preset,
        1920,
        1080,
        has_audio=True,
    )
    assert "[0:V]split=2[sv_0][sv_1]" in ms_fg
    assert "[0:a]asplit=2[sa_0][sa_1]" in ms_fg
    assert "sendcmd=f='clip_sc_0.cmd',crop@track_sc_0=" in ms_fg
    assert "split=2[segsp_1_0][segsp_1_1]" in ms_fg
    assert "gblur=sigma=18" in ms_fg
    assert "concat=n=2:v=1:a=1[outv][cata_ms]" in ms_fg
    assert audio_lbl == "[cata_ms]"


# ============================================================================
# 6. End-to-End Real FFmpeg Render with irl_studio Preset
# ============================================================================


def test_render_clip_irl_studio_real_ffmpeg_adaptive_and_border_style_3(
    isolated_app_env, tmp_path, monkeypatch
):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    src_mp4 = tmp_path / "irl_source.mp4"
    _create_sample_mp4(ffmpeg_bin, src_mp4, duration_s=4.5)

    # First 2s have face -> FACE_TRACKING_9_16; next 2s have no face -> mid-clip cut to IRL_LETTERBOX_BLUR
    face_left = FaceBox(x1=0.18, y1=0.22, x2=0.34, y2=0.58, score=0.95)
    sampled_faces = [
        (0.0, [face_left]),
        (0.5, [face_left]),
        (1.0, [face_left]),
        (1.5, [face_left]),
        (2.0, []),
        (2.5, []),
        (3.0, []),
        (3.5, []),
        (3.9, []),
    ]
    vis = VisionAnalysis(
        scene_cuts=[],
        keyframes=[],
        faces_detected_count=4,
        sampled_faces=sampled_faces,
        webcam_boxes=[],
    )
    monkeypatch.setattr("src.video_engine.renderer.analyze_video_segment_vision", lambda **kwargs: vis)

    preset = CreatorPreset(
        creator_id="irl_studio_e2e",
        name="IRL Studio E2E",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        irl_focus_mode=IrlFocusMode.AUTO,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
        auto_relocate_webcam=False,
        scene_adaptive_layout=True,
        enable_cold_open=False,
        subtitle_preset=SubtitlePreset(
            border_style=3,
            back_color="&H66000000",
            margin_l=48,
            margin_r=48,
            margin_v=340,
            reveal_mode="progressive_center",
            active_word_pop=True,
            nle_template_id="irl_pill_box",
        ),
    )
    cand = ClipCandidate(
        clip_id="irl_e2e_1",
        start_time=0.0,
        end_time=4.0,
        virality_score=91.0,
        hook_strength=0.88,
    )
    words = [
        TranscriptionWord(word="olha", start=0.3, end=0.7),
        TranscriptionWord(word="essa", start=0.75, end=1.1),
        TranscriptionWord(word="vista", start=2.3, end=2.8),
        TranscriptionWord(word="incrivel", start=2.85, end=3.5),
    ]

    work_dir = tmp_path / "work_irl_e2e"
    out_mp4 = isolated_app_env["output_dir"] / "job_irl" / "irl_short.mp4"
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin, encoder="libx264")
    res = engine.render_clip(src_mp4, cand, words, preset, out_mp4, temp_dir=work_dir)

    assert res.is_valid is True
    assert res.output_path.is_file()
    assert res.file_size_bytes > 5000
    assert probe_video_dimensions(res.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)
    assert res.metrics["scene_segments"] == 2
    assert res.metrics["layout_modes_used"] == ["face_tracking_9_16", "irl_letterbox_blur"]
    assert res.metrics["face_tracking"] is True

    ass_file = work_dir / "irl_e2e_1_subs.ass"
    assert ass_file.is_file()
    style_map = _parse_ass_style_map(ass_file.read_text(encoding="utf-8"))
    assert style_map["BorderStyle"] == "3"
    assert style_map["OutlineColour"] == "&H66000000"
    assert style_map["MarginL"] == "48"
    assert style_map["MarginR"] == "48"

    # Also verify single-segment IRL_LETTERBOX_BLUR + Cold Open + ClipRenderOverride via FFmpeg
    default_preset = load_preset("default")
    co_cand = ClipCandidate(
        clip_id="irl_co_lb",
        start_time=0.0,
        end_time=2.0,
        cold_open_start=2.5,
        cold_open_end=3.5,
        virality_score=86.0,
        hook_strength=0.8,
    )
    co_override = ClipRenderOverride(
        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
        tracking_mode=TrackingMode.STATIC,
        enable_cold_open=True,
        subtitle_border_style=3,
        subtitle_back_color="&H55000000",
    )
    out_lb = isolated_app_env["output_dir"] / "job_irl" / "irl_cold_open_lb.mp4"
    res_lb = engine.render_clip(
        src_mp4,
        co_cand,
        words,
        default_preset,
        out_lb,
        temp_dir=tmp_path / "work_irl_lb",
        render_override=co_override,
    )
    assert res_lb.is_valid is True
    assert abs(res_lb.duration_seconds - 3.0) < 0.05
    assert probe_video_dimensions(res_lb.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)
    assert res_lb.metrics["layout_modes_used"] == ["irl_letterbox_blur"]


# ============================================================================
# 7. GUI API Roundtrip: Preset Saving & Clip Rerender Validation
# ============================================================================


def test_gui_api_irl_preset_and_rerender_roundtrip(isolated_app_env, tmp_path, monkeypatch):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    runner = JobRunner(EventBus())
    router = APIRouter(runner)

    # 1. Save custom IRL preset with NLE framing + NLE subtitle template (including float outline/shadow from UI sliders)
    saved = router.save_preset_payload(
        None,
        {
            "creator_id": "meu_canal_irl",
            "name": "Meu Canal IRL",
            "niche": "irl",
            "layout_mode": "irl_adaptive",
            "tracking_mode": "follow_speaker",
            "irl_focus_mode": "object_motion",
            "no_face_behavior": "motion_saliency",
            "nle_framing_template_id": "irl_action_motion",
            "auto_face_tracking": True,
            "auto_relocate_webcam": False,
            "scene_adaptive_layout": True,
            "camera_crop": None,
            "gameplay_crop": None,
            "subtitle_preset": {
                "font_name": "Montserrat ExtraBold",
                "font_size": 58,
                "primary_color": "&H00FFFFFF",
                "highlight_color": "&H004ADE80",
                "outline_color": "&H00090B10",
                "back_color": "&H66000000",
                "border_style": "3",
                "outline_width": 4.5,
                "shadow_depth": 2.5,
                "margin_v": 340,
                "margin_l": 52,
                "margin_r": 56,
                "words_per_line": 3,
                "reveal_mode": "progressive_center",
                "active_word_pop": True,
                "nle_template_id": "irl_pill_box",
            },
        },
    )

    assert saved["creator_id"] == "meu_canal_irl"
    assert saved["layout_mode"] == "irl_adaptive"
    assert saved["irl_focus_mode"] == "object_motion"
    assert saved["no_face_behavior"] == "motion_saliency"
    assert saved["nle_framing_template_id"] == "irl_action_motion"
    assert saved["subtitle_preset"]["border_style"] == 3
    assert saved["subtitle_preset"]["back_color"] == "&H66000000"
    assert saved["subtitle_preset"]["margin_l"] == 52
    assert saved["subtitle_preset"]["margin_r"] == 56
    assert saved["subtitle_preset"]["outline_width"] == 4.5
    assert saved["subtitle_preset"]["shadow_depth"] == 2.5
    assert saved["subtitle_preset"]["nle_template_id"] == "irl_pill_box"

    reloaded = load_preset("meu_canal_irl")
    assert reloaded.layout_mode == LayoutMode.IRL_ADAPTIVE
    assert reloaded.irl_focus_mode == IrlFocusMode.OBJECT_MOTION
    assert reloaded.no_face_behavior == NoFaceBehavior.MOTION_SALIENCY
    assert reloaded.nle_framing_template_id == "irl_action_motion"
    assert reloaded.subtitle_preset.border_style == 3
    assert reloaded.subtitle_preset.nle_template_id == "irl_pill_box"

    detailed = {p["creator_id"]: p for p in router.list_presets_detailed()}
    assert "default" in detailed
    assert detailed["default"]["is_builtin"] is True
    assert "meu_canal_irl" in detailed
    assert detailed["meu_canal_irl"]["subtitle_preset"]["border_style"] == 3

    # 2. suggest_preset_layout backward compatibility & prefer_irl flag
    sample_mp4 = tmp_path / "suggest_irl.mp4"
    _create_sample_mp4(ffmpeg_bin, sample_mp4, duration_s=1.0)
    sug_irl = router.suggest_preset_layout({"source": str(sample_mp4), "timestamp": 0.2, "prefer_irl": True})
    assert sug_irl["suggested_irl_mode"] == "irl_adaptive"
    assert sug_irl["layout_mode"] in {"irl_adaptive", "split_screen_preset"}

    # 3. rerender_clip validation & ClipRenderOverride persistence with IRL + NLE fields
    raw_file = get_paths().jobs_dir / "job_irl_api" / "segments" / "c1.mp4"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)

    with get_session() as session:
        session.add(
            Job(
                id="job_irl_api",
                source_url="https://example.invalid/irl.mp4",
                platform=PlatformType.LOCAL,
                creator_preset_id="irl_studio",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id="clip_irl_api_1",
                job_id="job_irl_api",
                start_time=0.0,
                end_time=4.0,
                virality_score=89.0,
                hook_strength=0.9,
                raw_segment_path=str(raw_file),
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    submitted: list[tuple] = []
    monkeypatch.setattr(runner._rerender_executor, "submit", lambda *args: submitted.append(args))

    rr = router.rerender_clip(
        "clip_irl_api_1",
        {
            "layout_mode": "irl_letterbox_blur",
            "tracking_mode": "static",
            "camera_crop": {"x": 0, "y": 0, "width": 1920, "height": 1080},
            "gameplay_crop": None,
            "irl_focus_mode": "environment_wide",
            "no_face_behavior": "letterbox_blur",
            "subtitle_border_style": "3",
            "subtitle_back_color": "&H55000000",
        },
    )
    assert rr["status"] == "rerendering"
    assert len(submitted) == 1

    with runner._rerender_lock:
        runner._rerendering_clips.discard("clip_irl_api_1")
        runner._rerendering_jobs.pop("clip_irl_api_1", None)

    with get_session() as session:
        db_clip = session.get(Clip, "clip_irl_api_1")
        assert db_clip is not None
        ov = db_clip.get_render_override()
        assert ov is not None
        assert ov.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR
        assert ov.irl_focus_mode == IrlFocusMode.ENVIRONMENT_WIDE
        assert ov.no_face_behavior == NoFaceBehavior.LETTERBOX_BLUR
        assert ov.subtitle_border_style == 3
        assert ov.subtitle_back_color == "&H55000000"

    # Invalid subtitle_border_style returns HTTP 422 via APIError
    with pytest.raises(APIError) as exc_info:
        router.rerender_clip("clip_irl_api_1", {"subtitle_border_style": 2})
    assert exc_info.value.status == 422
