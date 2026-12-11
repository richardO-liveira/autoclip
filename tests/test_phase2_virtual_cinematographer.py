"""Unit and FFmpeg integration tests for Phase 2 Virtual Cinematographer.

Covers:
1. Automatic tripod lock on micro-movements (tripod > smooth > dynamic).
2. Zero-lag smooth pan without overshoot and velocity-capped ease-in-out.
3. Exact hard cuts on scene_cuts, track_id switch, and spatial jump without drag.
4. Eye-landmark + headroom cinematographic framing.
5. Subtitle-aware framing (MarginV) directly and through renderer.py + overrides.
6. Safe adaptive zoom (9:16, <= 2.2x), OBS webcam bounds clamping, and real FFmpeg sendcmd render.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.analyzers.face_tracker import (
    CropKeyframe,
    FaceBox,
    VisionAnalysis,
    _target_crop_for_face,
    build_crop_track,
    write_sendcmd_script,
)
from src.analyzers.webcam_detector import WebcamOverlayBox
from src.core.config import discover_ffmpeg
from src.core.models import (
    CameraStability,
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    LayoutMode,
    SubtitlePreset,
    TrackingMode,
)
from src.video_engine.renderer import (
    VideoRenderEngine,
    _compute_subtitle_safe_bottom_ratio,
    probe_video_dimensions,
)


def _eye_landmarks(cx: float, eye_y: float) -> tuple[tuple[float, float], ...]:
    return (
        (cx - 0.02, eye_y),
        (cx + 0.02, eye_y),
        (cx, eye_y + 0.04),
        (cx - 0.015, eye_y + 0.08),
        (cx + 0.015, eye_y + 0.08),
    )


def test_tripod_automatic_lock_and_stability_hierarchy() -> None:
    # Micro-sway of +/- 3.5% width (+/- 67px in 1920p) around center 0.50:
    # - tripod (deadzone 8.5%) -> 100% locked on median (zero jitter)
    # - smooth (deadzone 4.5%) -> also locked on median (3.5% <= 4.5%)
    # - dynamic (deadzone 2.5%) -> follows the sway smoothly
    offsets = [0.0, 0.02, -0.03, 0.035, -0.025, 0.015, -0.01, 0.0]
    sampled = [
        (
            round(i * 0.25, 3),
            [
                FaceBox(
                    x1=0.44 + dx,
                    y1=0.22,
                    x2=0.56 + dx,
                    y2=0.52,
                    score=0.95,
                    landmarks=_eye_landmarks(0.50 + dx, 0.32),
                    track_id=1,
                )
            ],
        )
        for i, dx in enumerate(offsets)
    ]

    kfs_tripod = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="tripod",
    )
    assert len({kf.x for kf in kfs_tripod}) == 1
    assert len({kf.y for kf in kfs_tripod}) == 1

    kfs_smooth = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="smooth",
    )
    assert len({kf.x for kf in kfs_smooth}) == 1

    kfs_dynamic = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="dynamic",
    )
    assert len({kf.x for kf in kfs_dynamic}) > 1


def test_zero_lag_smooth_pan_without_overshoot_and_velocity_cap() -> None:
    # Continuous walk from cx=0.20 to cx=0.80 over 3.0s at 6 FPS (19 frames)
    dt = 1.0 / 6.0
    n_frames = 19
    ts = [round(i * dt, 3) for i in range(n_frames)]
    cxs = [0.20 + 0.60 * (i / (n_frames - 1)) for i in range(n_frames)]
    sampled = [
        (
            t,
            [
                FaceBox(
                    x1=cx - 0.06,
                    y1=0.22,
                    x2=cx + 0.06,
                    y2=0.52,
                    score=0.95,
                    landmarks=_eye_landmarks(cx, 0.32),
                    track_id=1,
                )
            ],
        )
        for t, cx in zip(ts, cxs)
    ]

    max_vel = 550.0  # px/s
    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="smooth",
        max_pan_px_per_sec=max_vel,
    )
    raw_xs = [cx * 1920.0 - 304.0 for cx in cxs]
    out_xs = [float(kf.x) for kf in kfs]

    # Zero overshoot: all outputs strictly within [min(raw), max(raw)] (within 2px even-rounding)
    assert min(out_xs) >= min(raw_xs) - 2.0
    assert max(out_xs) <= max(raw_xs) + 2.0

    # Zero-lag in the middle of the linear ramp (causal EMA with alpha=0.24 lags by ~122px!)
    mid_errors = [abs(out_xs[i] - raw_xs[i]) for i in range(4, n_frames - 4)]
    assert max(mid_errors) <= 12.0, f"Expected near-zero phase lag, got errors={mid_errors}"

    # Strict velocity cap compliance (+ even quantization tolerance)
    for i in range(1, len(kfs)):
        dt_i = kfs[i].timestamp - kfs[i - 1].timestamp
        vel_x = abs(kfs[i].x - kfs[i - 1].x) / max(1e-3, dt_i)
        assert vel_x <= max_vel + 16.0


def test_clean_hard_cuts_on_track_id_switch_and_scene_cut_without_drag(tmp_path: Path) -> None:
    # Two speakers within 0.14 normalized distance (< hard_cut_jump_ratio=0.18),
    # differentiated by persistent track_id=1 vs track_id=2 -> still hard-cuts cleanly!
    f_a = FaceBox(0.24, 0.22, 0.36, 0.50, score=0.95, mouth_motion=0.9, track_id=1)
    f_b = FaceBox(0.38, 0.22, 0.50, 0.50, score=0.95, mouth_motion=0.95, track_id=2)

    sampled = [
        (0.0, [f_a]),
        (0.2, [f_a]),
        (0.4, [f_a]),
        (0.6, [f_b]),
        (0.8, [f_b]),
        (1.0, [f_b]),
    ]
    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        hard_cut_jump_ratio=0.18,
    )
    ax = int(round(0.30 * 1920 - 304)) & ~1
    bx = int(round(0.44 * 1920 - 304)) & ~1
    assert all(kf.x == ax for kf in kfs[:3])
    assert kfs[3].is_cut is True
    assert all(kf.x == bx for kf in kfs[3:])

    # Verify sendcmd emits 1 instant command on cut without intermediate interpolation frames
    cmd_path = write_sendcmd_script(kfs, tmp_path / "track_cut.cmd", source_width=1920, source_height=1080)
    assert cmd_path is not None
    lines = cmd_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("0.600 [enter] crop@track x ")


def test_eye_landmark_and_headroom_cinematographic_framing() -> None:
    # 4K source (3840x2160) -> 608x1080 crop (tall headroom test)
    # Face box y1=0.30..0.50 (height=0.20 = 432px), eyes at y=0.38 (820.8px)
    face_with_lm = FaceBox(
        x1=0.45,
        y1=0.30,
        x2=0.55,
        y2=0.50,
        score=0.96,
        landmarks=_eye_landmarks(0.50, 0.38),
    )
    rx, ry = _target_crop_for_face(
        face_with_lm,
        source_width=3840,
        source_height=2160,
        crop_width=608,
        crop_height=1080,
    )
    eye_y_px = 0.38 * 2160.0
    eye_in_crop_ratio = (eye_y_px - ry) / 1080.0
    # Eyes placed in upper third (~33%-38%)
    assert 0.32 <= eye_in_crop_ratio <= 0.39
    # Headroom above forehead/crown (face top - 0.32 * face_h) is preserved (>= 0)
    crown_px = 0.30 * 2160.0 - 0.32 * (0.20 * 2160.0)
    assert ry <= crown_px
    # Chin is not clipped
    assert (0.50 * 2160.0) <= (ry + 1080.0)


def test_subtitle_aware_framing_direct_and_renderer_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Tall 4K frame (3840x2160), crop 608x1080:
    # 1. Realistic face height (0.20 = 432px) fits comfortably above high MarginV (520/1920)
    #    and shifts crop downward (raising face) so chin stays above the subtitle zone.
    face = FaceBox(
        x1=0.45,
        y1=0.45,
        x2=0.55,
        y2=0.65,
        score=0.95,
        landmarks=_eye_landmarks(0.50, 0.525),
    )
    _, y_no_sub = _target_crop_for_face(face, 3840, 2160, 608, 1080, subtitle_safe_bottom_ratio=0.0)
    _, y_with_sub = _target_crop_for_face(face, 3840, 2160, 608, 1080, subtitle_safe_bottom_ratio=520.0 / 1920.0)

    assert y_with_sub > y_no_sub
    chin_px = 0.65 * 2160.0 + 0.06 * (0.20 * 2160.0)
    usable_bottom_px = y_with_sub + (1.0 - 520.0 / 1920.0) * 1080.0
    assert chin_px <= usable_bottom_px + 2.0

    # 2. Extreme close-up taller than usable_h still never decapitates the crown
    huge_face = FaceBox(x1=0.45, y1=0.45, x2=0.55, y2=0.72, score=0.95, landmarks=_eye_landmarks(0.50, 0.54))
    _, y_huge = _target_crop_for_face(huge_face, 3840, 2160, 608, 1080, subtitle_safe_bottom_ratio=520.0 / 1920.0)
    crown_huge_px = 0.45 * 2160.0 - 0.32 * (0.27 * 2160.0)
    assert y_huge <= crown_huge_px + 1e-6

    # Verify renderer._compute_subtitle_safe_bottom_ratio & ClipRenderOverride propagation
    preset = CreatorPreset(
        creator_id="sub_test",
        name="Sub Test",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        subtitle_preset=SubtitlePreset(margin_v=360, alignment=2),
    )
    assert _compute_subtitle_safe_bottom_ratio(preset) == pytest.approx(360.0 / 1920.0, abs=1e-4)

    top_sub_preset = CreatorPreset(
        creator_id="top_sub",
        name="Top Sub",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        subtitle_preset=SubtitlePreset(margin_v=360, alignment=8),
    )
    assert _compute_subtitle_safe_bottom_ratio(top_sub_preset) == 0.0

    captured_kwargs: list[dict] = []
    from src.video_engine import renderer as renderer_mod

    orig_build = renderer_mod.build_crop_track

    def _spy_build(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(renderer_mod, "build_crop_track", _spy_build)
    eng = VideoRenderEngine(enable_face_tracking=True)
    ov = ClipRenderOverride(subtitle_margin_v=480)
    eff = renderer_mod._apply_render_override(preset, ov)
    vis = VisionAnalysis(
        scene_cuts=[],
        keyframes=[],
        faces_detected_count=2,
        sampled_faces=[(0.0, [face]), (0.5, [face])],
    )
    eng._build_intervals_for_vis(
        vis=vis,
        seg_duration=2.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=eff,
        work_dir=tmp_path,
        clip_id="sub_ov",
        seg_prefix="sc",
    )
    assert captured_kwargs
    assert captured_kwargs[0]["subtitle_safe_bottom_ratio"] == pytest.approx(480.0 / 1920.0, abs=1e-4)
    assert captured_kwargs[0]["adaptive_zoom"] is True


def test_safe_adaptive_zoom_and_obs_webcam_bounds() -> None:
    # 1. Wide shot (face height = 0.08 < 0.10) on 1920x1080 -> zooms in safely (<= 2.2x upscale)
    wide_face = FaceBox(0.45, 0.30, 0.51, 0.38, score=0.95, track_id=1)
    kfs_1080 = build_crop_track(
        sampled_faces=[(0.0, [wide_face]), (0.5, [wide_face])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        adaptive_zoom=True,
        max_upscale=2.2,
    )
    assert kfs_1080[0].width < 608 and kfs_1080[0].height < 1080
    assert (1080.0 / kfs_1080[0].width) <= 2.201
    assert (1920.0 / kfs_1080[0].height) <= 2.201
    assert abs((kfs_1080[0].width / kfs_1080[0].height) - (9.0 / 16.0)) < 0.01

    # 2. 720p source (1280x720, base 406x720): 1920/720 = 2.67x > 2.2x -> must NOT zoom beyond base
    kfs_720 = build_crop_track(
        sampled_faces=[(0.0, [wide_face]), (0.5, [wide_face])],
        scene_cuts=[],
        source_width=1280,
        source_height=720,
        crop_width=406,
        crop_height=720,
        adaptive_zoom=True,
        max_upscale=2.2,
    )
    assert (kfs_720[0].width, kfs_720[0].height) == (406, 720)

    # 3. Close-up face (height = 0.25 >= 0.14) -> stays unzoomed at base (608, 1080)
    closeup = FaceBox(0.40, 0.20, 0.58, 0.45, score=0.95, track_id=1)
    kfs_close = build_crop_track(
        sampled_faces=[(0.0, [closeup]), (0.5, [closeup])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        adaptive_zoom=True,
    )
    assert (kfs_close[0].width, kfs_close[0].height) == (608, 1080)

    # 4. OBS webcam bounds clamping remains strict even with landmarks & adaptive_zoom=True
    bx, by, bw, bh = 1520, 20, 380, 260
    wb = WebcamOverlayBox(
        x1=bx / 1920.0,
        y1=by / 1080.0,
        x2=(bx + bw) / 1920.0,
        y2=(by + bh) / 1080.0,
        confidence=0.95,
        corner="top_right",
    )
    wb_face = FaceBox(
        x1=0.82,
        y1=0.05,
        x2=0.89,
        y2=0.14,
        score=0.95,
        landmarks=_eye_landmarks(0.855, 0.085),
        is_webcam_box=True,
        track_id=1,
    )
    kfs_wb = build_crop_track(
        sampled_faces=[(0.0, [wb_face]), (0.5, [wb_face])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=576,
        crop_height=384,
        webcam_boxes=[wb],
        adaptive_zoom=True,
        subtitle_safe_bottom_ratio=0.18,
    )
    for kf in kfs_wb:
        assert kf.x >= bx and kf.y >= by
        assert kf.x + kf.width <= bx + bw
        assert kf.y + kf.height <= by + bh


def test_real_ffmpeg_sendcmd_dynamic_zoom_across_scene_cut(tmp_path: Path) -> None:
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    src_mp4 = tmp_path / "src_1080p.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=25",
            "-t",
            "2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    # Scene 0 [0..1s]: wide shot zoomed to 492x874 near right edge
    # Scene 1 [1..2s]: close-up expanded back to 608x1080 at x=1312 -> requires x before w!
    wide_face = FaceBox(0.84, 0.30, 0.90, 0.38, score=0.95, track_id=1)
    close_face = FaceBox(0.80, 0.20, 0.96, 0.45, score=0.95, track_id=2)
    kfs = build_crop_track(
        sampled_faces=[
            (0.0, [wide_face]),
            (0.5, [wide_face]),
            (1.0, [close_face]),
            (1.5, [close_face]),
        ],
        scene_cuts=[1.0],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        adaptive_zoom=True,
        max_upscale=2.2,
    )
    assert (kfs[0].width, kfs[0].height) != (kfs[2].width, kfs[2].height)

    cmd_path = write_sendcmd_script(
        kfs,
        tmp_path / "zoom_cut.cmd",
        source_width=1920,
        source_height=1080,
    )
    assert cmd_path is not None
    cmd_text = cmd_path.read_text(encoding="utf-8")
    assert "crop@track w " in cmd_text and "crop@track h " in cmd_text

    out_mp4 = tmp_path / "out_9_16.mp4"
    first = kfs[0]
    fg = (
        f"[0:v]sendcmd=f='{cmd_path.name}',crop@track=w={first.width}:h={first.height}:x={first.x}:y={first.y},"
        "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1:1[vout]"
    )
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-i",
            str(src_mp4),
            "-filter_complex",
            fg,
            "-map",
            "[vout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"FFmpeg failed with stderr:\n{res.stderr}"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2000
    assert probe_video_dimensions(out_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)
