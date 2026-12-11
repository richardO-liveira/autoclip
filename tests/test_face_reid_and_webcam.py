"""Unit tests for Face Re-ID embeddings, OBS webcam relocation, primary locking, and SQLite migration."""

from __future__ import annotations

import sqlite3
from typing import Tuple

import numpy as np
import pytest

from src.analyzers.face_embedder import (
    FaceEmbedder,
    auto_enroll_primary_streamer,
    cosine_similarity,
)
from src.analyzers.face_tracker import FaceBox, build_crop_track
from src.analyzers.webcam_detector import detect_static_webcam_boxes, resolve_scene_crops
from src.core.config import get_paths
from src.core.database import init_db, reset_engine
from src.core.models import (
    CameraStability,
    CameraZone,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    LayoutMode,
    MultiCamBehavior,
)
from src.core.presets import is_builtin_preset, list_presets, load_preset


def _make_synthetic_face_crop(seed: int = 1, jitter: int = 0) -> np.ndarray:
    """Create a deterministic patterned 112x112 RGB portrait crop for embedding tests."""
    img = np.zeros((112, 112, 3), dtype=np.uint8)
    if seed == 1:
        # Warm skin oval + asymmetric high-contrast geometric eye/mouth bands
        img[:, :] = [45, 70, 120]
        img[16:96, 20:92] = [210, 165, 135]
        img[38:48, 34 + jitter : 48 + jitter] = [20, 20, 30]
        img[38:48, 64 + jitter : 78 + jitter] = [20, 20, 30]
        img[72:82, 40 + jitter : 72 + jitter] = [140, 45, 45]
    else:
        # Distinct striped dark green/cyan/purple pattern
        img[:, :] = [20, 160, 130]
        for row in range(0, 112, 12):
            img[row : row + 6, :] = [190, 60, 210]
        img[30:55, 25:85] = [15, 25, 40]
        img[65:95, 35:75] = [235, 220, 90]
    return img


def _unit_vec(index: int, dim: int = 128) -> Tuple[float, ...]:
    arr = np.zeros(dim, dtype=np.float32)
    arr[index % dim] = 1.0
    return tuple(float(v) for v in arr)


def test_face_embedder_onnx_and_numpy_fallback():
    emb = FaceEmbedder.get_default()
    assert emb.onnx_available is True

    face_a1 = _make_synthetic_face_crop(seed=1, jitter=0)
    face_a2 = _make_synthetic_face_crop(seed=1, jitter=2)
    face_b = _make_synthetic_face_crop(seed=2, jitter=0)

    v_a1 = emb.embed_crop(face_a1)
    v_a2 = emb.embed_crop(face_a2)
    v_b = emb.embed_crop(face_b)

    assert v_a1.shape == (128,)
    assert abs(float(np.linalg.norm(v_a1)) - 1.0) < 1e-4
    assert cosine_similarity(v_a1, v_a2) > cosine_similarity(v_a1, v_b)

    # Pure-NumPy fallback also returns valid unit vectors with distinctness
    fb = FaceEmbedder(use_onnx=False)
    assert fb.onnx_available is False
    fb_a1 = fb.embed_crop(face_a1)
    fb_a2 = fb.embed_crop(face_a2)
    fb_b = fb.embed_crop(face_b)
    assert fb_a1.shape == (128,)
    assert abs(float(np.linalg.norm(fb_a1)) - 1.0) < 1e-4
    assert cosine_similarity(fb_a1, fb_a2) > cosine_similarity(fb_a1, fb_b)


def test_auto_enroll_primary_streamer_prefers_persistent_webcam_identity():
    streamer_vec = _unit_vec(3)
    friend_vec = _unit_vec(19)

    frames = []
    for i in range(8):
        frame_faces = [
            FaceBox(
                x1=0.06,
                y1=0.68,
                x2=0.14,
                y2=0.84,
                score=0.92,
                embedding=streamer_vec,
                is_webcam_box=True,
            )
        ]
        if i in (2, 5):
            frame_faces.append(
                FaceBox(
                    x1=0.52,
                    y1=0.35,
                    x2=0.62,
                    y2=0.55,
                    score=0.88,
                    embedding=friend_vec,
                    is_webcam_box=False,
                )
            )
        frames.append(frame_faces)

    elected = auto_enroll_primary_streamer(frames)
    assert elected is not None
    assert cosine_similarity(elected, streamer_vec) > 0.90
    assert cosine_similarity(elected, friend_vec) < 0.10


def test_detect_static_webcam_boxes_and_relocate_scene_crops():
    # Generate 6 synthetic RGB frames (360x640) with moving gameplay blocks and a static bottom-left webcam border
    frames = []
    faces_per_frame = []
    for i in range(6):
        fr = np.full((360, 640, 3), 30, dtype=np.uint8)
        # Scrolling gameplay rectangles in center/right
        gx = (i * 55) % 420
        fr[40:140, 140 + gx : 200 + gx] = [20, 190, 230]
        fr[180:290, 200 : 320 + (i * 15)] = [220, 120, 30]

        # Stationary webcam frame in bottom-left corner: x=[20..180], y=[220..340]
        fr[220:340, 20:180] = [45, 50, 60]
        fr[220:225, 20:180] = [250, 250, 250]
        fr[335:340, 20:180] = [250, 250, 250]
        fr[220:340, 20:25] = [250, 250, 250]
        fr[220:340, 175:180] = [250, 250, 250]
        frames.append(fr)

        faces_per_frame.append([
            FaceBox(
                x1=0.08,
                y1=0.68,
                x2=0.18,
                y2=0.86,
                score=0.95,
                embedding=_unit_vec(7),
                is_webcam_box=True,
            )
        ])

    boxes = detect_static_webcam_boxes(frames, faces_per_frame)
    assert len(boxes) >= 1
    assert boxes[0].corner == "bottom_left"

    # Saved preset expects webcam at top-right (1400, 40, 440, 300), but webcam moved to bottom-left!
    preset = CreatorPreset(
        creator_id="corner_mover",
        name="Corner Mover",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1400, y=40, width=440, height=300),
        gameplay_crop=CropBox(x=0, y=0, width=972, height=1080),
        auto_relocate_webcam=True,
        scene_adaptive_layout=True,
    )
    decision = resolve_scene_crops(
        faces_per_frame=faces_per_frame,
        webcam_boxes=boxes,
        source_width=1920,
        source_height=1080,
        preset=preset,
        reference_embeddings=[_unit_vec(7)],
    )
    assert decision.layout_mode == LayoutMode.SPLIT_SCREEN_PRESET
    assert decision.webcam_relocated is True
    assert decision.camera_crop is not None
    assert decision.camera_crop.x < 500
    assert decision.camera_crop.y > 500
    # Gameplay crop must be shifted away from the bottom-left webcam overlay
    assert decision.gameplay_crop is not None
    assert decision.gameplay_crop.x >= decision.camera_crop.x + decision.camera_crop.width - 20

    # Configured CameraZone match takes precedence when defined
    zone_preset = CreatorPreset(
        creator_id="zoned",
        name="Zoned",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1400, y=40, width=440, height=300),
        camera_zones=[
            CameraZone(
                zone_id="zone_bottom_left",
                name="Webcam Base Esquerda",
                layout_mode=LayoutMode.PIP_OVERLAY,
                camera_crop=CropBox(x=40, y=680, width=480, height=340),
            )
        ],
    )
    zone_decision = resolve_scene_crops(
        faces_per_frame=faces_per_frame,
        webcam_boxes=boxes,
        source_width=1920,
        source_height=1080,
        preset=zone_preset,
    )
    assert zone_decision.matched_zone_id == "zone_bottom_left"
    assert zone_decision.layout_mode == LayoutMode.PIP_OVERLAY

    # Fullscreen large non-webcam centered face triggers adaptive 9:16 layout switch
    fullcam_faces = [[
        FaceBox(x1=0.38, y1=0.25, x2=0.62, y2=0.58, score=0.96, is_webcam_box=False)
    ] for _ in range(4)]
    fullcam_decision = resolve_scene_crops(
        faces_per_frame=fullcam_faces,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert fullcam_decision.layout_mode == LayoutMode.FACE_TRACKING_9_16


def test_lock_primary_holds_streamer_across_scene_cut_and_impostor():
    streamer_emb = _unit_vec(2)
    friend_emb = _unit_vec(15)

    # Streamer sits left (cx=0.18), louder Friend sits right (cx=0.80)
    # Across a scene cut at t=2.0, Streamer briefly disappears at t=2.0 and t=2.4 while Friend yells,
    # then Streamer reappears on the right side (cx=0.82) at t=3.2..3.6.
    sampled = [
        (0.0, [
            FaceBox(x1=0.13, y1=0.62, x2=0.23, y2=0.78, score=0.9, mouth_motion=0.1, embedding=streamer_emb, is_webcam_box=True),
            FaceBox(x1=0.74, y1=0.15, x2=0.86, y2=0.35, score=0.9, mouth_motion=0.95, embedding=friend_emb, is_webcam_box=False),
        ]),
        (0.8, [
            FaceBox(x1=0.13, y1=0.62, x2=0.23, y2=0.78, score=0.9, mouth_motion=0.1, embedding=streamer_emb, is_webcam_box=True),
            FaceBox(x1=0.74, y1=0.15, x2=0.86, y2=0.35, score=0.9, mouth_motion=0.98, embedding=friend_emb, is_webcam_box=False),
        ]),
        (1.6, [
            FaceBox(x1=0.13, y1=0.62, x2=0.23, y2=0.78, score=0.9, mouth_motion=0.1, embedding=streamer_emb, is_webcam_box=True),
            FaceBox(x1=0.74, y1=0.15, x2=0.86, y2=0.35, score=0.9, mouth_motion=0.99, embedding=friend_emb, is_webcam_box=False),
        ]),
        # Scene cut at 2.0: only Friend visible loudly within impostor hold window (< 2.5s)
        (2.0, [
            FaceBox(x1=0.74, y1=0.15, x2=0.86, y2=0.35, score=0.9, mouth_motion=0.99, embedding=friend_emb, is_webcam_box=False),
        ]),
        (2.4, [
            FaceBox(x1=0.74, y1=0.15, x2=0.86, y2=0.35, score=0.9, mouth_motion=0.99, embedding=friend_emb, is_webcam_box=False),
        ]),
        # Streamer returns (moved to cx=0.82) and remains present for EMA convergence
        (3.2, [
            FaceBox(x1=0.77, y1=0.14, x2=0.87, y2=0.30, score=0.95, mouth_motion=0.4, embedding=streamer_emb, is_webcam_box=True),
        ]),
        (3.6, [
            FaceBox(x1=0.77, y1=0.14, x2=0.87, y2=0.30, score=0.95, mouth_motion=0.4, embedding=streamer_emb, is_webcam_box=True),
        ]),
        (4.0, [
            FaceBox(x1=0.77, y1=0.14, x2=0.87, y2=0.30, score=0.95, mouth_motion=0.4, embedding=streamer_emb, is_webcam_box=True),
        ]),
        (4.4, [
            FaceBox(x1=0.77, y1=0.14, x2=0.87, y2=0.30, score=0.95, mouth_motion=0.4, embedding=streamer_emb, is_webcam_box=True),
        ]),
        (4.8, [
            FaceBox(x1=0.77, y1=0.14, x2=0.87, y2=0.30, score=0.95, mouth_motion=0.4, embedding=streamer_emb, is_webcam_box=True),
        ]),
    ]

    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[2.0],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        tracking_mode="lock_primary",
        reference_embeddings=[streamer_emb],
    )
    assert len(kfs) >= 4
    # t=0.0..1.6 stays on left streamer (x ~ 0..120), NEVER switches to right Friend at cx=0.80
    for kf in kfs:
        if kf.timestamp <= 2.5:
            assert kf.x < 300, f"Focused wrong person at t={kf.timestamp}: x={kf.x}"
    # At t=3.2 when streamer relocates to cx=0.82, crop follows streamer right
    assert kfs[-1].x > 900


def test_database_legacy_sqlite_migration(tmp_path, monkeypatch):
    app_dir = tmp_path / "legacy_autoclip"
    app_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(app_dir))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(tmp_path / "legacy_out"))

    reset_engine()
    try:
        db_file = get_paths().db_path
        db_file.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_file)
        conn.execute(
            """
            CREATE TABLE clips (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                virality_score REAL NOT NULL,
                hook_strength REAL DEFAULT 0.0,
                title_overlay TEXT,
                caption_text TEXT,
                hashtags TEXT DEFAULT '[]',
                raw_segment_path TEXT,
                rendered_path TEXT,
                status TEXT DEFAULT 'IDENTIFIED',
                file_size_bytes INTEGER,
                created_at TEXT
            )
            """
        )
        conn.commit()
        conn.close()

        # Idempotent migration twice without failure
        init_db()
        init_db()

        conn_check = sqlite3.connect(db_file)
        cols = {row[1] for row in conn_check.execute("PRAGMA table_info(clips)").fetchall()}
        conn_check.close()

        expected_new = {
            "cold_open_start",
            "cold_open_end",
            "raw_offset",
            "render_override_json",
            "render_meta_json",
        }
        assert expected_new.issubset(cols)
    finally:
        reset_engine()


def _crop_intersection_area(a: CropBox, b: CropBox) -> int:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x + a.width, b.x + b.width)
    iy2 = min(a.y + a.height, b.y + b.height)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def test_wide_two_person_corner_webcam_unified_and_zero_gameplay_overlap():
    from src.analyzers.webcam_detector import _crop_intersection_ratio

    # 6 frames at 360x640 (representing 1920x1080 scaled 1/3) with moving gameplay
    # and a static 2-person top-left webcam border (~640x340 in 1080p -> 213x113 in 360p)
    frames = []
    faces_per_frame = []
    wx1_px, wy1_px, wx2_px, wy2_px = 0, 0, 213, 113
    for i in range(6):
        fr = np.full((360, 640, 3), 28, dtype=np.uint8)
        gx = (i * 60) % 380 + 220
        fr[120:320, gx : min(640, gx + 90)] = [180, 110, 60]
        # Static webcam interior + crisp white border
        fr[wy1_px:wy2_px, wx1_px:wx2_px] = [55, 65, 80]
        fr[wy1_px : wy1_px + 2, wx1_px:wx2_px] = [245, 245, 245]
        fr[wy2_px - 2 : wy2_px, wx1_px:wx2_px] = [245, 245, 245]
        fr[wy1_px:wy2_px, wx2_px - 2 : wx2_px] = [245, 245, 245]
        frames.append(fr)

        # Two persistent side-by-side faces inside the top-left webcam box
        faces_per_frame.append([
            FaceBox(x1=0.05, y1=0.06, x2=0.14, y2=0.22, score=0.94),
            FaceBox(x1=0.19, y1=0.06, x2=0.28, y2=0.22, score=0.92),
        ])

    boxes = detect_static_webcam_boxes(frames, faces_per_frame)
    assert len(boxes) == 1
    wb = boxes[0]
    assert wb.x1 <= 0.05 and wb.x2 >= 0.28
    assert wb.y1 <= 0.06 and wb.y2 >= 0.22

    preset = CreatorPreset(
        creator_id="two_person_cam",
        name="Two Person Cam",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        auto_relocate_webcam=True,
    )
    decision = resolve_scene_crops(
        faces_per_frame=faces_per_frame,
        webcam_boxes=boxes,
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert decision.camera_crop is not None
    assert decision.gameplay_crop is not None
    assert _crop_intersection_ratio(decision.camera_crop, decision.gameplay_crop) == 0.0
    assert _crop_intersection_area(wb.to_crop_box(1920, 1080), decision.gameplay_crop) == 0


def test_ultrawide_webcam_relocates_gameplay_to_2d_zero_overlap_rect():
    from src.analyzers.webcam_detector import _relocate_gameplay_away_from_cam

    # 1100x340: right strip (820x910 = 746,200 px^2) beats below-webcam (666x740 = 492,840 px^2)
    cam_1100 = CropBox(x=0, y=0, width=1100, height=340)
    gp_1100 = _relocate_gameplay_away_from_cam(cam_1100, None, 1920, 1080)
    assert _crop_intersection_area(cam_1100, gp_1100) == 0
    assert gp_1100.x >= 1100
    assert gp_1100.width * gp_1100.height >= 700_000
    assert abs((gp_1100.width / max(1, gp_1100.height)) - 0.9) < 0.05

    # 1300x340: below-webcam (666x740 = 492,840 px^2) beats right strip (620x688 = 426,560 px^2)
    cam_1300 = CropBox(x=0, y=0, width=1300, height=340)
    gp_1300 = _relocate_gameplay_away_from_cam(cam_1300, None, 1920, 1080)
    assert _crop_intersection_area(cam_1300, gp_1300) == 0
    assert gp_1300.y >= 340
    assert gp_1300.width >= 240 and gp_1300.height >= 240
    assert abs((gp_1300.width / max(1, gp_1300.height)) - 0.9) < 0.05


def test_borderless_webcam_fallback_stays_tight_around_face():
    # Moving gameplay everywhere around a corner face with NO drawn border
    frames = []
    faces_per_frame = []
    for i in range(6):
        fr = np.full((360, 640, 3), (30 + i * 35) % 255, dtype=np.uint8)
        gx = (i * 75) % 520
        fr[:, gx : min(640, gx + 100)] = [(i * 40) % 255, (200 - i * 30) % 255, 90]
        frames.append(fr)
        # Small top-right face: width=0.06, height=0.10
        faces_per_frame.append([
            FaceBox(x1=0.84, y1=0.06, x2=0.90, y2=0.16, score=0.92),
        ])

    boxes = detect_static_webcam_boxes(frames, faces_per_frame)
    assert len(boxes) == 1
    wb = boxes[0]
    # Tight fallback should not spill wildly into gameplay (width <= ~0.20, height <= ~0.25)
    assert (wb.x2 - wb.x1) <= 0.22
    assert (wb.y2 - wb.y1) <= 0.25
    assert wb.contains_point(0.87, 0.11, margin=0.0)


def test_multicam_behavior_policies_without_obs_borders_and_collab_preset():
    # Two separated full-frame speakers side-by-side without static OBS borders
    speaker_l = FaceBox(x1=0.14, y1=0.22, x2=0.28, y2=0.52, score=0.95, embedding=_unit_vec(1))
    speaker_r = FaceBox(x1=0.72, y1=0.22, x2=0.86, y2=0.52, score=0.94, embedding=_unit_vec(2))
    faces_pf = [[speaker_l, speaker_r]] * 4

    base_preset = CreatorPreset(
        creator_id="mc_test",
        name="MC Test",
        layout_mode=LayoutMode.AUTO_ADAPTIVE,
        scene_adaptive_layout=True,
        multi_cam_behavior=MultiCamBehavior.AUTO_SPLIT,
        camera_stability=CameraStability.TRIPOD,
    )
    dec_split = resolve_scene_crops(
        faces_per_frame=faces_pf,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=base_preset,
    )
    assert dec_split.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert dec_split.camera_crop is not None and dec_split.camera_2_crop is not None
    assert dec_split.gameplay_crop is None

    dec_wide = resolve_scene_crops(
        faces_per_frame=faces_pf,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=base_preset,
        override=ClipRenderOverride(multi_cam_behavior=MultiCamBehavior.WIDE_LETTERBOX),
    )
    assert dec_wide.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR

    dec_hard_cut = resolve_scene_crops(
        faces_per_frame=faces_pf,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=base_preset,
        override=ClipRenderOverride(multi_cam_behavior=MultiCamBehavior.HARD_CUT_SPEAKER),
    )
    assert dec_hard_cut.layout_mode == LayoutMode.FACE_TRACKING_9_16

    dec_lock = resolve_scene_crops(
        faces_per_frame=faces_pf,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=base_preset,
        override=ClipRenderOverride(multi_cam_behavior=MultiCamBehavior.LOCK_PRIMARY),
    )
    assert dec_lock.layout_mode == LayoutMode.FACE_TRACKING_9_16

    # Built-in default preset uses Auto Director v2
    assert "default" in list_presets()
    assert is_builtin_preset("default") is True
    auto_def = load_preset("default")
    assert auto_def.layout_mode == LayoutMode.AUTO_ADAPTIVE
    assert auto_def.multi_cam_behavior == MultiCamBehavior.AUTO_SPLIT
    assert auto_def.camera_stability == CameraStability.TRIPOD
