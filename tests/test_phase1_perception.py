"""Unit tests for Phase 1 Perception: YuNet 16:9 + 5 landmarks, Umeyama alignment, MOT + occlusion interpolation, and frame-exact scene cut refinement."""

from __future__ import annotations

import math
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from src.analyzers.face_embedder import (
    ARCFACE_REF_LANDMARKS_112,
    FaceEmbedder,
    align_face_5pt,
    cosine_similarity,
    estimate_similarity_transform_umeyama,
    warp_affine_bilinear,
)
from src.analyzers.face_tracker import (
    FaceBox,
    UltraFaceDetector,
    YuNetFaceDetector,
    _decode_yunet_outputs,
    _letterbox_rgb_for_yunet,
    analyze_video_segment_vision,
    build_crop_track,
    compute_aspect_fit_size,
    track_and_interpolate_faces,
)
from src.analyzers.layout_advisor import detect_faces_from_jpeg
from src.analyzers.scene_detector import refine_scene_cuts_frame_exact
from src.core.config import discover_ffmpeg


def _make_synthetic_yunet_outputs(
    canvas_w: int,
    canvas_h: int,
    new_w: int,
    new_h: int,
    norm_box: tuple[float, float, float, float],
    norm_landmarks: tuple[tuple[float, float], ...],
    stride: int = 16,
    score: float = 0.92,
) -> dict[str, np.ndarray]:
    """Synthesize YuNet 12-tensor output dict encoding a single face at norm_box & norm_landmarks."""
    outputs: dict[str, np.ndarray] = {}
    x1, y1, x2, y2 = norm_box
    cx_px = 0.5 * (x1 + x2) * new_w
    cy_px = 0.5 * (y1 + y2) * new_h
    bw_px = (x2 - x1) * new_w
    bh_px = (y2 - y1) * new_h

    for s in (8, 16, 32):
        cols = canvas_w // s
        rows = canvas_h // s
        n = cols * rows
        cls_arr = np.zeros((1, n, 1), dtype=np.float32)
        obj_arr = np.zeros((1, n, 1), dtype=np.float32)
        bbox_arr = np.zeros((1, n, 4), dtype=np.float32)
        kps_arr = np.zeros((1, n, 10), dtype=np.float32)

        if s == stride:
            c = max(0, min(cols - 1, int(cx_px // s)))
            r = max(0, min(rows - 1, int(cy_px // s)))
            idx = r * cols + c
            cls_arr[0, idx, 0] = score
            obj_arr[0, idx, 0] = score
            bbox_arr[0, idx, 0] = (cx_px / s) - c
            bbox_arr[0, idx, 1] = (cy_px / s) - r
            bbox_arr[0, idx, 2] = math.log(max(1e-3, bw_px / s))
            bbox_arr[0, idx, 3] = math.log(max(1e-3, bh_px / s))
            for k, (lx, ly) in enumerate(norm_landmarks):
                kps_arr[0, idx, 2 * k] = ((lx * new_w) / s) - c
                kps_arr[0, idx, 2 * k + 1] = ((ly * new_h) / s) - r

        outputs[f"cls_{s}"] = cls_arr
        outputs[f"obj_{s}"] = obj_arr
        outputs[f"bbox_{s}"] = bbox_arr
        outputs[f"kps_{s}"] = kps_arr
    return outputs


@pytest.mark.parametrize(
    "src_w,src_h,expected_fit",
    [
        (1920, 1080, (640, 360)),
        (800, 600, (480, 360)),
        (1080, 1920, (202, 360)),
    ],
)
def test_yunet_aspect_ratio_letterbox_and_landmark_unpadding(src_w, src_h, expected_fit):
    fit_w, fit_h = compute_aspect_fit_size(src_w, src_h, 640, 360)
    assert (fit_w, fit_h) == expected_fit

    img = np.zeros((fit_h, fit_w, 3), dtype=np.uint8)
    blob, new_w, new_h, canvas_w, canvas_h = _letterbox_rgb_for_yunet(
        img, target_w=640, target_h=360, fixed_hw=(640, 640)
    )
    assert blob.shape == (1, 3, 640, 640)
    assert canvas_w == 640 and canvas_h == 640
    # Verify exact aspect ratio preservation inside the 640x640 letterbox canvas
    assert abs((new_w / float(new_h)) - (src_w / float(src_h))) < 0.02

    target_box = (0.25, 0.18, 0.55, 0.68)
    target_lms = (
        (0.34, 0.34),
        (0.46, 0.34),
        (0.40, 0.44),
        (0.35, 0.56),
        (0.45, 0.56),
    )
    outs = _decode_yunet_outputs(
        _make_synthetic_yunet_outputs(canvas_w, canvas_h, new_w, new_h, target_box, target_lms),
        new_w=new_w,
        new_h=new_h,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        score_threshold=0.60,
    )
    assert len(outs) == 1
    det = outs[0]
    assert det.x1 == pytest.approx(target_box[0], abs=1e-3)
    assert det.y1 == pytest.approx(target_box[1], abs=1e-3)
    assert det.x2 == pytest.approx(target_box[2], abs=1e-3)
    assert det.y2 == pytest.approx(target_box[3], abs=1e-3)
    assert det.landmarks is not None and len(det.landmarks) == 5
    for (gx, gy), (tx, ty) in zip(det.landmarks, target_lms):
        assert gx == pytest.approx(tx, abs=1e-3)
        assert gy == pytest.approx(ty, abs=1e-3)


def test_yunet_real_model_load_and_ultraface_fallback(tmp_path, monkeypatch):
    yunet = YuNetFaceDetector.get_default()
    assert yunet.yunet_available is True
    assert yunet.available is True
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    assert isinstance(yunet.detect_rgb(blank), list)

    # Fallback 1: missing YuNet ONNX file delegates seamlessly to UltraFaceDetector
    missing_det = YuNetFaceDetector(model_path=tmp_path / "missing_yunet.onnx", fallback_to_ultraface=True)
    assert missing_det.yunet_available is False
    assert missing_det.available is True

    called = {"ultra": 0}
    fake_ultra = SimpleNamespace(
        available=True,
        detect_rgb=lambda *a, **kw: called.__setitem__("ultra", called["ultra"] + 1)
        or [FaceBox(0.2, 0.2, 0.4, 0.5, 0.9)],
    )
    monkeypatch.setattr(UltraFaceDetector, "get_default", classmethod(lambda cls: fake_ultra))
    res = missing_det.detect_rgb(np.zeros((240, 320, 3), dtype=np.uint8))
    assert called["ultra"] == 1
    assert len(res) == 1 and res[0].landmarks is None

    # Fallback 2: inference runtime error also falls back cleanly to UltraFaceDetector
    yunet_err = YuNetFaceDetector(fallback_to_ultraface=True)
    yunet_err._init_attempted = True
    yunet_err._input_name = "input"
    yunet_err._session = SimpleNamespace(run=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ort boom")))
    res_err = yunet_err.detect_rgb(np.zeros((360, 640, 3), dtype=np.uint8))
    assert called["ultra"] == 2
    assert len(res_err) == 1


def test_umeyama_similarity_transform_and_aligned_reid():
    # Exact recovery of known 25-degree rotation, 1.4x scale, and translation (+40, -15)
    theta = math.radians(25.0)
    scale = 1.4
    c, s = math.cos(theta), math.sin(theta)
    gt_mat = np.array([[scale * c, -scale * s, 40.0], [scale * s, scale * c, -15.0]], dtype=np.float64)

    dst = ARCFACE_REF_LANDMARKS_112.copy()
    # Invert gt_mat so src -> dst via gt_mat
    inv_a = np.linalg.inv(gt_mat[:, :2])
    src = (dst - gt_mat[:, 2]) @ inv_a.T

    est = estimate_similarity_transform_umeyama(src, dst)
    assert est is not None
    assert np.allclose(est, gt_mat, atol=1e-4)

    # Render an upright canonical synthetic face (320x320) and a rotated/shifted version
    def _draw_face(size: int = 240) -> tuple[np.ndarray, tuple[tuple[float, float], ...]]:
        canvas = np.full((size, size, 3), 25, dtype=np.uint8)
        # Map canonical 112x112 face into center of canvas (scale=1.0, offset=(64, 64))
        ox, oy = 64, 64
        canvas[oy + 10 : oy + 104, ox + 18 : ox + 94] = [205, 165, 130]
        for lx, ly in ARCFACE_REF_LANDMARKS_112[:2]:
            px, py = int(round(ox + lx)), int(round(oy + ly))
            canvas[py - 4 : py + 5, px - 6 : px + 7] = [20, 20, 30]
        nx, ny = int(round(ox + ARCFACE_REF_LANDMARKS_112[2, 0])), int(round(oy + ARCFACE_REF_LANDMARKS_112[2, 1]))
        canvas[ny - 4 : ny + 5, nx - 4 : nx + 5] = [170, 110, 90]
        ml_x, ml_y = int(round(ox + ARCFACE_REF_LANDMARKS_112[3, 0])), int(round(oy + ARCFACE_REF_LANDMARKS_112[3, 1]))
        mr_x, _ = int(round(ox + ARCFACE_REF_LANDMARKS_112[4, 0])), int(round(oy + ARCFACE_REF_LANDMARKS_112[4, 1]))
        canvas[ml_y - 3 : ml_y + 4, ml_x : mr_x + 1] = [150, 45, 50]
        lms = tuple(((ox + float(x)) / size, (oy + float(y)) / size) for x, y in ARCFACE_REF_LANDMARKS_112)
        return canvas, lms

    upright_img, upright_lms = _draw_face(240)
    # Rotate upright_img by +28 degrees around center using warp_affine_bilinear
    rot_rad = math.radians(28.0)
    cr, sr = math.cos(rot_rad), math.sin(rot_rad)
    cx, cy = 120.0, 120.0
    rot_mat = np.array(
        [[cr, -sr, cx - cr * cx + sr * cy + 12.0], [sr, cr, cy - sr * cx - cr * cy - 8.0]],
        dtype=np.float64,
    )
    rotated_img = warp_affine_bilinear(upright_img, rot_mat, out_w=240, out_h=240)
    rot_lms_list = []
    for lx, ly in upright_lms:
        px, py = lx * 240.0, ly * 240.0
        rx = rot_mat[0, 0] * px + rot_mat[0, 1] * py + rot_mat[0, 2]
        ry = rot_mat[1, 0] * px + rot_mat[1, 1] * py + rot_mat[1, 2]
        rot_lms_list.append((rx / 240.0, ry / 240.0))
    rot_lms = tuple(rot_lms_list)

    aligned_up = align_face_5pt(upright_img, upright_lms, out_size=112)
    aligned_rot = align_face_5pt(rotated_img, rot_lms, out_size=112)
    assert aligned_up is not None and aligned_rot is not None

    emb = FaceEmbedder.get_default()
    up_box_aligned = FaceBox(0.25, 0.25, 0.75, 0.75, 0.95, landmarks=upright_lms)
    rot_box_aligned = FaceBox(0.25, 0.25, 0.75, 0.75, 0.95, landmarks=rot_lms)
    rot_box_unaligned = FaceBox(0.25, 0.25, 0.75, 0.75, 0.95, landmarks=None)

    vec_up = emb.embed_face(upright_img, up_box_aligned)
    vec_rot_aligned = emb.embed_face(rotated_img, rot_box_aligned)
    vec_rot_raw = emb.embed_face(rotated_img, rot_box_unaligned)

    sim_aligned = cosine_similarity(vec_up, vec_rot_aligned)
    sim_raw = cosine_similarity(vec_up, vec_rot_raw)
    assert sim_aligned > sim_raw


def test_detect_faces_from_jpeg_propagates_landmarks_to_embedder(monkeypatch):
    seen_landmarks: list = []
    expected_lms = ((0.35, 0.30), (0.45, 0.30), (0.40, 0.40), (0.36, 0.48), (0.44, 0.48))

    fake_det = SimpleNamespace(
        available=True,
        input_size=(640, 360),
        detect_rgb=lambda _rgb: [FaceBox(0.3, 0.2, 0.5, 0.6, 0.95, landmarks=expected_lms)],
    )

    class _SpyEmbedder:
        def embed_face(self, frame_rgb, box):
            seen_landmarks.append(getattr(box, "landmarks", None))
            return (1.0, 0.0, 0.0, 0.0)

    class _FakeFrame:
        width = 1280
        height = 720

        def reformat(self, width=None, height=None, format="rgb24"):
            w = width or self.width
            h = height or self.height
            return SimpleNamespace(to_ndarray=lambda: np.zeros((h, w, 3), dtype=np.uint8))

    class _FakeContainer:
        streams = SimpleNamespace(video=[object()])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def decode(self, video=0):
            return [_FakeFrame()]

    monkeypatch.setattr("src.analyzers.layout_advisor.av.open", lambda *_a, **_kw: _FakeContainer())
    res = detect_faces_from_jpeg(b"fake-jpg", detector=fake_det, embedder=_SpyEmbedder())
    assert seen_landmarks == [expected_lms]
    assert len(res["faces"]) == 1
    assert "landmarks" in res["faces"][0] and len(res["faces"][0]["landmarks"]) == 5


def test_mot_persistent_track_id_scene_cut_isolation_and_occlusion_interpolation():
    emb_a = (1.0, 0.0, 0.0, 0.0)
    emb_b = (0.0, 1.0, 0.0, 0.0)
    lms_a = ((0.18, 0.28), (0.24, 0.28), (0.21, 0.33), (0.19, 0.38), (0.23, 0.38))
    lms_a2 = ((0.22, 0.28), (0.28, 0.28), (0.25, 0.33), (0.23, 0.38), (0.27, 0.38))

    # Person A moves left->right, Person B stays on right; A is occluded for 0.4s (t=0.2, 0.4),
    # then a scene cut happens at t=1.0s, and after t=1.0s there is a 1.0s (> 0.8s) gap that must NOT interpolate.
    sampled = [
        (
            0.0,
            [
                FaceBox(0.15, 0.20, 0.27, 0.42, 0.95, embedding=emb_a, landmarks=lms_a),
                FaceBox(0.75, 0.20, 0.87, 0.42, 0.94, embedding=emb_b),
            ],
        ),
        # A occluded at t=0.2 and t=0.4 (gap to t=0.6 is 0.6s <= 0.8s -> must interpolate!)
        (0.2, [FaceBox(0.75, 0.20, 0.87, 0.42, 0.94, embedding=emb_b)]),
        (0.4, [FaceBox(0.75, 0.20, 0.87, 0.42, 0.94, embedding=emb_b)]),
        (
            0.6,
            [
                FaceBox(0.19, 0.20, 0.31, 0.42, 0.96, embedding=emb_a, landmarks=lms_a2),
                FaceBox(0.75, 0.20, 0.87, 0.42, 0.94, embedding=emb_b),
            ],
        ),
        # Scene cut at 1.0s -> track_ids must reset; no cross-cut interpolation if t=0.8 is empty
        (0.8, []),
        (1.1, [FaceBox(0.19, 0.20, 0.31, 0.42, 0.95, embedding=emb_a)]),
        # Long occlusion gap 1.1 -> 2.3 (1.2s > 0.8s) -> t=1.7 must NOT be interpolated
        (1.7, []),
        (2.3, [FaceBox(0.19, 0.20, 0.31, 0.42, 0.95, embedding=emb_a)]),
    ]

    tracked = track_and_interpolate_faces(sampled, scene_cuts=[1.0], max_occlusion_s=0.80)

    # Frame 0: A=1, B=2
    t0_a = next(f for f in tracked[0][1] if f.embedding == emb_a)
    t0_b = next(f for f in tracked[0][1] if f.embedding == emb_b)
    assert t0_a.track_id is not None and t0_b.track_id is not None
    assert t0_a.track_id != t0_b.track_id

    # Occluded frames t=0.2 and t=0.4 should now contain interpolated FaceBox for A with same track_id & landmarks
    occ_1_a = [f for f in tracked[1][1] if f.track_id == t0_a.track_id]
    occ_2_a = [f for f in tracked[2][1] if f.track_id == t0_a.track_id]
    assert len(occ_1_a) == 1 and len(occ_2_a) == 1
    assert t0_a.cx < occ_1_a[0].cx < occ_2_a[0].cx < 0.25
    assert occ_1_a[0].landmarks is not None and len(occ_1_a[0].landmarks) == 5

    # Frame t=0.6 retains A's track_id
    t3_a = next(f for f in tracked[3][1] if f.embedding == emb_a)
    assert t3_a.track_id == t0_a.track_id

    # Frame t=0.8 (just before cut at 1.0) must NOT bridge across cut to t=1.1
    assert tracked[4][1] == []

    # Post-cut frame t=1.1 gets a fresh track_id != pre-cut A
    post_cut_a = tracked[5][1][0]
    assert post_cut_a.track_id != t0_a.track_id

    # Long occlusion > 0.8s at t=1.7 must remain empty
    assert tracked[6][1] == []

    # build_crop_track stays compatible with track_id-annotated frames
    kfs = build_crop_track(
        sampled_faces=tracked,
        scene_cuts=[1.0],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
    )
    assert len(kfs) == len(tracked)


def test_refine_scene_cuts_frame_exact_on_real_30fps_video(tmp_path):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin, "FFmpeg must be available"

    # Exact 30 FPS video:
    # Scene 1: 1.500s (45 frames black), Scene 2: 2.067s (62 frames white -> cut at 3.567s), Scene 3: 1.433s (43 frames black)
    mp4_path = tmp_path / "exact_cuts_30fps.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=1.500",
            "-f", "lavfi", "-i", "color=c=white:s=320x180:r=30:d=2.067",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=1.433",
            "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map", "[v]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    # Pass intentionally coarse 6 FPS candidate cuts (~120-140ms off from 1.500s and 3.567s)
    refined = refine_scene_cuts_frame_exact(
        mp4_path,
        candidate_cuts=[1.620, 3.430],
        start_time=0.0,
        end_time=5.0,
        window_before_s=0.25,
        window_after_s=0.20,
    )
    assert len(refined) == 2
    assert abs(refined[0] - 1.500) <= 0.035, f"Expected frame-exact cut ~1.500s, got {refined[0]}"
    assert abs(refined[1] - 3.567) <= 0.035, f"Expected frame-exact cut ~3.567s, got {refined[1]}"

    # Graceful fallback on missing file
    assert refine_scene_cuts_frame_exact(tmp_path / "missing.mp4", [1.62], 0.0, 5.0) == [1.62]

    # End-to-end integration in analyze_video_segment_vision()
    vis = analyze_video_segment_vision(
        video_path=mp4_path,
        start_time=0.0,
        end_time=5.0,
        source_width=320,
        source_height=180,
        crop_width=102,
        crop_height=180,
        sample_fps=6.0,
    )
    assert any(abs(c - 1.500) <= 0.035 for c in vis.scene_cuts), f"Expected ~1.500s in {vis.scene_cuts}"
    assert any(abs(c - 3.567) <= 0.035 for c in vis.scene_cuts), f"Expected ~3.567s in {vis.scene_cuts}"
