"""Comprehensive tests for Auto Director v2: StreamYard 2-person split, 1-person cutaway,
anti-duplication Re-ID/co-occurrence guards, zero-face adaptation, pixel-level FFmpeg
verification, v1->v2 migration, and retired preset API fallback."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import av
import numpy as np
import pytest

from src.analyzers.face_tracker import FaceBox, VisionAnalysis
from src.analyzers.panel_framer import (
    compute_dual_cam_viewports,
    detect_outer_active_content,
)
from src.analyzers.webcam_detector import (
    WebcamOverlayBox,
    plan_hybrid_multicam_segments,
    resolve_scene_crops,
)
from src.core.config import discover_ffmpeg
from src.core.models import (
    ClipCandidate,
    CropBox,
    LayoutMode,
    MultiCamBehavior,
    TranscriptionWord,
)
from src.core.presets import load_preset
from src.gui.api import APIRouter
from src.gui.job_runner import EventBus, JobRunner
from src.video_engine.renderer import (
    VideoRenderEngine,
    _crop_intersection_ratio,
    _detect_composition_cuts,
    probe_video_dimensions,
)


def _make_streamyard_dual_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """Synthetic StreamYard 2-person frame matching Image 1 geometry."""
    fr = np.full((h, w, 3), 14, dtype=np.uint8)  # dark studio background
    # Left StreamYard yellow border: x in [24..148], y in [18..154]
    fr[18:155, 24:149] = (245, 200, 20)
    # Left internal black pillarbox around vertical phone feed: x in [28..145], y in [22..151]
    fr[22:151, 28:145] = (5, 5, 5)
    # Left phone feed (greenish studio): x in [48..124], y in [22..151]
    fr[22:151, 48:124] = (40, 175, 70)
    # Right StreamYard yellow border: x in [172..298], y in [18..154]
    fr[18:155, 172:299] = (245, 200, 20)
    # Right camera feed (bluish studio): x in [176..295], y in [22..151]
    fr[22:151, 176:295] = (45, 110, 210)
    return fr


def _make_solo_pillarbox_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """Synthetic 1-person vertical phone feed with black pillarboxes matching Image 2."""
    fr = np.full((h, w, 3), 4, dtype=np.uint8)
    # Centered vertical 9:16 content: x in [112..208], y in [0..180]
    fr[:, 112:208] = (195, 55, 175)
    return fr


def test_streamyard_dual_cam_no_bleed_no_yellow_border_no_pillarbox(tmp_path: Path) -> None:
    """Image 1 reproduction: 2 speakers in StreamYard frames crop cleanly inside each feed."""
    frame = _make_streamyard_dual_frame()
    frames = [frame.copy() for _ in range(4)]

    # Left speaker (Eric) centered in left phone feed; Right speaker (Laerte) in right feed
    f1 = FaceBox(x1=0.22, y1=0.26, x2=0.31, y2=0.58, score=0.96, track_id=1)
    f2 = FaceBox(x1=0.69, y1=0.28, x2=0.78, y2=0.60, score=0.96, track_id=2)

    b1, b2, init1, init2 = compute_dual_cam_viewports(
        frames, f1, f2, source_w=1920, source_h=1080
    )
    assert _crop_intersection_ratio(b1, b2) == 0.0
    assert (b1.x + b1.width) <= b2.x

    # Check pixel coordinates on 320x180 scale for init1 & init2:
    # Left phone green content is x in [48..124] -> [288..744] in 1920px; y in [22..151] -> [132..906]
    assert init1[0] >= 280 and (init1[0] + init1[2]) <= 756
    assert init1[1] >= 120 and (init1[1] + init1[3]) <= 918
    # Right blue content is x in [176..295] -> [1056..1770] in 1920px
    assert init2[0] >= 1044 and (init2[0] + init2[2]) <= 1782
    assert init2[1] >= 120 and (init2[1] + init2[3]) <= 918


def test_one_person_cutaway_never_duplicates_in_dual_cam_split(tmp_path: Path) -> None:
    """Image 2 reproduction: 2-person shot followed by 1-person centered cutaway switches to 9:16."""
    dual_fr = _make_streamyard_dual_frame()
    solo_fr = _make_solo_pillarbox_frame()

    # Check outer active detection on solo frame trims pillarboxes
    act = detect_outer_active_content(solo_fr)
    assert act[0] >= 0.30 and act[2] <= 0.70

    f1 = FaceBox(x1=0.22, y1=0.26, x2=0.31, y2=0.58, score=0.96, track_id=1)
    f2 = FaceBox(x1=0.69, y1=0.28, x2=0.78, y2=0.60, score=0.96, track_id=2)
    f_solo = FaceBox(x1=0.45, y1=0.22, x2=0.55, y2=0.56, score=0.97, track_id=3)

    sampled_faces = [
        (0.0, [f1, f2]),
        (0.5, [f1, f2]),
        (1.0, [f1, f2]),
        (1.5, [f1, f2]),
        (2.0, [f1, f2]),
        (2.5, [f1, f2]),
        (3.0, [f_solo]),
        (3.5, [f_solo]),
        (4.0, [f_solo]),
        (4.5, [f_solo]),
        (5.0, [f_solo]),
        (5.5, [f_solo]),
    ]
    cuts = _detect_composition_cuts(sampled_faces, min_confirm_s=0.45)
    assert any(2.6 <= c <= 3.4 for c in cuts)

    sampled_frames = [(t, dual_fr if t < 3.0 else solo_fr) for t, _ in sampled_faces]
    sampled_boxes = [
        (t, (0.0, 0.0, 1.0, 1.0) if t < 3.0 else act) for t, _ in sampled_faces
    ]
    vis = VisionAnalysis(
        scene_cuts=[],
        keyframes=[],
        faces_detected_count=18,
        sampled_faces=sampled_faces,
        sampled_frames_rgb=sampled_frames,
        sampled_active_boxes=sampled_boxes,
    )
    preset = load_preset("default")
    eng = VideoRenderEngine(enable_face_tracking=True)
    segs = eng._build_intervals_for_vis(
        vis=vis,
        seg_duration=6.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=preset,
        work_dir=tmp_path,
        clip_id="cutaway_test",
        seg_prefix="sc",
    )
    assert len(segs) >= 2
    assert segs[0].decision.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert segs[-1].decision.layout_mode == LayoutMode.FACE_TRACKING_9_16


def test_duplicate_person_reid_and_non_cooccurrence_never_split() -> None:
    """Same person moving left->right or sharing high Re-ID similarity never enters DUAL_CAM_SPLIT."""
    preset = load_preset("default")
    emb_same = [1.0, 0.0, 0.0, 0.0]

    # Case 1: Alternating single face left/right (never co-occurring)
    f_left = FaceBox(x1=0.16, y1=0.22, x2=0.30, y2=0.58, score=0.95, track_id=1)
    f_right = FaceBox(x1=0.70, y1=0.22, x2=0.84, y2=0.58, score=0.95, track_id=2)
    dec_non_co = resolve_scene_crops(
        faces_per_frame=[[f_left], [f_left], [f_right], [f_right]],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert dec_non_co.layout_mode == LayoutMode.FACE_TRACKING_9_16

    # Case 2: Co-occurring boxes with identical embedding (mirror/reflection/duplicate)
    f_dup_l = FaceBox(x1=0.16, y1=0.22, x2=0.30, y2=0.58, score=0.95, track_id=1, embedding=emb_same)
    f_dup_r = FaceBox(x1=0.70, y1=0.22, x2=0.84, y2=0.58, score=0.95, track_id=2, embedding=emb_same)
    dec_dup = resolve_scene_crops(
        faces_per_frame=[[f_dup_l, f_dup_r] for _ in range(4)],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert dec_dup.layout_mode == LayoutMode.FACE_TRACKING_9_16


def test_auto_director_borderless_2shot_corner_webcam_and_zero_face() -> None:
    preset = load_preset("default")

    # Borderless 2-shot
    f_l = FaceBox(x1=0.16, y1=0.24, x2=0.30, y2=0.56, score=0.95, track_id=1)
    f_r = FaceBox(x1=0.70, y1=0.24, x2=0.84, y2=0.56, score=0.95, track_id=2)
    dec_2 = resolve_scene_crops(
        faces_per_frame=[[f_l, f_r] for _ in range(4)],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert dec_2.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert dec_2.camera_crop is not None and dec_2.camera_2_crop is not None
    assert _crop_intersection_ratio(dec_2.camera_crop, dec_2.camera_2_crop) == 0.0

    # Corner webcam + gameplay
    wb = WebcamOverlayBox(x1=0.76, y1=0.62, x2=0.98, y2=0.96, confidence=0.9)
    f_wc = FaceBox(x1=0.82, y1=0.68, x2=0.91, y2=0.86, score=0.95, track_id=1, is_webcam_box=True)
    dec_wc = resolve_scene_crops(
        faces_per_frame=[[f_wc] for _ in range(4)],
        webcam_boxes=[wb],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert dec_wc.layout_mode == LayoutMode.SPLIT_SCREEN_PRESET
    assert dec_wc.camera_crop is not None and dec_wc.gameplay_crop is not None

    # 0-face wide 16:9 -> IRL_LETTERBOX_BLUR; 0-face vertical -> FACE_TRACKING_9_16
    dec_0_wide = resolve_scene_crops(
        faces_per_frame=[[] for _ in range(4)],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
        active_content_box=(0.0, 0.0, 1.0, 1.0),
    )
    assert dec_0_wide.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR

    dec_0_vert = resolve_scene_crops(
        faces_per_frame=[[] for _ in range(4)],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
        active_content_box=(0.35, 0.0, 0.65, 1.0),
    )
    assert dec_0_vert.layout_mode == LayoutMode.FACE_TRACKING_9_16


def test_real_ffmpeg_pixel_verification_dual_then_solo_cutaway(
    isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end 6s FFmpeg test verifying decoded output pixels have no yellow borders or pillarboxes."""
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    # 1280x720 source:
    # t in [0, 3): dark studio bg + yellow borders + left green phone feed (inside black bars) + right blue feed
    # t in [3, 6): black background + centered magenta vertical phone feed (420..860)
    src_mp4 = tmp_path / "streamyard_cutaway_src.mp4"
    vf = (
        "drawbox=x=96:y=72:w=496:h=544:color=0xF5C814:t=fill:enable='lt(t,3)',"
        "drawbox=x=112:y=88:w=464:h=512:color=0x050505:t=fill:enable='lt(t,3)',"
        "drawbox=x=192:y=88:w=304:h=512:color=0x28AF46:t=fill:enable='lt(t,3)',"
        "drawbox=x=688:y=72:w=504:h=544:color=0xF5C814:t=fill:enable='lt(t,3)',"
        "drawbox=x=704:y=88:w=472:h=512:color=0x2D6ED2:t=fill:enable='lt(t,3)',"
        "drawbox=x=0:y=0:w=1280:h=720:color=0x040404:t=fill:enable='gte(t,3)',"
        "drawbox=x=448:y=0:w=384:h=720:color=0xC337AF:t=fill:enable='gte(t,3)'"
    )
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=0x0E0E0E:s=1280x720:r=25:d=6.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=6.0",
            "-filter_complex", f"[0:v]{vf}[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    # Extract 320x180 sampled RGB frames from the real encoded source
    dual_sample = np.full((180, 320, 3), 14, dtype=np.uint8)
    dual_sample[18:154, 24:148] = (245, 200, 20)
    dual_sample[22:150, 28:144] = (5, 5, 5)
    dual_sample[22:150, 48:124] = (40, 175, 70)
    dual_sample[18:154, 172:298] = (245, 200, 20)
    dual_sample[22:150, 176:294] = (45, 110, 210)

    solo_sample = np.full((180, 320, 3), 4, dtype=np.uint8)
    solo_sample[:, 112:208] = (195, 55, 175)

    f1 = FaceBox(x1=0.22, y1=0.26, x2=0.31, y2=0.58, score=0.96, track_id=1)
    f2 = FaceBox(x1=0.69, y1=0.28, x2=0.78, y2=0.60, score=0.96, track_id=2)
    f_solo = FaceBox(x1=0.45, y1=0.22, x2=0.55, y2=0.56, score=0.97, track_id=3)

    sampled_faces = [
        (0.0, [f1, f2]), (0.5, [f1, f2]), (1.0, [f1, f2]),
        (1.5, [f1, f2]), (2.0, [f1, f2]), (2.5, [f1, f2]),
        (3.0, [f_solo]), (3.5, [f_solo]), (4.0, [f_solo]),
        (4.5, [f_solo]), (5.0, [f_solo]), (5.5, [f_solo]),
    ]
    vis = VisionAnalysis(
        scene_cuts=[3.0],
        keyframes=[],
        faces_detected_count=18,
        sampled_faces=sampled_faces,
        sampled_frames_rgb=[(t, dual_sample if t < 3.0 else solo_sample) for t, _ in sampled_faces],
        sampled_active_boxes=[
            (t, (0.0, 0.0, 1.0, 1.0) if t < 3.0 else (0.35, 0.0, 0.65, 1.0))
            for t, _ in sampled_faces
        ],
    )
    import src.video_engine.renderer as renderer_mod

    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", lambda **kwargs: vis)

    preset = load_preset("default")
    cand = ClipCandidate(clip_id="e2e_v2", start_time=0.0, end_time=6.0, virality_score=92.0)
    words = [TranscriptionWord(word="TESTE", start=0.4, end=1.2)]

    out_mp4 = tmp_path / "e2e_v2_out.mp4"
    eng = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin, encoder="libx264", enable_face_tracking=True)
    res = eng.render_clip(
        source_video_path=src_mp4,
        clip=cand,
        words=words,
        preset=preset,
        output_path=out_mp4,
        temp_dir=tmp_path / "work_e2e_v2",
        cleanup_temp=False,
    )
    assert res.is_valid
    assert probe_video_dimensions(out_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)
    assert res.metrics["layout_modes_used"] == ["dual_cam_split", "face_tracking_9_16"]

    def _decode_rgb_at(ts_target: float) -> np.ndarray:
        with av.open(str(out_mp4)) as container:
            for fr in container.decode(video=0):
                if fr.time is not None and fr.time >= ts_target:
                    return fr.to_ndarray(format="rgb24")
        raise AssertionError(f"No decoded frame at t={ts_target}")

    # t=1.5s -> Dual 50/50 split: top is green (no yellow border, no blue bleed, no black bars), bottom is blue
    fr_dual = _decode_rgb_at(1.5)
    top_roi = fr_dual[150:750, 120:960]
    bot_roi = fr_dual[1150:1750, 120:960]
    # Dominant channel in top is G; dominant channel in bottom is B
    assert float(np.mean(top_roi[:, :, 1])) > float(np.mean(top_roi[:, :, 0])) + 60.0
    assert float(np.mean(top_roi[:, :, 1])) > float(np.mean(top_roi[:, :, 2])) + 60.0
    assert float(np.mean(bot_roi[:, :, 2])) > float(np.mean(bot_roi[:, :, 0])) + 60.0
    assert float(np.mean(bot_roi[:, :, 2])) > float(np.mean(bot_roi[:, :, 1])) + 40.0
    # Zero yellow border pixels (R>200, G>160, B<60) anywhere in top/bottom
    yellow_top = np.mean((top_roi[:, :, 0] > 200) & (top_roi[:, :, 1] > 160) & (top_roi[:, :, 2] < 60))
    yellow_bot = np.mean((bot_roi[:, :, 0] > 200) & (bot_roi[:, :, 1] > 160) & (bot_roi[:, :, 2] < 60))
    assert yellow_top < 0.01
    assert yellow_bot < 0.01

    # t=4.5s -> Full 9:16 solo shot: full frame is magenta (R & B high, G low, no black pillarboxes on left/right)
    fr_solo = _decode_rgb_at(4.5)
    left_edge = fr_solo[300:1500, 10:80]
    right_edge = fr_solo[300:1500, 1000:1070]
    assert float(np.mean(left_edge[:, :, 0])) > 120.0
    assert float(np.mean(left_edge[:, :, 2])) > 120.0
    assert float(np.mean(right_edge[:, :, 0])) > 120.0
    assert float(np.mean(right_edge[:, :, 2])) > 120.0


def test_legacy_default_json_v1_migrates_preserving_subtitles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    monkeypatch.setenv("AUTOCLIP_PRESETS_DIR", str(presets_dir))
    legacy_v1 = {
        "creator_id": "default",
        "name": "Live de Gameplay",
        "content_type": "live",
        "layout_mode": "split_screen_preset",
        "camera_crop": {"x": 1380, "y": 600, "width": 480, "height": 320},
        "gameplay_crop": {"x": 474, "y": 0, "width": 972, "height": 1080},
        "subtitle_preset": {"font_size": 64, "margin_v": 340},
    }
    (presets_dir / "default.json").write_text(json.dumps(legacy_v1), encoding="utf-8")

    with caplog.at_level("WARNING"):
        migrated = load_preset("default")

    assert migrated.profile_version == 2
    assert migrated.layout_mode == LayoutMode.AUTO_ADAPTIVE
    assert migrated.multi_cam_behavior == MultiCamBehavior.AUTO_SPLIT
    assert migrated.camera_crop is None
    assert migrated.gameplay_crop is None
    assert migrated.subtitle_preset.font_size == 64
    assert migrated.subtitle_preset.margin_v == 340
    assert "WinError 5" not in caplog.text


def test_retired_builtin_presets_map_to_default_in_api(isolate_autoclip_env, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.gui import api as gui_api

    monkeypatch.setattr(
        gui_api,
        "collect_health",
        lambda _runner: {"ready": True, "ffmpeg_ok": True, "ffprobe_ok": True},
    )
    router = APIRouter(JobRunner(EventBus()))
    for retired_id in ("podcast", "video_youtube", "irl_studio", "tela_tutorial", "collab_multicam"):
        job = router.create_job({"source_url": "https://youtube.com/watch?v=dQw4w9WgXcQ", "preset_id": retired_id})
        assert job["creator_preset_id"] == "default"
