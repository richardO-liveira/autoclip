"""Tests for PyAV scene cut detection, active-speaker tracking, layout advisor, and health API."""

import subprocess

import pytest

from src.analyzers.face_tracker import (
    FaceBox,
    UltraFaceDetector,
    build_crop_track,
    write_sendcmd_script,
)
from src.analyzers.layout_advisor import suggest_layout_from_faces, suggest_layout_from_jpeg
from src.analyzers.scene_detector import (
    detect_boundary_scene_cuts,
    detect_scene_cuts,
    snap_candidate_to_scene_cuts,
)
from src.core.config import discover_ffmpeg
from src.core.database import init_db
from src.core.models import ClipCandidate, TranscriptionWord
from src.gui.api import APIRouter, _HEALTH_CACHE, collect_health
from src.gui.job_runner import EventBus, JobRunner


def test_detect_scene_cuts_real_video(tmp_path):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin, "FFmpeg must be available"

    mp4_path = tmp_path / "two_scenes.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=25:d=1.5",
            "-f", "lavfi", "-i", "color=c=white:s=1280x720:r=25:d=1.5",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    cuts = detect_scene_cuts(mp4_path, sample_fps=8.0)
    assert any(1.25 <= ts <= 1.80 for ts in cuts), f"Expected cut near 1.5s, got {cuts}"


def test_snap_candidate_to_scene_cuts_preserves_words_and_duration():
    words = [
        TranscriptionWord(word="inicio", start=12.0, end=12.5, probability=0.95),
        TranscriptionWord(word="meio", start=24.0, end=24.6, probability=0.95),
        TranscriptionWord(word="fim", start=37.2, end=37.8, probability=0.95),
    ]
    cand = ClipCandidate(
        clip_id="snap_safe",
        start_time=10.0,
        end_time=40.0,
        virality_score=85.0,
        hook_strength=0.7,
    )
    snapped = snap_candidate_to_scene_cuts(
        cand,
        scene_cuts=[10.8, 39.2],
        words=words,
        duration_target=(20.0, 65.0),
    )
    assert snapped.start_time == pytest.approx(10.9, abs=0.05)
    assert snapped.end_time == pytest.approx(39.1, abs=0.05)

    # Putting words across the potential snap boundaries must prevent cutting/dropping them
    guarded_words = [
        TranscriptionWord(word="primeira", start=10.4, end=11.1, probability=0.95),
        TranscriptionWord(word="ultima", start=38.8, end=39.6, probability=0.95),
    ]
    kept = snap_candidate_to_scene_cuts(
        cand,
        scene_cuts=[10.8, 39.2],
        words=guarded_words,
        duration_target=(20.0, 65.0),
    )
    assert kept.start_time == 10.0
    assert kept.end_time == 40.0

    # Snapping that shrinks duration below 0.85 * duration_target[0] must revert to original bounds
    short_cand = ClipCandidate(
        clip_id="snap_min_dur",
        start_time=10.0,
        end_time=30.0,
        virality_score=75.0,
        hook_strength=0.6,
    )
    unchanged = snap_candidate_to_scene_cuts(
        short_cand,
        scene_cuts=[11.5, 28.5],
        words=[],
        duration_target=(20.0, 65.0),
        tolerance_s=2.0,
    )
    assert unchanged.start_time == 10.0
    assert unchanged.end_time == 30.0


def test_build_crop_track_hysteresis_deadzone_and_cut_reset(tmp_path):
    # Left and right speakers on 1920x1080 -> 608x1080 crop
    left_talking = FaceBox(x1=0.14, y1=0.20, x2=0.30, y2=0.52, score=0.95, mouth_motion=0.85)
    right_silent = FaceBox(x1=0.70, y1=0.20, x2=0.86, y2=0.52, score=0.95, mouth_motion=0.0)

    left_silent = FaceBox(x1=0.14, y1=0.20, x2=0.30, y2=0.52, score=0.95, mouth_motion=0.0)
    left_jitter = FaceBox(x1=0.142, y1=0.20, x2=0.302, y2=0.52, score=0.95, mouth_motion=0.85)
    right_talking = FaceBox(x1=0.70, y1=0.20, x2=0.86, y2=0.52, score=0.95, mouth_motion=0.95)

    sampled = [
        (0.0, [left_talking, right_silent]),
        # Tiny jitter below deadzone should hold exact same crop x
        (0.15, [left_jitter, right_silent]),
        # Right speaker starts talking at t=0.30 -> below speaker_dwell_s=0.80, must stay on left
        (0.30, [left_silent, right_talking]),
        (0.75, [left_silent, right_talking]),
        # At t=1.20 -> elapsed 0.90 >= 0.80s dwell -> switches & EMA smooths toward right
        (1.20, [left_silent, right_talking]),
        # Scene cut at 2.0s resets EMA immediately to left_talking
        (2.10, [left_talking, right_silent]),
    ]

    keyframes = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[2.0],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        ema_alpha=0.30,
        deadzone_ratio=0.025,
        speaker_dwell_s=0.80,
        hard_cut_jump_ratio=0.0,
    )
    assert len(keyframes) == len(sampled)

    # Deadzone preserves x at t=0.15
    assert keyframes[1].x == keyframes[0].x
    # Hysteresis keeps crop on left side before dwell completes
    assert keyframes[2].x == keyframes[0].x
    assert keyframes[3].x == keyframes[0].x
    # After dwell completes, crop moves smoothly right (greater than left, not yet full right=1194)
    right_target_x = int(round(0.78 * 1920 - 304))
    assert keyframes[0].x < keyframes[4].x < right_target_x
    # Scene cut at 2.0 triggers instant reset
    assert keyframes[5].is_cut is True
    assert keyframes[5].x == keyframes[0].x

    cmd_file = write_sendcmd_script(keyframes, tmp_path / "nested" / "track.cmd")
    assert cmd_file is not None and cmd_file.is_file()
    cmd_text = cmd_file.read_text(encoding="utf-8")
    assert "0.000 [enter] crop@track x " in cmd_text
    assert "[enter] crop@track y " in cmd_text
    assert "2.100 [enter] crop@track x " in cmd_text


def test_ultraface_model_and_layout_advisor(tmp_path):
    detector = UltraFaceDetector.get_default()
    assert detector.available is True

    import numpy as np

    blank_faces = detector.detect_rgb(np.zeros((240, 320, 3), dtype=np.uint8))
    assert isinstance(blank_faces, list)

    empty_advice = suggest_layout_from_faces([])
    assert empty_advice["layout_mode"] == "face_tracking_9_16"
    assert empty_advice["auto_face_tracking"] is True

    webcam_corner = [FaceBox(x1=0.04, y1=0.06, x2=0.14, y2=0.22, score=0.92)]
    split_advice = suggest_layout_from_faces(webcam_corner)
    assert split_advice["layout_mode"] == "split_screen_preset"
    assert split_advice["auto_face_tracking"] is False
    assert split_advice["camera_crop"] is not None
    assert split_advice["gameplay_crop"] is not None

    talking_head = [FaceBox(x1=0.35, y1=0.15, x2=0.65, y2=0.65, score=0.96)]
    vert_advice = suggest_layout_from_faces(talking_head)
    assert vert_advice["layout_mode"] == "face_tracking_9_16"
    assert vert_advice["auto_face_tracking"] is True

    # Real JPEG decode path through PyAV
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin
    jpg_path = tmp_path / "frame.jpg"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=1",
            "-vframes", "1",
            str(jpg_path),
        ],
        check=True,
        capture_output=True,
    )
    jpeg_advice = suggest_layout_from_jpeg(jpg_path.read_bytes(), detector=detector)
    assert jpeg_advice["layout_mode"] in {"face_tracking_9_16", "split_screen_preset"}
    assert "faces_detected" in jpeg_advice


def test_api_health_and_suggest_layout(tmp_path):
    init_db()
    _HEALTH_CACHE["data"] = None
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    sample_mp4 = tmp_path / "preview_src.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25",
            "-t", "1.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    try:
        runner = JobRunner(EventBus())
        router = APIRouter(runner)
        health = collect_health(runner, refresh=True)
        assert "hw_encoders" in health
        assert "libx264" in health["hw_encoders"]["available"]
        assert health["hw_encoders"]["recommended"] in health["hw_encoders"]["available"]

        suggestion = router.suggest_preset_layout({"source": str(sample_mp4), "timestamp": 0.2})
        assert suggestion["layout_mode"] in {"face_tracking_9_16", "split_screen_preset"}
        assert "camera_crop" in suggestion
        assert "reason" in suggestion
    finally:
        _HEALTH_CACHE["data"] = None


def test_build_crop_track_clamps_inside_small_corner_webcam():
    from src.analyzers.webcam_detector import WebcamOverlayBox

    # 380x260 top-right webcam on 1920x1080 -> normalized (1540/1920, 0, 1.0, 260/1080)
    bx, by, bw, bh = 1540, 0, 380, 260
    wb = WebcamOverlayBox(
        x1=bx / 1920.0,
        y1=by / 1080.0,
        x2=(bx + bw) / 1920.0,
        y2=(by + bh) / 1080.0,
        confidence=0.92,
        corner="top_right",
    )
    # Face slightly off-center near the left/bottom of the webcam box
    sampled = [
        (0.0, [FaceBox(x1=0.82, y1=0.05, x2=0.88, y2=0.15, score=0.95, is_webcam_box=True)]),
        (0.5, [FaceBox(x1=0.86, y1=0.08, x2=0.92, y2=0.18, score=0.95, is_webcam_box=True)]),
        (1.0, [FaceBox(x1=0.90, y1=0.06, x2=0.96, y2=0.16, score=0.95, is_webcam_box=True)]),
    ]
    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=576,
        crop_height=384,
        tracking_mode="lock_primary",
        webcam_boxes=[wb],
    )
    assert len(kfs) >= 1
    for kf in kfs:
        # Shrunk to fit 3:2 inside 380x260 (380x252 or 378x252)
        assert kf.width <= bw
        assert kf.height <= bh
        assert abs((kf.width / kf.height) - 1.5) < 0.08
        assert kf.x >= bx
        assert kf.y >= by
        assert kf.x + kf.width <= bx + bw
        assert kf.y + kf.height <= by + bh


def test_suggest_layout_from_faces_non_overlapping_gameplay():
    # Corner face on 1920x1080
    face = FaceBox(x1=0.78, y1=0.05, x2=0.88, y2=0.22, score=0.94)
    advice = suggest_layout_from_faces([face], 1920, 1080)
    assert advice["layout_mode"] == "split_screen_preset"
    cam = advice["camera_crop"]
    gp = advice["gameplay_crop"]
    assert cam is not None and gp is not None
    ix1 = max(cam["x"], gp["x"])
    iy1 = max(cam["y"], gp["y"])
    ix2 = min(cam["x"] + cam["width"], gp["x"] + gp["width"])
    iy2 = min(cam["y"] + cam["height"], gp["y"] + gp["height"])
    assert max(0, ix2 - ix1) * max(0, iy2 - iy1) == 0


def test_build_crop_track_empty_first_frame_keeps_consistent_clamped_dimensions():
    from src.analyzers.webcam_detector import WebcamOverlayBox

    bx, by, bw, bh = 1540, 0, 380, 260
    wb = WebcamOverlayBox(
        x1=bx / 1920.0,
        y1=by / 1080.0,
        x2=(bx + bw) / 1920.0,
        y2=(by + bh) / 1080.0,
        confidence=0.92,
        corner="top_right",
    )
    face_in_wb = FaceBox(x1=0.84, y1=0.06, x2=0.92, y2=0.18, score=0.95, is_webcam_box=True)
    kfs = build_crop_track(
        sampled_faces=[(0.0, []), (0.2, [face_in_wb])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=576,
        crop_height=384,
        tracking_mode="lock_primary",
        webcam_boxes=[wb],
    )
    assert len(kfs) == 2
    assert (kfs[0].width, kfs[0].height) == (kfs[1].width, kfs[1].height)
    for kf in kfs:
        assert kf.width <= bw and kf.height <= bh
        assert kf.x >= bx and kf.y >= by
        assert kf.x + kf.width <= bx + bw
        assert kf.y + kf.height <= by + bh


def test_detect_boundary_scene_cuts_decodes_only_boundary_windows(tmp_path, monkeypatch):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin, "FFmpeg must be available"

    mp4_path = tmp_path / "four_scenes.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x360:r=25:d=1.2",
            "-f", "lavfi", "-i", "color=c=white:s=640x360:r=25:d=1.5",
            "-f", "lavfi", "-i", "color=c=black:s=640x360:r=25:d=1.5",
            "-f", "lavfi", "-i", "color=c=white:s=640x360:r=25:d=1.2",
            "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
            "-map", "[v]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    # Cuts occur at ~1.2s, ~2.7s (middle), and ~4.2s.
    # Boundary detection around [1.2, 4.2] with tolerance=0.6 should find ~1.2 and ~4.2, skipping ~2.7.
    boundary_cuts = detect_boundary_scene_cuts(
        mp4_path,
        start_time=1.2,
        end_time=4.2,
        tolerance_s=0.6,
        sample_fps=8.0,
    )
    assert any(0.9 <= c <= 1.6 for c in boundary_cuts), f"Expected start cut near 1.2s, got {boundary_cuts}"
    assert any(3.9 <= c <= 4.6 for c in boundary_cuts), f"Expected end cut near 4.2s, got {boundary_cuts}"
    assert not any(2.2 <= c <= 3.2 for c in boundary_cuts), f"Middle cut near 2.7s should be skipped, got {boundary_cuts}"

    # Overlapping windows merge into a single decode call
    from src.analyzers import scene_detector as sd_mod

    seen_windows = []
    orig_detect = sd_mod.detect_scene_cuts

    def _spy_detect(video_path, start_time=0.0, end_time=None, **kwargs):
        seen_windows.append((start_time, end_time))
        return orig_detect(video_path, start_time=start_time, end_time=end_time, **kwargs)

    monkeypatch.setattr(sd_mod, "detect_scene_cuts", _spy_detect)
    detect_boundary_scene_cuts(mp4_path, start_time=1.0, end_time=2.5, tolerance_s=1.5)
    assert seen_windows == [(0.0, 4.0)]


def test_build_crop_track_hard_cut_tripod_and_30hz_interpolation(tmp_path):
    from src.analyzers.face_tracker import CropKeyframe

    # 1. Hard cut between two distant speakers snaps cleanly (is_cut=True) with no mid-screen drag
    left_talking = FaceBox(x1=0.14, y1=0.20, x2=0.30, y2=0.52, score=0.95, mouth_motion=0.90)
    right_silent = FaceBox(x1=0.70, y1=0.20, x2=0.86, y2=0.52, score=0.95, mouth_motion=0.0)
    left_silent = FaceBox(x1=0.14, y1=0.20, x2=0.30, y2=0.52, score=0.95, mouth_motion=0.0)
    right_talking = FaceBox(x1=0.70, y1=0.20, x2=0.86, y2=0.52, score=0.95, mouth_motion=0.95)

    sampled = [
        (0.0, [left_talking, right_silent]),
        (0.4, [left_talking, right_silent]),
        (0.8, [left_silent, right_talking]),
        (1.6, [left_silent, right_talking]),
        (2.4, [left_silent, right_talking]),
        (3.2, [left_silent, right_talking]),
    ]
    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="tripod",
    )
    left_target_x = int(round(0.22 * 1920 - 304))
    right_target_x = int(round(0.78 * 1920 - 304))
    assert kfs[0].x == left_target_x
    assert kfs[-1].x == right_target_x
    # Must jump straight from left_target_x to right_target_x (no intermediate mid-screen pan frame)
    assert all(kf.x in (left_target_x, right_target_x) for kf in kfs)
    cut_kfs = [kf for kf in kfs if kf.is_cut]
    assert len(cut_kfs) == 1 and cut_kfs[0].x == right_target_x

    # 2. Tripod stability holds camera completely still for minor head sway (~5% width < 8.5% deadzone)
    sway_sampled = [
        (0.0, [FaceBox(x1=0.40, y1=0.20, x2=0.56, y2=0.52, score=0.95)]),
        (0.5, [FaceBox(x1=0.45, y1=0.20, x2=0.61, y2=0.52, score=0.95)]),
        (1.0, [FaceBox(x1=0.36, y1=0.20, x2=0.52, y2=0.52, score=0.95)]),
    ]
    tripod_kfs = build_crop_track(
        sampled_faces=sway_sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        camera_stability="tripod",
    )
    assert len({kf.x for kf in tripod_kfs}) == 1

    # 3. write_sendcmd_script interpolates smooth pans at ~30Hz, but emits 1 instant command on is_cut=True
    smooth_cmd = write_sendcmd_script(
        [
            CropKeyframe(0.0, 100, 0, 608, 1080, is_cut=False),
            CropKeyframe(0.5, 400, 0, 608, 1080, is_cut=False),
        ],
        tmp_path / "smooth.cmd",
    )
    assert smooth_cmd is not None
    smooth_lines = smooth_cmd.read_text(encoding="utf-8").splitlines()
    assert len(smooth_lines) >= 10

    cut_cmd = write_sendcmd_script(
        [
            CropKeyframe(0.0, 100, 0, 608, 1080, is_cut=False),
            CropKeyframe(0.5, 1100, 0, 608, 1080, is_cut=True),
        ],
        tmp_path / "hardcut.cmd",
    )
    assert cut_cmd is not None
    cut_lines = cut_cmd.read_text(encoding="utf-8").splitlines()
    assert len(cut_lines) == 2
    assert cut_lines[1].startswith("0.500 [enter] crop@track x 1100")
