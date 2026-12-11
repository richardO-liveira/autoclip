"""Regression tests for Wave 5A: renderer, face_tracker, webcam_detector, scene_detector, pcm_stream."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.analyzers.face_tracker import FaceBox, build_crop_track
from src.analyzers.pcm_stream import stream_ffmpeg_pcm_chunks
from src.analyzers.webcam_detector import WebcamOverlayBox, resolve_scene_crops
from src.core.models import CameraZone, CreatorPreset, CropBox, LayoutMode
from src.video_engine.renderer import _probe_media_stream_and_duration


def test_probe_media_stream_raises_when_all_probes_fail(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a valid video")
    with patch("src.video_engine.renderer.subprocess.run", side_effect=OSError("no ffprobe")), patch(
        "av.open", side_effect=RuntimeError("bad container")
    ):
        with pytest.raises(RuntimeError, match="Failed to probe media stream"):
            _probe_media_stream_and_duration(bad_file)


def test_camera_zone_relocates_gameplay_when_gameplay_crop_is_none() -> None:
    cam_zone = CameraZone(
        zone_id="z1",
        name="Alt Cam",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=0, y=0, width=480, height=480),
        gameplay_crop=None,
    )
    preset = CreatorPreset(
        creator_id="p1",
        name="P1",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1400, y=600, width=480, height=480),
        gameplay_crop=CropBox(x=0, y=0, width=972, height=1080),
        camera_zones=[cam_zone],
    )
    faces = [[FaceBox(x1=0.05, y1=0.05, x2=0.15, y2=0.20, score=0.95)]]
    decision = resolve_scene_crops(
        faces_per_frame=faces,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert decision.matched_zone_id == "z1"
    assert decision.gameplay_crop is not None
    # Gameplay crop should be relocated away from x=0..480
    assert decision.gameplay_crop.x >= 480


def test_build_crop_track_keeps_dimensions_consistent_with_keyframe_zero() -> None:
    wb1 = WebcamOverlayBox(x1=0.0, y1=0.0, x2=0.25, y2=0.25, confidence=0.9)
    wb2 = WebcamOverlayBox(x1=0.5, y1=0.5, x2=0.9, y2=0.9, confidence=0.9)
    samples = [
        (0.0, [FaceBox(x1=0.05, y1=0.05, x2=0.15, y2=0.15, score=0.9)]),
        (1.0, [FaceBox(x1=0.60, y1=0.60, x2=0.70, y2=0.70, score=0.9)]),
    ]
    kfs = build_crop_track(
        sampled_faces=samples,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=600,
        webcam_boxes=[wb1, wb2],
    )
    assert len(kfs) == 2
    assert (kfs[1].width, kfs[1].height) == (kfs[0].width, kfs[0].height)


def test_pcm_stream_raises_timeout_error_on_kill_timer(tmp_path: Path) -> None:
    audio_file = tmp_path / "a.m4a"
    audio_file.write_bytes(b"0" * 16)

    fake_proc = MagicMock()
    fake_proc.stdout.read.side_effect = [b""]
    fake_proc.stderr.read.return_value = b""
    fake_proc.poll.return_value = None
    fake_proc.returncode = -9

    class InstantTimer:
        def __init__(self, interval, fn):
            self.fn = fn
            self.daemon = False

        def start(self):
            self.fn()

        def cancel(self):
            pass

    with patch("src.analyzers.pcm_stream.subprocess.Popen", return_value=fake_proc), patch(
        "src.analyzers.pcm_stream.threading.Timer", InstantTimer
    ):
        with pytest.raises(TimeoutError, match="timed out"):
            list(stream_ffmpeg_pcm_chunks(audio_file, chunk_bytes=1024, timeout_s=0.01))
