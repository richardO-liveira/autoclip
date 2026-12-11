"""Regression unit tests for the 8 Analyzer audit fixes."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.analyzers import audio_analyzer, face_tracker, signal_fusion, vad_detector
from src.analyzers.face_embedder import (
    _compute_numpy_appearance_embedding,
    auto_enroll_primary_streamer,
)
from src.analyzers.face_tracker import (
    FaceBox,
    UltraFaceDetector,
    analyze_video_segment_vision,
    build_crop_track,
)
from src.analyzers.layout_advisor import suggest_layout_from_faces
from src.analyzers.scene_detector import detect_scene_cuts_from_luma, snap_candidate_to_scene_cuts
from src.analyzers.signal_fusion import fuse_multimodal_signals
from src.analyzers.webcam_detector import (
    WebcamOverlayBox,
    _relocate_gameplay_away_from_cams,
    detect_static_webcam_boxes,
    resolve_scene_crops,
)
from src.core.models import ClipCandidate, CreatorPreset, CropBox, LayoutMode


def test_analyze_video_segment_vision_shifts_vad_intervals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fix 1: vad_intervals in absolute video seconds must be shifted by -start_time."""
    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"")

    fake_frame = MagicMock()
    fake_frame.reformat.return_value.to_ndarray.side_effect = [
        np.zeros((90, 160), dtype=np.uint8),
        np.zeros((240, 320, 3), dtype=np.uint8),
        np.zeros((90, 160), dtype=np.uint8),
        np.zeros((240, 320, 3), dtype=np.uint8),
    ]

    monkeypatch.setattr(
        face_tracker,
        "iter_sampled_video_frames",
        lambda *a, **kw: [(101.0, fake_frame), (105.0, fake_frame)],
    )
    monkeypatch.setattr(
        face_tracker,
        "annotate_faces_with_webcam_and_identity",
        lambda **kw: ([], []),
    )

    captured: dict = {}

    def _fake_build_crop_track(**kwargs):
        captured["vad_intervals"] = kwargs["vad_intervals"]
        return []

    monkeypatch.setattr(face_tracker, "build_crop_track", _fake_build_crop_track)

    class _NoopDetector:
        available = False

    analyze_video_segment_vision(
        video_path=dummy_video,
        start_time=100.0,
        end_time=110.0,
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        detector=_NoopDetector(),  # type: ignore[arg-type]
        vad_intervals=[(95.0, 102.5), (106.0, 120.0), (150.0, 160.0)],
    )

    assert captured["vad_intervals"] == [(0.0, 2.5), (6.0, 10.0)]


@pytest.mark.parametrize("w,h", [(1280, 720), (3840, 2160)])
def test_suggest_layout_from_faces_respects_source_dimensions(w: int, h: int) -> None:
    """Fix 2: suggest_layout_from_faces must scale crops to source_width/source_height."""
    for faces in (
        [],
        [FaceBox(x1=0.05, y1=0.08, x2=0.14, y2=0.22, score=0.95)],
        [FaceBox(x1=0.40, y1=0.20, x2=0.60, y2=0.60, score=0.95)],
    ):
        res = suggest_layout_from_faces(faces, source_width=w, source_height=h)
        cam = res["camera_crop"]
        assert cam["x"] % 2 == 0 and cam["y"] % 2 == 0
        assert cam["width"] % 2 == 0 and cam["height"] % 2 == 0
        assert 0 <= cam["x"] and cam["x"] + cam["width"] <= w
        assert 0 <= cam["y"] and cam["y"] + cam["height"] <= h
        if res["gameplay_crop"] is not None:
            gp = res["gameplay_crop"]
            assert gp["x"] % 2 == 0 and gp["width"] % 2 == 0
            assert 0 <= gp["x"] and gp["x"] + gp["width"] <= w
            assert 0 <= gp["y"] and gp["y"] + gp["height"] <= h


def test_face_embedder_non112_numpy_fallback_and_mixed_dims() -> None:
    """Fix 3: NumPy fallback handles non-112x112 crops without NaN and auto_enroll skips dim mismatch."""
    crop_96 = np.random.default_rng(42).integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
    emb = _compute_numpy_appearance_embedding(crop_96)
    assert emb.shape == (128,)
    assert np.all(np.isfinite(emb))

    f_128 = SimpleNamespace(embedding=tuple([0.1] * 128), is_webcam_box=True, area=0.03)
    f_512 = SimpleNamespace(embedding=tuple([0.2] * 512), is_webcam_box=False, area=0.02)
    elected = auto_enroll_primary_streamer([[f_128], [f_512]])
    assert elected is not None
    assert len(elected) in (128, 512)


def test_detect_static_webcam_boxes_edge_face_no_nan() -> None:
    """Fix 4: Faces touching bottom/right edge must not produce empty slice -> NaN."""
    frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(4)]
    edge_face = FaceBox(x1=0.95, y1=0.95, x2=1.0, y2=1.0, score=0.9)
    boxes = detect_static_webcam_boxes(frames, [[edge_face] for _ in range(4)])
    for b in boxes:
        assert math.isfinite(b.confidence)


def test_resolve_scene_crops_spatial_median_and_dual_cam_relocation() -> None:
    """Fix 5: med_face uses spatial median and dual-cam avoids both c1 and c2."""
    # Temporal middle (index 1) is an outlier at x=0.9, while 0 and 2 are at x=0.12
    f_left_1 = FaceBox(x1=0.08, y1=0.10, x2=0.16, y2=0.24, score=0.95)
    f_outlier = FaceBox(x1=0.86, y1=0.80, x2=0.94, y2=0.94, score=0.95)
    f_left_2 = FaceBox(x1=0.09, y1=0.11, x2=0.17, y2=0.25, score=0.95)

    preset = CreatorPreset(
        creator_id="p1",
        name="p1",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1400, y=100, width=320, height=240),
        gameplay_crop=CropBox(x=400, y=0, width=972, height=1080),
        auto_relocate_webcam=True,
        scene_adaptive_layout=False,
    )
    decision = resolve_scene_crops(
        faces_per_frame=[[f_left_1], [f_outlier], [f_left_2]],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert decision.camera_crop is not None
    assert decision.camera_crop.x < 400

    # Dual-cam relocation avoids both left (c1) and right (c2) webcams
    c1 = CropBox(x=0, y=0, width=360, height=270)
    c2 = CropBox(x=1560, y=0, width=360, height=270)
    gp = _relocate_gameplay_away_from_cams([c1, c2], CropBox(x=0, y=0, width=972, height=1080), 1920, 1080)
    assert gp.x >= 360 and gp.x + gp.width <= 1560


def test_signal_fusion_and_ffmpeg_error_handling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fix 6: NaN duration, malformed heatmap weight redistribution, and non-zero FFmpeg exit."""
    sig = fuse_multimodal_signals(
        audio_rms=[0.0, 0.0],
        vad_intervals=[(0.0, 2.0)],
        heatmap=[{"bad_key": 123}],
        duration=float("nan"),
    )
    assert len(sig.signals) == 2
    assert sig.signals[0].composite_hype_score == 1.0

    dummy = tmp_path / "no_audio.mp4"
    dummy.write_bytes(b"x")

    class _FailProc:
        stdout = MagicMock()
        stderr = MagicMock()
        returncode = 1

        def __init__(self) -> None:
            self.stdout.read.return_value = b""
            self.stdout.closed = False
            self.stderr.read.return_value = b"Output file does not contain any stream"
            self.stderr.closed = False

        def poll(self):
            return 1

        def kill(self):
            pass

        def wait(self):
            return 1

    monkeypatch.setattr(audio_analyzer.subprocess, "Popen", lambda *a, **kw: _FailProc())
    with pytest.raises(RuntimeError, match="exit 1"):
        audio_analyzer.compute_audio_rms_curve(dummy)

    monkeypatch.setattr(vad_detector.subprocess, "Popen", lambda *a, **kw: _FailProc())
    with pytest.raises(RuntimeError, match="exit 1"):
        vad_detector.detect_speech_segments(dummy)

    monkeypatch.setattr(signal_fusion.subprocess, "Popen", lambda *a, **kw: _FailProc())
    with pytest.raises(RuntimeError, match="exit 1"):
        signal_fusion.analyze_audio_and_vad_single_pass(dummy)


def test_scene_detector_mixed_shapes_and_short_snap() -> None:
    """Fix 7: Differing frame shapes do not crash; snap does not clamp end_time to start+1.0."""
    f1 = np.zeros((90, 160), dtype=np.uint8)
    f2 = np.full((120, 160), 255, dtype=np.uint8)
    cuts = detect_scene_cuts_from_luma([(0.0, f1), (1.0, f2)])
    assert cuts == [1.0]

    cand = ClipCandidate(
        clip_id="c1",
        start_time=10.0,
        end_time=16.0,
        hook_title="t",
        reasoning="r",
        virality_score=8.0,
    )
    # Scene cut at 11.45 -> start snaps to 11.55; cut at 11.0 is < new_start+1.0 so end must not clamp to 12.55
    snapped = snap_candidate_to_scene_cuts(cand, scene_cuts=[11.45, 11.0], tolerance_s=5.5, duration_target=(5.0, 20.0))
    assert snapped.end_time == 16.0


def test_face_tracker_zero_dim_and_min_persistence() -> None:
    """Fix 8: detect_rgb guards 0-dim images; build_crop_track applies min_face_persistence."""
    det = UltraFaceDetector()
    det._init_attempted = True
    det._session = MagicMock()
    det._input_name = "input"
    assert det.detect_rgb(np.zeros((0, 0, 3), dtype=np.uint8)) == []

    # Transient outlier face on frame 0 only, persistent face on frames 1..3
    transient = FaceBox(x1=0.05, y1=0.1, x2=0.15, y2=0.3, score=0.99)
    persistent = FaceBox(x1=0.75, y1=0.1, x2=0.85, y2=0.3, score=0.90)
    kfs = build_crop_track(
        sampled_faces=[(0.0, [transient]), (0.5, [persistent]), (1.0, [persistent])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        min_face_persistence=2,
    )
    # Frame 0 had only the transient face -> centered instead of jumping to x=0
    assert kfs[0].x == 656


def test_pcm_stream_carry_byte_alignment_and_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """stream_ffmpeg_pcm_chunks preserves 16-bit PCM alignment across odd read splits."""
    from src.analyzers import pcm_stream

    audio_file = tmp_path / "sample.m4a"
    audio_file.write_bytes(b"fake_audio")

    raw_samples = np.array([1000, -1000, 2000, -2000], dtype=np.int16).tobytes()
    # Split across an odd byte boundary (3 bytes, then 5 bytes, then EOF)
    reads = [raw_samples[:3], raw_samples[3:], b""]

    class _SplitProc:
        stdout = MagicMock()
        stderr = MagicMock()
        returncode = 0

        def __init__(self) -> None:
            self.stdout.read.side_effect = reads
            self.stdout.closed = False
            self.stderr.read.return_value = b""
            self.stderr.closed = False

        def poll(self):
            return 0

        def kill(self):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(pcm_stream.subprocess, "Popen", lambda *a, **kw: _SplitProc())
    chunks = list(pcm_stream.stream_ffmpeg_pcm_chunks(audio_file, chunk_bytes=4))
    assert all(len(c) % 2 == 0 for c in chunks)
    reconstructed = np.frombuffer(b"".join(chunks), dtype=np.int16)
    assert reconstructed.tolist() == [1000, -1000, 2000, -2000]

    with pytest.raises(FileNotFoundError):
        list(pcm_stream.stream_ffmpeg_pcm_chunks(tmp_path / "missing.m4a", chunk_bytes=4))
