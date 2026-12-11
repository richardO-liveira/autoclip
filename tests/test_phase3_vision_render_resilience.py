"""Phase 3 resilience tests for analyzers, video rendering, hardware probing, and ASS subtitles."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np
import pytest

from src.analyzers import layout_advisor, scene_detector, signal_fusion
from src.analyzers.face_embedder import FaceEmbedder
from src.analyzers.face_tracker import UltraFaceDetector
from src.core.models import ClipCandidate, CreatorPreset, SubtitlePreset, TranscriptionWord
from src.subtitles.ass_generator import _RawWordEvent, _TimedEvent, _format_karaoke_fill_lines, compile_ass_subtitles
from src.video_engine import hw_accel
from src.video_engine.renderer import VideoRenderEngine


def test_iter_sampled_video_frames_skips_corrupt_packet_and_yields_valid_frames(tmp_path, monkeypatch):
    video_file = tmp_path / "corrupt.mp4"
    video_file.write_bytes(b"fake-mp4")

    valid_frame_1 = SimpleNamespace(time=0.0, pts=0)
    valid_frame_2 = SimpleNamespace(time=1.0, pts=1000)

    def _corrupt_stream():
        yield valid_frame_1
        raise av.InvalidDataError(0, "corrupt packet")

    class _FakeContainer:
        def __init__(self) -> None:
            self.streams = [SimpleNamespace(type="video", thread_type=None, time_base=1.0)]
            self._calls = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def seek(self, *args, **kwargs):
            return None

        def decode(self, stream):
            # Yield one valid frame, raise AVError on the second, then never reached;
            # Instead yield a generator that raises mid-iteration? In Python, raising inside
            # a generator terminates it. PyAV's container.decode() is a C iterator that can
            # continue after next() raises, so simulate that with a custom iterator class.
            class _PacketIter:
                def __init__(self):
                    self.step = 0

                def __iter__(self):
                    return self

                def __next__(self):
                    self.step += 1
                    if self.step == 1:
                        return valid_frame_1
                    if self.step == 2:
                        raise av.InvalidDataError(0, "corrupt packet")
                    if self.step == 3:
                        return valid_frame_2
                    raise StopIteration

            return _PacketIter()

    monkeypatch.setattr(scene_detector.av, "open", lambda *_a, **_kw: _FakeContainer())

    frames = list(scene_detector.iter_sampled_video_frames(video_file, sample_fps=2.0))
    assert len(frames) == 2
    assert frames[0][0] == 0.0
    assert frames[1][0] == 1.0


def test_ultraface_and_face_embedder_handle_onnx_errors_and_invalid_shapes():
    detector = UltraFaceDetector(model_path=None)
    bad_session = MagicMock()
    bad_session.run.side_effect = RuntimeError("ONNX runtime failure")
    detector._session = bad_session
    detector._input_name = "input"
    detector._loaded = True

    # Invalid shapes return [] without calling ONNX
    assert detector.detect_rgb(np.zeros((10, 10), dtype=np.uint8)) == []
    assert detector.detect_rgb(np.zeros((0, 10, 3), dtype=np.uint8)) == []

    # Valid shape + ONNX exception returns [] safely
    valid_img = np.zeros((240, 320, 3), dtype=np.uint8)
    assert detector.detect_rgb(valid_img) == []
    assert bad_session.run.called

    embedder = FaceEmbedder(model_path=None)
    embedder._session = bad_session
    embedder._input_name = "data"
    embedder._input_size = (112, 112)
    embedder._nhwc = False
    embedder._load_attempted = True

    crop = np.full((112, 112, 3), 128, dtype=np.uint8)
    crop[:56, :56] = [210, 130, 90]
    crop[56:, 56:] = [50, 175, 220]
    vec = embedder.embed_crop(crop)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (128,)
    assert np.all(np.isfinite(vec))
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-4) == 1.0


def test_layout_advisor_handles_corrupt_jpeg_bytes_gracefully():
    corrupt_bytes = b"\xff\xd8\xff\xe0CORRUPT_JPEG_DATA"
    fake_detector = MagicMock()
    fake_detector.available = False

    suggestion = layout_advisor.suggest_layout_from_jpeg(corrupt_bytes, detector=fake_detector)
    assert isinstance(suggestion, dict)
    assert "layout_mode" in suggestion

    faces_resp = layout_advisor.detect_faces_from_jpeg(corrupt_bytes, detector=fake_detector)
    assert isinstance(faces_resp, dict)
    assert faces_resp["faces"] == []
    assert "suggestion" in faces_resp


def test_analyze_and_fuse_signals_falls_back_on_no_audio_stream(tmp_path, monkeypatch):
    video_only = tmp_path / "silent_video.mp4"
    video_only.write_bytes(b"fake-video-only")

    monkeypatch.setattr(
        signal_fusion,
        "analyze_audio_and_vad_single_pass",
        MagicMock(side_effect=RuntimeError("Output file does not contain any stream")),
    )

    heatmap = [
        {"start_time": 0.0, "end_time": 2.0, "value": 0.2},
        {"start_time": 2.0, "end_time": 4.0, "value": 0.9},
    ]
    data = signal_fusion.analyze_and_fuse_signals(
        video_only,
        heatmap_data=heatmap,
        video_id="no_audio_job",
        duration=4.0,
    )
    assert data.video_id == "no_audio_job"
    assert len(data.signals) == 4
    assert all(pt.audio_rms_db == -90.0 for pt in data.signals)
    assert all(pt.vad_probability == 0.0 for pt in data.signals)
    assert any(pt.heatmap_intensity > 0.0 for pt in data.signals)


def test_discover_hw_encoders_does_not_cache_transient_timeout(monkeypatch):
    hw_accel._ENCODER_CACHE.clear()
    monkeypatch.setattr(hw_accel, "discover_ffmpeg", lambda _p=None: ("/usr/bin/ffmpeg", None))

    now = {"t": 1000.0}
    monkeypatch.setattr(hw_accel.time, "monotonic", lambda: now["t"])

    call_count = {"n": 0}

    def _fake_probe(ffmpeg_bin: str, encoder: str) -> bool:
        call_count["n"] += 1
        if call_count["n"] <= len(hw_accel.HW_ENCODERS):
            hw_accel._PROBE_STATE.timed_out = True
            return False
        return encoder == "h264_nvenc"

    monkeypatch.setattr(hw_accel, "_probe_single_encoder", _fake_probe)

    first = hw_accel.discover_hw_encoders(ffmpeg_path="/usr/bin/ffmpeg")
    assert first["recommended"] == "libx264"
    assert first["gpu_accelerated"] is False
    # Short-TTL cached during transient total timeout so consecutive clips don't stall 8s+ each
    cached_during_ttl = hw_accel.discover_hw_encoders(ffmpeg_path="/usr/bin/ffmpeg")
    assert cached_during_ttl["recommended"] == "libx264"
    assert call_count["n"] == len(hw_accel.HW_ENCODERS)

    # After TTL expires, subsequent call re-probes and caches NVENC permanently
    now["t"] += hw_accel._TIMEOUT_CACHE_TTL_S + 1.0
    second = hw_accel.discover_hw_encoders(ffmpeg_path="/usr/bin/ffmpeg")
    assert second["recommended"] == "h264_nvenc"
    assert second["gpu_accelerated"] is True
    assert "/usr/bin/ffmpeg" in hw_accel._ENCODER_CACHE
    assert hw_accel._ENCODER_CACHE["/usr/bin/ffmpeg"]["_expires_at"] is None
    hw_accel._ENCODER_CACHE.clear()


def test_render_clip_retries_without_subtitles_on_ass_filter_error(tmp_path, monkeypatch):
    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"fake-source")
    out_video = tmp_path / "out.mp4"

    monkeypatch.setattr("src.video_engine.renderer.discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        "src.video_engine.renderer._probe_media_stream_and_duration",
        lambda *_a, **_kw: (1920, 1080, True, 20.0),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda **_kw: ("libx264", ["-c:v", "libx264"]),
    )

    engine = VideoRenderEngine(enable_face_tracking=False, encoder="libx264")
    monkeypatch.setattr(
        engine,
        "_compute_tracking_plan",
        lambda **_kw: (None, None, 0, None, None),
    )

    attempts: list[list[str]] = []

    def _fake_run_ffmpeg(cmd, work_dir, total_duration, clip_id, tmp_out):
        attempts.append(list(cmd))
        if len(attempts) == 1:
            return SimpleNamespace(returncode=1, stderr="Error initializing filter 'ass' / libass font error")
        tmp_out.write_bytes(b"rendered-mp4-without-subs")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(engine, "_run_ffmpeg_subprocess", _fake_run_ffmpeg)

    clip = ClipCandidate(
        clip_id="sub_fallback_1",
        start_time=0.0,
        end_time=5.0,
        virality_score=85.0,
    )
    words = [TranscriptionWord(word="Olá", start=0.2, end=0.8, probability=0.95)]
    preset = CreatorPreset(creator_id="test", name="Test", enable_cold_open=False)

    res = engine.render_clip(
        source_video_path=src_video,
        clip=clip,
        words=words,
        preset=preset,
        output_path=out_video,
        temp_dir=tmp_path / "work",
    )

    assert len(attempts) == 2
    assert res.is_valid is True
    assert out_video.is_file()
    assert res.metrics["subtitles_burned"] is False


def test_compile_ass_sanitizes_font_name_and_karaoke_fill_avoids_kf0(tmp_path):
    ass_out = tmp_path / "test.ass"
    preset = SubtitlePreset(font_name="My,Bad\nFont\rName")
    clip = ClipCandidate(clip_id="c1", start_time=0.0, end_time=4.0, virality_score=80.0)
    words = [TranscriptionWord(word="Teste", start=0.1, end=0.9, probability=0.9)]

    compile_ass_subtitles(words, clip, preset, ass_out)
    content = ass_out.read_text(encoding="utf-8")
    style_lines = [line for line in content.splitlines() if line.startswith("Style: TikTok,")]
    assert len(style_lines) == 1
    assert "\n" not in style_lines[0]
    assert "My BadFontName" in style_lines[0]
    assert style_lines[0].split(",")[1] == "My BadFontName"

    # Active words in _format_karaoke_fill_lines must have dur_cs >= 1 (never {\kf0})
    chunk_texts = ["HELLO", "WORLD"]
    ev0 = _RawWordEvent(
        chunk_texts=chunk_texts,
        active_idx=0,
        raw_start_cs=100,
        raw_end_cs=100,
        is_chunk_last=False,
        chunk_id=0,
    )
    ev1 = _RawWordEvent(
        chunk_texts=chunk_texts,
        active_idx=1,
        raw_start_cs=100,
        raw_end_cs=100,
        is_chunk_last=True,
        chunk_id=0,
    )
    timed = [
        _TimedEvent(ev=ev0, s_cs=100, e_cs=100),
        _TimedEvent(ev=ev1, s_cs=100, e_cs=100),
    ]
    lines = _format_karaoke_fill_lines(timed)
    assert len(lines) == 1
    assert "{\\kf0}" not in lines[0]
    assert "{\\kf1}HELLO" in lines[0]
    assert "{\\kf1}WORLD" in lines[0]


def test_vad_intervals_not_double_subtracted_and_zero_pan_sendcmd_skipped(tmp_path, monkeypatch):
    from src.analyzers.face_tracker import CropKeyframe, FaceBox, VisionAnalysis
    from src.core.models import CropBox, LayoutMode

    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"fake-source")
    out_video = tmp_path / "out.mp4"

    monkeypatch.setattr("src.video_engine.renderer.discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        "src.video_engine.renderer._probe_media_stream_and_duration",
        lambda *_a, **_kw: (1920, 1080, True, 200.0),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda **_kw: ("libx264", ["-c:v", "libx264"]),
    )

    vision_calls = []

    def _fake_vision(**kwargs):
        vision_calls.append(
            {
                "start_time": kwargs["start_time"],
                "end_time": kwargs["end_time"],
                "vad_intervals": kwargs["vad_intervals"],
            }
        )
        return VisionAnalysis(
            scene_cuts=[10.0] if kwargs["start_time"] == 100.0 else [],
            keyframes=[CropKeyframe(0.0, 100, 0, 608, 1080, False)],
            faces_detected_count=2,
            sampled_faces=[
                (1.0, [FaceBox(0.2, 0.2, 0.4, 0.5, 0.95)]),
                (12.0, [FaceBox(0.6, 0.2, 0.8, 0.5, 0.95)]),
            ]
            if kwargs["start_time"] == 100.0
            else [(0.5, [FaceBox(0.2, 0.2, 0.4, 0.5, 0.95)])],
        )

    monkeypatch.setattr("src.video_engine.renderer.analyze_video_segment_vision", _fake_vision)

    build_track_vads = []
    from src.video_engine import renderer as renderer_mod

    orig_build_track = renderer_mod.build_crop_track

    def _spy_build_crop_track(*args, **kwargs):
        build_track_vads.append(kwargs.get("vad_intervals"))
        return orig_build_track(*args, **kwargs)

    monkeypatch.setattr("src.video_engine.renderer.build_crop_track", _spy_build_crop_track)

    captured_cmds = []

    def _fake_run_ffmpeg(cmd, work_dir, total_duration, clip_id, tmp_out):
        captured_cmds.append(list(cmd))
        tmp_out.write_bytes(b"rendered-mp4")
        return SimpleNamespace(returncode=0, stderr="")

    engine = VideoRenderEngine(enable_face_tracking=True, encoder="libx264")
    monkeypatch.setattr(engine, "_run_ffmpeg_subprocess", _fake_run_ffmpeg)

    # 1. Clip at [100, 130] with cold open [110, 112] overlapping clip and clip-relative VAD [(2, 5), (11, 22)]
    clip = ClipCandidate(
        clip_id="vad_test_1",
        start_time=100.0,
        end_time=130.0,
        cold_open_start=110.0,
        cold_open_end=112.0,
        virality_score=90.0,
    )
    preset = CreatorPreset(
        creator_id="vad_p",
        name="VAD P",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        auto_face_tracking=True,
        enable_cold_open=True,
        scene_adaptive_layout=True,
    )
    engine.render_clip(
        source_video_path=src_video,
        clip=clip,
        words=[],
        preset=preset,
        output_path=out_video,
        temp_dir=tmp_path / "work1",
        vad_intervals=[(2.0, 5.0), (11.0, 22.0)],
        cleanup_temp=True,
    )

    assert len(vision_calls) == 2
    assert vision_calls[0]["start_time"] == 100.0
    assert vision_calls[0]["vad_intervals"] == [(102.0, 105.0), (111.0, 122.0)]
    assert vision_calls[1]["start_time"] == 110.0
    assert vision_calls[1]["vad_intervals"] == [(111.0, 112.0)]
    # Sub-intervals in _build_intervals_for_vis: co=[0..2] -> [(1.0, 2.0)]; sc0=[0..10] -> [(2.0, 5.0)]; sc1=[10..30] -> [(1.0, 12.0)]
    assert build_track_vads[0] == [(1.0, 2.0)]
    assert build_track_vads[1] == [(2.0, 5.0)]
    assert build_track_vads[2] == [(1.0, 12.0)]

    # 2. Fixed camera_crop with zero panning room skips redundant _track.cmd; non-cold-open sets PTS-STARTPTS
    vision_calls.clear()
    captured_cmds.clear()
    work2 = tmp_path / "work2"
    fixed_preset = CreatorPreset(
        creator_id="fixed_cam",
        name="Fixed Cam",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        camera_crop=CropBox(x=656, y=0, width=608, height=1080),
        auto_face_tracking=True,
        enable_cold_open=False,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    clip2 = ClipCandidate(clip_id="vad_test_2", start_time=50.0, end_time=60.0, virality_score=85.0)
    res2 = engine.render_clip(
        source_video_path=src_video,
        clip=clip2,
        words=[],
        preset=fixed_preset,
        output_path=tmp_path / "out2.mp4",
        temp_dir=work2,
        vad_intervals=[(1.0, 4.0)],
        cleanup_temp=True,
    )
    assert vision_calls[0]["vad_intervals"] == [(51.0, 54.0)]
    assert res2.metrics["face_tracking"] is False
    assert list(work2.glob("*.cmd")) == []
    fg = captured_cmds[0][captured_cmds[0].index("-filter_complex") + 1]
    assert "[0:V]setpts=PTS-STARTPTS[v0]" in fg
    assert "[0:a]asetpts=PTS-STARTPTS[a0]" in fg
    assert "sendcmd" not in fg


def test_analyze_video_segment_vision_highres_reid_only_with_refs_and_multi_faces(tmp_path, monkeypatch):
    from src.analyzers import face_tracker
    from src.analyzers.face_tracker import FaceBox, analyze_video_segment_vision

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"fake")

    reformat_sizes: list[tuple[int, int, str]] = []

    class _FakeFrame:
        width = 1920
        height = 1080

        def reformat(self, width=None, height=None, format="rgb24"):
            w = width or self.width
            h = height or self.height
            reformat_sizes.append((w, h, format))
            if format == "gray":
                arr = np.zeros((h, w), dtype=np.uint8)
            else:
                arr = np.full((h, w, 3), 120, dtype=np.uint8)
                arr[10 : min(h, 60), 10 : min(w, 60)] = [220, 160, 100]
            return SimpleNamespace(to_ndarray=lambda a=arr: a)

    monkeypatch.setattr(
        face_tracker,
        "iter_sampled_video_frames",
        lambda *a, **kw: [(0.0, _FakeFrame()), (0.5, _FakeFrame())],
    )
    monkeypatch.setattr(
        face_tracker,
        "annotate_faces_with_webcam_and_identity",
        lambda **kw: ([], []),
    )

    class _TwoFaceDetector:
        available = True

        def __init__(self, count: int):
            self.count = count

        def detect_rgb(self, rgb):
            if self.count == 1:
                return [FaceBox(0.1, 0.1, 0.3, 0.4, 0.95)]
            return [
                FaceBox(0.1, 0.1, 0.25, 0.35, 0.95),
                FaceBox(0.7, 0.1, 0.85, 0.35, 0.92),
            ]

    ref = [1.0] + [0.0] * 127
    emb = FaceEmbedder(use_onnx=False)

    # Single face with refs -> also decodes high-res 1280x720 for consistent Re-ID embeddings
    reformat_sizes.clear()
    analyze_video_segment_vision(
        video_path=dummy_video,
        start_time=0.0,
        end_time=1.0,
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        detector=_TwoFaceDetector(1),  # type: ignore[arg-type]
        reference_embeddings=[ref],
        embedder=emb,
    )
    assert any(w == 1280 and h == 720 for w, h, _ in reformat_sizes)

    # Multiple faces with refs -> decodes aspect-correct 1280x720 on stride=0 and reuses cache on stride=1
    reformat_sizes.clear()
    vis_multi = analyze_video_segment_vision(
        video_path=dummy_video,
        start_time=0.0,
        end_time=1.0,
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        detector=_TwoFaceDetector(2),  # type: ignore[arg-type]
        reference_embeddings=[ref],
        embedder=emb,
    )
    hi_calls = [(w, h) for w, h, fmt in reformat_sizes if w > 320 and fmt == "rgb24"]
    assert hi_calls == [(1280, 720)]
    assert all(f.embedding is not None for _, fl in vis_multi.sampled_faces for f in fl)
