"""Regression tests for Grupo 2 (Video Engine, Vision, Audio/VAD, Ingest, Whisper, LLM, Subtitles)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import av
import numpy as np
import pytest

from src.analyzers import audio_analyzer, face_embedder, face_tracker, layout_advisor, pcm_stream, scene_detector, signal_fusion, vad_detector, webcam_detector
from src.analyzers.face_embedder import FaceEmbedder, auto_enroll_primary_streamer, extract_face_thumbnail_b64
from src.analyzers.face_tracker import (
    CropKeyframe,
    FaceBox,
    VisionAnalysis,
    _nms_boxes,
    analyze_video_segment_vision,
    build_crop_track,
    write_sendcmd_script,
)
from src.analyzers.webcam_detector import (
    SceneCropDecision,
    WebcamOverlayBox,
    annotate_faces_with_webcam_and_identity,
    detect_static_webcam_boxes,
    resolve_scene_crops,
)
from src.core.config import PipelineSettings, discover_ffmpeg, get_paths
from src.core.database import get_session, init_db
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    FaceReference,
    Job,
    LayoutMode,
    NormalizedSignalPoint,
    PlatformType,
    SubtitlePreset,
    TrackingMode,
    TranscriptionData,
    TranscriptionWord,
)
from src.gui import frames as frames_mod
from src.gui.job_runner import EventBus, JobRunner
from src.ingestors import ytdlp_ingestor
from src.llm_engine.chunker import build_window_prompt_text
from src.llm_engine.gemini_client import GeminiScoringClient, list_gemini_models
from src.pipeline import AutoClipPipeline
from src.subtitles.ass_generator import _allocate_timings, _RawWordEvent, compile_ass_subtitles
from src.transcription.whisper_engine import WhisperTranscriptionEngine, _is_cuda_runtime_error, ensure_model
from src.video_engine import hw_accel, renderer as renderer_mod
from src.video_engine.renderer import (
    RenderCancelledError,
    SceneRenderSegment,
    VideoRenderEngine,
    _apply_render_override,
    _has_subtitle_filter_error,
    _probe_media_stream_and_duration,
    clear_media_probe_cache,
)


def test_g2_ffmpeg_hide_banner_and_subtitle_error_regex_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = VideoRenderEngine._build_ffmpeg_cmd(
        ffmpeg_cmd="ffmpeg",
        input_args=["-i", "in.mp4"],
        full_filtergraph="[0:v]null[vout]",
        has_audio=False,
        video_enc_args=["-c:v", "libx264"],
        output_file=tmp_path / "out.mp4",
    )
    assert cmd[0] == "ffmpeg"
    assert cmd[1] == "-hide_banner"

    banner_stderr = (
        "ffmpeg version 7.0 Copyright (c) 2000-2024\n"
        "configuration: --enable-gpl --enable-libass --enable-fontconfig\n"
        "[h264_nvenc @ 000] Driver does not support the required nvenc API version\n"
    )
    assert _has_subtitle_filter_error(banner_stderr) is False
    assert _has_subtitle_filter_error("[ass@0x123] Unable to parse file") is True
    assert _has_subtitle_filter_error("Error initializing filter 'ass' with args") is True
    assert _has_subtitle_filter_error("No such filter: 'ass'") is True
    assert _has_subtitle_filter_error("Fontconfig error: Cannot load default config file") is True
    assert _has_subtitle_filter_error("libass: init failed") is True

    # If HW fails on subtitle error AND no-sub HW also fails -> libx264 fallback skips subtitles too;
    # If HW fails on generic error and libx264 fails on subtitle error -> libx264 retries without subtitles.
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(renderer_mod, "resolve_encoder_args", lambda **kw: ("h264_nvenc", ["-c:v", "h264_nvenc"]))

    seen_calls: list[tuple[str, str]] = []

    def _fake_exec(cmd, work_dir, total_duration, clip_id, tmp_out):
        fg = cmd[cmd.index("-filter_complex") + 1]
        enc = cmd[cmd.index("-c:v") + 1]
        seen_calls.append((enc, "ass=" if "ass=" in fg else "null"))
        if enc == "h264_nvenc":
            return subprocess.CompletedProcess(cmd, 1, "", "NVENC generic error\n--enable-libass")
        if "ass=" in fg:
            return subprocess.CompletedProcess(cmd, 1, "", "[ass@0x1] Failed to initialize ass")
        tmp_out.write_bytes(b"ok_mp4")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    engine = VideoRenderEngine(enable_face_tracking=False, encoder="auto")
    monkeypatch.setattr(engine, "_exec_ffmpeg", _fake_exec)
    res = engine.render_clip(
        src_mp4,
        ClipCandidate(clip_id="c_sub_fb", start_time=0.0, end_time=10.0),
        [TranscriptionWord(word="Oi", start=1.0, end=1.5)],
        CreatorPreset(creator_id="p", name="P"),
        tmp_path / "out_fb.mp4",
    )
    assert res.is_valid is True
    assert res.metrics["encoder_used"] == "libx264"
    assert res.metrics["hw_fallback"] is True
    assert res.metrics["subtitles_burned"] is False
    assert seen_calls == [
        ("h264_nvenc", "ass="),
        ("libx264", "ass="),
        ("libx264", "null"),
    ]


def test_g2_obrien_fontsdir_filtergraph_escaping(isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    obrien_fonts = tmp_path / "Users" / "O'Brien" / "fonts"
    obrien_fonts.mkdir(parents=True, exist_ok=True)
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")

    paths_obj = get_paths()
    patched_paths = SimpleNamespace(**{**paths_obj.__dict__, "fonts_dir": obrien_fonts})
    monkeypatch.setattr(renderer_mod, "get_paths", lambda: patched_paths)
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 5.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(renderer_mod, "resolve_encoder_args", lambda **kw: ("libx264", ["-c:v", "libx264"]))

    captured_fg: list[str] = []

    def _fake_exec(cmd, work_dir, total_duration, clip_id, tmp_out):
        captured_fg.append(cmd[cmd.index("-filter_complex") + 1])
        tmp_out.write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    engine = VideoRenderEngine(enable_face_tracking=False)
    monkeypatch.setattr(engine, "_exec_ffmpeg", _fake_exec)
    res = engine.render_clip(
        src_mp4,
        ClipCandidate(clip_id="obrien_1", start_time=0.0, end_time=5.0),
        [TranscriptionWord(word="Hello", start=0.5, end=1.0)],
        CreatorPreset(creator_id="p", name="P"),
        tmp_path / "out.mp4",
    )
    assert res.is_valid is True
    assert "O'\\\\\\''Brien" in captured_fg[0]
    assert "fontsdir='" in captured_fg[0]


def test_g2_displaymatrix_90_rotation_and_attached_pic_probe_and_pyav_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    raw_mp4 = tmp_path / "raw_160x90.mp4"
    rot_mp4 = tmp_path / "rot90.mp4"
    # White top-left block [0..40, 0..40] in encoded 160x90 frame
    subprocess.run(
        [
            ffmpeg_bin, "-hide_banner", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:d=0.4,drawbox=x=0:y=0:w=40:h=40:c=white:t=fill",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(raw_mp4),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-y", "-display_rotation", "90", "-i", str(raw_mp4), "-c", "copy", str(rot_mp4)],
        check=True,
        capture_output=True,
    )

    clear_media_probe_cache()
    w, h, _has_audio, dur = _probe_media_stream_and_duration(rot_mp4, ffprobe_path=ffprobe_bin, ffmpeg_path=ffmpeg_bin)
    assert (w, h) == (90, 160)
    assert dur > 0.2

    # Force PyAV fallback path (bypass ffprobe) and verify rotation swap + attached_pic skipping
    clear_media_probe_cache()
    with monkeypatch.context() as mp:
        mp.setattr(
            renderer_mod.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="ffprobe disabled"),
        )
        w_av, h_av, _, _ = _probe_media_stream_and_duration(rot_mp4, ffprobe_path="missing_ffprobe")
        assert (w_av, h_av) == (90, 160)

    # ffprobe skips attached_pic cover stream even if first
    clear_media_probe_cache()
    fake_json = json.dumps({
        "streams": [
            {"codec_type": "video", "width": 500, "height": 500, "disposition": {"attached_pic": 1}},
            {"codec_type": "video", "width": 1920, "height": 1080, "disposition": {"attached_pic": 0}, "side_data_list": [{"rotation": -90}]},
        ],
        "format": {"duration": "12.0"},
    })
    with monkeypatch.context() as mp:
        mp.setattr(
            renderer_mod.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=fake_json, stderr=""),
        )
        assert _probe_media_stream_and_duration(raw_mp4) == (1080, 1920, False, 12.0)

    # iter_sampled_video_frames rotates pixels identically to FFmpeg auto-rotate (90 CCW)
    out_ff = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-y", "-i", str(rot_mp4), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    arr_ff = np.frombuffer(out_ff, dtype=np.uint8).reshape(160, 90)
    sampled = list(scene_detector.iter_sampled_video_frames(rot_mp4, start_time=0.0, end_time=0.4, sample_fps=2.0))
    assert sampled
    frame_0 = sampled[0][1]
    assert (frame_0.width, frame_0.height) == (90, 160)
    arr_av = frame_0.reformat(format="gray").to_ndarray()
    assert float(np.abs(arr_av.astype(np.int16) - arr_ff.astype(np.int16)).mean()) < 4.0


def test_g2_pyav_nonzero_start_time_pts_and_attached_pic_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "offset.ts"
    dummy.write_bytes(b"ts")

    seek_calls: list[int] = []
    att_flag = av.stream.Disposition.attached_pic
    cover_stream = SimpleNamespace(type="video", disposition=att_flag, thread_type=None, time_base=0.001, start_time=0)
    main_stream = SimpleNamespace(type="video", disposition=0, thread_type=None, time_base=0.001, start_time=100000, metadata={})

    f_before = SimpleNamespace(time=100.5, pts=100500, rotation=0)
    f_inside_1 = SimpleNamespace(time=105.0, pts=105000, rotation=0)
    f_inside_2 = SimpleNamespace(time=106.0, pts=106000, rotation=0)
    f_after = SimpleNamespace(time=108.0, pts=108000, rotation=0)

    class _FakeContainer:
        start_time = int(100.0 * av.time_base)
        streams = [cover_stream, main_stream]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def seek(self, offset, **_kw):
            seek_calls.append(offset)

        def decode(self, stream):
            assert stream is main_stream
            return iter([f_before, f_inside_1, f_inside_2, f_after])

    monkeypatch.setattr(scene_detector.av, "open", lambda *_a, **_kw: _FakeContainer())
    frames = list(scene_detector.iter_sampled_video_frames(dummy, start_time=5.0, end_time=6.5, sample_fps=2.0))
    assert seek_calls == [int((100.0 + 5.0) * av.time_base)]
    assert [round(t, 2) for t, _ in frames] == [5.0, 6.0]


def test_g2_stage2_propagates_custom_ffmpeg_path(isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_ff = str(tmp_path / "custom" / "ffmpeg.exe")
    seen_ff_paths: list[Any] = []

    def _fake_discover(configured_path=None):
        seen_ff_paths.append(configured_path)
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(pcm_stream, "discover_ffmpeg", _fake_discover)

    init_db()
    with get_session() as session:
        job = Job(id="job_ff_prop", source_url=str(tmp_path / "v.mp4"), platform=PlatformType.LOCAL)
        session.add(job)
        session.commit()

        audio_f = tmp_path / "audio.m4a"
        audio_f.write_bytes(b"m4a")
        settings = PipelineSettings(ffmpeg_path=custom_ff)
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            settings=settings,
        )
        with pytest.raises(RuntimeError, match="stop-after-capture"):
            pipe._stage_analyze_signals(audio_f)

    assert seen_ff_paths == [custom_ff]


def test_g2_signal_fusion_zero_duration_nondict_heatmap_and_vad_merge() -> None:
    sig = signal_fusion.fuse_multimodal_signals(
        audio_rms=[-20.0, -15.0, -10.0, -12.0],
        vad_intervals=[(0.5, 1.5), (1.0, 2.5)],
        heatmap=[None, "bad", {"timestamp": 1.0, "intensity": 0.8}],  # type: ignore[list-item]
        duration=0.0,
        video_id="zero_dur",
    )
    assert len(sig.signals) == 4
    assert sig.duration_seconds == 4.0
    # Merged VAD [0.5, 2.5]: bin 0 -> 0.5, bin 1 -> 1.0, bin 2 -> 0.5, bin 3 -> 0.0
    assert [s.vad_probability for s in sig.signals] == [0.5, 1.0, 0.5, 0.0]


def test_g2_chunker_breaks_long_silence_and_sorts_words() -> None:
    words = [
        TranscriptionWord(word="tarde", start=12.0, end=12.5, probability=0.95),
        TranscriptionWord(word="cedo", start=1.0, end=1.5, probability=0.95),
        TranscriptionWord(word="perto", start=2.5, end=3.0, probability=0.95),
    ]
    signals = [
        NormalizedSignalPoint(timestamp=2.0, audio_rms_db=-12.0, vad_probability=1.0, heatmap_intensity=0.2, composite_hype_score=0.40),
        NormalizedSignalPoint(timestamp=7.0, audio_rms_db=-5.0, vad_probability=1.0, heatmap_intensity=0.9, composite_hype_score=0.99),
        NormalizedSignalPoint(timestamp=12.0, audio_rms_db=-18.0, vad_probability=1.0, heatmap_intensity=0.3, composite_hype_score=0.30),
    ]
    out = build_window_prompt_text(words, signals, window_start=0.0, window_end=20.0)
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("[0001.0s -> 0003.0s]")
    assert "cedo perto" in lines[0]
    # Silence peak at t=7.0s (Hype 99) must NOT leak into either chunk
    assert "Hype: 99/100" not in out
    assert lines[1].startswith("[0012.0s -> 0012.5s]")
    assert "tarde" in lines[1]


def test_g2_ass_simultaneous_burst_overflow_and_karaoke_fill_and_colors(tmp_path: Path) -> None:
    # Burst of 4 words at t=1.00s when next word is at 1.01s -> no subsequent word silently dropped
    raw = [
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 0, 100, 110, False, 0),
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 1, 100, 110, False, 0),
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 2, 100, 110, False, 0),
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 3, 100, 110, False, 0),
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 4, 101, 120, False, 0),
        _RawWordEvent(["A", "B", "C", "D", "E", "F"], 5, 102, 150, True, 0),
    ]
    timed = _allocate_timings(raw, offset_cs=0, seg_end_cs=500, preset=SubtitlePreset())
    assert len(timed) == 6
    for prev_t, cur_t in zip(timed, timed[1:]):
        assert prev_t.s_cs < prev_t.e_cs <= cur_t.s_cs

    # Color sanitization + karaoke_fill {\2a&HFF&}{\1c...&} + cold open clamping
    ass_out = tmp_path / "kf_safe.ass"
    preset = SubtitlePreset.model_construct(
        font_name="Arial",
        font_size=72,
        primary_color="&H00FFFFFF",
        highlight_color="&H001122FF&",
        outline_color="BAD_INJECTION,\\N",
        back_color="&H80000000",
        outline_width=4,
        shadow_depth=2,
        alignment=2,
        margin_l=40,
        margin_r=40,
        margin_v=320,
        uppercase=True,
        words_per_line=3,
        max_chars_per_line=22,
        reveal_mode="karaoke_fill",
        pause_split_sec=0.4,
        split_on_punctuation=True,
        linger_sec=0.2,
        active_word_pop=False,
        border_style=1,
    )
    clip = ClipCandidate(
        clip_id="c_ass",
        start_time=5.0,
        end_time=10.0,
        cold_open_start=1.0,
        cold_open_end=4.0,
        virality_score=90.0,
    )
    words = [
        TranscriptionWord(word="Hook", start=1.2, end=1.6),
        TranscriptionWord(word="Late", start=3.5, end=3.9),
        TranscriptionWord(word="Main", start=5.5, end=6.0),
    ]
    compile_ass_subtitles(words, clip, preset, ass_out, cold_open_offset=1.0, subtitle_cold_open=True)
    text = ass_out.read_text(encoding="utf-8")
    assert "BAD_INJECTION" not in text
    assert "&H00000000" in text
    dialogues = [ln for ln in text.splitlines() if ln.startswith("Dialogue:")]
    assert any(r"{\2a&HFF&}{\1c&H1122FF&}" in ln for ln in dialogues)
    # "Late" at 3.5..3.9s was outside clamped cold_open_end = min(4.0, 1.0 + 1.0) = 2.0s
    assert all("LATE" not in ln for ln in dialogues)


def test_g2_dual_cam_split_streamer2_only_does_not_overwrite_cam1() -> None:
    preset = CreatorPreset(
        creator_id="dual_only2",
        name="Dual",
        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
        camera_crop=CropBox(x=20, y=20, width=320, height=240),
        camera_2_crop=CropBox(x=1500, y=20, width=320, height=240),
        gameplay_crop=CropBox(x=400, y=100, width=1000, height=800),
        auto_relocate_webcam=True,
    )
    cam2_face = FaceBox(x1=0.82, y1=0.06, x2=0.90, y2=0.18, score=0.95, is_webcam_box=True)
    cam2_wb = WebcamOverlayBox(x1=0.78, y1=0.02, x2=0.95, y2=0.24, confidence=0.95, corner="top_right")
    decision = resolve_scene_crops(
        faces_per_frame=[[cam2_face], [cam2_face], [cam2_face]],
        webcam_boxes=[cam2_wb],
        source_width=1920,
        source_height=1080,
        preset=preset,
    )
    assert decision.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert decision.camera_crop == preset.camera_crop
    assert decision.camera_2_crop == preset.camera_2_crop
    assert decision.webcam_relocated is False


def test_g2_infer_trimmed_segment_offset_first_minute(isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seg_path = tmp_path / "first_min_raw.mp4"
    seg_path.write_bytes(b"mp4")
    clip = Clip(
        id="job1_c1",
        job_id="job1",
        start_time=10.0,
        end_time=50.0,
        virality_score=85.0,
        raw_segment_path=str(seg_path),
        raw_offset=0.0,
    )
    monkeypatch.setattr(frames_mod, "_probe_media_duration_seconds", lambda _p: 44.0)
    assert frames_mod._infer_trimmed_segment_offset(seg_path, clip) == 8.0

    monkeypatch.setattr(frames_mod, "_probe_media_duration_seconds", lambda _p: 60.0)
    assert frames_mod._infer_trimmed_segment_offset(seg_path, clip) == 0.0


def test_g2_remaining_hardening_invariants(isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. hw_accel: _PROBE_LOCK + build_video_encoder_args in probe
    hw_accel.clear_encoder_cache()
    monkeypatch.setattr(hw_accel, "discover_ffmpeg", lambda _p=None: ("fake-ffmpeg", None))
    probe_cmds: list[list[str]] = []

    def _slow_run(cmd, **_kw):
        probe_cmds.append(cmd)
        time.sleep(0.02)
        return SimpleNamespace(returncode=0 if "h264_nvenc" in cmd else 1)

    monkeypatch.setattr(hw_accel.subprocess, "run", _slow_run)
    t1 = threading.Thread(target=hw_accel.discover_hw_encoders)
    t2 = threading.Thread(target=hw_accel.discover_hw_encoders)
    t1.start(); t2.start(); t1.join(); t2.join()
    assert len(probe_cmds) == len(hw_accel.HW_ENCODERS)
    assert any("-rc" in c for c in probe_cmds)
    hw_accel.clear_encoder_cache()

    # 2. _apply_render_override clears gameplay_crop and unlocks STATIC -> LOCK_PRIMARY / FOLLOW_SPEAKER
    base_split = CreatorPreset(
        creator_id="sp",
        name="SP",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=100, y=100, width=300, height=200),
        gameplay_crop=CropBox(x=500, y=0, width=900, height=1080),
        tracking_mode=TrackingMode.STATIC,
        auto_face_tracking=False,
        face_references=[FaceReference(label="Main", embedding=[1.0, 0.0, 0.0])],
    )
    eff_lock = _apply_render_override(base_split, ClipRenderOverride(layout_mode=LayoutMode.FACE_TRACKING_9_16))
    assert eff_lock.gameplay_crop is None
    assert eff_lock.camera_crop is None
    assert eff_lock.tracking_mode == TrackingMode.LOCK_PRIMARY

    base_no_ref = base_split.model_copy(update={"face_references": []})
    eff_follow = _apply_render_override(base_no_ref, ClipRenderOverride(layout_mode=LayoutMode.IRL_ADAPTIVE))
    assert eff_follow.tracking_mode == TrackingMode.FOLLOW_SPEAKER

    # 3. render_clip cancel_event before FFmpeg + metrics for single segment & resolved_preset
    src_mp4 = tmp_path / "src_cancel.mp4"
    src_mp4.write_bytes(b"mp4")
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    ev_cancel = threading.Event()
    ev_cancel.set()
    with pytest.raises(RenderCancelledError):
        VideoRenderEngine().render_clip(
            src_mp4,
            ClipCandidate(clip_id="c_can", start_time=0.0, end_time=5.0),
            [],
            CreatorPreset(creator_id="p", name="P"),
            tmp_path / "cancel_out.mp4",
            cancel_event=ev_cancel,
        )

    # 4. face_tracker: _nms_boxes degenerate box, smallest webcam clamp, negative time_offset overwrite, static RAM skip
    keep = _nms_boxes(np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.3, 0.3]], dtype=np.float32), np.array([0.9, 0.8], dtype=np.float32), 0.5)
    assert keep == [0, 1]

    wb_big = WebcamOverlayBox(x1=0.0, y1=0.0, x2=0.50, y2=0.50, confidence=0.95)
    wb_small = WebcamOverlayBox(x1=0.70, y1=0.70, x2=0.90, y2=0.90, confidence=0.95)
    kfs = build_crop_track(
        sampled_faces=[
            (0.0, [FaceBox(0.20, 0.20, 0.30, 0.35, 0.95)]),
            (1.0, [FaceBox(0.75, 0.75, 0.85, 0.88, 0.95)]),
        ],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=576,
        crop_height=384,
        webcam_boxes=[wb_big, wb_small],
    )
    assert len({(k.width, k.height) for k in kfs}) == 1
    assert kfs[1].width <= int(round(0.20 * 1920)) + 2
    assert kfs[1].height <= int(round(0.20 * 1080)) + 2

    cmd_path = tmp_path / "neg_off.cmd"
    write_sendcmd_script(
        [
            CropKeyframe(0.0, 100, 0, 200, 200, False),
            CropKeyframe(1.5, 420, 0, 200, 200, False),
            CropKeyframe(3.0, 620, 0, 200, 200, False),
        ],
        cmd_path,
        time_offset=-2.0,
    )
    lines_cmd = cmd_path.read_text(encoding="utf-8").splitlines()
    assert lines_cmd[0].startswith("0.000 [enter] crop@track x 420")

    # 5. face_embedder O(1) running sum + ONNX disable after 3 consecutive errors + C5 prefix preserved
    vec_a = (1.0, 0.0, 0.0, 0.0)
    vec_b = (0.0, 1.0, 0.0, 0.0)
    assert auto_enroll_primary_streamer([[FaceBox(0.1, 0.1, 0.2, 0.2, 0.9, embedding=vec_a)], [FaceBox(0.1, 0.1, 0.2, 0.2, 0.9, embedding=vec_a)], [FaceBox(0.5, 0.5, 0.6, 0.6, 0.9, embedding=vec_b)]])[:2] == [1.0, 0.0]

    bad_sess = SimpleNamespace(run=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("onnx crash")))
    emb = FaceEmbedder(use_onnx=False)
    emb._session = bad_sess
    crop = np.full((112, 112, 3), 100, dtype=np.uint8)
    for _ in range(3):
        emb.embed_crop(crop)
    assert emb._session is None
    assert extract_face_thumbnail_b64(np.zeros((100, 100, 3), dtype=np.uint8), FaceBox(0.1, 0.1, 0.5, 0.5, 0.9)).startswith("data:image/png;base64,")

    # 6. layout_advisor empty video streams
    class _EmptyStreamContainer:
        streams = SimpleNamespace(video=[])
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def decode(self, video=0): raise IndexError("no video")

    monkeypatch.setattr(layout_advisor.av, "open", lambda *_a, **_kw: _EmptyStreamContainer())
    sug = layout_advisor.suggest_layout_from_jpeg(b"fake")
    assert "layout_mode" in sug

    # 7. audio_analyzer & vad_detector positive checks
    with pytest.raises(ValueError):
        audio_analyzer.compute_audio_rms_db(np.zeros(10, dtype=np.int16), max_amplitude=0)
    with pytest.raises(ValueError):
        audio_analyzer.compute_audio_rms_curve(src_mp4, sample_rate_hz=0)
    with pytest.raises(ValueError):
        vad_detector.detect_speech_segments(src_mp4, sample_rate_hz=-1)

    # 8. ytdlp_ingestor: resolve_local_file_path, error classification, % escape, formats=None
    pct_file = tmp_path / "video%20name.mp4"
    pct_file.write_bytes(b"mp4")
    uri = f"file:///{str(tmp_path).replace(chr(92), '/')}/{quote('video%20name.mp4')}"
    assert ytdlp_ingestor.resolve_local_file_path(uri) == pct_file.resolve()
    assert ytdlp_ingestor.resolve_local_file_path("file://remote-host/share/vid.mp4") is None
    assert ytdlp_ingestor.resolve_local_file_path(r"\\remote-host\share\vid.mp4") is None

    err_v = ytdlp_ingestor._classify_ytdlp_error(RuntimeError("ERROR: [youtube] ejs403abc: Video unavailable"), "default", ytdlp_ingestor.IngestionError)
    assert isinstance(err_v, ytdlp_ingestor.VideoNotFoundError)

    # 9. frames SSRF block + stat cache key
    with pytest.raises(ValueError, match="privados|loopback|locais"):
        frames_mod._assert_public_http_url("http://127.0.0.1:8080/video.mp4")
    with pytest.raises(ValueError, match="privados|loopback|locais"):
        frames_mod._assert_public_http_url("http://192.168.1.50/video.mp4")

    # 10. whisper CPU float16 normalization & _is_cuda_runtime_error
    assert _is_cuda_runtime_error(RuntimeError("Requested float16 compute type not supported")) is True
    assert _is_cuda_runtime_error(RuntimeError("CUDA out of memory")) is True
    w_cpu = WhisperTranscriptionEngine(model_size="tiny", device="cpu", compute_type="float16")
    assert w_cpu.compute_type == "int8"

    # 11. gemini_client cold_open validation, per-item parse, 404 cache, 500/502/504 fallback, close
    g_client = GeminiScoringClient(api_key="AIzaDummyKeyForTest1234567890", model_name="gemini-4-hydrogen")
    parsed = g_client._parse_structured_response(json.dumps({
        "window_index": 0,
        "analyzed_duration_seconds": 60.0,
        "candidates": [
            {"clip_id": "ok", "start_time": 10.0, "end_time": 35.0, "virality_score": 88.0},
            {"clip_id": "bad", "start_time": 40.0, "end_time": 30.0, "virality_score": 90.0},
        ],
    }))
    assert [c.clip_id for c in parsed.candidates] == ["ok"]

    monkeypatch.setattr(
        g_client,
        "_call_gemini_structured",
        lambda *_a, **_kw: SimpleNamespace(
            candidates=[
                ClipCandidate(
                    clip_id="bad_co",
                    start_time=20.0,
                    end_time=45.0,
                    cold_open_start=5.0,
                    cold_open_end=7.0,
                    virality_score=90.0,
                )
            ]
        ),
    )
    cands = g_client._analyze_single_window(0, 0.0, 100.0, [TranscriptionWord(word="a", start=20.0, end=21.0)], [], CreatorPreset(creator_id="p", name="P"))
    assert len(cands) == 1
    assert cands[0].cold_open_start is None and cands[0].cold_open_end is None

    # 12. gemini_client 404 unavailable-model cache + 500/502/504 fallback + list_gemini_models close
    g2 = GeminiScoringClient(
        api_key="AIzaDummyKeyForTest1234567890",
        model_name="gemini-missing",
        fallback_models=("gemini-500", "gemini-ok"),
    )
    called_models: list[str] = []

    def _mock_call(_prompt, model_override=None, **_kw):
        m = model_override or g2.model_name
        called_models.append(m)
        if m == "gemini-missing":
            err = RuntimeError("404 NOT_FOUND")
            setattr(err, "code", 404)
            raise err
        if m == "gemini-500":
            err = RuntimeError("502 Bad Gateway")
            setattr(err, "code", 502)
            raise err
        return SimpleNamespace(
            candidates=[ClipCandidate(clip_id="ok_m", start_time=10.0, end_time=35.0, virality_score=90.0)]
        )

    monkeypatch.setattr(g2, "_call_gemini_structured", _mock_call)
    res_w0 = g2._analyze_single_window(0, 0.0, 100.0, [TranscriptionWord(word="a", start=10.0, end=11.0)], [], CreatorPreset(creator_id="p", name="P"))
    assert [c.clip_id for c in res_w0] == ["ok_m"]
    assert "gemini-missing" in g2._unavailable_models
    called_models.clear()
    g2._analyze_single_window(1, 0.0, 100.0, [TranscriptionWord(word="a", start=10.0, end=11.0)], [], CreatorPreset(creator_id="p", name="P"))
    assert "gemini-missing" not in called_models
    g2.close()
    g_client.close()

    # 13. renderer: static .cmd omitted allowing both_static merge + direct cold_open multisegment + metrics
    eng = VideoRenderEngine(enable_face_tracking=True)
    f_static = FaceBox(x1=0.20, y1=0.20, x2=0.35, y2=0.45, score=0.95)
    vis_merge = VisionAnalysis(
        scene_cuts=[2.0],
        keyframes=[],
        sampled_faces=[
            (0.0, [f_static]),
            (1.0, [f_static]),
            (2.2, [f_static]),
            (3.2, [f_static]),
        ],
    )
    merged_segs = eng._build_intervals_for_vis(
        vis=vis_merge,
        seg_duration=4.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=CreatorPreset(creator_id="p", name="P", layout_mode=LayoutMode.FACE_TRACKING_9_16, scene_adaptive_layout=True),
        work_dir=tmp_path / "w_merge",
        clip_id="merge_static",
        seg_prefix="sc",
    )
    assert len(merged_segs) == 1
    assert merged_segs[0].track_cmd_filename is None

    # Direct cold open multisegment filtergraph uses [0:v] & [1:v] without pre-concat
    s_co = SceneRenderSegment(start_rel=0.0, end_rel=1.5, decision=SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16), source_index=0, source_start_rel=0.0, source_end_rel=1.5)
    s_m1 = SceneRenderSegment(start_rel=1.5, end_rel=4.0, decision=SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16), source_index=1, source_start_rel=0.0, source_end_rel=2.5)
    s_m2 = SceneRenderSegment(start_rel=4.0, end_rel=6.0, decision=SceneCropDecision(layout_mode=LayoutMode.IRL_LETTERBOX_BLUR), source_index=1, source_start_rel=2.5, source_end_rel=4.5)
    fg_direct, _a = eng.build_multisegment_filtergraph(
        [s_co, s_m1, s_m2],
        CreatorPreset(creator_id="p", name="P"),
        1920,
        1080,
        has_audio=True,
        source_pads={0: ("[v0_co]", "[a0_co]"), 1: ("[v1_main]", "[a1_main]")},
    )
    assert "[v1_main]split=2" in fg_direct
    assert "[v0_co]split=" not in fg_direct
    assert "concat=n=3:v=1:a=1[outv][cata_ms]" in fg_direct


def test_g2_auto_enroll_spatially_distinct_and_multihour_cold_open_guard(
    isolate_autoclip_env,
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock, patch
    from src.core.models import JobStatus

    # (a) 1 moving face across distinct spatial positions triggers auto-enroll embedding
    frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(4)]
    faces_moving = [
        [FaceBox(x1=0.05, y1=0.2, x2=0.15, y2=0.5, score=0.95)],
        [FaceBox(x1=0.05, y1=0.2, x2=0.15, y2=0.5, score=0.95)],
        [FaceBox(x1=0.75, y1=0.2, x2=0.85, y2=0.5, score=0.95)],
        [FaceBox(x1=0.75, y1=0.2, x2=0.85, y2=0.5, score=0.95)],
    ]
    emb_calls = {"n": 0}

    class _FakeEmbedder:
        def embed_face(self, _frame, _face):
            emb_calls["n"] += 1
            return (1.0, 0.0, 0.0, 0.0)

    _wb, eff_refs = annotate_faces_with_webcam_and_identity(
        frames,
        faces_moving,
        reference_embeddings=None,
        embedder=_FakeEmbedder(),
        embed_stride=1,
    )
    assert emb_calls["n"] == 4
    assert len(eff_refs) == 1

    # (b) Multi-hour distant cold open does not expand download bounds in _segment_bounds
    init_db()
    with get_session() as session:
        job = Job(id="j_g2_co_guard", source_url="https://youtu.be/abc", status=JobStatus.LLM_SCORING)
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        cand = ClipCandidate(
            clip_id="c_far_co",
            start_time=7200.0,
            end_time=7240.0,
            cold_open_start=10.0,
            cold_open_end=13.0,
        )
        trans = TranscriptionData(language="pt", duration_seconds=7300.0, words=[])
        dl_calls = []

        def _fake_dl(url, start_time, end_time, output_path, precise_cuts=True):
            dl_calls.append((start_time, end_time))
            Path(output_path).write_bytes(b"v" * 2048)
            return Path(output_path)

        fake_res = MagicMock(is_valid=True, file_size_bytes=2048, metrics={"encoder_used": "libx264"})
        with patch("src.pipeline.YtDlpIngestor") as ing_cls, patch("src.pipeline.VideoRenderEngine") as ren_cls:
            ing_cls.return_value.download_video_segment.side_effect = _fake_dl
            ren_cls.return_value.render_clip.return_value = fake_res
            pipe._stage_download_and_render([cand], trans)

        assert dl_calls == [(7198.0, 7242.0)]
