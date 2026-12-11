"""Regression tests for AutoClip Technical Audit Group 3 (Video Engine, ASS, Vision, Ingestion, LLM)."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from src.analyzers import face_tracker, scene_detector
from src.analyzers.face_embedder import FaceEmbedder, _resize_rgb_bilinear
from src.analyzers.face_tracker import (
    CropKeyframe,
    FaceBox,
    VisionAnalysis,
    analyze_video_segment_vision,
    build_crop_track,
)
from src.analyzers.webcam_detector import (
    WebcamOverlayBox,
    annotate_faces_with_webcam_and_identity,
    resolve_scene_crops,
)
from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    CropBox,
    IrlFocusMode,
    LayoutMode,
    NoFaceBehavior,
    NormalizedSignalPoint,
    SubtitlePreset,
    TrackingMode,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.ingestors import ytdlp_ingestor
from src.llm_engine.chunker import merge_overlapping_clips
from src.llm_engine.gemini_client import GeminiScoringClient
from src.subtitles.ass_generator import (
    _RawWordEvent,
    _TimedEvent,
    _build_segment_dialogue_lines,
    _format_karaoke_fill_lines,
    _format_karaoke_text,
    _sanitize_ass_color,
    compile_ass_subtitles,
)
from src.transcription import whisper_engine
from src.video_engine import hw_accel
from src.video_engine import renderer as renderer_mod
from src.video_engine.renderer import (
    RenderCancelledError,
    VideoRenderEngine,
    _has_subtitle_filter_error,
    _probe_media_stream_and_duration,
    build_corrected_split_filtergraph,
    build_dual_cam_split_filtergraph,
    clear_media_probe_cache,
)


# ---------------------------------------------------------------------------
# A. Video Engine & HW Accel (Items 1-8)
# ---------------------------------------------------------------------------


def test_g3_subtitle_filter_error_regex_ffmpeg_6_7_8() -> None:
    # Real FFmpeg 6/7/8 error outputs must match
    assert _has_subtitle_filter_error("[Parsed_ass_0 @ 0x7f8b1c004a00] Unable to parse option value") is True
    assert _has_subtitle_filter_error("[Parsed_ass_0 @ 0x1234] Error initializing filter") is True
    assert _has_subtitle_filter_error("[Parsed_subtitles_1 @ 0xabc] Failed to configure input pad") is True
    assert _has_subtitle_filter_error("[Parsed_ass_0 @ 0x1] Could not open file subs.ass") is True
    assert _has_subtitle_filter_error("ass_read_file(subs.ass): No such file or directory") is True
    assert _has_subtitle_filter_error("Could not create a libass track.") is True

    # Normal libass informational banners and --enable-libass must NOT match
    normal_banner = (
        "configuration: --enable-gpl --enable-libass --enable-fontconfig\n"
        "[Parsed_ass_0 @ 0x55a1b2c3] libass API version: 0x1701000\n"
        "[Parsed_ass_0 @ 0x55a1b2c3] libass source: commit: v0.17.1\n"
        "[Parsed_ass_0 @ 0x55a1b2c3] Shaper: FriBidi 1.0.13 (SIMPLE) HarfBuzz-ng 8.3.0 (COMPLEX)\n"
        "[Parsed_ass_0 @ 0x55a1b2c3] Using font provider fontconfig\n"
    )
    assert _has_subtitle_filter_error(normal_banner) is False


def test_g3_render_clip_cancels_immediately_after_ffmpeg_and_skips_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(renderer_mod, "resolve_encoder_args", lambda **kw: ("h264_nvenc", ["-c:v", "h264_nvenc"]))

    cancel_ev = threading.Event()
    calls: list[list[str]] = []

    def _fake_exec(cmd, work_dir, total_duration, clip_id, tmp_out):
        calls.append(list(cmd))
        cancel_ev.set()
        return subprocess.CompletedProcess(cmd, 1, "", "[Parsed_ass_0 @ 0x1] Unable to parse")

    engine = VideoRenderEngine(encoder="h264_nvenc", enable_face_tracking=False)
    monkeypatch.setattr(engine, "_exec_ffmpeg", _fake_exec)

    with caplog.at_level(logging.WARNING, logger="src.video_engine.renderer"):
        with pytest.raises(RenderCancelledError):
            engine.render_clip(
                src_mp4,
                ClipCandidate(clip_id="c_can_1", start_time=0.0, end_time=5.0),
                [TranscriptionWord(word="oi", start=0.1, end=0.5)],
                CreatorPreset(creator_id="p", name="P", enable_cold_open=False),
                tmp_path / "out1.mp4",
                cancel_event=cancel_ev,
            )
    assert len(calls) == 1
    assert not any("falhou" in rec.message for rec in caplog.records)

    # Also test cancellation right after libx264 fallback execution
    cancel_ev2 = threading.Event()
    calls2: list[list[str]] = []

    def _fake_exec_2(cmd, work_dir, total_duration, clip_id, tmp_out):
        calls2.append(list(cmd))
        if len(calls2) == 2:
            cancel_ev2.set()
        return subprocess.CompletedProcess(cmd, 1, "", "NVENC generic error")

    caplog.clear()
    monkeypatch.setattr(engine, "_exec_ffmpeg", _fake_exec_2)
    with caplog.at_level(logging.WARNING, logger="src.video_engine.renderer"):
        with pytest.raises(RenderCancelledError):
            engine.render_clip(
                src_mp4,
                ClipCandidate(clip_id="c_can_2", start_time=0.0, end_time=5.0),
                [],
                CreatorPreset(creator_id="p", name="P", enable_cold_open=False),
                tmp_path / "out2.mp4",
                cancel_event=cancel_ev2,
            )
    assert len(calls2) == 2
    assert any("libx264" in rec.message for rec in caplog.records)
    assert not any("no fallback libx264" in rec.message for rec in caplog.records)


def test_g3_compute_tracking_plan_unifies_keyframe_dimensions_cold_open_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    call_idx = {"n": 0}

    def _fake_analyze(**kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # Cold open detects larger 640x480 box
            return VisionAnalysis(
                scene_cuts=[],
                keyframes=[
                    CropKeyframe(0.0, 1400, 500, 640, 480, False),
                    CropKeyframe(0.5, 1420, 510, 640, 480, False),
                ],
                faces_detected_count=2,
            )
        # Main clip detects smaller 320x240 box
        return VisionAnalysis(
            scene_cuts=[],
            keyframes=[
                CropKeyframe(0.0, 1500, 620, 320, 240, False),
                CropKeyframe(1.0, 1540, 620, 320, 240, False),
            ],
            faces_detected_count=2,
        )

    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", _fake_analyze)

    engine = VideoRenderEngine(enable_face_tracking=True)
    preset = CreatorPreset(
        creator_id="split_box",
        name="Split Box",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1300, y=450, width=600, height=500),
        auto_face_tracking=True,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    clip = ClipCandidate(clip_id="c_unify", start_time=10.0, end_time=15.0)
    cmd_name, init_crop, _, _, _ = engine._compute_tracking_plan(
        src_abs=src_mp4,
        clip=clip,
        preset=preset,
        source_w=1920,
        source_h=1080,
        work_dir=tmp_path,
        use_cold_open=True,
        co_start=2.0,
        co_end=3.5,
        cold_open_dur=1.5,
    )
    assert cmd_name == "c_unify_track.cmd"
    assert init_crop is not None
    # Unified width/height matches the smaller box (320, 240) and initial x/y was recentered from 640x480
    assert init_crop[2:] == (320, 240)
    assert init_crop[0] >= 1300 and init_crop[0] + init_crop[2] <= 1900
    assert init_crop[1] >= 450 and init_crop[1] + init_crop[3] <= 950


def test_g3_proportional_default_crops_720p_1440p_4k() -> None:
    # 720p split default
    fg_720 = build_corrected_split_filtergraph(source_width=1280, source_height=720)
    assert "crop=w=320:h=320:x=960:y=400" in fg_720
    # 4K split default
    fg_4k = build_corrected_split_filtergraph(source_width=3840, source_height=2160)
    assert "crop=w=960:h=960:x=2880:y=1200" in fg_4k

    # 1440p dual-cam default (x=40*4/3=53.3->52, y=120*4/3=160; cam2 x=1190*4/3=1586)
    fg_dual_1440 = build_dual_cam_split_filtergraph(source_width=2560, source_height=1440)
    assert "x=52:y=160" in fg_dual_1440
    assert "x=1586:y=160" in fg_dual_1440
    # 4K dual-cam default
    fg_dual_4k = build_dual_cam_split_filtergraph(source_width=3840, source_height=2160)
    assert "x=80:y=240" in fg_dual_4k


def test_g3_resolve_adaptive_fallback_layout_irl_rules() -> None:
    p_env = CreatorPreset(
        creator_id="irl_env",
        name="IRL Env",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        irl_focus_mode=IrlFocusMode.ENVIRONMENT_WIDE,
        no_face_behavior=NoFaceBehavior.HOLD_LAST,
    )
    VideoRenderEngine._resolve_adaptive_fallback_layout(p_env)
    assert p_env.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR

    p_lb = CreatorPreset(
        creator_id="irl_lb",
        name="IRL LB",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        irl_focus_mode=IrlFocusMode.AUTO,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
    )
    VideoRenderEngine._resolve_adaptive_fallback_layout(p_lb)
    assert p_lb.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR

    p_obj = CreatorPreset(
        creator_id="irl_obj",
        name="IRL Obj",
        layout_mode=LayoutMode.IRL_ADAPTIVE,
        irl_focus_mode=IrlFocusMode.OBJECT_MOTION,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
    )
    VideoRenderEngine._resolve_adaptive_fallback_layout(p_obj)
    assert p_obj.layout_mode == LayoutMode.FACE_TRACKING_9_16


def test_g3_no_static_sendcmd_or_false_face_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")

    # 1. Zero faces and identical (x, y) keyframes -> no _track.cmd, face_tracking=False
    monkeypatch.setattr(
        renderer_mod,
        "analyze_video_segment_vision",
        lambda **kwargs: VisionAnalysis(
            scene_cuts=[],
            keyframes=[
                CropKeyframe(0.0, 656, 0, 608, 1080, False),
                CropKeyframe(1.0, 656, 0, 608, 1080, False),
            ],
            faces_detected_count=0,
            sampled_faces=[(0.0, []), (1.0, [])],
        ),
    )
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(renderer_mod, "resolve_encoder_args", lambda **kw: ("libx264", ["-c:v", "libx264"]))

    engine = VideoRenderEngine(encoder="libx264", enable_face_tracking=True)

    def _ok_exec(cmd, work_dir, total_duration, clip_id, tmp_out):
        tmp_out.write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(engine, "_exec_ffmpeg", _ok_exec)
    work1 = tmp_path / "w1"
    res1 = engine.render_clip(
        src_mp4,
        ClipCandidate(clip_id="c_static_kf", start_time=0.0, end_time=3.0),
        [],
        CreatorPreset(
            creator_id="p",
            name="P",
            layout_mode=LayoutMode.FACE_TRACKING_9_16,
            auto_face_tracking=True,
            auto_relocate_webcam=False,
            scene_adaptive_layout=False,
            enable_cold_open=False,
        ),
        tmp_path / "out_static.mp4",
        temp_dir=work1,
        cleanup_temp=False,
    )
    assert res1.metrics["face_tracking"] is False
    assert list(work1.glob("*_track.cmd")) == []

    # 2. Moving keyframes but use_scene_planner=True -> top-level _track.cmd is skipped
    monkeypatch.setattr(
        renderer_mod,
        "analyze_video_segment_vision",
        lambda **kwargs: VisionAnalysis(
            scene_cuts=[],
            keyframes=[
                CropKeyframe(0.0, 100, 0, 608, 1080, False),
                CropKeyframe(1.0, 500, 0, 608, 1080, False),
            ],
            faces_detected_count=2,
            sampled_faces=[
                (0.0, [FaceBox(0.15, 0.2, 0.25, 0.4, 0.95)]),
                (1.0, [FaceBox(0.45, 0.2, 0.55, 0.4, 0.95)]),
            ],
        ),
    )
    work2 = tmp_path / "w2"
    work2.mkdir()
    cmd_name, _, _, _, _ = engine._compute_tracking_plan(
        src_abs=src_mp4,
        clip=ClipCandidate(clip_id="c_planner", start_time=0.0, end_time=3.0),
        preset=CreatorPreset(
            creator_id="p2",
            name="P2",
            layout_mode=LayoutMode.AUTO_ADAPTIVE,
            auto_face_tracking=True,
            scene_adaptive_layout=True,
        ),
        source_w=1920,
        source_h=1080,
        work_dir=work2,
        use_cold_open=False,
        co_start=None,
        co_end=None,
        cold_open_dur=0.0,
    )
    assert cmd_name is None
    assert list(work2.glob("*_track.cmd")) == []


def test_g3_probe_skips_discover_and_falls_back_to_vstream_duration_and_uses_0V(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_media_probe_cache()
    vid = tmp_path / "na_dur.mp4"
    vid.write_bytes(b"mp4")

    monkeypatch.setattr(
        renderer_mod,
        "discover_ffmpeg",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("discover_ffmpeg must not be called")),
    )
    payload = {
        "format": {"duration": "N/A"},
        "streams": [
            {"codec_type": "video", "width": 1280, "height": 720, "disposition": {"attached_pic": 1}, "duration": "1.0"},
            {"codec_type": "video", "width": 1920, "height": 1080, "duration": "42.5"},
            {"codec_type": "audio"},
        ],
    }
    monkeypatch.setattr(
        renderer_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=""),
    )
    w, h, has_audio, dur = _probe_media_stream_and_duration(vid, ffprobe_path="custom-ffprobe")
    assert (w, h, has_audio, dur) == (1920, 1080, True, 42.5)

    fg = build_corrected_split_filtergraph(1920, 1080)
    assert "[0:V]" in fg and "[0:v]" not in fg


def test_g3_hw_accel_partial_gpu_cache_and_ttl_on_total_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    hw_accel.clear_encoder_cache()
    monkeypatch.setattr(hw_accel, "discover_ffmpeg", lambda _p=None: ("/bin/ffmpeg", None))
    now = {"t": 500.0}
    monkeypatch.setattr(hw_accel.time, "monotonic", lambda: now["t"])

    # Case 1: NVENC succeeds while QSV times out -> cached permanently despite timeout
    probe_calls = {"n": 0}

    def _probe_partial(ffmpeg_bin: str, encoder: str) -> bool:
        probe_calls["n"] += 1
        if encoder == "h264_nvenc":
            return True
        if encoder == "h264_qsv":
            hw_accel._PROBE_STATE.timed_out = True
        return False

    monkeypatch.setattr(hw_accel, "_probe_single_encoder", _probe_partial)
    res1 = hw_accel.discover_hw_encoders()
    assert res1["recommended"] == "h264_nvenc"
    assert hw_accel._ENCODER_CACHE["/bin/ffmpeg"]["_expires_at"] is None
    # Still cached even long after TTL
    now["t"] += 10000.0
    res1_cached = hw_accel.discover_hw_encoders()
    assert res1_cached["recommended"] == "h264_nvenc"
    assert probe_calls["n"] == len(hw_accel.HW_ENCODERS)

    # Case 2: All HW encoders time out -> cached with 120s TTL
    hw_accel.clear_encoder_cache()
    probe_calls["n"] = 0

    def _probe_all_timeout(ffmpeg_bin: str, encoder: str) -> bool:
        probe_calls["n"] += 1
        hw_accel._PROBE_STATE.timed_out = True
        return False

    monkeypatch.setattr(hw_accel, "_probe_single_encoder", _probe_all_timeout)
    res2 = hw_accel.discover_hw_encoders()
    assert res2["recommended"] == "libx264"
    assert hw_accel._ENCODER_CACHE["/bin/ffmpeg"]["_expires_at"] is not None
    # Within TTL: no re-probe
    now["t"] += 60.0
    assert hw_accel.discover_hw_encoders()["recommended"] == "libx264"
    assert probe_calls["n"] == len(hw_accel.HW_ENCODERS)
    # Past TTL: re-probes
    now["t"] += 61.0
    hw_accel.discover_hw_encoders()
    assert probe_calls["n"] == len(hw_accel.HW_ENCODERS) * 2
    hw_accel.clear_encoder_cache()


# ---------------------------------------------------------------------------
# B. ASS Subtitles (Items 9-12)
# ---------------------------------------------------------------------------


def test_g3_ass_karaoke_fill_hides_future_outline_shadow_and_none_words_and_colors(tmp_path: Path) -> None:
    # Item 12b: _ASS_COLOR_RE rejects 7-digit hex and emits 6-digit inline &HBBGGRR&
    assert _sanitize_ass_color("&H1234567", "&H00FFFFFF") == "&H00FFFFFF"
    assert _sanitize_ass_color("&H112233", "&H00FFFFFF") == "&H112233"
    assert _sanitize_ass_color("&H80112233", "&H00FFFFFF") == "&H80112233"
    inline = _format_karaoke_text(["um", "dois"], 0, "&H00FFFFFF", "&H80112233")
    assert r"{\c&H112233&}um{\c&HFFFFFF&}" in inline

    # Item 9 & 12a: hidden \3a&\4a& for idx > 0 revealing at rel_s_ms with style alpha,
    # un-timed words kept hidden with {\alpha&HFF&}, and last word \kf uses raw_end_cs (not linger)
    ev0 = _RawWordEvent(["UM", "DOIS", "TRES"], 0, 100, 120, False, 0)
    ev1 = _RawWordEvent(["UM", "DOIS", "TRES"], 1, 120, 150, False, 0)
    ev2 = _RawWordEvent(["UM", "DOIS", "TRES"], 2, 150, 180, True, 0)
    # Word index 1 omitted from timed (e.g. clipped) -> t_ev is None
    timed = [
        _TimedEvent(ev=ev0, s_cs=100, e_cs=120),
        _TimedEvent(ev=ev2, s_cs=150, e_cs=200),  # +20cs linger beyond raw_end_cs=180
    ]
    lines = _format_karaoke_fill_lines(
        timed,
        highlight_color="&H0000FFFF",
        primary_color="&H00FFFFFF",
        outline_color="&H20000000",
        back_color="&H80000000",
    )
    assert len(lines) == 1
    line = lines[0]
    assert r"{\r}{\alpha&HFF&}DOIS" in line
    assert r"\3a&HFF&\4a&HFF&\t(500,500,\3a&H20&\4a&H80&)" in line
    # Last word \kf duration is raw_end_cs - s_cs = 180 - 150 = 30 (not 50 with linger)
    assert r"{\kf30}TRES" in line


def test_g3_ass_cold_open_exact_centisecond_boundary_and_effective_end_filter(tmp_path: Path) -> None:
    # Item 10: tricky float offset 2.704 -> offset_cs = 270; cold open max_end_cs = 270, main starts >= 270
    clip = ClipCandidate(
        clip_id="c_boundary",
        start_time=20.0,
        end_time=25.0,
        cold_open_start=10.004,
        cold_open_end=12.708,
    )
    words = [
        # Item 11: pre-clip word at 18.5..20.4 has _effective_end = 19.5 <= 20.0 -> must be filtered out!
        TranscriptionWord(word="Fantasma", start=18.5, end=20.4),
        TranscriptionWord(word="Hook", start=10.2, end=12.70),
        TranscriptionWord(word="Main", start=20.0, end=20.4),
    ]
    ass_out = tmp_path / "boundary.ass"
    compile_ass_subtitles(
        words,
        clip,
        SubtitlePreset(linger_sec=0.5),
        ass_out,
        cold_open_offset=2.704,
        subtitle_cold_open=True,
    )
    text = ass_out.read_text(encoding="utf-8")
    assert "FANTASMA" not in text
    dialogues = [ln for ln in text.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogues) == 2

    def _to_cs(ts: str) -> int:
        h, m, rest = ts.split(":")
        s, cs = rest.split(".")
        return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 100 + int(cs)

    co_s, co_e = _to_cs(dialogues[0].split(",")[1]), _to_cs(dialogues[0].split(",")[2])
    m_s, m_e = _to_cs(dialogues[1].split(",")[1]), _to_cs(dialogues[1].split(",")[2])
    assert co_e <= 270
    assert m_s == 270
    assert co_s < co_e <= m_s < m_e


# ---------------------------------------------------------------------------
# C. Vision, Ingestion, Transcription, LLM (Items 13-17)
# ---------------------------------------------------------------------------


def test_g3_face_tracker_odd_frame_cache_and_challenger_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Item 13a: single-face auto-enroll reuses embedding cache on odd frames (no drop to 0.0)
    dummy_video = tmp_path / "v.mp4"
    dummy_video.write_bytes(b"mp4")

    class _Frame:
        width = 1280
        height = 720

        def reformat(self, width=None, height=None, format="rgb24"):
            w = width or self.width
            h = height or self.height
            arr = np.zeros((h, w), dtype=np.uint8) if format == "gray" else np.full((h, w, 3), 100, dtype=np.uint8)
            return SimpleNamespace(to_ndarray=lambda a=arr: a)

    monkeypatch.setattr(
        face_tracker,
        "iter_sampled_video_frames",
        lambda *a, **kw: [(0.0, _Frame()), (0.5, _Frame()), (1.0, _Frame()), (1.5, _Frame())],
    )

    class _SingleDet:
        available = True

        def detect_rgb(self, rgb):
            return [FaceBox(0.1, 0.1, 0.25, 0.35, 0.95)]

    class _StubEmb:
        def __init__(self):
            self.calls = 0

        def embed_face(self, frame_rgb, box):
            self.calls += 1
            return (1.0, 0.0, 0.0, 0.0)

    emb = _StubEmb()
    vis = analyze_video_segment_vision(
        dummy_video,
        start_time=0.0,
        end_time=2.0,
        source_width=1280,
        source_height=720,
        crop_width=405,
        crop_height=720,
        detector=_SingleDet(),  # type: ignore[arg-type]
        tracking_mode="lock_primary",
        reference_embeddings=None,
        embedder=emb,  # type: ignore[arg-type]
    )
    # Odd frames (1, 3) reused spatial cache -> all 4 frames have embeddings & identity_score > 0
    assert emb.calls == 2
    assert all(f.embedding is not None for _, fl in vis.sampled_faces for f in fl)

    # Item 13b: challenger_start_t resets when allow_switch is False in lock_primary
    ref = [1.0, 0.0, 0.0, 0.0]
    primary = lambda: FaceBox(0.1, 0.1, 0.2, 0.3, 0.9, mouth_motion=0.05, embedding=(1.0, 0.0, 0.0, 0.0), identity_score=0.95)
    npc = lambda: FaceBox(0.12, 0.12, 0.24, 0.34, 0.99, mouth_motion=0.95, embedding=(0.0, 1.0, 0.0, 0.0), identity_score=0.10)
    kfs = build_crop_track(
        sampled_faces=[(0.0, [primary()]), (0.5, [primary(), npc()]), (2.5, [primary(), npc()])],
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        tracking_mode="lock_primary",
        reference_embeddings=[ref],
    )
    assert len(kfs) == 3


def test_g3_dual_cam_distinct_clusters_relocation_and_resize_guards() -> None:
    # Item 14c: _resize_rgb_bilinear handles 2D grayscale & 4-channel RGBA without crashing
    gray_2d = np.full((10, 12), 128, dtype=np.uint8)
    rgba_4c = np.full((10, 12, 4), 200, dtype=np.uint8)
    assert _resize_rgb_bilinear(gray_2d, 8, 8).shape == (8, 8, 3)
    assert _resize_rgb_bilinear(rgba_4c, 8, 8).shape == (8, 8, 3)

    # Item 14b: annotate_faces_with_webcam_and_identity handles mismatched lengths & skips non-3ch frames
    frames = [np.zeros((32, 32), dtype=np.uint8), np.full((32, 32, 3), 90, dtype=np.uint8)]
    faces_pf = [[FaceBox(0.1, 0.1, 0.3, 0.3, 0.9)], [FaceBox(0.1, 0.1, 0.3, 0.3, 0.9)], [FaceBox(0.7, 0.1, 0.9, 0.3, 0.9)]]
    wbs, _ = annotate_faces_with_webcam_and_identity(
        frames_rgb=frames,
        faces_per_frame=faces_pf,
        embedder=FaceEmbedder(use_onnx=False),
    )
    assert isinstance(wbs, list)

    # Item 14a: overlapping clusters abort DUAL_CAM_SPLIT instead of setting c1 == c2;
    # distinct clusters relocate gameplay when auto_relocate=True
    preset_dual = CreatorPreset(
        creator_id="dual",
        name="Dual",
        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
        gameplay_crop=CropBox(x=0, y=0, width=900, height=500),
        auto_relocate_webcam=True,
    )
    # Two clusters only 0.15 apart -> large boxes overlap > 0.35 -> abort DUAL_CAM_SPLIT
    f_a = FaceBox(0.10, 0.10, 0.22, 0.28, 0.95)
    f_b = FaceBox(0.25, 0.10, 0.37, 0.28, 0.92)
    dec_overlap = resolve_scene_crops(
        faces_per_frame=[[f_a, f_b], [f_a, f_b], [f_a, f_b]],
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset_dual,
    )
    assert dec_overlap.camera_2_crop is None

    # Distinct corners -> DUAL_CAM_SPLIT succeeds and gameplay is relocated away from cam1
    f_left = FaceBox(0.05, 0.08, 0.15, 0.24, 0.95, is_webcam_box=True)
    f_right = FaceBox(0.80, 0.08, 0.90, 0.24, 0.92, is_webcam_box=True)
    dec_ok = resolve_scene_crops(
        faces_per_frame=[[f_left, f_right]] * 3,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=preset_dual,
    )
    assert dec_ok.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert dec_ok.camera_crop is not None and dec_ok.camera_2_crop is not None
    assert dec_ok.gameplay_crop is not None
    assert dec_ok.gameplay_crop.x > 0


def test_g3_ytdlp_ingestor_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # URL scheme & netloc validation
    with pytest.raises(ytdlp_ingestor.IngestionError):
        ytdlp_ingestor.query_video_metadata("ftp://example.com/v.mp4")
    with pytest.raises(ytdlp_ingestor.IngestionError):
        ytdlp_ingestor._download_audio_only_unverified("https:///missing-host", tmp_path / "a.m4a")

    # Cookies-from-browser 4-tuple + external_downloader_args -rw_timeout
    monkeypatch.setenv("AUTOCLIP_COOKIES_FROM_BROWSER", "firefox+gnomekeyring:default-release::Personal")
    opts = ytdlp_ingestor._build_base_ydl_opts()
    assert opts["cookiesfrombrowser"] == ("firefox", "default-release", "GNOMEKEYRING", "Personal")
    assert opts["external_downloader_args"] == {"ffmpeg_i": ["-rw_timeout", "30000000"]}
    monkeypatch.delenv("AUTOCLIP_COOKIES_FROM_BROWSER", raising=False)

    # _ffprobe_local_metadata ignores attached_pic, handles non-finite fps, rejects non-dict JSON
    sample = tmp_path / "song.mp3"
    sample.write_bytes(b"mp3")
    monkeypatch.setattr(ytdlp_ingestor, "_resolve_ffmpeg_bins", lambda _p=None: ("ffmpeg", "ffprobe"))
    bad_meta = {
        "format": {"duration": "120.0"},
        "streams": [
            {"codec_type": "video", "width": 500, "height": 500, "disposition": {"attached_pic": 1}},
            {"codec_type": "audio", "sample_rate": "44100", "channels": "2"},
        ],
    }
    monkeypatch.setattr(
        ytdlp_ingestor.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=json.dumps(bad_meta), stderr=""),
    )
    meta_out = ytdlp_ingestor._ffprobe_local_metadata(sample)
    assert meta_out["fps"] == 30.0
    assert all(f["format_id"] != "137" for f in meta_out["formats"])

    # verify_extracted_audio ignores attached_pic cover art
    m4a = tmp_path / "audio.m4a"
    m4a.write_bytes(b"\x00" * 1024)
    audio_probe = {
        "format": {"duration": "30.0", "bit_rate": "128000"},
        "streams": [
            {"codec_type": "video", "disposition": {"attached_pic": 1}},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": "2"},
        ],
    }
    monkeypatch.setattr(
        ytdlp_ingestor.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=json.dumps(audio_probe), stderr=""),
    )
    ameta = ytdlp_ingestor.verify_extracted_audio(m4a)
    assert ameta.duration_seconds == 30.0

    # _extract_audio_ffmpeg cleans tmp_out on TimeoutExpired
    tmp_part = (tmp_path / "out.m4a").with_suffix(".part.m4a")
    monkeypatch.setattr(ytdlp_ingestor, "_can_stream_copy_aac", lambda *_a: False)

    def _timeout_run(*_a, **_kw):
        tmp_part.write_bytes(b"partial")
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=600)

    monkeypatch.setattr(ytdlp_ingestor.subprocess, "run", _timeout_run)
    with pytest.raises(ytdlp_ingestor.AudioExtractionError):
        ytdlp_ingestor._extract_audio_ffmpeg(sample, tmp_path / "out.m4a")
    assert not tmp_part.exists()


def test_g3_gemini_and_chunker_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubClient:
        def __init__(self, **_kw):
            self.models = SimpleNamespace(generate_content=lambda **_gkw: None)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _StubClient)
    client = GeminiScoringClient(
        api_key="AIzaDummyKey1234567890",
        model_name="gemini-4-hydrogen",
        fallback_models=("gemini-2.5-flash",),
    )

    # 1. _select_top_windows penalizes <5 words even with high hype
    windows = [(0, 0.0, 60.0), (1, 100.0, 160.0)]
    words = [
        TranscriptionWord(word="um", start=1.0, end=1.2),
        *[TranscriptionWord(word=f"w{i}", start=105.0 + i, end=105.5 + i) for i in range(6)],
    ]
    signals = [
        NormalizedSignalPoint(timestamp=5.0, audio_rms_db=-2.0, vad_probability=0.9, heatmap_intensity=1.0, composite_hype_score=1.0),
        NormalizedSignalPoint(timestamp=110.0, audio_rms_db=-20.0, vad_probability=0.8, heatmap_intensity=0.2, composite_hype_score=0.2),
    ]
    top = client._select_top_windows(windows, words, signals, max_windows=1)
    assert top[0][0] == 1

    # 2. _analyze_single_window returns [] for 0-word window without calling Gemini
    monkeypatch.setattr(client, "_call_gemini_structured", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not call Gemini")))
    assert client._analyze_single_window(0, 500.0, 600.0, words, signals, CreatorPreset(creator_id="p", name="P")) == []

    # 3. _parse_structured_response preserves internal triple backticks inside valid JSON strings
    json_with_backticks = json.dumps({
        "window_index": 0,
        "analyzed_duration_seconds": 60.0,
        "candidates": [
            {
                "clip_id": "c_bt",
                "start_time": 10.0,
                "end_time": 35.0,
                "virality_score": 85.0,
                "reasoning": "Ele disse ```codigo``` no chat",
            }
        ],
    })
    parsed = client._parse_structured_response("Prefix\n" + json_with_backticks)
    assert len(parsed.candidates) == 1
    assert "```codigo```" in parsed.candidates[0].reasoning

    # 4. Fallback on JSONDecodeError/ValueError & strict is_not_found ignoring "port 4040"
    calls: list[str] = []

    def _err_call(_prompt, model_override=None, **_kw):
        m = model_override or client.model_name
        calls.append(m)
        if m == "gemini-4-hydrogen":
            raise ValueError("port 4040 bad json")
        return ViralClipsResponse(window_index=0, analyzed_duration_seconds=60.0, candidates=[])

    monkeypatch.setattr(client, "_call_gemini_structured", _err_call)
    client._analyze_single_window(0, 100.0, 160.0, words, signals, CreatorPreset(creator_id="p", name="P"))
    assert calls == ["gemini-4-hydrogen", "gemini-2.5-flash"]
    assert "gemini-4-hydrogen" not in client._unavailable_models

    # 5. Transitive merge convergence in chunker:
    # c1=(0,12) & c2=(10,22) don't merge directly, then c3=(0,20) merges with c2 -> (0,22),
    # which on the convergence pass absorbs c1=(0,12) into a single (0,22) interval.
    c1 = ClipCandidate(clip_id="a", start_time=0.0, end_time=12.0, virality_score=70.0)
    c2 = ClipCandidate(clip_id="b", start_time=10.0, end_time=22.0, virality_score=80.0)
    c3 = ClipCandidate(clip_id="c", start_time=0.0, end_time=20.0, virality_score=90.0)
    merged = merge_overlapping_clips([c1, c2, c3], iou_threshold=0.40, max_duration=65.0)
    assert len(merged) == 1
    assert (merged[0].start_time, merged[0].end_time) == (0.0, 22.0)


def test_g3_scene_detector_and_whisper_progress_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # scene_detector NaN rotation safety
    bad_frame = SimpleNamespace(rotation=float("nan"), side_data=None)
    bad_stream = SimpleNamespace(metadata={"rotate": "inf"})
    assert scene_detector._extract_rotation_ccw_deg(bad_frame, bad_stream) == 0

    # detect_scene_cuts streams generator directly without building a list
    received_types: list[type] = []

    def _spy_from_luma(frames_gray, **_kw):
        received_types.append(type(frames_gray))
        return [1.0]

    monkeypatch.setattr(scene_detector, "detect_scene_cuts_from_luma", _spy_from_luma)
    assert scene_detector.detect_scene_cuts(tmp_path / "missing.mp4") == [1.0]
    assert received_types[0].__name__ == "generator"

    # whisper_engine.ensure_model calls on_progress outside prog_lock & ignores callback errors
    def _fake_snapshot_download(repo_id, local_files_only=False, allow_patterns=None, tqdm_class=None):
        bar = tqdm_class(desc="model.bin", unit="B", total=100)
        bar.update(50)
        bar.update(50)
        return str(tmp_path / "snap")

    monkeypatch.setattr(whisper_engine.huggingface_hub, "snapshot_download", _fake_snapshot_download)

    def _boom_progress(done: int, total: int) -> None:
        raise RuntimeError("UI callback failed")

    out_path = whisper_engine.ensure_model("tiny", on_progress=_boom_progress)
    assert out_path == tmp_path / "snap"
