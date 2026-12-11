"""Regression unit tests for the 8 AI/Media audit fixes."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.analyzers.webcam_detector import SceneCropDecision
from src.core.config import escape_ffmpeg_filter_path
from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    LayoutMode,
    NormalizedSignalPoint,
    PlatformType,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.llm_engine.chunker import build_window_prompt_text
from src.llm_engine.gemini_client import GeminiScoringClient
from src.transcription.whisper_engine import WhisperTranscriptionEngine, register_cuda_dll_dirs
from src.video_engine.renderer import (
    SceneRenderSegment,
    VideoRenderEngine,
    _sanitize_clip_id,
)


def _make_preset() -> CreatorPreset:
    return CreatorPreset(
        creator_id="test_creator",
        name="TestStreamer",
        platform=PlatformType.TWITCH,
        niche="Gaming",
        focus_prompt="High energy moments",
        min_virality_score=70.0,
    )


def test_multisegment_filtergraph_uses_distinct_track_filter_names():
    """Fix #1: Multiple tracked segments must not collide on crop@track."""
    engine = VideoRenderEngine()
    preset = _make_preset()
    segments = [
        SceneRenderSegment(
            start_rel=0.0,
            end_rel=5.0,
            decision=SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16),
            track_cmd_filename="clip_sc_0.cmd",
            track_filter_name="crop@track_sc_0",
        ),
        SceneRenderSegment(
            start_rel=5.0,
            end_rel=10.0,
            decision=SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16),
            track_cmd_filename="clip_sc_1.cmd",
            track_filter_name="crop@track_sc_1",
        ),
    ]

    fg, _ = engine.build_multisegment_filtergraph(
        segments=segments,
        base_preset=preset,
        source_width=1920 if False else 1920,
        source_w=1920,
        source_h=1080,
        has_audio=False,
    ) if False else engine.build_multisegment_filtergraph(
        segments=segments,
        base_preset=preset,
        source_w=1920,
        source_h=1080,
        has_audio=False,
    )

    assert "crop@track_sc_0=" in fg
    assert "crop@track_sc_1=" in fg
    assert "crop@track=" not in fg


def test_sanitize_clip_id_and_escape_ffmpeg_filter_path():
    """Fix #2: Unsafe clip_id characters are sanitized and FFmpeg filter paths escaped."""
    safe = _sanitize_clip_id("../../evil'clip:1[0]")
    assert "/" not in safe
    assert "\\" not in safe
    assert ".." not in safe
    assert "'" not in safe
    assert ":" not in safe

    escaped = escape_ffmpeg_filter_path(Path("C:/Users/O'Brien/fonts"))
    assert "O'\\\\\\''Brien" in escaped
    assert "\\:" in escaped


def test_render_clip_sanitizes_clip_id_and_cleans_temp_files(tmp_path: Path, monkeypatch):
    """Fix #2 & #3: Unsafe clip_id stays in work_dir and .ass/.cmd/.part.mp4 are cleaned up."""
    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"fake_mp4_data")
    out_dir = tmp_path / "out"
    out_video = out_dir / "final.mp4"

    monkeypatch.setattr(
        "src.video_engine.renderer._probe_media_stream_and_duration",
        lambda *a, **kw: (1920, 1080, False, 30.0),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.discover_ffmpeg",
        lambda *a, **kw: ("ffmpeg", "ffprobe"),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda **kw: ("libx264", ["-c:v", "libx264"]),
    )

    captured_cmds = []

    def fake_run(cmd, work_dir, total_duration, clip_id, tmp_out):
        captured_cmds.append(cmd)
        tmp_out.write_bytes(b"rendered_mp4_bytes")
        return SimpleNamespace(returncode=0, stderr="")

    engine = VideoRenderEngine(enable_face_tracking=False)
    monkeypatch.setattr(engine, "_run_ffmpeg_subprocess", fake_run)

    clip = ClipCandidate(clip_id="../../evil'clip:1", start_time=0.0, end_time=20.0)
    words = [TranscriptionWord(word="hello", start=1.0, end=1.5, probability=0.99)]

    res = engine.render_clip(
        source_video_path=src_video,
        clip=clip,
        words=words,
        preset=_make_preset(),
        output_path=out_video,
        temp_dir=None,
    )

    assert res.is_valid is True
    assert out_video.is_file()
    # No leftover .ass, .cmd, or .part.mp4 in out_dir
    leftovers = [p.name for p in out_dir.iterdir() if p.name != "final.mp4"]
    assert leftovers == []
    # Filtergraph used sanitized ass filename without traversal
    fg_arg = captured_cmds[0][captured_cmds[0].index("-filter_complex") + 1]
    assert "../" not in fg_arg
    assert "evil_clip_1_subs.ass" in fg_arg


def test_render_clip_zero_byte_output_triggers_fallback_and_cleanup(tmp_path: Path, monkeypatch):
    """Fix #8 & #3: 0-byte output with rc=0 triggers libx264 fallback and cleans temp files on failure."""
    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"fake_mp4_data")
    out_video = tmp_path / "out" / "final.mp4"

    monkeypatch.setattr(
        "src.video_engine.renderer._probe_media_stream_and_duration",
        lambda *a, **kw: (1920, 1080, False, 30.0),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.discover_ffmpeg",
        lambda *a, **kw: ("ffmpeg", "ffprobe"),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda **kw: ("h264_nvenc", ["-c:v", "h264_nvenc"]),
    )

    calls = []

    def fake_run_always_empty(cmd, work_dir, total_duration, clip_id, tmp_out):
        calls.append(cmd)
        tmp_out.write_bytes(b"")  # 0 bytes despite returncode 0
        return SimpleNamespace(returncode=0, stderr="")

    engine = VideoRenderEngine(enable_face_tracking=False)
    monkeypatch.setattr(engine, "_run_ffmpeg_subprocess", fake_run_always_empty)

    clip = ClipCandidate(clip_id="clip_zero", start_time=0.0, end_time=20.0)
    with pytest.raises(RuntimeError, match="FFmpeg rendering failed"):
        engine.render_clip(
            source_video_path=src_video,
            clip=clip,
            words=[],
            preset=_make_preset(),
            output_path=out_video,
        )

    # Fallback to libx264 was attempted
    assert len(calls) == 2
    assert "libx264" in calls[1]
    # Temp files cleaned up even after exception
    assert list(out_video.parent.glob("*.ass")) == []
    assert list(out_video.parent.glob("*.part.mp4")) == []


def test_chunker_resets_chunk_start_after_silence():
    """Fix #4: Silence gap between words must not distort next block's start or hype lookup."""
    words = [
        TranscriptionWord(word="intro", start=0.0, end=1.0, probability=0.99),
        TranscriptionWord(word="first", start=10.5, end=11.0, probability=0.99),
        TranscriptionWord(word="second", start=36.0, end=36.5, probability=0.99),
    ]
    signals = [
        NormalizedSignalPoint(timestamp=5.0, audio_rms_db=-20.0, vad_probability=1.0, heatmap_intensity=0.2, composite_hype_score=0.20),
        NormalizedSignalPoint(timestamp=23.0, audio_rms_db=-60.0, vad_probability=0.0, heatmap_intensity=0.0, composite_hype_score=0.05),
        NormalizedSignalPoint(timestamp=36.0, audio_rms_db=-5.0, vad_probability=1.0, heatmap_intensity=0.9, composite_hype_score=0.95),
    ]

    text = build_window_prompt_text(words, signals, window_start=0.0, window_end=40.0)
    lines = text.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("[0000.0s -> 0001.0s]")
    assert lines[1].startswith("[0010.5s -> 0011.0s]")
    assert lines[2].startswith("[0036.0s -> 0036.5s]")
    assert "Hype: 95/100" in lines[2]


def test_gemini_drops_candidates_over_65s_and_logs_empty_response(caplog, monkeypatch):
    """Fix #5 & #6: Candidates > 65s are filtered out and empty response.text logs a warning."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = GeminiScoringClient(api_key="test-key")

    with caplog.at_level(logging.WARNING):
        empty = client._parse_structured_response(None)
    assert empty.candidates == []
    assert any("resposta vazia" in rec.message.lower() for rec in caplog.records)

    long_clip = ClipCandidate(clip_id="too_long", start_time=0.0, end_time=120.0, virality_score=95.0)
    valid_clip = ClipCandidate(clip_id="ok_clip", start_time=10.0, end_time=55.0, virality_score=85.0)
    monkeypatch.setattr(
        client,
        "_call_gemini_structured",
        lambda prompt: ViralClipsResponse(window_index=0, analyzed_duration_seconds=150.0, candidates=[long_clip, valid_clip]),
    )

    words = [
        TranscriptionWord(word="a", start=0.0, end=1.0, probability=0.9),
        TranscriptionWord(word="b", start=149.0, end=150.0, probability=0.9),
    ]
    result = client.analyze_stream(words=words, signals=[], preset=_make_preset(), max_clips=5)
    assert [c.clip_id for c in result] == ["ok_clip"]


def test_whisper_normalizes_regional_language_code(tmp_path: Path, monkeypatch):
    """Fix #7: Regional tags like 'pt-BR' are normalized to 'pt' before faster-whisper."""
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (iter([]), SimpleNamespace(language="pt", duration=1.0))

    engine = WhisperTranscriptionEngine(model_size="tiny", device="cpu", compute_type="int8")
    monkeypatch.setattr(engine, "_get_model", lambda: fake_model)

    register_cuda_dll_dirs()
    engine.transcribe(audio, language="pt-BR")

    _, kwargs = fake_model.transcribe.call_args
    assert kwargs["language"] == "pt"
    assert kwargs["beam_size"] == 3


def test_whisper_passes_configured_beam_size(tmp_path: Path, monkeypatch):
    """WhisperTranscriptionEngine passes custom beam_size to faster-whisper model.transcribe."""
    audio = tmp_path / "audio_beam.wav"
    audio.write_bytes(b"RIFF")

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (iter([]), SimpleNamespace(language="en", duration=1.0))

    engine = WhisperTranscriptionEngine(
        model_size="tiny",
        device="cpu",
        compute_type="int8",
        beam_size=5,
    )
    monkeypatch.setattr(engine, "_get_model", lambda: fake_model)
    engine.transcribe(audio, language="en")

    _, kwargs = fake_model.transcribe.call_args
    assert kwargs["beam_size"] == 5
