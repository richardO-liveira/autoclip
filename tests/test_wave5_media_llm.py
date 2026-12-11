"""Regression tests for Wave 5B (ingestor, llm, whisper, ass_generator)."""

from pathlib import Path
from types import SimpleNamespace
import pytest

from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    SubtitlePreset,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.ingestors.ytdlp_ingestor import (
    CorruptedAudioError,
    IngestionError,
    _can_stream_copy_aac,
    _safe_float_ffprobe,
    download_video_segment,
)
from src.llm_engine.chunker import merge_overlapping_clips
from src.llm_engine.gemini_client import GeminiScoringClient, _is_non_retryable_gemini_error
from src.subtitles.ass_generator import _RawWordEvent, _allocate_timings, compile_ass_subtitles
from src.transcription.whisper_engine import WhisperTranscriptionEngine, _is_cuda_runtime_error


def test_ytdlp_safe_ffprobe_and_stream_copy(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(CorruptedAudioError):
        _safe_float_ffprobe("N/A", err_cls=CorruptedAudioError, label="duration")

    def _fake_run_51ch(*_a, **_kw):
        return SimpleNamespace(
            returncode=0,
            stdout='{"streams": [{"codec_name": "aac", "bit_rate": "128000", "channels": 6}]}',
        )

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _fake_run_51ch)
    assert _can_stream_copy_aac(tmp_path / "a.mp4", "ffprobe") is False

    with pytest.raises(IngestionError, match="Invalid segment range"):
        download_video_segment("https://example.com/v", 10.0, 5.0, tmp_path / "out.mp4")


def test_gemini_fallback_and_chunker_reasoning() -> None:
    assert _is_non_retryable_gemini_error(RuntimeError("host not found")) is False
    assert _is_non_retryable_gemini_error(RuntimeError("400 req/min")) is False
    assert _is_non_retryable_gemini_error(RuntimeError("API_KEY_INVALID")) is True

    c1 = ClipCandidate(
        clip_id="c1",
        start_time=10.0,
        end_time=40.0,
        virality_score=90.0,
        reasoning="Ótimo gancho inicial",
    )
    c2 = ClipCandidate(
        clip_id="c2",
        start_time=15.0,
        end_time=45.0,
        virality_score=70.0,
        reasoning="Secundário",
    )
    merged = merge_overlapping_clips([c1, c2], iou_threshold=0.3)
    assert len(merged) == 1
    assert merged[0].reasoning == "Ótimo gancho inicial"

    client = GeminiScoringClient(api_key="AIzaDummyKey1234567890123456789012345", fallback_models=("gemini-2.5-flash",))
    calls = []

    def _fake_call(prompt: str, model_override=None, **_kw):
        calls.append(model_override or client.model_name)
        if model_override is None:
            raise TimeoutError("timed out")
        return ViralClipsResponse(window_index=0, analyzed_duration_seconds=60.0, candidates=[])

    client._call_gemini_structured = _fake_call  # type: ignore[method-assign]
    resp = client._analyze_single_window(
        0,
        0.0,
        60.0,
        [TranscriptionWord(word="teste", start=0.0, end=1.0)],
        [],
        CreatorPreset(creator_id="default", name="Def"),
    )
    assert isinstance(resp, list)
    assert len(calls) == 2
    assert calls[1] == "gemini-2.5-flash"


def test_whisper_cuda_error_and_unload() -> None:
    assert _is_cuda_runtime_error(RuntimeError("file is not found")) is False
    assert _is_cuda_runtime_error(RuntimeError("cublas64_12.dll missing")) is True

    eng = WhisperTranscriptionEngine(model_size="tiny", device="cpu")
    eng._model = object()
    eng.unload()
    assert eng._model is None


def test_ass_dense_burst_timings_and_color_strip(tmp_path: Path) -> None:
    preset = SubtitlePreset(primary_color="&H00FFFFFF& ", highlight_color=" &H0000FFFF&")
    events = [
        _RawWordEvent(
            chunk_texts=[f"w{i}"],
            active_idx=0,
            raw_start_cs=100,
            raw_end_cs=101,
            is_chunk_last=(i == 4),
        )
        for i in range(5)
    ]
    timed = _allocate_timings(events, offset_cs=0, seg_end_cs=102, preset=preset)
    assert all((t.e_cs - t.s_cs) >= 1 for t in timed)

    ass_path = compile_ass_subtitles(
        clip=ClipCandidate(clip_id="c1", start_time=0.0, end_time=1.0),
        words=[TranscriptionWord(word="teste", start=0.0, end=0.5)],
        preset=preset,
        output_path=tmp_path / "out.ass",
    )
    content = ass_path.read_text(encoding="utf-8")
    assert "&H00FFFFFF,&H0000FFFF" in content
