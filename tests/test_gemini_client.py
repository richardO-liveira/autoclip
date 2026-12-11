"""Unit tests for GeminiScoringClient timeouts, thinking config, retries, and Top-K windowing."""

import threading
import time
from types import SimpleNamespace

from google.genai import types
import pytest

from src.core.models import (
    ClipCandidate,
    ContentType,
    CreatorPreset,
    NormalizedSignalPoint,
    PlatformType,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.llm_engine.chunker import build_window_prompt_text, merge_overlapping_clips
from src.llm_engine.gemini_client import (
    DEFAULT_GEMINI_MODEL,
    GeminiScoringClient,
    GeminiScoringError,
    _build_thinking_config,
    _is_non_retryable_gemini_error,
)


def _sample_preset() -> CreatorPreset:
    return CreatorPreset(
        creator_id="test_preset",
        name="Canal Teste",
        niche="gaming",
        platform=PlatformType.YOUTUBE,
        focus_prompt="Momentos de reação e humor",
        duration_target=(20.0, 55.0),
        min_virality_score=70.0,
    )


def test_default_model_is_gemini_4_hydrogen_and_http_options_ms(monkeypatch):
    assert DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"

    captured = {}

    class SpyGenAIClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = SimpleNamespace(generate_content=lambda **kw: None)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", SpyGenAIClient)

    client = GeminiScoringClient(api_key="fake-key", timeout_seconds=45.0, max_retries=2)
    assert client.model_name == "gemini-4-hydrogen"
    http_opts = captured["http_options"]
    assert isinstance(http_opts, types.HttpOptions)
    assert http_opts.timeout == 45000
    assert http_opts.retry_options.attempts == 1


def test_thinking_config_per_model_family():
    cfg_h = _build_thinking_config("gemini-4-hydrogen")
    assert cfg_h is not None
    assert cfg_h.thinking_level == types.ThinkingLevel.LOW

    cfg_38 = _build_thinking_config("gemini-3.8-flash")
    assert cfg_38 is not None
    assert cfg_38.thinking_level == types.ThinkingLevel.LOW

    cfg_25f = _build_thinking_config("gemini-2.5-flash")
    assert cfg_25f is not None
    assert cfg_25f.thinking_budget == 0

    assert _build_thinking_config("gemini-2.5-pro") is None


def test_retry_policy_fails_fast_on_client_errors_and_retries_transients(monkeypatch):
    assert _is_non_retryable_gemini_error(RuntimeError("401 UNAUTHENTICATED: API key not valid")) is True
    assert _is_non_retryable_gemini_error(RuntimeError("403 PERMISSION_DENIED")) is True
    assert _is_non_retryable_gemini_error(RuntimeError("400 INVALID_ARGUMENT")) is True
    assert _is_non_retryable_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is False
    assert _is_non_retryable_gemini_error(TimeoutError("Request timed out")) is False

    monkeypatch.setattr(time, "sleep", lambda _secs: None)

    payload = ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=300.0,
        candidates=[],
    ).model_dump_json()

    # 1. Non-retryable 401 should fail after exactly 1 call
    calls_401 = {"n": 0}

    class Client401:
        def __init__(self, **_kw):
            def _gen(**_gkw):
                calls_401["n"] += 1
                raise RuntimeError("401 API key not valid")

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", Client401)
    sc_401 = GeminiScoringClient(api_key="bad-key", max_retries=3)
    with pytest.raises(RuntimeError, match="401"):
        sc_401._call_gemini_structured("prompt")
    assert calls_401["n"] == 1

    # 2. Transient 503 succeeds on 2nd attempt
    calls_503 = {"n": 0}

    class Client503:
        def __init__(self, **_kw):
            def _gen(**_gkw):
                calls_503["n"] += 1
                if calls_503["n"] == 1:
                    raise RuntimeError("503 UNAVAILABLE")
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", Client503)
    sc_503 = GeminiScoringClient(api_key="good-key", max_retries=2)
    res = sc_503._call_gemini_structured("prompt")
    assert calls_503["n"] == 2
    assert res.candidates == []

    # 3. Model rejecting thinking_config transparently retries without thinking_config
    calls_think = {"with": 0, "without": 0}

    class ClientThinkFallback:
        def __init__(self, **_kw):
            def _gen(**gkw):
                cfg = gkw["config"]
                if getattr(cfg, "thinking_config", None) is not None:
                    calls_think["with"] += 1
                    raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported by this model")
                calls_think["without"] += 1
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", ClientThinkFallback)
    sc_think = GeminiScoringClient(api_key="good-key", model_name="gemini-4-hydrogen", max_retries=2)
    sc_think._call_gemini_structured("prompt")
    assert calls_think["with"] == 1
    assert calls_think["without"] == 1


def test_analyze_stream_prefilters_3h_stream_to_top_6_and_handles_partial_failure(monkeypatch):
    class StubGenAIClient:
        def __init__(self, **_kw):
            self.models = SimpleNamespace(generate_content=lambda **_gkw: None)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", StubGenAIClient)

    # 3-hour stream (11000s) -> 16 sliding windows with window_duration=900, overlap=180
    words = [
        TranscriptionWord(word=f"w{t}", start=float(t), end=float(t) + 0.8, probability=0.9)
        for t in range(0, 11000, 10)
    ]
    signals = []
    for t in range(0, 11000, 5):
        # Concentrate unmistakable hype peaks inside windows around ~2500s and ~7600s
        if 2400 <= t <= 2700 or 7500 <= t <= 7800:
            hype = 0.98
        else:
            hype = 0.10
        signals.append(
            NormalizedSignalPoint(
                timestamp=float(t),
                audio_rms_db=-18.0,
                vad_probability=0.8,
                heatmap_intensity=hype,
                composite_hype_score=hype,
            )
        )

    client = GeminiScoringClient(api_key="fake-key", model_name="gemini-4-hydrogen", max_retries=1)

    called_ranges = []
    call_lock = threading.Lock()
    inflight = {"cur": 0, "max": 0}

    def fake_call(prompt: str) -> ViralClipsResponse:
        with call_lock:
            inflight["cur"] += 1
            inflight["max"] = max(inflight["max"], inflight["cur"])
        try:
            time.sleep(0.02)
            # Parse Janela de Análise: [start_s até end_s]
            marker = "Janela de Análise: ["
            line = prompt.split(marker, 1)[1].split("]", 1)[0]
            ws = float(line.split("s até ")[0])
            we = float(line.split("s até ")[1].rstrip("s"))
            with call_lock:
                called_ranges.append((ws, we))

            # Fail cleanly on one low/secondary window while keeping peak windows working
            if ws >= 9000.0:
                raise RuntimeError("Simulated single-window error")

            cand_start = ws + 20.0
            cand_end = min(we, cand_start + 35.0)
            score = 94.0 if (ws <= 2500.0 <= we or ws <= 7600.0 <= we) else 80.0
            return ViralClipsResponse(
                window_index=0,
                analyzed_duration_seconds=we - ws,
                candidates=[
                    ClipCandidate(
                        clip_id=f"clip_{int(ws)}",
                        start_time=cand_start,
                        end_time=cand_end,
                        virality_score=score,
                        hook_strength=0.9,
                        suggested_title_overlay="Momento Top",
                        caption_text="Trecho muito bom.",
                        hashtags=["#shorts"],
                    )
                ],
            )
        finally:
            with call_lock:
                inflight["cur"] -= 1

    monkeypatch.setattr(client, "_call_gemini_structured", fake_call)

    progress_events = []
    candidates = client.analyze_stream(
        words=words,
        signals=signals,
        preset=_sample_preset(),
        max_clips=3,
        on_progress=lambda ratio, msg: progress_events.append((ratio, msg)),
        raise_on_total_failure=True,
    )

    # 3h stream yields 16 raw windows, filtered to max(4, 3*2) == 6 priority windows
    assert len(called_ranges) == 6
    assert any(ws <= 2500.0 <= we for ws, we in called_ranges)
    assert any(ws <= 7600.0 <= we for ws, we in called_ranges)
    # Executed concurrently across workers
    assert inflight["max"] >= 2
    # Returned top 3 candidates ordered by virality_score
    assert len(candidates) == 3
    assert candidates[0].virality_score >= 94.0
    # Progress strictly non-decreasing
    ratios = [r for r, _ in progress_events]
    assert ratios == sorted(ratios)


def test_analyze_stream_total_failure_raises_when_requested(monkeypatch):
    class StubGenAIClient:
        def __init__(self, **_kw):
            self.models = SimpleNamespace(generate_content=lambda **_gkw: None)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", StubGenAIClient)

    words = [TranscriptionWord(word="oi", start=0.0, end=20.0, probability=0.9)]
    signals = [
        NormalizedSignalPoint(
            timestamp=10.0,
            audio_rms_db=-20.0,
            vad_probability=0.9,
            heatmap_intensity=0.5,
            composite_hype_score=0.5,
        )
    ]
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    monkeypatch.setattr(client, "_call_gemini_structured", lambda _p: (_ for _ in ()).throw(RuntimeError("503 down")))

    with pytest.raises(GeminiScoringError, match="Falha em todas"):
        client.analyze_stream(words, signals, _sample_preset(), max_clips=2, raise_on_total_failure=True)


def test_build_window_prompt_text_captures_peak_hype_and_rms_over_block():
    words = [
        TranscriptionWord(word="calma", start=0.0, end=0.5, probability=0.95),
        TranscriptionWord(word="grito", start=1.0, end=1.5, probability=0.95),
        TranscriptionWord(word="meio", start=3.0, end=3.5, probability=0.95),
        TranscriptionWord(word="normal", start=5.0, end=5.5, probability=0.95),
        TranscriptionWord(word="segue", start=7.5, end=8.0, probability=0.95),
        TranscriptionWord(word="fim", start=10.5, end=11.0, probability=0.95),
    ]
    signals = [
        NormalizedSignalPoint(
            timestamp=float(sec),
            audio_rms_db=-2.0 if sec == 1 else -26.0,
            vad_probability=0.9,
            heatmap_intensity=0.95 if sec == 1 else 0.1,
            composite_hype_score=0.96 if sec == 1 else 0.15,
        )
        for sec in range(0, 12)
    ]

    text = build_window_prompt_text(words, signals, window_start=0.0, window_end=15.0)
    lines = text.splitlines()
    assert len(lines) == 1
    assert "Hype: 96/100" in lines[0]
    assert "-2.0dB" in lines[0]
    assert "avg -24.0dB" in lines[0]


def test_merge_overlapping_clips_respects_max_duration_and_concise_id():
    clips = [
        ClipCandidate(clip_id=f"c{i}", start_time=float(i * 15), end_time=float(i * 15 + 45), virality_score=70.0 + i)
        for i in range(4)
    ]
    # Default max_duration=65.0 stops merging once unified duration exceeds 65s
    merged_default = merge_overlapping_clips(clips, iou_threshold=0.25)
    assert all(c.duration <= 65.0 for c in merged_default)

    # Larger max_duration=120.0 merges across the whole chain with bounded clip_id
    merged_long = merge_overlapping_clips(clips, iou_threshold=0.25, max_duration=120.0)
    assert len(merged_long) == 1
    assert merged_long[0].start_time == 0.0
    assert merged_long[0].end_time == 90.0
    assert merged_long[0].clip_id == "c3_merged"
    assert merged_long[0].clip_id.count("_merged") == 1


def test_gemini_dynamic_duration_target_in_prompt_validation_and_merge(monkeypatch):
    captured_configs = []
    captured_prompts = []

    class SpyGenAIClient:
        def __init__(self, **_kw):
            def _gen(**gkw):
                captured_prompts.append(gkw["contents"])
                captured_configs.append(gkw["config"])
                payload = ViralClipsResponse(
                    window_index=0,
                    analyzed_duration_seconds=300.0,
                    candidates=[
                        ClipCandidate(clip_id="too_short", start_time=10.0, end_time=35.0, virality_score=95.0),
                        ClipCandidate(clip_id="good_a", start_time=40.0, end_time=130.0, virality_score=90.0),
                        ClipCandidate(clip_id="good_b", start_time=60.0, end_time=145.0, virality_score=88.0),
                        ClipCandidate(clip_id="too_long", start_time=150.0, end_time=295.0, virality_score=99.0),
                    ],
                ).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", SpyGenAIClient)

    preset = CreatorPreset(
        creator_id="podcast_long",
        name="Podcast",
        niche="podcast",
        platform=PlatformType.YOUTUBE,
        focus_prompt="Debates completos",
        duration_target=(60.0, 120.0),
        min_virality_score=75.0,
    )
    words = [
        TranscriptionWord(word="inicio", start=0.0, end=1.0, probability=0.9),
        TranscriptionWord(word="fim", start=299.0, end=300.0, probability=0.9),
    ]
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    result = client.analyze_stream(words=words, signals=[], preset=preset, max_clips=5)

    assert "60s a 120s" in captured_prompts[0]
    assert "de 60 a 120 segundos" in captured_configs[0].system_instruction
    # too_short (25s < 45s) and too_long (145s > 138s) dropped; good_a (90s) & good_b (85s) merge to 105s <= 120s
    assert len(result) == 1
    assert result[0].start_time == 40.0
    assert result[0].end_time == 145.0
    assert result[0].clip_id == "good_a_merged"


def test_gemini_video_mode_prompt_chapters_and_cold_open_disabled(monkeypatch):
    captured_configs = []
    captured_prompts = []

    class SpyGenAIClient:
        def __init__(self, **_kw):
            def _gen(**gkw):
                captured_prompts.append(gkw["contents"])
                captured_configs.append(gkw["config"])
                payload = ViralClipsResponse(
                    window_index=0,
                    analyzed_duration_seconds=300.0,
                    candidates=[
                        ClipCandidate(
                            clip_id="vid_clip_1",
                            start_time=20.0,
                            end_time=60.0,
                            cold_open_start=45.0,
                            cold_open_end=47.5,
                            virality_score=85.0,
                        )
                    ],
                ).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", SpyGenAIClient)

    preset = CreatorPreset(
        creator_id="video_youtube",
        name="Vídeo do YouTube",
        content_type=ContentType.VIDEO,
        niche="youtube/review",
        platform=PlatformType.YOUTUBE,
        focus_prompt="Ideias completas",
        duration_target=(25.0, 60.0),
        min_virality_score=70.0,
        enable_cold_open=False,
    )
    words = [
        TranscriptionWord(word="abertura", start=1.0, end=2.0, probability=0.95),
        TranscriptionWord(word="conclusao", start=120.0, end=121.0, probability=0.95),
    ]
    chapters = [
        {"title": "Introdução", "start_time": 0.0, "end_time": 30.0},
        {"title": "Análise Principal", "start_time": 30.0, "end_time": 150.0},
    ]
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    result = client.analyze_stream(
        words=words,
        signals=[],
        preset=preset,
        max_clips=3,
        video_title="Review Completo Camera X",
        chapters=chapters,
    )

    assert "vídeo (YouTube, podcast" in captured_configs[0].system_instruction
    assert "áudio normalizado/comprimido" in captured_configs[0].system_instruction
    assert "Cold Open desativado" in captured_configs[0].system_instruction
    assert "Perfil Editorial: Vídeo do YouTube" in captured_prompts[0]
    assert "Título do Vídeo: Review Completo Camera X" in captured_prompts[0]
    assert "Capítulos nesta janela:" in captured_prompts[0]
    assert "Análise Principal" in captured_prompts[0]
    assert len(result) == 1
    assert result[0].cold_open_start is None
    assert result[0].cold_open_end is None


def test_select_top_windows_video_mode_prefers_speech_density_and_chapters(monkeypatch):
    class StubGenAIClient:
        def __init__(self, **_kw):
            self.models = SimpleNamespace(generate_content=lambda **_gkw: None)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", StubGenAIClient)
    client = GeminiScoringClient(api_key="fake-key")

    windows = [
        (0, 0.0, 300.0),      # Música/ruído alto, poucas palavras
        (1, 300.0, 600.0),    # Fala densa + capítulo, RMS plano
        (2, 600.0, 900.0),    # Fala densa, RMS plano
    ]
    words = (
        [TranscriptionWord(word="intro", start=10.0 + i, end=10.5 + i, probability=0.9) for i in range(6)]
        + [TranscriptionWord(word=f"w{i}", start=310.0 + i * 0.7, end=310.5 + i * 0.7, probability=0.9) for i in range(320)]
        + [TranscriptionWord(word=f"w2_{i}", start=610.0 + i * 0.8, end=610.5 + i * 0.8, probability=0.9) for i in range(280)]
    )
    signals = (
        [NormalizedSignalPoint(timestamp=float(t), audio_rms_db=-4.0, vad_probability=0.2, heatmap_intensity=0.0, composite_hype_score=0.85) for t in range(0, 300, 10)]
        + [NormalizedSignalPoint(timestamp=float(t), audio_rms_db=-18.0, vad_probability=0.8, heatmap_intensity=0.0, composite_hype_score=0.45) for t in range(300, 900, 10)]
    )
    chapters = [{"title": "Capítulo Chave", "start_time": 320.0, "end_time": 600.0}]

    picked_video = client._select_top_windows(
        windows,
        words,
        signals,
        max_windows=2,
        content_type=ContentType.VIDEO,
        chapters=chapters,
    )
    picked_ids = [w[0] for w in picked_video]
    assert picked_ids == [1, 2]
