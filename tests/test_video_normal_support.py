"""Tests for normal-video support: chapter extraction, source_metadata, and VIDEO mode scoring."""

import json

from sqlmodel import Session, create_engine

from src.core.models import (
    ContentType,
    CreatorPreset,
    Job,
    JobStatus,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)
from src.ingestors.ytdlp_ingestor import _extract_sanitized_chapters
from src.pipeline import AutoClipPipeline


def test_extract_sanitized_chapters_filters_invalid_and_sorts():
    raw = [
        {"title": "Segundo Bloco", "start_time": 120.5, "end_time": 240.0},
        {"tags": {"title": "Abertura FFprobe"}, "start_time": "0.0", "end_time": "120.5"},
        {"title": "Invalido invertido", "start_time": 50.0, "end_time": 40.0},
        {"title": "Invalido negativo", "start_time": -5.0, "end_time": 10.0},
        {"title": "Invalido NaN", "start_time": float("nan"), "end_time": 20.0},
    ]
    cleaned = _extract_sanitized_chapters(raw)
    assert cleaned == [
        {"title": "Abertura FFprobe", "start_time": 0.0, "end_time": 120.5},
        {"title": "Segundo Bloco", "start_time": 120.5, "end_time": 240.0},
    ]


def test_pipeline_video_mode_passes_metadata_to_gemini_and_local_fallback(isolate_autoclip_env, monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    from src.core.models import SQLModel

    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        job = Job(
            id="job_video_meta_test",
            source_url="https://youtube.com/watch?v=dQw4w9WgXcQ",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="video_youtube",
            status=JobStatus.TRANSCRIBING,
            duration_seconds=300.0,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(job=job, session=session, gemini_api_key="fake-key")
        (pipe.job_dir / "source_metadata.json").write_text(
            json.dumps(
                {
                    "heatmap": [],
                    "title": "Guia Completo de Python",
                    "chapters": [
                        {"title": "Conceito Base", "start_time": 0.0, "end_time": 140.0},
                        {"title": "Exemplo Prático", "start_time": 140.0, "end_time": 300.0},
                    ],
                }
            ),
            encoding="utf-8",
        )

        captured_calls = {}

        class SpyGeminiClient:
            def __init__(self, **_kw):
                pass

            def analyze_stream(self, **kwargs):
                captured_calls.update(kwargs)
                return []

            def close(self):
                pass

        monkeypatch.setattr("src.pipeline.GeminiScoringClient", SpyGeminiClient)

        words = [
            TranscriptionWord(word=f"p{i}", start=142.0 + i * 0.5, end=142.4 + i * 0.5, probability=0.9)
            for i in range(90)
        ]
        signals = SignalsData(
            video_id=job.id,
            duration_seconds=300.0,
            signals=[
                # High RMS spike with no speech at 20s vs dense speech + chapter start at 155s
                NormalizedSignalPoint(
                    timestamp=20.0,
                    audio_rms_db=-2.0,
                    vad_probability=0.05,
                    heatmap_intensity=0.0,
                    composite_hype_score=0.95,
                ),
                NormalizedSignalPoint(
                    timestamp=155.0,
                    audio_rms_db=-18.0,
                    vad_probability=0.95,
                    heatmap_intensity=0.0,
                    composite_hype_score=0.40,
                ),
            ],
        )

        candidates = pipe._stage_llm_scoring(
            transcription=TranscriptionData(language="pt", duration_seconds=300.0, words=words),
            signals=signals,
            max_clips=1,
        )

        assert captured_calls["video_title"] == "Guia Completo de Python"
        assert len(captured_calls["chapters"]) == 2
        assert len(candidates) == 1
        # In VIDEO mode, local fallback must prefer the dense speech + chapter window (~155s) over the empty RMS spike (20s)
        assert candidates[0].start_time >= 130.0
        assert "densidade de fala" in candidates[0].reasoning.lower()
