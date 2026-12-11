"""Tests for pipeline progress events, atomic checkpoints, Gemini key validation, and Clip upsert."""

import json
import subprocess
from types import SimpleNamespace

from src.core.config import PipelineSettings, discover_ffmpeg
from src.core.database import get_session
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    Job,
    JobStatus,
    PlatformType,
    TranscriptionData,
    TranscriptionWord,
)
from src.llm_engine.gemini_client import validate_gemini_key
from src.pipeline import AutoClipPipeline
from src.transcription.whisper_engine import WhisperTranscriptionEngine


def test_validate_gemini_key_with_mocked_genai(monkeypatch):
    fake_models = [
        SimpleNamespace(
            name="models/gemini-3.8-flash",
            display_name="Gemini 3.8 Flash",
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/embedding-001",
            display_name="Embedding",
            supported_actions=["embedContent"],
        ),
    ]

    class FakeClient:
        def __init__(self, api_key: str):
            assert api_key == "test-key-abc"
            self.models = SimpleNamespace(list=lambda: fake_models)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", FakeClient)
    res = validate_gemini_key("test-key-abc")
    assert res["valid"] is True
    assert [m["id"] for m in res["models"]] == ["gemini-3.8-flash"]
    assert res["recommended_model"] == "gemini-3.8-flash"

    empty = validate_gemini_key("   ")
    assert empty["valid"] is False


def test_pipeline_progress_events_and_clip_upsert(isolated_app_env, tmp_path, monkeypatch):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    # Create 18-second local synthetic MP4 so VAD/signal fusion/rendering all execute genuinely
    local_mp4 = tmp_path / "local_source.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=1280x720:rate=25",
            "-f", "lavfi",
            "-i", "sine=frequency=520:sample_rate=44100",
            "-t", "18",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            str(local_mp4),
        ],
        check=True,
        capture_output=True,
    )

    events = []

    def fake_transcribe(self, audio_path, **kw):
        on_prog = kw.get("on_progress")
        if on_prog:
            on_prog(1.0, "Transcrição offline mock")
        return TranscriptionData(
            language="pt",
            duration_seconds=18.0,
            words=[
                TranscriptionWord(word="caramba", start=1.0, end=1.6, probability=0.95),
                TranscriptionWord(word="jogada", start=2.0, end=2.8, probability=0.96),
                TranscriptionWord(word="épica", start=3.0, end=3.7, probability=0.97),
            ],
        )

    monkeypatch.setattr(
        "src.transcription.whisper_engine.WhisperTranscriptionEngine.transcribe",
        fake_transcribe,
    )

    def fake_analyze(self, words, signals, preset, max_clips=3, **kw):
        assert self.output_language == "pt-br"
        return [
            ClipCandidate(
                clip_id="clip_local_1",
                start_time=0.5,
                end_time=10.5,
                virality_score=91.0,
                hook_strength=0.9,
                suggested_title_overlay="JOGADA ÉPICA",
                caption_text="Que momento insano!",
                hashtags=["#shorts", "#brasil"],
            )
        ]

    monkeypatch.setattr(
        "src.llm_engine.gemini_client.GeminiScoringClient.analyze_stream",
        fake_analyze,
    )

    with get_session() as session:
        job = Job(
            id="job_prog_01",
            source_url=str(local_mp4),
            platform=PlatformType.LOCAL,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        # Pre-insert matching unique clip row to verify idempotent upsert on resume
        session.add(job)
        session.add(
            Clip(
                id="job_prog_01_clip_local_1",
                job_id="job_prog_01",
                start_time=0.5,
                end_time=10.5,
                virality_score=50.0,
                status=ClipStatus.IDENTIFIED,
            )
        )
        session.commit()
        session.refresh(job)

        settings = PipelineSettings(
            whisper_model="tiny",
            output_language="pt-br",
            gemini_model="gemini-3.8-flash",
            ffmpeg_path=ffmpeg_bin,
        )
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            gemini_api_key="fake-key",
            settings=settings,
            progress_cb=lambda ev: events.append(ev),
        )
        rendered = pipe.run(max_clips=1)
        assert len(rendered) == 1
        assert rendered[0].is_file()

        session.refresh(job)
        assert job.status == JobStatus.COMPLETED
        updated_clip = session.get(Clip, "job_prog_01_clip_local_1")
        assert updated_clip is not None
        assert updated_clip.status == ClipStatus.RENDERED
        assert json.loads(updated_clip.hashtags) == ["#shorts", "#brasil"]

    assert len(events) >= 7
    assert events[-1].stage == JobStatus.COMPLETED.value
    assert events[-1].overall_progress == 1.0
    # Overall progress is non-decreasing across the run
    totals = [e.overall_progress for e in events]
    assert totals == sorted(totals)


def test_whisper_transcribe_throttles_high_frequency_progress(tmp_path):
    dummy_audio = tmp_path / "dummy.m4a"
    dummy_audio.write_bytes(b"0000")

    segments = []
    # 100 rapid segments spanning 0..10s out of 1000s (0.01% each -> 1% total)
    for idx in range(100):
        t0 = idx * 0.1
        t1 = t0 + 0.08
        segments.append(
            SimpleNamespace(
                end=t1,
                words=[SimpleNamespace(word=f"w{idx}", start=t0, end=t1, probability=0.9)],
            )
        )
    # Final segment reaching 1000s (ratio == 1.0)
    segments.append(
        SimpleNamespace(
            end=1000.0,
            words=[SimpleNamespace(word="fim", start=999.5, end=1000.0, probability=0.95)],
        )
    )

    class FakeModel:
        def transcribe(self, *args, **kwargs):
            return iter(segments), SimpleNamespace(duration=1000.0, language="pt")

    engine = WhisperTranscriptionEngine(model_size="tiny")
    engine._model = FakeModel()

    emitted = []
    data = engine.transcribe(dummy_audio, on_progress=lambda r, msg: emitted.append((r, msg)))

    assert len(data.words) == 101
    # 100 segments inside 1% window must collapse into <= 2 progress callbacks + final 1.0
    assert len(emitted) <= 3
    assert emitted[-1][0] == 1.0
