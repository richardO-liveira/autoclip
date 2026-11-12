"""End-to-End Test for AutoClipPipeline Orchestrator."""

from pathlib import Path
import pytest
from sqlmodel import Session, select

from src.core.database import get_engine, get_session, init_db
from src.core.models import Clip, ClipCandidate, ClipStatus, Job, JobStatus, ViralClipsResponse
from src.pipeline import AutoClipPipeline
from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream
from tests.fixtures.mock_gemini_responses import get_valid_speed_response
from tests.validators.shorts_validator import ShortsValidator


def test_autoclip_pipeline_orchestration(tmp_path: Path, monkeypatch):
    """Asserts AutoClipPipeline executes all stages and produces valid 9:16 Shorts."""
    # 1. Setup isolated database and directories
    db_file = tmp_path / "test_pipeline.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    jobs_dir = tmp_path / "jobs"
    output_shorts_dir = tmp_path / "output_shorts"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    output_shorts_dir.mkdir(parents=True, exist_ok=True)

    # 2. Create synthetic stream file
    synthetic_stream = tmp_path / "test_stream.mp4"
    generate_synthetic_stream(
        output_path=synthetic_stream,
        duration=25.0,
        fps=30,
        facecam_box=(1440, 600, 480, 480),
        scream_spikes=[(15.0, 18.0)],
        baseline_db=-22.0,
        speech_db=-14.0,
        scream_db=-4.0,
    )
    assert synthetic_stream.is_file()

    # 3. Mock Gemini analyze_stream to return deterministic candidate
    def mock_analyze_stream(self, words, signals, preset, **kwargs):
        return [
            ClipCandidate(
                clip_id="test_pipeline_clip_01",
                start_time=5.0,
                end_time=22.0,
                virality_score=95.0,
                hook_strength=90.0,
                suggested_title_overlay="SPEED UNREAL MOMENT!",
                caption_text="IShowSpeed goes crazy!",
                hashtags=["#Speed", "#Shorts", "#Viral"],
                reasoning="High energy reaction with scream spike.",
            )
        ]

    from src.llm_engine.gemini_client import GeminiScoringClient
    monkeypatch.setattr(GeminiScoringClient, "analyze_stream", mock_analyze_stream)

    # 4. Enqueue Job
    job_id = "job_test_orch_01"
    with get_session(engine) as session:
        job = Job(
            id=job_id,
            source_url=str(synthetic_stream),
            creator_preset_id="ishowspeed",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

        pipeline = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=output_shorts_dir,
            whisper_model="base.en",
        )

        rendered_shorts = pipeline.run(max_clips=1)

    # 5. Assertions
    assert len(rendered_shorts) == 1
    short_path = rendered_shorts[0]
    assert short_path.is_file()
    assert short_path.stat().st_size > 10000

    # Validate output using ShortsValidator
    validator = ShortsValidator()
    report = validator.validate_short(short_path, check_file_size=False)
    assert report.is_valid, f"Short failed validation: {report.errors}"

    # Verify DB state
    with get_session(engine) as session:
        completed_job = session.exec(select(Job).where(Job.id == job_id)).one()
        assert completed_job.status == JobStatus.COMPLETED
        assert completed_job.audio_path is not None
        assert completed_job.signals_path is not None
        assert completed_job.transcription_path is not None

        clips = session.exec(select(Clip).where(Clip.job_id == job_id)).all()
        assert len(clips) == 1
        assert clips[0].status == ClipStatus.RENDERED
        assert clips[0].rendered_path == str(short_path)
