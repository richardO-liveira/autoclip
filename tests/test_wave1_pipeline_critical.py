"""Regression tests for Wave 1 critical pipeline & storage fixes."""

import json
from pathlib import Path

import pytest
from sqlmodel import Session, SQLModel, create_engine

from src.core.models import (
    Job,
    JobStatus,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.storage import cleanup_job_transient_files, mark_job_artifacts_deletable
from src.pipeline import AutoClipPipeline


def _make_memory_session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    return Session(engine)


def test_cleanup_preserves_worker_events_jsonl(tmp_path: Path) -> None:
    """cleanup_job_transient_files and mark_job_artifacts_deletable must not unlink worker_events.jsonl."""
    jobs_dir = tmp_path / "jobs"
    job_id = "job_events_keep"
    job_dir = jobs_dir / job_id
    temp_dir = job_dir / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    transient_file = temp_dir / "scratch.ass"
    transient_file.write_text("dummy", encoding="utf-8")
    events_file = job_dir / "worker_events.jsonl"
    events_file.write_text('{"type":"log","message":"ok"}\n', encoding="utf-8")

    removed = cleanup_job_transient_files(job_id, base_jobs_dir=jobs_dir)
    assert removed == 1
    assert not transient_file.exists()
    assert events_file.is_file()

    with _make_memory_session() as session:
        job = Job(id=job_id, source_url="https://example.com/v", platform=PlatformType.YOUTUBE)
        session.add(job)
        session.commit()
        mark_job_artifacts_deletable(session, job_id, base_jobs_dir=jobs_dir)
        assert events_file.is_file()


def test_empty_llm_candidates_cache_is_invalidated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_stage_llm_scoring must discard an empty llm_candidates.json cache and regenerate candidates."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    jobs_dir = tmp_path / "jobs"
    out_dir = tmp_path / "shorts"
    job_id = "job_empty_cache"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Empty candidates dict (> 10 bytes) that previously bypassed size check
    cache_file = job_dir / "llm_candidates.json"
    cache_file.write_text(json.dumps({"candidates": []}), encoding="utf-8")

    with _make_memory_session() as session:
        job = Job(
            id=job_id,
            source_url=str(tmp_path / "local.mp4"),
            platform=PlatformType.LOCAL,
            status=JobStatus.TRANSCRIBING,
            duration_seconds=30.0,
        )
        session.add(job)
        session.commit()

        pipeline = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=out_dir,
        )
        signals = SignalsData(
            video_id=job_id,
            duration_seconds=30.0,
            signals=[
                NormalizedSignalPoint(
                    timestamp=15.0,
                    audio_rms_db=-10.0,
                    vad_probability=0.9,
                    heatmap_intensity=0.8,
                    composite_hype_score=0.9,
                )
            ],
        )
        trans = TranscriptionData(
            language="pt",
            duration_seconds=30.0,
            words=[TranscriptionWord(word="teste", start=14.0, end=15.0)],
        )

        candidates = pipeline._stage_llm_scoring(trans, signals, max_clips=1)
        assert len(candidates) >= 1


def test_stage_download_and_render_raises_when_no_shorts_rendered(tmp_path: Path) -> None:
    """_stage_download_and_render must raise RuntimeError if 0 shorts are produced."""
    jobs_dir = tmp_path / "jobs"
    out_dir = tmp_path / "shorts"
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"\x00" * 2048)

    with _make_memory_session() as session:
        job = Job(
            id="job_no_renders",
            source_url=str(local_vid),
            platform=PlatformType.LOCAL,
            status=JobStatus.LLM_SCORING,
            duration_seconds=30.0,
        )
        session.add(job)
        session.commit()

        pipeline = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=out_dir,
        )
        trans = TranscriptionData(language="pt", duration_seconds=30.0, words=[])
        with pytest.raises(RuntimeError, match="Nenhum clipe"):
            pipeline._stage_download_and_render([], trans)
