"""Tier 4: E2E Workload Scenarios - Crash Recovery & Idempotent Resume Tests.

Verifies:
- Simulated abrupt termination (SIGKILL) during RENDERING stage.
- Resume mechanism inspects disk artifacts and checkpoint_state.json.
- Pipeline detects existing audio.m4a, signals_normalized.json, and transcription_words.json.
- Skips redundant downloading, signal processing, and transcription.
- Resumes directly at RENDERING stage and completes idempotently without data corruption.
"""

import json
from pathlib import Path
import pytest
from sqlmodel import Session

from src.core.fsm import JobStateMachine, determine_resume_state
from src.core.models import Job, JobStatus


def test_e2e_crash_resume_recovery_skips_prior_stages(db_session: Session, tmp_path: Path):
    """Asserts pipeline resumes directly from interrupted RENDERING stage, preserving prior artifacts."""
    job_id = "job_crash_resume_01"
    jobs_base_dir = tmp_path / "jobs"
    job_dir = jobs_base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    shorts_dir = tmp_path / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Populate prior stage artifacts on disk
    audio_file = job_dir / "audio.m4a"
    audio_file.write_bytes(b"\x00" * 1024)

    signals_file = job_dir / "signals_normalized.json"
    signals_file.write_text('{"video_id": "test", "signals": [{"composite_hype_score": 0.9}]}', encoding="utf-8")

    trans_file = job_dir / "transcription_words.json"
    trans_file.write_text('{"language": "en", "words": [{"word": "TEST", "start": 1.0, "end": 2.0}]}', encoding="utf-8")

    # Segment downloaded before crash
    segments_dir = job_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    raw_segment = segments_dir / "clip_01.mp4"
    raw_segment.write_bytes(b"\x00" * 4096)

    # 2. Simulate Job record in DB left in RENDERING state at crash
    job = Job(
        id=job_id,
        source_url="https://youtube.com/watch?v=crash_sim",
        status=JobStatus.RENDERING,
        audio_path=str(audio_file),
        signals_path=str(signals_file),
        transcription_path=str(trans_file),
    )
    db_session.add(job)
    db_session.commit()

    # 3. Invoke determine_resume_state
    detected_resume_state = determine_resume_state(
        job_id=job_id,
        base_jobs_dir=jobs_base_dir,
        output_shorts_dir=shorts_dir,
    )

    # Invariants verification:
    # Segments are already present, so pipeline can resume directly at RENDERING
    assert detected_resume_state == JobStatus.RENDERING, (
        f"Expected resume state RENDERING, got {detected_resume_state}"
    )

    # 4. Resume execution
    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=jobs_base_dir)
    fsm.transition_to(detected_resume_state, is_resume=True)

    # Verify prior artifacts remain intact
    assert audio_file.is_file(), "Audio artifact was unexpectedly removed during resume"
    assert signals_file.is_file(), "Signals artifact was unexpectedly removed during resume"
    assert trans_file.is_file(), "Transcription artifact was unexpectedly removed during resume"
    assert raw_segment.is_file(), "Downloaded segment was unexpectedly removed during resume"

    # Complete render and finish job
    final_short = shorts_dir / f"{job_id}_clip_01.mp4"
    final_short.write_bytes(b"\x00" * 8192)

    fsm.transition_to(JobStatus.COMPLETED)
    assert job.status == JobStatus.COMPLETED

    # Verify second resume call on finished job detects COMPLETED
    completed_resume_state = determine_resume_state(
        job_id=job_id,
        base_jobs_dir=jobs_base_dir,
        output_shorts_dir=shorts_dir,
    )
    assert completed_resume_state == JobStatus.COMPLETED
