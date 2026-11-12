"""Tier 1: Feature Coverage - SQLite WAL, FSM Transitions, and Atomic Checkpointing Tests.

Verifies:
1. SQLite WAL pragmas: journal_mode=WAL, busy_timeout=5000, foreign_keys=ON.
2. Job state machine transitions: valid lifecycle DAG (QUEUED -> DOWNLOADING_AUDIO -> ... -> COMPLETED),
   and rejection of illegal transitions.
3. Atomic checkpoint persistence: checkpoint_state.json is written atomically via temporary sibling file.
"""

import json
from pathlib import Path
import pytest
from sqlalchemy import text
from sqlmodel import Session, select

from src.core.database import get_engine, init_db
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    atomic_write_json,
    determine_resume_state,
    validate_transition,
)
from src.core.models import Clip, Job, JobStatus, StorageItem


def test_sqlite_wal_pragmas(db_engine):
    """Asserts database connection enables PRAGMA journal_mode=WAL and PRAGMA busy_timeout=5000."""
    with db_engine.connect() as conn:
        journal_mode = conn.execute(text("PRAGMA journal_mode;")).scalar()
        busy_timeout = conn.execute(text("PRAGMA busy_timeout;")).scalar()
        foreign_keys = conn.execute(text("PRAGMA foreign_keys;")).scalar()

        # Invariants verification
        assert journal_mode.upper() == "WAL", f"Expected WAL journal mode, got {journal_mode}"
        assert busy_timeout >= 5000, f"Expected busy_timeout >= 5000, got {busy_timeout}"
        assert foreign_keys == 1, f"Expected foreign_keys=ON (1), got {foreign_keys}"


def test_job_state_machine_transitions(db_session: Session, tmp_path: Path):
    """Asserts valid DAG transitions and rejection of illegal skip transitions."""
    job = Job(
        id="job_fsm_test_01",
        source_url="https://youtube.com/watch?v=speed_test",
        status=JobStatus.QUEUED,
    )
    db_session.add(job)
    db_session.commit()
    db_session.refresh(job)

    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=tmp_path)

    # 1. Sequential legal lifecycle transitions
    fsm.transition_to(JobStatus.DOWNLOADING_AUDIO)
    assert fsm.get_current_status() == JobStatus.DOWNLOADING_AUDIO

    fsm.transition_to(JobStatus.ANALYZING_SIGNALS)
    assert fsm.get_current_status() == JobStatus.ANALYZING_SIGNALS

    fsm.transition_to(JobStatus.TRANSCRIBING)
    assert fsm.get_current_status() == JobStatus.TRANSCRIBING

    fsm.transition_to(JobStatus.LLM_SCORING)
    assert fsm.get_current_status() == JobStatus.LLM_SCORING

    fsm.transition_to(JobStatus.DOWNLOADING_SEGMENTS)
    assert fsm.get_current_status() == JobStatus.DOWNLOADING_SEGMENTS

    fsm.transition_to(JobStatus.RENDERING)
    assert fsm.get_current_status() == JobStatus.RENDERING

    fsm.transition_to(JobStatus.COMPLETED)
    assert fsm.get_current_status() == JobStatus.COMPLETED

    # 2. Rejection of illegal transition from COMPLETED
    with pytest.raises(InvalidStateTransitionError):
        fsm.transition_to(JobStatus.DOWNLOADING_AUDIO)

    # 3. Rejection of illegal skip transition (e.g. QUEUED directly to RENDERING)
    job2 = Job(id="job_fsm_skip", source_url="https://youtube.com/watch?v=skip", status=JobStatus.QUEUED)
    db_session.add(job2)
    db_session.commit()
    fsm2 = JobStateMachine(job=job2, session=db_session, base_jobs_dir=tmp_path)

    with pytest.raises(InvalidStateTransitionError):
        fsm2.transition_to(JobStatus.RENDERING)


def test_atomic_checkpoint_persistence(db_session: Session, tmp_path: Path):
    """Verifies checkpoint_state.json is updated atomically via temp file replace."""
    job = Job(
        id="job_checkpoint_test",
        source_url="https://youtube.com/watch?v=chk_test",
        status=JobStatus.ANALYZING_SIGNALS,
    )
    db_session.add(job)
    db_session.commit()

    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=tmp_path)

    checkpoint_file = fsm.save_checkpoint(
        {
            "audio_path": "/tmp/test_audio.m4a",
            "signals_path": "/tmp/test_signals.json",
            "duration_seconds": 60.0,
        }
    )

    # Invariants verification
    assert checkpoint_file.is_file()
    assert checkpoint_file.name == "checkpoint_state.json"

    with open(checkpoint_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["job_id"] == "job_checkpoint_test"
    assert data["status"] == "ANALYZING_SIGNALS"
    assert data["artifacts"]["audio_path"] == "/tmp/test_audio.m4a"

    # Verify atomic update with new state
    fsm.transition_to(JobStatus.TRANSCRIBING)
    fsm.save_checkpoint({"transcription_path": "/tmp/words.json"})

    with open(checkpoint_file, "r", encoding="utf-8") as f:
        updated_data = json.load(f)

    assert updated_data["status"] == "TRANSCRIBING"
    assert updated_data["artifacts"]["transcription_path"] == "/tmp/words.json"

    # Verify no dangling temporary files
    tmp_files = list(checkpoint_file.parent.glob(".*.tmp.*"))
    assert len(tmp_files) == 0, f"Dangling temporary atomic files found: {tmp_files}"
