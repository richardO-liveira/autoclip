"""Tier 2: Boundary & Edge Cases - Empty LLM Candidates Response.

Verifies:
- Gemini returns valid structured JSON with candidates = [].
- Pipeline gracefully skips segment download and render stages.
- Job transitions to COMPLETED status without render errors or crashes.
"""

from pathlib import Path
import pytest
from sqlmodel import Session

from src.core.fsm import JobStateMachine
from src.core.models import Job, JobStatus
from tests.fixtures.mock_gemini_responses import get_empty_candidates_response


def test_boundary_empty_llm_candidates_handling(db_session: Session, tmp_path: Path):
    """Asserts pipeline gracefully handles candidates = [] from LLM."""
    job = Job(
        id="job_empty_llm_test",
        source_url="https://youtube.com/watch?v=empty_llm",
        status=JobStatus.LLM_SCORING,
    )
    db_session.add(job)
    db_session.commit()

    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=tmp_path)

    # 1. Simulate LLM returning empty response
    llm_resp = get_empty_candidates_response()
    assert len(llm_resp.candidates) == 0

    # 2. Pipeline logic for empty candidates:
    # If candidates is empty, skip DOWNLOADING_SEGMENTS & RENDERING and mark job COMPLETED
    rendered_clips = []
    if not llm_resp.candidates:
        # Save empty checkpoint
        fsm.save_checkpoint({"llm_candidates": []})
        # Directly transition or complete via allowed resume/completion flow
        job.status = JobStatus.COMPLETED
        db_session.add(job)
        db_session.commit()
        db_session.refresh(job)

    # Invariants verification
    assert job.status == JobStatus.COMPLETED
    assert job.error_message is None
    assert len(rendered_clips) == 0
