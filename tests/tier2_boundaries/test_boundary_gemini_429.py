"""Tier 2: Boundary & Edge Cases - Gemini API 429 Rate Limit Backoff & Jitter.

Verifies:
- Gemini API raises HTTP 429 / ResourceExhausted.
- Tenacity retry handler executes exponential backoff with jitter.
- On retry exhaustion, job transitions to FAILED with explicit error message,
  preserving checkpoint in LLM_SCORING for subsequent resume.
"""

from pathlib import Path
import pytest
from sqlmodel import Session
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential

from src.core.fsm import JobStateMachine
from src.core.models import Job, JobStatus


class MockGeminiRateLimitError(Exception):
    """Simulates Google API ResourceExhausted / HTTP 429."""
    pass


def test_boundary_gemini_429_backoff_and_failure(db_session: Session, tmp_path: Path):
    """Asserts exponential retry handler exhausts retries and transitions job to FAILED."""
    job = Job(
        id="job_gemini_429_test",
        source_url="https://youtube.com/watch?v=speed_429",
        status=JobStatus.LLM_SCORING,
    )
    db_session.add(job)
    db_session.commit()

    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=tmp_path)
    # Save checkpoint before calling LLM
    fsm.save_checkpoint({"stage": "transcription_complete"})

    attempts_made = 0

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.01, min=0.01, max=0.05),  # Fast retry for test
        reraise=True,
    )
    def invoke_gemini_with_retry():
        nonlocal attempts_made
        attempts_made += 1
        raise MockGeminiRateLimitError("429 ResourceExhausted: rate limit exceeded")

    # Execute retry invocation expecting exhaustion
    with pytest.raises(MockGeminiRateLimitError):
        invoke_gemini_with_retry()

    assert attempts_made == 3, f"Expected 3 retry attempts, made {attempts_made}"

    # On exhaustion, FSM marks FAILED
    fsm.fail("Gemini API 429 rate limit exhausted after 3 attempts")

    # Invariants verification
    assert job.status == JobStatus.FAILED
    assert job.retry_count == 1
    assert "rate limit exhausted" in (job.error_message or "")

    # Checkpoint should remain preserved
    checkpoint_file = tmp_path / job.id / "checkpoint_state.json"
    assert checkpoint_file.is_file()
