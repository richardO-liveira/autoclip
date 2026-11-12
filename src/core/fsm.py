"""Finite State Machine (FSM), state validation, atomic checkpointing, and resume logic."""

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Set, Union
import uuid

from sqlmodel import Session

from src.core.models import Job, JobStatus, utc_now


# ============================================================================
# Exceptions
# ============================================================================

class FSMError(Exception):
    """Base exception for Finite State Machine operations."""
    pass


class InvalidStateTransitionError(FSMError):
    """Raised when an illegal lifecycle state transition is attempted."""
    pass


# ============================================================================
# State Transition Graph
# ============================================================================

LEGAL_TRANSITIONS: Dict[JobStatus, Set[JobStatus]] = {
    JobStatus.QUEUED: {
        JobStatus.DOWNLOADING_AUDIO,
        JobStatus.FAILED,
    },
    JobStatus.DOWNLOADING_AUDIO: {
        JobStatus.ANALYZING_SIGNALS,
        JobStatus.FAILED,
    },
    JobStatus.ANALYZING_SIGNALS: {
        JobStatus.TRANSCRIBING,
        JobStatus.FAILED,
    },
    JobStatus.TRANSCRIBING: {
        JobStatus.LLM_SCORING,
        JobStatus.FAILED,
    },
    JobStatus.LLM_SCORING: {
        JobStatus.DOWNLOADING_SEGMENTS,
        JobStatus.FAILED,
    },
    JobStatus.DOWNLOADING_SEGMENTS: {
        JobStatus.RENDERING,
        JobStatus.FAILED,
    },
    JobStatus.RENDERING: {
        JobStatus.COMPLETED,
        JobStatus.FAILED,
    },
    JobStatus.COMPLETED: set(),  # Terminal success state
    JobStatus.FAILED: set(),     # Terminal failure state without explicit resume
}


def validate_transition(
    current: JobStatus,
    target: JobStatus,
    is_resume: bool = False,
) -> bool:
    """Validate whether transitioning from current to target state is allowed.

    Args:
        current: Current JobStatus.
        target: Destination JobStatus.
        is_resume: Whether this transition is part of a crash recovery or retry resume.

    Returns:
        True if transition is legal.

    Raises:
        InvalidStateTransitionError: If the transition violates pipeline constraints.
    """
    if is_resume:
        # During resume/retry, self-transitions are permitted
        if current == target:
            return True
        # Resuming from FAILED or recovering from an interrupted state to any valid state
        valid_resume_targets = {
            JobStatus.QUEUED,
            JobStatus.DOWNLOADING_AUDIO,
            JobStatus.ANALYZING_SIGNALS,
            JobStatus.TRANSCRIBING,
            JobStatus.LLM_SCORING,
            JobStatus.DOWNLOADING_SEGMENTS,
            JobStatus.RENDERING,
            JobStatus.COMPLETED,
        }
        if target in valid_resume_targets:
            return True

    allowed = LEGAL_TRANSITIONS.get(current, set())
    if target in allowed:
        return True

    raise InvalidStateTransitionError(
        f"Invalid state transition from {current.value if hasattr(current, 'value') else current} "
        f"to {target.value if hasattr(target, 'value') else target} (is_resume={is_resume})"
    )


# ============================================================================
# Atomic Checkpointing & File Operations
# ============================================================================

def atomic_write_json(file_path: Union[str, Path], data: Any) -> Path:
    """Atomically write JSON data using a temporary sibling file, fsync, and atomic rename.

    Args:
        file_path: Final destination path.
        data: Serialisable Python structure or Pydantic model.

    Returns:
        Path to the written file.
    """
    dest = Path(file_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Use sibling temp file on the same filesystem for atomic os.replace
    tmp_path = dest.parent / f".{dest.name}.tmp.{uuid.uuid4().hex}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            if hasattr(data, "model_dump_json"):
                f.write(data.model_dump_json(indent=2))
            elif hasattr(data, "model_dump"):
                f.write(json.dumps(data.model_dump(), indent=2, default=str))
            else:
                f.write(json.dumps(data, indent=2, default=str))
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_path, dest)
        return dest
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def determine_resume_state(
    job_id: str,
    base_jobs_dir: Union[str, Path] = "/home/antigravity/storage/jobs",
    output_shorts_dir: Union[str, Path] = "/home/antigravity/output/shorts",
) -> JobStatus:
    """Inspect disk artifacts to determine the appropriate resume state for a job.

    Checks backwards from pipeline end:
    - Output renders in shorts dir or job dir -> COMPLETED
    - Segments directory with downloaded clips -> RENDERING
    - llm_candidates.json with valid candidates -> DOWNLOADING_SEGMENTS
    - transcription_words.json with valid words -> LLM_SCORING
    - signals_normalized.json with valid signals -> TRANSCRIBING
    - audio.m4a (or audio.*) with valid size -> ANALYZING_SIGNALS
    - Otherwise -> QUEUED

    Args:
        job_id: Pipeline job ID.
        base_jobs_dir: Base directory holding per-job scratch artifacts.
        output_shorts_dir: Directory holding finalized shorts.

    Returns:
        The JobStatus where the job can safely resume execution.
    """
    job_dir = Path(base_jobs_dir) / job_id
    shorts_dir = Path(output_shorts_dir)

    # Inspect LLM candidates first if available to determine expected number of renders
    llm_file = job_dir / "llm_candidates.json"
    expected_candidates_count = 0
    candidate_ids = []
    if llm_file.is_file() and llm_file.stat().st_size > 0:
        try:
            with open(llm_file, "r", encoding="utf-8") as f:
                llm_data = json.load(f)
                items = llm_data.get("candidates", []) if isinstance(llm_data, dict) else llm_data
                if isinstance(items, list):
                    expected_candidates_count = len(items)
                    for item in items:
                        if isinstance(item, dict) and "clip_id" in item:
                            candidate_ids.append(str(item["clip_id"]))
        except Exception:
            pass

    # 1. Output renders check
    renders = set()
    if shorts_dir.is_dir():
        for p in shorts_dir.glob(f"{job_id}*.mp4"):
            if p.is_file() and p.stat().st_size > 0:
                renders.add(p.name)
        # Check also un-prefixed candidate_ids in shorts_dir (MÉDIO-07 alignment)
        for cid in candidate_ids:
            p = shorts_dir / f"{cid}.mp4"
            if p.is_file() and p.stat().st_size > 0:
                renders.add(p.name)

    job_renders_dir = job_dir / "rendered"
    if job_renders_dir.is_dir():
        for p in job_renders_dir.glob("*.mp4"):
            if p.is_file() and p.stat().st_size > 0:
                renders.add(p.name)

    if renders:
        if expected_candidates_count > 0:
            if len(renders) >= expected_candidates_count:
                return JobStatus.COMPLETED
            # Incomplete renders: resume at RENDERING if segments exist, else DOWNLOADING_SEGMENTS
            segments_dir = job_dir / "segments"
            if segments_dir.is_dir() and any(p.is_file() and p.stat().st_size > 0 for p in segments_dir.glob("*.mp4")):
                return JobStatus.RENDERING
            return JobStatus.DOWNLOADING_SEGMENTS
        else:
            return JobStatus.COMPLETED

    # 2. Segments check
    segments_dir = job_dir / "segments"
    if segments_dir.is_dir():
        segments = [
            p for p in segments_dir.glob("*.mp4")
            if p.is_file() and p.stat().st_size > 0
        ]
        if segments:
            return JobStatus.RENDERING

    # 3. LLM candidates check
    llm_file = job_dir / "llm_candidates.json"
    if llm_file.is_file() and llm_file.stat().st_size > 0:
        try:
            with open(llm_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, (dict, list)) and len(data) > 0:
                    return JobStatus.DOWNLOADING_SEGMENTS
        except Exception:
            pass  # Corrupted JSON, fall back to prior state

    # 4. Transcription words check
    transcription_file = job_dir / "transcription_words.json"
    if transcription_file.is_file() and transcription_file.stat().st_size > 0:
        try:
            with open(transcription_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, (dict, list)) and len(data) > 0:
                    return JobStatus.LLM_SCORING
        except Exception:
            pass

    # 5. Normalized signals check
    signals_file = job_dir / "signals_normalized.json"
    if signals_file.is_file() and signals_file.stat().st_size > 0:
        try:
            with open(signals_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, (dict, list)) and len(data) > 0:
                    return JobStatus.TRANSCRIBING
        except Exception:
            pass

    # 6. Audio file check
    for ext in ("m4a", "wav", "mp3", "aac", "opus"):
        audio_file = job_dir / f"audio.{ext}"
        if audio_file.is_file() and audio_file.stat().st_size > 0:
            return JobStatus.ANALYZING_SIGNALS

    # 7. Default initial state
    return JobStatus.QUEUED


# ============================================================================
# Job State Machine
# ============================================================================

class JobStateMachine:
    """Manages transactional state transitions and checkpoints for a Job."""

    def __init__(
        self,
        job: Job,
        session: Session,
        base_jobs_dir: Union[str, Path] = "/home/antigravity/storage/jobs",
    ):
        self.job = job
        self.session = session
        self.base_jobs_dir = Path(base_jobs_dir)
        self.job_dir = self.base_jobs_dir / self.job.id

    def get_current_status(self) -> JobStatus:
        """Return the current JobStatus."""
        return self.job.status

    @property
    def can_retry(self) -> bool:
        """Check whether the job has remaining retry attempts."""
        return self.job.retry_count < self.job.max_retries

    def transition_to(
        self,
        target_state: JobStatus,
        is_resume: bool = False,
    ) -> JobStatus:
        """Transition job to the target state with validation.

        Args:
            target_state: The new state to transition to.
            is_resume: Whether this transition is part of resume recovery.

        Returns:
            The new JobStatus.
        """
        validate_transition(self.job.status, target_state, is_resume=is_resume)
        self.job.status = target_state
        self.job.updated_at = utc_now()
        if target_state != JobStatus.FAILED:
            self.job.error_message = None

        self.session.add(self.job)
        self.session.commit()
        self.session.refresh(self.job)
        return self.job.status

    def fail(self, error_message: str) -> JobStatus:
        """Transition job to FAILED, record error, and increment retry count."""
        if self.job.status == JobStatus.FAILED:
            return self.job.status

        validate_transition(self.job.status, JobStatus.FAILED)
        self.job.status = JobStatus.FAILED
        self.job.error_message = error_message
        self.job.retry_count += 1
        self.job.updated_at = utc_now()

        self.session.add(self.job)
        self.session.commit()
        self.session.refresh(self.job)
        return self.job.status

    def save_checkpoint(self, artifacts_dict: Dict[str, Any]) -> Path:
        """Update DB job record paths and write checkpoint_state.json atomically."""
        for key in ("audio_path", "signals_path", "transcription_path", "duration_seconds"):
            if key in artifacts_dict and artifacts_dict[key] is not None:
                setattr(self.job, key, artifacts_dict[key])

        self.job.updated_at = utc_now()
        self.session.add(self.job)
        self.session.commit()
        self.session.refresh(self.job)

        self.job_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_file = self.job_dir / "checkpoint_state.json"
        payload = {
            "job_id": self.job.id,
            "status": self.job.status.value,
            "retry_count": self.job.retry_count,
            "updated_at": self.job.updated_at.isoformat(),
            "artifacts": artifacts_dict,
        }
        return atomic_write_json(checkpoint_file, payload)
