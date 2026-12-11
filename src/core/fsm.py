"""Finite State Machine (FSM), state validation, atomic checkpointing, and resume logic."""

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Union
import uuid

from sqlalchemy import inspect as sa_inspect
from sqlmodel import Session

from src.core.config import get_paths
from src.core.models import Job, JobStatus, utc_now

logger = logging.getLogger(__name__)

_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})
_JOB_ID_REGEX = re.compile(r"\A[A-Za-z0-9_\-]+\Z")
_MAX_CLIP_BASE_ID_LEN = 64


def validate_job_id(job_id: str, jobs_root: Optional[Union[str, Path]] = None) -> str:
    """Validate job_id against path traversal and Windows reserved filenames."""
    if not isinstance(job_id, str) or not _JOB_ID_REGEX.fullmatch(job_id):
        raise ValueError(f"Invalid job_id: '{job_id}'")
    if job_id.upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid reserved Windows job_id: '{job_id}'")
    if jobs_root is not None:
        root_resolved = Path(jobs_root).resolve()
        candidate_dir = (root_resolved / job_id).resolve()
        if not candidate_dir.is_relative_to(root_resolved):
            raise ValueError(f"Path traversal detected for job_id: '{job_id}'")
    return job_id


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
        # COMPLETED is strictly terminal and cannot resume (even to itself).
        if current == JobStatus.COMPLETED:
            raise InvalidStateTransitionError(
                f"Invalid state transition from {current.value} to {target.value} (is_resume={is_resume})"
            )
        # During resume/retry, self-transitions are permitted for non-completed states.
        if current == target:
            return True
        valid_resume_targets = {
            JobStatus.QUEUED,
            JobStatus.DOWNLOADING_AUDIO,
            JobStatus.ANALYZING_SIGNALS,
            JobStatus.TRANSCRIBING,
            JobStatus.LLM_SCORING,
            JobStatus.DOWNLOADING_SEGMENTS,
            JobStatus.RENDERING,
        }
        if current != JobStatus.FAILED:
            valid_resume_targets.add(JobStatus.COMPLETED)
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

def atomic_replace_with_retry(
    src: Union[str, Path],
    dst: Union[str, Path],
    attempts: int = 5,
) -> None:
    """Replace dst with src, retrying on transient Windows file locks (WinError 32)."""
    total_attempts = max(1, int(attempts))
    for attempt in range(total_attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            is_sharing_violation = getattr(exc, "winerror", None) == 32
            if not is_sharing_violation and sys.platform != "win32":
                raise
            if attempt >= total_attempts - 1:
                raise
            delay = 0.2 * (2 ** attempt)
            logger.warning(
                "File lock during os.replace(%s -> %s), retrying in %.1fs: %s",
                src,
                dst,
                delay,
                exc,
            )
            time.sleep(delay)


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

        atomic_replace_with_retry(tmp_path, dest)
        return dest
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


_INCOMPLETE_ARTIFACT_SUFFIXES = (".part", ".part.mp4", ".seg_tmp.mp4", ".ytdl", ".tmp")


def _is_valid_media_artifact(p: Path) -> bool:
    """Return True if p is a non-empty, non-temporary media file."""
    if not p.is_file() or p.stat().st_size <= 0:
        return False
    name_lower = p.name.lower()
    if (
        name_lower.endswith(_INCOMPLETE_ARTIFACT_SUFFIXES)
        or ".seg_tmp" in name_lower
        or ".part." in name_lower
    ):
        return False
    return True


def sanitize_and_dedupe_clip_ids(raw_ids: Sequence[str]) -> List[str]:
    """Sanitize and deduplicate clip IDs deterministically without NTFS collisions."""
    sanitized: List[str] = []
    seen: Set[str] = set()
    for idx, raw_id in enumerate(raw_ids):
        base_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(raw_id or "")).strip("_")
        base_id = base_id[:_MAX_CLIP_BASE_ID_LEN].rstrip("_-") or f"clip_{idx + 1}"
        if base_id.upper() in _WINDOWS_RESERVED_NAMES:
            base_id = f"clip_{base_id}"[:_MAX_CLIP_BASE_ID_LEN]
        safe_id = base_id
        suffix = 2
        while safe_id.lower() in seen:
            suffix_str = f"_{suffix}"
            max_prefix = max(1, _MAX_CLIP_BASE_ID_LEN - len(suffix_str))
            prefix = base_id[:max_prefix].rstrip("_-") or f"c{idx + 1}"
            safe_id = f"{prefix}{suffix_str}"
            suffix += 1
        seen.add(safe_id.lower())
        sanitized.append(safe_id)
    return sanitized


def determine_resume_state(
    job_id: str,
    base_jobs_dir: Optional[Union[str, Path]] = None,
    output_shorts_dir: Optional[Union[str, Path]] = None,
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
    paths = get_paths()
    jobs_root = Path(base_jobs_dir) if base_jobs_dir is not None else paths.jobs_dir
    validate_job_id(job_id, jobs_root=jobs_root)
    shorts_dir = Path(output_shorts_dir) if output_shorts_dir is not None else paths.output_dir
    job_dir = jobs_root / job_id

    # Inspect LLM candidates first if available to determine expected number of renders
    llm_file = job_dir / "llm_candidates.json"
    expected_candidates_count = 0
    raw_candidate_ids: List[str] = []
    if llm_file.is_file() and llm_file.stat().st_size > 0:
        try:
            with open(llm_file, "r", encoding="utf-8") as f:
                llm_data = json.load(f)
                items = llm_data.get("candidates", []) if isinstance(llm_data, dict) else llm_data
                if isinstance(items, list):
                    for idx, item in enumerate(items):
                        if isinstance(item, dict):
                            raw_id = item.get("clip_id")
                            raw_candidate_ids.append(str(raw_id or f"clip_{idx + 1}"))
        except Exception:
            raw_candidate_ids = []
    candidate_ids = sanitize_and_dedupe_clip_ids(raw_candidate_ids) if raw_candidate_ids else []
    expected_candidates_count = len(candidate_ids)

    # 1. Output renders check (only valid when llm_candidates.json defines expected candidates)
    if expected_candidates_count > 0 and candidate_ids:
        matched_ids: Set[str] = set()
        search_dirs: List[Path] = []
        if shorts_dir.is_dir():
            search_dirs.append(shorts_dir)
            for subdir_name in ("approved", "rejected"):
                sub_dir = shorts_dir / subdir_name
                if sub_dir.is_dir():
                    search_dirs.append(sub_dir)

        job_renders_dir = job_dir / "rendered"
        job_renders_root = job_renders_dir.resolve() if job_renders_dir.is_dir() else None

        for cid in candidate_ids:
            prefixed_id = cid if cid.startswith(f"{job_id}_") else f"{job_id}_{cid}"
            matched = False
            for scan_dir in search_dirs:
                scan_root = scan_dir.resolve()
                p = (scan_dir / f"{prefixed_id}.mp4").resolve()
                if p.is_relative_to(scan_root) and _is_valid_media_artifact(p):
                    matched = True
                    break
            if not matched and job_renders_root is not None:
                for cname in (f"{prefixed_id}.mp4", f"{cid}.mp4"):
                    p = (job_renders_dir / cname).resolve()
                    if p.is_relative_to(job_renders_root) and _is_valid_media_artifact(p):
                        matched = True
                        break
            if matched:
                matched_ids.add(cid.lower())

        if matched_ids:
            if len(matched_ids) >= expected_candidates_count:
                return JobStatus.COMPLETED
            # Incomplete renders: resume at RENDERING only if all expected segments exist
            segments_dir = job_dir / "segments"
            if segments_dir.is_dir():
                valid_segments = [
                    p for p in segments_dir.glob("*.mp4")
                    if _is_valid_media_artifact(p)
                ]
                if len(valid_segments) >= expected_candidates_count:
                    return JobStatus.RENDERING
            return JobStatus.DOWNLOADING_SEGMENTS

    # 2. Segments check
    segments_dir = job_dir / "segments"
    if segments_dir.is_dir():
        segments = [
            p for p in segments_dir.glob("*.mp4")
            if _is_valid_media_artifact(p)
        ]
        if segments:
            if expected_candidates_count > 0 and len(segments) < expected_candidates_count:
                return JobStatus.DOWNLOADING_SEGMENTS
            return JobStatus.RENDERING

    # 3. LLM candidates check
    llm_file = job_dir / "llm_candidates.json"
    if llm_file.is_file() and llm_file.stat().st_size > 0:
        try:
            with open(llm_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("candidates", []) if isinstance(data, dict) else data
                if isinstance(items, list) and len(items) > 0:
                    return JobStatus.DOWNLOADING_SEGMENTS
        except Exception:
            pass  # Corrupted JSON, fall back to prior state

    # 4. Transcription words check
    transcription_file = job_dir / "transcription_words.json"
    if transcription_file.is_file() and transcription_file.stat().st_size > 0:
        try:
            with open(transcription_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                words = data.get("words", []) if isinstance(data, dict) else data
                if isinstance(words, list) and len(words) > 0:
                    return JobStatus.LLM_SCORING
        except Exception:
            pass

    # 5. Normalized signals check
    signals_file = job_dir / "signals_normalized.json"
    if signals_file.is_file() and signals_file.stat().st_size > 0:
        try:
            with open(signals_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                sigs = data.get("signals", []) if isinstance(data, dict) else data
                if isinstance(sigs, list) and len(sigs) > 0:
                    return JobStatus.TRANSCRIBING
        except Exception:
            pass

    # 6. Audio file check
    for ext in ("m4a", "wav", "mp3", "aac", "opus"):
        audio_file = job_dir / f"audio.{ext}"
        if audio_file.is_file() and audio_file.stat().st_size > 1000:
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
        base_jobs_dir: Optional[Union[str, Path]] = None,
    ):
        self.job = job
        self.session = session
        self.base_jobs_dir = (
            Path(base_jobs_dir) if base_jobs_dir is not None else get_paths().jobs_dir
        )
        validate_job_id(self.job.id, jobs_root=self.base_jobs_dir)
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
        identity = sa_inspect(self.job).identity
        job_id = identity[0] if identity else None
        try:
            if job_id is None:
                job_id = self.job.id
            current_status = self.job.status
        except Exception:
            self.session.rollback()
            if job_id is None:
                raise
            refreshed = self.session.get(Job, job_id)
            if refreshed is not None:
                self.job = refreshed
            current_status = self.job.status

        if current_status == JobStatus.FAILED:
            return self.job.status

        validate_transition(current_status, JobStatus.FAILED)

        def _apply_fail(target_job: Job) -> None:
            target_job.status = JobStatus.FAILED
            target_job.error_message = error_message
            target_job.retry_count += 1
            target_job.updated_at = utc_now()

        _apply_fail(self.job)
        try:
            self.session.add(self.job)
            self.session.commit()
            self.session.refresh(self.job)
        except Exception:
            self.session.rollback()
            if job_id is None:
                raise
            db_job = self.session.get(Job, job_id)
            if db_job is None:
                raise
            if db_job.status == JobStatus.FAILED:
                self.job = db_job
                return self.job.status
            validate_transition(db_job.status, JobStatus.FAILED)
            _apply_fail(db_job)
            self.session.add(db_job)
            self.session.commit()
            self.session.refresh(db_job)
            self.job = db_job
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
        merged_artifacts: Dict[str, Any] = {}
        if checkpoint_file.is_file():
            try:
                existing_data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
                if isinstance(existing_data, dict) and isinstance(existing_data.get("artifacts"), dict):
                    merged_artifacts.update(existing_data["artifacts"])
            except (OSError, ValueError, TypeError):
                pass
        for key in ("audio_path", "signals_path", "transcription_path", "duration_seconds"):
            val = getattr(self.job, key, None)
            if val is not None:
                merged_artifacts[key] = val
        merged_artifacts.update(artifacts_dict)

        payload = {
            "job_id": self.job.id,
            "status": self.job.status.value,
            "retry_count": self.job.retry_count,
            "updated_at": self.job.updated_at.isoformat(),
            "artifacts": merged_artifacts,
        }
        return atomic_write_json(checkpoint_file, payload)
