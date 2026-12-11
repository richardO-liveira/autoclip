"""Storage manager, disk watermark checks, artifact tracking, and FIFO garbage collection."""

from datetime import datetime
import logging
import os
from pathlib import Path
import shutil
from typing import Callable, List, NamedTuple, Optional, Union
import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import ObjectDeletedError, StaleDataError
from sqlmodel import Session, select

from src.core.config import get_paths
from src.core.fsm import validate_job_id
from src.core.models import StorageItem, utc_now

logger = logging.getLogger(__name__)


# ============================================================================
# Exceptions & Types
# ============================================================================

class StorageProtectionError(Exception):
    """Raised when an illegal deletion of a protected artifact is attempted."""
    pass


class DiskUsage(NamedTuple):
    """Disk space metrics."""
    total: int
    used: int
    free: int
    percent_used: float


# ============================================================================
# Disk Usage & Watermarks
# ============================================================================

def get_disk_usage(path: Optional[Union[str, Path]] = None) -> DiskUsage:
    """Query filesystem total, used, free bytes, and utilization percentage."""
    target_path = Path(path if path is not None else get_paths().data_dir).resolve()
    # If the target path doesn't exist yet, inspect its existing parent
    while not target_path.exists() and target_path.parent != target_path:
        target_path = target_path.parent

    total, used, free = shutil.disk_usage(target_path)
    percent_used = (used / total) if total > 0 else 0.0
    return DiskUsage(total=total, used=used, free=free, percent_used=percent_used)


def is_watermark_exceeded(
    path: Optional[Union[str, Path]] = None,
    threshold: float = 0.85,
    disk_usage_fn: Optional[Callable[[Union[str, Path]], DiskUsage]] = None,
) -> bool:
    """Check whether disk utilization exceeds the high-watermark threshold (e.g. 85%)."""
    target = path if path is not None else get_paths().data_dir
    usage = (disk_usage_fn or get_disk_usage)(target)
    return usage.percent_used > threshold


# ============================================================================
# Artifact Registration & Safety Asserts
# ============================================================================

PROTECTED_ITEM_TYPES = {
    "final_render",
    "signals_json",
    "transcription_json",
    "llm_json",
    "checkpoint",
}


def _is_path_under(path: Path, parent: Path) -> bool:
    """Return True if path is under parent, normalizing case on Windows."""
    if os.name == "nt":
        return Path(os.path.normcase(str(path))).is_relative_to(Path(os.path.normcase(str(parent))))
    return path.is_relative_to(parent)


def _is_final_render_path(file_path: Union[str, Path], item_type: str) -> bool:
    """Return True if an artifact represents an immutable finalized render."""
    if item_type == "final_render":
        return True
    norm_path = str(file_path).replace("\\", "/").lower()
    if "/output/shorts/" in norm_path or "/output_shorts/" in norm_path:
        return True
    try:
        paths = get_paths()
        resolved = Path(file_path).resolve()
        jobs_dir = paths.jobs_dir.resolve()
        if item_type in ("temp_audio", "raw_segment", "temp_work") and _is_path_under(resolved, jobs_dir):
            return False
        out_dir = paths.output_dir.resolve()
        if _is_path_under(resolved, out_dir):
            return True
    except (OSError, ValueError):
        pass
    return False


def _is_protected_metadata_file(file_path: Union[str, Path]) -> bool:
    """Return True if file_path is a protected JSON metadata file (.json, excluding .jsonl logs)."""
    return str(file_path).lower().endswith(".json")


def assert_safe_for_deletion(
    file_path: Union[str, Path],
    item_type: str,
    can_delete: bool,
) -> None:
    """Enforce strict protection rules for artifacts before unlinking.

    Raises:
        StorageProtectionError: If artifact is marked non-deletable, is a final render,
                               or is a metadata JSON file.
    """
    # Rule 1: must be explicitly marked deletable
    if not can_delete:
        raise StorageProtectionError(
            f"Cannot delete protected item {file_path}: can_delete flag is False"
        )

    # Rule 2: Final renders are strictly immutable
    if _is_final_render_path(file_path, item_type):
        raise StorageProtectionError(
            f"Cannot delete final render {file_path}: final renders are protected"
        )

    # Rule 3: JSON metadata files are strictly preserved
    if item_type in PROTECTED_ITEM_TYPES or _is_protected_metadata_file(file_path) or "json" in item_type.lower():
        raise StorageProtectionError(
            f"Cannot delete metadata item {file_path}: JSON metadata files are protected"
        )


def register_storage_item(
    session: Session,
    job_id: str,
    file_path: Union[str, Path],
    item_type: str,
    can_delete: bool = False,
    commit: bool = True,
) -> StorageItem:
    """Register an artifact path in the database for tracking and lifecycle management."""
    abs_path = str(Path(file_path).resolve())
    size = os.path.getsize(abs_path) if os.path.exists(abs_path) else 0

    def _finish(obj: StorageItem) -> StorageItem:
        if commit:
            session.commit()
            session.refresh(obj)
        else:
            session.flush()
        return obj

    # Check for existing item with this file path
    existing = session.exec(
        select(StorageItem).where(StorageItem.file_path == abs_path)
    ).first()
    if existing:
        existing.job_id = job_id
        existing.size_bytes = size
        existing.item_type = item_type
        existing.can_delete = can_delete
        session.add(existing)
        return _finish(existing)

    item = StorageItem(
        id=str(uuid.uuid4()),
        job_id=job_id,
        file_path=abs_path,
        item_type=item_type,
        size_bytes=size,
        can_delete=can_delete,
        created_at=utc_now(),
    )
    try:
        with session.begin_nested():
            session.add(item)
            session.flush()
        return _finish(item)
    except IntegrityError:
        existing = session.exec(
            select(StorageItem).where(StorageItem.file_path == abs_path)
        ).first()
        if existing is None:
            raise
        existing.job_id = job_id
        existing.size_bytes = size
        existing.item_type = item_type
        existing.can_delete = can_delete
        session.add(existing)
        return _finish(existing)


def cleanup_job_transient_files(
    job_id: str,
    base_jobs_dir: Optional[Union[str, Path]] = None,
) -> int:
    """Remove transient files under jobs/<job_id>/temp/* and worker_events.jsonl safely.

    Strictly preserves finalized renders and JSON metadata (.json) files.
    """
    jobs_root = Path(base_jobs_dir) if base_jobs_dir is not None else get_paths().jobs_dir
    validate_job_id(job_id, jobs_root=jobs_root)
    job_dir = jobs_root / job_id
    if not job_dir.is_dir():
        return 0

    removed = 0
    temp_dir = job_dir / "temp"
    if temp_dir.is_dir():
        entries = sorted(temp_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        for entry in entries:
            if entry.is_file():
                if _is_final_render_path(entry, "temp_work") or _is_protected_metadata_file(entry):
                    continue
                try:
                    entry.unlink(missing_ok=True)
                    removed += 1
                except OSError as exc:
                    logger.debug("Could not remove transient file %s: %s", entry, exc)
            elif entry.is_dir():
                try:
                    entry.rmdir()
                except OSError:
                    pass

    events_file = job_dir / "worker_events.jsonl"
    # Note: worker_events.jsonl is owned and cleaned up by JobRunner after proc.wait()
    # so fallback protocol reading is never truncated mid-flight.
    _ = events_file

    return removed


def mark_job_artifacts_deletable(
    session: Session,
    job_id: str,
    base_jobs_dir: Optional[Union[str, Path]] = None,
) -> List[StorageItem]:
    """Mark transient artifacts (temp audio, raw segments) as deletable and clean transient files.

    Protected artifacts (final renders, JSON metadata) are untouched.
    """
    items = session.exec(
        select(StorageItem).where(StorageItem.job_id == job_id)
    ).all()

    marked: List[StorageItem] = []
    inferred_jobs_dirs: set[Path] = set()
    for item in items:
        # Check if item type is transient
        is_transient = item.item_type in ("temp_audio", "raw_segment", "temp_work")
        is_json = _is_protected_metadata_file(item.file_path) or "json" in item.item_type.lower()
        is_render = _is_final_render_path(item.file_path, item.item_type)

        p = Path(item.file_path)
        for parent in p.parents:
            if parent.name == job_id and parent.parent != parent:
                inferred_jobs_dirs.add(parent.parent)
                break

        if is_transient and not is_json and not is_render:
            item.can_delete = True
            session.add(item)
            marked.append(item)

    session.commit()
    for item in marked:
        session.refresh(item)

    target_jobs_dirs = (
        {Path(base_jobs_dir)}
        if base_jobs_dir is not None
        else ({get_paths().jobs_dir} | inferred_jobs_dirs)
    )
    for jobs_root in target_jobs_dirs:
        try:
            cleanup_job_transient_files(job_id, base_jobs_dir=jobs_root)
        except Exception as exc:
            logger.debug("Transient cleanup failed for job %s in %s: %s", job_id, jobs_root, exc)

    return marked


# ============================================================================
# FIFO Garbage Collection
# ============================================================================

def prune_fifo(
    session: Session,
    base_path: Optional[Union[str, Path]] = None,
    threshold: float = 0.85,
    target_watermark: Optional[float] = None,
    disk_usage_fn: Optional[Callable[[Union[str, Path]], DiskUsage]] = None,
    exclude_job_id: Optional[str] = None,
) -> int:
    """Prune deletable artifacts in FIFO order (oldest first) when disk watermark is exceeded.

    Args:
        session: Active database session.
        base_path: Filesystem path to monitor for capacity.
        threshold: Trigger watermark percentage (e.g. 0.85 for 85%).
        target_watermark: Target watermark percentage to prune down to (defaults to max(0.0, threshold - 0.05)).
        disk_usage_fn: Optional custom disk usage provider for testing.
        exclude_job_id: Optional job ID whose artifacts should be spared from pruning.

    Returns:
        Number of items successfully unlinked and purged.
    """
    usage_fn = disk_usage_fn or get_disk_usage
    monitor_path = base_path if base_path is not None else get_paths().data_dir

    current_usage = usage_fn(monitor_path)
    if current_usage.percent_used <= threshold:
        return 0

    effective_target = (
        max(0.0, threshold - 0.05)
        if target_watermark is None
        else min(float(target_watermark), threshold)
    )

    # Query deletable items ordered by oldest creation date first (FIFO)
    statement = select(StorageItem).where(StorageItem.can_delete == True)  # noqa: E712
    if exclude_job_id:
        statement = statement.where(StorageItem.job_id != exclude_job_id)
    statement = statement.order_by(StorageItem.created_at.asc())
    deletable_items = session.exec(statement).all()

    pruned_files_count = 0
    pruned_orphans_count = 0
    for item in deletable_items:
        try:
            item_can_delete = bool(item.can_delete)
            item_file_path = item.file_path
            item_type = item.item_type
        except (StaleDataError, ObjectDeletedError):
            session.rollback()
            continue

        # Strictly verify can_delete flag (ALTO-05)
        if not item_can_delete:
            continue

        # Verify safety rules; skip protected items without aborting the remaining queue
        try:
            assert_safe_for_deletion(
                file_path=item_file_path,
                item_type=item_type,
                can_delete=item_can_delete,
            )
        except StorageProtectionError as exc:
            logger.warning("Skipping protected item %s during prune_fifo: %s", item_file_path, exc)
            continue

        # Unlink file if physically present; keep DB record if unlink fails or path is non-file
        p = Path(item_file_path)
        removed_physical = False
        if p.is_file():
            try:
                p.unlink(missing_ok=True)
                removed_physical = True
            except OSError as exc:
                logger.warning("Could not unlink %s during prune_fifo: %s", p, exc)
                continue
        elif p.exists():
            logger.warning("Skipping non-file path %s during prune_fifo", p)
            continue

        try:
            session.delete(item)
            session.commit()
        except (StaleDataError, ObjectDeletedError):
            session.rollback()
            continue

        if removed_physical:
            pruned_files_count += 1
            # Check if disk watermark is now satisfied
            updated_usage = usage_fn(monitor_path)
            if updated_usage.percent_used <= effective_target:
                break
        else:
            pruned_orphans_count += 1

    if pruned_orphans_count:
        logger.debug("prune_fifo purged %d orphan StorageItem record(s).", pruned_orphans_count)

    return pruned_files_count
