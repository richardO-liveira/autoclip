"""Storage manager, disk watermark checks, artifact tracking, and FIFO garbage collection."""

from datetime import datetime
import os
from pathlib import Path
import shutil
from typing import Callable, List, NamedTuple, Optional, Union
import uuid

from sqlmodel import Session, select

from src.core.models import StorageItem, utc_now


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

def get_disk_usage(path: Union[str, Path] = "/home/antigravity") -> DiskUsage:
    """Query filesystem total, used, free bytes, and utilization percentage."""
    target_path = Path(path).resolve()
    # If the target path doesn't exist yet, inspect its existing parent
    while not target_path.exists() and target_path.parent != target_path:
        target_path = target_path.parent

    total, used, free = shutil.disk_usage(target_path)
    percent_used = (used / total) if total > 0 else 0.0
    return DiskUsage(total=total, used=used, free=free, percent_used=percent_used)


def is_watermark_exceeded(
    path: Union[str, Path] = "/home/antigravity",
    threshold: float = 0.85,
    disk_usage_fn: Optional[Callable[[Union[str, Path]], DiskUsage]] = None,
) -> bool:
    """Check whether disk utilization exceeds the high-watermark threshold (e.g. 85%)."""
    usage = (disk_usage_fn or get_disk_usage)(path)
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
    str_path = str(file_path)

    # Rule 1: must be explicitly marked deletable
    if not can_delete:
        raise StorageProtectionError(
            f"Cannot delete protected item {file_path}: can_delete flag is False"
        )

    # Rule 2: Final renders are strictly immutable
    if item_type == "final_render" or "/output/shorts/" in str_path:
        raise StorageProtectionError(
            f"Cannot delete final render {file_path}: final renders are protected"
        )

    # Rule 3: JSON metadata files are strictly preserved
    if item_type in PROTECTED_ITEM_TYPES or str_path.endswith(".json") or "json" in item_type.lower():
        raise StorageProtectionError(
            f"Cannot delete metadata item {file_path}: JSON metadata files are protected"
        )


def register_storage_item(
    session: Session,
    job_id: str,
    file_path: Union[str, Path],
    item_type: str,
    can_delete: bool = False,
) -> StorageItem:
    """Register an artifact path in the database for tracking and lifecycle management."""
    abs_path = str(Path(file_path).resolve())
    size = os.path.getsize(abs_path) if os.path.exists(abs_path) else 0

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
        session.commit()
        session.refresh(existing)
        return existing

    item = StorageItem(
        id=str(uuid.uuid4()),
        job_id=job_id,
        file_path=abs_path,
        item_type=item_type,
        size_bytes=size,
        can_delete=can_delete,
        created_at=utc_now(),
    )
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


def mark_job_artifacts_deletable(
    session: Session,
    job_id: str,
) -> List[StorageItem]:
    """Mark transient artifacts (temp audio, raw segments) as deletable.

    Protected artifacts (final renders, JSON metadata) are untouched.
    """
    items = session.exec(
        select(StorageItem).where(StorageItem.job_id == job_id)
    ).all()

    marked: List[StorageItem] = []
    for item in items:
        # Check if item type is transient
        is_transient = item.item_type in ("temp_audio", "raw_segment")
        is_json = item.file_path.endswith(".json") or "json" in item.item_type.lower()
        is_render = item.item_type == "final_render" or "/output/shorts/" in item.file_path

        if is_transient and not is_json and not is_render:
            item.can_delete = True
            session.add(item)
            marked.append(item)

    session.commit()
    for item in marked:
        session.refresh(item)
    return marked


# ============================================================================
# FIFO Garbage Collection
# ============================================================================

def prune_fifo(
    session: Session,
    base_path: Union[str, Path] = "/home/antigravity",
    threshold: float = 0.85,
    target_watermark: float = 0.80,
    disk_usage_fn: Optional[Callable[[Union[str, Path]], DiskUsage]] = None,
) -> int:
    """Prune deletable artifacts in FIFO order (oldest first) when disk watermark is exceeded.

    Args:
        session: Active database session.
        base_path: Filesystem path to monitor for capacity.
        threshold: Trigger watermark percentage (e.g. 0.85 for 85%).
        target_watermark: Target watermark percentage to prune down to (e.g. 0.80).
        disk_usage_fn: Optional custom disk usage provider for testing.

    Returns:
        Number of items successfully unlinked and purged.
    """
    usage_fn = disk_usage_fn or get_disk_usage

    current_usage = usage_fn(base_path)
    if current_usage.percent_used <= threshold:
        return 0

    # Query deletable items ordered by oldest creation date first (FIFO)
    statement = (
        select(StorageItem)
        .where(StorageItem.can_delete == True)  # noqa: E712
        .order_by(StorageItem.created_at.asc())
    )
    deletable_items = session.exec(statement).all()

    pruned_count = 0
    for item in deletable_items:
        # Strictly verify can_delete flag (ALTO-05)
        if not item.can_delete:
            continue

        # Verify safety rules; raises StorageProtectionError if protected item is encountered
        assert_safe_for_deletion(
            file_path=item.file_path,
            item_type=item.item_type,
            can_delete=item.can_delete,
        )

        # Unlink file if physically present
        p = Path(item.file_path)
        if p.exists():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        session.delete(item)
        session.commit()
        pruned_count += 1

        # Check if disk watermark is now satisfied
        updated_usage = usage_fn(base_path)
        if updated_usage.percent_used <= target_watermark:
            break

    return pruned_count
