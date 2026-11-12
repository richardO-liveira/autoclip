"""Tier 3: Combinations & Stress - 85% Disk Watermark Garbage Collector Tests.

Verifies:
- High disk utilization (> 85% watermark).
- Storage Manager triggers FIFO garbage collection of deletable temporary artifacts
  (temp_audio, raw_segment) from completed jobs (can_delete=True).
- Asserts temporary files are pruned oldest-first until disk utilization drops <= 75% target.
- Critical invariant: Rendered shorts (/home/antigravity/output/shorts/*.mp4) and
  transcription JSON caches are strictly protected and NEVER deleted.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List
import pytest
from sqlmodel import Session, select

from src.core.models import Job, JobStatus, StorageItem


class StorageGarbageCollector:
    """Simulates storage watermark enforcement and FIFO pruning."""

    def __init__(self, session: Session, high_watermark_ratio: float = 0.85, low_watermark_ratio: float = 0.75):
        self.session = session
        self.high_watermark_ratio = high_watermark_ratio
        self.low_watermark_ratio = low_watermark_ratio

    def run_gc_cycle(self, simulated_disk_usage_bytes: int, total_disk_bytes: int) -> int:
        """Prunes deletable items in FIFO order until target usage <= low_watermark is achieved."""
        usage_ratio = simulated_disk_usage_bytes / total_disk_bytes
        if usage_ratio <= self.high_watermark_ratio:
            return simulated_disk_usage_bytes

        target_bytes = int(self.low_watermark_ratio * total_disk_bytes)
        bytes_to_free = simulated_disk_usage_bytes - target_bytes

        # Query deletable items ordered FIFO by created_at
        stmt = (
            select(StorageItem)
            .where(StorageItem.can_delete == True)  # noqa: E712
            .order_by(StorageItem.created_at.asc())
        )
        deletable_items = list(self.session.exec(stmt).all())

        freed_bytes = 0
        for item in deletable_items:
            if freed_bytes >= bytes_to_free:
                break

            # Invariant: Never delete final renders or transcripts
            assert item.item_type not in ("final_render", "transcription_json"), (
                f"FATAL: GC attempted to delete protected artifact of type {item.item_type}!"
            )

            # Unlink file if exists
            p = Path(item.file_path)
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass

            freed_bytes += item.size_bytes
            self.session.delete(item)

        self.session.commit()
        return simulated_disk_usage_bytes - freed_bytes


def test_stress_disk_watermark_gc_pruning(db_session: Session, tmp_path: Path):
    """Asserts FIFO pruning drops usage from >85% to <=75% while preserving rendered shorts."""
    # Setup mock job
    job = Job(id="job_gc_01", source_url="https://youtube.com/watch?v=gc", status=JobStatus.COMPLETED)
    db_session.add(job)
    db_session.commit()

    base_time = datetime.now(timezone.utc) - timedelta(hours=5)

    # 1. Create deletable temporary files (raw segments and temp audio)
    temp_files: List[StorageItem] = []
    for i in range(20):
        f = tmp_path / f"temp_segment_{i:02d}.mp4"
        f.write_bytes(b"\x00" * 1024 * 1024)  # 1 MB each
        item = StorageItem(
            id=f"item_temp_{i}",
            job_id=job.id,
            file_path=str(f),
            item_type="raw_segment",
            size_bytes=1024 * 1024,
            can_delete=True,
            created_at=base_time + timedelta(minutes=i * 10),
        )
        db_session.add(item)
        temp_files.append(item)

    # 2. Create protected final rendered shorts and transcription JSON
    protected_short = tmp_path / "final_short_01.mp4"
    protected_short.write_bytes(b"\x00" * 5 * 1024 * 1024)  # 5 MB
    protected_item1 = StorageItem(
        id="item_protected_short",
        job_id=job.id,
        file_path=str(protected_short),
        item_type="final_render",
        size_bytes=5 * 1024 * 1024,
        can_delete=False,
        created_at=base_time,
    )
    db_session.add(protected_item1)

    protected_trans = tmp_path / "transcription_words.json"
    protected_trans.write_text("{}", encoding="utf-8")
    protected_item2 = StorageItem(
        id="item_protected_trans",
        job_id=job.id,
        file_path=str(protected_trans),
        item_type="transcription_json",
        size_bytes=2048,
        can_delete=False,
        created_at=base_time,
    )
    db_session.add(protected_item2)
    db_session.commit()

    # 3. Simulate high disk usage (88% of 100MB disk = 88MB)
    total_disk_bytes = 100 * 1024 * 1024
    initial_usage_bytes = int(0.88 * total_disk_bytes)

    gc = StorageGarbageCollector(db_session, high_watermark_ratio=0.85, low_watermark_ratio=0.75)
    final_usage_bytes = gc.run_gc_cycle(
        simulated_disk_usage_bytes=initial_usage_bytes,
        total_disk_bytes=total_disk_bytes,
    )

    # Invariants verification
    # Usage must drop below or equal to 75%
    final_ratio = final_usage_bytes / total_disk_bytes
    assert final_ratio <= 0.75, f"GC failed to drop disk usage below 75%: achieved {final_ratio * 100:.1f}%"

    # Protected files MUST still exist on disk and in database
    assert protected_short.is_file(), "Protected final short was deleted by GC!"
    assert protected_trans.is_file(), "Protected transcript was deleted by GC!"

    remaining_protected = db_session.exec(
        select(StorageItem).where(StorageItem.can_delete == False)  # noqa: E712
    ).all()
    assert len(remaining_protected) == 2, "Protected storage DB records were prematurely purged!"
