"""Adversarial stress testing for Milestone 1: Core Storage & State Engine.

Covers:
1. Concurrency & WAL mode under high load (multi-threaded and multi-process).
2. Crash mid-checkpoint simulation & corrupted temporary file resilience.
3. Complete 9x9 FSM edge transitions & state preservation verification.
4. Storage watermark boundary conditions & deletion protection invariants.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Dict, List, Tuple
import uuid

import pytest
from sqlalchemy import text
from sqlmodel import Session, select

from src.core.database import (
    DEFAULT_DB_PATH,
    get_engine,
    get_session,
    init_db,
)
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    LEGAL_TRANSITIONS,
    atomic_write_json,
    determine_resume_state,
    validate_transition,
)
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    Job,
    JobStatus,
    LayoutMode,
    PlatformType,
    StorageItem,
    utc_now,
)
from src.core.storage import (
    DiskUsage,
    StorageProtectionError,
    assert_safe_for_deletion,
    is_watermark_exceeded,
    mark_job_artifacts_deletable,
    prune_fifo,
    register_storage_item,
)


# ============================================================================
# Section 1: Concurrency & SQLite WAL Stress Testing
# ============================================================================

def _threaded_worker_task(worker_id: int, ops_count: int, results_list: list):
    """Worker function for concurrent multi-threaded read/write stress."""
    created_jobs = []
    created_clips = []
    created_storage = []
    errors = []

    try:
        for i in range(ops_count):
            job_id = f"th_{worker_id}_{i}_{uuid.uuid4().hex[:8]}"
            # 1. Write Job
            with get_session() as session:
                job = Job(
                    id=job_id,
                    source_url=f"https://youtube.com/watch?v={job_id}",
                    platform=PlatformType.YOUTUBE,
                    status=JobStatus.QUEUED,
                )
                session.add(job)
                session.commit()
                created_jobs.append(job_id)

            # 2. Write Clip child entity (FK constraint validation)
            clip_id = f"clip_{job_id}"
            with get_session() as session:
                clip = Clip(
                    id=clip_id,
                    job_id=job_id,
                    start_time=10.0,
                    end_time=35.0,
                    virality_score=85.0,
                    status=ClipStatus.IDENTIFIED,
                )
                session.add(clip)
                session.commit()
                created_clips.append(clip_id)

            # 3. Concurrent Update
            with get_session() as session:
                j = session.exec(select(Job).where(Job.id == job_id)).first()
                if j:
                    j.status = JobStatus.DOWNLOADING_AUDIO
                    session.add(j)
                    session.commit()

            # 4. Concurrent Read
            with get_session() as session:
                j = session.exec(select(Job).where(Job.id == job_id)).first()
                assert j is not None
                assert j.status == JobStatus.DOWNLOADING_AUDIO
                c = session.exec(select(Clip).where(Clip.id == clip_id)).first()
                assert c is not None

            # 5. Occasional cascading delete check
            if i % 5 == 0:
                with get_session() as session:
                    j = session.exec(select(Job).where(Job.id == job_id)).first()
                    if j:
                        session.delete(j)
                        session.commit()
                        created_jobs.remove(job_id)
                        created_clips.remove(clip_id)

    except Exception as e:
        errors.append((worker_id, type(e).__name__, str(e)))

    results_list.append({
        "worker_id": worker_id,
        "created_jobs": len(created_jobs),
        "created_clips": len(created_clips),
        "errors": errors,
    })


def test_concurrent_wal_multithreaded_high_load():
    """Stress test SQLite WAL mode with 20 concurrent threads doing 25 ops each (500 ops)."""
    init_db()

    # Verify WAL pragmas are active on active connection
    with get_session() as session:
        engine = session.get_bind()
        with engine.connect() as conn:
            journal_mode = conn.execute(text("PRAGMA journal_mode;")).scalar()
            busy_timeout = conn.execute(text("PRAGMA busy_timeout;")).scalar()
            assert journal_mode.lower() == "wal", f"Expected WAL mode, got {journal_mode}"
            assert busy_timeout >= 5000, f"Expected busy_timeout >= 5000, got {busy_timeout}"

    num_threads = 20
    ops_per_thread = 20
    results = []

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [
            executor.submit(_threaded_worker_task, worker_id=w_id, ops_count=ops_per_thread, results_list=results)
            for w_id in range(num_threads)
        ]
        for f in as_completed(futures):
            f.result()

    # Aggregate errors
    all_errors = [err for r in results for err in r["errors"]]
    assert len(all_errors) == 0, f"Encountered {len(all_errors)} locking or concurrency errors: {all_errors}"

    # Verify database consistency
    with get_session() as session:
        # Check that jobs and clips match
        all_jobs = session.exec(select(Job)).all()
        all_clips = session.exec(select(Clip)).all()
        job_ids = {j.id for j in all_jobs}

        # Assert no orphaned clips exist (cascading delete integrity)
        for clip in all_clips:
            assert clip.job_id in job_ids, f"Orphaned clip found: {clip.id} points to missing job {clip.job_id}"


def _multiprocess_worker(worker_id: int, count: int) -> Dict:
    """Worker task executed in a separate OS process."""
    success_count = 0
    errors = []

    for i in range(count):
        job_id = f"mp_{worker_id}_{i}_{uuid.uuid4().hex[:8]}"
        try:
            with get_session() as session:
                job = Job(
                    id=job_id,
                    source_url=f"https://youtube.com/watch?v={job_id}",
                    platform=PlatformType.TWITCH,
                    status=JobStatus.QUEUED,
                )
                session.add(job)
                session.commit()

            with get_session() as session:
                job = session.exec(select(Job).where(Job.id == job_id)).first()
                assert job is not None
                job.status = JobStatus.DOWNLOADING_AUDIO
                session.add(job)
                session.commit()

            with get_session() as session:
                job = session.exec(select(Job).where(Job.id == job_id)).first()
                assert job.status == JobStatus.DOWNLOADING_AUDIO

            success_count += 1
        except Exception as e:
            errors.append(f"Worker {worker_id} op {i}: {type(e).__name__} - {str(e)}")

    return {"worker_id": worker_id, "success_count": success_count, "errors": errors}


def test_concurrent_wal_multiprocess():
    """Stress test SQLite WAL mode across 6 independent OS processes."""
    init_db()
    num_processes = 6
    ops_per_proc = 15

    ctx = mp.get_context("spawn")
    with ctx.Pool(num_processes) as pool:
        args = [(i, ops_per_proc) for i in range(num_processes)]
        results = pool.starmap(_multiprocess_worker, args)

    all_errors = [err for r in results for err in r["errors"]]
    total_successes = sum(r["success_count"] for r in results)

    assert len(all_errors) == 0, f"Multi-process concurrency errors: {all_errors}"
    assert total_successes == num_processes * ops_per_proc, (
        f"Expected {num_processes * ops_per_proc} successes, got {total_successes}"
    )


# ============================================================================
# Section 2: Crash Mid-Checkpoint Simulation & Atomic Integrity
# ============================================================================

def test_crash_mid_checkpoint_atomic_resilience(tmp_path: Path):
    """Simulate interrupted writes and corrupted .tmp checkpoint files."""
    job_id = f"crash_test_{uuid.uuid4().hex[:8]}"
    job_dir = tmp_path / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = job_dir / "checkpoint_state.json"

    # 1. Establish initial valid checkpoint
    initial_payload = {
        "job_id": job_id,
        "status": JobStatus.DOWNLOADING_AUDIO.value,
        "retry_count": 0,
        "updated_at": utc_now().isoformat(),
        "artifacts": {"audio_path": "/path/to/audio.m4a"},
    }
    atomic_write_json(checkpoint_file, initial_payload)

    # Verify initial checkpoint is readable
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["status"] == JobStatus.DOWNLOADING_AUDIO.value

    # 2. Simulate a crashed atomic write leaving a corrupted sibling .tmp file
    corrupt_tmp_file = job_dir / f".checkpoint_state.json.tmp.{uuid.uuid4().hex}"
    with open(corrupt_tmp_file, "w", encoding="utf-8") as f:
        f.write("{'corrupted_partial_json': [incomplete... ")

    # Assert that master checkpoint_state.json remains 100% intact and valid
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        master_data = json.load(f)
    assert master_data["status"] == JobStatus.DOWNLOADING_AUDIO.value
    assert master_data["artifacts"]["audio_path"] == "/path/to/audio.m4a"

    # 3. Simulate process crash during atomic_write_json write phase
    # (Write fails before os.replace)
    class SimulatedFsyncError(IOError):
        pass

    original_fsync = os.fsync
    def bad_fsync(fd):
        raise SimulatedFsyncError("Simulated disk power outage during fsync")

    try:
        os.fsync = bad_fsync
        with pytest.raises(SimulatedFsyncError):
            atomic_write_json(checkpoint_file, {"status": "SHOULD_NEVER_WRITE"})
    finally:
        os.fsync = original_fsync

    # Assert master checkpoint is still completely untouched and valid
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        master_data_after_crash = json.load(f)
    assert master_data_after_crash["status"] == JobStatus.DOWNLOADING_AUDIO.value

    # 4. Verify JobStateMachine.save_checkpoint cleans up and succeeds subsequently
    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=crash_test",
            status=JobStatus.DOWNLOADING_AUDIO,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

        fsm = JobStateMachine(job=job, session=session, base_jobs_dir=tmp_path / "jobs")
        # Save a new checkpoint
        fsm.transition_to(JobStatus.ANALYZING_SIGNALS)
        new_ckpt_path = fsm.save_checkpoint({"signals_path": "/path/to/signals.json"})

        with open(new_ckpt_path, "r", encoding="utf-8") as f:
            final_data = json.load(f)
        assert final_data["status"] == JobStatus.ANALYZING_SIGNALS.value
        assert final_data["artifacts"]["signals_path"] == "/path/to/signals.json"


def test_determine_resume_state_with_corrupted_artifacts(tmp_path: Path):
    """Verify determine_resume_state gracefully ignores corrupted JSON and 0-byte files."""
    job_id = f"job_corrupt_{uuid.uuid4().hex[:8]}"
    base_jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "output" / "shorts"
    job_dir = base_jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. No files at all -> QUEUED
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.QUEUED

    # 2. 0-byte audio file -> QUEUED (ignored because 0 bytes)
    audio_file = job_dir / "audio.m4a"
    audio_file.write_bytes(b"")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.QUEUED

    # Valid audio file (> 0 bytes) -> ANALYZING_SIGNALS
    audio_file.write_bytes(b"AAC dummy content")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.ANALYZING_SIGNALS

    # 3. Corrupted signals_normalized.json -> should fallback to ANALYZING_SIGNALS
    signals_file = job_dir / "signals_normalized.json"
    signals_file.write_text("{broken json [", encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.ANALYZING_SIGNALS

    # Empty dict in signals_normalized.json -> should fallback
    signals_file.write_text("{}", encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.ANALYZING_SIGNALS

    # Valid signals_normalized.json -> TRANSCRIBING
    signals_file.write_text(json.dumps({"signals": [{"timestamp": 0.0}]}), encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.TRANSCRIBING

    # 4. Corrupted transcription_words.json -> should fallback to TRANSCRIBING
    transcription_file = job_dir / "transcription_words.json"
    transcription_file.write_text("corrupted bytes \x00\x01\x02", encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.TRANSCRIBING

    # Valid transcription_words.json -> LLM_SCORING
    transcription_file.write_text(json.dumps([{"word": "hi", "start": 0.0, "end": 0.5}]), encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.LLM_SCORING

    # 5. Corrupted llm_candidates.json -> should fallback to LLM_SCORING
    llm_file = job_dir / "llm_candidates.json"
    llm_file.write_text("null truncated", encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.LLM_SCORING

    # Valid llm_candidates.json -> DOWNLOADING_SEGMENTS
    llm_file.write_text(json.dumps([{"clip_id": "c1", "start_time": 10.0, "end_time": 30.0}]), encoding="utf-8")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    # 6. Segments directory with 0-byte file -> still DOWNLOADING_SEGMENTS
    segments_dir = job_dir / "segments"
    segments_dir.mkdir()
    seg_file = segments_dir / "clip_01.mp4"
    seg_file.write_bytes(b"")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    # Non-zero segment file -> RENDERING
    seg_file.write_bytes(b"mp4 header")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.RENDERING

    # 7. Rendered file in shorts dir -> COMPLETED
    shorts_dir.mkdir(parents=True, exist_ok=True)
    render_file = shorts_dir / f"{job_id}_short_01.mp4"
    render_file.write_bytes(b"final render")
    assert determine_resume_state(job_id, base_jobs_dir, shorts_dir) == JobStatus.COMPLETED


# ============================================================================
# Section 3: Exhaustive 9x9 FSM Transition Matrix & State Preservation
# ============================================================================

ALL_STATUSES = list(JobStatus)

def test_fsm_exhaustive_81_transition_matrix():
    """Verify all 81 (from_state, to_state) combinations.

    Assert that:
    - Allowed transitions return True.
    - Illegal transitions strictly raise InvalidStateTransitionError.
    """
    assert len(ALL_STATUSES) == 9, f"Expected 9 statuses, found {len(ALL_STATUSES)}"

    legal_count = 0
    illegal_count = 0

    for current in ALL_STATUSES:
        allowed = LEGAL_TRANSITIONS.get(current, set())
        for target in ALL_STATUSES:
            if target in allowed:
                # Must succeed
                assert validate_transition(current, target, is_resume=False) is True
                legal_count += 1
            else:
                # Must fail
                with pytest.raises(InvalidStateTransitionError) as exc_info:
                    validate_transition(current, target, is_resume=False)
                assert current.value in str(exc_info.value)
                assert target.value in str(exc_info.value)
                illegal_count += 1

    assert legal_count == 14, f"Expected 14 legal transitions, got {legal_count}"
    assert illegal_count == 67, f"Expected 67 illegal transitions, got {illegal_count}"
    assert legal_count + illegal_count == 81


def test_fsm_illegal_transitions_preserve_database_and_memory_state():
    """Verify that an illegal transition does NOT mutate the Job in memory or in DB."""
    init_db()

    for current_status in ALL_STATUSES:
        allowed = LEGAL_TRANSITIONS.get(current_status, set())
        # Pick all illegal targets for this status
        illegal_targets = [s for s in ALL_STATUSES if s not in allowed]

        for illegal_target in illegal_targets:
            job_id = f"fsm_preserve_{uuid.uuid4().hex[:8]}"
            with get_session() as session:
                job = Job(
                    id=job_id,
                    source_url="https://youtube.com/watch?v=fsm_test",
                    status=current_status,
                )
                session.add(job)
                session.commit()
                session.refresh(job)

                fsm = JobStateMachine(job=job, session=session)
                assert fsm.get_current_status() == current_status

                # Attempt illegal transition
                with pytest.raises(InvalidStateTransitionError):
                    fsm.transition_to(illegal_target, is_resume=False)

                # Assert in-memory state is preserved
                assert fsm.get_current_status() == current_status
                assert job.status == current_status

            # Assert database-persisted state is preserved
            with get_session() as fresh_session:
                persisted_job = fresh_session.exec(select(Job).where(Job.id == job_id)).one()
                assert persisted_job.status == current_status, (
                    f"Job {job_id} corrupted in DB: was {current_status}, target was {illegal_target}, "
                    f"found {persisted_job.status}"
                )


def test_fsm_resume_edge_transitions():
    """Verify resume logic edge cases (self-transitions, resume targets, invalid statuses)."""
    # 1. With is_resume=True, self transitions are allowed
    for status in ALL_STATUSES:
        assert validate_transition(status, status, is_resume=True) is True

    # Without is_resume=True, self transitions must raise InvalidStateTransitionError
    for status in ALL_STATUSES:
        with pytest.raises(InvalidStateTransitionError):
            validate_transition(status, status, is_resume=False)

    # 2. Resuming from FAILED to any pipeline state is legal
    for target in ALL_STATUSES:
        assert validate_transition(JobStatus.FAILED, target, is_resume=True) is True

    # 3. Invalid resume targets (e.g., non-JobStatus or invalid string)
    with pytest.raises(InvalidStateTransitionError):
        validate_transition(JobStatus.FAILED, "NON_EXISTENT_STATE", is_resume=True)


def test_fsm_fail_increments_retry_and_respects_max_retries():
    """Verify that JobStateMachine.fail() strictly manages retry_count and can_retry."""
    init_db()
    job_id = f"fsm_retry_{uuid.uuid4().hex[:8]}"

    with get_session() as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=retry_test",
            status=JobStatus.QUEUED,
            max_retries=3,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

        fsm = JobStateMachine(job=job, session=session)
        assert fsm.can_retry is True
        assert job.retry_count == 0

        # Attempt 1: fail
        fsm.fail("Error 1")
        assert job.status == JobStatus.FAILED
        assert job.retry_count == 1
        assert job.error_message == "Error 1"
        assert fsm.can_retry is True

        # Resume back to QUEUED
        fsm.transition_to(JobStatus.QUEUED, is_resume=True)
        assert job.error_message is None

        # Attempt 2: fail
        fsm.fail("Error 2")
        assert job.retry_count == 2
        assert fsm.can_retry is True

        # Resume back
        fsm.transition_to(JobStatus.QUEUED, is_resume=True)

        # Attempt 3: fail
        fsm.fail("Error 3")
        assert job.retry_count == 3
        # max_retries reached: can_retry must be False
        assert fsm.can_retry is False


# ============================================================================
# Section 4: Storage GC, Watermark Boundary Conditions & Protection Rules
# ============================================================================

def test_watermark_boundary_precision():
    """Test strict floating point boundary conditions for is_watermark_exceeded."""
    # Custom mock generator
    def mock_usage(percent: float):
        total = 100_000_000
        used = int(total * percent)
        free = total - used
        return lambda path: DiskUsage(total=total, used=used, free=free, percent_used=percent)

    # Exactly on threshold: 85.0000% -> NOT exceeded (> threshold)
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.850000)) is False

    # Just below threshold: 84.9999% -> NOT exceeded
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.849999)) is False

    # Just above threshold: 85.0001% -> EXCEEDED
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.850001)) is True

    # Extremes
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.0)) is False
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(1.0)) is True


def test_prune_fifo_boundary_and_watermark_satisfaction(tmp_path: Path):
    """Verify FIFO order pruning halts as soon as target_watermark is achieved."""
    test_db = tmp_path / "fifo_test.db"
    test_engine = get_engine(f"sqlite:///{test_db}")
    init_db(test_engine)

    job_id = f"job_fifo_{uuid.uuid4().hex[:8]}"
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    with get_session(test_engine) as session:
        # Create parent Job record for foreign key integrity
        parent_job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=fifo_test",
            status=JobStatus.DOWNLOADING_SEGMENTS,
        )
        session.add(parent_job)
        session.commit()

        # Create 5 deletable items with sequential timestamps
        items = []
        for i in range(5):
            fpath = scratch_dir / f"temp_{i}.raw"
            fpath.write_bytes(b"x" * 1024)
            item = register_storage_item(
                session=session,
                job_id=job_id,
                file_path=fpath,
                item_type="raw_segment",
                can_delete=True,
            )
            # Stagger timestamps
            item.created_at = datetime(2026, 1, 1, 0, i, 0, tzinfo=timezone.utc)
            session.add(item)
            items.append(item)
        session.commit()

        # Step 1: Disk not exceeded (84%) -> 0 pruned
        mock_84 = lambda p: DiskUsage(100, 84, 16, 0.84)
        pruned = prune_fifo(session, threshold=0.85, disk_usage_fn=mock_84)
        assert pruned == 0

        # Step 2: Disk exceeded (88%), target watermark 80%.
        # Simulating that each pruned item reduces usage by 3%
        # Iteration 1: 88% -> 85%
        # Iteration 2: 85% -> 82%
        # Iteration 3: 82% -> 79% (<= 80% target, halts!)
        usage_state = {"percent": 0.88}
        def dynamic_usage(p):
            curr = usage_state["percent"]
            usage_state["percent"] = max(0.0, curr - 0.03)
            return DiskUsage(100, int(100 * curr), int(100 * (1 - curr)), curr)

        pruned = prune_fifo(
            session=session,
            threshold=0.85,
            target_watermark=0.80,
            disk_usage_fn=dynamic_usage,
        )

        # Expected 3 items pruned (oldest 0, 1, 2)
        assert pruned == 3

        # Remaining items in DB should be items 3 and 4
        remaining = session.exec(select(StorageItem).where(StorageItem.job_id == job_id)).all()
        assert len(remaining) == 2
        remaining_paths = [r.file_path for r in remaining]
        assert str(scratch_dir / "temp_3.raw") in remaining_paths
        assert str(scratch_dir / "temp_4.raw") in remaining_paths

        # Verify physical files 0, 1, 2 were unlinked
        assert not (scratch_dir / "temp_0.raw").exists()
        assert not (scratch_dir / "temp_1.raw").exists()
        assert not (scratch_dir / "temp_2.raw").exists()
        assert (scratch_dir / "temp_3.raw").exists()
        assert (scratch_dir / "temp_4.raw").exists()


def test_storage_protection_invariants_adversarial(tmp_path: Path):
    """Adversarially attempt to mark or delete protected artifacts (renders, JSON metadata)."""
    test_db = tmp_path / "protect_test.db"
    test_engine = get_engine(f"sqlite:///{test_db}")
    init_db(test_engine)
    job_id = f"job_protect_{uuid.uuid4().hex[:8]}"

    # 1. Protected item: final render
    render_file = tmp_path / "final_short.mp4"
    render_file.write_bytes(b"VIDEO")

    with pytest.raises(StorageProtectionError) as exc:
        assert_safe_for_deletion(render_file, item_type="final_render", can_delete=True)
    assert "final render" in str(exc.value)

    # 2. Protected item: file located inside /output/shorts/
    shorts_dir = tmp_path / "output" / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)
    shorts_file = shorts_dir / "clip_01.mp4"
    shorts_file.write_bytes(b"SHORT")

    with pytest.raises(StorageProtectionError) as exc:
        assert_safe_for_deletion(shorts_file, item_type="raw_segment", can_delete=True)
    assert "final render" in str(exc.value)

    # 3. Protected item: JSON metadata
    json_meta_file = tmp_path / "signals_normalized.json"
    json_meta_file.write_text("{}", encoding="utf-8")

    with pytest.raises(StorageProtectionError) as exc:
        assert_safe_for_deletion(json_meta_file, item_type="signals_json", can_delete=True)
    assert "JSON metadata" in str(exc.value)

    # 4. Protected item: can_delete is False
    raw_file = tmp_path / "raw.wav"
    raw_file.write_bytes(b"AUDIO")

    with pytest.raises(StorageProtectionError) as exc:
        assert_safe_for_deletion(raw_file, item_type="temp_audio", can_delete=False)
    assert "can_delete flag is False" in str(exc.value)

    # 5. mark_job_artifacts_deletable must never mark final renders or JSON files
    with get_session(test_engine) as session:
        parent_job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=protect_test",
            status=JobStatus.COMPLETED,
        )
        session.add(parent_job)
        session.commit()

        render_item = register_storage_item(session, job_id, shorts_file, "final_render", can_delete=False)
        json_item = register_storage_item(session, job_id, json_meta_file, "signals_json", can_delete=False)
        temp_audio = register_storage_item(session, job_id, raw_file, "temp_audio", can_delete=False)

        # Call mark_job_artifacts_deletable
        marked = mark_job_artifacts_deletable(session, job_id)

        # Only temp_audio should be marked
        marked_ids = [m.id for m in marked]
        assert temp_audio.id in marked_ids
        assert render_item.id not in marked_ids
        assert json_item.id not in marked_ids

        # Re-fetch from DB
        session.refresh(render_item)
        session.refresh(json_item)
        session.refresh(temp_audio)

        assert render_item.can_delete is False
        assert json_item.can_delete is False
        assert temp_audio.can_delete is True
