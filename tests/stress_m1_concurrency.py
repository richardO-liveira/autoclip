#!/usr/bin/env python3
"""Milestone 1 Empirical Stress Test & Adversarial Verification Script.

Target: Core Storage & State Engine
Executes:
1. High-concurrency multi-threaded and multi-process SQLite WAL stress test against /home/antigravity/storage/autoclip.db.
2. Simulated crash mid-checkpoint and corrupted temporary file survival.
3. Full 9x9 FSM transition matrix and database/memory state preservation assertions.
4. Disk watermark boundary precision and artifact protection invariants.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple
import uuid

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


def print_section(title: str):
    print(f"\n{'='*75}\n>>> {title}\n{'='*75}")


# ============================================================================
# 1. Concurrency & WAL Mode Stress Test
# ============================================================================

def thread_worker(worker_id: int, ops_per_worker: int) -> Dict:
    latencies = []
    errors = []
    success_ops = 0

    for i in range(ops_per_worker):
        job_id = f"th_{worker_id}_{i}_{uuid.uuid4().hex[:6]}"
        clip_id = f"clip_{job_id}"
        t0 = time.perf_counter()

        try:
            # Op 1: Insert Job
            with get_session() as s:
                job = Job(
                    id=job_id,
                    source_url=f"https://youtube.com/watch?v={job_id}",
                    platform=PlatformType.YOUTUBE,
                    status=JobStatus.QUEUED,
                )
                s.add(job)
                s.commit()

            # Op 2: Insert Child Clip
            with get_session() as s:
                clip = Clip(
                    id=clip_id,
                    job_id=job_id,
                    start_time=5.0,
                    end_time=25.0,
                    virality_score=88.0,
                    status=ClipStatus.IDENTIFIED,
                )
                s.add(clip)
                s.commit()

            # Op 3: Update Job Status
            with get_session() as s:
                j = s.exec(select(Job).where(Job.id == job_id)).one()
                j.status = JobStatus.DOWNLOADING_AUDIO
                s.add(j)
                s.commit()

            # Op 4: Concurrent Read
            with get_session() as s:
                j = s.exec(select(Job).where(Job.id == job_id)).one()
                assert j.status == JobStatus.DOWNLOADING_AUDIO
                c = s.exec(select(Clip).where(Clip.id == clip_id)).one()
                assert c.virality_score == 88.0

            # Op 5: Occasional cascading delete (every 4th iteration)
            if i % 4 == 0:
                with get_session() as s:
                    j = s.exec(select(Job).where(Job.id == job_id)).first()
                    if j:
                        s.delete(j)
                        s.commit()

            t1 = time.perf_counter()
            latencies.append(t1 - t0)
            success_ops += 1
        except Exception as e:
            errors.append(f"Worker {worker_id} op {i}: {type(e).__name__} - {str(e)}")

    return {
        "worker_id": worker_id,
        "success_ops": success_ops,
        "latencies": latencies,
        "errors": errors,
    }


def mp_worker(proc_id: int, ops_count: int) -> Dict:
    successes = 0
    errors = []
    latencies = []

    for i in range(ops_count):
        job_id = f"proc_{proc_id}_{i}_{uuid.uuid4().hex[:6]}"
        t0 = time.perf_counter()
        try:
            with get_session() as s:
                job = Job(
                    id=job_id,
                    source_url=f"https://twitch.tv/streamer/{job_id}",
                    platform=PlatformType.TWITCH,
                    status=JobStatus.QUEUED,
                )
                s.add(job)
                s.commit()

            with get_session() as s:
                j = s.exec(select(Job).where(Job.id == job_id)).one()
                j.status = JobStatus.ANALYZING_SIGNALS
                s.add(j)
                s.commit()

            with get_session() as s:
                j = s.exec(select(Job).where(Job.id == job_id)).one()
                assert j.status == JobStatus.ANALYZING_SIGNALS

            t1 = time.perf_counter()
            latencies.append(t1 - t0)
            successes += 1
        except Exception as e:
            errors.append(f"Proc {proc_id} op {i}: {type(e).__name__} - {str(e)}")

    return {"proc_id": proc_id, "successes": successes, "latencies": latencies, "errors": errors}


def run_concurrency_stress():
    print_section("1. CONCURRENCY & SQLITE WAL STRESS TEST")
    print(f"Target DB: {DEFAULT_DB_PATH}")
    init_db()

    # Pragmas verification
    with get_session() as s:
        engine = s.get_bind()
        with engine.connect() as conn:
            jm = conn.execute(text("PRAGMA journal_mode;")).scalar()
            bt = conn.execute(text("PRAGMA busy_timeout;")).scalar()
            sync = conn.execute(text("PRAGMA synchronous;")).scalar()
            fk = conn.execute(text("PRAGMA foreign_keys;")).scalar()
            print(f"Pragmas: journal_mode={jm}, busy_timeout={bt}ms, synchronous={sync}, foreign_keys={fk}")
            assert jm.lower() == "wal", f"FAIL: journal_mode is {jm}, expected 'wal'"
            assert bt >= 5000, f"FAIL: busy_timeout is {bt}, expected >= 5000"
            assert fk == 1, "FAIL: foreign_keys is OFF"

    # Multi-threaded stress
    num_threads = 25
    ops_per_thread = 20
    total_ops = num_threads * ops_per_thread
    print(f"\nLaunching {num_threads} concurrent threads ({ops_per_thread} iterations/thread = {total_ops} transaction bundles)...")

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(thread_worker, worker_id=w, ops_per_worker=ops_per_thread) for w in range(num_threads)]
        results = [f.result() for f in as_completed(futures)]
    duration = time.perf_counter() - start_time

    all_thread_errors = [e for r in results for e in r["errors"]]
    all_latencies = [l for r in results for l in r["latencies"]]
    total_successes = sum(r["success_ops"] for r in results)

    avg_lat = (sum(all_latencies) / len(all_latencies)) * 1000 if all_latencies else 0
    all_latencies.sort()
    p95_lat = all_latencies[int(len(all_latencies) * 0.95)] * 1000 if all_latencies else 0
    max_lat = max(all_latencies) * 1000 if all_latencies else 0
    throughput = (total_successes * 4) / duration  # ~4 SQL operations per bundle

    print(f"Multi-Threaded Results:")
    print(f"  Duration:         {duration:.3f} s")
    print(f"  Total Bundles:    {total_successes}/{total_ops} succeeded")
    print(f"  Throughput:       {throughput:.1f} ops/sec")
    print(f"  Latency (avg):    {avg_lat:.2f} ms")
    print(f"  Latency (p95):    {p95_lat:.2f} ms")
    print(f"  Latency (max):    {max_lat:.2f} ms")
    print(f"  Locking Errors:   {len(all_thread_errors)}")

    if all_thread_errors:
        print(f"FAIL: Thread errors detected:\n" + "\n".join(all_thread_errors[:5]))
        return False

    # Multi-process stress
    num_procs = 8
    ops_per_proc = 15
    total_mp_ops = num_procs * ops_per_proc
    print(f"\nLaunching {num_procs} concurrent OS processes ({ops_per_proc} bundles/process = {total_mp_ops} bundles)...")

    mp_start = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(num_procs) as pool:
        args = [(p, ops_per_proc) for p in range(num_procs)]
        mp_results = pool.starmap(mp_worker, args)
    mp_duration = time.perf_counter() - mp_start

    all_mp_errors = [e for r in mp_results for e in r["errors"]]
    total_mp_successes = sum(r["successes"] for r in mp_results)
    mp_throughput = (total_mp_successes * 3) / mp_duration

    print(f"Multi-Process Results:")
    print(f"  Duration:         {mp_duration:.3f} s")
    print(f"  Total Bundles:    {total_mp_successes}/{total_mp_ops} succeeded")
    print(f"  Throughput:       {mp_throughput:.1f} ops/sec")
    print(f"  Locking Errors:   {len(all_mp_errors)}")

    if all_mp_errors:
        print(f"FAIL: Process errors detected:\n" + "\n".join(all_mp_errors[:5]))
        return False

    # Data integrity check
    with get_session() as s:
        jobs = s.exec(select(Job)).all()
        clips = s.exec(select(Clip)).all()
        job_ids = {j.id for j in jobs}
        orphans = [c.id for c in clips if c.job_id not in job_ids]
        print(f"\nIntegrity Verification:")
        print(f"  Surviving Jobs:   {len(jobs)}")
        print(f"  Surviving Clips:  {len(clips)}")
        print(f"  Orphaned Clips:   {len(orphans)}")
        assert len(orphans) == 0, f"Found {len(orphans)} orphaned clips! Foreign key cascading failure."

    print("PASS: Concurrency & WAL stress test passed with ZERO database locks and ZERO corruption.")
    return True


# ============================================================================
# 2. Crash Mid-Checkpoint Simulation
# ============================================================================

def run_crash_checkpoint_simulation():
    print_section("2. CRASH MID-CHECKPOINT & ATOMIC RESILIENCE")
    test_dir = Path("/tmp/autoclip_crash_test")
    test_dir.mkdir(parents=True, exist_ok=True)
    job_id = f"sim_crash_{uuid.uuid4().hex[:8]}"
    job_dir = test_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = job_dir / "checkpoint_state.json"

    # Step 1: Write initial checkpoint
    v1_payload = {
        "job_id": job_id,
        "status": JobStatus.DOWNLOADING_AUDIO.value,
        "retry_count": 0,
        "updated_at": utc_now().isoformat(),
        "artifacts": {"audio_path": "/storage/jobs/audio.m4a"},
    }
    atomic_write_json(checkpoint_file, v1_payload)
    print("Step 1: Established base valid checkpoint.")

    # Step 2: Inject corrupted sibling temporary file (simulating dead writer process)
    corrupted_tmp = job_dir / f".checkpoint_state.json.tmp.{uuid.uuid4().hex}"
    corrupted_tmp.write_text("{\"corrupted\": true, [INVALID JSON TRUNCATED...", encoding="utf-8")
    print(f"Step 2: Injected corrupted temp file: {corrupted_tmp.name}")

    # Verify master file integrity
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        master = json.load(f)
    assert master["status"] == JobStatus.DOWNLOADING_AUDIO.value
    assert master["artifacts"]["audio_path"] == "/storage/jobs/audio.m4a"
    print("  -> Verified master checkpoint_state.json is 100% valid and unaffected by temp file.")

    # Step 3: Simulate power outage / OS crash mid-write during atomic_write_json
    class SimulatedCrash(Exception):
        pass

    original_fsync = os.fsync
    def crashing_fsync(fd):
        raise SimulatedCrash("Kernel Panic / Power Interruption during fsync")

    print("Step 3: Simulating crash during fsync()...")
    try:
        os.fsync = crashing_fsync
        try:
            atomic_write_json(checkpoint_file, {"status": "CORRUPTED_MID_FLIGHT"})
            print("FAIL: Expected exception was not raised!")
            return False
        except SimulatedCrash:
            print("  -> Captured simulated crash successfully.")
    finally:
        os.fsync = original_fsync

    # Master file must remain intact
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        master_post_crash = json.load(f)
    assert master_post_crash["status"] == JobStatus.DOWNLOADING_AUDIO.value
    print("  -> Master checkpoint_state.json remains completely intact with original state.")

    # Step 4: Test determine_resume_state against corrupted intermediate artifacts
    print("Step 4: Testing determine_resume_state against corrupted intermediate JSON files...")
    # Add corrupted llm_candidates.json
    llm_file = job_dir / "llm_candidates.json"
    llm_file.write_text("{CORRUPTED LLM JSON", encoding="utf-8")

    # Add valid transcription_words.json
    tx_file = job_dir / "transcription_words.json"
    tx_file.write_text(json.dumps([{"word": "streamer", "start": 0.0, "end": 0.5}]), encoding="utf-8")

    resume_state = determine_resume_state(job_id=job_id, base_jobs_dir=test_dir / "jobs")
    print(f"  -> Resume state with corrupted llm_candidates.json: {resume_state.value}")
    assert resume_state == JobStatus.LLM_SCORING, f"Expected LLM_SCORING, got {resume_state}"

    # Now corrupt transcription_words.json
    tx_file.write_text("{\"broken\":", encoding="utf-8")
    audio_file = job_dir / "audio.m4a"
    audio_file.write_bytes(b"AAC audio bits")
    resume_state = determine_resume_state(job_id=job_id, base_jobs_dir=test_dir / "jobs")
    print(f"  -> Resume state with corrupted transcription: {resume_state.value}")
    assert resume_state == JobStatus.ANALYZING_SIGNALS, f"Expected ANALYZING_SIGNALS, got {resume_state}"

    print("PASS: Crash mid-checkpoint simulation and resume fallback verified completely.")
    return True


# ============================================================================
# 3. Exhaustive 9x9 FSM Transition Matrix & State Preservation
# ============================================================================

def run_fsm_edge_transition_tests():
    print_section("3. EXHAUSTIVE 9x9 FSM TRANSITIONS & STATE PRESERVATION")
    all_statuses = list(JobStatus)
    total_pairs = len(all_statuses) * len(all_statuses)
    legal_tested = 0
    illegal_tested = 0

    print(f"Evaluating all {len(all_statuses)}x{len(all_statuses)} = {total_pairs} state transition pairs...")

    for curr in all_statuses:
        allowed = LEGAL_TRANSITIONS.get(curr, set())
        for tgt in all_statuses:
            if tgt in allowed:
                # Valid transition
                assert validate_transition(curr, tgt, is_resume=False) is True
                legal_tested += 1
            else:
                # Illegal transition
                try:
                    validate_transition(curr, tgt, is_resume=False)
                    print(f"FAIL: Illegal transition {curr.value} -> {tgt.value} did not raise error!")
                    return False
                except InvalidStateTransitionError:
                    illegal_tested += 1

    print(f"  Legal transitions verified:   {legal_tested}")
    print(f"  Illegal transitions rejected: {illegal_tested}")
    assert legal_tested == 14, f"Expected 14 legal, got {legal_tested}"
    assert illegal_tested == 67, f"Expected 67 illegal, got {illegal_tested}"

    # Database & in-memory state preservation under illegal transitions
    print("\nVerifying database and in-memory state preservation under illegal transition attempts...")
    init_db()

    preservation_checks = 0
    for curr in all_statuses:
        allowed = LEGAL_TRANSITIONS.get(curr, set())
        illegal_targets = [s for s in all_statuses if s not in allowed]

        for tgt in illegal_targets:
            job_id = f"preserve_{curr.value}_{tgt.value}_{uuid.uuid4().hex[:4]}"
            with get_session() as s:
                job = Job(
                    id=job_id,
                    source_url="https://youtube.com/watch?v=test",
                    status=curr,
                )
                s.add(job)
                s.commit()
                s.refresh(job)

                fsm = JobStateMachine(job=job, session=s)
                try:
                    fsm.transition_to(tgt, is_resume=False)
                    print(f"FAIL: transition_to({tgt.value}) did not raise error!")
                    return False
                except InvalidStateTransitionError:
                    pass

                # Assert memory preservation
                assert fsm.get_current_status() == curr
                assert job.status == curr

            # Assert database preservation
            with get_session() as fresh_s:
                persisted = fresh_s.exec(select(Job).where(Job.id == job_id)).one()
                assert persisted.status == curr, f"Job {job_id} corrupted in DB: {persisted.status} != {curr}"
                preservation_checks += 1

    print(f"  Preservation assertions passed across {preservation_checks} illegal transitions.")

    # Resume transition edge cases
    print("\nVerifying resume logic edge cases (is_resume=True)...")
    for s in all_statuses:
        # Self-transition with is_resume=True is legal
        assert validate_transition(s, s, is_resume=True) is True
        # Self-transition with is_resume=False is illegal
        try:
            validate_transition(s, s, is_resume=False)
            print(f"FAIL: self-transition {s.value} -> {s.value} without is_resume succeeded!")
            return False
        except InvalidStateTransitionError:
            pass

    # Resuming from FAILED to any pipeline state
    for target in all_statuses:
        assert validate_transition(JobStatus.FAILED, target, is_resume=True) is True

    # Resuming to an invalid string or status
    try:
        validate_transition(JobStatus.FAILED, "NON_EXISTENT", is_resume=True)
        print("FAIL: invalid target status did not raise error!")
        return False
    except InvalidStateTransitionError:
        pass

    # Retry count boundary
    with get_session() as s:
        job = Job(id=f"retry_{uuid.uuid4().hex[:6]}", source_url="https://youtube.com/v", status=JobStatus.QUEUED, max_retries=2)
        s.add(job)
        s.commit()
        s.refresh(job)
        fsm = JobStateMachine(job=job, session=s)
        assert fsm.can_retry is True
        fsm.fail("Error 1")
        assert job.retry_count == 1
        assert fsm.can_retry is True
        fsm.transition_to(JobStatus.QUEUED, is_resume=True)
        fsm.fail("Error 2")
        assert job.retry_count == 2
        assert fsm.can_retry is False  # max_retries reached

    print("PASS: Exhaustive FSM transition matrix and state preservation passed.")
    return True


# ============================================================================
# 4. Storage Watermark Boundaries & Artifact Protection
# ============================================================================

def run_storage_boundary_tests():
    print_section("4. STORAGE WATERMARK BOUNDARIES & ARTIFACT PROTECTION")
    # Floating point boundary
    mock_usage = lambda pct: lambda p: DiskUsage(100_000, int(100_000 * pct), int(100_000 * (1 - pct)), pct)

    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.850000)) is False
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.849999)) is False
    assert is_watermark_exceeded(threshold=0.85, disk_usage_fn=mock_usage(0.850001)) is True
    print("  -> Watermark precision boundaries (85.0000% vs 85.0001%) verified.")

    # Protection rules
    render_path = Path("/home/antigravity/output/shorts/my_short.mp4")
    try:
        assert_safe_for_deletion(render_path, item_type="final_render", can_delete=True)
        print("FAIL: Final render was allowed to be deleted!")
        return False
    except StorageProtectionError:
        pass

    json_path = Path("/home/antigravity/storage/signals.json")
    try:
        assert_safe_for_deletion(json_path, item_type="signals_json", can_delete=True)
        print("FAIL: JSON metadata was allowed to be deleted!")
        return False
    except StorageProtectionError:
        pass

    print("  -> Storage protection invariants strictly enforced against final renders and JSON metadata.")
    print("PASS: Storage watermark boundaries and artifact protection passed.")
    return True


# ============================================================================
# Main Entry Point & Verdict
# ============================================================================

def main():
    start_total = time.perf_counter()
    print("=" * 75)
    print("AUTOCLIP MILESTONE 1 CHALLENGER STRESS SUITE")
    print("=" * 75)

    r1 = run_concurrency_stress()
    r2 = run_crash_checkpoint_simulation()
    r3 = run_fsm_edge_transition_tests()
    r4 = run_storage_boundary_tests()

    total_time = time.perf_counter() - start_total
    print("\n" + "=" * 75)
    print(f"OVERALL EVALUATION COMPLETE ({total_time:.2f} s)")
    print("=" * 75)

    if r1 and r2 and r3 and r4:
        print("\nEXPLICIT VERDICT: APPROVE")
        print("All empirical stress tests passed with ZERO database locking failures,")
        print("ZERO data corruption, 100% crash recovery resilience, and strict FSM state preservation.")
        sys.exit(0)
    else:
        print("\nEXPLICIT VERDICT: REJECT")
        print("One or more stress tests failed to satisfy resiliency requirements.")
        sys.exit(1)


if __name__ == "__main__":
    main()
