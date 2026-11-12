"""Challenger 2 Empirical Stress Tests: Storage Watermark GC, Resume Detection, and CLI Edge Cases.

Milestone 1: Core Storage & State Engine Verification
Covers:
1. Storage Watermark GC Edge Cases:
   - Watermark exceeded when 0 deletable items exist: asserts graceful exit (0 pruned) without error or infinite loop.
   - Watermark exceeded when items exist but all have can_delete=False: asserts graceful exit.
   - Strict protection verification: asserts StorageProtectionError raised for:
     * /output/shorts/test.mp4 (regardless of declared item_type)
     * .json metadata files (signals, transcription, llm, checkpoint)
     * Items with can_delete=False
     * Protection in prune_fifo even if DB record maliciously sets can_delete=True
   - FIFO order verification:
     * Deletion order is strictly oldest first (created_at ascending).
     * Pruning halts immediately once target watermark is reached, preserving newer items.
     * Missing physical files handled gracefully without crashing.
     * Pruning handles case where all deletable items are purged but disk usage remains high.

2. Resume State Detection Adversarial Testing:
   - 0-byte audio.m4a -> falls back to QUEUED.
   - Corrupted signals_normalized.json (0 bytes, invalid JSON, empty dict) -> falls back to ANALYZING_SIGNALS.
   - Corrupted transcription_words.json (0 bytes, invalid JSON, empty list) -> falls back to TRANSCRIBING.
   - Truncated llm_candidates.json (0 bytes, incomplete JSON, empty list) -> falls back to LLM_SCORING.
   - Corrupted segments (0 bytes or non-mp4) -> falls back to DOWNLOADING_SEGMENTS.
   - 0-byte final render in output/shorts/ -> falls back to RENDERING.
   - Valid render in output/shorts/ -> returns COMPLETED.

3. CLI Edge Cases:
   - autoclip run with unknown preset -> exits with code 1 and descriptive error message.
   - autoclip status with nonexistent job ID -> exits with code 1 and descriptive error message.
   - autoclip resume with invalid job ID -> exits with code 1 and descriptive error message.
   - autoclip run with known preset (ishowspeed, default) -> succeeds with exit code 0.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Callable, List
import uuid

from click.testing import CliRunner
import pytest
from sqlmodel import Session, select

from src.cli import cli
from src.core.database import get_engine, get_session, init_db
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    atomic_write_json,
    determine_resume_state,
)
from src.core.models import Job, JobStatus, PlatformType, StorageItem, utc_now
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
# Section 1: Storage Watermark GC Edge Cases
# ============================================================================

def test_watermark_exceeded_zero_deletable_items(tmp_path: Path):
    """Assert prune_fifo exits gracefully (returns 0) when watermark is exceeded but 0 deletable items exist."""
    db_file = tmp_path / "gc_zero_items.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    # Simulated disk usage: 95% used (> 85% threshold)
    mock_high_usage = lambda p: DiskUsage(total=1_000_000, used=950_000, free=50_000, percent_used=0.95)

    with get_session(engine) as session:
        # Case A: Totally empty database
        pruned = prune_fifo(
            session=session,
            base_path=tmp_path,
            threshold=0.85,
            target_watermark=0.80,
            disk_usage_fn=mock_high_usage,
        )
        assert pruned == 0

        # Case B: Items exist in DB, but ALL have can_delete=False
        job = Job(id="job_zero_del", source_url="https://youtube.com/watch?v=0del")
        session.add(job)
        session.commit()

        dummy_audio = tmp_path / "audio.m4a"
        dummy_audio.write_bytes(b"audio content")
        register_storage_item(session, job.id, dummy_audio, "temp_audio", can_delete=False)

        dummy_render = tmp_path / "output_short.mp4"
        dummy_render.write_bytes(b"render content")
        register_storage_item(session, job.id, dummy_render, "final_render", can_delete=False)

        pruned_b = prune_fifo(
            session=session,
            base_path=tmp_path,
            threshold=0.85,
            target_watermark=0.80,
            disk_usage_fn=mock_high_usage,
        )
        assert pruned_b == 0
        assert dummy_audio.exists()
        assert dummy_render.exists()


def test_strict_protection_verification(tmp_path: Path):
    """Assert StorageProtectionError is strictly raised when deleting protected artifacts."""
    # 1. Output shorts path protection (/output/shorts/test.mp4)
    shorts_path = tmp_path / "output" / "shorts" / "test.mp4"
    shorts_path.parent.mkdir(parents=True, exist_ok=True)
    shorts_path.write_bytes(b"video_bytes")

    with pytest.raises(StorageProtectionError) as exc_info:
        assert_safe_for_deletion(shorts_path, item_type="final_render", can_delete=True)
    assert "final render" in str(exc_info.value) or "protected" in str(exc_info.value)

    # Even if mislabeled as temp_audio, containing /output/shorts/ must trigger protection
    with pytest.raises(StorageProtectionError) as exc_info:
        assert_safe_for_deletion(shorts_path, item_type="temp_audio", can_delete=True)
    assert "final render" in str(exc_info.value) or "protected" in str(exc_info.value)

    # 2. JSON metadata protection
    for json_name, item_type in [
        ("signals_normalized.json", "signals_json"),
        ("transcription_words.json", "transcription_json"),
        ("llm_candidates.json", "llm_json"),
        ("checkpoint_state.json", "checkpoint"),
        ("custom_metadata.json", "arbitrary_type"),
    ]:
        meta_file = tmp_path / json_name
        meta_file.write_text("{}", encoding="utf-8")
        with pytest.raises(StorageProtectionError) as exc_info:
            assert_safe_for_deletion(meta_file, item_type=item_type, can_delete=True)
        assert "metadata" in str(exc_info.value) or "JSON" in str(exc_info.value)

    # 3. Item with can_delete=False
    temp_file = tmp_path / "raw_temp.m4a"
    temp_file.write_bytes(b"audio")
    with pytest.raises(StorageProtectionError) as exc_info:
        assert_safe_for_deletion(temp_file, item_type="temp_audio", can_delete=False)
    assert "can_delete flag is False" in str(exc_info.value)

    # 4. Safe deletion allowed for non-protected transient item with can_delete=True
    assert_safe_for_deletion(temp_file, item_type="temp_audio", can_delete=True)


def test_prune_fifo_aborts_on_protected_item(tmp_path: Path):
    """Verify prune_fifo enforces assert_safe_for_deletion even if can_delete was erroneously set to True."""
    db_file = tmp_path / "gc_protect.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_malicious_protect"
    shorts_dir = tmp_path / "output" / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)
    protected_render = shorts_dir / "test.mp4"
    protected_render.write_bytes(b"final render short")

    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=prot")
        session.add(job)
        session.commit()

        # Erroneously register with can_delete=True
        register_storage_item(
            session=session,
            job_id=job_id,
            file_path=protected_render,
            item_type="final_render",
            can_delete=True,
        )

        mock_high = lambda p: DiskUsage(total=1000, used=900, free=100, percent_used=0.90)

        # prune_fifo must detect safety violation and raise StorageProtectionError
        with pytest.raises(StorageProtectionError):
            prune_fifo(session, threshold=0.85, disk_usage_fn=mock_high)

        # Protected file must still exist on disk!
        assert protected_render.exists()


def test_fifo_order_verification(tmp_path: Path):
    """Verify FIFO order pruning: items deleted strictly oldest first, halting once target is met."""
    db_file = tmp_path / "gc_fifo.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_fifo_verification"
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    files: List[Path] = []
    base_time = datetime(2026, 1, 10, 12, 0, 0, tzinfo=timezone.utc)

    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=fifo")
        session.add(job)
        session.commit()

        # Create 5 transient files with strictly increasing timestamps: t0 < t1 < t2 < t3 < t4
        for i in range(5):
            fp = scratch / f"transient_chunk_{i}.raw"
            fp.write_bytes(b"CHUNK" * 100)
            files.append(fp)

            item = register_storage_item(
                session=session,
                job_id=job_id,
                file_path=fp,
                item_type="raw_segment",
                can_delete=True,
            )
            item.created_at = base_time + timedelta(minutes=i * 10)
            session.add(item)
        session.commit()

    # Simulated disk usage:
    # Initial: 0.92 (> 0.85)
    # After pruning chunk 0: 0.86 (> 0.80)
    # After pruning chunk 1: 0.79 (<= 0.80 target! Pruning must stop!)
    step = 0
    sim_percentages = [0.92, 0.86, 0.79]

    def dynamic_usage(p):
        nonlocal step
        val = sim_percentages[min(step, len(sim_percentages) - 1)]
        step += 1
        return DiskUsage(total=1000, used=int(1000 * val), free=int(1000 * (1 - val)), percent_used=val)

    with get_session(engine) as session:
        pruned = prune_fifo(
            session=session,
            base_path=scratch,
            threshold=0.85,
            target_watermark=0.80,
            disk_usage_fn=dynamic_usage,
        )

    # Exactly 2 items pruned (the 2 oldest: chunk 0 and chunk 1)
    assert pruned == 2
    assert not files[0].exists(), "Oldest file chunk 0 should have been pruned"
    assert not files[1].exists(), "Second oldest file chunk 1 should have been pruned"
    assert files[2].exists(), "Chunk 2 must be preserved after target reached"
    assert files[3].exists(), "Chunk 3 must be preserved"
    assert files[4].exists(), "Newest file chunk 4 must be preserved"

    # Verify database records
    with get_session(engine) as session:
        remaining_items = session.exec(
            select(StorageItem).where(StorageItem.job_id == job_id).order_by(StorageItem.created_at.asc())
        ).all()
        assert len(remaining_items) == 3
        assert remaining_items[0].file_path == str(files[2])
        assert remaining_items[1].file_path == str(files[3])
        assert remaining_items[2].file_path == str(files[4])


def test_prune_fifo_handles_missing_file_gracefully(tmp_path: Path):
    """Verify prune_fifo cleanly handles records where the physical file is already unlinked."""
    db_file = tmp_path / "gc_missing.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_missing_file"
    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=missing")
        session.add(job)
        session.commit()

        phantom_file = tmp_path / "already_deleted.m4a"  # Never created on disk
        register_storage_item(
            session=session,
            job_id=job_id,
            file_path=phantom_file,
            item_type="temp_audio",
            can_delete=True,
        )

        mock_usage = lambda p: DiskUsage(total=100, used=90, free=10, percent_used=0.90)
        # Should not raise FileNotFoundError, unlinks with missing_ok=True
        pruned = prune_fifo(session, threshold=0.85, target_watermark=0.80, disk_usage_fn=mock_usage)
        assert pruned == 1


# ============================================================================
# Section 2: Resume State Detection Adversarial Testing
# ============================================================================

def test_resume_detection_adversarial_matrix(tmp_path: Path):
    """Empirically test determine_resume_state with corrupted, truncated, and 0-byte artifacts."""
    job_id = "job_resume_adversarial"
    jobs_base = tmp_path / "jobs"
    shorts_base = tmp_path / "output" / "shorts"
    job_dir = jobs_base / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. 0-byte audio file -> must fall back to QUEUED
    audio_file = job_dir / "audio.m4a"
    audio_file.write_bytes(b"")
    assert audio_file.stat().st_size == 0
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.QUEUED

    # Valid audio file -> ANALYZING_SIGNALS
    audio_file.write_bytes(b"VALID_AAC_HEADER")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.ANALYZING_SIGNALS

    # 2. Corrupted signals_normalized.json:
    signals_file = job_dir / "signals_normalized.json"

    # Corrupt Case 2A: 0 bytes -> falls back to ANALYZING_SIGNALS
    signals_file.write_bytes(b"")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.ANALYZING_SIGNALS

    # Corrupt Case 2B: Invalid JSON syntax -> falls back to ANALYZING_SIGNALS
    signals_file.write_text("{invalid syntax [[", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.ANALYZING_SIGNALS

    # Corrupt Case 2C: Empty dict or list -> falls back to ANALYZING_SIGNALS
    signals_file.write_text("{}", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.ANALYZING_SIGNALS
    signals_file.write_text("[]", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.ANALYZING_SIGNALS

    # Valid signals file -> TRANSCRIBING
    signals_file.write_text(json.dumps([{"timestamp": 0.0, "composite_hype_score": 50.0}]), encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.TRANSCRIBING

    # 3. Corrupted transcription_words.json:
    tx_file = job_dir / "transcription_words.json"

    # Corrupt Case 3A: 0 bytes -> falls back to TRANSCRIBING
    tx_file.write_bytes(b"")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.TRANSCRIBING

    # Corrupt Case 3B: Truncated JSON syntax -> falls back to TRANSCRIBING
    tx_file.write_text("{\"words\": [{\"word\": \"broken\"", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.TRANSCRIBING

    # Corrupt Case 3C: Empty list -> falls back to TRANSCRIBING
    tx_file.write_text("[]", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.TRANSCRIBING

    # Valid transcription file -> LLM_SCORING
    tx_file.write_text(json.dumps([{"word": "HEY", "start": 0.0, "end": 0.3}]), encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.LLM_SCORING

    # 4. Truncated llm_candidates.json:
    llm_file = job_dir / "llm_candidates.json"

    # Corrupt Case 4A: 0 bytes -> falls back to LLM_SCORING
    llm_file.write_bytes(b"")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.LLM_SCORING

    # Corrupt Case 4B: Incomplete JSON -> falls back to LLM_SCORING
    llm_file.write_text("[{\"clip_id\": \"c1\", \"start_time\": 10.0,", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.LLM_SCORING

    # Corrupt Case 4C: Empty list -> falls back to LLM_SCORING
    llm_file.write_text("[]", encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.LLM_SCORING

    # Valid candidates file -> DOWNLOADING_SEGMENTS
    llm_file.write_text(json.dumps([{"clip_id": "c1", "start": 10.0, "end": 40.0}]), encoding="utf-8")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.DOWNLOADING_SEGMENTS

    # 5. Segments directory check:
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # Corrupt Case 5A: 0-byte mp4 in segments -> still DOWNLOADING_SEGMENTS
    seg1 = seg_dir / "chunk_01.mp4"
    seg1.write_bytes(b"")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.DOWNLOADING_SEGMENTS

    # Corrupt Case 5B: non-mp4 files in segments -> still DOWNLOADING_SEGMENTS
    non_mp4 = seg_dir / "chunk_01.part"
    non_mp4.write_bytes(b"downloading...")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.DOWNLOADING_SEGMENTS

    # Valid segment mp4 (> 0 bytes) -> RENDERING
    seg1.write_bytes(b"MP4_DATA_BYTES")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.RENDERING

    # 6. Final shorts render check:
    shorts_base.mkdir(parents=True, exist_ok=True)
    render_file = shorts_base / f"{job_id}_short.mp4"

    # Corrupt Case 6A: 0-byte final short -> falls back to RENDERING
    render_file.write_bytes(b"")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.RENDERING

    # Valid finalized short (> 0 bytes) -> COMPLETED
    render_file.write_bytes(b"FINAL_VIDEO_STREAM")
    assert determine_resume_state(job_id, jobs_base, shorts_base) == JobStatus.COMPLETED


# ============================================================================
# Section 3: CLI Edge Cases & Graceful Error Exits
# ============================================================================

def test_cli_run_unknown_preset_exits_gracefully(tmp_path: Path, monkeypatch):
    """Assert autoclip run with an unknown preset name exits with code 1 and error message."""
    db_file = tmp_path / "cli_edge.db"
    cli_engine = get_engine(f"sqlite:///{db_file}")

    monkeypatch.setattr("src.core.database._engine", cli_engine)
    monkeypatch.setattr("src.cli.get_session", lambda: get_session(cli_engine))
    monkeypatch.setattr("src.cli.init_db", lambda: init_db(cli_engine))

    runner = CliRunner()
    result = runner.invoke(cli, [
        "run",
        "--url", "https://youtube.com/watch?v=xyz",
        "--preset", "nonexistent_streamer_preset_xyz",
    ])

    # Must exit with non-zero code
    assert result.exit_code != 0
    assert "Error: Preset 'nonexistent_streamer_preset_xyz' not found" in result.output
    assert "Available presets:" in result.output


def test_cli_status_nonexistent_job_exits_gracefully(tmp_path: Path, monkeypatch):
    """Assert autoclip status with a nonexistent job ID exits with code 1 and error message."""
    db_file = tmp_path / "cli_edge_status.db"
    cli_engine = get_engine(f"sqlite:///{db_file}")

    monkeypatch.setattr("src.core.database._engine", cli_engine)
    monkeypatch.setattr("src.cli.get_session", lambda: get_session(cli_engine))
    monkeypatch.setattr("src.cli.init_db", lambda: init_db(cli_engine))

    runner = CliRunner()
    result = runner.invoke(cli, ["status", "job_does_not_exist_404"])

    assert result.exit_code != 0
    assert "Error: Job 'job_does_not_exist_404' not found" in result.output


def test_cli_resume_nonexistent_job_exits_gracefully(tmp_path: Path, monkeypatch):
    """Assert autoclip resume with an invalid/nonexistent job ID exits with code 1 and error message."""
    db_file = tmp_path / "cli_edge_resume.db"
    cli_engine = get_engine(f"sqlite:///{db_file}")

    monkeypatch.setattr("src.core.database._engine", cli_engine)
    monkeypatch.setattr("src.cli.get_session", lambda: get_session(cli_engine))
    monkeypatch.setattr("src.cli.init_db", lambda: init_db(cli_engine))

    runner = CliRunner()
    result = runner.invoke(cli, ["resume", "job_does_not_exist_500"])

    assert result.exit_code != 0
    assert "Error: Job 'job_does_not_exist_500' not found" in result.output


def test_cli_run_known_presets_succeed(tmp_path: Path, monkeypatch):
    """Assert autoclip run with valid presets (default and ishowspeed) succeeds with code 0."""
    db_file = tmp_path / "cli_edge_valid.db"
    cli_engine = get_engine(f"sqlite:///{db_file}")

    monkeypatch.setattr("src.core.database._engine", cli_engine)
    monkeypatch.setattr("src.cli.get_session", lambda: get_session(cli_engine))
    monkeypatch.setattr("src.cli.init_db", lambda: init_db(cli_engine))

    runner = CliRunner()

    # 1. Preset: default
    res_default = runner.invoke(cli, [
        "run",
        "--url", "https://youtube.com/watch?v=default",
        "--preset", "default",
        "--job-id", "job_valid_default",
    ])
    assert res_default.exit_code == 0
    assert "AutoClip Job Enqueued" in res_default.output

    # 2. Preset: ishowspeed
    res_speed = runner.invoke(cli, [
        "run",
        "--url", "https://youtube.com/watch?v=speed",
        "--preset", "ishowspeed",
        "--job-id", "job_valid_speed",
    ])
    assert res_speed.exit_code == 0
    assert "AutoClip Job Enqueued" in res_speed.output
