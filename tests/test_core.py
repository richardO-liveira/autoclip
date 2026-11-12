"""Unit tests for AutoClip Core: Models, Database WAL, FSM, Storage GC, Presets, and CLI."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import List
import uuid

from click.testing import CliRunner
import pytest
from pydantic import ValidationError
from sqlmodel import Session, create_engine, select

from src.cli import cli
from src.core.database import (
    DEFAULT_DB_PATH,
    get_engine,
    get_session,
    init_db,
)
from src.core.fsm import (
    FSMError,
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
    CreatorPreset,
    CropBox,
    Job,
    JobStatus,
    LayoutMode,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    StorageItem,
    SubtitlePreset,
    TranscriptionData,
    TranscriptionWord,
    ViralClipsResponse,
    utc_now,
)
from src.core.presets import (
    get_preset_path,
    list_presets,
    load_preset,
    save_preset,
)
from src.core.storage import (
    DiskUsage,
    StorageProtectionError,
    assert_safe_for_deletion,
    get_disk_usage,
    is_watermark_exceeded,
    mark_job_artifacts_deletable,
    prune_fifo,
    register_storage_item,
)


# ============================================================================
# 1. Models Validation Tests
# ============================================================================

def test_models_validation():
    """Verify contracts, validators, and properties across all core Pydantic models."""
    # 1. NormalizedSignalPoint & SignalsData
    p1 = NormalizedSignalPoint(
        timestamp=0.0,
        audio_rms_db=-24.5,
        vad_probability=0.85,
        heatmap_intensity=0.1,
        chat_density=12.0,
        composite_hype_score=45.0,
    )
    p2 = NormalizedSignalPoint(
        timestamp=1.0,
        audio_rms_db=-14.0,
        vad_probability=0.98,
        heatmap_intensity=0.9,
        chat_density=80.0,
        composite_hype_score=85.0,
    )
    signals_data = SignalsData(
        video_id="test_vid_01",
        duration_seconds=10.0,
        sampling_rate_hz=1.0,
        signals=[p1, p2],
    )
    assert signals_data.average_hype() == (45.0 + 85.0) / 2
    assert signals_data.get_point_at(0.2) == p1
    assert signals_data.get_point_at(0.9) == p2

    empty_signals = SignalsData(video_id="empty", duration_seconds=0.0)
    assert empty_signals.average_hype() == 0.0
    assert empty_signals.get_point_at(5.0) is None

    # 2. TranscriptionWord validation
    valid_word = TranscriptionWord(word="LET'S", start=1.2, end=1.5, probability=0.99)
    assert valid_word.duration == pytest.approx(0.3, rel=1e-3)

    # Invalid timestamp (end < start) must raise ValidationError
    with pytest.raises(ValidationError):
        TranscriptionWord(word="INVALID", start=2.0, end=1.0)

    # 3. TranscriptionData
    w1 = TranscriptionWord(word="Hello", start=0.0, end=0.5)
    w2 = TranscriptionWord(word="world", start=0.6, end=1.0)
    w3 = TranscriptionWord(word="again", start=2.0, end=2.5)
    tx = TranscriptionData(language="en", duration_seconds=3.0, words=[w1, w2, w3])
    assert tx.full_text() == "Hello world again"
    assert tx.get_words_in_range(0.0, 0.8) == [w1, w2]
    assert tx.get_words_in_range(1.5, 3.0) == [w3]

    # 4. ClipCandidate
    cand_no_hook = ClipCandidate(
        clip_id="cand_1",
        start_time=10.0,
        end_time=45.0,
        virality_score=88.5,
        hook_strength=80.0,
        suggested_title_overlay="INSANE CLUTCH",
        caption_text="Watch this reaction!",
        hashtags=["#gaming", "#clutch"],
    )
    assert cand_no_hook.duration == 35.0
    assert not cand_no_hook.has_cold_open

    cand_with_hook = ClipCandidate(
        clip_id="cand_2",
        start_time=10.0,
        end_time=45.0,
        cold_open_start=40.0,
        cold_open_end=42.5,
        virality_score=92.0,
        suggested_title_overlay="WHAT HAPPENED?",
        caption_text="Wait till the end",
    )
    assert cand_with_hook.has_cold_open

    response = ViralClipsResponse(
        window_index=0,
        analyzed_duration_seconds=300.0,
        candidates=[cand_no_hook, cand_with_hook],
    )
    assert len(response.candidates) == 2

    # 5. CropBox
    box = CropBox(x=1440, y=600, width=480, height=480)
    assert box.to_ffmpeg_crop() == "crop=480:480:1440:600"

    # 6. Presets
    sub_preset = SubtitlePreset()
    assert sub_preset.font_name == "Montserrat ExtraBold"
    assert sub_preset.font_size == 54
    assert sub_preset.alignment == 2

    creator_preset = CreatorPreset(
        creator_id="speed",
        name="Speed",
        camera_crop=box,
    )
    assert creator_preset.platform == PlatformType.YOUTUBE
    assert creator_preset.min_virality_score == 75.0
    assert creator_preset.camera_crop.width == 480


# ============================================================================
# 2. Database WAL & Cascading Tests
# ============================================================================

def test_database_wal_and_cascading(tmp_path):
    """Verify SQLite WAL pragmas, session context manager, and cascading foreign keys."""
    db_file = tmp_path / "test_wal.db"
    engine = get_engine(f"sqlite:///{db_file}")

    # 1. Assert SQLite pragmas are enforced via engine connect listener
    with engine.connect() as conn:
        journal_mode = conn.exec_driver_sql("PRAGMA journal_mode;").scalar()
        busy_timeout = conn.exec_driver_sql("PRAGMA busy_timeout;").scalar()
        synchronous = conn.exec_driver_sql("PRAGMA synchronous;").scalar()
        foreign_keys = conn.exec_driver_sql("PRAGMA foreign_keys;").scalar()

        assert str(journal_mode).lower() == "wal"
        assert busy_timeout == 5000
        assert synchronous == 1  # 1 corresponds to NORMAL in SQLite
        assert foreign_keys == 1

    init_db(engine)

    # 2. Insert Job with child Clips and StorageItems
    job_id = "job_wal_001"
    with get_session(engine) as session:
        job = Job(
            id=job_id,
            source_url="https://youtube.com/watch?v=abcdef",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.QUEUED,
        )
        session.add(job)

        clip1 = Clip(
            id="clip_001",
            job_id=job_id,
            start_time=10.0,
            end_time=40.0,
            virality_score=85.0,
        )
        clip1.set_hashtags(["#shorts", "#speed"])
        session.add(clip1)

        clip2 = Clip(
            id="clip_002",
            job_id=job_id,
            start_time=50.0,
            end_time=80.0,
            virality_score=90.0,
            hashtags="tag1, tag2",  # Comma delimited fallback
        )
        session.add(clip2)

        storage1 = StorageItem(
            id="st_001",
            job_id=job_id,
            file_path=str(tmp_path / "audio.m4a"),
            item_type="temp_audio",
        )
        storage2 = StorageItem(
            id="st_002",
            job_id=job_id,
            file_path=str(tmp_path / "render.mp4"),
            item_type="final_render",
        )
        session.add(storage1)
        session.add(storage2)

    # 3. Verify retrieval & hashtags helper
    with get_session(engine) as session:
        queried_job = session.exec(select(Job).where(Job.id == job_id)).one()
        assert len(queried_job.clips) == 2
        assert len(queried_job.storage_items) == 2

        c1 = session.exec(select(Clip).where(Clip.id == "clip_001")).one()
        assert c1.get_hashtags() == ["#shorts", "#speed"]

        c2 = session.exec(select(Clip).where(Clip.id == "clip_002")).one()
        assert c2.get_hashtags() == ["tag1", "tag2"]

    # 4. Verify cascading deletion: deleting Job removes child Clips and StorageItems
    with get_session(engine) as session:
        queried_job = session.exec(select(Job).where(Job.id == job_id)).one()
        session.delete(queried_job)

    with get_session(engine) as session:
        remaining_jobs = session.exec(select(Job)).all()
        remaining_clips = session.exec(select(Clip)).all()
        remaining_storage = session.exec(select(StorageItem)).all()

        assert len(remaining_jobs) == 0
        assert len(remaining_clips) == 0
        assert len(remaining_storage) == 0


# ============================================================================
# 3. FSM Transitions & Retry Limit Tests
# ============================================================================

def test_fsm_transitions_and_retry_limit(tmp_path):
    """Verify linear progression, illegal transitions, retry counts, and terminal statuses."""
    db_file = tmp_path / "test_fsm.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_fsm_test"
    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=111")
        session.add(job)

    # Step through linear pipeline states
    expected_order = [
        JobStatus.DOWNLOADING_AUDIO,
        JobStatus.ANALYZING_SIGNALS,
        JobStatus.TRANSCRIBING,
        JobStatus.LLM_SCORING,
        JobStatus.DOWNLOADING_SEGMENTS,
        JobStatus.RENDERING,
        JobStatus.COMPLETED,
    ]

    with get_session(engine) as session:
        job = session.exec(select(Job).where(Job.id == job_id)).one()
        fsm = JobStateMachine(job, session, base_jobs_dir=tmp_path)
        assert fsm.get_current_status() == JobStatus.QUEUED

        for target in expected_order:
            fsm.transition_to(target)
            assert fsm.get_current_status() == target

        # Completed is terminal
        assert JobStatus.COMPLETED.is_terminal()
        with pytest.raises(InvalidStateTransitionError):
            fsm.transition_to(JobStatus.DOWNLOADING_AUDIO)

    # Verify illegal state jump
    job_id2 = "job_illegal_jump"
    with get_session(engine) as session:
        job2 = Job(id=job_id2, source_url="https://youtube.com/watch?v=222")
        session.add(job2)
        fsm2 = JobStateMachine(job2, session, base_jobs_dir=tmp_path)

        with pytest.raises(InvalidStateTransitionError):
            fsm2.transition_to(JobStatus.RENDERING)

    # Verify failure & retry limits
    job_id3 = "job_retry_limit"
    with get_session(engine) as session:
        job3 = Job(
            id=job_id3,
            source_url="https://youtube.com/watch?v=333",
            max_retries=2,
        )
        session.add(job3)
        fsm3 = JobStateMachine(job3, session, base_jobs_dir=tmp_path)

        assert fsm3.can_retry
        fsm3.fail("Attempt 1 failure")
        assert fsm3.get_current_status() == JobStatus.FAILED
        assert job3.retry_count == 1
        assert fsm3.can_retry

        # Resume to QUEUED
        fsm3.transition_to(JobStatus.QUEUED, is_resume=True)
        assert fsm3.get_current_status() == JobStatus.QUEUED
        assert job3.error_message is None

        # Second failure reaches max_retries
        fsm3.fail("Attempt 2 failure")
        assert job3.retry_count == 2
        assert not fsm3.can_retry
        assert JobStatus.FAILED.is_terminal()


# ============================================================================
# 4. Atomic Checkpointing & Resume Tests
# ============================================================================

def test_atomic_checkpoint_and_resume(tmp_path):
    """Verify atomic JSON writing, checkpoint persistence, and disk artifact recovery."""
    # 1. Test atomic_write_json
    target_file = tmp_path / "state.json"
    data = {"status": "SUCCESS", "count": 42}
    written = atomic_write_json(target_file, data)
    assert written.exists()

    with open(written, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded == data

    # Ensure no leftover temp files in directory
    tmps = list(tmp_path.glob(".*.tmp.*"))
    assert len(tmps) == 0

    # 2. Test JobStateMachine.save_checkpoint
    db_file = tmp_path / "test_checkpoint.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_ckpt_01"
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"

    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=ckpt")
        session.add(job)
        fsm = JobStateMachine(job, session, base_jobs_dir=jobs_dir)
        checkpoint_path = fsm.save_checkpoint({
            "audio_path": "/storage/audio.m4a",
            "duration_seconds": 180.0,
        })
        assert checkpoint_path.exists()
        assert job.audio_path == "/storage/audio.m4a"
        assert job.duration_seconds == 180.0

    # 3. Test determine_resume_state backwards inspection
    specific_job_dir = jobs_dir / job_id
    specific_job_dir.mkdir(parents=True, exist_ok=True)

    # Empty job dir -> QUEUED
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.QUEUED

    # Audio exists -> ANALYZING_SIGNALS
    audio_path = specific_job_dir / "audio.m4a"
    audio_path.write_text("synthetic_audio_data")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.ANALYZING_SIGNALS

    # Signals exists -> TRANSCRIBING
    signals_path = specific_job_dir / "signals_normalized.json"
    signals_path.write_text(json.dumps([{"t": 1.0, "rms": -12}]))
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.TRANSCRIBING

    # Transcription exists -> LLM_SCORING
    tx_path = specific_job_dir / "transcription_words.json"
    tx_path.write_text(json.dumps([{"w": "hi", "s": 0.0, "e": 0.5}]))
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.LLM_SCORING

    # Candidates exists -> DOWNLOADING_SEGMENTS
    llm_path = specific_job_dir / "llm_candidates.json"
    llm_path.write_text(json.dumps([{"clip_id": "c1", "start": 10}]))
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    # Segments exist -> RENDERING
    seg_dir = specific_job_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "seg1.mp4").write_text("mp4_data")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.RENDERING

    # Final shorts render exists -> COMPLETED
    shorts_dir.mkdir(parents=True, exist_ok=True)
    (shorts_dir / f"{job_id}_clip_01.mp4").write_text("final_mp4")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.COMPLETED

    # 4. Corrupted file resilience: if transcription_words.json is corrupted JSON, falls back gracefully
    (shorts_dir / f"{job_id}_clip_01.mp4").unlink()
    (seg_dir / "seg1.mp4").unlink()
    llm_path.unlink()
    tx_path.write_text("{CORRUPT_JSON_CONTENT")
    # Should fall back to valid signals_normalized.json -> TRANSCRIBING
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.TRANSCRIBING


# ============================================================================
# 5. Storage Watermark & FIFO Pruning Tests
# ============================================================================

def test_storage_watermark_and_fifo_pruning(tmp_path):
    """Verify watermark detection, safety assertions, and FIFO garbage collection."""
    # 1. Disk usage calculation
    usage = get_disk_usage(tmp_path)
    assert usage.total > 0
    assert usage.used > 0
    assert usage.free > 0
    assert 0.0 <= usage.percent_used <= 1.0

    assert not is_watermark_exceeded(tmp_path, threshold=1.0)
    assert is_watermark_exceeded(tmp_path, threshold=0.0)

    # 2. Safety assertions
    # Unsafe if can_delete is False
    with pytest.raises(StorageProtectionError):
        assert_safe_for_deletion("/tmp/audio.m4a", item_type="temp_audio", can_delete=False)

    # Unsafe if final render
    with pytest.raises(StorageProtectionError):
        assert_safe_for_deletion("/tmp/render.mp4", item_type="final_render", can_delete=True)
    with pytest.raises(StorageProtectionError):
        assert_safe_for_deletion("/home/antigravity/output/shorts/clip1.mp4", item_type="short", can_delete=True)

    # Unsafe if JSON metadata
    with pytest.raises(StorageProtectionError):
        assert_safe_for_deletion("/tmp/signals_normalized.json", item_type="signals_json", can_delete=True)
    with pytest.raises(StorageProtectionError):
        assert_safe_for_deletion("/tmp/metadata.json", item_type="raw_segment", can_delete=True)

    # Safe for transient items
    assert_safe_for_deletion("/tmp/temp_audio.m4a", item_type="temp_audio", can_delete=True)
    assert_safe_for_deletion("/tmp/raw_01.mp4", item_type="raw_segment", can_delete=True)

    # 3. StorageItem registration & mark_job_artifacts_deletable
    db_file = tmp_path / "test_storage.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    job_id = "job_gc_01"
    file_audio = tmp_path / "temp_audio.m4a"
    file_audio.write_text("audio")
    file_segment = tmp_path / "raw_seg.mp4"
    file_segment.write_text("segment")
    file_render = tmp_path / "final.mp4"
    file_render.write_text("render")
    file_json = tmp_path / "signals.json"
    file_json.write_text("{}")

    with get_session(engine) as session:
        job = Job(id=job_id, source_url="https://youtube.com/watch?v=gc")
        session.add(job)

        it_audio = register_storage_item(session, job_id, file_audio, "temp_audio")
        it_seg = register_storage_item(session, job_id, file_segment, "raw_segment")
        it_render = register_storage_item(session, job_id, file_render, "final_render")
        it_json = register_storage_item(session, job_id, file_json, "signals_json")

        assert not it_audio.can_delete
        assert it_audio.size_bytes > 0

        marked = mark_job_artifacts_deletable(session, job_id)
        assert len(marked) == 2  # temp_audio and raw_segment

        session.refresh(it_audio)
        session.refresh(it_seg)
        session.refresh(it_render)
        session.refresh(it_json)

        assert it_audio.can_delete
        assert it_seg.can_delete
        assert not it_render.can_delete
        assert not it_json.can_delete

    # 4. FIFO Pruning with simulated usage drop
    f1 = tmp_path / "fifo_oldest.m4a"
    f1.write_text("oldest")
    f2 = tmp_path / "fifo_middle.m4a"
    f2.write_text("middle")
    f3 = tmp_path / "fifo_newest.m4a"
    f3.write_text("newest")

    with get_session(engine) as session:
        base_time = utc_now() - timedelta(hours=2)
        item1 = register_storage_item(session, job_id, f1, "temp_audio", can_delete=True)
        item1.created_at = base_time
        session.add(item1)

        item2 = register_storage_item(session, job_id, f2, "temp_audio", can_delete=True)
        item2.created_at = base_time + timedelta(minutes=30)
        session.add(item2)

        item3 = register_storage_item(session, job_id, f3, "temp_audio", can_delete=True)
        item3.created_at = base_time + timedelta(hours=1)
        session.add(item3)

    # State machine for mock disk usage
    simulated_percentages = [0.90, 0.82, 0.78]  # Drops below target 0.80 after 2 deletions
    sim_index = 0

    def mock_usage(path):
        nonlocal sim_index
        pct = simulated_percentages[min(sim_index, len(simulated_percentages) - 1)]
        sim_index += 1
        return DiskUsage(total=1000, used=int(1000 * pct), free=int(1000 * (1 - pct)), percent_used=pct)

    with get_session(engine) as session:
        pruned = prune_fifo(
            session=session,
            base_path=tmp_path,
            threshold=0.85,
            target_watermark=0.80,
            disk_usage_fn=mock_usage,
        )

    # Exactly 2 items pruned in FIFO order (oldest first)
    assert pruned == 2
    assert not f1.exists()  # Oldest unlinked
    assert not f2.exists()  # Middle unlinked
    assert f3.exists()      # Newest preserved after target reached


# ============================================================================
# 6. Presets Loading & Fallback Tests
# ============================================================================

def test_presets_loading_and_fallback(tmp_path):
    """Verify loading of presets, validation of IShowSpeed geometry, and fallback behavior."""
    # 1. Load IShowSpeed preset from configs/presets/
    speed_preset = load_preset("ishowspeed")
    assert speed_preset.creator_id == "ishowspeed"
    assert speed_preset.name == "IShowSpeed"
    assert speed_preset.platform == PlatformType.YOUTUBE
    assert speed_preset.layout_mode == LayoutMode.SPLIT_SCREEN_PRESET

    # Assert exact crop coordinates
    assert speed_preset.camera_crop.x == 1440
    assert speed_preset.camera_crop.y == 600
    assert speed_preset.camera_crop.width == 480
    assert speed_preset.camera_crop.height == 480

    assert speed_preset.gameplay_crop.x == 474
    assert speed_preset.gameplay_crop.y == 0
    assert speed_preset.gameplay_crop.width == 972
    assert speed_preset.gameplay_crop.height == 1080

    # Subtitle styling assertions
    sub = speed_preset.subtitle_preset
    assert sub.font_name == "Montserrat ExtraBold"
    assert sub.font_size == 54
    assert sub.primary_color == "&H00FFFFFF"
    assert sub.highlight_color == "&H0000FFFF"
    assert sub.outline_color == "&H00000000"
    assert sub.outline_width == 4
    assert sub.shadow_depth == 2
    assert sub.alignment == 2
    assert sub.margin_v == 280
    assert sub.words_per_line == 3
    assert sub.uppercase is True

    # Viral score and hook parameters
    assert speed_preset.min_virality_score == 75.0
    assert "reactions" in speed_preset.focus_prompt.lower()
    assert speed_preset.enable_cold_open is True
    assert speed_preset.cold_open_duration_seconds == 2.5

    # 2. Load default preset
    default_preset = load_preset("default")
    assert default_preset.creator_id == "default"

    # 3. Verify fallback on unknown preset name
    fallback_preset = load_preset("completely_unknown_streamer_xyz")
    assert fallback_preset.creator_id == "default"

    # 4. List presets
    presets_list = list_presets()
    assert "ishowspeed" in presets_list
    assert "default" in presets_list

    # 5. Save and reload a custom preset
    custom = CreatorPreset(
        creator_id="streamer_x",
        name="Streamer X",
        focus_prompt="hyped clutches",
    )
    saved_path = save_preset(custom, base_dir=tmp_path)
    assert saved_path.exists()
    reloaded = load_preset("streamer_x", base_dir=tmp_path)
    assert reloaded.creator_id == "streamer_x"
    assert reloaded.focus_prompt == "hyped clutches"


# ============================================================================
# 7. CLI Commands Tests
# ============================================================================

def test_cli_commands(tmp_path, monkeypatch):
    """Verify click CLI commands: autoclip run, autoclip status, and autoclip resume."""
    db_file = tmp_path / "cli_test.db"
    cli_engine = get_engine(f"sqlite:///{db_file}")

    # Patch default engine in database module to use isolated test DB
    monkeypatch.setattr("src.core.database._engine", cli_engine)
    monkeypatch.setattr("src.cli.get_session", lambda: get_session(cli_engine))
    monkeypatch.setattr("src.cli.init_db", lambda: init_db(cli_engine))

    runner = CliRunner()

    # 1. autoclip run
    job_id = "job_cli_test_101"
    result_run = runner.invoke(cli, [
        "run",
        "--url", "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "--preset", "ishowspeed",
        "--job-id", job_id,
    ])
    assert result_run.exit_code == 0
    assert "AutoClip Job Enqueued" in result_run.output
    assert job_id in result_run.output
    assert "QUEUED" in result_run.output

    # 2. autoclip status for existing job
    result_status = runner.invoke(cli, ["status", job_id])
    assert result_status.exit_code == 0
    assert f"AutoClip Job Status: {job_id}" in result_status.output
    assert "QUEUED" in result_status.output
    assert "ishowspeed" in result_status.output

    # 3. autoclip resume for existing job (already verified resume state)
    result_resume = runner.invoke(cli, ["resume", job_id])
    assert result_resume.exit_code == 0
    assert "already at its verified resume state" in result_resume.output or "Successfully resumed" in result_resume.output

    # 4. autoclip status for non-existent job
    result_not_found = runner.invoke(cli, ["status", "non_existent_job_999"])
    assert result_not_found.exit_code != 0
    assert "Error: Job 'non_existent_job_999' not found" in result_not_found.output
