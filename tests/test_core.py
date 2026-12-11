"""Unit tests for AutoClip Core: Models, Database WAL, FSM, Storage GC, Presets, and Local Paths."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import List
import uuid

import pytest
from pydantic import ValidationError
from sqlmodel import Session, create_engine, select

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
    ContentType,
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
        composite_hype_score=45.0,
    )
    p2 = NormalizedSignalPoint(
        timestamp=1.0,
        audio_rms_db=-14.0,
        vad_probability=0.98,
        heatmap_intensity=0.9,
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
        assert busy_timeout == 30000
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
    audio_path.write_text("synthetic_audio_data" * 100)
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
    (shorts_dir / f"{job_id}_c1.mp4").write_text("final_mp4")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.COMPLETED

    # 4. Corrupted file resilience: if transcription_words.json is corrupted JSON, falls back gracefully
    (shorts_dir / f"{job_id}_c1.mp4").unlink()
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
        assert_safe_for_deletion(str(tmp_path / "output" / "shorts" / "clip1.mp4"), item_type="short", can_delete=True)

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
    """Verify loading of curated built-in presets, legacy JSON compatibility, and fallback behavior."""
    # 1. Load single Auto Director v2 built-in preset from configs/presets/
    presets_list = list_presets()
    assert "ishowspeed" not in presets_list
    assert presets_list == ["default"]
    loaded = load_preset("default")
    assert loaded.creator_id == "default"
    assert loaded.profile_version == 2
    assert loaded.content_type == ContentType.VIDEO
    assert loaded.layout_mode == LayoutMode.AUTO_ADAPTIVE
    assert loaded.enable_cold_open is False
    assert loaded.subtitle_preset.font_name == "Montserrat ExtraBold"
    assert loaded.min_virality_score == 75.0
    assert loaded.description.strip() != ""

    # 2. Verify legacy preset JSON without description / content_type defaults safely
    legacy_path = tmp_path / "legacy_streamer.json"
    legacy_path.write_text(
        json.dumps(
            {
                "creator_id": "legacy_streamer",
                "name": "Legacy Streamer",
                "layout_mode": "split_screen_preset",
            }
        ),
        encoding="utf-8",
    )
    legacy_loaded = load_preset(legacy_path)
    assert legacy_loaded.creator_id == "legacy_streamer"
    assert legacy_loaded.content_type == ContentType.LIVE
    assert legacy_loaded.description == ""

    # 3. Verify fallback on unknown preset name
    fallback_preset = load_preset("completely_unknown_streamer_xyz")
    assert fallback_preset.creator_id == "default"

    # 4. Save and reload a custom preset with description and content_type
    custom = CreatorPreset(
        creator_id="canal_video_x",
        name="Canal Vídeo X",
        description="Cortes educativos com foco em storytelling.",
        content_type=ContentType.VIDEO,
        focus_prompt="explicações completas",
    )
    saved_path = save_preset(custom, base_dir=tmp_path)
    assert saved_path.exists()
    reloaded = load_preset("canal_video_x", base_dir=tmp_path)
    assert reloaded.creator_id == "canal_video_x"
    assert reloaded.content_type == ContentType.VIDEO
    assert reloaded.description == "Cortes educativos com foco em storytelling."
    assert reloaded.focus_prompt == "explicações completas"


# ============================================================================
# 7. Local File URI Resolution & Local Fallback Tests
# ============================================================================


def test_resolve_local_file_path_windows_uris(tmp_path):
    """Verify resolve_local_file_path handles raw Windows paths, file:// URIs, and remote URLs."""
    from src.ingestors.ytdlp_ingestor import resolve_local_file_path

    spaced = tmp_path / "my stream 01.mp4"
    spaced.write_bytes(b"mp4")

    assert resolve_local_file_path(str(spaced)) == spaced
    assert resolve_local_file_path(spaced.as_uri()) == spaced
    assert resolve_local_file_path("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is None
    assert resolve_local_file_path("file:///nonexistent_autoclip_path/missing.mp4") is None


def test_local_peak_fallback_when_no_gemini_key(tmp_path, monkeypatch):
    """Pipeline selects non-overlapping local energy peaks when Gemini key is absent."""
    from src.core.models import ClipStatus
    from src.pipeline import AutoClipPipeline

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.gui.settings_store.get_gemini_api_key", lambda: None)

    init_db()
    preset = CreatorPreset(
        creator_id="fallback_test",
        name="Fallback Test",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        duration_target=(10.0, 20.0),
    )
    save_preset(preset)
    job_id = "job_local_fallback"
    job = Job(
        id=job_id,
        source_url="sample.mp4",
        platform=PlatformType.LOCAL,
        creator_preset_id=preset.creator_id,
        status=JobStatus.TRANSCRIBING,
        duration_seconds=90.0,
    )
    signals = SignalsData(
        video_id="vid",
        duration_seconds=90.0,
        sampling_rate_hz=1.0,
        signals=[
            NormalizedSignalPoint(
                timestamp=float(t),
                audio_rms_db=-10.0 if t in (15, 48, 75) else -35.0,
                vad_probability=0.9 if t in (15, 48, 75) else 0.1,
                heatmap_intensity=0.0,
                composite_hype_score=95.0 if t == 48 else 85.0 if t == 15 else 78.0 if t == 75 else 15.0,
            )
            for t in range(90)
        ],
    )
    transcript = TranscriptionData(
        video_id="vid",
        language="pt",
        duration_seconds=90.0,
        words=[
            TranscriptionWord(word="olha", start=14.0, end=14.4, probability=0.95),
            TranscriptionWord(word="isso", start=47.0, end=47.5, probability=0.95),
        ],
    )

    with get_session() as s:
        s.add(job)
        s.commit()
        s.refresh(job)
        pipeline = AutoClipPipeline(
            job=job,
            session=s,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            gemini_api_key=None,
        )
        candidates = pipeline._stage_llm_scoring(transcript, signals, max_clips=3)
        cand_file = pipeline.job_dir / "llm_candidates.json"
        assert cand_file.is_file()

    assert len(candidates) >= 2
    candidates_sorted = sorted(candidates, key=lambda c: c.start_time)
    for idx in range(len(candidates_sorted) - 1):
        assert candidates_sorted[idx].end_time <= candidates_sorted[idx + 1].start_time
    assert all(0.0 <= c.start_time < c.end_time <= 90.0 for c in candidates_sorted)
    assert all(0.0 <= c.virality_score <= 100.0 for c in candidates_sorted)


def test_cold_open_out_of_bounds_skips_cleanly(tmp_path):
    """Out-of-bounds cold open timestamps skip cold open without failing FFmpeg."""
    import subprocess
    from src.core.config import discover_ffmpeg
    from src.video_engine.renderer import VideoRenderEngine

    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin
    src_mp4 = tmp_path / "short_src.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-t", "3.0", "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac", "-shortest", str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    preset = CreatorPreset(
        creator_id="co_oob",
        name="Cold Open OOB",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        enable_cold_open=True,
    )
    clip = ClipCandidate(
        clip_id="oob_1",
        start_time=0.0,
        end_time=2.0,
        virality_score=70,
        hook_strength=70,
        cold_open_start=5.0,
        cold_open_end=8.0,
    )
    out_mp4 = tmp_path / "out_oob.mp4"
    result = VideoRenderEngine(threads=1, ffmpeg_path=ffmpeg_bin).render_clip(
        source_video_path=src_mp4,
        clip=clip,
        words=[],
        preset=preset,
        output_path=out_mp4,
        temp_dir=tmp_path / "work",
    )
    assert result.is_valid
    assert result.output_path.exists()
    assert result.duration_seconds == pytest.approx(2.0, abs=0.2)


def test_whisper_engine_falls_back_to_cpu_on_missing_cublas(monkeypatch, tmp_path):
    from src.transcription import whisper_engine as we

    calls = []

    class _FakeWord:
        word = "ola"
        start = 0.0
        end = 0.4
        probability = 0.99

    class _FakeSeg:
        words = [_FakeWord()]
        end = 0.4

    class _FakeInfo:
        language = "pt"
        duration = 0.4

    class _FakeWhisperModel:
        def __init__(self, model_size, device, compute_type, cpu_threads):
            calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

        def transcribe(self, *_args, **_kwargs):
            return iter([_FakeSeg()]), _FakeInfo()

    monkeypatch.setattr(we, "WhisperModel", _FakeWhisperModel)
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    engine = we.WhisperTranscriptionEngine(
        model_size="small",
        device="cuda",
        compute_type="float16",
        cpu_threads=2,
    )
    data = engine.transcribe(audio)

    assert calls == [("cuda", "float16"), ("cpu", "int8")]
    assert engine.device == "cpu"
    assert engine.compute_type == "int8"
    assert len(data.words) == 1
    assert data.words[0].word == "ola"


def test_whisper_engine_streams_progress_incrementally(monkeypatch, tmp_path):
    from src.transcription import whisper_engine as we

    class _FakeWord:
        def __init__(self, word, start, end):
            self.word = word
            self.start = start
            self.end = end
            self.probability = 0.95

    class _FakeSeg:
        def __init__(self, words, end):
            self.words = words
            self.end = end

    class _FakeInfo:
        language = "pt"
        duration = 10.0

    seen_progress = []

    class _StreamingModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def transcribe(self, *_args, **_kwargs):
            def _gen():
                yield _FakeSeg([_FakeWord("um", 0.0, 2.0)], 2.0)
                # Progress must already be emitted for segment 1 before segment 2 is pulled
                assert len(seen_progress) == 1
                yield _FakeSeg([_FakeWord("dois", 2.0, 10.0)], 10.0)

            return _gen(), _FakeInfo()

    monkeypatch.setattr(we, "WhisperModel", _StreamingModel)
    audio = tmp_path / "stream.wav"
    audio.write_bytes(b"RIFF")

    engine = we.WhisperTranscriptionEngine(model_size="small", device="cpu", compute_type="int8")
    data = engine.transcribe(audio, on_progress=lambda r, msg: seen_progress.append((r, msg)))

    assert len(seen_progress) == 2
    assert seen_progress[0][0] == pytest.approx(0.2)
    assert seen_progress[1][0] == pytest.approx(1.0)
    assert [w.word for w in data.words] == ["um", "dois"]


def test_atomic_replace_with_retry_handles_winerror32(tmp_path, monkeypatch):
    """atomic_replace_with_retry retries WinError 32 PermissionError with exponential backoff."""
    import os
    from src.core import fsm

    src = tmp_path / "src.tmp"
    dst = tmp_path / "dst.mp4"
    src.write_bytes(b"payload")
    dst.write_bytes(b"old")

    sleep_delays: list[float] = []
    monkeypatch.setattr(fsm.time, "sleep", lambda d: sleep_delays.append(d))

    real_replace = os.replace
    attempts_seen = {"n": 0}

    def flaky_replace(s, d):
        attempts_seen["n"] += 1
        if attempts_seen["n"] < 3:
            err = PermissionError("sharing violation")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return real_replace(s, d)

    monkeypatch.setattr(fsm.os, "replace", flaky_replace)

    fsm.atomic_replace_with_retry(src, dst, attempts=5)
    assert attempts_seen["n"] == 3
    assert sleep_delays == [pytest.approx(0.2), pytest.approx(0.4)]
    assert dst.read_bytes() == b"payload"
    assert not src.exists()


def test_init_db_caches_initialized_engines_and_reset_clears(tmp_path, monkeypatch):
    """init_db skips repeated create_all/migrations for cached engines until reset_engine()."""
    from sqlmodel import SQLModel
    from src.core import database

    database.reset_engine()
    try:
        db_file = tmp_path / "cached.db"
        engine = get_engine(f"sqlite:///{db_file}")

        create_calls = 0
        migrate_calls = 0
        orig_create_all = SQLModel.metadata.create_all
        orig_migrate = database._migrate_clips_columns

        def counted_create_all(bind, *a, **kw):
            nonlocal create_calls
            create_calls += 1
            return orig_create_all(bind, *a, **kw)

        def counted_migrate(eng):
            nonlocal migrate_calls
            migrate_calls += 1
            return orig_migrate(eng)

        monkeypatch.setattr(SQLModel.metadata, "create_all", counted_create_all)
        monkeypatch.setattr(database, "_migrate_clips_columns", counted_migrate)

        init_db(engine)
        init_db(engine)
        init_db(engine)
        assert create_calls == 1
        assert migrate_calls == 1

        database.reset_engine()
        assert len(database._INITIALIZED_ENGINES) == 0

        init_db(engine)
        assert create_calls == 2
        assert migrate_calls == 2
    finally:
        database.reset_engine()


def test_determine_resume_state_recognizes_approved_and_rejected_renders(tmp_path):
    """determine_resume_state counts valid renders in shorts_dir and approved/rejected subdirs."""
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    job_id = "job_curated"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    atomic_write_json(
        job_dir / "llm_candidates.json",
        [{"clip_id": "c1"}, {"clip_id": "c2"}, {"clip_id": "c3"}],
    )

    (shorts_dir / "approved").mkdir(parents=True)
    (shorts_dir / "rejected").mkdir(parents=True)
    (shorts_dir / f"{job_id}_c1.mp4").write_bytes(b"rendered_mp4")
    (shorts_dir / "approved" / f"{job_id}_c2.mp4").write_bytes(b"approved_mp4")
    (shorts_dir / "rejected" / f"{job_id}_c3.mp4").write_bytes(b"rejected_mp4")

    assert (
        determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
        == JobStatus.COMPLETED
    )


def test_creator_preset_tracking_consistency_and_pipeline_settings_defaults():
    """should_use_face_tracking and effective_tracking_mode agree across adaptive and legacy modes."""
    from src.core.config import PipelineSettings, default_cpu_threads
    from src.core.models import TrackingMode

    auto_exempt = CreatorPreset(
        creator_id="auto_exempt",
        name="Auto Exempt",
        layout_mode=LayoutMode.AUTO_ADAPTIVE,
        tracking_mode=TrackingMode.LOCK_PRIMARY,
        auto_face_tracking=False,
    )
    assert auto_exempt.should_use_face_tracking() is True
    assert auto_exempt.effective_tracking_mode() == TrackingMode.LOCK_PRIMARY

    auto_static = CreatorPreset(
        creator_id="auto_static",
        name="Auto Static",
        layout_mode=LayoutMode.AUTO_ADAPTIVE,
        tracking_mode=TrackingMode.STATIC,
        auto_face_tracking=True,
    )
    assert auto_static.should_use_face_tracking() is False
    assert auto_static.effective_tracking_mode() == TrackingMode.STATIC

    legacy_static_flag = CreatorPreset(
        creator_id="legacy_static",
        name="Legacy Static",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        tracking_mode=TrackingMode.STATIC,
        auto_face_tracking=True,
    )
    assert legacy_static_flag.should_use_face_tracking() is False
    assert legacy_static_flag.effective_tracking_mode() == TrackingMode.STATIC

    legacy_off = CreatorPreset(
        creator_id="legacy_off",
        name="Legacy Off",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_face_tracking=False,
    )
    assert legacy_off.should_use_face_tracking() is False
    assert legacy_off.effective_tracking_mode() == TrackingMode.STATIC

    settings = PipelineSettings()
    expected_threads = default_cpu_threads()
    assert 2 <= expected_threads <= 8
    assert settings.whisper_cpu_threads == expected_threads
    assert settings.render_threads == expected_threads
    assert settings.whisper_beam_size == 3
    assert settings.enable_parallel_render is True
    assert settings.whisper_device == "auto"


def test_mark_job_artifacts_deletable_cleans_temp_and_worker_events(tmp_path):
    """mark_job_artifacts_deletable cleans jobs/<id>/temp/* and worker_events.jsonl while protecting JSON/renders."""
    from src.core.database import reset_engine

    reset_engine()
    db_file = tmp_path / "cleanup.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    jobs_dir = tmp_path / "jobs"
    job_id = "job_cleanup_01"
    job_dir = jobs_dir / job_id
    temp_dir = job_dir / "temp" / "sub"
    temp_dir.mkdir(parents=True)

    transient_ass = temp_dir / "clip_subs.ass"
    transient_ass.write_text("[Script Info]", encoding="utf-8")
    protected_temp_json = temp_dir / "keep_meta.json"
    protected_temp_json.write_text('{"keep": true}', encoding="utf-8")
    events_jsonl = job_dir / "worker_events.jsonl"
    events_jsonl.write_text('{"type":"progress"}\n', encoding="utf-8")
    signals_json = job_dir / "signals_normalized.json"
    signals_json.write_text("{}", encoding="utf-8")

    with get_session(engine) as session:
        session.add(Job(id=job_id, source_url="https://example.com/v"))
        session.commit()
        mark_job_artifacts_deletable(session, job_id, base_jobs_dir=jobs_dir)

    assert not transient_ass.exists()
    assert events_jsonl.exists()
    assert protected_temp_json.is_file()
    assert signals_json.is_file()
    reset_engine()


