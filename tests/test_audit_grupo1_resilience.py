"""Regression tests for Grupo 1 Audit fixes (Core, FSM, Storage, Presets, Pipeline)."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from src.core.database import get_engine, init_db, reset_engine
from src.core.fsm import (
    JobStateMachine,
    atomic_write_json,
    determine_resume_state,
    sanitize_and_dedupe_clip_ids,
)
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    Job,
    JobStatus,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    StorageItem,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.presets import list_presets, load_preset, sanitize_preset_name
from src.core.storage import DiskUsage, prune_fifo, register_storage_item
from src.pipeline import AutoClipPipeline


def _make_memory_session() -> Session:
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    return Session(engine)


# --- C2: Failed job keeps checkpoints protected from prune_fifo + backward regeneration works ---

def test_c2_failed_pipeline_preserves_checkpoints_and_prune_fifo_excludes_current_job(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    other_audio = tmp_path / "other_audio.m4a"
    other_audio.write_bytes(b"o" * 2048)

    with _make_memory_session() as session:
        cur_job = Job(
            id="job_c2_fail",
            source_url="https://youtu.be/c2fail",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.QUEUED,
        )
        other_job = Job(
            id="job_c2_old",
            source_url="https://youtu.be/c2old",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.COMPLETED,
        )
        session.add(cur_job)
        session.add(other_job)
        session.commit()

        pipe = AutoClipPipeline(
            job=cur_job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=shorts_dir,
        )
        audio_file = pipe.job_dir / "audio.m4a"
        audio_file.write_bytes(b"a" * 2048)
        register_storage_item(session, cur_job.id, audio_file, "temp_audio", can_delete=False)
        register_storage_item(session, other_job.id, other_audio, "temp_audio", can_delete=True)

        with patch.object(pipe, "_stage_download_audio", return_value=audio_file), patch.object(
            pipe, "_stage_analyze_signals", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="boom"):
                pipe.run(max_clips=1)

        cur_si = session.exec(select(StorageItem).where(StorageItem.job_id == cur_job.id)).first()
        assert cur_si is not None and cur_si.can_delete is False

        # Simulate misflagged can_delete=True for current job: exclude_job_id spares it
        cur_si.can_delete = True
        session.add(cur_si)
        session.commit()

        pruned = prune_fifo(
            session,
            base_path=tmp_path,
            threshold=0.80,
            disk_usage_fn=lambda _p: DiskUsage(total=100, used=95, free=5, percent_used=0.95),
            exclude_job_id=cur_job.id,
        )
        assert pruned == 1
        assert not other_audio.exists()
        assert audio_file.is_file()


def test_c2_pipeline_backward_regeneration_when_audio_or_signals_missing(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    with _make_memory_session() as session:
        job = Job(
            id="job_c2_back",
            source_url="https://youtu.be/c2back",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.LLM_SCORING,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=shorts_dir,
        )
        # No audio.m4a, no signals_normalized.json, no transcription_words.json -> stage work transitions backward with is_resume=True
        events = []
        pipe.progress_cb = events.append
        pipe._transition_for_stage_work(JobStatus.DOWNLOADING_AUDIO)
        assert job.status == JobStatus.DOWNLOADING_AUDIO
        assert any(ev.level == "warning" and "regenerando" in ev.message.lower() for ev in events)


def test_c2_pipeline_skips_audio_download_when_signals_and_transcription_cached(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    with _make_memory_session() as session:
        job = Job(
            id="job_c2_skip_audio",
            source_url="https://youtu.be/c2skip",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.FAILED,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=shorts_dir,
        )
        signals = SignalsData(
            video_id=job.id,
            duration_seconds=30.0,
            signals=[
                NormalizedSignalPoint(
                    timestamp=10.0,
                    audio_rms_db=-12.0,
                    vad_probability=0.9,
                    heatmap_intensity=0.0,
                    composite_hype_score=0.9,
                )
            ],
        )
        trans = TranscriptionData(
            duration_seconds=30.0,
            language="pt",
            words=[TranscriptionWord(word="ola", start=1.0, end=1.4)],
        )
        atomic_write_json(pipe.job_dir / "signals_normalized.json", signals)
        atomic_write_json(pipe.job_dir / "transcription_words.json", trans)
        rendered_p = shorts_dir / f"{job.id}_c1.mp4"
        rendered_p.parent.mkdir(parents=True, exist_ok=True)
        rendered_p.write_bytes(b"v" * 2048)

        with patch.object(pipe, "_stage_download_audio", side_effect=AssertionError("must not download audio")), patch.object(
            pipe, "_stage_llm_scoring", return_value=[ClipCandidate(clip_id="c1", start_time=0.0, end_time=15.0, virality_score=85.0)]
        ), patch.object(pipe, "_stage_download_and_render", return_value=[rendered_p]):
            out = pipe.run(max_clips=1)
        assert out == [rendered_p]
        assert job.status == JobStatus.COMPLETED


# --- A14: get_engine() vs reset_engine() never returns None ---

def test_a14_get_engine_never_returns_none_during_concurrent_resets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_engine()
    monkeypatch.setattr("src.core.database.DEFAULT_DB_PATH", tmp_path / "race.db")

    results = []
    errors = []

    def _reader(_i: int):
        try:
            for _ in range(25):
                eng = get_engine()
                assert eng is not None
                results.append(eng)
        except Exception as exc:
            errors.append(exc)

    def _resetter(_i: int):
        try:
            for _ in range(10):
                reset_engine()
        except Exception as exc:
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_reader, i) for i in range(4)] + [pool.submit(_resetter, i) for i in range(2)]
            for f in futs:
                f.result()
        assert not errors
        assert len(results) == 100
        assert all(r is not None for r in results)
    finally:
        reset_engine()


# --- A15: Commit/FSM error during cache hit must NOT delete valid cached files ---

def test_a15_cache_loaders_preserve_valid_files_when_session_commit_fails(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    with _make_memory_session() as session:
        job = Job(
            id="job_a15",
            source_url="https://youtu.be/a15",
            platform=PlatformType.YOUTUBE,
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=shorts_dir,
        )
        sig_file = pipe.job_dir / "signals_normalized.json"
        trans_file = pipe.job_dir / "transcription_words.json"
        cand_file = pipe.job_dir / "llm_candidates.json"

        atomic_write_json(sig_file, SignalsData(video_id=job.id, duration_seconds=20.0, signals=[]))
        atomic_write_json(trans_file, TranscriptionData(duration_seconds=20.0, language="pt", words=[]))
        atomic_write_json(
            cand_file,
            [ClipCandidate(clip_id="c1", start_time=0.0, end_time=12.0, virality_score=90.0).model_dump()],
        )

        with patch.object(session, "commit", side_effect=RuntimeError("db locked")):
            with pytest.raises(RuntimeError, match="db locked"):
                pipe._stage_analyze_signals(pipe.job_dir / "audio.m4a")
            assert sig_file.is_file()

            with pytest.raises(RuntimeError, match="db locked"):
                pipe._stage_transcribe_audio(pipe.job_dir / "audio.m4a")
            assert trans_file.is_file()

        # On llm_candidates cache hit, _safe_transition failure must NOT unlink llm_candidates.json
        with patch.object(pipe, "_safe_transition", side_effect=RuntimeError("fsm failed")):
            with pytest.raises(RuntimeError, match="fsm failed"):
                pipe._stage_llm_scoring(
                    TranscriptionData(duration_seconds=20.0),
                    SignalsData(video_id=job.id, duration_seconds=20.0),
                )
        assert cand_file.is_file()


# --- A16: sanitize_and_dedupe_clip_ids & determine_resume_state ---

def test_a16_sanitize_and_dedupe_clip_ids_no_collisions_and_resume_state_traversal_safe(tmp_path: Path) -> None:
    assert sanitize_and_dedupe_clip_ids(["clip_3", "clip", "clip", "clip"]) == [
        "clip_3",
        "clip",
        "clip_2",
        "clip_4",
    ]
    assert sanitize_and_dedupe_clip_ids(["../escape", "momento #1", "momento #1"]) == [
        "escape",
        "momento__1",
        "momento__1_2",
    ]

    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    job_id = "job_a16"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    shorts_dir.mkdir(parents=True)

    # Even if an external file outside shorts_dir matches '../outside.mp4', traversal must never be resolved
    (tmp_path / "outside.mp4").write_bytes(b"outside")
    atomic_write_json(
        job_dir / "llm_candidates.json",
        [
            {"clip_id": "../outside", "start_time": 0.0, "end_time": 12.0},
            {"clip_id": "momento #1", "start_time": 15.0, "end_time": 30.0},
            {"clip_id": "momento #1", "start_time": 35.0, "end_time": 50.0},
        ],
    )
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    # Once all 3 sanitized renders exist inside shorts_dir, state becomes COMPLETED
    for cid in ("outside", "momento__1", "momento__1_2"):
        (shorts_dir / f"{job_id}_{cid}.mp4").write_bytes(b"rendered-video")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.COMPLETED


# --- M12: PRESET_NAME_REGEX rejects newline, list_presets ignores invalid filenames, load_preset validates creator_id ---

def test_m12_preset_name_newline_filtered_listing_and_creator_id_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        sanitize_preset_name("test\n")

    user_presets = tmp_path / "user_presets"
    user_presets.mkdir()
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOCLIP_PRESETS_DIR", str(user_presets))

    # Explorer duplicate filename like "default - Copy.json" must be ignored
    (user_presets / "default - Copy.json").write_text('{"creator_id": "default", "name": "Copy"}', encoding="utf-8")
    # Corrupted user file falls back cleanly to built-in default
    (user_presets / "broken_custom.json").write_text("{corrupt", encoding="utf-8")
    # Invalid creator_id inside custom preset JSON must be coerced to valid filename stem
    (user_presets / "custom_valid.json").write_text(
        json.dumps({"creator_id": "Invalid Name!", "name": "Custom"}),
        encoding="utf-8",
    )

    listed = list_presets()
    assert "default - Copy" not in listed
    assert listed.count("default") == 1
    assert "custom_valid" in listed

    fallback_def = load_preset("broken_custom")
    assert fallback_def.creator_id == "default"

    custom = load_preset("custom_valid")
    assert custom.creator_id == "custom_valid"
