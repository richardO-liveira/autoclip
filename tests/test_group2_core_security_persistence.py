"""Regression tests for Group 2 audit fixes (A1-A5, M1-M6)."""

import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, create_engine, select

from src.core import database
from src.core.config import PipelineSettings
from src.core.database import get_engine, init_db, reset_engine
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    atomic_write_json,
    determine_resume_state,
)
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    Job,
    JobStatus,
    PlatformType,
    SignalsData,
    StorageItem,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.security import mask_secrets
from src.core.storage import (
    DiskUsage,
    StorageProtectionError,
    assert_safe_for_deletion,
    mark_job_artifacts_deletable,
    prune_fifo,
    register_storage_item,
)
from src.pipeline import AutoClipPipeline


def _make_memory_session() -> tuple:
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    init_db(engine)
    return engine, Session(engine, expire_on_commit=False)


def test_a1_mask_secrets_redacts_bearer_token_without_exposing_jwt() -> None:
    raw = "HTTP 401 Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload123.sig456 failed"
    masked = mask_secrets(raw)
    assert "eyJhbGciOi" not in masked
    assert "sig456" not in masked
    assert "Authorization: Bearer [MASKED]" in masked

    basic_raw = 'headers={"Authorization": "Basic dXNlcjpwYXNzMTIz"}'
    basic_masked = mask_secrets(basic_raw)
    assert "dXNlcjpwYXNzMTIz" not in basic_masked
    assert "[MASKED]" in basic_masked


def test_a2_pipeline_masks_instance_gemini_api_key_in_events_and_errors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    secret = "custom-non-aiza-secret-token-xyz-789"
    _, session = _make_memory_session()
    with session:
        job = Job(id="job_g2_a2", source_url="https://youtu.be/a2", status=JobStatus.QUEUED)
        session.add(job)
        session.commit()

        events = []
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            gemini_api_key=secret,
            progress_cb=events.append,
        )
        pipe._emit(JobStatus.LLM_SCORING, 0.5, f"Calling Gemini with {secret}")
        assert events
        assert secret not in events[-1].message
        assert "[MASKED_API_KEY]" in events[-1].message

        with patch.object(pipe, "_stage_download_audio", side_effect=RuntimeError(f"auth failed for {secret}")):
            with pytest.raises(RuntimeError):
                pipe.run()

        session.refresh(job)
        assert job.status == JobStatus.FAILED
        assert secret not in (job.error_message or "")
        assert "[MASKED_API_KEY]" in (job.error_message or "")


def test_a3_init_db_uses_weakset_and_registers_models(tmp_path: Path) -> None:
    database.reset_engine()
    gc.collect()
    assert isinstance(database._INITIALIZED_ENGINES, weakref.WeakSet)

    eng = create_engine("sqlite:///:memory:")
    init_db(eng)
    insp = sa_inspect(eng)
    assert {"jobs", "clips", "storage_items"}.issubset(set(insp.get_table_names()))
    assert eng in database._INITIALIZED_ENGINES

    del insp
    eng.dispose()
    del eng
    gc.collect()
    assert len(database._INITIALIZED_ENGINES) == 0


def test_a4_register_storage_item_savepoint_preserves_pending_clip_on_integrity_error(tmp_path: Path) -> None:
    engine, session = _make_memory_session()
    target = (tmp_path / "out" / "job_a4_c1.mp4").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"mp4-bytes")

    with session:
        job = Job(id="job_a4", source_url="https://youtu.be/a4", status=JobStatus.RENDERING)
        session.add(job)
        session.commit()

        # Pre-seed StorageItem from another session so register_storage_item sees or collides on IntegrityError
        with Session(engine) as other_sess:
            other_sess.add(
                StorageItem(
                    id="existing_si",
                    job_id="job_a4",
                    file_path=str(target),
                    item_type="final_render",
                    size_bytes=5,
                    can_delete=True,
                )
            )
            other_sess.commit()

        clip = Clip(
            id="job_a4_c1",
            job_id="job_a4",
            start_time=0.0,
            end_time=15.0,
            virality_score=90.0,
            rendered_path=str(target),
            status=ClipStatus.RENDERED,
        )
        session.add(clip)

        # Force the initial SELECT inside register_storage_item to miss once so it attempts INSERT -> IntegrityError
        orig_exec = session.exec
        calls = {"n": 0}

        def _racy_exec(stmt, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(first=lambda: None)
            return orig_exec(stmt, *a, **kw)

        with patch.object(session, "exec", side_effect=_racy_exec):
            si = register_storage_item(session, "job_a4", target, "final_render", can_delete=False, commit=True)

        assert si.can_delete is False
        assert si.size_bytes == len(b"mp4-bytes")
        # Pending Clip must NOT have been rolled back!
        persisted_clip = orig_exec(select(Clip).where(Clip.id == "job_a4_c1")).first()
        assert persisted_clip is not None
        assert persisted_clip.rendered_path == str(target)


def test_a5_pipeline_run_exception_after_rollback_transitions_to_failed_safely(tmp_path: Path) -> None:
    _, session = _make_memory_session()
    with session:
        job = Job(id="job_a5", source_url="https://youtu.be/a5", status=JobStatus.ANALYZING_SIGNALS)
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )

        # Simulate an error happening while uncommitted changes exist on the session
        def _dirty_boom():
            job.duration_seconds = 123.0
            session.add(job)
            raise RuntimeError("mid-stage failure")

        with patch.object(pipe, "_stage_download_audio", side_effect=_dirty_boom):
            with pytest.raises(RuntimeError, match="mid-stage failure"):
                pipe.run()

        reloaded = session.get(Job, "job_a5")
        assert reloaded is not None
        assert reloaded.status == JobStatus.FAILED
        assert "ANALYZING_SIGNALS" in (reloaded.error_message or "")


def test_m1_pipeline_resume_from_failed_and_strict_safe_transition(tmp_path: Path) -> None:
    _, session = _make_memory_session()
    with session:
        failed_job = Job(id="job_m1_fail", source_url="https://youtu.be/m1", status=JobStatus.FAILED)
        session.add(failed_job)
        session.commit()

        pipe = AutoClipPipeline(
            job=failed_job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        audio_p = pipe.job_dir / "audio.m4a"
        audio_p.write_bytes(b"a" * 2048)
        rendered_p = tmp_path / "out" / "job_m1_fail_c1.mp4"
        rendered_p.parent.mkdir(parents=True, exist_ok=True)
        rendered_p.write_bytes(b"v" * 2048)

        def _fake_render(*_a, **_kw):
            pipe._safe_transition(JobStatus.RENDERING)
            return [rendered_p]

        with patch.object(pipe, "_stage_download_audio", return_value=audio_p), patch.object(
            pipe, "_stage_analyze_signals", return_value=SignalsData(video_id="job_m1_fail", duration_seconds=30.0)
        ), patch.object(
            pipe, "_stage_transcribe_audio", return_value=TranscriptionData(duration_seconds=30.0, words=[])
        ), patch.object(
            pipe, "_stage_llm_scoring", return_value=[ClipCandidate(clip_id="c1", start_time=0.0, end_time=10.0, virality_score=80.0)]
        ), patch.object(
            pipe, "_stage_download_and_render", side_effect=_fake_render
        ):
            res = pipe.run(max_clips=1)
        assert res == [rendered_p]
        assert failed_job.status == JobStatus.COMPLETED

        # Backward jump without is_resume=True and direct jump to COMPLETED must be rejected
        active_job = Job(id="job_m1_active", source_url="https://youtu.be/m1b", status=JobStatus.RENDERING)
        session.add(active_job)
        session.commit()
        pipe2 = AutoClipPipeline(
            job=active_job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        with pytest.raises(InvalidStateTransitionError):
            pipe2._safe_transition(JobStatus.DOWNLOADING_AUDIO)

        queued_job = Job(id="job_m1_q", source_url="https://youtu.be/m1c", status=JobStatus.QUEUED)
        session.add(queued_job)
        session.commit()
        pipe3 = AutoClipPipeline(
            job=queued_job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        with pytest.raises(InvalidStateTransitionError):
            pipe3._safe_transition(JobStatus.COMPLETED)


def test_m2_cached_audio_verification_passes_ffmpeg_path(tmp_path: Path) -> None:
    _, session = _make_memory_session()
    custom_ffmpeg = str(tmp_path / "bin" / "ffmpeg.exe")
    with session:
        job = Job(id="job_m2", source_url="https://youtu.be/m2", status=JobStatus.QUEUED)
        session.add(job)
        session.commit()

        settings = PipelineSettings(ffmpeg_path=custom_ffmpeg)
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            settings=settings,
        )
        cached_audio = pipe.job_dir / "audio.m4a"
        cached_audio.write_bytes(b"audio" * 500)

        seen_kwargs = {}

        def _fake_verify(path, **kwargs):
            seen_kwargs["path"] = path
            seen_kwargs.update(kwargs)
            return SimpleNamespace(duration_seconds=42.0)

        with patch("src.pipeline.verify_extracted_audio", side_effect=_fake_verify):
            out = pipe._stage_download_audio()

        assert out == cached_audio
        assert cached_audio.is_file()
        assert seen_kwargs["ffmpeg_path"] == custom_ffmpeg


def test_m3_prune_fifo_uses_dynamic_target_below_080(tmp_path: Path) -> None:
    _, session = _make_memory_session()
    with session:
        job = Job(id="job_m3", source_url="https://youtu.be/m3")
        session.add(job)
        session.commit()

        files = []
        for idx in range(3):
            f = tmp_path / f"temp_{idx}.m4a"
            f.write_bytes(b"data")
            files.append(f)
            register_storage_item(session, "job_m3", f, "temp_audio", can_delete=True)

        # Simulate disk usage: 0.75 initially -> 0.72 -> 0.68 -> 0.64
        usages = iter([
            DiskUsage(100, 75, 25, 0.75),
            DiskUsage(100, 72, 28, 0.72),
            DiskUsage(100, 68, 32, 0.68),
            DiskUsage(100, 64, 36, 0.64),
        ])

        pruned = prune_fifo(
            session,
            base_path=tmp_path,
            threshold=0.70,
            disk_usage_fn=lambda _p: next(usages),
        )
        assert pruned == 3
        assert all(not f.exists() for f in files)


def test_m4_determine_resume_state_prevents_prefix_glob_and_partial_render_bug(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    shorts_dir.mkdir(parents=True)

    # Another job sharing prefix "job1_"
    (shorts_dir / "job1_retry_c1.mp4").write_bytes(b"other-job-video")
    (shorts_dir / "job1_retry_c2.mp4").write_bytes(b"other-job-video")

    job1_dir = jobs_dir / "job1"
    (job1_dir / "segments").mkdir(parents=True)
    atomic_write_json(
        job1_dir / "llm_candidates.json",
        {"candidates": [{"clip_id": "job1_c1"}, {"clip_id": "job1_c2"}]},
    )
    # 1 render of 2 + only 1 segment of 2 -> must NOT jump to RENDERING
    (shorts_dir / "job1_c1.mp4").write_bytes(b"r1")
    (job1_dir / "segments" / "job1_c1_raw.mp4").write_bytes(b"s1")

    assert determine_resume_state("job1", base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    # Invalid job_id characters (e.g. '[1]') must be rejected to prevent glob/path issues
    with pytest.raises(ValueError, match="Invalid job_id"):
        determine_resume_state("job[1]", base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)

    # Without llm_candidates.json, orphaned renders in shorts_dir must NOT return COMPLETED
    orphan_job = "job_no_llm"
    (jobs_dir / orphan_job).mkdir(parents=True)
    (shorts_dir / f"{orphan_job}_clip1.mp4").write_bytes(b"real-render")
    assert determine_resume_state(orphan_job, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.QUEUED


def test_m5_get_engine_handles_hash_and_percent_in_sqlite_path(tmp_path: Path, monkeypatch) -> None:
    reset_engine()
    special_dir = tmp_path / "user#1%data"
    db_file = special_dir / "autoclip.db"
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", db_file)

    try:
        eng = get_engine()
        init_db(eng)
        assert db_file.is_file()
        assert not (tmp_path / "user").exists()
    finally:
        reset_engine()


def test_m6_fsm_fail_recovers_expired_commit_error_and_storage_protects_uppercase_json(tmp_path: Path) -> None:
    _, session = _make_memory_session()
    with session:
        job = Job(id="job_m6", source_url="https://youtu.be/m6", status=JobStatus.RENDERING)
        session.add(job)
        session.commit()

        fsm = JobStateMachine(job, session, base_jobs_dir=tmp_path / "jobs")
        orig_commit = session.commit
        commit_calls = {"n": 0}

        def _fail_first_commit():
            commit_calls["n"] += 1
            if commit_calls["n"] == 1:
                # Simulate pending-rollback failure while job attributes are expired
                session.expire(job)
                raise IntegrityError("stmt", {}, Exception("transient"))
            return orig_commit()

        with patch.object(session, "commit", side_effect=_fail_first_commit):
            st = fsm.fail("boom")

        assert st == JobStatus.FAILED
        assert session.get(Job, "job_m6").status == JobStatus.FAILED

        # Case-insensitive .JSON protection
        upper_json = tmp_path / "jobs" / "job_m6" / "SIGNALS.JSON"
        upper_json.parent.mkdir(parents=True, exist_ok=True)
        upper_json.write_text("{}", encoding="utf-8")

        with pytest.raises(StorageProtectionError):
            assert_safe_for_deletion(upper_json, "temp_audio", can_delete=True)

        item = StorageItem(
            id="si_upper_json",
            job_id="job_m6",
            file_path=str(upper_json),
            item_type="temp_audio",
            size_bytes=2,
            can_delete=False,
        )
        session.add(item)
        session.commit()

        marked = mark_job_artifacts_deletable(session, "job_m6", base_jobs_dir=tmp_path / "jobs")
        assert marked == []
        assert session.get(StorageItem, "si_upper_json").can_delete is False


def test_g3_sqlite_savepoint_rollback_does_not_persist_to_disk(tmp_path: Path) -> None:
    db_file = tmp_path / "savepoint_tx.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)
    try:
        with Session(engine) as s:
            s.add(Job(id="job_sp", source_url="https://youtu.be/sp"))
            s.commit()

        artifact = tmp_path / "temp.m4a"
        artifact.write_bytes(b"audio")
        with Session(engine) as s:
            register_storage_item(s, "job_sp", artifact, "temp_audio", can_delete=True, commit=False)
            s.rollback()

        with Session(engine) as s:
            assert s.exec(select(StorageItem).where(StorageItem.job_id == "job_sp")).all() == []
    finally:
        reset_engine()


def test_g3_fsm_completed_guard_save_checkpoint_merge_and_ntfs_clip_ids(tmp_path: Path) -> None:
    from src.core.fsm import sanitize_and_dedupe_clip_ids, validate_transition

    with pytest.raises(InvalidStateTransitionError):
        validate_transition(JobStatus.COMPLETED, JobStatus.COMPLETED, is_resume=True)

    _, session = _make_memory_session()
    with session:
        job = Job(id="job_ckpt_merge", source_url="https://youtu.be/m", status=JobStatus.RENDERING)
        session.add(job)
        session.commit()

        fsm = JobStateMachine(job, session, base_jobs_dir=tmp_path / "jobs")
        fsm.save_checkpoint({"audio_path": "/a.m4a", "candidate_count": 3})
        ckpt = fsm.save_checkpoint({"rendered_count": 2})
        loaded = json.loads(ckpt.read_text(encoding="utf-8"))
        assert loaded["artifacts"]["audio_path"] == "/a.m4a"
        assert loaded["artifacts"]["candidate_count"] == 3
        assert loaded["artifacts"]["rendered_count"] == 2

        # Recovering from commit failure when DB row already became COMPLETED must NOT overwrite COMPLETED
        job_done = Job(id="job_done_guard", source_url="https://youtu.be/d", status=JobStatus.RENDERING)
        session.add(job_done)
        session.commit()
        fsm_done = JobStateMachine(job_done, session, base_jobs_dir=tmp_path / "jobs")
        with patch.object(session, "commit", side_effect=IntegrityError("stmt", {}, Exception("race"))):
            # Simulate concurrent worker marking job COMPLETED in DB before recovery read
            with patch.object(
                session,
                "get",
                return_value=Job(id="job_done_guard", source_url="https://youtu.be/d", status=JobStatus.COMPLETED),
            ):
                with pytest.raises(InvalidStateTransitionError):
                    fsm_done.fail("late error")

    deduped = sanitize_and_dedupe_clip_ids(["Clip", "clip", "CON", "con", "x" * 90, "x" * 90])
    assert deduped[0] == "Clip"
    assert deduped[1] == "clip_2"
    assert deduped[2] == "clip_CON"
    assert deduped[3] == "clip_con_2"
    assert len(deduped[4]) <= 64
    assert len(deduped[5]) <= 64
    assert deduped[4].lower() != deduped[5].lower()


def test_g3_determine_resume_prefix_dedup_and_job_id_validation(tmp_path: Path) -> None:
    from src.core.storage import cleanup_job_transient_files

    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    job_id = "job_pref"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (shorts_dir / "approved").mkdir(parents=True)

    atomic_write_json(
        job_dir / "llm_candidates.json",
        [{"clip_id": "c1"}, {"clip_id": "c2"}],
    )
    # Bare c1.mp4 without job_id prefix and duplicate c1 in approved/ must not falsely satisfy 2 candidates
    (shorts_dir / "c1.mp4").write_bytes(b"wrong-no-prefix")
    (shorts_dir / f"{job_id}_c1.mp4").write_bytes(b"ok-1")
    (shorts_dir / "approved" / f"{job_id}_c1.mp4").write_bytes(b"dup-1")
    assert determine_resume_state(job_id, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.DOWNLOADING_SEGMENTS

    with pytest.raises(ValueError):
        cleanup_job_transient_files("CON", base_jobs_dir=jobs_dir)
    with pytest.raises(ValueError):
        determine_resume_state("../escape", base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)


def test_g3_prune_fifo_stale_directory_and_presets_resilience(tmp_path: Path, monkeypatch) -> None:
    from sqlalchemy.orm.exc import StaleDataError
    from src.core.presets import load_preset, sanitize_preset_name
    from src.core.storage import _is_final_render_path

    # Windows-case-insensitive final render check
    assert _is_final_render_path("C:\\Users\\Demo\\OUTPUT\\SHORTS\\vid.mp4", "temp_work") is True

    _, session = _make_memory_session()
    with session:
        job = Job(id="job_p_g3", source_url="https://youtu.be/p3")
        session.add(job)
        session.commit()

        dir_path = tmp_path / "subdir_item"
        dir_path.mkdir()
        orphan_path = tmp_path / "missing.m4a"
        real_path = tmp_path / "real.m4a"
        real_path.write_bytes(b"abc")

        si_dir = StorageItem(id="si_dir", job_id="job_p_g3", file_path=str(dir_path), item_type="temp_work", size_bytes=0, can_delete=True)
        si_orphan = StorageItem(id="si_orphan", job_id="job_p_g3", file_path=str(orphan_path), item_type="temp_audio", size_bytes=0, can_delete=True)
        si_real = StorageItem(id="si_real", job_id="job_p_g3", file_path=str(real_path), item_type="temp_audio", size_bytes=3, can_delete=True)
        session.add_all([si_dir, si_orphan, si_real])
        session.commit()

        orig_delete = session.delete
        call_n = {"n": 0}

        def _stale_once(obj):
            call_n["n"] += 1
            if getattr(obj, "id", None) == "si_orphan" and call_n["n"] == 1:
                raise StaleDataError("stale")
            return orig_delete(obj)

        with patch.object(session, "delete", side_effect=_stale_once):
            pruned = prune_fifo(
                session,
                base_path=tmp_path,
                threshold=0.70,
                disk_usage_fn=lambda _p: DiskUsage(100, 90, 10, 0.90),
            )
        assert pruned == 1
        assert dir_path.is_dir()
        assert not real_path.exists()

    # Presets: reserved names rejected, creator_id normalized, user default preferred on corrupt preset
    with pytest.raises(ValueError):
        sanitize_preset_name("NUL")

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    monkeypatch.setenv("AUTOCLIP_PRESETS_DIR", str(presets_dir))
    (presets_dir / "custom_a.json").write_text("{corrupt", encoding="utf-8")
    (presets_dir / "default.json").write_text(
        json.dumps({"creator_id": "wrong_id", "name": "User Default"}),
        encoding="utf-8",
    )
    loaded = load_preset("custom_a")
    assert loaded.name == "User Default"
    assert loaded.creator_id == "default"
