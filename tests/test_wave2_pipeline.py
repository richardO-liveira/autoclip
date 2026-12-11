"""Regression tests for Wave 2 pipeline fixes."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlmodel import Session, SQLModel, create_engine

from src.core.fsm import InvalidStateTransitionError
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    Job,
    JobStatus,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)
from src.pipeline import AutoClipPipeline


def _make_session(tmp_path: Path) -> Session:
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    SQLModel.metadata.create_all(engine)
    return Session(engine)


def test_preset_fallback_emits_warning(tmp_path: Path) -> None:
    events = []
    with _make_session(tmp_path) as session:
        job = Job(id="j_preset", source_url="https://youtu.be/abc", creator_preset_id="nonexistent_preset")
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            progress_cb=events.append,
        )
        assert pipe.preset.creator_id == "default"
        assert any(e.level == "warning" and "nonexistent_preset" in e.message for e in events)


def test_safe_transition_blocks_terminal_state_resume(tmp_path: Path) -> None:
    with _make_session(tmp_path) as session:
        job = Job(id="j_term", source_url="https://youtu.be/abc", status=JobStatus.COMPLETED)
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        with pytest.raises(InvalidStateTransitionError):
            pipe._safe_transition(JobStatus.RENDERING)


def test_run_calls_session_rollback_on_exception(tmp_path: Path) -> None:
    with _make_session(tmp_path) as session:
        job = Job(id="j_rb", source_url="https://youtu.be/abc")
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        with patch.object(session, "rollback", wraps=session.rollback) as rb_mock, patch.object(
            pipe, "_stage_download_audio", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="boom"):
                pipe.run()
            assert rb_mock.called


def test_cache_hits_populate_job_paths(tmp_path: Path) -> None:
    with _make_session(tmp_path) as session:
        job = Job(id="j_cache", source_url="https://youtu.be/abc")
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        audio_file = pipe.job_dir / "audio.m4a"
        audio_file.write_bytes(b"0" * 2048)
        trans_file = pipe.job_dir / "transcription_words.json"
        trans_data = TranscriptionData(
            language="pt",
            duration_seconds=10.0,
            words=[TranscriptionWord(word="oi", start=0.0, end=0.5)],
        )
        trans_file.write_text(trans_data.model_dump_json(), encoding="utf-8")

        fake_meta = MagicMock(duration_seconds=10.0)
        with patch("src.pipeline.verify_extracted_audio", return_value=fake_meta):
            pipe._stage_download_audio()
        assert pipe.job.audio_path == str(audio_file)
        assert pipe.job.duration_seconds == 10.0

        pipe._stage_transcribe_audio(audio_file)
        assert pipe.job.transcription_path == str(trans_file)


def test_stage_analyze_signals_youtube_case_insensitive(tmp_path: Path) -> None:
    with _make_session(tmp_path) as session:
        job = Job(id="j_yt", source_url="HTTPS://WWW.YOUTUBE.COM/watch?v=123", duration_seconds=5.0)
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        audio_file = pipe.job_dir / "audio.m4a"
        audio_file.write_bytes(b"0" * 100)
        with patch("src.ingestors.heatmap_extractor.extract_youtube_heatmap", return_value=[]) as hm_mock, patch(
            "src.pipeline.analyze_and_fuse_signals"
        ) as fuse_mock:
            fuse_mock.return_value = SignalsData(video_id="j_yt", duration_seconds=5.0, signals=[])
            pipe._stage_analyze_signals(audio_file)
            assert hm_mock.called


def test_download_and_render_skips_approved_cache_before_download_and_includes_cold_open(tmp_path: Path) -> None:
    with _make_session(tmp_path) as session:
        job = Job(id="j_dl", source_url="https://youtu.be/abc", status=JobStatus.LLM_SCORING)
        session.add(job)
        out_dir = tmp_path / "out"
        approved_dir = out_dir / "approved"
        approved_dir.mkdir(parents=True, exist_ok=True)
        cached_mp4 = approved_dir / "j_dl_c1.mp4"
        cached_mp4.write_bytes(b"1" * 2048)

        session.add(
            Clip(
                id="j_dl_c1",
                job_id="j_dl",
                start_time=0.0,
                end_time=20.0,
                virality_score=85.0,
                status=ClipStatus.APPROVED,
                rendered_path=str(cached_mp4),
            )
        )
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=out_dir,
        )
        c1 = ClipCandidate(clip_id="c1", start_time=10.0, end_time=30.0)
        c2 = ClipCandidate(
            clip_id="c2",
            start_time=40.0,
            end_time=60.0,
            cold_open_start=5.0,
            cold_open_end=8.0,
        )
        trans = TranscriptionData(language="pt", duration_seconds=70.0, words=[])

        dl_calls = []

        def fake_dl(url, start_time, end_time, output_path, precise_cuts=True):
            dl_calls.append((start_time, end_time, output_path.name))
            Path(output_path).write_bytes(b"v" * 2048)
            return Path(output_path)

        fake_res = MagicMock(is_valid=True, file_size_bytes=2048, metrics={"encoder_used": "libx264"})
        with patch("src.pipeline.YtDlpIngestor") as ing_cls, patch("src.pipeline.VideoRenderEngine") as ren_cls:
            ing_cls.return_value.download_video_segment.side_effect = fake_dl
            ren_cls.return_value.render_clip.return_value = fake_res
            res_paths = pipe._stage_download_and_render([c1, c2], trans)

        # c1 was cached in approved/ so only c2 was downloaded, and its range included cold_open (5.0 - 2.0 = 3.0)
        assert len(dl_calls) == 1
        assert dl_calls[0][0] == 3.0
        assert dl_calls[0][1] == 62.0
        assert cached_mp4 in res_paths
        assert session.get(Clip, "j_dl_c1").status == ClipStatus.APPROVED
