"""Regression tests for Core, Pipeline, and Ingestors audit fixes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from src.analyzers.signal_fusion import _compute_vad_overlaps_vectorized
from src.core.config import PipelineSettings, default_cpu_threads
from src.core.database import get_engine, reset_engine
from src.core.fsm import atomic_write_json, determine_resume_state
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
from src.core.presets import load_preset
from src.core.storage import DiskUsage, prune_fifo, register_storage_item
from src.ingestors.ytdlp_ingestor import (
    AudioExtractionError,
    YtDlpIngestor,
    _can_stream_copy_aac,
    _extract_audio_ffmpeg,
    _log_segment_duration_drift,
    download_video_segment,
    verify_extracted_audio,
)
from src.pipeline import AutoClipPipeline, ProgressEvent
from src.transcription.whisper_engine import WhisperTranscriptionEngine


def _make_memory_session() -> Session:
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    return Session(engine)


@dataclass
class _FakeRenderResult:
    is_valid: bool
    file_size_bytes: int = 0
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


# 1. Pipeline fails instead of COMPLETED when all renders return is_valid=False
def test_pipeline_fails_when_all_renders_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"fake_video")

    job = Job(id="job_fail_render", source_url=str(local_vid), platform=PlatformType.LOCAL)
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(job=job, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)

    # Pre-populate caches for audio, signals, transcription, llm_candidates
    (pipe.job_dir / "audio.m4a").write_bytes(b"0" * 2000)
    monkeypatch.setattr(
        "src.pipeline.verify_extracted_audio",
        lambda p, **kw: MagicMock(duration_seconds=30.0),
    )
    sig = SignalsData(
        video_id=job.id,
        duration_seconds=30.0,
        signals=[NormalizedSignalPoint(timestamp=5.0, audio_rms_db=-10.0, vad_probability=0.9, heatmap_intensity=0.5, composite_hype_score=0.8)],
    )
    atomic_write_json(pipe.job_dir / "signals_normalized.json", sig)
    trans = TranscriptionData(duration_seconds=30.0, words=[TranscriptionWord(word="hi", start=1.0, end=1.5)])
    atomic_write_json(pipe.job_dir / "transcription_words.json", trans)
    cands = [ClipCandidate(clip_id="c1", start_time=0.0, end_time=20.0, virality_score=80.0)]
    atomic_write_json(pipe.job_dir / "llm_candidates.json", [c.model_dump() for c in cands])

    monkeypatch.setattr(
        "src.pipeline.VideoRenderEngine.render_clip",
        lambda *a, **kw: _FakeRenderResult(is_valid=False, error="mock render error"),
    )

    with pytest.raises(RuntimeError, match="Nenhum clipe"):
        pipe.run()

    session.refresh(job)
    assert job.status == JobStatus.FAILED


# 2. YtDlpIngestor forwards custom ffmpeg_path to ffprobe in verify_extracted_audio and query_metadata
def test_ingestor_passes_custom_ffmpeg_path_to_ffprobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_file = tmp_path / "test.m4a"
    audio_file.write_bytes(b"fake_audio_data")
    local_vid = tmp_path / "video.mp4"
    local_vid.write_bytes(b"fake_video_data")

    seen_configs: list[Optional[str]] = []

    def fake_resolve(configured_ffmpeg: Optional[str] = None) -> tuple[str, str]:
        seen_configs.append(configured_ffmpeg)
        return ("/custom/ffmpeg", "/custom/ffprobe")

    def fake_run(cmd, **kwargs):
        payload = {
            "format": {"duration": "60.0", "bit_rate": "128000"},
            "streams": [{"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2}],
        }
        return MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._resolve_ffmpeg_bins", fake_resolve)
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", fake_run)

    ingestor = YtDlpIngestor(ffmpeg_path="/custom/bin/ffmpeg.exe")
    verify_extracted_audio(audio_file, ffmpeg_path=ingestor.ffmpeg_path)
    ingestor.query_metadata(str(local_vid))

    assert seen_configs == ["/custom/bin/ffmpeg.exe", "/custom/bin/ffmpeg.exe"]


# 3. prune_fifo preserves DB record when unlink raises OSError
def test_prune_fifo_preserves_db_record_on_unlink_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    job = Job(id="job_prune", source_url="https://example.com/v")
    session.add(job)
    session.commit()

    temp_file = tmp_path / "locked.m4a"
    temp_file.write_bytes(b"abc")
    item = register_storage_item(session, job.id, temp_file, "temp_audio", can_delete=True)

    def fail_unlink(self, missing_ok=False):
        raise PermissionError(32, "Sharing violation")

    monkeypatch.setattr(Path, "unlink", fail_unlink)

    pruned = prune_fifo(
        session,
        base_path=tmp_path,
        threshold=0.80,
        disk_usage_fn=lambda _: DiskUsage(total=100, used=90, free=10, percent_used=0.90),
    )

    assert pruned == 0
    remaining = session.exec(select(StorageItem).where(StorageItem.id == item.id)).first()
    assert remaining is not None


# 4. Pipeline resume loads VAD from signals_normalized.json when job.signals_path is None
def test_pipeline_resume_loads_vad_from_signals_normalized_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"fake_video")

    job = Job(id="job_vad_resume", source_url=str(local_vid), platform=PlatformType.LOCAL, signals_path=None)
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(job=job, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
    sig = SignalsData(
        video_id=job.id,
        duration_seconds=30.0,
        sampling_rate_hz=1.0,
        signals=[
            NormalizedSignalPoint(timestamp=2.0, audio_rms_db=-10.0, vad_probability=0.9, heatmap_intensity=0.5, composite_hype_score=0.8),
            NormalizedSignalPoint(timestamp=3.0, audio_rms_db=-10.0, vad_probability=0.9, heatmap_intensity=0.5, composite_hype_score=0.8),
        ],
    )
    atomic_write_json(pipe.job_dir / "signals_normalized.json", sig)

    loaded = pipe._stage_analyze_signals(pipe.job_dir / "audio.m4a")
    assert len(loaded.signals) == 2
    assert job.signals_path == str(pipe.job_dir / "signals_normalized.json")

    captured_vad: list[Any] = []

    def fake_render(*args, **kwargs):
        captured_vad.append(kwargs.get("vad_intervals"))
        out = kwargs["output_path"]
        out.write_bytes(b"rendered")
        return _FakeRenderResult(is_valid=True, file_size_bytes=8)

    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render)
    job.signals_path = None  # Also verify fallback filename directly
    cands = [ClipCandidate(clip_id="c1", start_time=0.0, end_time=10.0, virality_score=80.0)]
    trans = TranscriptionData(duration_seconds=30.0, words=[])
    pipe._stage_download_and_render(cands, trans)

    assert captured_vad[0] is not None and len(captured_vad[0]) > 0


# 5. Corrupted JSON caches regenerate and llm_candidates.json supports dict format
def test_pipeline_recovers_from_corrupted_caches_and_dict_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    job = Job(id="job_corrupt_cache", source_url="https://example.com/v")
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(job=job, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)

    # Corrupt signals_normalized.json (> 10 bytes)
    sig_file = pipe.job_dir / "signals_normalized.json"
    sig_file.write_text("{corrupted json payload", encoding="utf-8")

    monkeypatch.setattr(
        "src.pipeline.analyze_and_fuse_signals",
        lambda **kw: SignalsData(video_id=job.id, duration_seconds=20.0, signals=[]),
    )
    res_sig = pipe._stage_analyze_signals(pipe.job_dir / "audio.m4a")
    assert res_sig.video_id == job.id

    # Dict format in llm_candidates.json
    llm_file = pipe.job_dir / "llm_candidates.json"
    llm_file.write_text(
        json.dumps({"candidates": [{"clip_id": "d1", "start_time": 0.0, "end_time": 20.0}]}),
        encoding="utf-8",
    )
    cands = pipe._stage_llm_scoring(TranscriptionData(duration_seconds=20.0, words=[]), res_sig)
    assert len(cands) == 1
    assert cands[0].clip_id == "d1"


# 6. Exception after COMPLETED does not mask original exception with InvalidStateTransitionError
def test_pipeline_run_exception_after_completed_does_not_mask_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"fake_video")

    job = Job(id="job_post_complete_err", source_url=str(local_vid), platform=PlatformType.LOCAL)
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(job=job, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
    monkeypatch.setattr(pipe, "_stage_download_audio", lambda: pipe.job_dir / "audio.m4a")
    monkeypatch.setattr(pipe, "_stage_analyze_signals", lambda a: SignalsData(video_id=job.id, duration_seconds=20.0))
    monkeypatch.setattr(pipe, "_stage_transcribe_audio", lambda a: TranscriptionData(duration_seconds=20.0))
    monkeypatch.setattr(pipe, "_stage_llm_scoring", lambda t, s, max_clips=3: [])
    monkeypatch.setattr(pipe, "_stage_download_and_render", lambda c, t: [shorts_dir / "out.mp4"])
    monkeypatch.setattr(pipe.fsm, "save_checkpoint", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk error")))

    with pytest.raises(OSError, match="disk error"):
        pipe.run()


# 7. Parallel download sanitizes and deduplicates candidate clip_ids
def test_pipeline_sanitizes_and_deduplicates_clip_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"fake_video")

    job = Job(id="job_dedup", source_url=str(local_vid), platform=PlatformType.LOCAL)
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(job=job, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
    rendered_ids: list[str] = []

    def fake_render(*args, **kwargs):
        rendered_ids.append(kwargs["clip"].clip_id)
        out = kwargs["output_path"]
        out.write_bytes(b"ok")
        return _FakeRenderResult(is_valid=True, file_size_bytes=2)

    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render)

    cands = [
        ClipCandidate(clip_id="../evil/id", start_time=0.0, end_time=10.0),
        ClipCandidate(clip_id="../evil/id", start_time=10.0, end_time=20.0),
    ]
    pipe._stage_download_and_render(cands, TranscriptionData(duration_seconds=30.0))
    assert len(rendered_ids) == 2
    assert len(set(rendered_ids)) == 2
    assert all("/" not in cid and ".." not in cid for cid in rendered_ids)


# 8. verify_extracted_audio allows 320 kbps M4A while still rejecting oversized files
def test_verify_extracted_audio_allows_320kbps_m4a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_ok = tmp_path / "ok_320k.m4a"
    audio_ok.write_bytes(b"x" * (12 * 1024 * 1024))  # 12 MB for 300s (~320 kbps)

    audio_too_big = tmp_path / "too_big.m4a"
    audio_too_big.write_bytes(b"x" * (25 * 1024 * 1024))  # 25 MB for 300s

    payload = {
        "format": {"duration": "300.0", "bit_rate": "320000"},
        "streams": [{"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2}],
    }
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._resolve_ffmpeg_bins", lambda *a: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        lambda *a, **kw: MagicMock(returncode=0, stdout=json.dumps(payload), stderr=""),
    )

    meta = verify_extracted_audio(audio_ok)
    assert meta.duration_seconds == 300.0

    with pytest.raises(AudioExtractionError, match="exceeded ceiling"):
        verify_extracted_audio(audio_too_big)


# 9. determine_resume_state avoids job_id prefix collisions and partial segment false RENDERING
def test_determine_resume_state_no_prefix_collision_and_partial_segments(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    shorts_dir.mkdir(parents=True)

    # Another job with prefix 'job1'
    (shorts_dir / "job10_clip_01.mp4").write_bytes(b"video_data")

    job1_dir = jobs_dir / "job1"
    (job1_dir / "segments").mkdir(parents=True)
    atomic_write_json(
        job1_dir / "llm_candidates.json",
        {"candidates": [{"clip_id": "c1"}, {"clip_id": "c2"}]},
    )
    # Only 1 of 2 segments downloaded
    (job1_dir / "segments" / "c1_raw.mp4").write_bytes(b"seg1")

    state = determine_resume_state("job1", base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
    assert state == JobStatus.DOWNLOADING_SEGMENTS


# 10. get_engine is thread-safe singleton
def test_get_engine_thread_safe_singleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_engine()
    db_file = tmp_path / "concurrent.db"
    monkeypatch.setattr("src.core.database.DEFAULT_DB_PATH", db_file)

    with ThreadPoolExecutor(max_workers=6) as pool:
        engines = list(pool.map(lambda _: get_engine(), range(6)))

    assert len({id(e) for e in engines}) == 1
    reset_engine()


# 11. load_preset rejects external .json string path and handles corrupted JSON
def test_load_preset_rejects_external_json_string_and_handles_corrupt_json(tmp_path: Path) -> None:
    external_json = tmp_path / "outside.json"
    external_json.write_text(json.dumps({"creator_id": "outside", "name": "Outside"}), encoding="utf-8")

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    loaded_ext = load_preset(str(external_json), base_dir=presets_dir)
    assert loaded_ext.creator_id == "default"

    loaded_corrupt = load_preset("broken", base_dir=presets_dir)
    assert loaded_corrupt.creator_id == "default"


# 12. Pipeline default whisper_model matches PipelineSettings ("small")
def test_pipeline_default_whisper_model_matches_settings(tmp_path: Path) -> None:
    session = _make_memory_session()
    job = Job(id="job_whisper_default", source_url="https://example.com/v")
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(
        job=job,
        session=session,
        base_jobs_dir=tmp_path / "jobs",
        output_shorts_dir=tmp_path / "shorts",
        settings=None,
    )
    assert pipe.whisper_model == "small"
    assert pipe.precise_segment_cuts is True


# 13. Remote download_video_segment passes force_keyframes_at_cuts and logs drift > 0.30s
def test_download_video_segment_precise_cuts_and_drift_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_opts: list[dict[str, Any]] = []

    class FakeYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.append(opts)
            self._opts = opts

        def __enter__(self) -> "FakeYoutubeDL":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def download(self, urls: list[str]) -> None:
            out_prefix = self._opts["outtmpl"].replace(".%(ext)s", "")
            out_file = Path(f"{out_prefix}.mp4")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"fake_mp4_segment")

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._resolve_ffmpeg_bins", lambda *_: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        lambda *a, **kw: MagicMock(returncode=0, stdout="11.20\n", stderr=""),
    )

    out_a = tmp_path / "seg_a.mp4"
    with caplog.at_level("WARNING"):
        download_video_segment("https://example.com/watch?v=abc", 10.0, 20.0, out_a)
    assert captured_opts[-1]["force_keyframes_at_cuts"] is True
    assert "desvio de 1.20s" in caplog.text

    out_b = tmp_path / "seg_b.mp4"
    download_video_segment("https://example.com/watch?v=abc", 10.0, 20.0, out_b, precise_cuts=False)
    assert captured_opts[-1]["force_keyframes_at_cuts"] is False

    # Direct check on _log_segment_duration_drift within 0.30s tolerance emits no warning
    caplog.clear()
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        lambda *a, **kw: MagicMock(returncode=0, stdout="10.10\n", stderr=""),
    )
    with caplog.at_level("WARNING"):
        measured = _log_segment_duration_drift(out_b, 10.0, "ffprobe")
    assert measured == pytest.approx(10.10)
    assert "desvio" not in caplog.text


# 14. Local-mode peak selection snaps boundaries to pauses (>= 0.35s) and terminal punctuation
def test_local_peak_candidates_snap_to_pauses_and_terminal_punctuation(tmp_path: Path) -> None:
    session = _make_memory_session()
    job = Job(
        id="job_local_snap",
        source_url="https://example.com/v",
        duration_seconds=80.0,
    )
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(
        job=job,
        session=session,
        base_jobs_dir=tmp_path / "jobs",
        output_shorts_dir=tmp_path / "shorts",
    )

    # Peak at t=35 -> default window [20.0, 50.0] (target_len=30.0)
    # Place words straddling 20.0 and 50.0 with pauses (>=0.35s) & punctuation at 21.0..21.7 and 48.0..48.6
    words = [
        TranscriptionWord(word="anterior.", start=15.0, end=21.0),
        TranscriptionWord(word="Começa", start=21.7, end=22.4),
        TranscriptionWord(word="meio", start=34.5, end=35.2),
        TranscriptionWord(word="acabou!", start=47.4, end=48.0),
        TranscriptionWord(word="seguinte", start=48.6, end=52.0),
    ]
    signals = SignalsData(
        video_id=job.id,
        duration_seconds=80.0,
        signals=[
            NormalizedSignalPoint(
                timestamp=float(t),
                audio_rms_db=-10.0 if t == 35 else -30.0,
                vad_probability=0.9 if t == 35 else 0.2,
                heatmap_intensity=0.0,
                composite_hype_score=0.95 if t == 35 else 0.1,
            )
            for t in range(80)
        ],
    )

    cands = pipe._select_local_peak_candidates(signals, max_clips=1, words=words)
    assert len(cands) == 1
    c = cands[0]
    # Snapped start lands in pause before "Começa" (21.55) instead of 20.0,
    # and snapped end lands in pause after "acabou!" (48.15) instead of chopping "seguinte" at 50.0.
    assert 21.0 < c.start_time <= 21.7
    assert 48.0 <= c.end_time < 48.6


# 15. Stage 2 reuses source_metadata.json heatmap without calling extract_youtube_heatmap
def test_stage_analyze_signals_reuses_source_metadata_heatmap_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _make_memory_session()
    job = Job(
        id="job_sidecar_heat",
        source_url="https://www.youtube.com/watch?v=abc123",
        platform=PlatformType.YOUTUBE,
        duration_seconds=30.0,
    )
    session.add(job)
    session.commit()

    pipe = AutoClipPipeline(
        job=job,
        session=session,
        base_jobs_dir=tmp_path / "jobs",
        output_shorts_dir=tmp_path / "shorts",
    )
    cached_heat = [{"timestamp": 10.0, "intensity": 0.92}]
    atomic_write_json(pipe.job_dir / "source_metadata.json", {"heatmap": cached_heat})

    def fail_extract(*_a, **_kw):
        raise AssertionError("extract_youtube_heatmap must not be called when source_metadata.json exists")

    seen_heat: list[Any] = []

    def fake_fuse(**kw):
        seen_heat.append(kw.get("heatmap_data"))
        return SignalsData(video_id=job.id, duration_seconds=30.0, signals=[])

    monkeypatch.setattr("src.ingestors.heatmap_extractor.extract_youtube_heatmap", fail_extract)
    monkeypatch.setattr("src.pipeline.analyze_and_fuse_signals", fake_fuse)

    pipe._stage_analyze_signals(pipe.job_dir / "audio.m4a")
    assert seen_heat == [cached_heat]


# 16. Resume skips APPROVED/REJECTED clips and preserves requested_count on partial failure
def test_stage_download_and_render_skips_approved_rejected_and_preserves_partial_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    shorts_dir.mkdir(parents=True)

    job = Job(
        id="job_resume_curated",
        source_url="https://www.youtube.com/watch?v=curated123",
        platform=PlatformType.YOUTUBE,
        status=JobStatus.QUEUED,
    )
    session.add(job)
    # Pre-seed APPROVED and REJECTED clips in DB + on disk
    p_app = shorts_dir / "job_resume_curated_c_app.mp4"
    p_rej = shorts_dir / "job_resume_curated_c_rej.mp4"
    p_app.write_bytes(b"APPROVED_MP4" * 200)
    p_rej.write_bytes(b"REJECTED_MP4" * 200)
    session.add(
        Clip(
            id="job_resume_curated_c_app",
            job_id=job.id,
            start_time=0.0,
            end_time=20.0,
            virality_score=90.0,
            rendered_path=str(p_app),
            status=ClipStatus.APPROVED,
        )
    )
    session.add(
        Clip(
            id="job_resume_curated_c_rej",
            job_id=job.id,
            start_time=25.0,
            end_time=45.0,
            virality_score=85.0,
            rendered_path=str(p_rej),
            status=ClipStatus.REJECTED,
        )
    )
    session.commit()

    events: list[ProgressEvent] = []
    pipe = AutoClipPipeline(
        job=job,
        session=session,
        base_jobs_dir=jobs_dir,
        output_shorts_dir=shorts_dir,
        progress_cb=events.append,
    )
    (pipe.job_dir / "audio.m4a").write_bytes(b"A" * 2000)
    monkeypatch.setattr("src.pipeline.verify_extracted_audio", lambda p, **kw: MagicMock(duration_seconds=90.0))
    atomic_write_json(pipe.job_dir / "signals_normalized.json", SignalsData(video_id=job.id, duration_seconds=90.0))
    atomic_write_json(pipe.job_dir / "transcription_words.json", TranscriptionData(duration_seconds=90.0))
    cands = [
        ClipCandidate(clip_id="c_app", start_time=0.0, end_time=20.0, virality_score=90.0),
        ClipCandidate(clip_id="c_rej", start_time=25.0, end_time=45.0, virality_score=85.0),
        ClipCandidate(clip_id="c_fail", start_time=50.0, end_time=70.0, virality_score=80.0),
    ]
    atomic_write_json(pipe.job_dir / "llm_candidates.json", [c.model_dump() for c in cands])

    def fake_dl_seg(self, url, start_time, end_time, output_path, precise_cuts=True):
        out = Path(output_path)
        if "c_fail" in out.name:
            raise RuntimeError("403 segment download failure")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RAW_SEG" * 200)
        return out

    rendered_called: list[str] = []

    def fake_render(*args, **kwargs):
        rendered_called.append(kwargs["clip"].clip_id)
        return _FakeRenderResult(is_valid=True, file_size_bytes=5000)

    monkeypatch.setattr("src.pipeline.YtDlpIngestor.download_video_segment", fake_dl_seg)
    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render)

    rendered = pipe.run(max_clips=3)
    # Neither APPROVED nor REJECTED was re-rendered or overwritten
    assert rendered_called == []
    assert len(rendered) == 2
    assert session.get(Clip, "job_resume_curated_c_app").status == ClipStatus.APPROVED
    assert session.get(Clip, "job_resume_curated_c_rej").status == ClipStatus.REJECTED

    # Partial completion warning accurately compares 2 rendered against 3 requested (before c_fail was dropped)
    completed_warnings = [
        ev for ev in events if ev.stage == JobStatus.COMPLETED.value and ev.level == "warning"
    ]
    assert len(completed_warnings) == 1
    assert completed_warnings[0].detail == {"rendered_count": 2, "requested_count": 3}


# 17. Pipeline passes whisper_beam_size and divides render_threads in parallel render mode
def test_pipeline_passes_beam_size_and_parallel_render_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _make_memory_session()
    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"fake_video")

    job = Job(id="job_settings_pipe", source_url=str(local_vid), platform=PlatformType.LOCAL)
    session.add(job)
    session.commit()

    settings = PipelineSettings(
        whisper_beam_size=5,
        render_threads=6,
        render_encoder="libx264",
        enable_parallel_render=True,
    )
    pipe = AutoClipPipeline(
        job=job,
        session=session,
        base_jobs_dir=tmp_path / "jobs",
        output_shorts_dir=tmp_path / "shorts",
        settings=settings,
    )

    captured_beam: list[int] = []

    class SpyWhisper:
        def __init__(self, **kw):
            captured_beam.append(kw["beam_size"])

        def transcribe(self, *a, **kw):
            return TranscriptionData(duration_seconds=60.0, words=[])

        def unload(self):
            pass

    monkeypatch.setattr("src.pipeline.WhisperTranscriptionEngine", SpyWhisper)
    pipe._stage_transcribe_audio(pipe.job_dir / "audio.m4a")
    assert captured_beam == [5]

    seen_threads: list[int] = []

    def fake_render(self, *args, **kwargs):
        seen_threads.append(self.threads)
        out = kwargs["output_path"]
        out.write_bytes(b"RENDERED" * 200)
        return _FakeRenderResult(is_valid=True, file_size_bytes=1600)

    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render)

    cands = [
        ClipCandidate(clip_id="p1", start_time=0.0, end_time=20.0),
        ClipCandidate(clip_id="p2", start_time=25.0, end_time=45.0),
    ]
    res = pipe._stage_download_and_render(cands, TranscriptionData(duration_seconds=60.0))
    assert len(res) == 2
    assert seen_threads == [3, 3]


# 18. _can_stream_copy_aac validates AAC codec, bitrate ceiling, and probe errors
def test_can_stream_copy_aac_checks_codec_bitrate_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "input.mp4"
    src.write_bytes(b"video")
    seen_calls: list[tuple[list[str], int]] = []

    def _mock_probe(payload: Any = None, rc: int = 0, stdout_raw: Optional[str] = None):
        def _run(cmd, **kwargs):
            seen_calls.append((cmd, kwargs.get("timeout")))
            out = stdout_raw if stdout_raw is not None else json.dumps(payload)
            return MagicMock(returncode=rc, stdout=out, stderr="")

        return _run

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": [{"codec_name": "aac", "bit_rate": "128000", "sample_rate": "48000"}]}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is True
    assert seen_calls[-1][0][:8] == [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,bit_rate,sample_rate,channels",
        "-of",
    ]
    assert seen_calls[-1][1] == 15

    # Missing/N/A bitrate on AAC rejected (to avoid exceeding size budget); <= 256000 allowed; > 256000 rejected
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": [{"codec_name": "aac", "bit_rate": "N/A"}]}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": [{"codec_name": "aac", "bit_rate": "256000"}]}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is True

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": [{"codec_name": "aac", "bit_rate": "320000"}]}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    # Non-AAC codec, empty streams, non-zero exit, invalid JSON, timeout -> False
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": [{"codec_name": "opus", "bit_rate": "128000"}]}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({"streams": []}),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe({}, rc=1),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        _mock_probe(stdout_raw="{bad json"),
    )
    assert _can_stream_copy_aac(src, "ffprobe") is False

    def _raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=15)

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _raise_timeout)
    assert _can_stream_copy_aac(src, "ffprobe") is False


# 19. _extract_audio_ffmpeg uses -c:a copy when eligible and falls back to -c:a aac on failure or ineligibility
def test_extract_audio_ffmpeg_stream_copy_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "source.mp4"
    src.write_bytes(b"video_bytes")
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._resolve_ffmpeg_bins", lambda *_: ("ffmpeg", "ffprobe"))

    # Case 1: _can_stream_copy_aac True -> uses -c:a copy only
    cmds_copy_ok: list[list[str]] = []
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._can_stream_copy_aac", lambda *_: True)

    def _run_copy_ok(cmd, **kwargs):
        cmds_copy_ok.append(cmd)
        Path(cmd[-1]).write_bytes(b"COPIED_AAC_DATA")
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _run_copy_ok)
    out_copy = tmp_path / "out_copy" / "audio.m4a"
    res_copy = _extract_audio_ffmpeg(src, out_copy)
    assert res_copy == out_copy
    assert out_copy.read_bytes() == b"COPIED_AAC_DATA"
    assert len(cmds_copy_ok) == 1
    assert "-c:a" in cmds_copy_ok[0] and cmds_copy_ok[0][cmds_copy_ok[0].index("-c:a") + 1] == "copy"

    # Case 2: _can_stream_copy_aac True, copy fails -> cleans temp and falls back to -c:a aac
    cmds_fallback: list[list[str]] = []

    def _run_copy_fail_then_aac(cmd, **kwargs):
        cmds_fallback.append(cmd)
        codec = cmd[cmd.index("-c:a") + 1]
        if codec == "copy":
            Path(cmd[-1]).write_bytes(b"corrupt_partial")
            return MagicMock(returncode=1, stdout="", stderr="copy failed")
        Path(cmd[-1]).write_bytes(b"REENCODED_AAC_DATA")
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _run_copy_fail_then_aac)
    out_fb = tmp_path / "out_fb" / "audio.m4a"
    res_fb = _extract_audio_ffmpeg(src, out_fb)
    assert res_fb == out_fb
    assert out_fb.read_bytes() == b"REENCODED_AAC_DATA"
    assert [c[c.index("-c:a") + 1] for c in cmds_fallback] == ["copy", "aac"]
    assert not out_fb.with_suffix(".part.m4a").exists()

    # Case 3: _can_stream_copy_aac False -> skips copy and uses -c:a aac directly
    cmds_no_copy: list[list[str]] = []
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._can_stream_copy_aac", lambda *_: False)

    def _run_reencode_only(cmd, **kwargs):
        cmds_no_copy.append(cmd)
        Path(cmd[-1]).write_bytes(b"DIRECT_AAC_DATA")
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _run_reencode_only)
    out_reenc = tmp_path / "out_reenc" / "audio.m4a"
    res_reenc = _extract_audio_ffmpeg(src, out_reenc)
    assert res_reenc == out_reenc
    assert out_reenc.read_bytes() == b"DIRECT_AAC_DATA"
    assert len(cmds_no_copy) == 1
    assert cmds_no_copy[0][cmds_no_copy[0].index("-c:a") + 1] == "aac"


# 20. Vectorized _compute_vad_overlaps_vectorized handles all boundary and clamping cases
def test_compute_vad_overlaps_vectorized_edge_cases() -> None:
    # Intra-second interval
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(0.2, 0.7)], 3),
        [0.5, 0.0, 0.0],
    )

    # Exact integer boundaries
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(4.0, 5.0)], 7),
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )

    # Multi-second interval spanning partial left, full interior, and partial right bins
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(1.2, 4.7)], 6),
        [0.0, 0.8, 1.0, 1.0, 0.7, 0.0],
    )

    # Out-of-range and negative clamping
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(-2.5, -0.5), (-1.0, 1.3), (8.4, 15.0), (12.0, 14.0)], 10),
        [1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 1.0],
    )

    # Overlapping intervals (both saturating and non-saturating)
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(0.2, 1.5), (1.0, 2.6), (1.2, 1.8)], 4),
        [0.8, 1.0, 0.6, 0.0],
    )
    np.testing.assert_allclose(
        _compute_vad_overlaps_vectorized([(1.1, 1.3), (1.2, 1.5)], 3),
        [0.0, 0.4, 0.0],
    )

    # Empty / zero total_seconds
    np.testing.assert_allclose(_compute_vad_overlaps_vectorized([], 4), [0.0, 0.0, 0.0, 0.0])
    assert len(_compute_vad_overlaps_vectorized([(0.0, 1.0)], 0)) == 0


# 21. WhisperTranscriptionEngine resolves cpu_threads=0 via default_cpu_threads()
def test_whisper_engine_cpu_threads_auto_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_auto = default_cpu_threads()
    assert WhisperTranscriptionEngine().cpu_threads == expected_auto
    assert WhisperTranscriptionEngine(cpu_threads=0).cpu_threads == expected_auto
    assert WhisperTranscriptionEngine(cpu_threads=-2).cpu_threads == expected_auto

    max_threads = max(2, os.cpu_count() or 8)
    assert WhisperTranscriptionEngine(cpu_threads=4).cpu_threads == min(4, max_threads)

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert WhisperTranscriptionEngine(cpu_threads=0).cpu_threads == 6
    assert WhisperTranscriptionEngine(cpu_threads=4).cpu_threads == 4

    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert WhisperTranscriptionEngine(cpu_threads=4).cpu_threads == 2


def test_g3_pipeline_settings_env_short_video_overlap_and_cross_job_clip_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WHISPER_MODEL", "medium")
    monkeypatch.setenv("AUTOCLIP_GEMINI_MODEL", "gemini-4-carbon")
    session = _make_memory_session()
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    local_vid = tmp_path / "short_vid.mp4"
    local_vid.write_bytes(b"video")

    job1 = Job(id="job_g3_1", source_url=str(local_vid), platform=PlatformType.LOCAL, duration_seconds=3.2)
    job2 = Job(id="job_g3_2", source_url=str(local_vid), platform=PlatformType.LOCAL, duration_seconds=45.0)
    session.add_all([job1, job2])
    session.commit()

    pipe1 = AutoClipPipeline(job=job1, session=session, base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir)
    assert pipe1.whisper_model == "medium"
    assert pipe1.gemini_model == "gemini-4-carbon"

    # Short <5s video must not be inflated to 5.0s
    sigs_short = SignalsData(
        video_id=job1.id,
        duration_seconds=3.2,
        signals=[NormalizedSignalPoint(timestamp=1.5, audio_rms_db=-5.0, vad_probability=0.9, heatmap_intensity=0.8, composite_hype_score=0.9)],
    )
    cands_short = pipe1._select_local_peak_candidates(sigs_short, max_clips=1)
    assert len(cands_short) == 1
    assert cands_short[0].end_time <= 3.2

    # Containment >= 0.50 check rejects sub-interval inside existing clip
    assert pipe1._intervals_overlap(10.0, 20.0, 0.0, 60.0) is True

    # Corrupt llm_candidates.json clears segments/ and registers llm_json on regeneration
    seg_stale = pipe1.job_dir / "segments" / "old_raw.mp4"
    seg_stale.parent.mkdir(parents=True, exist_ok=True)
    seg_stale.write_bytes(b"stale")
    (pipe1.job_dir / "llm_candidates.json").write_text("{bad json", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pipe1._stage_llm_scoring(TranscriptionData(duration_seconds=3.2, words=[]), sigs_short, max_clips=1)
    assert not seg_stale.exists()
    llm_items = session.exec(
        select(StorageItem).where(StorageItem.job_id == job1.id, StorageItem.item_type == "llm_json")
    ).all()
    assert len(llm_items) == 1 and llm_items[0].can_delete is False

    # Cross-job Clip.id collision disambiguation + no "renderizado" log when is_valid=False
    colliding_id = f"{job2.id}_shared_c1"
    session.add(Clip(id=colliding_id, job_id=job1.id, start_time=0.0, end_time=10.0, virality_score=80.0, status=ClipStatus.RENDERED))
    session.commit()

    events: list[ProgressEvent] = []
    pipe2 = AutoClipPipeline(
        job=job2,
        session=session,
        base_jobs_dir=jobs_dir,
        output_shorts_dir=shorts_dir,
        progress_cb=events.append,
    )
    monkeypatch.setattr(
        "src.pipeline.VideoRenderEngine.render_clip",
        lambda *a, **kw: _FakeRenderResult(is_valid=False, metrics={"encoder_used": "libx264"}, error="bad output"),
    )
    with pytest.raises(RuntimeError, match="Nenhum clipe"):
        pipe2._stage_download_and_render(
            [ClipCandidate(clip_id="shared_c1", start_time=0.0, end_time=12.0)],
            TranscriptionData(duration_seconds=45.0, words=[]),
        )
    assert not any("renderizado" in ev.message for ev in events)

    # When render succeeds, colliding clip id is disambiguated rather than overwriting job1's clip
    def _ok_render(_self, source_video_path, clip, words, preset, output_path, **kwargs):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4-ok" * 500)
        return MagicMock(is_valid=True, output_path=output_path, file_size_bytes=3000, metrics={"encoder_used": "libx264"})

    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", _ok_render)
    out_paths = pipe2._stage_download_and_render(
        [ClipCandidate(clip_id="shared_c1", start_time=0.0, end_time=12.0)],
        TranscriptionData(duration_seconds=45.0, words=[]),
    )
    assert len(out_paths) == 1
    assert session.get(Clip, colliding_id).job_id == job1.id
    job2_clips = session.exec(select(Clip).where(Clip.job_id == job2.id)).all()
    assert len(job2_clips) == 1 and job2_clips[0].id != colliding_id
