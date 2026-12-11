"""Resilience tests covering Phase 1 (DB/FSM/Storage/Pipeline) and Phase 2 (Gemini/Ingest/Whisper)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.core.database import get_session, init_db
from src.core.fsm import JobStateMachine, atomic_write_json, determine_resume_state
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    CreatorPreset,
    Job,
    JobStatus,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    StorageItem,
    TranscriptionData,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.core.storage import DiskUsage, prune_fifo, register_storage_item
from src.ingestors.heatmap_extractor import extract_youtube_heatmap
from src.llm_engine.gemini_client import GeminiScoringClient
from src.pipeline import AutoClipPipeline, ProgressEvent
from src.transcription.whisper_engine import WhisperTranscriptionEngine
from src.video_engine.renderer import RenderResult


def _seed_stage_caches(
    pipe: AutoClipPipeline,
    candidates: List[ClipCandidate],
    duration: float = 120.0,
) -> tuple[SignalsData, TranscriptionData]:
    (pipe.job_dir / "audio.m4a").write_bytes(b"A" * 2048)
    signals = SignalsData(
        video_id=pipe.job.id,
        duration_seconds=duration,
        sampling_rate_hz=1.0,
        signals=[
            NormalizedSignalPoint(
                timestamp=float(t),
                audio_rms_db=-12.0,
                vad_probability=0.9 if t % 10 < 6 else 0.1,
                heatmap_intensity=0.5,
                composite_hype_score=0.9 if t in (20, 60, 100) else 0.3,
            )
            for t in range(int(duration))
        ],
    )
    atomic_write_json(pipe.job_dir / "signals_normalized.json", signals)
    words = [
        TranscriptionWord(word=f"palavra{i}", start=float(i * 2), end=float(i * 2 + 1), probability=0.95)
        for i in range(int(duration // 2))
    ]
    trans = TranscriptionData(language="pt", duration_seconds=duration, words=words)
    atomic_write_json(pipe.job_dir / "transcription_words.json", trans)
    atomic_write_json(pipe.job_dir / "llm_candidates.json", [c.model_dump() for c in candidates])
    return signals, trans


def test_concurrent_segment_download_and_render_no_object_deleted_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ThreadPoolExecutor segment downloads with real get_session() never hit ObjectDeletedError."""
    init_db()
    candidates = [
        ClipCandidate(
            clip_id=f"conc_{i}",
            start_time=float(i * 22 + 2),
            end_time=float(i * 22 + 20),
            virality_score=85.0 - i,
            hook_strength=0.8,
            suggested_title_overlay=f"Clipe {i}",
        )
        for i in range(5)
    ]

    monkeypatch.setattr(
        "src.pipeline.verify_extracted_audio",
        lambda p, **kw: MagicMock(duration_seconds=140.0),
    )

    def fake_download_segment(self, url, start_time, end_time, output_path, precise_cuts=True):
        assert url == "https://youtube.com/watch?v=concurrent_test"
        time.sleep(0.01)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RAW_SEG_BYTES" * 100)
        return out

    def fake_render_clip(self, source_video_path, clip, words, preset, output_path, temp_dir=None, **kw):
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RENDERED_MP4" * 200)
        return RenderResult(
            output_path=out,
            duration_seconds=clip.duration,
            file_size_bytes=out.stat().st_size,
            is_valid=True,
            clip_id=clip.clip_id,
            metrics={"encoder_used": "libx264"},
        )

    monkeypatch.setattr("src.pipeline.YtDlpIngestor.download_video_segment", fake_download_segment)
    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render_clip)

    with get_session() as session:
        job = Job(
            id="job_conc_sqlite",
            source_url="https://youtube.com/watch?v=concurrent_test",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(job=job, session=session)
        _signals, trans = _seed_stage_caches(pipe, candidates, duration=140.0)
        rendered = pipe._stage_download_and_render(candidates, trans)

        assert len(rendered) == 5
        assert all(p.is_file() for p in rendered)
        clips = session.exec(select(Clip).where(Clip.job_id == "job_conc_sqlite")).all()
        assert len(clips) == 5
        assert all(c.status == ClipStatus.RENDERED for c in clips)
        items = session.exec(select(StorageItem).where(StorageItem.job_id == "job_conc_sqlite")).all()
        assert len([it for it in items if it.item_type == "raw_segment"]) == 5
        assert len([it for it in items if it.item_type == "final_render"]) == 5


def test_partial_segment_download_failure_completes_with_remaining_clips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When 1 of 3 segment downloads fails, pipeline completes with 2 clips and emits a warning."""
    init_db()
    candidates = [
        ClipCandidate(clip_id="seg_1", start_time=5.0, end_time=25.0, virality_score=90.0),
        ClipCandidate(clip_id="seg_2", start_time=35.0, end_time=55.0, virality_score=85.0),
        ClipCandidate(clip_id="seg_3", start_time=65.0, end_time=85.0, virality_score=80.0),
    ]
    events: List[ProgressEvent] = []

    monkeypatch.setattr(
        "src.pipeline.verify_extracted_audio",
        lambda p, **kw: MagicMock(duration_seconds=120.0),
    )

    def fake_download_segment(self, url, start_time, end_time, output_path, precise_cuts=True):
        out = Path(output_path)
        if "seg_2" in out.name:
            raise RuntimeError("HTTP Error 403 on segment 2")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RAW_SEG" * 200)
        return out

    def fake_render_clip(self, source_video_path, clip, words, preset, output_path, temp_dir=None, **kw):
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MP4_OK" * 300)
        return RenderResult(
            output_path=out,
            duration_seconds=clip.duration,
            file_size_bytes=out.stat().st_size,
            is_valid=True,
            clip_id=clip.clip_id,
            metrics={"encoder_used": "libx264"},
        )

    monkeypatch.setattr("src.pipeline.YtDlpIngestor.download_video_segment", fake_download_segment)
    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render_clip)

    with get_session() as session:
        job = Job(
            id="job_partial_dl",
            source_url="https://youtube.com/watch?v=partial_dl",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(job=job, session=session, progress_cb=events.append)
        _seed_stage_caches(pipe, candidates, duration=120.0)
        rendered = pipe.run(max_clips=3)

        assert len(rendered) == 2
        assert job.status == JobStatus.COMPLETED
        assert any(ev.level == "warning" and "seg_2" in ev.message for ev in events)


def test_partial_clip_render_failure_completes_with_remaining_clips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When 1 of 3 clip renders raises an exception, pipeline completes with the remaining 2."""
    init_db()
    local_vid = tmp_path / "source.mp4"
    local_vid.write_bytes(b"LOCAL_MP4" * 200)

    candidates = [
        ClipCandidate(clip_id="ren_1", start_time=5.0, end_time=25.0, virality_score=90.0),
        ClipCandidate(clip_id="ren_2", start_time=35.0, end_time=55.0, virality_score=85.0),
        ClipCandidate(clip_id="ren_3", start_time=65.0, end_time=85.0, virality_score=80.0),
    ]
    events: List[ProgressEvent] = []

    monkeypatch.setattr(
        "src.pipeline.verify_extracted_audio",
        lambda p, **kw: MagicMock(duration_seconds=120.0),
    )

    def fake_render_clip(self, source_video_path, clip, words, preset, output_path, temp_dir=None, **kw):
        if clip.clip_id.endswith("ren_2"):
            raise RuntimeError("simulated ffmpeg error on ren_2")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MP4_OK" * 300)
        return RenderResult(
            output_path=out,
            duration_seconds=clip.duration,
            file_size_bytes=out.stat().st_size,
            is_valid=True,
            clip_id=clip.clip_id,
            metrics={"encoder_used": "libx264"},
        )

    monkeypatch.setattr("src.pipeline.VideoRenderEngine.render_clip", fake_render_clip)

    with get_session() as session:
        job = Job(
            id="job_partial_render",
            source_url=str(local_vid),
            platform=PlatformType.LOCAL,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(job=job, session=session, progress_cb=events.append)
        _seed_stage_caches(pipe, candidates, duration=120.0)
        rendered = pipe.run(max_clips=3)

        assert len(rendered) == 2
        assert job.status == JobStatus.COMPLETED
        assert any(ev.level == "warning" and "ren_2" in ev.message for ev in events)


def test_gemini_daily_quota_429_fails_fast_and_falls_over_to_secondary_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daily 429 quota exhaustion skips sleep, records model, and falls over to gemini-3.8-flash."""
    sleep_calls: list[float] = []
    monkeypatch.setattr("src.llm_engine.gemini_client.time.sleep", lambda s: sleep_calls.append(s))

    client = GeminiScoringClient(
        api_key="fake-key-123",
        model_name="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash", "gemini-2.5-flash"),
        max_retries=2,
    )

    called_models: list[str] = []

    def fake_generate_content(*, model: str, contents: Any, config: Any):
        called_models.append(model)
        if model == "gemini-4-hydrogen":
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: "
                "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
                "limit: 20, model: gemini-4-hydrogen, retryDelay: '17733s'"
            )
        payload = ViralClipsResponse(
            window_index=0,
            analyzed_duration_seconds=120.0,
            candidates=[
                ClipCandidate(
                    clip_id="fb_clip_1",
                    start_time=10.0,
                    end_time=35.0,
                    virality_score=88.0,
                    hook_strength=0.9,
                    suggested_title_overlay="FALLBACK OK",
                    caption_text="Funciona!",
                )
            ],
        )
        return SimpleNamespace(text=payload.model_dump_json())

    monkeypatch.setattr(client.client.models, "generate_content", fake_generate_content)

    words = [TranscriptionWord(word=f"w{i}", start=float(i), end=float(i + 0.5)) for i in range(60)]
    signals = [
        NormalizedSignalPoint(
            timestamp=float(i),
            audio_rms_db=-10.0,
            vad_probability=0.8,
            heatmap_intensity=0.5,
            composite_hype_score=0.8,
        )
        for i in range(60)
    ]
    preset = CreatorPreset(creator_id="test_p", name="Test Preset", min_virality_score=75.0)

    cands = client.analyze_stream(
        words=words,
        signals=signals,
        preset=preset,
        max_clips=2,
        raise_on_total_failure=True,
    )

    assert sleep_calls == []
    assert "gemini-4-hydrogen" in client._quota_exhausted_models
    assert "gemini-3.8-flash" in called_models
    assert len(cands) == 1
    assert cands[0].clip_id == "fb_clip_1"


def test_stage_llm_scoring_tops_up_partial_gemini_results_with_local_peaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Gemini returns fewer clips than max_clips, local peak selection tops up the remainder."""
    init_db()
    with get_session() as session:
        job = Job(
            id="job_topup",
            source_url="https://youtube.com/watch?v=topup",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.TRANSCRIBING,
        )
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(job=job, session=session, gemini_api_key="fake-key")
        signals = SignalsData(
            video_id=job.id,
            duration_seconds=180.0,
            sampling_rate_hz=1.0,
            signals=[
                NormalizedSignalPoint(
                    timestamp=float(t),
                    audio_rms_db=-10.0 if t in (75, 145) else -30.0,
                    vad_probability=0.9 if t in (75, 145) else 0.2,
                    heatmap_intensity=0.0,
                    composite_hype_score=0.95 if t == 75 else (0.90 if t == 145 else 0.1),
                )
                for t in range(180)
            ],
        )
        trans = TranscriptionData(
            language="pt",
            duration_seconds=180.0,
            words=[TranscriptionWord(word="oi", start=10.0, end=10.5)],
        )

        gemini_only = [
            ClipCandidate(
                clip_id="gem_1",
                start_time=5.0,
                end_time=35.0,
                virality_score=92.0,
            )
        ]
        monkeypatch.setattr(
            "src.pipeline.GeminiScoringClient.analyze_stream",
            lambda self, *a, **kw: list(gemini_only),
        )

        result = pipe._stage_llm_scoring(trans, signals, max_clips=3)
        assert len(result) == 3
        assert result[0].clip_id == "gem_1"
        for i in range(len(result)):
            for j in range(i + 1, len(result)):
                a, b = result[i], result[j]
                inter = max(0.0, min(a.end_time, b.end_time) - max(a.start_time, b.start_time))
                union = max(a.end_time, b.end_time) - min(a.start_time, b.start_time)
                assert (inter / union) < 0.35


def test_prune_fifo_skips_protected_row_and_continues_pruning(tmp_path: Path) -> None:
    """A misflagged protected StorageItem (can_delete=True) does not stop pruning subsequent temp_audio."""
    init_db()
    with get_session() as session:
        job = Job(id="job_prune_resil", source_url="https://example.com/v")
        session.add(job)
        session.commit()

        protected_json = tmp_path / "signals_normalized.json"
        protected_json.write_text("{}", encoding="utf-8")
        temp_audio = tmp_path / "audio.m4a"
        temp_audio.write_bytes(b"audio_bytes" * 10)

        bad_item = register_storage_item(session, job.id, protected_json, "signals_json", can_delete=True)
        ok_item = register_storage_item(session, job.id, temp_audio, "temp_audio", can_delete=True)

        calls = 0

        def fake_disk_usage(_p):
            nonlocal calls
            calls += 1
            if calls == 1:
                return DiskUsage(total=100, used=92, free=8, percent_used=0.92)
            return DiskUsage(total=100, used=70, free=30, percent_used=0.70)

        pruned = prune_fifo(session, base_path=tmp_path, threshold=0.85, target_watermark=0.80, disk_usage_fn=fake_disk_usage)
        assert pruned == 1
        assert protected_json.is_file()
        assert not temp_audio.exists()
        assert session.get(StorageItem, bad_item.id) is not None
        assert session.get(StorageItem, ok_item.id) is None


def test_whisper_cuda_oom_fallback_and_zero_word_vad_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA OOM triggers CPU int8 + large->small step-down; 0 words on >5s retries with vad_filter=False."""
    dummy_audio = tmp_path / "audio.m4a"
    dummy_audio.write_bytes(b"AUDIO")

    # Part A: CUDA OOM fallback
    constructed: list[tuple[str, str, str]] = []

    class FakeOOMModel:
        def __init__(self, model_size: str, device: str, compute_type: str, cpu_threads: int = 2):
            constructed.append((model_size, device, compute_type))
            if device == "cuda":
                raise RuntimeError("CUDA out of memory while allocating tensor")

        def transcribe(self, *args, **kwargs):
            seg = SimpleNamespace(
                end=2.0,
                words=[SimpleNamespace(word="ok", start=0.5, end=1.2, probability=0.9)],
            )
            return iter([seg]), SimpleNamespace(duration=2.0, language="pt")

    monkeypatch.setattr("src.transcription.whisper_engine.register_cuda_dll_dirs", lambda: [])
    monkeypatch.setattr("src.transcription.whisper_engine.WhisperModel", FakeOOMModel)

    eng_oom = WhisperTranscriptionEngine(model_size="large-v3", device="cuda", compute_type="float16")
    res_oom = eng_oom.transcribe(dummy_audio)
    assert eng_oom.device == "cpu"
    assert eng_oom.compute_type == "int8"
    assert eng_oom.model_size == "small"
    assert constructed == [("large-v3", "cuda", "float16"), ("small", "cpu", "int8")]
    assert [w.word for w in res_oom.words] == ["ok"]

    # Part B: 0 words on > 5.0s triggers retry with vad_filter=False
    vad_calls: list[bool] = []

    class FakeVadModel:
        def transcribe(self, *args, **kwargs):
            use_vad = bool(kwargs.get("vad_filter", True))
            vad_calls.append(use_vad)
            if use_vad:
                return iter([]), SimpleNamespace(duration=12.0, language="pt")
            seg = SimpleNamespace(
                end=6.0,
                words=[SimpleNamespace(word="recuperado", start=1.0, end=2.0, probability=0.88)],
            )
            return iter([seg]), SimpleNamespace(duration=12.0, language="pt")

    eng_vad = WhisperTranscriptionEngine(model_size="small", device="cpu", compute_type="int8")
    eng_vad._model = FakeVadModel()
    res_vad = eng_vad.transcribe(dummy_audio)
    assert vad_calls == [True, False]
    assert [w.word for w in res_vad.words] == ["recuperado"]


def test_extract_youtube_heatmap_skips_ytdlp_when_metadata_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fetched metadata without heatmap must not trigger a second yt-dlp extraction."""
    import yt_dlp

    def fail_ytdl(*args, **kwargs):
        raise AssertionError("yt_dlp.YoutubeDL must not be invoked when metadata is provided")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", fail_ytdl)
    points = extract_youtube_heatmap(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        metadata={"title": "no heatmap"},
    )
    assert points == []


def test_fsm_fail_recovers_from_pending_rollback_and_resume_ignores_temp_files(
    tmp_path: Path,
) -> None:
    """JobStateMachine.fail recovers from PendingRollbackError; determine_resume_state ignores .part/.seg_tmp."""
    init_db()
    with get_session() as session:
        job = Job(
            id="job_fsm_rec",
            source_url="https://youtube.com/watch?v=fsm",
            platform=PlatformType.YOUTUBE,
            creator_preset_id="default",
            status=JobStatus.QUEUED,
        )
        session.add(job)
        session.commit()

        fsm = JobStateMachine(job, session)
        fsm.transition_to(JobStatus.DOWNLOADING_AUDIO)

        # Force session into a failed/PendingRollbackError state via raw SQL PK collision
        from sqlalchemy import text

        with pytest.raises(IntegrityError):
            session.execute(
                text(
                    "INSERT INTO jobs "
                    "(id, source_url, platform, creator_preset_id, status, retry_count, max_retries, created_at, updated_at) "
                    "VALUES ('job_fsm_rec', 'dup', 'youtube', 'default', 'QUEUED', 0, 3, '2026-01-01T00:00:00', '2026-01-01T00:00:00')"
                )
            )
            session.commit()

        status = fsm.fail("recovered after rollback")
        assert status == JobStatus.FAILED
        assert fsm.job.status == JobStatus.FAILED
        assert fsm.job.retry_count == 1
        assert "recovered after rollback" in (fsm.job.error_message or "")

    # determine_resume_state ignores .part and .seg_tmp.mp4
    jobs_dir = tmp_path / "jobs_res"
    shorts_dir = tmp_path / "shorts_res"
    job_id = "job_tmp_art"
    job_dir = jobs_dir / job_id
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True)
    shorts_dir.mkdir(parents=True)

    atomic_write_json(
        job_dir / "llm_candidates.json",
        [{"clip_id": "c1", "start_time": 0.0, "end_time": 20.0}],
    )
    (seg_dir / "c1_raw.mp4.part").write_bytes(b"partial")
    (seg_dir / "c1_raw.seg_tmp.mp4").write_bytes(b"tmp_seg")
    (seg_dir / "c1_raw.part.mp4").write_bytes(b"part_mp4")
    (shorts_dir / f"{job_id}_c1.mp4.part").write_bytes(b"part_render")

    assert (
        determine_resume_state(
            job_id,
            base_jobs_dir=jobs_dir,
            output_shorts_dir=shorts_dir,
        )
        == JobStatus.DOWNLOADING_SEGMENTS
    )


def test_download_audio_writes_source_metadata_sidecar_and_heatmap_uses_base_opts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_download_ytdlp_with_retries writes source_metadata.json atomically and heatmap_extractor uses _build_base_ydl_opts."""
    import yt_dlp
    from src.ingestors import ytdlp_ingestor

    out_audio = tmp_path / "job_meta" / "audio.m4a"
    out_audio.parent.mkdir(parents=True, exist_ok=True)

    class _FakeYdlDownload:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> "_FakeYdlDownload":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            assert download is True
            out_audio.write_bytes(b"M4A_DATA")
            return {
                "id": "vid123",
                "heatmap": [
                    {"start_time": 0.0, "end_time": 5.0, "value": 0.25},
                    {"start_time": 5.0, "end_time": 10.0, "value": 0.95},
                ],
            }

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYdlDownload)
    res_path = ytdlp_ingestor._download_ytdlp_with_retries(
        "https://www.youtube.com/watch?v=vid123",
        out_audio,
    )
    assert res_path == out_audio

    sidecar = out_audio.parent / "source_metadata.json"
    assert sidecar.is_file()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert len(payload["heatmap"]) == 2
    assert payload["heatmap"][1]["intensity"] == 0.95

    # Verify heatmap_extractor passes cookies/ffmpeg/js opts from _build_base_ydl_opts when metadata is None
    captured_opts: dict[str, Any] = {}
    monkeypatch.setattr(
        ytdlp_ingestor,
        "_build_base_ydl_opts",
        lambda **kw: {"cookiefile": "cookies.txt", "ffmpeg_location": "C:/ffmpeg/bin", "quiet": True},
    )

    class _FakeYdlHeatmap:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> "_FakeYdlHeatmap":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            assert download is False
            return {"heatmap": [{"start_time": 12.0, "end_time": 16.0, "value": 0.8}]}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYdlHeatmap)
    pts = extract_youtube_heatmap("https://www.youtube.com/watch?v=vid123")
    assert captured_opts.get("cookiefile") == "cookies.txt"
    assert captured_opts.get("ffmpeg_location") == "C:/ffmpeg/bin"
    assert captured_opts.get("skip_download") is True
    assert len(pts) == 1
    assert pts[0]["intensity"] == 0.8
