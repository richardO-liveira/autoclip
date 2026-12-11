"""Regression tests for Wave 2 core, FSM, config, storage, and security fixes."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlmodel import Session, SQLModel, create_engine

from src.core.config import PipelineSettings, escape_ffmpeg_filter_path
from src.core.database import get_engine, reset_engine
from src.core.fsm import InvalidStateTransitionError, determine_resume_state, validate_transition
from src.core.models import ClipCandidate, CreatorPreset, CropBox, JobStatus, LayoutMode, TrackingMode
from src.core.presets import load_preset
from src.core.security import mask_secrets
from src.core.storage import _is_final_render_path, register_storage_item


def test_pipeline_settings_reads_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOCLIP_OUTPUT_LANGUAGE", "en")
    monkeypatch.setenv("WHISPER_MODEL", "medium")
    monkeypatch.setenv("WHISPER_LANGUAGE", "pt")
    monkeypatch.setenv("WHISPER_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("WHISPER_DEVICE", "cuda")
    monkeypatch.setenv("WHISPER_CPU_THREADS", "6")

    s = PipelineSettings()
    assert s.output_language == "en"
    assert s.whisper_model == "medium"
    assert s.whisper_language == "pt"
    assert s.whisper_compute_type == "float16"
    assert s.whisper_device == "cuda"
    assert s.whisper_cpu_threads == 6


def test_escape_ffmpeg_filter_path_single_quote() -> None:
    p = Path("C:/Users/O'Brien/fonts")
    escaped = escape_ffmpeg_filter_path(p)
    assert "O'\\\\\\''Brien" in escaped


def test_get_engine_caches_by_db_url(tmp_path: Path) -> None:
    reset_engine()
    url = f"sqlite:///{tmp_path / 'cache_test.db'}"
    e1 = get_engine(url)
    e2 = get_engine(url)
    assert e1 is e2
    reset_engine()


def test_clip_candidate_and_crop_box_validation() -> None:
    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="c1", start_time=-1.0, end_time=10.0)
    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="c2", start_time=10.0, end_time=10.0)
    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="c3", start_time=1.0, end_time=10.0, cold_open_start=5.0, cold_open_end=4.0)

    with pytest.raises(ValidationError):
        CropBox(x=-2, y=0, width=100, height=100)
    with pytest.raises(ValidationError):
        CropBox(x=0, y=0, width=0, height=100)


def test_creator_preset_effective_tracking_mode_consistent() -> None:
    preset = CreatorPreset(
        creator_id="p1",
        name="Test",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        camera_crop=CropBox(x=0, y=0, width=400, height=400),
        auto_face_tracking=None,
        tracking_mode=TrackingMode.LOCK_PRIMARY,
    )
    assert preset.should_use_face_tracking() is False
    assert preset.effective_tracking_mode() == TrackingMode.STATIC


def test_load_preset_corrupt_user_default_falls_back_to_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOCLIP_PRESETS_DIR", str(tmp_path))
    (tmp_path / "default.json").write_text("{corrupt json", encoding="utf-8")
    loaded = load_preset("default")
    assert loaded.creator_id == "default"
    assert loaded.focus_prompt != ""


def test_mask_secrets_long_aiza_headers_and_extra() -> None:
    long_key = "AIza" + "A" * 40
    msg = f'key={long_key}&x-goog-api-key: "{long_key}" custom=my_secret_value_123'
    masked = mask_secrets(msg, extra_secrets=["my_secret_value_123"])
    assert long_key not in masked
    assert "my_secret_value_123" not in masked


def test_fsm_resume_rejects_empty_dicts_and_terminal_transitions(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    shorts_dir = tmp_path / "shorts"
    job_dir = jobs_dir / "job_1"
    job_dir.mkdir(parents=True)
    shorts_dir.mkdir(parents=True)

    (job_dir / "llm_candidates.json").write_text(json.dumps({"candidates": []}), encoding="utf-8")
    (job_dir / "transcription_words.json").write_text(json.dumps({"words": []}), encoding="utf-8")
    (job_dir / "signals_normalized.json").write_text(json.dumps({"signals": []}), encoding="utf-8")
    (job_dir / "audio.m4a").write_bytes(b"\x00" * 100)  # <= 1000 bytes

    assert determine_resume_state("job_1", base_jobs_dir=jobs_dir, output_shorts_dir=shorts_dir) == JobStatus.QUEUED

    with pytest.raises(InvalidStateTransitionError):
        validate_transition(JobStatus.FAILED, JobStatus.COMPLETED, is_resume=True)
    with pytest.raises(InvalidStateTransitionError):
        validate_transition(JobStatus.COMPLETED, JobStatus.RENDERING, is_resume=True)


def test_storage_jobs_dir_inside_output_dir_and_register_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "autoclip"
    data_dir = out_dir / "data"
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(data_dir))

    temp_audio = data_dir / "jobs" / "job_x" / "audio.m4a"
    assert _is_final_render_path(temp_audio, "temp_audio") is False

    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        from src.core.models import Job

        session.add(Job(id="job_x", source_url="https://example.com/v"))
        session.commit()
        item = register_storage_item(session, "job_x", temp_audio, "temp_audio", commit=False)
        assert item.job_id == "job_x"


def test_mask_secrets_google_key_urls_and_extended_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "google_env_secret_987654")
    raw = (
        "env=google_env_secret_987654 "
        "url=https://user1:pass123@cdn.example.com/live "
        "rtmp=rtmps://streamuser:streampass@ingest.example.com/app "
        "Authorization: Token tok_abcd12345678 "
        "Proxy-Authorization: Digest username=\"u\", realm=\"r\", response=\"xyz\" "
        'headers={"Authorization": "Api-Key secret_api_key_value", "Cookie": "sid=supersecret; theme=dark"} '
        "Set-Cookie: autoclip_session=raw_session_secret; HttpOnly"
    )
    masked = mask_secrets(raw)
    for leaked in (
        "google_env_secret_987654",
        "user1:pass123",
        "streamuser:streampass",
        "tok_abcd12345678",
        "response=\"xyz\"",
        "secret_api_key_value",
        "sid=supersecret",
        "raw_session_secret",
    ):
        assert leaked not in masked


def test_score_ffmpeg_candidate_resolves_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.core.config import _score_ffmpeg_candidate

    yt_dir = tmp_path / "Microsoft" / "WinGet" / "Packages" / "yt-dlp.FFmpeg_123"
    yt_dir.mkdir(parents=True)
    real_exe = yt_dir / "ffmpeg.exe"
    real_exe.write_bytes(b"stub")

    link_dir = tmp_path / "links"
    link_dir.mkdir()
    link_exe = link_dir / "ffmpeg.exe"
    try:
        link_exe.symlink_to(real_exe)
    except OSError:
        link_exe.write_bytes(b"stub")
        orig_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: real_exe if self == link_exe else orig_resolve(self, strict=strict),
        )

    assert _score_ffmpeg_candidate(link_exe)[0] == 2


def test_models_finite_ass_color_and_bounds_validation() -> None:
    from src.core.models import (
        ClipRenderOverride,
        FaceReference,
        SubtitlePreset,
        TranscriptionWord,
    )

    with pytest.raises(ValidationError):
        TranscriptionWord(word="bad", start=-0.1, end=1.0)
    with pytest.raises(ValidationError):
        TranscriptionWord(word="bad", start=float("nan"), end=1.0)
    with pytest.raises(ValidationError):
        TranscriptionWord(word="bad", start=0.0, end=float("inf"))
    with pytest.raises(ValidationError):
        TranscriptionWord(word="bad", start=0.0, end=1.0, probability=float("nan"))

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="c1", start_time=0.0, end_time=10.0, virality_score=float("nan"))
    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="c2", start_time=0.0, end_time=10.0, cold_open_start=0.0, cold_open_end=float("inf"))

    sub = SubtitlePreset(outline_width=4.5, shadow_depth=2.5, back_color="&H80000000&")
    assert sub.outline_width == 4.5
    assert sub.shadow_depth == 2.5

    with pytest.raises(ValidationError):
        SubtitlePreset(primary_color="#FFFFFF")
    with pytest.raises(ValidationError):
        SubtitlePreset(font_size=5)
    with pytest.raises(ValidationError):
        SubtitlePreset(outline_width=13.0)
    with pytest.raises(ValidationError):
        SubtitlePreset(alignment=10)
    with pytest.raises(ValidationError):
        SubtitlePreset(words_per_line=0)

    with pytest.raises(ValidationError):
        FaceReference(embedding=[0.1, float("nan")])

    with pytest.raises(ValidationError):
        ClipRenderOverride(subtitle_back_color="invalid")
    with pytest.raises(ValidationError):
        ClipRenderOverride(subtitle_margin_v=2000)
    with pytest.raises(ValidationError):
        ClipRenderOverride(reference_embeddings=[[0.2, float("inf")]])

    with pytest.raises(ValidationError):
        CreatorPreset(creator_id="p", name="P", min_virality_score=float("nan"))
    with pytest.raises(ValidationError):
        CreatorPreset(creator_id="p", name="P", duration_target=(10.0, float("inf")))
    with pytest.raises(ValidationError):
        CreatorPreset(creator_id="p", name="P", cold_open_duration_seconds=-1.0)
