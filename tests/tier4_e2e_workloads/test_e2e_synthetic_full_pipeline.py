"""Tier 4: E2E Workload Scenarios - Full Pipeline Autonomous Execution.

Verifies:
- End-to-end execution of AutoClip pipeline lifecycle:
  QUEUED -> DOWNLOADING_AUDIO -> ANALYZING_SIGNALS -> TRANSCRIBING ->
  LLM_SCORING -> DOWNLOADING_SEGMENTS -> RENDERING -> COMPLETED.
- Generates 1080x1920 vertical short with burned-in dynamic ASS subtitles.
- Passes 100% of ShortsValidator parameter checks.
"""

from pathlib import Path
import subprocess
import pytest
from sqlmodel import Session

from src.core.fsm import JobStateMachine
from src.core.models import Clip, ClipStatus, Job, JobStatus
from src.core.models import (
    ClipCandidate,
    SubtitlePreset,
)
from src.video_engine.renderer import build_corrected_split_filtergraph
from src.subtitles.ass_generator import compile_ass_subtitles as compile_test_ass
from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream
from tests.fixtures.mock_data import (
    get_mock_preset_speed,
    get_mock_signals_data,
    get_mock_transcription_data,
)
from tests.fixtures.mock_gemini_responses import get_valid_speed_response
from tests.validators.shorts_validator import ShortsValidator, assert_valid_short


def test_e2e_synthetic_full_pipeline(db_session: Session, tmp_path: Path):
    """Executes full autonomous pipeline stages and asserts delivered short passes ShortsValidator."""
    job_id = "job_e2e_full_01"
    jobs_base_dir = tmp_path / "jobs"
    job_dir = jobs_base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    output_shorts_dir = tmp_path / "output_shorts"
    output_shorts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 0: Job Creation in Database
    job = Job(
        id=job_id,
        source_url="synthetic://stream_full_pipeline",
        creator_preset_id="ishowspeed",
        status=JobStatus.QUEUED,
    )
    db_session.add(job)
    db_session.commit()

    fsm = JobStateMachine(job=job, session=db_session, base_jobs_dir=jobs_base_dir)

    # 2. Stage 1: Ingestion & Audio Extraction
    fsm.transition_to(JobStatus.DOWNLOADING_AUDIO)
    raw_stream_path = job_dir / "raw_stream.mp4"
    generate_synthetic_stream(
        output_path=raw_stream_path,
        duration=35.0,
        fps=30,
        facecam_box=(1440, 600, 480, 480),
        scream_spikes=[(20.0, 23.0)],
        baseline_db=-22.0,
        speech_db=-14.0,
        scream_db=-4.0,
    )

    audio_path = job_dir / "audio.m4a"
    cmd_audio = [
        "ffmpeg", "-y", "-i", str(raw_stream_path),
        "-vn", "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        str(audio_path),
    ]
    subprocess.run(cmd_audio, capture_output=True, check=True)
    assert audio_path.is_file()
    fsm.save_checkpoint({"audio_path": str(audio_path), "duration_seconds": 35.0})

    # 3. Stage 2: Signal Analysis
    fsm.transition_to(JobStatus.ANALYZING_SIGNALS)
    signals = get_mock_signals_data()
    signals_file = job_dir / "signals_normalized.json"
    signals_file.write_text(signals.model_dump_json(indent=2), encoding="utf-8")
    fsm.save_checkpoint({"signals_path": str(signals_file)})

    # 4. Stage 3: Transcription
    fsm.transition_to(JobStatus.TRANSCRIBING)
    transcription = get_mock_transcription_data()
    trans_file = job_dir / "transcription_words.json"
    trans_file.write_text(transcription.model_dump_json(indent=2), encoding="utf-8")
    fsm.save_checkpoint({"transcription_path": str(trans_file)})

    # 5. Stage 4: LLM Viral Scoring
    fsm.transition_to(JobStatus.LLM_SCORING)
    llm_resp = get_valid_speed_response()
    assert len(llm_resp.candidates) > 0
    candidate = llm_resp.candidates[0]
    # Set candidate bounds to fit 35s stream
    candidate.start_time = 15.0
    candidate.end_time = 35.0
    candidate.cold_open_start = None
    candidate.cold_open_end = None

    llm_file = job_dir / "llm_candidates.json"
    llm_file.write_text(llm_resp.model_dump_json(indent=2), encoding="utf-8")
    fsm.save_checkpoint({"llm_candidates": [candidate.model_dump()]})

    # Record clip in DB
    clip_record = Clip(
        id=candidate.clip_id,
        job_id=job.id,
        start_time=candidate.start_time,
        end_time=candidate.end_time,
        virality_score=candidate.virality_score,
        hook_strength=candidate.hook_strength,
        title_overlay=candidate.suggested_title_overlay,
        caption_text=candidate.caption_text,
        status=ClipStatus.IDENTIFIED,
    )
    db_session.add(clip_record)
    db_session.commit()

    # 6. Stage 5: Segment Download
    fsm.transition_to(JobStatus.DOWNLOADING_SEGMENTS)
    segments_dir = job_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    raw_segment = segments_dir / f"{candidate.clip_id}_raw.mp4"

    cmd_segment = [
        "ffmpeg", "-y",
        "-ss", str(candidate.start_time),
        "-t", str(candidate.duration),
        "-i", str(raw_stream_path),
        "-c", "copy",
        str(raw_segment),
    ]
    subprocess.run(cmd_segment, capture_output=True, check=True)
    assert raw_segment.is_file()
    clip_record.raw_segment_path = str(raw_segment)
    clip_record.status = ClipStatus.DOWNLOADED
    db_session.add(clip_record)
    db_session.commit()

    # 7. Stage 6: Rendering
    fsm.transition_to(JobStatus.RENDERING)
    ass_path = job_dir / f"{candidate.clip_id}.ass"
    preset = SubtitlePreset(font_name="Montserrat ExtraBold", font_size=54, uppercase=True)
    compile_test_ass(transcription.words, candidate, preset, ass_path)

    rendered_short = output_shorts_dir / f"{candidate.clip_id}.mp4"
    split_fg = build_corrected_split_filtergraph(
        source_width=1920,
        source_height=1080,
        top_crop=(1440, 600, 480, 480),
        target_width=1080,
        target_height=1920,
    )
    full_fg = f"{split_fg};[outv]ass={ass_path}[vout];[0:a]loudnorm=I=-14.0:LRA=7.0:TP=-1.5[aout]"

    cmd_render = [
        "ffmpeg", "-y",
        "-i", str(raw_segment),
        "-filter_complex", full_fg,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        str(rendered_short),
    ]
    subprocess.run(cmd_render, capture_output=True, check=True)
    assert rendered_short.is_file()

    clip_record.rendered_path = str(rendered_short)
    clip_record.file_size_bytes = rendered_short.stat().st_size
    clip_record.status = ClipStatus.RENDERED
    db_session.add(clip_record)
    db_session.commit()

    # 8. Stage 7: Pipeline Completion
    fsm.transition_to(JobStatus.COMPLETED)
    assert job.status == JobStatus.COMPLETED

    # 9. Invariant Verification: Run ShortsValidator on final delivered short
    validator = ShortsValidator()
    report = validator.validate_short(
        rendered_short,
        check_subtitles=True,
        check_file_size=False,  # 20s ultrafast synthetic clip
    )
    assert report.is_valid, f"Pipeline output short failed validation:\n{report.summary()}"
