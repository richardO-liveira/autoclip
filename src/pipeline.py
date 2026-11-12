"""Autonomous End-to-End Media Pipeline for AutoClip."""

import json
from pathlib import Path
from typing import List, Optional
import uuid

from sqlmodel import Session, select

from src.analyzers.signal_fusion import analyze_and_fuse_signals
from src.core.fsm import JobStateMachine
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    CreatorPreset,
    Job,
    JobStatus,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.presets import load_preset
from src.core.storage import (
    mark_job_artifacts_deletable,
    prune_fifo,
    register_storage_item,
)
from src.ingestors.ytdlp_ingestor import YtDlpIngestor
from src.llm_engine.gemini_client import GeminiScoringClient
from src.transcription.whisper_engine import WhisperTranscriptionEngine
from src.video_engine.renderer import VideoRenderEngine


class AutoClipPipeline:
    """Headless autonomous orchestrator running jobs through all pipeline stages."""

    def __init__(
        self,
        job: Job,
        session: Session,
        base_jobs_dir: Path = Path("/home/antigravity/storage/jobs"),
        output_shorts_dir: Path = Path("/home/antigravity/output/shorts"),
        gemini_api_key: Optional[str] = None,
        whisper_model: str = "base.en",
    ):
        self.job = job
        self.session = session
        self.base_jobs_dir = base_jobs_dir
        self.output_shorts_dir = output_shorts_dir
        self.output_shorts_dir.mkdir(parents=True, exist_ok=True)
        self.gemini_api_key = gemini_api_key
        self.whisper_model = whisper_model

        self.fsm = JobStateMachine(job=self.job, session=self.session, base_jobs_dir=self.base_jobs_dir)
        self.job_dir = self.fsm.job_dir
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.preset: CreatorPreset = load_preset(job.creator_preset_id or "default")

    def _safe_transition(self, target_state: JobStatus) -> None:
        """Safely transition to target_state with resume support if needed."""
        if self.job.status == target_state:
            return
        try:
            self.fsm.transition_to(target_state, is_resume=False)
        except Exception:
            self.fsm.transition_to(target_state, is_resume=True)

    def run(self, max_clips: int = 3) -> List[Path]:
        """Execute all stages sequentially with atomic checkpointing."""
        rendered_shorts: List[Path] = []

        # Trigger garbage collection prune before processing new job
        try:
            prune_fifo(self.session)
        except Exception:
            pass

        try:
            # 1. DOWNLOADING_AUDIO
            audio_path = self._stage_download_audio()

            # 2. ANALYZING_SIGNALS
            signals_data = self._stage_analyze_signals(audio_path)

            # 3. TRANSCRIBING
            transcription_data = self._stage_transcribe_audio(audio_path)

            # 4. LLM_SCORING
            candidates = self._stage_llm_scoring(transcription_data, signals_data, max_clips=max_clips)

            # 5. DOWNLOADING_SEGMENTS & 6. RENDERING
            rendered_shorts = self._stage_download_and_render(candidates, transcription_data)

            # 7. COMPLETED
            self._safe_transition(JobStatus.COMPLETED)
            self.fsm.save_checkpoint({"rendered_count": len(rendered_shorts)})

            # Mark transient artifacts as deletable upon successful completion
            mark_job_artifacts_deletable(self.session, self.job.id)

            return rendered_shorts

        except Exception as e:
            self.fsm.fail(f"Pipeline error at status {self.job.status.value}: {str(e)}")
            raise

    def _stage_download_audio(self) -> Path:
        target_audio = self.job_dir / "audio.m4a"

        # Check existing checkpoint artifact
        if target_audio.is_file() and target_audio.stat().st_size > 1000:
            self._safe_transition(JobStatus.DOWNLOADING_AUDIO)
            return target_audio

        self._safe_transition(JobStatus.DOWNLOADING_AUDIO)

        # Ingest audio via yt-dlp
        ingestor = YtDlpIngestor()
        metadata = ingestor.download_audio(self.job.source_url, target_audio)

        self.job.audio_path = str(target_audio)
        self.job.duration_seconds = metadata.duration_seconds
        self.session.add(self.job)
        self.session.commit()

        register_storage_item(
            self.session,
            self.job.id,
            target_audio,
            "temp_audio",
            can_delete=False,
        )
        self.fsm.save_checkpoint({
            "audio_path": str(target_audio),
            "duration_seconds": metadata.duration_seconds,
        })
        return target_audio

    def _stage_analyze_signals(self, audio_path: Path) -> SignalsData:
        target_signals = self.job_dir / "signals_normalized.json"

        if target_signals.is_file() and target_signals.stat().st_size > 10:
            content = target_signals.read_text(encoding="utf-8")
            self._safe_transition(JobStatus.ANALYZING_SIGNALS)
            return SignalsData.model_validate_json(content)

        self._safe_transition(JobStatus.ANALYZING_SIGNALS)

        from src.ingestors.heatmap_extractor import extract_youtube_heatmap

        heat_points = None
        if "youtube.com" in self.job.source_url or "youtu.be" in self.job.source_url:
            try:
                heat_points = extract_youtube_heatmap(self.job.source_url)
            except Exception:
                heat_points = None

        signals_data = analyze_and_fuse_signals(
            audio_path=audio_path,
            heatmap_data=heat_points,
            video_id=self.job.id,
            duration=self.job.duration_seconds,
        )

        target_signals.write_text(signals_data.model_dump_json(indent=2), encoding="utf-8")
        self.job.signals_path = str(target_signals)
        self.session.add(self.job)
        self.session.commit()

        register_storage_item(
            self.session,
            self.job.id,
            target_signals,
            "signals_json",
            can_delete=False,
        )
        self.fsm.save_checkpoint({"signals_path": str(target_signals)})
        return signals_data

    def _stage_transcribe_audio(self, audio_path: Path) -> TranscriptionData:
        target_trans = self.job_dir / "transcription_words.json"

        if target_trans.is_file() and target_trans.stat().st_size > 10:
            content = target_trans.read_text(encoding="utf-8")
            self._safe_transition(JobStatus.TRANSCRIBING)
            return TranscriptionData.model_validate_json(content)

        self._safe_transition(JobStatus.TRANSCRIBING)

        engine = WhisperTranscriptionEngine(
            model_size=self.whisper_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
        )
        trans_data = engine.transcribe(audio_path)

        target_trans.write_text(trans_data.model_dump_json(indent=2), encoding="utf-8")
        self.job.transcription_path = str(target_trans)
        self.session.add(self.job)
        self.session.commit()

        register_storage_item(
            self.session,
            self.job.id,
            target_trans,
            "transcription_json",
            can_delete=False,
        )
        self.fsm.save_checkpoint({"transcription_path": str(target_trans)})
        return trans_data

    def _stage_llm_scoring(
        self,
        transcription: TranscriptionData,
        signals: SignalsData,
        max_clips: int = 3,
    ) -> List[ClipCandidate]:
        target_candidates_file = self.job_dir / "llm_candidates.json"

        if target_candidates_file.is_file() and target_candidates_file.stat().st_size > 10:
            content = target_candidates_file.read_text(encoding="utf-8")
            raw_list = json.loads(content)
            candidates = [ClipCandidate(**c) for c in raw_list]
            self._safe_transition(JobStatus.LLM_SCORING)
            return candidates

        self._safe_transition(JobStatus.LLM_SCORING)

        client = GeminiScoringClient(api_key=self.gemini_api_key)
        candidates = client.analyze_stream(
            words=transcription.words,
            signals=signals.signals,
            preset=self.preset,
            max_clips=max_clips,
        )

        # Fallback if LLM found 0 candidates: generate top hype peak window from audio signals
        if not candidates:
            # Pick highest hype point
            sorted_signals = sorted(signals.signals, key=lambda s: s.composite_hype_score, reverse=True)
            peak_time = sorted_signals[0].timestamp if sorted_signals else 10.0
            total_dur = self.job.duration_seconds or signals.duration_seconds or 25.0
            start_t = max(0.0, peak_time - 7.5)
            end_t = min(total_dur, peak_time + 7.5)
            candidates = [
                ClipCandidate(
                    clip_id="peak_01",
                    start_time=start_t,
                    end_time=end_t,
                    virality_score=85.0,
                    hook_strength=80.0,
                    suggested_title_overlay=f"{self.preset.name} CRAZY MOMENT!",
                    caption_text=f"Momento inacreditável do {self.preset.name}!",
                    hashtags=["#Shorts", "#Viral", "#Clip"],
                    reasoning="Selecionado pelo pico máximo de energia sonora e Hype Score.",
                )
            ]

        # Save candidates
        data_to_save = [c.model_dump() for c in candidates]
        target_candidates_file.write_text(json.dumps(data_to_save, indent=2), encoding="utf-8")
        self.fsm.save_checkpoint({"candidate_count": len(candidates)})
        return candidates

    def _stage_download_and_render(
        self,
        candidates: List[ClipCandidate],
        transcription: TranscriptionData,
    ) -> List[Path]:
        if self.job.status != JobStatus.DOWNLOADING_SEGMENTS and self.job.status != JobStatus.RENDERING:
            self._safe_transition(JobStatus.DOWNLOADING_SEGMENTS)

        segments_dir = self.job_dir / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)
        rendered_shorts: List[Path] = []

        renderer = VideoRenderEngine(threads=2)
        ingestor = YtDlpIngestor()

        for idx, candidate in enumerate(candidates):
            raw_seg_path = segments_dir / f"{candidate.clip_id}_raw.mp4"

            # Download surgical segment with 2-second safety margin
            margin_start = max(0.0, candidate.start_time - 2.0)
            margin_end = candidate.end_time + 2.0

            if not raw_seg_path.is_file() or raw_seg_path.stat().st_size == 0:
                ingestor.download_video_segment(
                    url=self.job.source_url,
                    start_time=margin_start,
                    end_time=margin_end,
                    output_path=raw_seg_path,
                )

            register_storage_item(
                self.session,
                self.job.id,
                raw_seg_path,
                "raw_segment",
                can_delete=False,
            )

        if self.job.status != JobStatus.RENDERING:
            self._safe_transition(JobStatus.RENDERING)

        for candidate in candidates:
            unique_clip_id = (
                candidate.clip_id
                if candidate.clip_id.startswith(f"{self.job.id}_")
                else f"{self.job.id}_{candidate.clip_id}"
            )
            raw_seg_path = segments_dir / f"{candidate.clip_id}_raw.mp4"
            rendered_path = self.output_shorts_dir / f"{unique_clip_id}.mp4"

            # Calculate relative offset within downloaded segment
            margin_start = max(0.0, candidate.start_time - 2.0)
            rel_candidate = ClipCandidate(
                clip_id=unique_clip_id,
                start_time=candidate.start_time - margin_start,
                end_time=candidate.end_time - margin_start,
                cold_open_start=candidate.cold_open_start,
                cold_open_end=candidate.cold_open_end,
                virality_score=candidate.virality_score,
                hook_strength=candidate.hook_strength,
                suggested_title_overlay=candidate.suggested_title_overlay,
                caption_text=candidate.caption_text,
                hashtags=candidate.hashtags,
                reasoning=candidate.reasoning,
            )

            rel_words = [
                TranscriptionWord(
                    word=w.word,
                    start=max(0.0, w.start - margin_start),
                    end=max(0.0, w.end - margin_start),
                    probability=w.probability,
                )
                for w in transcription.words
                if w.end >= margin_start and w.start <= (candidate.end_time + 2.0)
            ]

            res = renderer.render_clip(
                source_video_path=raw_seg_path,
                clip=rel_candidate,
                words=rel_words,
                preset=self.preset,
                output_path=rendered_path,
                temp_dir=self.job_dir / "temp",
            )

            if res.is_valid:
                rendered_shorts.append(rendered_path)

                # Persist Clip in database
                clip_record = Clip(
                    id=unique_clip_id,
                    job_id=self.job.id,
                    start_time=candidate.start_time,
                    end_time=candidate.end_time,
                    virality_score=candidate.virality_score,
                    hook_strength=candidate.hook_strength,
                    title_overlay=candidate.suggested_title_overlay,
                    caption_text=candidate.caption_text,
                    hashtags=json.dumps(candidate.hashtags),
                    raw_segment_path=str(raw_seg_path),
                    rendered_path=str(rendered_path),
                    status=ClipStatus.RENDERED,
                    file_size_bytes=res.file_size_bytes,
                )
                self.session.add(clip_record)

                register_storage_item(
                    self.session,
                    self.job.id,
                    rendered_path,
                    "final_render",
                    can_delete=False,
                )

        self.session.commit()
        return rendered_shorts
