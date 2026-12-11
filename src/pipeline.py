"""Autonomous End-to-End Media Pipeline for AutoClip."""

import bisect
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import inspect as sa_inspect
from sqlmodel import Session

from src.analyzers.scene_detector import detect_boundary_scene_cuts, snap_candidate_to_scene_cuts
from src.analyzers.signal_fusion import analyze_and_fuse_signals
from src.core.config import PipelineSettings, default_cpu_threads, discover_ffmpeg, get_paths
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    atomic_replace_with_retry,
    atomic_write_json,
    sanitize_and_dedupe_clip_ids,
)
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    ContentType,
    CreatorPreset,
    Job,
    JobStatus,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.presets import load_preset
from src.core.security import mask_secrets, sanitized_subprocess_env
from src.core.storage import (
    cleanup_job_transient_files,
    mark_job_artifacts_deletable,
    prune_fifo,
    register_storage_item,
)
from src.ingestors.ytdlp_ingestor import (
    IngestionError,
    YtDlpIngestor,
    estimate_leading_drift,
    probe_segment_start_time,
    resolve_local_file_path,
    verify_extracted_audio,
)
from src.llm_engine.gemini_client import DEFAULT_GEMINI_MODEL, GeminiScoringClient
from src.transcription.whisper_engine import WhisperTranscriptionEngine
from src.video_engine.renderer import VideoRenderEngine, _probe_media_stream_and_duration

logger = logging.getLogger(__name__)
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _is_valid_cached_segment(
    seg_path: Path,
    expected_duration: float,
    min_duration: Optional[float] = None,
    ffmpeg_path: Optional[str] = None,
) -> bool:
    """Validate that a cached raw segment has a readable video stream and coherent duration."""
    try:
        if not seg_path.is_file() or seg_path.stat().st_size <= 0:
            return False
    except OSError:
        return False

    _, ffprobe_bin = discover_ffmpeg(ffmpeg_path)
    probe_bin = ffprobe_bin or "ffprobe"
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,duration:stream_disposition=attached_pic",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(seg_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return False
        data = json.loads(res.stdout)
        if not isinstance(data, dict):
            return False
        streams = data.get("streams") or []
        if not isinstance(streams, list):
            return False

        video_stream: Optional[Dict[str, Any]] = None
        for s in streams:
            if not isinstance(s, dict) or s.get("codec_type") != "video":
                continue
            disp = s.get("disposition")
            if isinstance(disp, dict):
                try:
                    if int(disp.get("attached_pic") or 0) == 1:
                        continue
                except (TypeError, ValueError):
                    pass
            try:
                w = int(s.get("width") or 0)
                h = int(s.get("height") or 0)
            except (TypeError, ValueError):
                continue
            if w > 0 and h > 0:
                video_stream = s
                break

        if video_stream is None:
            return False

        raw_dur = (data.get("format") or {}).get("duration")
        if raw_dur is None or raw_dur == "N/A":
            raw_dur = video_stream.get("duration")
        try:
            dur = float(raw_dur) if raw_dur is not None and raw_dur != "N/A" else 0.0
        except (TypeError, ValueError):
            dur = 0.0
        if not math.isfinite(dur) or dur <= 0.0:
            return False

        required_min = max(
            0.5,
            float(min_duration) if min_duration is not None else float(expected_duration) * 0.65,
        )
        return dur >= required_min
    except Exception:
        return False


@dataclass
class ProgressEvent:
    """Structured pipeline progress event emitted to CLI/GUI observers."""

    stage: str
    stage_progress: float
    overall_progress: float
    message: str
    level: str = "info"
    detail: Optional[Dict[str, Any]] = field(default=None)


STAGE_WEIGHTS: Dict[JobStatus, tuple[float, float]] = {
    JobStatus.QUEUED: (0.00, 0.00),
    JobStatus.DOWNLOADING_AUDIO: (0.00, 0.15),
    JobStatus.ANALYZING_SIGNALS: (0.15, 0.25),
    JobStatus.TRANSCRIBING: (0.25, 0.55),
    JobStatus.LLM_SCORING: (0.55, 0.70),
    JobStatus.DOWNLOADING_SEGMENTS: (0.70, 0.85),
    JobStatus.RENDERING: (0.85, 0.99),
    JobStatus.COMPLETED: (1.00, 1.00),
    JobStatus.FAILED: (0.00, 0.00),
}

_STAGE_ORDER: Dict[JobStatus, int] = {
    JobStatus.QUEUED: 0,
    JobStatus.DOWNLOADING_AUDIO: 1,
    JobStatus.ANALYZING_SIGNALS: 2,
    JobStatus.TRANSCRIBING: 3,
    JobStatus.LLM_SCORING: 4,
    JobStatus.DOWNLOADING_SEGMENTS: 5,
    JobStatus.RENDERING: 6,
    JobStatus.COMPLETED: 7,
}


class AutoClipPipeline:
    """Headless autonomous orchestrator running jobs through all pipeline stages."""

    def __init__(
        self,
        job: Job,
        session: Session,
        base_jobs_dir: Optional[Path] = None,
        output_shorts_dir: Optional[Path] = None,
        gemini_api_key: Optional[str] = None,
        whisper_model: Optional[str] = None,
        settings: Optional[PipelineSettings] = None,
        progress_cb: Optional[Callable[[ProgressEvent], None]] = None,
    ):
        paths = get_paths()
        self.job = job
        self.session = session
        self.base_jobs_dir = Path(base_jobs_dir) if base_jobs_dir is not None else paths.jobs_dir
        self.output_shorts_dir = (
            Path(output_shorts_dir) if output_shorts_dir is not None else paths.output_dir
        )
        self.output_shorts_dir.mkdir(parents=True, exist_ok=True)
        self.gemini_api_key = gemini_api_key
        resolved_settings = settings if settings is not None else PipelineSettings()
        self.settings = resolved_settings
        self.whisper_model = whisper_model or resolved_settings.whisper_model
        self.whisper_language = resolved_settings.whisper_language
        self.whisper_device = resolved_settings.whisper_device
        self.whisper_compute_type = resolved_settings.whisper_compute_type
        self.whisper_cpu_threads = resolved_settings.whisper_cpu_threads
        self.whisper_beam_size = resolved_settings.whisper_beam_size
        self.gemini_model = resolved_settings.gemini_model
        self.gemini_fallback_models = tuple(
            getattr(resolved_settings, "gemini_fallback_models", ("gemini-3.8-flash", "gemini-2.5-flash"))
        )
        self._last_signals_data: Optional[SignalsData] = None
        self._audio_download_deferred: bool = False
        self.output_language = resolved_settings.output_language
        self.ffmpeg_path = resolved_settings.ffmpeg_path
        self.render_threads = resolved_settings.render_threads
        self.render_encoder = resolved_settings.render_encoder
        self.enable_parallel_render = resolved_settings.enable_parallel_render
        self.enable_face_tracking = resolved_settings.enable_face_tracking
        self.enable_scene_cut_snap = resolved_settings.enable_scene_cut_snap
        self.precise_segment_cuts = resolved_settings.precise_segment_cuts
        self.disk_watermark = resolved_settings.disk_watermark
        self.progress_cb = progress_cb

        self.fsm = JobStateMachine(job=self.job, session=self.session, base_jobs_dir=self.base_jobs_dir)
        self.job_dir = self.fsm.job_dir
        self.job_dir.mkdir(parents=True, exist_ok=True)
        requested_preset_id = job.creator_preset_id or "default"
        self.preset: CreatorPreset = load_preset(requested_preset_id)
        if requested_preset_id != "default" and self.preset.creator_id != requested_preset_id:
            self._emit(
                JobStatus.QUEUED,
                0.0,
                f"Preset '{requested_preset_id}' não encontrado; usando fallback '{self.preset.creator_id}'.",
                level="warning",
            )

    def _mask(self, text: str) -> str:
        extra = [self.gemini_api_key] if self.gemini_api_key else None
        return mask_secrets(text, extra_secrets=extra)

    def _emit(
        self,
        stage: JobStatus,
        stage_progress: float,
        message: str,
        level: str = "info",
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.progress_cb:
            return
        start_w, end_w = STAGE_WEIGHTS.get(stage, (0.0, 0.0))
        clamped = max(0.0, min(1.0, float(stage_progress)))
        overall = round(start_w + (end_w - start_w) * clamped, 4)
        event = ProgressEvent(
            stage=stage.value,
            stage_progress=round(clamped, 4),
            overall_progress=overall,
            message=self._mask(message),
            level=level,
            detail=detail,
        )
        try:
            self.progress_cb(event)
        except Exception:
            pass

    def _safe_transition(
        self,
        target_state: JobStatus,
        is_resume: bool = False,
        allow_already_past: bool = False,
    ) -> None:
        """Safely transition to target_state with explicit resume support."""
        current = self.job.status
        if current == target_state:
            return
        if is_resume:
            self.fsm.transition_to(target_state, is_resume=True)
            return
        if allow_already_past:
            if current == JobStatus.COMPLETED:
                return
            if not current.is_terminal():
                cur_ord = _STAGE_ORDER.get(current, -1)
                tgt_ord = _STAGE_ORDER.get(target_state, -1)
                if cur_ord > tgt_ord >= 0:
                    return
        try:
            self.fsm.transition_to(target_state, is_resume=False)
        except InvalidStateTransitionError:
            if current.is_terminal() or target_state == JobStatus.COMPLETED:
                raise
            cur_ord = _STAGE_ORDER.get(current, -1)
            tgt_ord = _STAGE_ORDER.get(target_state, -1)
            if tgt_ord > cur_ord >= 0:
                self.fsm.transition_to(target_state, is_resume=True)
                return
            raise

    def _transition_for_stage_work(self, target_state: JobStatus) -> None:
        """Transition into an active stage, allowing safe backward regeneration on missing cache."""
        current = self.job.status
        cur_ord = _STAGE_ORDER.get(current, -1)
        tgt_ord = _STAGE_ORDER.get(target_state, -1)
        needs_backward_resume = not current.is_terminal() and cur_ord > tgt_ord >= 0
        if needs_backward_resume:
            self._emit(
                target_state,
                0.0,
                f"Pré-requisito ausente para {current.value}; regenerando etapa {target_state.value}.",
                level="warning",
            )
        self._safe_transition(target_state, is_resume=needs_backward_resume)

    def run(self, max_clips: int = 3) -> List[Path]:
        """Execute all stages sequentially with atomic checkpointing."""
        rendered_shorts: List[Path] = []

        # Trigger garbage collection prune before processing new job
        try:
            pruned = prune_fifo(
                self.session,
                base_path=self.base_jobs_dir.parent,
                threshold=self.disk_watermark,
                exclude_job_id=self.job.id,
            )
            if pruned:
                self._emit(JobStatus.QUEUED, 0.0, f"Limpeza automática liberou {pruned} artefato(s) antigos.")
        except Exception as prune_exc:
            try:
                self.session.rollback()
            except Exception:
                pass
            logger.warning("FIFO disk prune failed before job %s: %s", self.job.id, prune_exc)

        try:
            if self.job.status == JobStatus.FAILED:
                self._safe_transition(JobStatus.QUEUED, is_resume=True)

            # 1. DOWNLOADING_AUDIO (skip upfront if signals + transcription caches already exist without audio.m4a)
            cached_audio = self.job_dir / "audio.m4a"
            signals_cached = (self.job_dir / "signals_normalized.json").is_file() and (
                self.job_dir / "signals_normalized.json"
            ).stat().st_size > 10
            trans_cached = (self.job_dir / "transcription_words.json").is_file() and (
                self.job_dir / "transcription_words.json"
            ).stat().st_size > 10
            self._audio_download_deferred = not cached_audio.is_file() and signals_cached and trans_cached
            if self._audio_download_deferred:
                audio_path = cached_audio
            else:
                audio_path = self._stage_download_audio()

            # 2. ANALYZING_SIGNALS
            signals_data = self._stage_analyze_signals(audio_path)

            # 3. TRANSCRIBING
            transcription_data = self._stage_transcribe_audio(audio_path)
            self._audio_download_deferred = False

            # 4. LLM_SCORING
            candidates = self._stage_llm_scoring(transcription_data, signals_data, max_clips=max_clips)

            # 5. DOWNLOADING_SEGMENTS & 6. RENDERING
            requested_count = len(candidates)
            rendered_shorts = self._stage_download_and_render(candidates, transcription_data)

            # 7. Mark transient artifacts as deletable, checkpoint, then transition to COMPLETED
            rendered_count = len(rendered_shorts)
            mark_job_artifacts_deletable(self.session, self.job.id, base_jobs_dir=self.base_jobs_dir)
            self.fsm.save_checkpoint({"rendered_count": rendered_count})
            self._safe_transition(
                JobStatus.COMPLETED,
                is_resume=not self.job.status.is_terminal(),
            )
            try:
                self.fsm.save_checkpoint({"rendered_count": rendered_count})
            except Exception as ckpt_exc:
                logger.warning(
                    "Best-effort post-COMPLETED checkpoint update failed for job %s: %s",
                    self.job.id,
                    ckpt_exc,
                )
            if 0 < rendered_count < requested_count:
                self._emit(
                    JobStatus.COMPLETED,
                    1.0,
                    f"Concluído parcialmente: {rendered_count}/{requested_count} short(s) renderizado(s).",
                    level="warning",
                    detail={"rendered_count": rendered_count, "requested_count": requested_count},
                )
            else:
                self._emit(
                    JobStatus.COMPLETED,
                    1.0,
                    f"Concluído! {rendered_count} short(s) renderizado(s).",
                    level="success",
                    detail={"rendered_count": rendered_count},
                )

            return rendered_shorts

        except Exception as e:
            stage_name = "UNKNOWN"
            job_id: Optional[str] = None
            is_terminal = False
            try:
                identity = sa_inspect(self.job).identity
                job_id = identity[0] if identity else None
            except Exception:
                job_id = None

            try:
                self.session.rollback()
            except Exception:
                pass

            if job_id is not None:
                try:
                    db_job = self.session.get(Job, job_id)
                    if db_job is not None:
                        self.job = db_job
                        self.fsm.job = db_job
                        stage_name = db_job.status.value
                        is_terminal = db_job.status.is_terminal()
                except Exception:
                    pass

            masked = self._mask(str(e))
            if job_id:
                try:
                    cleanup_job_transient_files(job_id, base_jobs_dir=self.base_jobs_dir)
                except Exception:
                    pass
            if not is_terminal:
                try:
                    self.fsm.fail(f"Pipeline error at status {stage_name}: {masked}")
                except Exception as fail_exc:
                    logger.warning("Failed to transition job %s to FAILED: %s", job_id, fail_exc)
            if stage_name != JobStatus.COMPLETED.value:
                self._emit(JobStatus.FAILED, 0.0, f"Falha em {stage_name}: {masked}", level="error")
            raise

    def _stage_download_audio(self) -> Path:
        target_audio = self.job_dir / "audio.m4a"

        # Check existing checkpoint artifact cleanly
        cached_meta = None
        if target_audio.is_file() and target_audio.stat().st_size > 1000:
            try:
                cached_meta = verify_extracted_audio(target_audio, ffmpeg_path=self.ffmpeg_path)
            except (OSError, ValueError, TypeError, IngestionError):
                target_audio.unlink(missing_ok=True)
                cached_meta = None

        if cached_meta is not None:
            dirty = False
            if not self.job.audio_path:
                self.job.audio_path = str(target_audio)
                dirty = True
            if not self.job.duration_seconds:
                self.job.duration_seconds = cached_meta.duration_seconds
                dirty = True
            if dirty:
                self.session.add(self.job)
                self.session.commit()
            self._safe_transition(JobStatus.DOWNLOADING_AUDIO, allow_already_past=True)
            self._emit(JobStatus.DOWNLOADING_AUDIO, 1.0, "Áudio já em cache, etapa pulada.")
            return target_audio

        self._transition_for_stage_work(JobStatus.DOWNLOADING_AUDIO)
        self._emit(JobStatus.DOWNLOADING_AUDIO, 0.1, "Extraindo áudio da origem...")

        # Ingest audio via yt-dlp or FFmpeg
        ingestor = YtDlpIngestor(ffmpeg_path=self.ffmpeg_path)
        metadata = ingestor.download_audio(
            self.job.source_url,
            target_audio,
            progress_cb=lambda ratio, msg: self._emit(JobStatus.DOWNLOADING_AUDIO, ratio, msg),
        )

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
        self._emit(
            JobStatus.DOWNLOADING_AUDIO,
            1.0,
            f"Áudio extraído ({metadata.duration_seconds:.1f}s).",
        )
        return target_audio

    def _stage_analyze_signals(self, audio_path: Path) -> SignalsData:
        target_signals = self.job_dir / "signals_normalized.json"

        cached_signals: Optional[SignalsData] = None
        if target_signals.is_file() and target_signals.stat().st_size > 10:
            try:
                content = target_signals.read_text(encoding="utf-8")
                cached_signals = SignalsData.model_validate_json(content)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Corrupted signals cache %s (%s); regenerating.", target_signals, exc)
                target_signals.unlink(missing_ok=True)
                cached_signals = None

        if cached_signals is not None:
            if not self.job.signals_path:
                self.job.signals_path = str(target_signals)
                self.session.add(self.job)
                self.session.commit()
            self._safe_transition(JobStatus.ANALYZING_SIGNALS, allow_already_past=True)
            self._last_signals_data = cached_signals
            self._emit(JobStatus.ANALYZING_SIGNALS, 1.0, "Sinais acústicos carregados do cache.")
            return cached_signals

        if self._audio_download_deferred and not audio_path.is_file():
            self._audio_download_deferred = False
            audio_path = self._stage_download_audio()
        self._transition_for_stage_work(JobStatus.ANALYZING_SIGNALS)
        self._emit(JobStatus.ANALYZING_SIGNALS, 0.1, "Calculando RMS, detecção de fala (VAD) e heatmap...")

        from src.ingestors.heatmap_extractor import extract_youtube_heatmap

        heat_points = None
        source_lower = (self.job.source_url or "").lower()
        if "youtube.com" in source_lower or "youtu.be" in source_lower:
            meta_file = self.job_dir / "source_metadata.json"
            loaded_from_sidecar = False
            if meta_file.is_file():
                try:
                    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(raw_meta, dict) and isinstance(raw_meta.get("heatmap"), list):
                        heat_points = raw_meta["heatmap"]
                        loaded_from_sidecar = True
                except Exception as exc:
                    logger.debug("Ignoring unreadable source_metadata.json: %s", exc)
            if not loaded_from_sidecar:
                try:
                    heat_points = extract_youtube_heatmap(self.job.source_url)
                except Exception:
                    heat_points = None

        signals_data = analyze_and_fuse_signals(
            audio_path=audio_path,
            heatmap_data=heat_points,
            video_id=self.job.id,
            duration=self.job.duration_seconds,
            ffmpeg_path=self.ffmpeg_path,
        )

        atomic_write_json(target_signals, signals_data)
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
        self._last_signals_data = signals_data
        self._emit(
            JobStatus.ANALYZING_SIGNALS,
            1.0,
            f"Curva de Hype calculada ({len(signals_data.signals)} pontos).",
        )
        return signals_data

    def _stage_transcribe_audio(self, audio_path: Path) -> TranscriptionData:
        target_trans = self.job_dir / "transcription_words.json"

        cached_trans: Optional[TranscriptionData] = None
        if target_trans.is_file() and target_trans.stat().st_size > 10:
            try:
                content = target_trans.read_text(encoding="utf-8")
                cached_trans = TranscriptionData.model_validate_json(content)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Corrupted transcription cache %s (%s); regenerating.", target_trans, exc)
                target_trans.unlink(missing_ok=True)
                cached_trans = None

        if cached_trans is not None:
            if not self.job.transcription_path:
                self.job.transcription_path = str(target_trans)
                self.session.add(self.job)
                self.session.commit()
            self._safe_transition(JobStatus.TRANSCRIBING, allow_already_past=True)
            self._emit(JobStatus.TRANSCRIBING, 1.0, "Transcrição carregada do cache.")
            return cached_trans

        if self._audio_download_deferred and not audio_path.is_file():
            self._audio_download_deferred = False
            audio_path = self._stage_download_audio()
        self._transition_for_stage_work(JobStatus.TRANSCRIBING)
        self._emit(
            JobStatus.TRANSCRIBING,
            0.02,
            f"Carregando Faster-Whisper ({self.whisper_model}) e transcrevendo...",
        )

        engine = WhisperTranscriptionEngine(
            model_size=self.whisper_model,
            device=self.whisper_device,
            compute_type=self.whisper_compute_type,
            cpu_threads=self.whisper_cpu_threads,
            beam_size=self.whisper_beam_size,
        )
        try:
            trans_data = engine.transcribe(
                audio_path,
                language=self.whisper_language,
                on_progress=lambda ratio, msg: self._emit(JobStatus.TRANSCRIBING, ratio, msg),
            )
        finally:
            engine.unload()

        atomic_write_json(target_trans, trans_data)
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
        self._emit(
            JobStatus.TRANSCRIBING,
            1.0,
            f"Transcrição concluída ({len(trans_data.words)} palavras, idioma '{trans_data.language}').",
        )
        return trans_data

    @staticmethod
    def _intervals_overlap(s1: float, e1: float, s2: float, e2: float) -> bool:
        """Return True if two intervals overlap by IoU >= 0.35 or containment >= 0.50."""
        inter = max(0.0, min(e1, e2) - max(s1, s2))
        if inter <= 0.0:
            return False
        union = max(e1, e2) - min(s1, s2)
        if union > 0.0 and (inter / union) >= 0.35:
            return True
        min_dur = min(max(0.0, e1 - s1), max(0.0, e2 - s2))
        return min_dur > 0.0 and (inter / min_dur) >= 0.50

    @staticmethod
    def _precompute_word_boundaries(
        sorted_words: List[TranscriptionWord],
        total_dur: float,
    ) -> tuple[List[float], List[float], List[float], List[float], List[float]]:
        """Precompute sorted candidate start/end pauses and word interval prefix maxima."""
        if not sorted_words:
            return [], [], [], [], []

        start_candidates: List[float] = [max(0.0, float(sorted_words[0].start) - 0.15)]
        end_candidates: List[float] = []
        word_starts: List[float] = []
        word_ends: List[float] = []
        prefix_max_end: List[float] = []
        max_end_so_far = float("-inf")

        for idx, w in enumerate(sorted_words):
            ws = float(w.start)
            w_end = float(w.end)
            word_starts.append(ws)
            word_ends.append(w_end)
            if w_end > max_end_so_far:
                max_end_so_far = w_end
            prefix_max_end.append(max_end_so_far)

            token = (w.word or "").strip()
            has_terminal_punct = bool(re.search(r"[.?!][\"'”’)\]]*$", token))

            if idx + 1 < len(sorted_words):
                next_start = float(sorted_words[idx + 1].start)
                gap = next_start - w_end
                if gap >= 0.35:
                    pad = min(0.15, gap / 2.0)
                    end_candidates.append(min(total_dur, w_end + pad))
                    start_candidates.append(max(0.0, next_start - pad))
                elif has_terminal_punct:
                    pad = min(0.12, max(0.0, gap / 2.0))
                    end_candidates.append(min(total_dur, w_end + pad))
                    start_candidates.append(max(0.0, next_start - pad))
            else:
                end_candidates.append(min(total_dur, w_end + 0.15))

        start_candidates.sort()
        end_candidates.sort()
        return start_candidates, end_candidates, word_starts, word_ends, prefix_max_end

    @staticmethod
    def _snap_local_interval_to_words(
        start_t: float,
        end_t: float,
        total_dur: float,
        min_len: float,
        max_len: float,
        sorted_words: List[TranscriptionWord],
        search_radius: float = 4.0,
        precomputed: Optional[
            tuple[List[float], List[float], List[float], List[float], List[float]]
        ] = None,
    ) -> tuple[float, float]:
        """Snap local-mode clip boundaries to nearby speech pauses (>=0.35s) or terminal punctuation."""
        if not sorted_words:
            return start_t, end_t

        if precomputed is None:
            start_candidates, end_candidates, word_starts, word_ends, prefix_max_end = (
                AutoClipPipeline._precompute_word_boundaries(sorted_words, total_dur)
            )
        else:
            start_candidates, end_candidates, word_starts, word_ends, prefix_max_end = precomputed

        min_dur_guard = max(10.0, min(total_dur, min_len * 0.85))
        if total_dur < 10.0:
            min_dur_guard = total_dur
        snapped_start = start_t
        snapped_end = end_t

        s_lo = bisect.bisect_left(start_candidates, start_t - search_radius)
        s_hi = bisect.bisect_right(start_candidates, start_t + search_radius)
        best_s: Optional[float] = None
        best_s_dist = float("inf")
        for s in start_candidates[s_lo:s_hi]:
            if s < end_t - 1.0:
                dist = abs(s - start_t)
                if dist < best_s_dist:
                    best_s_dist = dist
                    best_s = s
        if best_s is not None and min_dur_guard <= (snapped_end - best_s) <= max_len:
            snapped_start = best_s

        e_lo = bisect.bisect_left(end_candidates, end_t - search_radius)
        e_hi = bisect.bisect_right(end_candidates, end_t + search_radius)
        best_e: Optional[float] = None
        best_e_dist = float("inf")
        for e in end_candidates[e_lo:e_hi]:
            if e > snapped_start + 1.0:
                dist = abs(e - end_t)
                if dist < best_e_dist:
                    best_e_dist = dist
                    best_e = e
        if best_e is not None and min_dur_guard <= (best_e - snapped_start) <= max_len:
            snapped_end = best_e

        # Prevent chopping mid-word when no pause/punctuation boundary was nearby
        lo_s = bisect.bisect_right(prefix_max_end, snapped_start)
        hi_s = bisect.bisect_left(word_starts, snapped_start)
        for idx in range(lo_s, hi_s):
            ws = word_starts[idx]
            we = word_ends[idx]
            if ws < snapped_start < we:
                cand_before = max(0.0, ws - 0.05)
                if (snapped_end - cand_before) <= max_len:
                    snapped_start = cand_before
                elif (snapped_end - we) >= min_dur_guard:
                    snapped_start = we

        lo_e = bisect.bisect_right(prefix_max_end, snapped_end)
        hi_e = bisect.bisect_left(word_starts, snapped_end)
        for idx in range(lo_e, hi_e):
            ws = word_starts[idx]
            we = word_ends[idx]
            if ws < snapped_end < we:
                cand_after = min(total_dur, we + 0.05)
                if (cand_after - snapped_start) <= max_len:
                    snapped_end = cand_after
                elif (ws - snapped_start) >= min_dur_guard:
                    snapped_end = ws

        return max(0.0, snapped_start), min(total_dur, snapped_end)

    def _load_source_metadata(self) -> Dict[str, Any]:
        """Load sidecar source_metadata.json (title, chapters, heatmap) if present."""
        meta_file = self.job_dir / "source_metadata.json"
        if not meta_file.is_file():
            return {}
        try:
            raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return raw_meta if isinstance(raw_meta, dict) else {}
        except Exception as exc:
            logger.debug("Ignoring unreadable source_metadata.json: %s", exc)
            return {}

    def _select_local_peak_candidates(
        self,
        signals: SignalsData,
        max_clips: int,
        words: Optional[List[TranscriptionWord]] = None,
        chapters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ClipCandidate]:
        """Select non-overlapping peak intervals deterministically using speech, chapters, and hype."""
        raw_dur = float(self.job.duration_seconds or signals.duration_seconds or 0.0)
        total_dur = raw_dur if raw_dur > 0.0 else 25.0
        min_len = max(10.0, float(self.preset.duration_target[0]))
        max_len = max(min_len, float(self.preset.duration_target[1]))
        target_len = min(total_dur, min(max_len, max(min_len, 30.0)))
        half = target_len / 2.0
        sorted_words = sorted(words, key=lambda w: (float(w.start), float(w.end))) if words else []
        precomputed = (
            self._precompute_word_boundaries(sorted_words, total_dur)
            if sorted_words
            else None
        )

        is_video_mode = self.preset.content_type == ContentType.VIDEO
        chapter_starts: List[float] = []
        if chapters:
            for ch in chapters:
                if not isinstance(ch, dict):
                    continue
                try:
                    ch_s = float(ch.get("start_time"))
                    if math.isfinite(ch_s) and ch_s >= 0.0:
                        chapter_starts.append(ch_s)
                except (TypeError, ValueError):
                    continue

        if is_video_mode and signals.signals:
            word_starts = [float(w.start) for w in sorted_words]
            scored_signals: List[tuple[float, Any]] = []
            for sig in signals.signals:
                t = float(sig.timestamp)
                vad_val = max(0.0, min(1.0, float(sig.vad_probability)))
                hype_val = max(0.0, min(1.0, float(sig.composite_hype_score)))
                near_chapter = (
                    1.0
                    if any(abs(t - cs) <= 15.0 or (cs <= t <= cs + half) for cs in chapter_starts)
                    else 0.0
                )
                if word_starts:
                    win_s = max(0.0, t - half)
                    win_e = min(total_dur, t + half)
                    lo = bisect.bisect_left(word_starts, win_s)
                    hi = bisect.bisect_right(word_starts, win_e)
                    speech_density = min(1.0, float(hi - lo) / max(15.0, target_len * 2.2))
                    rank_score = (
                        (0.45 * speech_density)
                        + (0.25 * vad_val)
                        + (0.20 * hype_val)
                        + (0.10 * near_chapter)
                    )
                else:
                    rank_score = (0.55 * vad_val) + (0.35 * hype_val) + (0.10 * near_chapter)
                scored_signals.append((rank_score, sig))
            scored_signals.sort(key=lambda item: item[0], reverse=True)
            ranked_signals = [(item[1], item[0]) for item in scored_signals]
        else:
            sorted_signals = sorted(
                signals.signals,
                key=lambda s: float(s.composite_hype_score),
                reverse=True,
            )
            ranked_signals = [(s, float(s.composite_hype_score)) for s in sorted_signals]

        chosen: List[ClipCandidate] = []
        used_intervals: List[tuple[float, float]] = []
        min_valid_dur = min(10.0, total_dur) - 1e-6

        for sig, rank_score in ranked_signals:
            if len(chosen) >= max(1, max_clips):
                break
            peak_t = float(sig.timestamp)
            start_t = max(0.0, peak_t - half)
            end_t = min(total_dur, start_t + target_len)
            start_t = max(0.0, end_t - target_len)
            if (end_t - start_t) < min_valid_dur:
                continue

            if any(self._intervals_overlap(start_t, end_t, us, ue) for us, ue in used_intervals):
                continue

            if sorted_words:
                start_t, end_t = self._snap_local_interval_to_words(
                    start_t=start_t,
                    end_t=end_t,
                    total_dur=total_dur,
                    min_len=min_len,
                    max_len=max_len,
                    sorted_words=sorted_words,
                    precomputed=precomputed,
                )
                if (end_t - start_t) < min_valid_dur:
                    continue

                if any(self._intervals_overlap(start_t, end_t, us, ue) for us, ue in used_intervals):
                    continue

            idx = len(chosen) + 1
            raw_score = float(rank_score)
            scaled_score = raw_score * 100.0 if raw_score <= 1.0 else raw_score
            chosen.append(
                ClipCandidate(
                    clip_id=f"local_peak_{idx:02d}",
                    start_time=round(start_t, 2),
                    end_time=round(end_t, 2),
                    virality_score=round(min(100.0, max(50.0, scaled_score)), 1),
                    hook_strength=0.75,
                    suggested_title_overlay=f"{self.preset.name} #{idx}",
                    caption_text=f"Trecho selecionado automaticamente ({self.preset.name}).",
                    hashtags=["#Shorts", "#AutoClip"],
                    reasoning=(
                        "Selecionado localmente por densidade de fala, capítulos e ritmo do vídeo."
                        if is_video_mode
                        else "Selecionado localmente por pico de energia sonora e atividade de fala."
                    ),
                )
            )
            used_intervals.append((start_t, end_t))

        if not chosen:
            end_t = min(total_dur, target_len)
            chosen.append(
                ClipCandidate(
                    clip_id="local_peak_01",
                    start_time=0.0,
                    end_time=round(end_t, 2),
                    virality_score=70.0,
                    hook_strength=0.7,
                    suggested_title_overlay=f"{self.preset.name} #1",
                    caption_text=f"Corte automático ({self.preset.name}).",
                    hashtags=["#Shorts", "#AutoClip"],
                    reasoning="Janela inicial padrão.",
                )
            )
        return chosen

    @staticmethod
    def _sanitize_candidates(candidates: List[ClipCandidate]) -> List[ClipCandidate]:
        safe_ids = sanitize_and_dedupe_clip_ids([c.clip_id for c in candidates])
        out: List[ClipCandidate] = []
        for cand, safe_id in zip(candidates, safe_ids):
            if safe_id != cand.clip_id:
                cand = cand.model_copy(update={"clip_id": safe_id})
            out.append(cand)
        return out

    def _stage_llm_scoring(
        self,
        transcription: TranscriptionData,
        signals: SignalsData,
        max_clips: int = 3,
    ) -> List[ClipCandidate]:
        target_candidates_file = self.job_dir / "llm_candidates.json"

        cached_candidates: Optional[List[ClipCandidate]] = None
        if target_candidates_file.is_file():
            try:
                content = target_candidates_file.read_text(encoding="utf-8")
                parsed = json.loads(content)
                raw_list = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
                if not isinstance(raw_list, list):
                    raise ValueError("Invalid llm_candidates.json structure: expected list or dict with 'candidates'")
                loaded = [ClipCandidate(**c) for c in raw_list]
                if not loaded:
                    raise ValueError("Empty llm_candidates.json cache")
                cached_candidates = loaded
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Corrupted LLM candidates cache %s (%s); regenerating.", target_candidates_file, exc)
                target_candidates_file.unlink(missing_ok=True)
                shutil.rmtree(self.job_dir / "segments", ignore_errors=True)
                cached_candidates = None

        if cached_candidates is not None:
            self._safe_transition(JobStatus.LLM_SCORING, allow_already_past=True)
            self._emit(JobStatus.LLM_SCORING, 1.0, "Cortes carregados do cache.")
            return cached_candidates

        self._transition_for_stage_work(JobStatus.LLM_SCORING)
        effective_key = (self.gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        source_meta = self._load_source_metadata()
        video_title = str(source_meta.get("title") or "").strip() or None
        raw_chapters = source_meta.get("chapters")
        chapters = raw_chapters if isinstance(raw_chapters, list) and raw_chapters else None
        candidates: List[ClipCandidate] = []

        if effective_key:
            self._emit(
                JobStatus.LLM_SCORING,
                0.05,
                f"Selecionando melhores trechos com Gemini ({self.gemini_model})...",
            )
            client: Optional[GeminiScoringClient] = None
            try:
                client = GeminiScoringClient(
                    api_key=effective_key,
                    model_name=self.gemini_model,
                    output_language=self.output_language,
                    fallback_models=self.gemini_fallback_models,
                )
                duration_candidates = [
                    float(d)
                    for d in (
                        self.job.duration_seconds,
                        signals.duration_seconds,
                        transcription.duration_seconds,
                    )
                    if d is not None and math.isfinite(float(d)) and float(d) > 0.0
                ]
                media_duration = max(duration_candidates) if duration_candidates else None
                analyze_kwargs: Dict[str, Any] = {
                    "words": transcription.words,
                    "signals": signals.signals,
                    "preset": self.preset,
                    "max_clips": max_clips,
                    "on_progress": lambda ratio, msg: self._emit(JobStatus.LLM_SCORING, ratio, msg),
                    "raise_on_total_failure": True,
                    "media_duration": media_duration,
                }
                try:
                    analyze_params = inspect.signature(client.analyze_stream).parameters
                except (TypeError, ValueError):
                    analyze_params = {}
                accepts_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_params.values()
                )
                if accepts_varkw or "video_title" in analyze_params:
                    analyze_kwargs["video_title"] = video_title
                if accepts_varkw or "chapters" in analyze_params:
                    analyze_kwargs["chapters"] = chapters
                candidates = client.analyze_stream(**analyze_kwargs)
            except Exception as exc:
                masked_exc = self._mask(str(exc))
                logger.warning("Gemini scoring unavailable (%s); falling back to local peak detection.", masked_exc)
                self._emit(
                    JobStatus.LLM_SCORING,
                    0.95,
                    f"Gemini indisponível ({masked_exc}); usando detecção local de picos.",
                    level="warning",
                )
                candidates = []
            else:
                logger.info(
                    "Gemini (%s) retornou %d candidato(s) para o job %s.",
                    self.gemini_model,
                    len(candidates),
                    self.job.id,
                )
            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
        else:
            self._emit(
                JobStatus.LLM_SCORING,
                0.5,
                "Sem chave Gemini configurada; selecionando trechos localmente por fala e áudio.",
            )

        if not candidates:
            candidates = self._select_local_peak_candidates(
                signals,
                max_clips=max_clips,
                words=transcription.words,
                chapters=chapters,
            )
            self._emit(
                JobStatus.LLM_SCORING,
                0.97,
                f"Modo local selecionou {len(candidates)} trecho(s) pelos picos de áudio/fala.",
                level="info",
            )
        elif len(candidates) < max_clips:
            gemini_count = len(candidates)
            existing_ids = {c.clip_id for c in candidates}
            local_pool = self._select_local_peak_candidates(
                signals,
                max_clips=max_clips * 2,
                words=transcription.words,
                chapters=chapters,
            )
            added = 0
            for fallback_cand in local_pool:
                if len(candidates) >= max_clips:
                    break
                if any(
                    self._intervals_overlap(
                        fallback_cand.start_time,
                        fallback_cand.end_time,
                        existing.start_time,
                        existing.end_time,
                    )
                    for existing in candidates
                ):
                    continue
                if fallback_cand.clip_id in existing_ids:
                    fallback_cand = fallback_cand.model_copy(update={"clip_id": f"{fallback_cand.clip_id}_{len(candidates) + 1}"})
                existing_ids.add(fallback_cand.clip_id)
                candidates.append(fallback_cand)
                added += 1
            if added:
                self._emit(
                    JobStatus.LLM_SCORING,
                    0.97,
                    f"Gemini retornou {gemini_count}/{max_clips} corte(s); completado com {added} trecho(s) locais.",
                    level="info",
                )

        # Sanitize and deduplicate before persisting so llm_candidates.json matches rendered filenames
        candidates = self._sanitize_candidates(candidates)
        # Save candidates atomically
        data_to_save = [c.model_dump() for c in candidates]
        atomic_write_json(target_candidates_file, data_to_save)
        register_storage_item(
            self.session,
            self.job.id,
            target_candidates_file,
            "llm_json",
            can_delete=False,
        )
        self.fsm.save_checkpoint({"candidate_count": len(candidates)})
        self._emit(
            JobStatus.LLM_SCORING,
            1.0,
            f"Seleção concluída: {len(candidates)} corte(s).",
        )
        return candidates

    def _stage_download_and_render(
        self,
        candidates: List[ClipCandidate],
        transcription: TranscriptionData,
    ) -> List[Path]:
        if self.job.status != JobStatus.DOWNLOADING_SEGMENTS and self.job.status != JobStatus.RENDERING:
            self._transition_for_stage_work(JobStatus.DOWNLOADING_SEGMENTS)

        segments_dir = self.job_dir / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)
        requested_count = len(candidates)

        # Sanitize and deduplicate candidate clip_ids before parallel download/render
        candidates = self._sanitize_candidates(candidates)

        local_source = resolve_local_file_path(self.job.source_url)
        job_id = str(self.job.id)
        source_url = str(self.job.source_url)
        signals_path_str = self.job.signals_path
        total_cand = max(1, len(candidates))

        def _extract_vad_intervals(points: list[Any], sampling_rate_hz: float) -> List[tuple[float, float]]:
            intervals: List[tuple[float, float]] = []
            step_dt = 1.0 / max(0.1, float(sampling_rate_hz))
            cur_start: Optional[float] = None
            cur_end: float = 0.0
            for pt in points:
                ts = float(pt.timestamp if hasattr(pt, "timestamp") else pt.get("timestamp", 0.0))
                vad_p = float(pt.vad_probability if hasattr(pt, "vad_probability") else pt.get("vad_probability", 0.0))
                if vad_p >= 0.45:
                    if cur_start is None:
                        cur_start = ts
                    cur_end = ts + step_dt
                else:
                    if cur_start is not None:
                        intervals.append((cur_start, cur_end))
                        cur_start = None
            if cur_start is not None:
                intervals.append((cur_start, cur_end))
            return intervals

        global_vad_intervals: List[tuple[float, float]] = []
        if self._last_signals_data is not None and self._last_signals_data.signals:
            global_vad_intervals = _extract_vad_intervals(
                self._last_signals_data.signals,
                self._last_signals_data.sampling_rate_hz,
            )
        else:
            sig_path = (
                Path(signals_path_str)
                if signals_path_str
                else (self.job_dir / "signals_normalized.json")
            )
            if sig_path.is_file():
                try:
                    sig_raw = json.loads(sig_path.read_text(encoding="utf-8"))
                    global_vad_intervals = _extract_vad_intervals(
                        sig_raw.get("signals", []),
                        float(sig_raw.get("sampling_rate_hz", 1.0)),
                    )
                except Exception as exc:
                    logger.debug("Ignoring unreadable signals file for VAD intervals: %s", exc)

        def _find_cached_render(uid: str) -> Optional[Path]:
            for sub in (
                self.output_shorts_dir / f"{uid}.mp4",
                self.output_shorts_dir / "approved" / f"{uid}.mp4",
                self.output_shorts_dir / "rejected" / f"{uid}.mp4",
            ):
                if sub.is_file() and sub.stat().st_size > 1000:
                    return sub
            return None

        def _segment_bounds(cand: ClipCandidate) -> tuple[float, float]:
            s = cand.start_time
            e = cand.end_time
            if (
                cand.cold_open_start is not None
                and cand.cold_open_end is not None
                and cand.cold_open_end > cand.cold_open_start
            ):
                co_s = float(cand.cold_open_start)
                co_e = float(cand.cold_open_end)
                if (
                    0.5 <= (co_e - co_s) <= 5.0
                    and (max(e, co_e) - min(s, co_s)) <= max(300.0, (e - s) + 180.0)
                ):
                    s = min(s, co_s)
                    e = max(e, co_e)
            return max(0.0, s - 2.0), e + 2.0

        cached_statuses = (ClipStatus.RENDERED, ClipStatus.APPROVED, ClipStatus.REJECTED)
        rendered_items: List[tuple[int, Path]] = []
        to_download: List[tuple[int, ClipCandidate, str, Path]] = []
        used_unique_ids: set[str] = set()
        for idx, candidate in enumerate(candidates):
            base_uid = (
                candidate.clip_id
                if candidate.clip_id.startswith(f"{job_id}_")
                else f"{job_id}_{candidate.clip_id}"
            )
            unique_clip_id = base_uid
            existing_clip = self.session.get(Clip, unique_clip_id)
            suffix = 2
            while (
                unique_clip_id.lower() in used_unique_ids
                or (existing_clip is not None and existing_clip.job_id != job_id)
            ):
                unique_clip_id = f"{base_uid}_{suffix}"
                existing_clip = self.session.get(Clip, unique_clip_id)
                suffix += 1
            used_unique_ids.add(unique_clip_id.lower())

            cached_path = _find_cached_render(unique_clip_id)
            if cached_path is not None:
                if (
                    existing_clip is not None
                    and existing_clip.job_id == job_id
                    and existing_clip.status in cached_statuses
                ):
                    register_storage_item(
                        self.session,
                        job_id,
                        cached_path,
                        "final_render",
                        can_delete=False,
                    )
                    rendered_items.append((idx, cached_path))
                    continue
            to_download.append((idx, candidate, unique_clip_id, self.output_shorts_dir / f"{unique_clip_id}.mp4"))

        if local_source is not None:
            self._emit(
                JobStatus.DOWNLOADING_SEGMENTS,
                1.0,
                "Arquivo local pronto; dispensando download intermediário.",
            )
        elif not to_download:
            self._emit(
                JobStatus.DOWNLOADING_SEGMENTS,
                1.0,
                "Todos os clipes já renderizados em cache; download pulado.",
            )
        else:
            def _download_one(item: tuple[int, ClipCandidate, str, Path]) -> tuple[int, ClipCandidate, Path]:
                _idx, candidate, _uid, _rpath = item
                raw_seg_path = segments_dir / f"{candidate.clip_id}_raw.mp4"
                margin_start, margin_end = _segment_bounds(candidate)
                expected_seg_dur = max(0.0, float(margin_end) - float(margin_start))
                min_coherent_dur = max(0.5, float(candidate.duration) * 0.80)
                if raw_seg_path.is_file():
                    if _is_valid_cached_segment(
                        raw_seg_path,
                        expected_duration=expected_seg_dur,
                        min_duration=min_coherent_dur,
                        ffmpeg_path=self.ffmpeg_path,
                    ):
                        return _idx, candidate, raw_seg_path
                    logger.warning(
                        "Segmento em cache inválido/corrompido (%s); descartando e baixando novamente.",
                        raw_seg_path.name,
                    )
                    raw_seg_path.unlink(missing_ok=True)

                for stale in segments_dir.glob(f"{candidate.clip_id}_raw*"):
                    stale_lower = stale.name.lower()
                    if ".seg_tmp" in stale_lower or ".part" in stale_lower or stale_lower.endswith((".ytdl", ".tmp")):
                        stale.unlink(missing_ok=True)

                tmp_part_path = segments_dir / f"{candidate.clip_id}_raw.part.mp4"
                try:
                    tmp_part_path.unlink(missing_ok=True)
                    worker_ingestor = YtDlpIngestor(ffmpeg_path=self.ffmpeg_path)
                    dl_result = worker_ingestor.download_video_segment(
                        url=source_url,
                        start_time=margin_start,
                        end_time=margin_end,
                        output_path=tmp_part_path,
                        precise_cuts=self.precise_segment_cuts,
                    )
                    src_ready = Path(dl_result) if dl_result is not None else tmp_part_path
                    if not src_ready.is_file() or src_ready.stat().st_size <= 0:
                        raise IngestionError(f"Downloaded segment is empty: {src_ready}")
                    if src_ready != raw_seg_path:
                        atomic_replace_with_retry(src_ready, raw_seg_path)
                finally:
                    try:
                        if tmp_part_path.is_file():
                            tmp_part_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                return _idx, candidate, raw_seg_path

            dl_total = max(1, len(to_download))
            self._emit(
                JobStatus.DOWNLOADING_SEGMENTS,
                0.05,
                f"Baixando {len(to_download)} segmento(s) em paralelo...",
            )
            dl_workers = max(1, min(2, dl_total))
            completed_dl = 0
            downloaded_items: List[tuple[int, ClipCandidate, Path]] = []
            failed_downloads: List[tuple[int, ClipCandidate, str]] = []
            with ThreadPoolExecutor(max_workers=dl_workers) as executor:
                future_map = {
                    executor.submit(_download_one, item): (item[0], item[1])
                    for item in to_download
                }
                for future in as_completed(future_map):
                    orig_idx, orig_cand = future_map[future]
                    try:
                        _idx, candidate, raw_seg_path = future.result()
                    except Exception as exc:
                        err_msg = self._mask(str(exc))
                        logger.warning("Falha no download do segmento %s: %s", orig_cand.clip_id, err_msg)
                        failed_downloads.append((orig_idx, orig_cand, err_msg))
                        completed_dl += 1
                        self._emit(
                            JobStatus.DOWNLOADING_SEGMENTS,
                            min(0.95, max(0.05, completed_dl / dl_total)),
                            f"Falha ao baixar segmento {orig_cand.clip_id}: {err_msg}",
                            level="warning",
                        )
                        continue

                    register_storage_item(
                        self.session,
                        job_id,
                        raw_seg_path,
                        "raw_segment",
                        can_delete=False,
                    )
                    downloaded_items.append((_idx, candidate, raw_seg_path))
                    completed_dl += 1
                    self._emit(
                        JobStatus.DOWNLOADING_SEGMENTS,
                        min(0.95, max(0.05, completed_dl / dl_total)),
                        f"Segmento {completed_dl}/{dl_total} baixado: {candidate.clip_id}",
                    )

            if not downloaded_items and not rendered_items:
                raise RuntimeError("Falha ao baixar todos os segmentos de vídeo.")

            downloaded_ids = {item[0] for item in downloaded_items}
            to_download = [item for item in to_download if item[0] in downloaded_ids]
            total_cand = max(1, len(rendered_items) + len(to_download))

            if failed_downloads:
                warn_msg = (
                    f"{len(failed_downloads)} segmento(s) falharam no download; "
                    f"prosseguindo com {len(downloaded_items)} segmento(s)."
                )
                logger.warning(warn_msg)
                self._emit(JobStatus.DOWNLOADING_SEGMENTS, 1.0, warn_msg, level="warning")
            else:
                self._emit(JobStatus.DOWNLOADING_SEGMENTS, 1.0, f"{len(downloaded_items)} segmento(s) prontos.")

        if self.job.status != JobStatus.RENDERING:
            self._safe_transition(JobStatus.RENDERING)

        pending_renders: List[
            tuple[int, ClipCandidate, str, Path, Optional[Path], Path, float, ClipCandidate, List[TranscriptionWord]]
        ] = []
        completed_render = len(rendered_items)

        for idx, candidate, unique_clip_id, rendered_path in to_download:

            if local_source is not None:
                raw_seg_ref: Optional[Path] = None
                render_source = local_source
                render_offset = 0.0
                render_candidate = candidate.model_copy(update={"clip_id": unique_clip_id})
                render_words = transcription.words
            else:
                raw_seg_path = segments_dir / f"{candidate.clip_id}_raw.mp4"
                raw_seg_ref = raw_seg_path
                render_source = raw_seg_path
                margin_start, margin_end = _segment_bounds(candidate)
                render_offset = margin_start
                expected_seg_dur = max(0.0, float(margin_end) - float(margin_start))
                if expected_seg_dur > 0.0 and raw_seg_path.is_file() and raw_seg_path.stat().st_size > 0:
                    try:
                        _, _, _, actual_seg_dur = _probe_media_stream_and_duration(
                            raw_seg_path, ffmpeg_path=self.ffmpeg_path
                        )
                    except Exception:
                        actual_seg_dur = 0.0
                    if actual_seg_dur > expected_seg_dur + 0.30:
                        seg_start_pts = probe_segment_start_time(
                            raw_seg_path, ffmpeg_path=self.ffmpeg_path
                        )
                        lead_drift = estimate_leading_drift(
                            requested_start=margin_start,
                            expected_duration=expected_seg_dur,
                            actual_duration=actual_seg_dur,
                            segment_start_pts=seg_start_pts,
                        )
                        if lead_drift > 0.0:
                            render_offset = max(0.0, margin_start - lead_drift)
                rel_co_start: Optional[float] = None
                rel_co_end: Optional[float] = None
                if (
                    candidate.cold_open_start is not None
                    and candidate.cold_open_end is not None
                ):
                    actual_end_bound = max(margin_end, render_offset + expected_seg_dur)
                    if render_offset <= candidate.cold_open_start < candidate.cold_open_end <= actual_end_bound:
                        rel_co_start = candidate.cold_open_start - render_offset
                        rel_co_end = candidate.cold_open_end - render_offset
                    else:
                        self._emit(
                            JobStatus.RENDERING,
                            min(0.95, completed_render / total_cand),
                            f"Cold open do clipe {unique_clip_id} descartado por estar fora do intervalo.",
                            level="warning",
                        )

                render_candidate = ClipCandidate(
                    clip_id=unique_clip_id,
                    start_time=max(0.0, candidate.start_time - render_offset),
                    end_time=max(0.5, candidate.end_time - render_offset),
                    cold_open_start=rel_co_start,
                    cold_open_end=rel_co_end,
                    virality_score=candidate.virality_score,
                    hook_strength=candidate.hook_strength,
                    suggested_title_overlay=candidate.suggested_title_overlay,
                    caption_text=candidate.caption_text,
                    hashtags=candidate.hashtags,
                    reasoning=candidate.reasoning,
                )

                render_words = []
                word_upper = max(margin_end, render_offset + expected_seg_dur)
                for w in transcription.words:
                    if w.end >= render_offset and w.start <= word_upper:
                        ws = max(0.0, w.start - render_offset)
                        we = max(ws, w.end - render_offset)
                        render_words.append(
                            TranscriptionWord(
                                word=w.word,
                                start=ws,
                                end=we,
                                probability=w.probability,
                            )
                        )

            pending_renders.append(
                (
                    idx,
                    candidate,
                    unique_clip_id,
                    render_source,
                    raw_seg_ref,
                    rendered_path,
                    render_offset,
                    render_candidate,
                    render_words,
                )
            )

        if pending_renders:
            render_workers = (
                2 if (self.enable_parallel_render and total_cand > 1 and len(pending_renders) > 1) else 1
            )
            worker_threads = (
                max(1, self.render_threads // render_workers)
                if (render_workers > 1 and self.render_encoder in ("auto", "libx264"))
                else self.render_threads
            )
            temp_render_dir = self.job_dir / "temp"

            self._emit(
                JobStatus.RENDERING,
                min(0.95, max(0.02, completed_render / total_cand)),
                (
                    f"Renderizando {len(pending_renders)} clipe(s) "
                    f"({'em paralelo (2 workers)' if render_workers > 1 else 'sequencial'})..."
                ),
            )

            def _render_one(
                item: tuple[
                    int,
                    ClipCandidate,
                    str,
                    Path,
                    Optional[Path],
                    Path,
                    float,
                    ClipCandidate,
                    List[TranscriptionWord],
                ],
            ) -> tuple[
                int,
                ClipCandidate,
                str,
                Optional[Path],
                float,
                ClipCandidate,
                Path,
                Any,
                Optional[str],
            ]:
                (
                    orig_idx,
                    candidate,
                    unique_clip_id,
                    render_source,
                    raw_seg_ref,
                    rendered_path,
                    render_offset,
                    render_candidate,
                    render_words,
                ) = item

                if self.enable_scene_cut_snap and self.preset.scene_snap_boundaries:
                    try:
                        cuts = detect_boundary_scene_cuts(
                            render_source,
                            start_time=render_candidate.start_time,
                            end_time=render_candidate.end_time,
                            tolerance_s=1.5,
                        )
                        render_candidate = snap_candidate_to_scene_cuts(
                            render_candidate,
                            cuts,
                            words=render_words,
                            duration_target=self.preset.duration_target,
                        )
                    except Exception as exc:
                        logger.debug("Scene cut boundary snap skipped for %s: %s", unique_clip_id, exc)

                clip_abs_start = render_offset + render_candidate.start_time
                clip_abs_end = render_offset + render_candidate.end_time
                clip_vad = [
                    (
                        round(max(0.0, s - clip_abs_start), 3),
                        round(min(render_candidate.duration, e - clip_abs_start), 3),
                    )
                    for s, e in global_vad_intervals
                    if e >= clip_abs_start and s <= clip_abs_end
                ] or None

                worker_renderer = VideoRenderEngine(
                    threads=worker_threads,
                    ffmpeg_path=self.ffmpeg_path,
                    encoder=self.render_encoder,
                    enable_face_tracking=self.enable_face_tracking,
                )
                try:
                    res = worker_renderer.render_clip(
                        source_video_path=render_source,
                        clip=render_candidate,
                        words=render_words,
                        preset=self.preset,
                        output_path=rendered_path,
                        temp_dir=temp_render_dir,
                        vad_intervals=clip_vad,
                        cleanup_temp=True,
                    )
                    return (
                        orig_idx,
                        candidate,
                        unique_clip_id,
                        raw_seg_ref,
                        render_offset,
                        render_candidate,
                        rendered_path,
                        res,
                        None,
                    )
                except Exception as exc:
                    return (
                        orig_idx,
                        candidate,
                        unique_clip_id,
                        raw_seg_ref,
                        render_offset,
                        render_candidate,
                        rendered_path,
                        None,
                        self._mask(str(exc)),
                    )

            with ThreadPoolExecutor(max_workers=render_workers) as executor:
                future_map = {executor.submit(_render_one, item): item[0] for item in pending_renders}
                for future in as_completed(future_map):
                    (
                        orig_idx,
                        candidate,
                        unique_clip_id,
                        raw_seg_ref,
                        render_offset,
                        render_candidate,
                        rendered_path,
                        res,
                        exc_err,
                    ) = future.result()

                    completed_render += 1
                    prog_ratio = min(0.98, max(0.05, completed_render / total_cand))

                    if exc_err is not None:
                        logger.warning("Exceção ao renderizar clipe %s: %s", unique_clip_id, exc_err)
                        self._emit(
                            JobStatus.RENDERING,
                            prog_ratio,
                            f"Falha ao renderizar clipe {completed_render}/{total_cand} ({unique_clip_id}): {exc_err}",
                            level="warning",
                        )
                        continue

                    if res.is_valid:
                        if res.metrics:
                            enc = res.metrics.get("encoder_used", "libx264")
                            trk = "ativo" if res.metrics.get("face_tracking") else "estático"
                            cuts_n = res.metrics.get("scene_cuts", 0)
                            self._emit(
                                JobStatus.RENDERING,
                                prog_ratio,
                                f"Clipe {completed_render}/{total_cand} renderizado ({enc}, enquadramento {trk}, {cuts_n} corte(s) de cena).",
                            )
                        db_start = round(render_offset + render_candidate.start_time, 2)
                        db_end = round(render_offset + render_candidate.end_time, 2)
                        db_co_start = (
                            round(render_offset + render_candidate.cold_open_start, 3)
                            if render_candidate.cold_open_start is not None
                            else None
                        )
                        db_co_end = (
                            round(render_offset + render_candidate.cold_open_end, 3)
                            if render_candidate.cold_open_end is not None
                            else None
                        )
                        meta_json = json.dumps(res.metrics) if res.metrics else None

                        # Upsert Clip in database cleanly on main thread for idempotent resumes
                        existing_clip = self.session.get(Clip, unique_clip_id)
                        if existing_clip is not None and existing_clip.job_id != job_id:
                            base_uid = unique_clip_id
                            suffix = 2
                            while existing_clip is not None and existing_clip.job_id != job_id:
                                unique_clip_id = f"{base_uid}_{suffix}"
                                existing_clip = self.session.get(Clip, unique_clip_id)
                                suffix += 1
                            target_path = rendered_path.with_name(f"{unique_clip_id}{rendered_path.suffix}")
                            if target_path != rendered_path and rendered_path.is_file():
                                try:
                                    rendered_path.replace(target_path)
                                    rendered_path = target_path
                                except OSError:
                                    pass

                        rendered_items.append((orig_idx, rendered_path))
                        if existing_clip:
                            existing_clip.start_time = db_start
                            existing_clip.end_time = db_end
                            existing_clip.virality_score = candidate.virality_score
                            existing_clip.hook_strength = candidate.hook_strength
                            existing_clip.title_overlay = candidate.suggested_title_overlay
                            existing_clip.caption_text = candidate.caption_text
                            existing_clip.hashtags = json.dumps(candidate.hashtags)
                            existing_clip.raw_segment_path = str(raw_seg_ref) if raw_seg_ref else None
                            existing_clip.rendered_path = str(rendered_path)
                            if existing_clip.status not in (ClipStatus.APPROVED, ClipStatus.REJECTED):
                                existing_clip.status = ClipStatus.RENDERED
                            existing_clip.file_size_bytes = res.file_size_bytes
                            existing_clip.cold_open_start = db_co_start
                            existing_clip.cold_open_end = db_co_end
                            existing_clip.raw_offset = round(render_offset, 3)
                            existing_clip.render_meta_json = meta_json
                            self.session.add(existing_clip)
                        else:
                            clip_record = Clip(
                                id=unique_clip_id,
                                job_id=job_id,
                                start_time=db_start,
                                end_time=db_end,
                                virality_score=candidate.virality_score,
                                hook_strength=candidate.hook_strength,
                                title_overlay=candidate.suggested_title_overlay,
                                caption_text=candidate.caption_text,
                                hashtags=json.dumps(candidate.hashtags),
                                raw_segment_path=str(raw_seg_ref) if raw_seg_ref else None,
                                rendered_path=str(rendered_path),
                                status=ClipStatus.RENDERED,
                                file_size_bytes=res.file_size_bytes,
                                cold_open_start=db_co_start,
                                cold_open_end=db_co_end,
                                raw_offset=round(render_offset, 3),
                                render_meta_json=meta_json,
                            )
                            self.session.add(clip_record)

                        self.session.commit()
                        register_storage_item(
                            self.session,
                            job_id,
                            rendered_path,
                            "final_render",
                            can_delete=False,
                        )
                        self.session.commit()
                    else:
                        err_detail = getattr(res, "error", None) or "saída inválida"
                        logger.warning("Renderização falhou para clipe %s: %s", unique_clip_id, err_detail)
                        self._emit(
                            JobStatus.RENDERING,
                            prog_ratio,
                            f"Falha ao renderizar clipe {completed_render}/{total_cand} ({unique_clip_id}): {err_detail}",
                            level="warning",
                        )

        self.session.commit()
        rendered_items.sort(key=lambda item: item[0])
        rendered_shorts = [path for _, path in rendered_items]
        if not rendered_shorts:
            raise RuntimeError("Nenhum clipe pôde ser renderizado com sucesso.")
        if 0 < len(rendered_shorts) < requested_count:
            self._emit(
                JobStatus.RENDERING,
                1.0,
                f"Renderização parcial: {len(rendered_shorts)}/{requested_count} short(s) concluído(s).",
                level="warning",
                detail={"rendered_count": len(rendered_shorts), "requested_count": requested_count},
            )
        return rendered_shorts
