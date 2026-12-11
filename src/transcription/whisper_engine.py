"""Whisper Transcription Engine for AutoClip using faster-whisper on CPU (INT8).

Configured for Debian 12 / 2 vCPUs Intel Xeon (Sapphire Rapids) without GPU:
- device: 'cpu'
- compute_type: 'int8' (AVX-512 VNNI acceleration)
- cpu_threads: 0 (auto-detected via default_cpu_threads())
- word_timestamps: True
"""

import gc
import itertools
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Callable, Optional

# Disable XetHub Rust transfer backend before importing huggingface_hub/faster_whisper:
# hf_xet can deadlock indefinitely in frozen console-less Windows PyInstaller builds.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import huggingface_hub
from faster_whisper import WhisperModel, download_model
from faster_whisper.utils import _MODELS, disabled_tqdm
from src.core.config import default_cpu_threads
from src.core.models import TranscriptionData, TranscriptionWord

logger = logging.getLogger(__name__)

_CUDA_DLL_HANDLES: list[object] = []
_CUDA_DIRS_REGISTERED = False
_CUDA_DIRS_LOCK = threading.Lock()


def register_cuda_dll_dirs() -> None:
    """Register NVIDIA CUDA/cuBLAS/cuDNN bin directories for Windows DLL loading."""
    global _CUDA_DIRS_REGISTERED
    if sys.platform != "win32":
        return
    with _CUDA_DIRS_LOCK:
        if _CUDA_DIRS_REGISTERED:
            return

        candidates: list[Path] = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass))
            candidates.append(Path(meipass) / "nvidia")

        for entry in sys.path:
            if entry:
                candidates.append(Path(entry) / "nvidia")

        bin_dirs: list[Path] = []
        for base in candidates:
            if not base.is_dir():
                continue
            if base.name != "nvidia":
                bin_dirs.append(base)
                continue
            for sub in base.iterdir():
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    bin_dirs.append(bin_dir)

        current_path = os.environ.get("PATH", "")
        path_parts = [p for p in current_path.split(os.pathsep) if p]
        seen = {p.lower() for p in path_parts}
        added_to_path: list[str] = []

        for d in bin_dirs:
            s = str(d)
            if hasattr(os, "add_dll_directory"):
                try:
                    _CUDA_DLL_HANDLES.append(os.add_dll_directory(s))
                except OSError:
                    pass
            if s.lower() not in seen:
                seen.add(s.lower())
                added_to_path.append(s)

        if added_to_path:
            os.environ["PATH"] = os.pathsep.join(added_to_path + path_parts)

        _CUDA_DIRS_REGISTERED = True


def is_cuda_whisper_ready() -> bool:
    """Return True if an NVIDIA GPU is detected and CUDA 12 cuBLAS runtime is loadable."""
    try:
        register_cuda_dll_dirs()
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            ctypes.WinDLL("cublas64_12.dll")
        return True
    except Exception:
        return False


def _is_cuda_runtime_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "cublas",
            "cudnn",
            "cuda",
            "vram",
            "compute type",
            "float16",
            "out of memory",
        )
    )


def is_model_cached(model_size: str) -> bool:
    """Return True if the specified Faster-Whisper model is cached locally."""
    try:
        download_model(model_size, local_files_only=True)
        return True
    except Exception:
        return False


def ensure_model(
    model_size: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download or resolve the local HuggingFace snapshot directory for a Whisper model."""
    if on_progress is None:
        return Path(download_model(model_size))

    if re.match(r".*/.*", model_size):
        repo_id = model_size
    else:
        repo_id = _MODELS.get(model_size)
        if repo_id is None:
            return Path(download_model(model_size))

    allow_patterns = [
        "config.json",
        "preprocessor_config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.*",
    ]
    prog_lock = threading.RLock()
    bar_counter = itertools.count(1)
    file_done: dict[int, int] = {}
    file_total: dict[int, int] = {}
    max_done = 0
    max_total = 0

    class _ProgressTqdm(disabled_tqdm):
        def __init__(self, *args, **kwargs):
            desc = str(kwargs.get("desc") or "")
            unit = str(kwargs.get("unit") or "")
            self._track_bytes = unit == "B" and "Downloading bytes" not in desc
            super().__init__(*args, **kwargs)
            self.n = int(kwargs.get("initial") or 0)
            self.total = int(kwargs.get("total") or 0)
            with prog_lock:
                self._bar_id = next(bar_counter)
                if self._track_bytes:
                    file_done[self._bar_id] = self.n
                    file_total[self._bar_id] = max(0, self.total)

        def _snapshot_progress_locked(self) -> Optional[tuple[int, int]]:
            nonlocal max_done, max_total
            file_done[self._bar_id] = int(self.n)
            if self.total:
                file_total[self._bar_id] = max(file_total.get(self._bar_id, 0), int(self.total))
            current = sum(file_done.values())
            total = sum(file_total.values())
            if total > 0:
                max_total = max(max_total, total)
                max_done = min(max_total, max(max_done, current))
                return (max_done, max_total)
            return None

        @staticmethod
        def _notify(payload: Optional[tuple[int, int]]) -> None:
            if payload is None:
                return
            try:
                on_progress(payload[0], payload[1])
            except Exception as exc:
                logger.debug("Ignoring ensure_model on_progress error: %s", exc)

        def update(self, n: Optional[float | int] = 1) -> None:
            if not n:
                return
            payload: Optional[tuple[int, int]] = None
            with prog_lock:
                self.n = max(0, self.n + int(n))
                if self._track_bytes:
                    payload = self._snapshot_progress_locked()
            self._notify(payload)

        def reset(self, total: Optional[float | int] = None) -> None:
            with prog_lock:
                self.n = 0
                if total is not None:
                    self.total = max(0, int(total))
                if self._track_bytes:
                    file_done[self._bar_id] = 0
                    if total is not None:
                        file_total[self._bar_id] = max(0, int(total))

        def refresh(self, *args, **kwargs) -> None:
            if self._track_bytes:
                with prog_lock:
                    payload = self._snapshot_progress_locked()
                self._notify(payload)

    path = huggingface_hub.snapshot_download(
        repo_id,
        local_files_only=False,
        allow_patterns=allow_patterns,
        tqdm_class=_ProgressTqdm,
    )
    return Path(path)


class WhisperTranscriptionEngine:
    """Production transcription engine using faster-whisper."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        beam_size: int = 3,
    ):
        allowed_devices = {"cpu", "cuda", "auto"}
        if device not in allowed_devices:
            raise ValueError(f"Unsupported device '{device}', expected one of {sorted(allowed_devices)}")
        allowed_compute = {"int8", "int8_float16", "float16", "float32", "default"}
        if compute_type not in allowed_compute:
            raise ValueError(
                f"Unsupported compute_type '{compute_type}', expected one of {sorted(allowed_compute)}"
            )
        max_threads = max(2, os.cpu_count() or 8)
        raw_threads = int(cpu_threads)
        resolved_threads = default_cpu_threads() if raw_threads <= 0 else raw_threads
        if device == "cpu" and compute_type in {"float16", "int8_float16"}:
            logger.warning(
                "compute_type '%s' não é suportado em CPU; normalizando para 'int8'.",
                compute_type,
            )
            compute_type = "int8"
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = max(1, min(resolved_threads, max_threads))
        self.beam_size = max(1, min(10, int(beam_size)))
        self._model: Optional[WhisperModel] = None
        self._model_lock = threading.RLock()

    def _fallback_to_cpu(self, exc: Exception) -> None:
        logger.warning(
            "Falha ao usar Whisper em '%s' (%s): %s. Fazendo fallback para CPU (int8).",
            self.device,
            self.compute_type,
            exc,
        )
        self.unload()
        self.device = "cpu"
        if self.compute_type in {"float16", "int8_float16"}:
            self.compute_type = "int8"
        if self.model_size.startswith("large"):
            logger.warning(
                "Reduzindo modelo Whisper de '%s' para 'small' no fallback para CPU.",
                self.model_size,
            )
            self.model_size = "small"

    def _get_model(self) -> WhisperModel:
        with self._model_lock:
            if self._model is None:
                if self.device in {"cuda", "auto"}:
                    register_cuda_dll_dirs()
                cuda_err_msg: Optional[str] = None
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                    )
                except Exception as exc:
                    if self.device in {"cuda", "auto"} and _is_cuda_runtime_error(exc):
                        cuda_err_msg = str(exc)
                    else:
                        raise
                if cuda_err_msg is not None:
                    self._fallback_to_cpu(RuntimeError(cuda_err_msg))
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                    )
            return self._model

    def unload(self) -> None:
        """Unload Faster-Whisper model from RAM and invoke garbage collection."""
        with self._model_lock:
            if self._model is not None:
                self._model = None
                gc.collect()

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        on_progress: Optional[Callable[[float, str], None]] = None,
    ) -> TranscriptionData:
        """Transcribe audio file into word-level timestamps."""
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        raw_lang = (language or "").strip().lower()
        effective_lang = (
            None
            if not raw_lang or raw_lang == "auto"
            else raw_lang.split("-")[0].split("_")[0] or None
        )

        def _collect_words(use_vad: bool = True) -> tuple[list[TranscriptionWord], object, float]:
            model = self._get_model()
            transcribe_kwargs: dict[str, object] = {
                "language": effective_lang,
                "initial_prompt": initial_prompt,
                "beam_size": self.beam_size,
                "word_timestamps": True,
                "condition_on_previous_text": False,
                "repetition_penalty": 1.2,
                "hallucination_silence_threshold": 2.0,
                "vad_filter": use_vad,
            }
            if use_vad:
                transcribe_kwargs["vad_parameters"] = dict(min_silence_duration_ms=500)
            seg_iter, info_obj = model.transcribe(
                str(audio_path),
                **transcribe_kwargs,
            )
            tot_dur = float(getattr(info_obj, "duration", 0.0) or 0.0)
            words_out: list[TranscriptionWord] = []
            cur_last_end = 0.0
            last_prog_time = 0.0
            last_prog_ratio = -1.0

            for segment in seg_iter:
                if on_progress and tot_dur > 0:
                    seg_end = min(tot_dur, float(getattr(segment, "end", 0.0) or 0.0))
                    ratio = max(0.0, min(1.0, seg_end / tot_dur))
                    now = time.monotonic()
                    if (
                        (now - last_prog_time) >= 1.5
                        or (ratio - last_prog_ratio) >= 0.02
                        or ratio >= 1.0
                    ):
                        last_prog_time = now
                        last_prog_ratio = ratio
                        try:
                            on_progress(ratio, f"Transcrevendo áudio ({seg_end:.0f}s / {tot_dur:.0f}s)")
                        except Exception:
                            pass
                if not segment.words:
                    continue
                for word_info in segment.words:
                    # Handle null alignment timestamps defensively (CRÍTICO-08)
                    if word_info.start is None or word_info.end is None:
                        continue

                    word_clean = word_info.word.strip()
                    if not word_clean:
                        continue

                    raw_start = float(word_info.start)
                    raw_end = float(word_info.end)
                    if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
                        continue

                    # Ensure strict inter-segment monotonic ordering (ALTO-08)
                    start = max(cur_last_end, max(0.0, raw_start))
                    end = max(start, raw_end)
                    cur_last_end = end
                    raw_prob = getattr(word_info, "probability", None)
                    try:
                        prob_f = float(raw_prob) if raw_prob is not None else 1.0
                    except (TypeError, ValueError):
                        prob_f = 1.0
                    if not math.isfinite(prob_f):
                        prob_f = 1.0
                    prob = max(0.0, min(1.0, prob_f))

                    words_out.append(
                        TranscriptionWord(
                            word=word_clean,
                            start=round(start, 3),
                            end=round(end, 3),
                            probability=round(prob, 4),
                        )
                    )
            return words_out, info_obj, tot_dur

        def _run_with_cuda_fallback(use_vad: bool):
            cuda_err_msg: Optional[str] = None
            try:
                return _collect_words(use_vad=use_vad)
            except Exception as exc:
                if self.device in {"cuda", "auto"} and _is_cuda_runtime_error(exc):
                    cuda_err_msg = str(exc)
                else:
                    raise
            self._fallback_to_cpu(RuntimeError(cuda_err_msg))
            return _collect_words(use_vad=use_vad)

        all_words, info, total_duration = _run_with_cuda_fallback(use_vad=True)

        if len(all_words) == 0 and total_duration > 5.0:
            logger.warning(
                "Whisper com VAD retornou 0 palavras em %.1fs de áudio; repetindo sem vad_filter.",
                total_duration,
            )
            all_words, info, total_duration = _run_with_cuda_fallback(use_vad=False)

        # Calculate duration
        duration = (
            total_duration
            if total_duration > 0
            else (all_words[-1].end if all_words else 0.0)
        )

        return TranscriptionData(
            language=info.language if hasattr(info, "language") and info.language else (effective_lang or "en"),
            duration_seconds=round(duration, 3),
            words=all_words,
        )
