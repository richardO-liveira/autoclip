"""Whisper Transcription Engine for AutoClip using faster-whisper on CPU (INT8).

Configured for Debian 12 / 2 vCPUs Intel Xeon (Sapphire Rapids) without GPU:
- device: 'cpu'
- compute_type: 'int8' (AVX-512 VNNI acceleration)
- cpu_threads: 2 (avoids CPU starvation)
- word_timestamps: True
"""

import os
from pathlib import Path
from typing import Optional

from faster_whisper import WhisperModel
from src.core.models import TranscriptionData, TranscriptionWord


class WhisperTranscriptionEngine:
    """Production transcription engine using faster-whisper."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 2,
    ):
        if device != "cpu":
            raise ValueError(f"device must be 'cpu' on CPU-only VM, got '{device}'")
        if compute_type != "int8":
            raise ValueError(f"compute_type must be 'int8' for CPU acceleration, got '{compute_type}'")
        if cpu_threads > 2:
            raise ValueError(f"cpu_threads must not exceed 2 on 2-vCPU host, got {cpu_threads}")

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self._model: Optional[WhisperModel] = None

    def _get_model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def unload(self) -> None:
        """Unload Faster-Whisper model from RAM and invoke garbage collection."""
        if self._model is not None:
            del self._model
            self._model = None
            import gc
            gc.collect()

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionData:
        """Transcribe audio file into word-level timestamps."""
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        model = self._get_model()
        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            initial_prompt=initial_prompt,
            word_timestamps=True,
            condition_on_previous_text=False,
            repetition_penalty=1.2,
            hallucination_silence_threshold=2.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        all_words: list[TranscriptionWord] = []
        last_end = 0.0
        for segment in segments:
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

                # Ensure strict inter-segment monotonic ordering (ALTO-08)
                start = max(last_end, max(0.0, raw_start))
                end = max(start, raw_end)
                last_end = end
                prob = max(0.0, min(1.0, float(getattr(word_info, "probability", 1.0))))

                all_words.append(
                    TranscriptionWord(
                        word=word_clean,
                        start=round(start, 3),
                        end=round(end, 3),
                        probability=round(prob, 4),
                    )
                )

        # Calculate duration
        duration = float(info.duration) if hasattr(info, "duration") and info.duration else (
            all_words[-1].end if all_words else 0.0
        )

        return TranscriptionData(
            language=info.language if hasattr(info, "language") and info.language else (language or "en"),
            duration_seconds=round(duration, 3),
            words=all_words,
        )
