"""Gemini API client for AutoClip Viral Scoring using Structured Outputs."""

import json
import logging
import os
from typing import List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    NormalizedSignalPoint,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.llm_engine.chunker import (
    build_window_prompt_text,
    merge_overlapping_clips,
)

logger = logging.getLogger(__name__)

try:
    load_dotenv()
except (PermissionError, OSError):
    pass


class GeminiScoringClient:
    """Production client for semantic viral moment discovery with Google Gemini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Configure it in .env or pass api_key parameter."
            )
        self.model_name = model_name
        self.client = genai.Client(api_key=self.api_key)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_gemini_structured(self, prompt: str) -> ViralClipsResponse:
        """Call Gemini API with structured JSON output enforcing ViralClipsResponse."""
        system_instruction = (
            "Você é um editor sênior e especialista em algoritmos de retenção do TikTok, YouTube Shorts e Instagram Reels.\n"
            "Sua tarefa é analisar a transcrição de uma live enriquecida com métricas de Hype (energia de áudio RMS e atividade de voz) "
            "e identificar cortes curtos (de 20 a 65 segundos) com altíssimo potencial de viralização.\n\n"
            "Critérios obrigatórios para cada corte:\n"
            "1. Gancho forte (Hook) nos primeiros 3 segundos para reter o usuário que está rolando o feed.\n"
            "2. Desenvolvimento coeso e sem interrupções desconexas.\n"
            "3. Conclusão/Clímax com punchline ou desfecho marcante.\n"
            "4. Cold Open opcional: Se houver um clímax bombástico (ex: grito ou fala chave), aponte cold_open_start e cold_open_end (2-3s).\n"
            "5. Respeite com precisão milimétrica os timestamps de início e fim da fala humana."
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=ViralClipsResponse,
                temperature=0.3,
            ),
        )

        raw_text = response.text
        if not raw_text:
            return ViralClipsResponse(window_index=0, analyzed_duration_seconds=0.0, candidates=[])

        try:
            return ViralClipsResponse.model_validate_json(raw_text.strip())
        except (ValidationError, ValueError):
            cleaned = raw_text.strip()
            # If wrapped in markdown code blocks: ```json ... ``` or ``` ... ```
            if "```json" in cleaned:
                cleaned = cleaned.split("```json", 1)[1]
                if "```" in cleaned:
                    cleaned = cleaned.split("```", 1)[0]
            elif "```" in cleaned:
                cleaned = cleaned.split("```", 1)[1]
                if "```" in cleaned:
                    cleaned = cleaned.split("```", 1)[0]
            else:
                # Extract outermost JSON object if preamble text exists
                start_brace = cleaned.find("{")
                end_brace = cleaned.rfind("}")
                if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
                    cleaned = cleaned[start_brace : end_brace + 1]

            return ViralClipsResponse.model_validate_json(cleaned.strip())

    def analyze_stream(
        self,
        words: List[TranscriptionWord],
        signals: List[NormalizedSignalPoint],
        preset: CreatorPreset,
        window_duration: float = 900.0,
        overlap_duration: float = 180.0,
        max_clips: int = 5,
    ) -> List[ClipCandidate]:
        """Analyze full stream across sliding windows and return ranked, deduplicated candidates."""
        if not words:
            return []

        total_duration = words[-1].end
        step = max(60.0, window_duration - overlap_duration)
        all_candidates: List[ClipCandidate] = []

        window_start = 0.0
        window_idx = 0
        total_windows = 0
        failed_windows = 0

        while window_start < total_duration:
            total_windows += 1
            window_end = min(total_duration, window_start + window_duration)
            window_text = build_window_prompt_text(words, signals, window_start, window_end)

            prompt = (
                f"Canal/Streamer: {preset.name} ({preset.platform.value})\n"
                f"Nicho: {preset.niche}\n"
                f"Foco do Criador: {preset.focus_prompt}\n"
                f"Duração Alvo do Short: {preset.duration_target[0]:.0f}s a {preset.duration_target[1]:.0f}s\n"
                f"Janela de Análise: [{window_start:.1f}s até {window_end:.1f}s]\n\n"
                f"Transcrição e Sinais de Hype:\n{window_text}\n\n"
                f"Identifique os momentos virais que atendem à pontuação mínima de {preset.min_virality_score}/100."
            )

            try:
                response = self._call_gemini_structured(prompt)
                for cand in response.candidates:
                    # Sanitize bounds
                    cand.start_time = max(window_start, cand.start_time)
                    cand.end_time = min(window_end, cand.end_time)
                    if cand.virality_score >= preset.min_virality_score and cand.duration >= 15.0:
                        all_candidates.append(cand)
            except Exception as e:
                failed_windows += 1
                logger.warning("Window %d scoring error: %s", window_idx, e)
                print(f"[Warning] Window {window_idx} scoring error: {e}")

            window_start += step
            window_idx += 1

        if total_windows > 0 and failed_windows == total_windows:
            logger.warning(
                "[CRITICAL] All %d analysis windows failed during Gemini scoring. Verify API quota, network, or credentials.",
                total_windows,
            )

        # Deduplicate overlapping clips across windows
        merged = merge_overlapping_clips(all_candidates, iou_threshold=0.40)

        # Sort by virality score descending and take top N
        ranked = sorted(merged, key=lambda c: c.virality_score, reverse=True)
        return ranked[:max_clips]
