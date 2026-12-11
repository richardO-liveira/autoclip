"""Gemini API client for AutoClip Viral Scoring using Structured Outputs."""

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from src.core.models import (
    ClipCandidate,
    ContentType,
    CreatorPreset,
    NormalizedSignalPoint,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.core.security import mask_secrets
from src.llm_engine.chunker import (
    build_window_prompt_text,
    merge_overlapping_clips,
)

logger = logging.getLogger(__name__)

try:
    load_dotenv()
except (PermissionError, OSError):
    pass

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODELS: Tuple[str, ...] = ("gemini-3.8-flash", "gemini-2.5-flash")
DEFAULT_REQUEST_TIMEOUT_SECONDS = 90.0

_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)

_NON_RETRYABLE_TERMS = (
    "permission_denied",
    "permission denied",
    "unauthenticated",
    "api_key_invalid",
    "api key not valid",
    "api key expired",
    "invalid_argument",
    "invalid argument",
)
_NON_RETRYABLE_HTTP_RE = re.compile(
    r"(?:^|\b)(?:http\s*)?(400|401|403|404)\s+(?:bad_request|invalid_argument|unauthorized|unauthenticated|forbidden|permission_denied|not_found)\b",
    re.IGNORECASE,
)


OUTPUT_LANGUAGE_INSTRUCTIONS = {
    "pt-br": "Escreva `suggested_title_overlay`, `caption_text`, `hashtags` e `reasoning` exclusivamente em Português do Brasil (PT-BR).",
    "en": "Write `suggested_title_overlay`, `caption_text`, `hashtags`, and `reasoning` exclusively in English.",
    "es": "Escribe `suggested_title_overlay`, `caption_text`, `hashtags` y `reasoning` exclusivamente en Español.",
}


class GeminiScoringError(RuntimeError):
    """Raised when Gemini scoring fails across all analysis windows."""


def _is_non_retryable_gemini_error(exc: Exception) -> bool:
    """Return True for permanent client/config errors that should fail fast without retries."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in (400, 401, 403, 404):
            return True

    msg = str(exc).lower()
    if _NON_RETRYABLE_HTTP_RE.search(msg):
        return True
    return any(term in msg for term in _NON_RETRYABLE_TERMS)


def _classify_rate_limit_error(exc: Exception) -> Tuple[bool, bool, Optional[float]]:
    """Return (is_rate_limit, is_daily_quota, retry_delay_s) for Gemini 429/quota errors."""
    msg = str(exc)
    msg_lower = msg.lower()
    is_rate_limit = (
        "429" in msg
        or "resource_exhausted" in msg_lower
        or getattr(exc, "code", None) == 429
        or getattr(exc, "status_code", None) == 429
    )
    retry_delay_s: Optional[float] = None
    match = _RETRY_DELAY_RE.search(msg)
    if match:
        try:
            retry_delay_s = float(match.group(1))
        except ValueError:
            retry_delay_s = None

    is_daily_quota = is_rate_limit and (
        "free_tier_requests" in msg_lower
        or "perday" in msg_lower
        or "per_day" in msg_lower
        or (retry_delay_s is not None and retry_delay_s > 60.0)
    )
    return is_rate_limit, is_daily_quota, retry_delay_s


def _build_thinking_config(model_name: str) -> Optional[types.ThinkingConfig]:
    """Build low-latency ThinkingConfig compatible with the selected Gemini model family."""
    m = (model_name or "").strip().lower()
    if "gemini-3" in m or "gemini-4" in m:
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    if "gemini-2.5-flash" in m:
        return types.ThinkingConfig(thinking_budget=0)
    return None


def list_gemini_models(api_key: str) -> List[Dict[str, Any]]:
    """Query Google Gemini API for available text/multimodal generation models."""
    try:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=15000))
    except TypeError:
        client = genai.Client(api_key=api_key)
    models: List[Dict[str, Any]] = []
    try:
        for model in client.models.list():
            raw_name = getattr(model, "name", "") or ""
            short_name = raw_name.replace("models/", "")
            actions = list(getattr(model, "supported_actions", None) or [])
            if "gemini" not in short_name.lower():
                continue
            if actions and "generateContent" not in actions:
                continue
            models.append(
                {
                    "id": short_name,
                    "display_name": getattr(model, "display_name", None) or short_name,
                    "supported_actions": actions,
                }
            )
        return models
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def validate_gemini_key(api_key: str, preferred_model: str = DEFAULT_GEMINI_MODEL) -> Dict[str, Any]:
    """Validate a Gemini API key via client.models.list() without exposing secrets."""
    if not api_key or not api_key.strip():
        return {"valid": False, "message": "Chave Gemini não informada.", "models": []}
    clean_key = api_key.strip()
    try:
        models = list_gemini_models(clean_key)
        ids = [m["id"] for m in models]
        if preferred_model in ids:
            recommended = preferred_model
        elif "gemini-4-hydrogen" in ids:
            recommended = "gemini-4-hydrogen"
        elif "gemini-3.8-flash" in ids:
            recommended = "gemini-3.8-flash"
        else:
            recommended = next(
                (m for m in ids if "flash" in m and "lite" not in m),
                ids[0] if ids else preferred_model,
            )
        return {
            "valid": True,
            "message": f"Chave válida ({len(models)} modelos Gemini disponíveis).",
            "models": models,
            "recommended_model": recommended,
        }
    except Exception as exc:
        return {
            "valid": False,
            "message": f"Falha ao validar chave Gemini: {mask_secrets(str(exc), extra_secrets=[clean_key])}",
            "models": [],
        }


class GeminiScoringClient:
    """Production client for semantic viral moment discovery with Google Gemini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        output_language: str = "pt-br",
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_retries: int = 2,
        fallback_models: Optional[Sequence[str]] = None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY não configurada. Informe nas Configurações ou na variável GEMINI_API_KEY."
            )
        self.model_name = model_name
        raw_fallbacks = fallback_models if fallback_models is not None else DEFAULT_FALLBACK_MODELS
        self.fallback_models: List[str] = [
            m for m in raw_fallbacks if m and m != self.model_name
        ]
        self._quota_exhausted_models: set[str] = set()
        self._unavailable_models: set[str] = set()
        self._no_thinking_models: set[str] = set()
        self._model_lock = threading.Lock()
        self.output_language = (output_language or "pt-br").lower()
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_retries = max(1, int(max_retries))
        self.last_error: Optional[str] = None

        timeout_ms = max(1000, int(self.timeout_seconds * 1000))
        http_options = types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        try:
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)
        except TypeError:
            self.client = genai.Client(api_key=self.api_key)

    def close(self) -> None:
        """Close the underlying Gemini SDK client if supported."""
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def __enter__(self) -> "GeminiScoringClient":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _build_generate_config(
        self,
        system_instruction: str,
        include_thinking: bool = True,
        model_name: Optional[str] = None,
    ) -> types.GenerateContentConfig:
        """Build GenerateContentConfig with optional low-latency thinking configuration."""
        active_model = model_name or self.model_name
        thinking_cfg = _build_thinking_config(active_model) if include_thinking else None
        kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": ViralClipsResponse,
            "temperature": 0.3,
        }
        if thinking_cfg is not None:
            kwargs["thinking_config"] = thinking_cfg
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _sanitize_candidate_cold_open(item: Dict[str, Any]) -> Dict[str, Any]:
        """Clear partial, non-finite, negative, or empty cold_open bounds on a shallow copy."""
        raw_s = item.get("cold_open_start")
        raw_e = item.get("cold_open_end")
        if raw_s is None and raw_e is None:
            return item

        sanitized = dict(item)
        invalid = raw_s is None or raw_e is None or isinstance(raw_s, bool) or isinstance(raw_e, bool)
        if not invalid:
            try:
                co_s = float(raw_s)
                co_e = float(raw_e)
                if not (math.isfinite(co_s) and math.isfinite(co_e)) or co_s < 0.0 or co_e <= co_s:
                    invalid = True
            except (TypeError, ValueError):
                invalid = True

        if invalid:
            sanitized["cold_open_start"] = None
            sanitized["cold_open_end"] = None
        return sanitized

    @staticmethod
    def _parse_structured_response(raw_text: Optional[str]) -> ViralClipsResponse:
        """Parse and validate structured JSON output returned by Gemini."""
        if not raw_text:
            logger.warning("Gemini retornou resposta vazia ou bloqueada (response.text vazio).")
            return ViralClipsResponse(window_index=0, analyzed_duration_seconds=0.0, candidates=[])

        try:
            return ViralClipsResponse.model_validate_json(raw_text.strip())
        except (ValidationError, ValueError):
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
            else:
                start_brace = cleaned.find("{")
                end_brace = cleaned.rfind("}")
                if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
                    cleaned = cleaned[start_brace : end_brace + 1]

            cleaned_str = cleaned.strip()
            try:
                return ViralClipsResponse.model_validate_json(cleaned_str)
            except ValidationError:
                payload = json.loads(cleaned_str)
                if not isinstance(payload, dict):
                    raise ValueError("Structured response JSON must be an object")
                raw_cands = payload.get("candidates")
                if not isinstance(raw_cands, list):
                    raise
                valid_cands: List[ClipCandidate] = []
                for idx, item in enumerate(raw_cands):
                    if not isinstance(item, dict):
                        logger.warning("Descartando candidato %d não-dicionário da resposta Gemini.", idx)
                        continue
                    try:
                        sanitized_item = GeminiScoringClient._sanitize_candidate_cold_open(item)
                        valid_cands.append(ClipCandidate.model_validate(sanitized_item))
                    except (ValidationError, ValueError, TypeError) as item_exc:
                        logger.warning("Descartando candidato %d inválido da janela Gemini: %s", idx, item_exc)
                try:
                    win_idx = max(0, int(payload.get("window_index") or 0))
                except (TypeError, ValueError):
                    win_idx = 0
                try:
                    win_dur = max(0.0, float(payload.get("analyzed_duration_seconds") or 0.0))
                    if not math.isfinite(win_dur):
                        win_dur = 0.0
                except (TypeError, ValueError):
                    win_dur = 0.0
                return ViralClipsResponse(
                    window_index=win_idx,
                    analyzed_duration_seconds=win_dur,
                    candidates=valid_cands,
                )

    @staticmethod
    def _build_system_instruction(
        content_type: ContentType,
        min_dur: float,
        max_dur: float,
        enable_cold_open: bool,
        lang_rule: str,
    ) -> str:
        """Build editorial system instruction tailored to live streams vs edited videos."""
        if content_type == ContentType.VIDEO:
            cold_open_rule = (
                "4. Cold Open opcional: se houver uma frase de clímax forte no meio ou fim do corte, aponte cold_open_start e cold_open_end (2-3s).\n"
                if enable_cold_open
                else "4. Cold Open desativado: mantenha cold_open_start e cold_open_end como null e foque em um gancho orgânico no início.\n"
            )
            return (
                "Você é um editor sênior e especialista em algoritmos de retenção do TikTok, YouTube Shorts e Instagram Reels.\n"
                "Sua tarefa é analisar a transcrição de um vídeo (YouTube, podcast, entrevista, aula, review ou documentário) "
                "enriquecida com métricas auxiliares de áudio e atividade de voz "
                f"e identificar cortes curtos (de {float(min_dur):.0f} a {float(max_dur):.0f} segundos) com altíssimo potencial de retenção e compartilhamento.\n"
                "Importante: vídeos editados costumam ter áudio normalizado/comprimido; portanto, priorize o valor semântico, "
                "a clareza da narrativa e a força das ideias acima de picos de volume.\n\n"
                "Critérios obrigatórios para cada corte:\n"
                "1. Gancho forte (Hook) nos primeiros 3 segundos: comece em uma frase impactante, pergunta curiosa, afirmação forte ou início natural de raciocínio.\n"
                "2. Ideia autocontida e coesa: o trecho deve fazer sentido por si só sem depender de contexto anterior, evitando cortar frases ou argumentos ao meio.\n"
                "3. Conclusão/Takeaway marcante: finalize após a entrega da resposta, insight, punchline ou desfecho.\n"
                f"{cold_open_rule}"
                "5. Quando houver capítulos listados na janela, use-os como referência de mudança de assunto e fronteira natural de corte.\n"
                "6. Respeite com precisão milimétrica os timestamps de início e fim da fala humana.\n"
                f"7. Idioma de saída: {lang_rule}"
            )

        cold_open_rule = (
            "4. Cold Open opcional: Se houver um clímax bombástico (ex: grito ou fala chave), aponte cold_open_start e cold_open_end (2-3s).\n"
            if enable_cold_open
            else "4. Cold Open desativado: mantenha cold_open_start e cold_open_end como null.\n"
        )
        return (
            "Você é um editor sênior e especialista em algoritmos de retenção do TikTok, YouTube Shorts e Instagram Reels.\n"
            "Sua tarefa é analisar a transcrição de uma live enriquecida com métricas de Hype (energia de áudio RMS e atividade de voz) "
            f"e identificar cortes curtos (de {float(min_dur):.0f} a {float(max_dur):.0f} segundos) com altíssimo potencial de viralização.\n\n"
            "Critérios obrigatórios para cada corte:\n"
            "1. Gancho forte (Hook) nos primeiros 3 segundos para reter o usuário que está rolando o feed.\n"
            "2. Desenvolvimento coeso e sem interrupções desconexas.\n"
            "3. Conclusão/Clímax com punchline ou desfecho marcante.\n"
            f"{cold_open_rule}"
            "5. Respeite com precisão milimétrica os timestamps de início e fim da fala humana.\n"
            f"6. Idioma de saída: {lang_rule}"
        )

    def _call_gemini_structured(
        self,
        prompt: str,
        model_override: Optional[str] = None,
        duration_target: Optional[Tuple[float, float]] = None,
        content_type: ContentType = ContentType.LIVE,
        enable_cold_open: bool = True,
    ) -> ViralClipsResponse:
        """Call Gemini API with bounded retries and strict HTTP timeout."""
        active_model = model_override or self.model_name
        min_dur, max_dur = duration_target if duration_target is not None else (20.0, 65.0)
        lang_rule = OUTPUT_LANGUAGE_INSTRUCTIONS.get(
            self.output_language,
            f"Escreva `suggested_title_overlay`, `caption_text`, `hashtags` e `reasoning` no idioma '{self.output_language}'.",
        )
        system_instruction = self._build_system_instruction(
            content_type=content_type,
            min_dur=min_dur,
            max_dur=max_dur,
            enable_cold_open=enable_cold_open,
            lang_rule=lang_rule,
        )

        with self._model_lock:
            no_thinking = active_model in getattr(self, "_no_thinking_models", set())
        use_thinking = (_build_thinking_config(active_model) is not None) and not no_thinking
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=self._build_generate_config(
                        system_instruction=system_instruction,
                        include_thinking=use_thinking,
                        model_name=active_model,
                    ),
                )
                raw_text = getattr(response, "text", None)
                if not raw_text:
                    prompt_feedback = getattr(response, "prompt_feedback", None)
                    cands = getattr(response, "candidates", None) or []
                    finish_reason = getattr(cands[0], "finish_reason", None) if cands else None
                    logger.warning(
                        "Gemini (%s) retornou resposta vazia (finish_reason=%s, prompt_feedback=%s).",
                        active_model,
                        finish_reason,
                        prompt_feedback,
                    )
                return self._parse_structured_response(raw_text)
            except Exception as exc:
                last_exc = exc
                if use_thinking and "thinking" in str(exc).lower() and _is_non_retryable_gemini_error(exc):
                    logger.info(
                        "Modelo '%s' rejeitou thinking_config; repetindo sem thinking_config.",
                        active_model,
                    )
                    use_thinking = False
                    with self._model_lock:
                        if not hasattr(self, "_no_thinking_models"):
                            self._no_thinking_models = set()
                        self._no_thinking_models.add(active_model)
                    try:
                        response = self.client.models.generate_content(
                            model=active_model,
                            contents=prompt,
                            config=self._build_generate_config(
                                system_instruction=system_instruction,
                                include_thinking=False,
                                model_name=active_model,
                            ),
                        )
                        raw_text = getattr(response, "text", None)
                        if not raw_text:
                            prompt_feedback = getattr(response, "prompt_feedback", None)
                            cands = getattr(response, "candidates", None) or []
                            finish_reason = getattr(cands[0], "finish_reason", None) if cands else None
                            logger.warning(
                                "Gemini (%s) retornou resposta vazia (finish_reason=%s, prompt_feedback=%s).",
                                active_model,
                                finish_reason,
                                prompt_feedback,
                            )
                        return self._parse_structured_response(raw_text)
                    except Exception as retry_exc:
                        exc = retry_exc
                        last_exc = retry_exc

                if _is_non_retryable_gemini_error(exc):
                    raise exc

                is_429, is_daily, retry_delay = _classify_rate_limit_error(exc)
                if is_daily:
                    with self._model_lock:
                        self._quota_exhausted_models.add(active_model)
                    raise exc

                if attempt < self.max_retries - 1:
                    if is_429 and retry_delay is not None:
                        delay = min(15.0, max(2.0, retry_delay))
                    else:
                        delay = min(8.0, 2.0 * (2**attempt))
                    time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _select_top_windows(
        self,
        windows: List[Tuple[int, float, float]],
        words: List[TranscriptionWord],
        signals: List[NormalizedSignalPoint],
        max_windows: int,
        content_type: ContentType = ContentType.LIVE,
        chapters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[int, float, float]]:
        """Rank sliding windows by local acoustic/VAD hype + speech density and pick Top-K."""
        if len(windows) <= max_windows:
            return windows

        word_bounds = sorted((float(w.start), float(w.end)) for w in words)
        word_starts = [wb[0] for wb in word_bounds]

        sig_pairs = sorted((float(s.timestamp), float(s.composite_hype_score)) for s in signals)
        sig_times = [sp[0] for sp in sig_pairs]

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

        is_video_mode = content_type == ContentType.VIDEO
        adj_penalty_val = 0.15 if is_video_mode else 0.08

        scored: List[Tuple[int, float, float, float]] = []
        for w_idx, w_start, w_end in windows:
            # Count words intersecting [w_start, w_end]
            right_w = bisect_right(word_starts, w_end)
            left_w = max(0, bisect_left(word_starts, w_start - 30.0))
            word_count = sum(
                1
                for ws, we in word_bounds[left_w:right_w]
                if we >= w_start and ws <= w_end
            )

            s_lo = bisect_left(sig_times, w_start)
            s_hi = bisect_right(sig_times, w_end)
            hypes = [max(0.0, min(1.0, sig_pairs[i][1])) for i in range(s_lo, s_hi)]

            if hypes:
                h_sorted = sorted(hypes)
                p95_idx = min(len(h_sorted) - 1, int(0.95 * (len(h_sorted) - 1)))
                peak_hype = 0.6 * h_sorted[-1] + 0.4 * h_sorted[p95_idx]
                mean_hype = sum(h_sorted) / len(h_sorted)
            else:
                peak_hype = 0.0
                mean_hype = 0.0

            if word_count == 0:
                score = -1.0
            elif word_count < 5:
                score = -0.5 + (0.05 * word_count) + (0.10 * peak_hype)
            elif is_video_mode:
                density = min(1.0, word_count / 400.0)
                chapter_bonus = 1.0 if any(w_start <= cs <= w_end for cs in chapter_starts) else 0.0
                score = (0.30 * peak_hype) + (0.25 * mean_hype) + (0.35 * density) + (0.10 * chapter_bonus)
            else:
                density = min(1.0, word_count / 400.0)
                score = (0.65 * peak_hype) + (0.25 * mean_hype) + (0.10 * density)

            scored.append((w_idx, w_start, w_end, score))

        remaining = list(scored)
        chosen: List[Tuple[int, float, float]] = []
        chosen_indices: set[int] = set()

        while remaining and len(chosen) < max_windows:
            best_pos = 0
            best_eff = float("-inf")
            for pos, (w_idx, _ws, _we, base_score) in enumerate(remaining):
                adjacent_penalty = adj_penalty_val if any(abs(w_idx - ci) == 1 for ci in chosen_indices) else 0.0
                eff = base_score - adjacent_penalty
                if eff > best_eff:
                    best_eff = eff
                    best_pos = pos

            w_idx, w_start, w_end, _ = remaining.pop(best_pos)
            chosen.append((w_idx, w_start, w_end))
            chosen_indices.add(w_idx)

        chosen.sort(key=lambda item: item[1])
        return chosen

    def _analyze_single_window(
        self,
        window_idx: int,
        window_start: float,
        window_end: float,
        words: List[TranscriptionWord],
        signals: List[NormalizedSignalPoint],
        preset: CreatorPreset,
        media_duration: Optional[float] = None,
        video_title: Optional[str] = None,
        chapters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ClipCandidate]:
        """Score a single time window via Gemini and sanitize returned clip bounds."""
        min_target = float(preset.duration_target[0])
        max_target = float(preset.duration_target[1])
        base_min_allowed = max(10.0, min_target * 0.75)
        eff_media_dur = (
            float(media_duration)
            if (
                media_duration is not None
                and math.isfinite(float(media_duration))
                and float(media_duration) > 0.0
            )
            else None
        )
        if eff_media_dur is not None and eff_media_dur < max(min_target, base_min_allowed):
            eff_max_target = max(1.0, min(max_target, eff_media_dur))
            eff_min_target = max(1.0, min(min_target, eff_media_dur * 0.65))
            min_allowed = (
                max(3.0, min(base_min_allowed, eff_media_dur * 0.50))
                if eff_media_dur >= 3.0
                else max(1.0, eff_media_dur * 0.50)
            )
            max_allowed = min(180.0, max(eff_max_target * 1.15, eff_media_dur))
        else:
            eff_min_target = min_target
            eff_max_target = max_target
            min_allowed = base_min_allowed
            max_allowed = min(180.0, max_target * 1.15)
        if max_allowed < min_allowed:
            max_allowed = min_allowed

        if not any(w.end >= window_start and w.start <= window_end for w in words):
            return []

        window_text = build_window_prompt_text(words, signals, window_start, window_end)
        is_video_mode = preset.content_type == ContentType.VIDEO
        profile_line = (
            f"Perfil Editorial: {preset.name} (Vídeo / {preset.platform.value})\n"
            if is_video_mode
            else f"Canal/Streamer: {preset.name} ({preset.platform.value})\n"
        )
        clean_title = (video_title or "").strip()
        title_line = f"Título do Vídeo: {clean_title}\n" if clean_title else ""

        chapter_lines: List[str] = []
        if chapters:
            for ch in chapters:
                if not isinstance(ch, dict):
                    continue
                try:
                    ch_s = float(ch.get("start_time"))
                    ch_e = float(ch.get("end_time"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(ch_s) and math.isfinite(ch_e)) or ch_e < window_start or ch_s > window_end:
                    continue
                ch_title = str(ch.get("title") or "").strip()
                if ch_title:
                    chapter_lines.append(f"- [{ch_s:.1f}s -> {ch_e:.1f}s] {ch_title}")
        chapter_block = (
            "Capítulos nesta janela:\n" + "\n".join(chapter_lines) + "\n\n"
            if chapter_lines
            else ""
        )

        prompt = (
            f"{profile_line}"
            f"{title_line}"
            f"Nicho: {preset.niche}\n"
            f"Foco do Criador: {preset.focus_prompt}\n"
            f"Duração Alvo do Short: {eff_min_target:.0f}s a {eff_max_target:.0f}s "
            f"(faixa aceita: {min_allowed:.0f}s a {max_allowed:.0f}s)\n"
            f"Janela de Análise: [{window_start:.1f}s até {window_end:.1f}s]\n\n"
            f"{chapter_block}"
            f"Transcrição e Sinais de Hype:\n{window_text}\n\n"
            f"Identifique os momentos virais com duração entre {eff_min_target:.0f}s e {eff_max_target:.0f}s "
            f"que atendem à pontuação mínima de {preset.min_virality_score}/100."
        )
        candidate_models = [self.model_name] + list(self.fallback_models)
        with self._model_lock:
            unavailable = getattr(self, "_unavailable_models", set())
            available_models = [
                m
                for m in candidate_models
                if m not in self._quota_exhausted_models and m not in unavailable
            ]
        if not available_models:
            raise GeminiScoringError(
                f"Cota diária esgotada ou modelos indisponíveis no Gemini ({', '.join(candidate_models)})."
            )

        try:
            call_params = inspect.signature(self._call_gemini_structured).parameters
        except (TypeError, ValueError):
            call_params = {}

        response: Optional[ViralClipsResponse] = None
        last_exc: Optional[Exception] = None
        for idx, candidate_model in enumerate(available_models):
            with self._model_lock:
                unavailable = getattr(self, "_unavailable_models", set())
                if candidate_model in self._quota_exhausted_models or candidate_model in unavailable:
                    continue
            try:
                call_kwargs: Dict[str, Any] = {}
                accepts_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in call_params.values()
                )
                if candidate_model != self.model_name and (accepts_varkw or "model_override" in call_params):
                    call_kwargs["model_override"] = candidate_model
                if accepts_varkw or "duration_target" in call_params:
                    call_kwargs["duration_target"] = (eff_min_target, eff_max_target)
                if accepts_varkw or "content_type" in call_params:
                    call_kwargs["content_type"] = preset.content_type
                if accepts_varkw or "enable_cold_open" in call_params:
                    call_kwargs["enable_cold_open"] = bool(preset.enable_cold_open)
                response = self._call_gemini_structured(prompt, **call_kwargs)
                break
            except Exception as exc:
                last_exc = exc
                is_429, _is_daily, _delay = _classify_rate_limit_error(exc)
                code_val = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                msg_low = str(exc).lower()
                is_auth_err = (
                    (isinstance(code_val, int) and code_val in (401, 403))
                    or "api_key_invalid" in msg_low
                    or "api key not valid" in msg_low
                    or "api key expired" in msg_low
                    or "unauthenticated" in msg_low
                    or "permission_denied" in msg_low
                )
                is_not_found = (
                    (isinstance(code_val, int) and code_val == 404)
                    or (
                        bool(re.search(r"\b404\b", msg_low))
                        and ("not found" in msg_low or "not_found" in msg_low)
                    )
                )
                if is_not_found:
                    with self._model_lock:
                        if not hasattr(self, "_unavailable_models"):
                            self._unavailable_models = set()
                        self._unavailable_models.add(candidate_model)
                is_fallback_eligible = is_429 or (not is_auth_err and (
                    (isinstance(code_val, int) and code_val in (400, 404, 500, 502, 503, 504))
                    or any(tok in msg_low for tok in ("404", "400", "500", "502", "503", "504", "timeout", "timed out"))
                    or isinstance(exc, (TimeoutError, json.JSONDecodeError, ValidationError, ValueError, OSError))
                ))
                if is_fallback_eligible:
                    with self._model_lock:
                        unavailable = getattr(self, "_unavailable_models", set())
                        next_model = next(
                            (
                                m
                                for m in available_models[idx + 1 :]
                                if m not in self._quota_exhausted_models and m not in unavailable
                            ),
                            None,
                        )
                    if next_model is not None:
                        logger.warning(
                            "Falha em '%s' na janela %d (%s); alternando automaticamente para fallback '%s'.",
                            candidate_model,
                            window_idx,
                            type(exc).__name__,
                            next_model,
                        )
                        continue
                raise

        if response is None:
            if last_exc is not None:
                raise last_exc
            raise GeminiScoringError(
                f"Cota diária esgotada em todos os modelos Gemini configurados ({', '.join(candidate_models)})."
            )

        valid: List[ClipCandidate] = []
        for cand in response.candidates:
            cand.start_time = max(window_start, cand.start_time)
            cand.end_time = min(window_end, cand.end_time)
            if not preset.enable_cold_open:
                cand.cold_open_start = None
                cand.cold_open_end = None
            co_s = cand.cold_open_start
            co_e = cand.cold_open_end
            if co_s is not None or co_e is not None:
                if (
                    co_s is None
                    or co_e is None
                    or not (math.isfinite(float(co_s)) and math.isfinite(float(co_e)))
                    or float(co_s) < cand.start_time
                    or float(co_e) > cand.end_time
                    or not (0.5 <= (float(co_e) - float(co_s)) <= 5.0)
                ):
                    cand.cold_open_start = None
                    cand.cold_open_end = None
            if cand.virality_score >= preset.min_virality_score and min_allowed <= cand.duration <= max_allowed:
                valid.append(cand)
        return valid

    def analyze_stream(
        self,
        words: List[TranscriptionWord],
        signals: List[NormalizedSignalPoint],
        preset: CreatorPreset,
        window_duration: float = 900.0,
        overlap_duration: float = 180.0,
        max_clips: int = 5,
        on_progress: Optional[Callable[[float, str], None]] = None,
        raise_on_total_failure: bool = False,
        max_windows: Optional[int] = None,
        max_workers: int = 3,
        media_duration: Optional[float] = None,
        video_title: Optional[str] = None,
        chapters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ClipCandidate]:
        """Analyze stream windows in parallel (Top-K prioritized) and return deduplicated candidates."""
        if not words:
            return []

        self.last_error = None
        last_word_end = max(w.end for w in words)
        signal_end = max((s.timestamp for s in signals), default=0.0)
        if media_duration is not None and math.isfinite(float(media_duration)) and float(media_duration) > 0.0:
            total_duration = max(float(media_duration), last_word_end)
        else:
            total_duration = max(last_word_end, signal_end)
        step = max(60.0, window_duration - overlap_duration)

        raw_windows: List[Tuple[int, float, float]] = []
        window_start = 0.0
        window_idx = 0
        while window_start < total_duration:
            window_end = min(total_duration, window_start + window_duration)
            raw_windows.append((window_idx, window_start, window_end))
            if window_end >= total_duration:
                break
            window_start += step
            window_idx += 1

        if not raw_windows:
            return []

        effective_max_windows = (
            max(1, int(max_windows))
            if max_windows is not None
            else max(4, int(max_clips) * 2)
        )
        selected_windows = self._select_top_windows(
            raw_windows,
            words,
            signals,
            effective_max_windows,
            content_type=preset.content_type,
            chapters=chapters,
        )
        total_windows = len(selected_windows)

        if on_progress:
            try:
                on_progress(
                    0.05,
                    (
                        f"Analisando {total_windows} janela(s) prioritárias de {len(raw_windows)} "
                        f"com Gemini ({self.model_name})..."
                    ),
                )
            except Exception:
                pass

        all_candidates: List[ClipCandidate] = []
        failed_windows = 0
        completed_count = 0
        state_lock = threading.Lock()
        workers = max(1, min(int(max_workers), total_windows))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(
                    self._analyze_single_window,
                    w_idx,
                    w_start,
                    w_end,
                    words,
                    signals,
                    preset,
                    media_duration=total_duration,
                    video_title=video_title,
                    chapters=chapters,
                ): (pos, w_idx, w_start, w_end)
                for pos, (w_idx, w_start, w_end) in enumerate(selected_windows)
            }

            for future in as_completed(future_map):
                _pos, w_idx, w_start, w_end = future_map[future]
                try:
                    cands = future.result()
                    with state_lock:
                        all_candidates.extend(cands)
                        completed_count += 1
                        ratio = min(0.95, max(0.05, completed_count / max(1, total_windows)))
                    if on_progress:
                        try:
                            on_progress(
                                ratio,
                                (
                                    f"Janela {completed_count}/{total_windows} concluída "
                                    f"({w_start:.0f}s–{w_end:.0f}s, {len(cands)} candidato(s))."
                                ),
                            )
                        except Exception:
                            pass
                except Exception as exc:
                    masked_err = mask_secrets(str(exc), extra_secrets=[self.api_key] if self.api_key else None)
                    with state_lock:
                        failed_windows += 1
                        completed_count += 1
                        self.last_error = masked_err
                        ratio = min(0.95, max(0.05, completed_count / max(1, total_windows)))
                    logger.warning("Window %d scoring error: %s", w_idx, masked_err)
                    if on_progress:
                        try:
                            on_progress(
                                ratio,
                                f"Janela {completed_count}/{total_windows} falhou ({w_start:.0f}s–{w_end:.0f}s): {masked_err}",
                            )
                        except Exception:
                            pass

        if total_windows > 0 and failed_windows == total_windows:
            msg = (
                f"Falha em todas as {total_windows} janelas de análise no Gemini ({self.model_name}): "
                f"{self.last_error or 'erro desconhecido'}. Verifique sua chave ou cota."
            )
            logger.warning(msg)
            if raise_on_total_failure:
                raise GeminiScoringError(msg)

        # Deduplicate overlapping clips across windows
        merge_max_duration = min(180.0, max(65.0, float(preset.duration_target[1]) * 1.15))
        merged = merge_overlapping_clips(
            all_candidates,
            iou_threshold=0.40,
            max_duration=merge_max_duration,
        )

        # Sort by virality score descending and take top N
        ranked = sorted(merged, key=lambda c: c.virality_score, reverse=True)
        return ranked[:max_clips]
