"""Hardware-accelerated FFmpeg H.264 encoder discovery, probing, and fallback helpers."""

import logging
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from src.core.config import discover_ffmpeg
from src.core.security import sanitized_subprocess_env

logger = logging.getLogger(__name__)

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

HW_ENCODERS: Tuple[str, ...] = ("h264_nvenc", "h264_amf", "h264_qsv")
VALID_ENCODER_PREFS: Tuple[str, ...] = ("auto", "h264_nvenc", "h264_amf", "h264_qsv", "libx264")

BT709_COLOR_ARGS: Tuple[str, ...] = (
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
)
_NVENC_AQ_FLAGS: Tuple[str, ...] = ("-spatial-aq", "1", "-temporal-aq", "1")

_ENCODER_STATIC_FLAGS: Dict[str, List[str]] = {
    "h264_nvenc": [
        "-c:v", "h264_nvenc",
        "-preset", "p4",
        "-rc", "vbr",
        "-cq", "20",
        "-b:v", "0",
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        *BT709_COLOR_ARGS,
    ],
    "h264_amf": [
        "-c:v", "h264_amf",
        "-quality", "balanced",
        "-rc", "cqp",
        "-qp_i", "20",
        "-qp_p", "20",
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        *BT709_COLOR_ARGS,
    ],
    "h264_qsv": [
        "-c:v", "h264_qsv",
        "-preset", "medium",
        "-global_quality", "20",
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        *BT709_COLOR_ARGS,
    ],
}

_ENCODER_CACHE_LOCK = threading.Lock()
_PROBE_LOCK = threading.Lock()
_ENCODER_CACHE: Dict[str, Dict[str, Any]] = {}
_NVENC_AQ_SUPPORT: Dict[str, bool] = {}
_TIMEOUT_CACHE_TTL_S: float = 120.0
_PROBE_STATE = threading.local()
HW_ENCODE_SEMAPHORE = threading.BoundedSemaphore(2)


def _get_cached_encoders(cache_key: str) -> Optional[Dict[str, Any]]:
    """Return cached encoder discovery result if present and not expired (caller holds _ENCODER_CACHE_LOCK)."""
    cached = _ENCODER_CACHE.get(cache_key)
    if cached is None:
        return None
    expires_at = cached.get("_expires_at")
    if expires_at is not None and time.monotonic() >= expires_at:
        _ENCODER_CACHE.pop(cache_key, None)
        return None
    return {
        "available": list(cached["available"]),
        "recommended": cached["recommended"],
        "gpu_accelerated": cached["gpu_accelerated"],
    }


def clear_encoder_cache() -> None:
    """Clear cached FFmpeg hardware encoder probe results."""
    with _ENCODER_CACHE_LOCK:
        _ENCODER_CACHE.clear()
        _NVENC_AQ_SUPPORT.clear()


def _run_encoder_probe(
    ffmpeg_bin: str,
    enc_args: List[str],
    encoder: str,
    timeout: int = 8,
) -> Tuple[bool, bool]:
    """Run a single FFmpeg encoder init probe, returning ``(ok, timed_out)``."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-v", "error",
        "-f", "lavfi",
        "-i", "color=c=black:s=256x256:r=25:d=0.08",
        *enc_args,
        "-f", "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        return (res.returncode == 0, False)
    except subprocess.TimeoutExpired:
        _PROBE_STATE.timed_out = True
        logger.warning("Probe do encoder '%s' atingiu timeout (%ds).", encoder, timeout)
        return (False, True)
    except Exception:
        return (False, False)


def _probe_single_encoder(ffmpeg_bin: str, encoder: str, timeout: int = 8) -> bool:
    """Verify whether an FFmpeg encoder actually initializes on the host hardware."""
    cache_key = str(ffmpeg_bin or "")
    if (encoder or "").strip().lower() == "h264_nvenc":
        ok_aq, timed_out = _run_encoder_probe(
            ffmpeg_bin,
            build_video_encoder_args("h264_nvenc", nvenc_aq=True),
            encoder,
            timeout=timeout,
        )
        if ok_aq:
            with _ENCODER_CACHE_LOCK:
                _NVENC_AQ_SUPPORT[cache_key] = True
            return True
        if timed_out:
            return False
        ok_no_aq, _ = _run_encoder_probe(
            ffmpeg_bin,
            build_video_encoder_args("h264_nvenc", nvenc_aq=False),
            encoder,
            timeout=timeout,
        )
        if ok_no_aq:
            with _ENCODER_CACHE_LOCK:
                _NVENC_AQ_SUPPORT[cache_key] = False
            logger.info("NVENC inicializou sem -spatial-aq/-temporal-aq; usando fallback limpo sem AQ.")
            return True
        return False

    ok, _ = _run_encoder_probe(
        ffmpeg_bin,
        build_video_encoder_args(encoder),
        encoder,
        timeout=timeout,
    )
    return ok


def discover_hw_encoders(
    ffmpeg_path: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Detect runtime-working H.264 encoders (NVENC, AMF, QSV, and libx264 fallback)."""
    ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
    cache_key = str(ffmpeg_bin or "")

    with _ENCODER_CACHE_LOCK:
        if not force_refresh:
            cached_result = _get_cached_encoders(cache_key)
            if cached_result is not None:
                return cached_result

    if not ffmpeg_bin:
        return {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False}

    with _PROBE_LOCK:
        with _ENCODER_CACHE_LOCK:
            if not force_refresh:
                cached_result = _get_cached_encoders(cache_key)
                if cached_result is not None:
                    return cached_result

        _PROBE_STATE.timed_out = False
        available: List[str] = []
        for enc in HW_ENCODERS:
            if _probe_single_encoder(ffmpeg_bin, enc):
                available.append(enc)
        available.append("libx264")

        recommended = available[0]
        timed_out = bool(getattr(_PROBE_STATE, "timed_out", False))
        expires_at = (
            (time.monotonic() + _TIMEOUT_CACHE_TTL_S)
            if (timed_out and recommended == "libx264")
            else None
        )
        with _ENCODER_CACHE_LOCK:
            nvenc_aq_ok = _NVENC_AQ_SUPPORT.get(cache_key, True)
        result = {
            "available": available,
            "recommended": recommended,
            "gpu_accelerated": recommended != "libx264",
            "_nvenc_aq": nvenc_aq_ok,
            "_expires_at": expires_at,
        }

        with _ENCODER_CACHE_LOCK:
            _ENCODER_CACHE[cache_key] = result

    return {
        "available": list(available),
        "recommended": recommended,
        "gpu_accelerated": recommended != "libx264",
    }


def build_video_encoder_args(
    encoder: str,
    threads: int = 2,
    nvenc_aq: bool = True,
) -> List[str]:
    """Return FFmpeg video encoding flags for the selected encoder."""
    clean = (encoder or "libx264").strip().lower()
    if clean in _ENCODER_STATIC_FLAGS:
        args = list(_ENCODER_STATIC_FLAGS[clean])
        if clean == "h264_nvenc" and nvenc_aq:
            args.extend(_NVENC_AQ_FLAGS)
        return args
    return [
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-threads", str(max(1, int(threads))),
        "-crf", "20",
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        *BT709_COLOR_ARGS,
    ]


def resolve_encoder_args(
    preferred: str = "auto",
    threads: int = 2,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[str, List[str]]:
    """Resolve the active H.264 encoder and its FFmpeg CLI flags."""
    pref = (preferred or "auto").strip().lower()
    if pref not in VALID_ENCODER_PREFS:
        pref = "auto"

    if pref == "libx264":
        return "libx264", build_video_encoder_args("libx264", threads=threads)

    info = discover_hw_encoders(ffmpeg_path=ffmpeg_path)
    available = info["available"]
    if pref == "auto":
        chosen = info["recommended"]
    elif pref in available:
        chosen = pref
    else:
        logger.warning(
            "Encoder '%s' indisponível no host (disponíveis: %s); usando fallback.",
            pref,
            ", ".join(available),
        )
        chosen = "libx264"

    nvenc_aq = True
    if chosen == "h264_nvenc":
        ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
        cache_key = str(ffmpeg_bin or "")
        with _ENCODER_CACHE_LOCK:
            cached = _ENCODER_CACHE.get(cache_key)
            if cached is not None and "_nvenc_aq" in cached:
                nvenc_aq = bool(cached["_nvenc_aq"])
            elif cache_key in _NVENC_AQ_SUPPORT:
                nvenc_aq = bool(_NVENC_AQ_SUPPORT[cache_key])

    return chosen, build_video_encoder_args(chosen, threads=threads, nvenc_aq=nvenc_aq)
