"""yt-dlp Video & Audio Ingestor for AutoClip.

Handles metadata querying, surgical audio-only extraction (AAC / M4A),
anti-bot player client spoofing, Tenacity exponential retries,
and strict ffprobe container validation.
"""

from dataclasses import dataclass
import glob
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import urlparse
from urllib.request import url2pathname

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.core.config import discover_ffmpeg, discover_js_runtime
from src.core.fsm import atomic_replace_with_retry, atomic_write_json
from src.core.models import AudioMetadata
from src.core.security import is_unc_path, mask_secrets, sanitized_subprocess_env
from src.ingestors.heatmap_extractor import extract_youtube_heatmap

logger = logging.getLogger(__name__)

# Attempt default yt-dlp web/tv + JS extraction first; only force legacy player_client on fallback.
CLIENT_ROTATION: List[Optional[str]] = [None, "web_creator", "ios"]
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _resolve_ffmpeg_bins(configured_ffmpeg: Optional[str] = None) -> tuple[str, str]:
    ff, fp = discover_ffmpeg(configured_ffmpeg)
    return (ff or "ffmpeg", fp or "ffprobe")


def resolve_local_file_path(source: str) -> Optional[Path]:
    """Resolve a local path or file:// URI into an existing local Path, or return None."""
    raw = (source or "").strip()
    if not raw or "\x00" in raw:
        return None
    if raw.lower().startswith("file://"):
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "file":
            return None
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            return None
        converted = url2pathname(parsed.path)
        if not converted or "\x00" in converted or is_unc_path(converted):
            return None
        candidate = Path(converted)
        if is_unc_path(str(candidate)):
            return None
        try:
            resolved = candidate.resolve()
            if is_unc_path(str(resolved)):
                return None
            return resolved if resolved.is_file() else None
        except OSError:
            return None
    if is_unc_path(raw):
        return None
    parsed_plain = urlparse(raw)
    if parsed_plain.scheme and len(parsed_plain.scheme) > 1:
        return None
    candidate = Path(raw)
    if is_unc_path(str(candidate)):
        return None
    try:
        resolved = candidate.resolve()
        if is_unc_path(str(resolved)):
            return None
        return resolved if resolved.is_file() else None
    except OSError:
        return None


_COOKIES_BROWSER_RE = re.compile(
    r"^(?P<name>[^+:]+)"
    r"(?:\s*\+\s*(?P<keyring>[^:]+))?"
    r"(?:\s*:\s*(?!:)(?P<profile>.+?))?"
    r"(?:\s*::\s*(?P<container>.+))?$"
)


def _parse_cookies_from_browser(
    raw: str,
) -> Optional[tuple[str, Optional[str], Optional[str], Optional[str]]]:
    """Parse ``BROWSER[+KEYRING][:PROFILE][::CONTAINER]`` into yt-dlp's 4-tuple."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    m = _COOKIES_BROWSER_RE.fullmatch(cleaned)
    if m is None:
        return (cleaned.lower(), None, None, None)
    browser_name = m.group("name").strip().lower()
    keyring_raw = m.group("keyring")
    profile_raw = m.group("profile")
    container_raw = m.group("container")
    keyring = keyring_raw.strip().upper() if keyring_raw else None
    profile = profile_raw.strip() if profile_raw else None
    container = container_raw.strip() if container_raw else None
    return (browser_name, profile, keyring, container)


def _is_attached_pic_stream(stream: Any) -> bool:
    """Return True if an ffprobe stream dict represents embedded cover art."""
    if not isinstance(stream, dict):
        return False
    disp = stream.get("disposition")
    if isinstance(disp, dict):
        try:
            return int(disp.get("attached_pic") or 0) == 1
        except (TypeError, ValueError):
            return False
    return False


def _validate_remote_http_url(url: str) -> None:
    """Validate that a remote media URL uses http(s) and specifies a network host."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise IngestionError(f"URL inválida ou esquema não suportado: {mask_secrets(url)}")


def _build_base_ydl_opts(
    configured_ffmpeg: Optional[str] = None,
    client: Optional[str] = None,
    use_remote_ejs: bool = False,
) -> Dict[str, Any]:
    """Construct base yt-dlp options using discovered FFmpeg, JS runtime, and optional fallback client."""
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "external_downloader_args": {"ffmpeg_i": ["-rw_timeout", "30000000"]},
    }
    ffmpeg_bin, _ = discover_ffmpeg(configured_ffmpeg)
    if ffmpeg_bin and Path(ffmpeg_bin).is_file():
        opts["ffmpeg_location"] = str(Path(ffmpeg_bin).parent)

    js_name, js_path = discover_js_runtime()
    if js_name and js_path:
        opts["js_runtimes"] = {js_name: {"path": js_path}}

    if client:
        opts["extractor_args"] = {"youtube": {"player_client": [client]}}
    if use_remote_ejs:
        opts["remote_components"] = ["ejs:github"]

    cookies_file = (os.getenv("AUTOCLIP_COOKIES_FILE") or "").strip()
    if cookies_file and Path(cookies_file).is_file():
        opts["cookiefile"] = cookies_file
    cookies_browser = (os.getenv("AUTOCLIP_COOKIES_FROM_BROWSER") or "").strip()
    if cookies_browser:
        parsed_cookies = _parse_cookies_from_browser(cookies_browser)
        if parsed_cookies is not None:
            opts["cookiesfrombrowser"] = parsed_cookies
    return opts


def get_ytdlp_command() -> List[str]:
    """Locate a standalone yt-dlp executable if explicitly installed on the host."""
    exe_names = ("yt-dlp.exe", "yt-dlp") if sys.platform == "win32" else ("yt-dlp",)
    for name in exe_names:
        venv_bin = Path(sys.executable).parent / name
        if venv_bin.is_file() and (sys.platform == "win32" or os.access(venv_bin, os.X_OK)):
            return [str(venv_bin)]
    which_bin = shutil.which("yt-dlp")
    if which_bin:
        return [which_bin]
    if getattr(sys, "frozen", False):
        raise IngestionError(
            "Binário externo 'yt-dlp' não encontrado (modo standalone executa yt_dlp em processo)."
        )
    return [sys.executable, "-m", "yt_dlp"]


# ============================================================================
# Exceptions
# ============================================================================

class IngestionError(Exception):
    """Base exception for all video ingestion and downloading failures."""
    pass


class VideoNotFoundError(IngestionError):
    """Raised when video does not exist, has been removed, or is set to private."""
    pass


class RateLimitOrForbiddenError(IngestionError):
    """Raised on HTTP 429 (Too Many Requests), 403 (Forbidden), or bot detection."""
    pass


class _RetryableExtractionError(IngestionError):
    """Internal retryable extraction error (SABR/format/EJS/transient network)."""
    pass


_YTDLP_PREFIX_RE = re.compile(
    r"^\s*(?:error:\s*)?(?:\[[^\]]+\]\s*[^:\r\n]{1,120}:\s*)+",
    re.IGNORECASE,
)
_RATE_LIMIT_RE = re.compile(
    r"\bhttp error (?:403|429)\b|"
    r"\b(?:403|429)\s+(?:forbidden|too many requests)\b|"
    r"\bforbidden\b|too many requests|sign in",
    re.IGNORECASE,
)
_RETRYABLE_WORD_RE = re.compile(r"\b(?:ejs|sabr)\b", re.IGNORECASE)
_HTTP_5XX_RE = re.compile(r"\bhttp error 5\d{2}\b|\b50[0234]\b", re.IGNORECASE)


def _classify_ytdlp_error(err: Exception, client_label: str, fallback_cls: type[IngestionError]) -> IngestionError:
    """Classify yt-dlp DownloadError into fatal vs retryable AutoClip ingestion exceptions."""
    safe_err = mask_secrets(str(err))
    err_msg = _YTDLP_PREFIX_RE.sub("", safe_err).lower()

    if "http error 5" in err_msg or _HTTP_5XX_RE.search(err_msg):
        logger.warning("Transient HTTP 5xx error with client '%s', retrying: %s", client_label, safe_err)
        return _RetryableExtractionError(f"Transient HTTP 5xx error ({client_label}): {safe_err}")

    if _RATE_LIMIT_RE.search(err_msg):
        logger.warning(
            "Encountered rate limit or forbidden with client '%s', rotating...",
            client_label,
        )
        return RateLimitOrForbiddenError(f"HTTP 429/403 with client {client_label}: {safe_err}")

    retryable_format_terms = (
        "requested format is not available",
        "format is not available",
        "only images are available",
        "reload the page",
        "the page needs to be reloaded",
        "signature extraction failed",
        "nsig extraction failed",
    )
    if any(term in err_msg for term in retryable_format_terms) or _RETRYABLE_WORD_RE.search(err_msg):
        logger.warning(
            "Encountered format/SABR/EJS error with client '%s', retrying with fallback: %s",
            client_label,
            safe_err,
        )
        return _RetryableExtractionError(f"Format/client error ({client_label}): {safe_err}")

    fatal_terms = (
        "video unavailable",
        "video is unavailable",
        "this video is unavailable",
        "video not found",
        "this video is not available",
        "video does not exist",
        "no longer available",
        "private",
        "removed",
        "deleted",
        "copyright",
        "members-only",
    )
    if any(term in err_msg for term in fatal_terms):
        return VideoNotFoundError(f"Video not found or unavailable: {safe_err}")

    transient_terms = (
        "timed out",
        "timeout",
        "connection",
        "ssl",
        "temporary failure",
        "http error 5",
        "remote end closed",
        "downloaded file is empty",
        "winerror 32",
        "unable to rename file",
        "being used by another process",
        "já está sendo usado por outro processo",
    )
    if any(term in err_msg for term in transient_terms):
        logger.warning("Transient network error with client '%s', retrying: %s", client_label, safe_err)
        return _RetryableExtractionError(f"Transient network error ({client_label}): {safe_err}")

    return fallback_cls(f"yt-dlp failed: {safe_err}")


class AudioExtractionError(IngestionError):
    """Raised when audio download or stream extraction fails."""
    pass


class CorruptedAudioError(IngestionError):
    """Raised when extracted audio is truncated, missing streams, or unplayable."""
    pass


def _safe_float_ffprobe(
    val: Any,
    default: Optional[float] = None,
    *,
    err_cls: type[IngestionError] = IngestionError,
    label: str = "value",
) -> float:
    if val is None or val == "":
        if default is not None:
            return default
        raise err_cls(f"Missing numeric ffprobe {label}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        if default is not None:
            return default
        raise err_cls(f"Invalid numeric ffprobe {label}: {val!r}") from exc
    if num != num or abs(num) == float("inf"):
        if default is not None:
            return default
        raise err_cls(f"Non-finite ffprobe {label}: {val!r}")
    return num


def _safe_int_ffprobe(
    val: Any,
    default: Optional[int] = None,
    *,
    err_cls: type[IngestionError] = IngestionError,
    label: str = "value",
) -> int:
    if val is None or val == "":
        if default is not None:
            return default
        raise err_cls(f"Missing integer ffprobe {label}")
    try:
        return int(round(float(val)))
    except (TypeError, ValueError, OverflowError) as exc:
        if default is not None:
            return default
        raise err_cls(f"Invalid integer ffprobe {label}: {val!r}") from exc


# ============================================================================
# Metadata Querying
# ============================================================================


def _extract_sanitized_chapters(raw_chapters: Any) -> List[Dict[str, Any]]:
    """Normalize yt-dlp or ffprobe chapter entries into sorted finite dicts."""
    if not isinstance(raw_chapters, list):
        return []
    chapters: List[Dict[str, Any]] = []
    for item in raw_chapters:
        if not isinstance(item, dict):
            continue
        raw_start = item.get("start_time")
        raw_end = item.get("end_time")
        try:
            start_t = float(raw_start)
            end_t = float(raw_end)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start_t) and math.isfinite(end_t)):
            continue
        if start_t < 0.0 or end_t <= start_t:
            continue

        raw_title = item.get("title")
        if raw_title is None and isinstance(item.get("tags"), dict):
            raw_title = item["tags"].get("title") or item["tags"].get("TITLE")
        title = str(raw_title or "").strip() or f"Capítulo {len(chapters) + 1}"
        chapters.append(
            {
                "title": title,
                "start_time": round(start_t, 3),
                "end_time": round(end_t, 3),
            }
        )
    chapters.sort(key=lambda c: (c["start_time"], c["end_time"]))
    return chapters


def _probe_local_chapters(
    file_path: Path,
    configured_ffmpeg: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Best-effort extraction of embedded container chapters via ffprobe."""
    resolved_path = Path(file_path).resolve()
    _, ffprobe_bin = _resolve_ffmpeg_bins(configured_ffmpeg)
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_chapters",
        "-print_format",
        "json",
        str(resolved_path),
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
            return []
        payload = json.loads(res.stdout)
        if not isinstance(payload, dict):
            return []
        return _extract_sanitized_chapters(payload.get("chapters"))
    except Exception:
        return []


def _ffprobe_local_metadata(
    file_path: Path,
    configured_ffmpeg: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspects a local media file using ffprobe without network queries."""
    resolved_path = Path(file_path).resolve()
    _, ffprobe_bin = _resolve_ffmpeg_bins(configured_ffmpeg)
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        "-print_format",
        "json",
        str(resolved_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
    except subprocess.TimeoutExpired as exc:
        raise IngestionError(f"ffprobe timed out after 300s for {resolved_path}: {mask_secrets(str(exc))}") from exc
    if res.returncode != 0:
        raise IngestionError(f"ffprobe failed for {resolved_path}: {mask_secrets(res.stderr)}")

    try:
        meta = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise IngestionError(f"Invalid ffprobe JSON for {resolved_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise IngestionError(f"Invalid ffprobe JSON root object for {resolved_path}")
    fmt = meta.get("format") if isinstance(meta.get("format"), dict) else {}
    raw_streams = meta.get("streams")
    streams = [s for s in raw_streams if isinstance(s, dict)] if isinstance(raw_streams, list) else []

    duration = _safe_float_ffprobe(fmt.get("duration"), 0.0, err_cls=IngestionError, label="duration")
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video" and not _is_attached_pic_stream(s)),
        None,
    )
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fps: Optional[float] = None
    res_str = None
    if video_stream:
        res_str = f"{video_stream.get('width', 1920)}x{video_stream.get('height', 1080)}"
        r_fps = str(video_stream.get("r_frame_rate") or "30/1").strip()
        try:
            if "/" in r_fps:
                num_s, den_s = r_fps.split("/", 1)
                num_f, den_f = float(num_s), float(den_s)
                fps = round(num_f / den_f, 2) if den_f > 0 else 30.0
            else:
                fps = float(r_fps)
        except (ValueError, ZeroDivisionError):
            fps = 30.0
        if fps is None or not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0

    formats = [
        {
            "format_id": "140",
            "ext": "m4a",
            "vcodec": "none",
            "acodec": "aac",
            "tbr": 128,
            "sample_rate": _safe_int_ffprobe(audio_stream.get("sample_rate"), 48000) if audio_stream else 48000,
            "channels": _safe_int_ffprobe(audio_stream.get("channels"), 2) if audio_stream else 2,
        },
        {
            "format_id": "251",
            "ext": "webm",
            "vcodec": "none",
            "acodec": "opus",
            "tbr": 160,
        },
    ]
    if video_stream:
        formats.append(
            {
                "format_id": "137",
                "ext": "mp4",
                "vcodec": video_stream.get("codec_name", "h264"),
                "acodec": "none",
                "width": video_stream.get("width", 1920),
                "height": video_stream.get("height", 1080),
            }
        )

    return {
        "id": file_path.stem,
        "title": file_path.stem.replace("_", " ").title(),
        "duration": duration,
        "fps": fps or 30.0,
        "resolution": res_str or "1920x1080",
        "formats": formats,
        "heatmap": [],
        "chapters": _extract_sanitized_chapters(meta.get("chapters")),
    }


def _query_metadata_with_retries(url: str, configured_ffmpeg: Optional[str] = None) -> Dict[str, Any]:
    """Queries yt-dlp metadata with Tenacity exponential retries and resilient client rotation."""
    import yt_dlp

    attempt = 0

    @retry(
        stop=stop_after_attempt(len(CLIENT_ROTATION)),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        retry=retry_if_exception_type((RateLimitOrForbiddenError, _RetryableExtractionError)),
        reraise=True,
    )
    def _attempt_query() -> Dict[str, Any]:
        nonlocal attempt
        client = CLIENT_ROTATION[attempt % len(CLIENT_ROTATION)]
        use_remote_ejs = attempt > 0
        attempt += 1
        client_label = client or "default"

        ydl_opts = _build_base_ydl_opts(
            configured_ffmpeg=configured_ffmpeg,
            client=client,
            use_remote_ejs=use_remote_ejs,
        )
        ydl_opts.update(
            {
                "skip_download": True,
                "extract_flat": False,
            }
        )

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise VideoNotFoundError(
                        f"Video information could not be retrieved for {mask_secrets(url)}"
                    )

                raw_formats = info.get("formats") or []
                formats = [f for f in raw_formats if isinstance(f, dict)]
                for f in formats:
                    if f.get("vcodec") is None and f.get("acodec") is not None:
                        f["vcodec"] = "none"

                heatmap = extract_youtube_heatmap(url, metadata=info)

                fps = info.get("fps")
                width = info.get("width")
                height = info.get("height")
                resolution = f"{width}x{height}" if width and height else None

                return {
                    "id": info.get("id", "unknown_id"),
                    "title": info.get("title", "Untitled"),
                    "duration": float(info.get("duration") or 0.0),
                    "fps": float(fps) if fps else None,
                    "resolution": resolution,
                    "formats": formats,
                    "heatmap": heatmap,
                    "chapters": _extract_sanitized_chapters(info.get("chapters")),
                }
        except yt_dlp.utils.DownloadError as e:
            raise _classify_ytdlp_error(e, client_label, IngestionError) from e
        except IngestionError:
            raise
        except Exception as e:
            raise IngestionError(f"Metadata query failed: {mask_secrets(str(e))}") from e

    try:
        return _attempt_query()
    except _RetryableExtractionError as e:
        raise IngestionError(f"yt-dlp extraction failed after retries: {mask_secrets(str(e))}") from e


def query_video_metadata(url: str, ffmpeg_path: Optional[str] = None) -> Dict[str, Any]:
    """Query video title, duration, fps, resolution, formats, and heatmap without video download.

    Supports remote URLs (via yt-dlp) and local media files (via ffprobe).
    """
    local_file = resolve_local_file_path(url)
    if local_file is not None:
        return _ffprobe_local_metadata(local_file, configured_ffmpeg=ffmpeg_path)

    _validate_remote_http_url(url)

    try:
        return _query_metadata_with_retries(url, configured_ffmpeg=ffmpeg_path)
    except IngestionError:
        raise
    except Exception as e:
        raise IngestionError(f"Metadata query failed: {mask_secrets(str(e))}") from e


# ============================================================================
# Surgical Audio Download & Verification
# ============================================================================

def verify_extracted_audio(
    audio_path: Path,
    ffmpeg_path: Optional[str] = None,
) -> AudioMetadata:
    """Verifies that the extracted file contains 0 video streams, 1 audio stream, and passes size ceiling."""
    resolved_audio = Path(audio_path).resolve()
    if not resolved_audio.is_file():
        raise CorruptedAudioError(f"Audio file does not exist: {resolved_audio}")

    file_size_bytes = resolved_audio.stat().st_size
    if file_size_bytes == 0:
        raise CorruptedAudioError(f"Extracted audio file is 0 bytes: {resolved_audio}")

    _, ffprobe_bin = _resolve_ffmpeg_bins(ffmpeg_path)
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(resolved_audio),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
    except subprocess.TimeoutExpired as exc:
        raise CorruptedAudioError(f"ffprobe verification timed out after 300s: {mask_secrets(str(exc))}") from exc
    if res.returncode != 0:
        raise CorruptedAudioError(f"ffprobe verification failed for {resolved_audio}: {mask_secrets(res.stderr)}")

    try:
        meta = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise CorruptedAudioError(f"Invalid ffprobe JSON for {resolved_audio}: {exc}") from exc
    if not isinstance(meta, dict):
        raise CorruptedAudioError(f"Invalid ffprobe JSON root object for {resolved_audio}")
    fmt = meta.get("format") if isinstance(meta.get("format"), dict) else {}
    raw_streams = meta.get("streams")
    streams = [s for s in raw_streams if isinstance(s, dict)] if isinstance(raw_streams, list) else []

    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not _is_attached_pic_stream(s)
    ]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if len(video_streams) > 0:
        raise AudioExtractionError(
            f"Expected 0 video streams in audio extraction, found {len(video_streams)}"
        )
    if len(audio_streams) != 1:
        raise CorruptedAudioError(
            f"Expected exactly 1 audio stream in extracted audio, found {len(audio_streams)}"
        )

    a_stream = audio_streams[0]
    codec_name = a_stream.get("codec_name", "")
    if codec_name != "aac":
        logger.warning("Audio codec is %s (expected aac)", codec_name)

    duration_seconds = _safe_float_ffprobe(
        fmt.get("duration") or a_stream.get("duration"),
        err_cls=CorruptedAudioError,
        label="duration",
    )
    if duration_seconds <= 0.0:
        raise CorruptedAudioError(f"Invalid duration: {duration_seconds}s")

    sample_rate = _safe_int_ffprobe(a_stream.get("sample_rate"), 48000, err_cls=CorruptedAudioError, label="sample_rate")
    channels = _safe_int_ffprobe(a_stream.get("channels"), 1, err_cls=CorruptedAudioError, label="channels")
    bit_rate = _safe_int_ffprobe(a_stream.get("bit_rate") or fmt.get("bit_rate"), 128000, err_cls=CorruptedAudioError, label="bit_rate")

    # Size invariant: < 16MB per 5 minutes (~3.2MB per min, supports up to 320+ kbps AAC/M4A)
    max_allowed_bytes = int(16 * 1024 * 1024 * (duration_seconds / 300.0 + 0.1))
    if file_size_bytes >= max_allowed_bytes:
        raise AudioExtractionError(
            f"Audio file size {file_size_bytes} exceeded ceiling {max_allowed_bytes}"
        )

    return AudioMetadata(
        file_path=audio_path,
        duration_seconds=duration_seconds,
        format="m4a",
        sample_rate=sample_rate,
        channels=channels,
        bit_rate=bit_rate,
    )


def _can_stream_copy_aac(source_path: Union[str, Path], ffprobe_bin: str) -> bool:
    """Return True if the source's first audio stream is AAC <= 256 kbps and safe to stream-copy."""
    resolved_source = Path(source_path).resolve()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,bit_rate,sample_rate,channels",
        "-of",
        "json",
        str(resolved_source),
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
        if res.returncode != 0:
            return False
        payload = json.loads(res.stdout or "")
        if not isinstance(payload, dict):
            return False
        streams = payload.get("streams")
        if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
            return False
        stream = streams[0]
        codec_name = str(stream.get("codec_name") or "").strip().lower()
        if codec_name != "aac":
            return False
        raw_channels = stream.get("channels")
        if raw_channels is not None:
            channels = _safe_int_ffprobe(raw_channels, 0)
            if channels <= 0 or channels > 2:
                return False
        raw_bitrate = stream.get("bit_rate")
        if raw_bitrate is None:
            return False
        bit_rate = _safe_int_ffprobe(raw_bitrate, 0)
        if bit_rate <= 0 or bit_rate > 256000:
            return False
        return True
    except Exception:
        return False


def _extract_audio_ffmpeg(
    source_path: Union[str, Path],
    output_path: Path,
    configured_ffmpeg: Optional[str] = None,
) -> Path:
    """Extracts low-bitrate AAC audio from input video or audio stream using ffmpeg."""
    resolved_source = Path(source_path).resolve()
    resolved_output = Path(output_path).resolve()
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_bins(configured_ffmpeg)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = resolved_output.with_suffix(".part.m4a")

    if _can_stream_copy_aac(resolved_source, ffprobe_bin):
        copy_cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-threads",
            "0",
            "-i",
            str(resolved_source),
            "-vn",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            str(tmp_out),
        ]
        copy_ok = False
        try:
            copy_res = subprocess.run(
                copy_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                env=sanitized_subprocess_env(),
                creationflags=_SUBPROCESS_FLAGS,
            )
            copy_ok = (
                copy_res.returncode == 0
                and tmp_out.is_file()
                and tmp_out.stat().st_size > 0
            )
        except (subprocess.TimeoutExpired, OSError):
            copy_ok = False
        if copy_ok:
            try:
                atomic_replace_with_retry(tmp_out, resolved_output)
                return resolved_output
            finally:
                try:
                    tmp_out.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-threads",
        "0",
        "-i",
        str(resolved_source),
        "-vn",
        "-map",
        "0:a:0",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        str(tmp_out),
    ]
    try:
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                env=sanitized_subprocess_env(),
                creationflags=_SUBPROCESS_FLAGS,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioExtractionError(f"FFmpeg audio extraction timed out after 600s: {mask_secrets(str(exc))}") from exc
        except OSError as exc:
            raise AudioExtractionError(f"FFmpeg audio extraction failed to start: {mask_secrets(str(exc))}") from exc
        if res.returncode != 0 or not tmp_out.is_file():
            raise AudioExtractionError(f"FFmpeg audio extraction failed: {mask_secrets(res.stderr)}")
        atomic_replace_with_retry(tmp_out, resolved_output)
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
    return resolved_output


def _download_ytdlp_with_retries(
    url: str,
    output_path: Path,
    configured_ffmpeg: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Downloads audio-only stream using yt-dlp with Tenacity exponential retries and client rotation."""
    import yt_dlp

    attempt = 0

    @retry(
        stop=stop_after_attempt(len(CLIENT_ROTATION)),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        retry=retry_if_exception_type((RateLimitOrForbiddenError, _RetryableExtractionError)),
        reraise=True,
    )
    def _attempt_download() -> Path:
        nonlocal attempt
        client = CLIENT_ROTATION[attempt % len(CLIENT_ROTATION)]
        use_remote_ejs = attempt > 0
        attempt += 1
        client_label = client or "default"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Clean leftover partial files between retry attempts
        output_path.unlink(missing_ok=True)
        escaped_stem = glob.escape(output_path.stem)
        for leftover in output_path.parent.glob(f"{escaped_stem}.*"):
            if leftover.suffix in (".part", ".ytdl", ".webm", ".opus", ".tmp") or leftover.name.endswith(".part") or ".part." in leftover.name.lower():
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass

        temp_tmpl = str(output_path.with_suffix("")).replace("%", "%%") + ".%(ext)s"
        last_pct = -1

        def _hook(d: Dict[str, Any]) -> None:
            nonlocal last_pct
            if not progress_cb:
                return
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                if total > 0:
                    ratio = max(0.0, min(0.95, downloaded / total))
                    pct = int(ratio * 100)
                    if pct >= last_pct + 5:
                        last_pct = pct
                        try:
                            progress_cb(0.1 + ratio * 0.85, f"Baixando áudio ({pct}%)...")
                        except Exception as cb_exc:
                            logger.debug("Ignoring progress_cb error in yt-dlp hook: %s", cb_exc)
            elif status == "finished":
                try:
                    progress_cb(0.95, "Finalizando áudio...")
                except Exception as cb_exc:
                    logger.debug("Ignoring progress_cb error in yt-dlp hook: %s", cb_exc)

        ydl_opts = _build_base_ydl_opts(
            configured_ffmpeg=configured_ffmpeg,
            client=client,
            use_remote_ejs=use_remote_ejs,
        )
        ydl_opts.update(
            {
                "format": "ba[ext=m4a]/ba[ext=aac]/ba/b",
                "outtmpl": temp_tmpl,
                "overwrites": True,
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "m4a",
                        "preferredquality": "128",
                    }
                ],
                "progress_hooks": [_hook],
            }
        )

        try:
            info: Optional[Dict[str, Any]] = None
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                if hasattr(ydl, "extract_info"):
                    extracted = ydl.extract_info(url, download=True)
                    if isinstance(extracted, dict):
                        info = extracted
                else:
                    ydl.download([url])

            if info is not None:
                try:
                    heatmap = extract_youtube_heatmap(url, metadata=info)
                    atomic_write_json(
                        output_path.parent / "source_metadata.json",
                        {
                            "heatmap": heatmap,
                            "title": str(info.get("title") or "").strip(),
                            "uploader": str(info.get("uploader") or info.get("channel") or "").strip(),
                            "chapters": _extract_sanitized_chapters(info.get("chapters")),
                            "was_live": bool(info.get("was_live")),
                            "is_live": bool(info.get("is_live")),
                            "live_status": info.get("live_status"),
                        },
                    )
                except Exception as meta_exc:
                    logger.debug("Could not persist source_metadata.json: %s", meta_exc)

            if output_path.exists():
                return output_path
            possible = [
                p
                for p in output_path.parent.glob(f"{glob.escape(output_path.stem)}.*")
                if p.is_file()
                and p.stat().st_size > 0
                and p.suffix.lower() in (".m4a", ".aac", ".mp3", ".opus", ".ogg", ".wav", ".flac", ".webm")
                and not p.name.endswith((".part", ".ytdl"))
                and ".part." not in p.name.lower()
                and not re.search(r"\.f\d+\.", p.name)
            ]
            if possible:
                src = possible[0]
                if src != output_path:
                    atomic_replace_with_retry(src, output_path)
                return output_path

            raise AudioExtractionError(f"Target audio file {output_path} not found after yt-dlp download")

        except yt_dlp.utils.DownloadError as e:
            raise _classify_ytdlp_error(e, client_label, AudioExtractionError) from e
        except IngestionError:
            raise
        except Exception as e:
            raise AudioExtractionError(f"Audio download failed: {mask_secrets(str(e))}") from e
        finally:
            for leftover in output_path.parent.glob(f"{escaped_stem}.*"):
                if leftover == output_path:
                    continue
                low = leftover.name.lower()
                if low.endswith((".part", ".ytdl", ".tmp")) or ".part." in low:
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass

    try:
        return _attempt_download()
    except _RetryableExtractionError as e:
        raise AudioExtractionError(f"Audio download failed after retries: {mask_secrets(str(e))}") from e


def _download_audio_only_unverified(
    url: str,
    output_path: Union[str, Path],
    ffmpeg_path: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download or extract low-bitrate audio-only stream (M4A) without running ffprobe verification."""
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    # 1. Handle local file paths
    local_file = resolve_local_file_path(url)
    if local_file is not None:
        _extract_audio_ffmpeg(local_file, target, configured_ffmpeg=ffmpeg_path)
        try:
            atomic_write_json(
                target.parent / "source_metadata.json",
                {
                    "heatmap": [],
                    "title": local_file.stem.replace("_", " ").strip(),
                    "chapters": _probe_local_chapters(local_file, configured_ffmpeg=ffmpeg_path),
                },
            )
        except Exception as meta_exc:
            logger.debug("Could not persist local source_metadata.json: %s", meta_exc)
        return target

    _validate_remote_http_url(url)

    # 2. Remote streams via yt-dlp with retries and client rotation
    try:
        _download_ytdlp_with_retries(
            url,
            target,
            configured_ffmpeg=ffmpeg_path,
            progress_cb=progress_cb,
        )
        return target
    except IngestionError:
        raise
    except Exception as e:
        raise AudioExtractionError(f"Audio download failed: {mask_secrets(str(e))}") from e


def download_audio_only(
    url: str,
    output_path: Union[str, Path],
    ffmpeg_path: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download or extract low-bitrate audio-only stream (M4A) and verify compliance.

    Args:
        url: Remote video URL or local media file path.
        output_path: Destination path for the .m4a file.
        ffmpeg_path: Optional explicit FFmpeg binary path.
        progress_cb: Optional callback receiving (ratio, message).

    Returns:
        Path to verified audio-only file.
    """
    target = _download_audio_only_unverified(
        url,
        output_path,
        ffmpeg_path=ffmpeg_path,
        progress_cb=progress_cb,
    )
    verify_extracted_audio(target, ffmpeg_path=ffmpeg_path)
    return target


def download_audio(
    url: str,
    output_path: Union[str, Path],
    ffmpeg_path: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> AudioMetadata:
    """Download audio-only stream adhering to AutoClip Ingestion contract.

    Returns:
        AudioMetadata dataclass with probed file parameters.
    """
    target = _download_audio_only_unverified(
        url,
        output_path,
        ffmpeg_path=ffmpeg_path,
        progress_cb=progress_cb,
    )
    return verify_extracted_audio(target, ffmpeg_path=ffmpeg_path)


_replace_with_retry = atomic_replace_with_retry


def probe_segment_start_time(
    seg_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_path: Optional[str] = None,
) -> Optional[float]:
    """Probe the segment's earliest container/video start_time PTS (in seconds), or None."""
    probe_bin = ffprobe_bin or _resolve_ffmpeg_bins(ffmpeg_path)[1]
    resolved_seg = Path(seg_path).resolve()
    try:
        res = subprocess.run(
            [
                probe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=start_time:stream=codec_type,start_time:stream_disposition=attached_pic",
                "-of",
                "json",
                str(resolved_seg),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        payload = json.loads(res.stdout)
        if not isinstance(payload, dict):
            return None

        def _parse_finite(val: Any) -> Optional[float]:
            if val is None or val == "N/A":
                return None
            try:
                num = float(val)
            except (TypeError, ValueError):
                return None
            return num if math.isfinite(num) else None

        streams = payload.get("streams") or []
        if isinstance(streams, list):
            for st in streams:
                if not isinstance(st, dict) or st.get("codec_type") != "video":
                    continue
                disp = st.get("disposition")
                if isinstance(disp, dict):
                    try:
                        if int(disp.get("attached_pic") or 0) == 1:
                            continue
                    except (TypeError, ValueError):
                        pass
                st_pts = _parse_finite(st.get("start_time"))
                if st_pts is not None:
                    return st_pts

        fmt = payload.get("format")
        if isinstance(fmt, dict):
            return _parse_finite(fmt.get("start_time"))
        return None
    except Exception:
        return None


def estimate_leading_drift(
    requested_start: float,
    expected_duration: float,
    actual_duration: Optional[float],
    segment_start_pts: Optional[float],
) -> float:
    """Estimate leading pre-cut excess (in seconds) only when PTS proves earlier start."""
    if (
        actual_duration is None
        or not math.isfinite(float(actual_duration))
        or not math.isfinite(float(expected_duration))
        or not math.isfinite(float(requested_start))
    ):
        return 0.0
    excess = float(actual_duration) - float(expected_duration)
    if excess <= 0.30:
        return 0.0
    if float(requested_start) <= 0.05:
        return 0.0
    if segment_start_pts is None or not math.isfinite(float(segment_start_pts)):
        return 0.0
    pts = float(segment_start_pts)
    if pts <= 0.05:
        return 0.0
    if pts > float(requested_start) + 0.35:
        return 0.0
    delta = float(requested_start) - pts
    if 0.05 < delta <= excess + 0.35:
        return max(0.0, min(delta, excess, float(requested_start)))
    return 0.0


def _log_segment_duration_drift(
    seg_path: Path,
    expected_duration: float,
    ffprobe_bin: str,
) -> Optional[float]:
    """Probe downloaded segment duration and warn when cut drift exceeds 0.30s."""
    resolved_seg = Path(seg_path).resolve()
    try:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(resolved_seg),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        actual_dur = float(res.stdout.strip())
        drift = actual_dur - expected_duration
        if abs(drift) > 0.30:
            logger.warning(
                "Segmento %s: desvio de %.2fs (esperado %.2fs, obtido %.2fs)",
                seg_path.name,
                drift,
                expected_duration,
                actual_dur,
            )
        return actual_dur
    except Exception:
        return None


def download_video_segment(
    url: str,
    start_time: float,
    end_time: float,
    output_path: Union[str, Path],
    ffmpeg_path: Optional[str] = None,
    precise_cuts: bool = True,
) -> Path:
    """Download surgical high-resolution video segment with exact timestamps.

    Args:
        url: Remote video URL or local media file path.
        start_time: Segment start in seconds.
        end_time: Segment end in seconds.
        output_path: Destination path for the .mp4 segment.
        ffmpeg_path: Optional explicit FFmpeg binary path.
        precise_cuts: Force keyframes at range cuts via yt-dlp when True.

    Returns:
        Path to verified segment file.
    """
    if not (math.isfinite(start_time) and math.isfinite(end_time)) or start_time < 0.0 or end_time <= start_time:
        raise IngestionError(f"Invalid segment range: start_time={start_time}, end_time={end_time}")
    target = Path(output_path).resolve()
    if target.suffix.lower() != ".mp4":
        target = target.with_suffix(".mp4")
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = float(end_time - start_time)
    seg_timeout = max(300, int(max(1.0, duration) * 6))
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_bins(ffmpeg_path)

    # 1. Local file clipping via FFmpeg
    local_file = resolve_local_file_path(url)
    if local_file is not None:
        tmp_part = target.with_name(f"{target.stem}.part.mp4")
        cmd = [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y",
            "-ss", f"{start_time:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(local_file),
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "19",
            "-c:a", "aac",
            "-b:a", "128k",
            str(tmp_part),
        ]
        try:
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=seg_timeout,
                    env=sanitized_subprocess_env(),
                    creationflags=_SUBPROCESS_FLAGS,
                )
            except subprocess.TimeoutExpired as exc:
                raise IngestionError(
                    f"Local segment extraction timed out after {seg_timeout}s: {mask_secrets(str(exc))}"
                ) from exc
            except OSError as exc:
                raise IngestionError(f"Local segment extraction failed to start: {mask_secrets(str(exc))}") from exc
            if res.returncode != 0 or not tmp_part.is_file() or tmp_part.stat().st_size == 0:
                raise IngestionError(f"Local segment extraction failed: {mask_secrets(res.stderr)}")
            _replace_with_retry(tmp_part, target)
            return target
        finally:
            try:
                tmp_part.unlink(missing_ok=True)
            except OSError:
                pass

    # 2. Remote video segment download in-process via yt_dlp (works identically in standalone .exe)
    _validate_remote_http_url(url)

    import yt_dlp
    from yt_dlp.utils import download_range_func

    attempt = 0

    @retry(
        stop=stop_after_attempt(len(CLIENT_ROTATION)),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        retry=retry_if_exception_type((RateLimitOrForbiddenError, _RetryableExtractionError)),
        reraise=True,
    )
    def _attempt_segment_download() -> Path:
        nonlocal attempt
        client = CLIENT_ROTATION[attempt % len(CLIENT_ROTATION)]
        use_remote_ejs = attempt > 0
        attempt += 1
        client_label = client or "default"

        tmp_remote = target.with_name(f"{target.stem}.seg_tmp.mp4")
        escaped_stem = glob.escape(target.stem)
        for leftover in target.parent.glob(f"{escaped_stem}.seg_tmp*"):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass

        ydl_opts = _build_base_ydl_opts(
            configured_ffmpeg=ffmpeg_path,
            client=client,
            use_remote_ejs=use_remote_ejs,
        )
        ydl_opts.update(
            {
                "format": (
                    "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                    "bestvideo[height<=1080]+bestaudio/"
                    "best[height<=1080][ext=mp4]/best[height<=1080]/best"
                ),
                "merge_output_format": "mp4",
                "download_ranges": download_range_func(None, [(float(start_time), float(end_time))]),
                "force_keyframes_at_cuts": bool(precise_cuts),
                "outtmpl": str(tmp_remote.with_suffix("")).replace("%", "%%") + ".%(ext)s",
                "overwrites": True,
                "nopart": True,
            }
        )

        def _recut_drift_if_needed(seg_path: Path, actual_dur: Optional[float], fallback_used: bool) -> None:
            if not fallback_used or actual_dur is None:
                return
            excess = actual_dur - duration
            if excess <= 0.30:
                return
            seg_start_pts = probe_segment_start_time(seg_path, ffprobe_bin=ffprobe_bin)
            lead_drift = estimate_leading_drift(
                requested_start=start_time,
                expected_duration=duration,
                actual_duration=actual_dur,
                segment_start_pts=seg_start_pts,
            )
            tmp_recut = target.with_name(f"{target.stem}.recut.part.mp4")
            recut_cmd = [
                ffmpeg_bin, "-hide_banner", "-nostdin", "-y",
            ]
            if lead_drift > 0.05:
                recut_cmd.extend(["-ss", f"{lead_drift:.3f}"])
            recut_cmd.extend([
                "-i", str(seg_path),
                "-t", f"{duration:.3f}",
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "19",
                "-c:a", "aac",
                "-b:a", "128k",
                str(tmp_recut),
            ])
            try:
                recut_res = subprocess.run(
                    recut_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=seg_timeout,
                    env=sanitized_subprocess_env(),
                    creationflags=_SUBPROCESS_FLAGS,
                )
                if recut_res.returncode == 0 and tmp_recut.is_file() and tmp_recut.stat().st_size > 0:
                    _replace_with_retry(tmp_recut, seg_path)
            except (subprocess.TimeoutExpired, OSError):
                pass
            finally:
                try:
                    tmp_recut.unlink(missing_ok=True)
                except OSError:
                    pass

        used_keyframe_fallback = not bool(precise_cuts)
        try:
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
            except yt_dlp.utils.DownloadError as first_err:
                err_lower = str(first_err).lower()
                if precise_cuts and any(
                    term in err_lower
                    for term in ("format", "range", "keyframe", "section", "ffmpeg", "cut")
                ):
                    logger.warning(
                        "Segment download with force_keyframes_at_cuts=True failed (%s); retrying with force_keyframes_at_cuts=False.",
                        mask_secrets(str(first_err)),
                    )
                    used_keyframe_fallback = True
                    for leftover in target.parent.glob(f"{escaped_stem}.seg_tmp*"):
                        try:
                            leftover.unlink(missing_ok=True)
                        except OSError:
                            pass
                    fallback_opts = dict(ydl_opts)
                    fallback_opts["force_keyframes_at_cuts"] = False
                    with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                        ydl.download([url])
                else:
                    raise

            if tmp_remote.is_file() and tmp_remote.stat().st_size > 0:
                _replace_with_retry(tmp_remote, target)
                actual_dur = _log_segment_duration_drift(target, duration, ffprobe_bin)
                _recut_drift_if_needed(target, actual_dur, used_keyframe_fallback)
                return target

            # Fallback if container merged to another extension before rename
            candidates = [
                c
                for c in target.parent.glob(f"{escaped_stem}.seg_tmp*")
                if c.is_file()
                and c.stat().st_size > 0
                and c.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".ts", ".m4v")
                and not c.name.endswith((".part", ".ytdl", ".tmp", ".json", ".vtt", ".srt", ".jpg", ".webp", ".description"))
                and ".part." not in c.name[len(target.stem) :].lower()
                and not re.search(r"\.f\d+\.", c.name[len(target.stem) :])
            ]
            if candidates:
                _replace_with_retry(candidates[0], target)
                actual_dur = _log_segment_duration_drift(target, duration, ffprobe_bin)
                _recut_drift_if_needed(target, actual_dur, used_keyframe_fallback)
                return target

            raise IngestionError(f"Failed to download video segment: empty output for {mask_secrets(url)}")
        except yt_dlp.utils.DownloadError as e:
            raise _classify_ytdlp_error(e, client_label, IngestionError) from e
        except IngestionError:
            raise
        except Exception as e:
            raise IngestionError(f"Failed to download video segment: {mask_secrets(str(e))}") from e
        finally:
            for pattern in (f"{escaped_stem}.seg_tmp*", f"{escaped_stem}.*.part*", f"{escaped_stem}.part*"):
                for leftover in target.parent.glob(pattern):
                    if leftover == target:
                        continue
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass

    try:
        return _attempt_segment_download()
    except _RetryableExtractionError as e:
        raise IngestionError(f"Failed to download video segment after retries: {mask_secrets(str(e))}") from e


class YtDlpIngestor:
    """Object-oriented wrapper for yt-dlp operations in AutoClip."""

    def __init__(self, ffmpeg_path: Optional[str] = None) -> None:
        self.ffmpeg_path = ffmpeg_path

    @staticmethod
    def get_ytdlp_command() -> List[str]:
        return get_ytdlp_command()

    def download_audio(
        self,
        url: str,
        output_path: Union[str, Path],
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> AudioMetadata:
        return download_audio(
            url,
            output_path,
            ffmpeg_path=self.ffmpeg_path,
            progress_cb=progress_cb,
        )

    def download_audio_only(
        self,
        url: str,
        output_path: Union[str, Path],
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Path:
        return download_audio_only(
            url,
            output_path,
            ffmpeg_path=self.ffmpeg_path,
            progress_cb=progress_cb,
        )

    def download_video_segment(
        self,
        url: str,
        start_time: float,
        end_time: float,
        output_path: Union[str, Path],
        precise_cuts: bool = True,
    ) -> Path:
        return download_video_segment(
            url,
            start_time,
            end_time,
            output_path,
            ffmpeg_path=self.ffmpeg_path,
            precise_cuts=precise_cuts,
        )

    def query_metadata(self, url: str) -> Dict[str, Any]:
        return query_video_metadata(url, ffmpeg_path=self.ffmpeg_path)

