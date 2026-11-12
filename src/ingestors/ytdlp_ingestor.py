"""yt-dlp Video & Audio Ingestor for AutoClip.

Handles metadata querying, surgical audio-only extraction (AAC / M4A),
anti-bot player client spoofing, Tenacity exponential retries,
and strict ffprobe container validation.
"""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.core.models import AudioMetadata
from src.ingestors.heatmap_extractor import extract_youtube_heatmap

logger = logging.getLogger(__name__)

CLIENT_ROTATION = ["android", "ios", "web_creator"]


def get_ytdlp_command() -> List[str]:
    """Dynamically resolve the yt-dlp executable or module runner."""
    venv_bin = Path(sys.executable).parent / "yt-dlp"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return [str(venv_bin)]
    which_bin = shutil.which("yt-dlp")
    if which_bin:
        return [which_bin]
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


class AudioExtractionError(IngestionError):
    """Raised when audio download or stream extraction fails."""
    pass


class CorruptedAudioError(IngestionError):
    """Raised when extracted audio is truncated, missing streams, or unplayable."""
    pass


# ============================================================================
# Metadata Querying
# ============================================================================

def _ffprobe_local_metadata(file_path: Path) -> Dict[str, Any]:
    """Inspects a local media file using ffprobe without network queries."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise IngestionError(f"ffprobe timed out after 300s for {file_path}: {exc}") from exc
    if res.returncode != 0:
        raise IngestionError(f"ffprobe failed for {file_path}: {res.stderr}")

    meta = json.loads(res.stdout)
    fmt = meta.get("format", {})
    streams = meta.get("streams", [])

    duration = float(fmt.get("duration", 0.0))
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fps = None
    res_str = None
    if video_stream:
        res_str = f"{video_stream.get('width', 1920)}x{video_stream.get('height', 1080)}"
        r_fps = video_stream.get("r_frame_rate", "30/1")
        if "/" in r_fps:
            num, den = r_fps.split("/")
            fps = round(float(num) / float(den), 2) if float(den) > 0 else 30.0
        else:
            try:
                fps = float(r_fps)
            except ValueError:
                fps = 30.0

    formats = [
        {
            "format_id": "140",
            "ext": "m4a",
            "vcodec": "none",
            "acodec": "aac",
            "tbr": 128,
            "sample_rate": int(audio_stream.get("sample_rate", 48000)) if audio_stream else 48000,
            "channels": int(audio_stream.get("channels", 2)) if audio_stream else 2,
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
    }


def _query_metadata_with_retries(url: str) -> Dict[str, Any]:
    """Queries yt-dlp metadata with Tenacity exponential retries and client rotation."""
    import yt_dlp

    attempt = 0

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        retry=retry_if_exception_type(RateLimitOrForbiddenError),
        reraise=True,
    )
    def _attempt_query() -> Dict[str, Any]:
        nonlocal attempt
        client = CLIENT_ROTATION[attempt % len(CLIENT_ROTATION)]
        attempt += 1

        ydl_opts = {
            "skip_download": True,
            "extract_flat": False,
            "quiet": True,
            "no_warnings": True,
            "extractor_args": {
                "youtube": {
                    "player_client": [client],
                }
            },
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise VideoNotFoundError(f"Video information could not be retrieved for {url}")

                formats = info.get("formats", [])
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
                }
        except yt_dlp.utils.DownloadError as e:
            err_msg = str(e).lower()
            if any(term in err_msg for term in ["not found", "unavailable", "private", "removed", "deleted"]):
                raise VideoNotFoundError(f"Video not found or unavailable: {e}") from e
            if any(term in err_msg for term in ["429", "too many requests", "403", "forbidden", "sign in"]):
                logger.warning(
                    "Encountered rate limit or forbidden querying metadata with client %s, rotating...",
                    client,
                )
                raise RateLimitOrForbiddenError(f"HTTP 429/403 with client {client}: {e}") from e
            raise IngestionError(f"yt-dlp extraction failed: {e}") from e
        except IngestionError:
            raise
        except Exception as e:
            raise IngestionError(f"Metadata query failed: {e}") from e

    return _attempt_query()


def query_video_metadata(url: str) -> Dict[str, Any]:
    """Query video title, duration, fps, resolution, formats, and heatmap without video download.

    Supports remote URLs (via yt-dlp) and local media files (via ffprobe).
    """
    clean_path = url.replace("file://", "")
    p = Path(clean_path)
    if p.exists() and p.is_file():
        return _ffprobe_local_metadata(p)

    try:
        return _query_metadata_with_retries(url)
    except IngestionError:
        raise
    except Exception as e:
        raise IngestionError(f"Metadata query failed: {e}") from e


# ============================================================================
# Surgical Audio Download & Verification
# ============================================================================

def verify_extracted_audio(audio_path: Path) -> AudioMetadata:
    """Verifies that the extracted file contains 0 video streams, 1 audio stream, and passes size ceiling."""
    if not audio_path.is_file():
        raise CorruptedAudioError(f"Audio file does not exist: {audio_path}")

    file_size_bytes = audio_path.stat().st_size
    if file_size_bytes == 0:
        raise CorruptedAudioError(f"Extracted audio file is 0 bytes: {audio_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(audio_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise CorruptedAudioError(f"ffprobe verification timed out after 300s: {exc}") from exc
    if res.returncode != 0:
        raise CorruptedAudioError(f"ffprobe verification failed for {audio_path}: {res.stderr}")

    meta = json.loads(res.stdout)
    fmt = meta.get("format", {})
    streams = meta.get("streams", [])

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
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

    duration_seconds = float(fmt.get("duration") or a_stream.get("duration") or 0.0)
    if duration_seconds <= 0.0:
        raise CorruptedAudioError(f"Invalid duration: {duration_seconds}s")

    sample_rate = int(a_stream.get("sample_rate", 48000))
    channels = int(a_stream.get("channels", 1))
    bit_rate = int(a_stream.get("bit_rate") or fmt.get("bit_rate") or 128000)

    # Size invariant: < 5MB per 5 minutes (~1MB per min)
    max_allowed_bytes = int(5 * 1024 * 1024 * (duration_seconds / 300.0 + 0.1))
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


def _extract_audio_ffmpeg(source_path: Union[str, Path], output_path: Path) -> Path:
    """Extracts low-bitrate AAC audio from input video or audio stream using ffmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        str(output_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError(f"FFmpeg audio extraction timed out after 300s: {exc}") from exc
    if res.returncode != 0:
        raise AudioExtractionError(f"FFmpeg audio extraction failed: {res.stderr}")
    return output_path


def _download_ytdlp_with_retries(url: str, output_path: Path) -> Path:
    """Downloads audio-only stream using yt-dlp with Tenacity exponential retries and client rotation."""
    import yt_dlp

    attempt = 0

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        retry=retry_if_exception_type(RateLimitOrForbiddenError),
        reraise=True,
    )
    def _attempt_download() -> Path:
        nonlocal attempt
        client = CLIENT_ROTATION[attempt % len(CLIENT_ROTATION)]
        attempt += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_tmpl = str(output_path.with_suffix("")) + ".%(ext)s"

        ydl_opts = {
            "format": "ba[ext=m4a]/ba[ext=aac]/ba",
            "outtmpl": temp_tmpl,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "m4a",
                    "preferredquality": "128",
                }
            ],
            "quiet": True,
            "no_warnings": True,
            "extractor_args": {
                "youtube": {
                    "player_client": [client],
                }
            },
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            if output_path.exists():
                return output_path
            possible = list(output_path.parent.glob(f"{output_path.stem}.*"))
            if possible:
                src = possible[0]
                if src != output_path:
                    src.replace(output_path)
                return output_path

            raise AudioExtractionError(f"Target audio file {output_path} not found after yt-dlp download")

        except yt_dlp.utils.DownloadError as e:
            err_msg = str(e).lower()
            if any(term in err_msg for term in ["not found", "unavailable", "private", "removed", "deleted"]):
                raise VideoNotFoundError(f"Video not found: {e}") from e
            if any(term in err_msg for term in ["429", "too many requests", "403", "forbidden", "sign in"]):
                logger.warning("Encountered rate limit or forbidden with client %s, rotating...", client)
                raise RateLimitOrForbiddenError(f"HTTP 429/403 with client {client}: {e}") from e
            raise AudioExtractionError(f"Audio download failed: {e}") from e
        except IngestionError:
            raise
        except Exception as e:
            raise AudioExtractionError(f"Audio download failed: {e}") from e

    return _attempt_download()


def download_audio_only(url: str, output_path: Union[str, Path]) -> Path:
    """Download or extract low-bitrate audio-only stream (M4A) and verify compliance.

    Args:
        url: Remote video URL or local media file path.
        output_path: Destination path for the .m4a file.

    Returns:
        Path to verified audio-only file.
    """
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    # 1. Handle local file paths
    clean_path = url.replace("file://", "")
    p = Path(clean_path)
    if p.exists() and p.is_file():
        _extract_audio_ffmpeg(p, target)
        verify_extracted_audio(target)
        return target

    # 2. Remote streams via yt-dlp with retries and client rotation
    try:
        _download_ytdlp_with_retries(url, target)
        verify_extracted_audio(target)
        return target
    except IngestionError:
        raise
    except Exception as e:
        raise AudioExtractionError(f"Audio download failed: {e}") from e


def download_audio(url: str, output_path: Union[str, Path]) -> AudioMetadata:
    """Download audio-only stream adhering to AutoClip Ingestion contract.

    Returns:
        AudioMetadata dataclass with probed file parameters.
    """
    target = Path(output_path).resolve()
    download_audio_only(url, target)
    return verify_extracted_audio(target)


def download_video_segment(
    url: str,
    start_time: float,
    end_time: float,
    output_path: Union[str, Path],
) -> Path:
    """Download surgical high-resolution video segment with exact timestamps.

    Args:
        url: Remote video URL or local media file path.
        start_time: Segment start in seconds.
        end_time: Segment end in seconds.
        output_path: Destination path for the .mp4 segment.

    Returns:
        Path to verified segment file.
    """
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, end_time - start_time)

    # 1. Local file clipping via FFmpeg
    clean_path = url.replace("file://", "")
    p = Path(clean_path)
    if p.exists() and p.is_file():
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start_time:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(p),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "19",
            "-c:a", "aac",
            "-b:a", "128k",
            str(target),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(f"Local segment extraction timed out after 300s: {exc}") from exc
        if res.returncode != 0:
            raise IngestionError(f"Local segment extraction failed: {res.stderr}")
        return target

    # 2. Remote video segment download via yt-dlp
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise IngestionError(f"URL inválida ou esquema não suportado: {url}")

    cmd = [
        *get_ytdlp_command(),
        "--download-sections", f"*{start_time:.2f}-{end_time:.2f}",
        "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
        "--merge-output-format", "mp4",
        "-o", str(target),
        "--force-overwrites",
        "--",
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise IngestionError(f"Failed to download video segment: timed out after 300s ({exc})") from exc
    if res.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        # Fallback to direct ffmpeg stream slice if yt-dlp range download failed
        raise IngestionError(f"Failed to download video segment: {res.stderr}")

    return target


class YtDlpIngestor:
    """Object-oriented wrapper for yt-dlp operations in AutoClip."""

    @staticmethod
    def get_ytdlp_command() -> List[str]:
        return get_ytdlp_command()

    def download_audio(self, url: str, output_path: Union[str, Path]) -> AudioMetadata:
        return download_audio(url, output_path)

    def download_audio_only(self, url: str, output_path: Union[str, Path]) -> Path:
        return download_audio_only(url, output_path)

    def download_video_segment(
        self,
        url: str,
        start_time: float,
        end_time: float,
        output_path: Union[str, Path],
    ) -> Path:
        return download_video_segment(url, start_time, end_time, output_path)

    def query_metadata(self, url: str) -> Dict[str, Any]:
        return query_video_metadata(url)

