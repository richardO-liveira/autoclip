"""Frame capture utilities for the preset editor and clip poster thumbnail cache."""

from collections import OrderedDict
import ipaddress
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union
from urllib.parse import urlparse

from sqlmodel import select

from src.core.config import discover_ffmpeg, discover_js_runtime, get_paths
from src.core.database import get_readonly_session
from src.core.fsm import atomic_replace_with_retry
from src.core.models import Clip, Job
from src.core.security import (
    is_blocked_ip,
    mask_secrets,
    sanitized_subprocess_env,
    validate_public_http_url,
)
from src.ingestors.ytdlp_ingestor import CLIENT_ROTATION, resolve_local_file_path

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_FRAME_CACHE_LOCK = threading.Lock()
_FRAME_CACHE_MAX = 8
_FRAME_CACHE_TTL_S = 60.0
_FRAME_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[float, bytes]]" = OrderedDict()


class _InFlightFrame:
    """Single-flight coordination state for concurrent frame captures sharing a cache key."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.data: Optional[bytes] = None
        self.error: Optional[BaseException] = None


_FRAME_INFLIGHT: Dict[Tuple[Any, ...], _InFlightFrame] = {}
_FRAME_CACHE_GEN: int = 0


def _get_cached_frame_locked(key: Tuple[Any, ...], now: float) -> Optional[bytes]:
    entry = _FRAME_CACHE.get(key)
    if entry is None:
        return None
    ts_stored, data = entry
    if (now - ts_stored) >= _FRAME_CACHE_TTL_S:
        _FRAME_CACHE.pop(key, None)
        return None
    _FRAME_CACHE.move_to_end(key)
    return data


def _get_cached_frame(key: Tuple[Any, ...]) -> Optional[bytes]:
    now = time.monotonic()
    with _FRAME_CACHE_LOCK:
        return _get_cached_frame_locked(key, now)


def _put_cached_frame_locked(key: Tuple[Any, ...], data: bytes, now: float) -> None:
    if not data:
        return
    expired = [k for k, (t, _) in _FRAME_CACHE.items() if (now - t) >= _FRAME_CACHE_TTL_S]
    for k in expired:
        _FRAME_CACHE.pop(k, None)
    _FRAME_CACHE[key] = (now, data)
    _FRAME_CACHE.move_to_end(key)
    while len(_FRAME_CACHE) > _FRAME_CACHE_MAX:
        _FRAME_CACHE.popitem(last=False)


def _put_cached_frame(key: Tuple[Any, ...], data: bytes) -> None:
    if not data:
        return
    now = time.monotonic()
    with _FRAME_CACHE_LOCK:
        _put_cached_frame_locked(key, data, now)


def _get_or_compute_cached_frame(key: Tuple[Any, ...], producer: Callable[[], bytes]) -> bytes:
    """Return cached JPEG bytes or coalesce concurrent identical captures via single-flight."""
    now = time.monotonic()
    with _FRAME_CACHE_LOCK:
        cached = _get_cached_frame_locked(key, now)
        if cached is not None:
            return cached
        existing = _FRAME_INFLIGHT.get(key)
        if existing is not None:
            inflight = existing
            is_leader = False
            start_gen = _FRAME_CACHE_GEN
        else:
            inflight = _InFlightFrame()
            _FRAME_INFLIGHT[key] = inflight
            is_leader = True
            start_gen = _FRAME_CACHE_GEN

    if not is_leader:
        inflight.event.wait()
        if inflight.error is not None:
            raise inflight.error
        if inflight.data is not None:
            return inflight.data
        return producer()

    try:
        data = producer()
        if data:
            store_now = time.monotonic()
            with _FRAME_CACHE_LOCK:
                if _FRAME_CACHE_GEN == start_gen:
                    _put_cached_frame_locked(key, data, store_now)
        inflight.data = data
        return data
    except BaseException as exc:
        inflight.error = exc
        raise
    finally:
        with _FRAME_CACHE_LOCK:
            if _FRAME_INFLIGHT.get(key) is inflight:
                _FRAME_INFLIGHT.pop(key, None)
        inflight.event.set()


def invalidate_clip_frame_cache(clip_id: str) -> None:
    """Evict any cached raw frames for ``clip_id``."""
    global _FRAME_CACHE_GEN
    if not clip_id:
        return
    with _FRAME_CACHE_LOCK:
        _FRAME_CACHE_GEN += 1
        keys = [k for k in _FRAME_CACHE if k[0] == clip_id]
        for k in keys:
            _FRAME_CACHE.pop(k, None)


def clear_frame_cache() -> None:
    """Clear all entries from the in-memory JPEG frame cache."""
    global _FRAME_CACHE_GEN
    with _FRAME_CACHE_LOCK:
        _FRAME_CACHE_GEN += 1
        _FRAME_CACHE.clear()


def _resolve_local_path(source: str) -> Optional[Path]:
    return resolve_local_file_path(source)


def _resolve_job_media(job_id: str) -> Optional[Path]:
    with get_readonly_session() as session:
        job = session.get(Job, job_id)
        if not job:
            return None
        local = _resolve_local_path(job.source_url)
        if local:
            return local
        clips = session.exec(select(Clip).where(Clip.job_id == job_id)).all()
        for clip in clips:
            for cand in (clip.raw_segment_path, clip.rendered_path):
                if cand and Path(cand).is_file():
                    return Path(cand)
        seg_dir = get_paths().jobs_dir / job_id / "segments"
        if seg_dir.is_dir():
            for p in sorted(seg_dir.glob("*.mp4")):
                if p.is_file() and p.stat().st_size > 0:
                    return p
    return None


def _is_disallowed_ip(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    return is_blocked_ip(ip_obj)


def _assert_public_http_url(
    raw_url: str,
    *,
    check_redirects: bool = False,
    headers: Optional[Dict[str, str]] = None,
) -> str:
    return validate_public_http_url(
        raw_url,
        check_redirects=check_redirects,
        headers=headers,
    )


def _resolve_stream_url(url: str, ffmpeg_bin: str) -> Tuple[str, Dict[str, str]]:
    clean_url = _assert_public_http_url(url, check_redirects=True)

    import yt_dlp

    js_name, js_path = discover_js_runtime()
    last_err: Optional[Exception] = None
    for idx, client in enumerate(CLIENT_ROTATION):
        opts = {
            "skip_download": True,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 20,
            "format": "best[height<=1080][ext=mp4]/best[height<=1080]/best",
        }
        if Path(ffmpeg_bin).is_file():
            opts["ffmpeg_location"] = str(Path(ffmpeg_bin).parent)
        if js_name and js_path:
            opts["js_runtimes"] = {js_name: {"path": js_path}}
        if client:
            opts["extractor_args"] = {"youtube": {"player_client": [client]}}
        if idx > 0:
            opts["remote_components"] = ["ejs:github"]

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(clean_url, download=False)
            if not info:
                continue
            direct_url = info.get("url")
            req_fmts = info.get("requested_formats")
            raw_headers: Any = info.get("http_headers")
            if not direct_url and isinstance(req_fmts, list) and req_fmts and isinstance(req_fmts[0], dict):
                direct_url = req_fmts[0].get("url")
                if not raw_headers:
                    raw_headers = req_fmts[0].get("http_headers")
            if direct_url:
                headers: Dict[str, str] = {}
                if isinstance(raw_headers, dict):
                    for hk, hv in raw_headers.items():
                        ks = str(hk).replace("\r", "").replace("\n", "").strip()
                        vs = str(hv).replace("\r", "").replace("\n", "").strip()
                        if ks and vs:
                            headers[ks] = vs
                direct_url_clean = str(direct_url).strip()
                resolved_url = _assert_public_http_url(
                    direct_url_clean,
                    check_redirects=True,
                    headers=headers,
                )
                orig_host = (urlparse(direct_url_clean).hostname or "").strip().rstrip(".").lower()
                dest_host = (urlparse(resolved_url).hostname or "").strip().rstrip(".").lower()
                if orig_host != dest_host:
                    for key in [k for k in headers if k.lower() in ("authorization", "cookie")]:
                        headers.pop(key, None)
                return resolved_url, headers
        except ValueError:
            raise
        except Exception as exc:
            last_err = exc

    detail = mask_secrets(str(last_err)[-300:]) if last_err else "stream indisponível"
    raise RuntimeError(f"Não foi possível obter URL reproduzível via yt-dlp: {detail}")


def _ffmpeg_capture_jpeg(
    ffmpeg_bin: str,
    input_target: str,
    ts: float,
    http_headers: Optional[Dict[str, str]] = None,
) -> bytes:
    """Capture a single downscaled JPEG frame from ``input_target`` at ``ts`` seconds."""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-ss",
        f"{max(0.0, ts):.2f}",
    ]
    if http_headers:
        header_lines = [
            f"{str(k).replace(chr(13), '').replace(chr(10), '').strip()}: "
            f"{str(v).replace(chr(13), '').replace(chr(10), '').strip()}"
            for k, v in http_headers.items()
            if str(k).strip()
        ]
        if header_lines:
            cmd.extend(["-headers", "\r\n".join(header_lines) + "\r\n"])
    cmd.extend([
        "-i",
        input_target,
        "-frames:v",
        "1",
        "-vf",
        "scale='min(1280,iw)':-2",
        "-q:v",
        "3",
        "-f",
        "image2",
        "pipe:1",
    ])
    res = subprocess.run(
        cmd,
        capture_output=True,
        timeout=30,
        env=sanitized_subprocess_env(),
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="replace")[-300:] if res.stderr else "sem detalhes"
        raise RuntimeError(f"Falha ao capturar quadro com FFmpeg: {mask_secrets(err)}")
    return res.stdout


def _file_stat_token(path: Path) -> Tuple[str, int, int]:
    try:
        resolved = path.resolve()
        st = resolved.stat()
        return (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (str(path), 0, 0)


def capture_frame_jpeg(
    source: str,
    timestamp: float = 5.0,
    ffmpeg_path: Optional[str] = None,
) -> bytes:
    """Capture a single JPEG frame from a local video, job artifact, or stream URL."""
    ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg não encontrado no sistema. Configure o caminho nas Configurações.")

    ts = max(0.0, float(timestamp))
    src = source.strip()
    if not src:
        raise ValueError("Origem de vídeo não informada.")

    input_target: str
    stream_headers: Optional[Dict[str, str]] = None
    cache_key: Tuple[Any, ...]

    if src.startswith("job:"):
        job_id = src[4:].strip()
        media = _resolve_job_media(job_id)
        if not media:
            raise FileNotFoundError(
                f"Nenhum segmento de vídeo local encontrado para o job '{job_id}'."
            )
        stat_tok = _file_stat_token(media)
        input_target = stat_tok[0]
        cache_key = (src, round(ts, 2), *stat_tok)
        return _get_or_compute_cached_frame(
            cache_key,
            lambda: _ffmpeg_capture_jpeg(ffmpeg_bin, input_target, ts),
        )

    local = _resolve_local_path(src)
    if local:
        stat_tok = _file_stat_token(local)
        input_target = stat_tok[0]
        cache_key = (src, round(ts, 2), *stat_tok)
        return _get_or_compute_cached_frame(
            cache_key,
            lambda: _ffmpeg_capture_jpeg(ffmpeg_bin, input_target, ts),
        )

    cache_key = (src, round(ts, 2))

    def _capture_remote() -> bytes:
        stream_res = _resolve_stream_url(src, ffmpeg_bin)
        if isinstance(stream_res, tuple):
            target, headers = stream_res
        else:
            target, headers = stream_res, None
        return (
            _ffmpeg_capture_jpeg(ffmpeg_bin, target, ts, http_headers=headers)
            if headers
            else _ffmpeg_capture_jpeg(ffmpeg_bin, target, ts)
        )

    return _get_or_compute_cached_frame(cache_key, _capture_remote)


def _probe_media_duration_seconds(media_path: Path) -> Optional[float]:
    """Read container/stream duration via PyAV; returns None if unreadable or unprobeable."""
    try:
        import av

        with av.open(str(media_path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)
            v_streams = [s for s in container.streams if s.type == "video"]
            if v_streams and v_streams[0].duration is not None and v_streams[0].time_base is not None:
                dur = float(v_streams[0].duration * v_streams[0].time_base)
                return dur if dur > 0.0 else None
    except Exception:
        return None
    return None


def _infer_trimmed_segment_offset(seg_path: Path, clip: Clip) -> float:
    """Resolve raw offset for a trimmed segment, estimating only when zero offset contradicts duration."""
    co_start = getattr(clip, "cold_open_start", None)
    min_start = (
        min(float(clip.start_time), float(co_start))
        if co_start is not None
        else float(clip.start_time)
    )
    if clip.raw_offset is None:
        return max(0.0, min_start - 2.0) if min_start > 2.0 else 0.0
    raw_off = float(clip.raw_offset)
    if raw_off > 0.0 or min_start <= 2.0:
        return max(0.0, raw_off)
    # raw_offset == 0.0 and min_start > 2.0: only estimate pre-migration offset if file is visibly shorter
    dur = _probe_media_duration_seconds(seg_path)
    if dur is not None and 0.0 < dur < (float(clip.end_time) - 0.5):
        return max(0.0, min_start - 2.0)
    return 0.0


def _is_nonempty_file(path: Optional[Path]) -> bool:
    """Return True when ``path`` exists on disk as a regular non-empty file."""
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def has_clip_source_media(
    clip: Clip,
    job: Optional[Job] = None,
) -> bool:
    """Quickly check whether uncut 16:9 media exists for ``clip`` without probing duration."""
    if clip.raw_segment_path and _is_nonempty_file(Path(clip.raw_segment_path)):
        return True

    resolved_job = job
    if resolved_job is None:
        with get_readonly_session() as session:
            resolved_job = session.get(Job, clip.job_id)

    if resolved_job is not None:
        local = _resolve_local_path(resolved_job.source_url)
        if _is_nonempty_file(local):
            return True

    seg_dir = get_paths().jobs_dir / clip.job_id / "segments"
    prefix = f"{clip.job_id}_"
    clip_suffix = clip.id[len(prefix):] if clip.id.startswith(prefix) else clip.id
    for cand_name in (f"{clip_suffix}_raw.mp4", f"{clip.id}_raw.mp4"):
        if _is_nonempty_file(seg_dir / cand_name):
            return True
    return False


def resolve_clip_source_media(
    clip: Clip,
    job: Optional[Job] = None,
) -> Optional[Tuple[Path, float]]:
    """Locate the raw uncut 16:9 media backing ``clip`` and return ``(path, raw_offset_seconds)``."""
    if clip.raw_segment_path:
        raw_p = Path(clip.raw_segment_path)
        if raw_p.is_file() and raw_p.stat().st_size > 0:
            resolved_p = raw_p.resolve()
            return resolved_p, _infer_trimmed_segment_offset(resolved_p, clip)

    resolved_job = job
    if resolved_job is None:
        with get_readonly_session() as session:
            resolved_job = session.get(Job, clip.job_id)

    if resolved_job is not None:
        local = _resolve_local_path(resolved_job.source_url)
        if local and local.is_file() and local.stat().st_size > 0:
            return local.resolve(), 0.0

    seg_dir = get_paths().jobs_dir / clip.job_id / "segments"
    prefix = f"{clip.job_id}_"
    clip_suffix = clip.id[len(prefix):] if clip.id.startswith(prefix) else clip.id
    for cand_name in (f"{clip_suffix}_raw.mp4", f"{clip.id}_raw.mp4"):
        cand = seg_dir / cand_name
        if cand.is_file() and cand.stat().st_size > 0:
            resolved_cand = cand.resolve()
            return resolved_cand, _infer_trimmed_segment_offset(resolved_cand, clip)
    return None


def capture_clip_raw_frame_jpeg(
    clip: Clip,
    job: Optional[Job] = None,
    timestamp_rel: float = 1.0,
    ffmpeg_path: Optional[str] = None,
) -> bytes:
    """Capture a JPEG frame inside ``clip``'s uncut 16:9 source window (or rendered fallback)."""
    ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg não encontrado no sistema. Configure o caminho nas Configurações.")

    rel_t = max(0.0, float(timestamp_rel))
    clip_id = getattr(clip, "id", None)

    resolved = resolve_clip_source_media(clip, job)
    if resolved is not None:
        src_path, raw_offset = resolved
        stat_tok = _file_stat_token(src_path)
        cache_key = (clip_id, round(rel_t, 2), *stat_tok) if clip_id else None
        seek_t = max(0.0, (clip.start_time - raw_offset) + rel_t)
        if cache_key is not None:
            return _get_or_compute_cached_frame(
                cache_key,
                lambda: _ffmpeg_capture_jpeg(ffmpeg_bin, stat_tok[0], seek_t),
            )
        return _ffmpeg_capture_jpeg(ffmpeg_bin, stat_tok[0], seek_t)

    if clip.rendered_path and Path(clip.rendered_path).is_file():
        stat_tok = _file_stat_token(Path(clip.rendered_path))
        cache_key = (clip_id, round(rel_t, 2), *stat_tok) if clip_id else None
        if cache_key is not None:
            return _get_or_compute_cached_frame(
                cache_key,
                lambda: _ffmpeg_capture_jpeg(ffmpeg_bin, stat_tok[0], rel_t),
            )
        return _ffmpeg_capture_jpeg(ffmpeg_bin, stat_tok[0], rel_t)

    raise FileNotFoundError(
        f"Nenhum vídeo bruto ou renderizado encontrado para o clipe '{clip.id}'."
    )


_POSTER_LOCK_TABLE: Tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))


def _get_poster_lock(clip_id: str) -> threading.Lock:
    return _POSTER_LOCK_TABLE[hash(clip_id) & 63]


def invalidate_clip_poster(clip_id: str) -> None:
    """Delete cached JPEG poster and raw frame cache so they regenerate after re-rendering."""
    invalidate_clip_frame_cache(clip_id)
    cache_dir = get_paths().thumbnail_cache_dir
    poster_path = cache_dir / f"{clip_id}.jpg"
    with _get_poster_lock(clip_id):
        try:
            poster_path.unlink(missing_ok=True)
        except OSError:
            pass


def _ensure_clip_poster_locked(
    clip: Clip,
    ffmpeg_path: Optional[str] = None,
) -> Optional[Path]:
    """Generate/validate poster JPEG while caller holds ``_get_poster_lock(clip.id)``."""
    if not clip.rendered_path or not Path(clip.rendered_path).is_file():
        return None

    import uuid

    rendered_file = Path(clip.rendered_path)
    try:
        src_stat = rendered_file.stat()
    except OSError:
        return None

    cache_dir = get_paths().thumbnail_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    poster_path = cache_dir / f"{clip.id}.jpg"

    if poster_path.is_file() and poster_path.stat().st_size > 0:
        try:
            if poster_path.stat().st_mtime_ns >= src_stat.st_mtime_ns:
                return poster_path
        except OSError:
            pass

    ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        return None

    src_mtime_ns = src_stat.st_mtime_ns
    tmp_poster = cache_dir / f"{clip.id}.{uuid.uuid4().hex}.part.jpg"
    for seek in ("1.0", "0.0"):
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-ss",
            seek,
            "-i",
            str(clip.rendered_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=360:-2",
            "-q:v",
            "4",
            str(tmp_poster),
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=15,
                env=sanitized_subprocess_env(),
                creationflags=_SUBPROCESS_FLAGS,
            )
            if res.returncode == 0 and tmp_poster.is_file() and tmp_poster.stat().st_size > 0:
                if rendered_file.stat().st_mtime_ns != src_mtime_ns:
                    return None
                atomic_replace_with_retry(tmp_poster, poster_path)
                return poster_path
        except Exception:
            pass
        finally:
            if tmp_poster.exists():
                try:
                    tmp_poster.unlink(missing_ok=True)
                except OSError:
                    pass

    return None


def get_or_create_clip_poster(
    clip: Clip,
    ffmpeg_path: Optional[str] = None,
) -> Optional[Path]:
    """Return cached JPEG thumbnail poster path for a rendered clip, regenerating if stale."""
    with _get_poster_lock(clip.id):
        return _ensure_clip_poster_locked(clip, ffmpeg_path=ffmpeg_path)


def get_or_create_clip_poster_bytes(
    clip: Clip,
    ffmpeg_path: Optional[str] = None,
) -> Optional[bytes]:
    """Return JPEG bytes for a rendered clip's poster while holding the per-clip lock."""
    with _get_poster_lock(clip.id):
        poster = _ensure_clip_poster_locked(clip, ffmpeg_path=ffmpeg_path)
        if not poster:
            return None
        try:
            return poster.read_bytes()
        except OSError:
            return None
