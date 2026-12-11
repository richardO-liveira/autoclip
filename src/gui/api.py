"""REST API handlers for the AutoClip local desktop server."""

from collections import OrderedDict
import contextlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import zipfile

from sqlalchemy import func
from sqlmodel import select

from src.analyzers.layout_advisor import detect_faces_from_jpeg, suggest_layout_from_jpeg
from src.core.config import discover_ffmpeg, discover_js_runtime, get_paths
from src.transcription.whisper_engine import is_cuda_whisper_ready
from src.core.database import get_readonly_session, get_session, init_db
from src.core.models import (
    Clip,
    ClipStatus,
    CreatorPreset,
    CropBox,
    Job,
    JobStatus,
    LayoutMode,
    SubtitlePreset,
)
from src.core.presets import (
    delete_preset,
    is_builtin_preset,
    is_user_preset,
    list_presets,
    load_preset,
    resolve_preset_id,
    sanitize_preset_name,
    save_preset,
)
from src.core.security import (
    allow_private_urls,
    is_blocked_ip,
    is_unc_path,
    mask_secrets,
    sanitize_json_floats,
    sanitized_subprocess_env,
    validate_public_http_url,
)
from src.core.storage import get_disk_usage
from src.gui.frames import (
    capture_clip_raw_frame_jpeg,
    capture_frame_jpeg,
    has_clip_source_media,
)
from src.gui.job_runner import JobRunner
from src.gui.settings_store import (
    AppSettings,
    WHISPER_MODELS_ORDER,
    delete_gemini_api_key,
    get_gemini_api_key,
    get_stored_gemini_api_key,
    has_env_gemini_key,
    load_settings,
    save_settings,
    set_gemini_api_key,
    settings_public_dict,
)
from src.ingestors.ytdlp_ingestor import resolve_local_file_path
from src.llm_engine.gemini_client import DEFAULT_GEMINI_MODEL, validate_gemini_key
from src.video_engine.hw_accel import discover_hw_encoders

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_HEALTH_CACHE: Dict[str, Any] = {"data": None, "gen": 0}
_HEALTH_CACHE_LOCK = threading.Lock()


class _InFlightHealthProbe:
    """Single-flight coordination state for concurrent collect_health() probes."""

    def __init__(self, gen: int, refresh: bool, ffmpeg_cfg: str) -> None:
        self.gen = gen
        self.refresh = refresh
        self.ffmpeg_cfg = ffmpeg_cfg
        self.event = threading.Event()
        self.data: Optional[Dict[str, Any]] = None
        self.error: Optional[BaseException] = None


_HEALTH_INFLIGHT: Optional[_InFlightHealthProbe] = None
_SIGNALS_CACHE_MAX = 64
_SIGNALS_CACHE: OrderedDict[Tuple[str, int, int], Tuple[Dict[str, Any], List[Dict[str, float]]]] = OrderedDict()
_SIGNALS_CACHE_LOCK = threading.Lock()


def clear_signals_cache() -> None:
    """Clear cached parsed ``signals_normalized.json`` summaries."""
    with _SIGNALS_CACHE_LOCK:
        _SIGNALS_CACHE.clear()


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _load_signals_summary(
    job_id: str,
    sig_file: Path,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, float]]]:
    """Load and bucket-sample ``signals_normalized.json`` using an mtime+size LRU cache."""
    try:
        st = sig_file.stat()
    except OSError:
        return None, []
    if not stat.S_ISREG(st.st_mode):
        return None, []

    cache_key = (job_id, int(st.st_mtime_ns), int(st.st_size))
    with _SIGNALS_CACHE_LOCK:
        cached = _SIGNALS_CACHE.get(cache_key)
        if cached is not None:
            _SIGNALS_CACHE.move_to_end(cache_key)
            return dict(cached[0]), list(cached[1])

    try:
        raw = json.loads(sig_file.read_text(encoding="utf-8"))
    except Exception:
        return None, []
    if not isinstance(raw, dict):
        return None, []
    raw_points = raw.get("signals")
    if not isinstance(raw_points, list):
        return None, []

    points = [p for p in raw_points if isinstance(p, dict)]
    duration_seconds = _safe_float(raw.get("duration_seconds"), 0.0)
    peak = max((_safe_float(p.get("composite_hype_score"), 0.0) for p in points), default=0.0)
    signals_info: Dict[str, Any] = {
        "duration_seconds": duration_seconds,
        "point_count": len(points),
        "peak_hype_score": round(peak, 4),
    }

    hype_curve: List[Dict[str, float]] = []
    if points:
        target_bins = 96
        if len(points) <= target_bins:
            sampled = points
        else:
            # Bucket peak sampling keeps brief hype spikes visible
            sampled = []
            n = len(points)
            for i in range(target_bins):
                lo = int(i * n / target_bins)
                hi = max(lo + 1, int((i + 1) * n / target_bins))
                bucket = points[lo:hi]
                sampled.append(max(bucket, key=lambda p: _safe_float(p.get("composite_hype_score"), 0.0)))
        hype_curve = [
            {
                "t": round(_safe_float(p.get("timestamp"), 0.0), 2),
                "score": round(_safe_float(p.get("composite_hype_score"), 0.0), 4),
                "vad": round(_safe_float(p.get("vad_probability"), 0.0), 3),
            }
            for p in sampled
        ]

    with _SIGNALS_CACHE_LOCK:
        _SIGNALS_CACHE[cache_key] = (signals_info, hype_curve)
        _SIGNALS_CACHE.move_to_end(cache_key)
        while len(_SIGNALS_CACHE) > _SIGNALS_CACHE_MAX:
            _SIGNALS_CACHE.popitem(last=False)
    return dict(signals_info), list(hype_curve)


def invalidate_health_cache() -> int:
    """Clear cached health telemetry and advance generation counter."""
    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE["data"] = None
        next_gen = int(_HEALTH_CACHE.get("gen", 0)) + 1
        _HEALTH_CACHE["gen"] = next_gen
        return next_gen


def _get_inprocess_ytdlp_version() -> Optional[str]:
    """Read embedded yt_dlp version in-process without spawning external binaries or Python."""
    try:
        import yt_dlp.version

        return str(yt_dlp.version.__version__)
    except Exception:
        return None


class APIError(Exception):
    """Structured HTTP API error with HTTP status code and user-friendly message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _probe_binary_version(cmd: List[str], timeout: int = 5) -> Optional[str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0:
            first_line = (res.stdout or res.stderr or "").strip().splitlines()[0:1]
            return first_line[0].strip() if first_line else "disponível"
    except Exception:
        pass
    return None


def _check_webview2() -> Tuple[bool, str]:
    if sys.platform != "win32":
        return True, "Não aplicável"
    try:
        import winreg

        clients = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
            (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
        ]
        for hive, subkey in clients:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    ver, _ = winreg.QueryValueEx(key, "pv")
                    if ver:
                        return True, str(ver)
            except OSError:
                continue
    except Exception:
        pass
    return False, "Não detectado"


def collect_health(runner: JobRunner, refresh: bool = False) -> Dict[str, Any]:
    """Check runtime prerequisites (FFmpeg, yt-dlp, JS runtime, Gemini key, Whisper, WebView2, disk)."""
    global _HEALTH_INFLIGHT
    settings = load_settings()
    paths = get_paths()
    ffmpeg_cfg = settings.ffmpeg_path.strip() or ""

    wait_probe: Optional[_InFlightHealthProbe] = None
    leader_probe: Optional[_InFlightHealthProbe] = None

    with _HEALTH_CACHE_LOCK:
        start_gen = int(_HEALTH_CACHE.get("gen", 0))
        cached = dict(_HEALTH_CACHE["data"]) if _HEALTH_CACHE.get("data") is not None else None
        if cached is None or refresh:
            existing = _HEALTH_INFLIGHT
            if (
                existing is not None
                and existing.gen == start_gen
                and existing.ffmpeg_cfg == ffmpeg_cfg
                and (not refresh or existing.refresh)
            ):
                wait_probe = existing
            else:
                leader_probe = _InFlightHealthProbe(start_gen, refresh, ffmpeg_cfg)
                _HEALTH_INFLIGHT = leader_probe

    if cached is not None and not refresh:
        ff_ver = cached["ffmpeg_version"]
        fp_ok = cached["ffprobe_ok"]
        yt_ver = cached["ytdlp_version"]
        js_ok, js_name, js_path = cached["js_runtime_ok"], cached["js_runtime_name"], cached["js_runtime_path"]
        wv_ok, wv_ver = cached["webview2_ok"], cached["webview2_version"]
        ff_path, fp_path = cached["ffmpeg_path"], cached["ffprobe_path"]
        hw_encoders = cached.get("hw_encoders") or {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False}
        if "whisper_cuda_ready" in cached:
            cuda_ready = bool(cached["whisper_cuda_ready"])
        else:
            cuda_ready = is_cuda_whisper_ready()
            with _HEALTH_CACHE_LOCK:
                if int(_HEALTH_CACHE.get("gen", 0)) == start_gen and _HEALTH_CACHE.get("data") is not None:
                    _HEALTH_CACHE["data"]["whisper_cuda_ready"] = cuda_ready
    elif wait_probe is not None:
        wait_probe.event.wait()
        if wait_probe.error is not None:
            raise wait_probe.error
        probed = wait_probe.data or {}
        ff_path = probed.get("ffmpeg_path")
        fp_path = probed.get("ffprobe_path")
        ff_ver = probed.get("ffmpeg_version")
        fp_ok = bool(probed.get("ffprobe_ok"))
        yt_ver = probed.get("ytdlp_version")
        js_ok = bool(probed.get("js_runtime_ok"))
        js_name = str(probed.get("js_runtime_name") or "Não encontrado")
        js_path = str(probed.get("js_runtime_path") or "")
        wv_ok = bool(probed.get("webview2_ok"))
        wv_ver = str(probed.get("webview2_version") or "Não detectado")
        hw_encoders = probed.get("hw_encoders") or {"available": ["libx264"], "recommended": "libx264", "gpu_accelerated": False}
        cuda_ready = bool(probed.get("whisper_cuda_ready"))
    else:
        assert leader_probe is not None
        try:
            ff_path, fp_path = discover_ffmpeg(ffmpeg_cfg or None)
            ff_ver = _probe_binary_version([ff_path, "-version"]) if ff_path else None
            fp_ok = bool(fp_path and _probe_binary_version([fp_path, "-version"]))
            yt_ver = _get_inprocess_ytdlp_version()
            js_name_found, js_path_found = discover_js_runtime()
            js_ok = bool(js_name_found and js_path_found)
            js_name = js_name_found or "Não encontrado"
            js_path = js_path_found or ""
            wv_ok, wv_ver = _check_webview2()
            hw_encoders = discover_hw_encoders(ff_path, force_refresh=refresh)
            cuda_ready = is_cuda_whisper_ready()
            probe_data: Dict[str, Any] = {
                "ffmpeg_path": ff_path,
                "ffprobe_path": fp_path,
                "ffmpeg_version": ff_ver,
                "ffprobe_ok": fp_ok,
                "ytdlp_version": yt_ver,
                "js_runtime_ok": js_ok,
                "js_runtime_name": js_name,
                "js_runtime_path": js_path,
                "webview2_ok": wv_ok,
                "webview2_version": wv_ver,
                "hw_encoders": hw_encoders,
                "whisper_cuda_ready": cuda_ready,
            }
            with _HEALTH_CACHE_LOCK:
                if int(_HEALTH_CACHE.get("gen", 0)) == start_gen:
                    _HEALTH_CACHE["data"] = dict(probe_data)
            leader_probe.data = probe_data
        except BaseException as exc:
            leader_probe.error = exc
            raise
        finally:
            with _HEALTH_CACHE_LOCK:
                if _HEALTH_INFLIGHT is leader_probe:
                    _HEALTH_INFLIGHT = None
            leader_probe.event.set()

    disk = get_disk_usage(paths.data_dir)
    api_key = get_gemini_api_key()
    whisper_status = runner.get_model_status(settings.whisper_model)
    ffmpeg_ok = bool(ff_path and ff_ver)
    ready_for_jobs = bool(ffmpeg_ok and fp_ok)

    return {
        "ready": ready_for_jobs,
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_path": ff_path or "",
        "ffmpeg_version": ff_ver or "Não encontrado",
        "ffprobe_ok": fp_ok,
        "ffprobe_path": fp_path or "",
        "ytdlp_ok": bool(yt_ver),
        "ytdlp_version": yt_ver or "Erro ao consultar",
        "js_runtime_ok": js_ok,
        "js_runtime_name": js_name,
        "js_runtime_path": js_path,
        "webview2_ok": wv_ok,
        "webview2_version": wv_ver,
        "hw_encoders": hw_encoders,
        "gemini_ready": bool(api_key),
        "gemini_from_env": has_env_gemini_key(),
        "whisper_model": settings.whisper_model,
        "whisper_status": whisper_status,
        "whisper_cuda_ready": cuda_ready,
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "percent_used": round(disk.percent_used * 100.0, 1),
            "watermark_percent": round(settings.disk_watermark * 100.0, 1),
            "watermark_exceeded": disk.percent_used > settings.disk_watermark,
        },
        "paths": {
            "data_dir": str(paths.data_dir),
            "output_dir": str(paths.output_dir),
            "presets_dir": str(paths.presets_dir),
            "fonts_dir": str(paths.fonts_dir),
        },
    }


def _allow_private_urls() -> bool:
    return allow_private_urls()


def _is_blocked_ip(ip_obj: Any) -> bool:
    return is_blocked_ip(ip_obj)


def _validate_remote_url(url: str) -> str:
    try:
        return validate_public_http_url(url, check_redirects=True)
    except ValueError as exc:
        raise APIError(400, str(exc)) from exc


def _validate_optional_dir_path(raw: str, label: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    if "\x00" in cleaned:
        raise APIError(400, f"{label} inválido (caractere nulo).")
    if is_unc_path(cleaned):
        raise APIError(400, f"{label} não pode ser um caminho de rede UNC.")
    candidate = Path(cleaned).expanduser()
    if is_unc_path(str(candidate)):
        raise APIError(400, f"{label} não pode ser um caminho de rede UNC.")
    if not candidate.is_absolute():
        raise APIError(400, f"{label} deve ser um caminho absoluto.")
    if candidate.exists() and not candidate.is_dir():
        raise APIError(400, f"{label} aponta para um arquivo existente, não um diretório.")
    return str(candidate)


def _validate_ffmpeg_path_exists(raw: str) -> None:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return
    if "\x00" in cleaned:
        raise APIError(422, "Caminho do FFmpeg inválido (caractere nulo).")
    if is_unc_path(cleaned):
        raise APIError(422, "Caminhos de rede UNC não são permitidos para o FFmpeg.")
    candidate = Path(cleaned).expanduser()
    if candidate.is_dir():
        return
    if candidate.is_file():
        expected = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        if candidate.name.lower() != expected:
            raise APIError(
                422,
                f"O arquivo selecionado para o FFmpeg deve se chamar '{expected}'.",
            )
        return
    raise APIError(
        422,
        "Caminho do FFmpeg não encontrado. Informe um diretório existente ou o executável ffmpeg.",
    )


def _validate_job_source(raw: str) -> str:
    clean = (raw or "").strip()
    if not clean:
        raise APIError(400, "Informe uma URL (YouTube, Twitch, Kick) ou um vídeo local.")
    if clean.startswith("-"):
        raise APIError(400, "Fonte inválida: não pode iniciar com '-'.")

    parsed = urlparse(clean)
    if parsed.scheme.lower() in ("http", "https"):
        return _validate_remote_url(clean)

    local_path = resolve_local_file_path(clean)
    if local_path is not None:
        return str(local_path.resolve())

    raise APIError(
        400,
        "Fonte inválida. Use uma URL http/https válida ou selecione um arquivo de vídeo existente.",
    )


def _even(val: Any, minimum: int = 0) -> int:
    try:
        f = float(val)
        n = int(round(f)) if math.isfinite(f) else minimum
    except (TypeError, ValueError, OverflowError):
        n = minimum
    n = max(minimum, n)
    return n - (n % 2)


def _normalize_crop_dict(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    if not raw or not isinstance(raw, dict):
        return None
    return {
        "x": _even(raw.get("x", 0), 0),
        "y": _even(raw.get("y", 0), 0),
        "width": max(2, _even(raw.get("width", 480), 2)),
        "height": max(2, _even(raw.get("height", 480), 2)),
    }


def _preset_to_dict(preset: CreatorPreset) -> Dict[str, Any]:
    data = preset.model_dump(mode="json")
    data["is_builtin"] = is_builtin_preset(preset.creator_id)
    data["is_user_override"] = is_user_preset(preset.creator_id)
    return data


def _serialize_clip(
    clip: Clip,
    job: Optional[Job] = None,
    is_rerendering: bool = False,
) -> Dict[str, Any]:
    try:
        tags = json.loads(clip.hashtags) if clip.hashtags else []
        if not isinstance(tags, list):
            tags = []
    except Exception:
        tags = []
    rendered_path = Path(clip.rendered_path) if clip.rendered_path else None
    rendered_exists = bool(rendered_path and rendered_path.is_file())
    mtime_v = 0
    if rendered_exists and rendered_path is not None:
        try:
            mtime_v = int(rendered_path.stat().st_mtime_ns // 1_000_000)
        except OSError:
            mtime_v = 0
    ver_suffix = f"?v={mtime_v}" if mtime_v > 0 else ""
    ov = clip.get_render_override()
    start_time = _safe_float(clip.start_time, 0.0)
    end_time = _safe_float(clip.end_time, 0.0)
    return {
        "id": clip.id,
        "job_id": clip.job_id,
        "start_time": start_time,
        "end_time": end_time,
        "duration_seconds": round(max(0.0, end_time - start_time), 2),
        "virality_score": _safe_float(clip.virality_score, 0.0),
        "hook_strength": _safe_float(clip.hook_strength, 0.0),
        "title_overlay": clip.title_overlay or "",
        "caption_text": clip.caption_text or "",
        "hashtags": tags,
        "rendered_path": clip.rendered_path or "",
        "file_exists": rendered_exists,
        "file_size_bytes": clip.file_size_bytes or 0,
        "status": clip.status.value,
        "created_at": clip.created_at.isoformat(),
        "media_url": f"/media/clip/{clip.id}{ver_suffix}",
        "poster_url": f"/media/poster/{clip.id}{ver_suffix}",
        "preset_id": job.creator_preset_id if job else None,
        "source_url": mask_secrets(job.source_url) if job else "",
        "can_rerender": has_clip_source_media(clip, job),
        "is_rerendering": is_rerendering,
        "render_override": sanitize_json_floats(ov.model_dump(mode="json", exclude_unset=True)) if ov else None,
        "render_meta": sanitize_json_floats(clip.get_render_meta()),
    }


def _reveal_via_shell_api(target_str: str) -> bool:
    """Open Windows Explorer selecting ``target_str`` via Shell API (safe for commas/spaces)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        ole32 = ctypes.windll.ole32
        shell32 = ctypes.windll.shell32

        ole32.CoInitializeEx.argtypes = [wintypes.LPVOID, wintypes.DWORD]
        ole32.CoInitializeEx.restype = ctypes.HRESULT
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None

        shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
        shell32.ILCreateFromPathW.restype = wintypes.LPVOID
        shell32.SHOpenFolderAndSelectItems.argtypes = [
            wintypes.LPVOID,
            wintypes.UINT,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.HRESULT
        shell32.ILFree.argtypes = [wintypes.LPVOID]
        shell32.ILFree.restype = None

        # COINIT_APARTMENTTHREADED = 0x2, COINIT_DISABLE_OLE1DDE = 0x4
        hr_init = int(ole32.CoInitializeEx(None, 0x2 | 0x4))
        co_initialized = hr_init in (0, 1)  # S_OK or S_FALSE
        pidl = None
        try:
            pidl = shell32.ILCreateFromPathW(target_str)
            if not pidl:
                return False
            hr_open = int(shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0))
            return hr_open >= 0
        finally:
            if pidl:
                shell32.ILFree(pidl)
            if co_initialized:
                ole32.CoUninitialize()
    except Exception:
        return False


def _reveal_in_windows_explorer(target: Path) -> None:
    """Select ``target`` in Windows Explorer, preserving commas in paths."""
    target_str = str(target)
    if _reveal_via_shell_api(target_str):
        return
    safe_target = target_str.replace('"', "")
    subprocess.Popen(
        f'explorer.exe /select,"{safe_target}"',
        creationflags=_SUBPROCESS_FLAGS,
        env=sanitized_subprocess_env(),
    )


class APIRouter:
    """Routes REST requests from LocalGUIServer to AutoClip services."""

    def __init__(self, runner: JobRunner, native_bridge: Any = None) -> None:
        self.runner = runner
        self.native_bridge = native_bridge
        init_db()

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with get_readonly_session() as session:
            jobs = session.exec(select(Job).order_by(Job.created_at.desc()).limit(limit)).all()
            if not jobs:
                return []
            job_ids = [j.id for j in jobs]
            count_rows = session.exec(
                select(Clip.job_id, func.count(Clip.id))
                .where(Clip.job_id.in_(job_ids))
                .group_by(Clip.job_id)
            ).all()
            counts_by_job: Dict[str, int] = {str(jid): int(cnt) for jid, cnt in count_rows}
            return [
                self.runner._serialize_job_summary(job, counts_by_job.get(job.id, 0))
                for job in jobs
            ]

    _BUILTIN_PRESET_ORDER: tuple[str, ...] = ("default",)
    _RETIRED_BUILTIN_PRESETS: frozenset[str] = frozenset(
        {"video_youtube", "podcast", "tela_tutorial", "irl_studio", "collab_multicam"}
    )

    def list_presets_detailed(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for name in list_presets():
            preset = load_preset(name)
            if preset.creator_id.lower() != name.lower():
                continue
            key = preset.creator_id.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(_preset_to_dict(preset))
        order_index = {pid: idx for idx, pid in enumerate(self._BUILTIN_PRESET_ORDER)}
        result.sort(
            key=lambda item: (
                0 if item.get("is_builtin") else 1,
                order_index.get(str(item.get("creator_id") or "").lower(), 999),
                str(item.get("name") or item.get("creator_id") or "").lower(),
            )
        )
        return result

    def get_bootstrap(self) -> Dict[str, Any]:
        return {
            "health": collect_health(self.runner),
            "settings": settings_public_dict(),
            "presets": self.list_presets_detailed(),
            "jobs": self.list_jobs(),
            "schema_defaults": {
                "subtitle_preset": SubtitlePreset().model_dump(mode="json"),
                "min_virality_score": 75.0,
                "duration_target": [30.0, 65.0],
                "content_types": ["video", "live"],
                "whisper_models": list(WHISPER_MODELS_ORDER),
                "gemini_models": [
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash",
                    "gemini-4-carbon",
                    "gemini-4-argon",
                    "gemini-2.5-flash",
                    "gemini-2.5-pro",
                ],
            },
        }

    def create_job(self, body: Dict[str, Any]) -> Dict[str, Any]:
        health = collect_health(self.runner)
        if not health.get("ready"):
            if health.get("ffmpeg_ok") and not health.get("ffprobe_ok"):
                raise APIError(
                    400,
                    "FFprobe não encontrado. Configure o caminho completo do FFmpeg (incluindo ffprobe) em Configurações antes de iniciar.",
                )
            raise APIError(
                400,
                "FFmpeg não encontrado. Configure o caminho do FFmpeg em Configurações antes de iniciar.",
            )

        raw_source = body.get("source_url")
        clean_source = _validate_job_source(str(raw_source if raw_source is not None else ""))
        preset_id = str(body.get("preset_id") or load_settings().default_preset or "default").strip()
        try:
            preset_id = sanitize_preset_name(preset_id)
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc
        resolved_preset_id = resolve_preset_id(preset_id)
        if resolved_preset_id is None and preset_id.lower() in self._RETIRED_BUILTIN_PRESETS:
            resolved_preset_id = resolve_preset_id("default") or "default"
        if resolved_preset_id is None:
            raise APIError(404, f"Preset '{preset_id}' não encontrado.")
        preset_id = resolved_preset_id

        raw_max_clips = body.get("max_clips")
        if raw_max_clips is None:
            raw_max_clips = load_settings().default_max_clips
        try:
            max_clips = max(1, min(10, int(raw_max_clips)))
        except (TypeError, ValueError) as exc:
            raise APIError(400, "Quantidade máxima de clipes inválida.") from exc

        whisper_lang = str(body.get("whisper_language") or load_settings().whisper_language).strip() or "auto"
        job = self.runner.enqueue_job(
            source_url=clean_source,
            preset_id=preset_id,
            max_clips=max_clips,
            whisper_language=whisper_lang,
        )
        return self.runner._serialize_job_summary(job, clips_count=0)

    def get_job_detail(self, job_id: str) -> Dict[str, Any]:
        paths = get_paths()
        with get_readonly_session() as session:
            job = session.get(Job, job_id)
            if not job:
                raise APIError(404, f"Job '{job_id}' não encontrado.")
            clips = session.exec(
                select(Clip).where(Clip.job_id == job_id).order_by(Clip.virality_score.desc())
            ).all()
            summary = self.runner._serialize_job_summary(job, len(clips))
            retry_count = job.retry_count
            max_retries = job.max_retries
            session.expunge(job)
            for c in clips:
                session.expunge(c)

        job_dir = paths.jobs_dir / job_id
        candidates: List[Dict[str, Any]] = []
        cand_file = job_dir / "llm_candidates.json"
        if cand_file.is_file():
            try:
                raw = json.loads(cand_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    candidates = raw
                elif isinstance(raw, dict) and isinstance(raw.get("candidates"), list):
                    candidates = raw["candidates"]
            except Exception:
                pass

        signals_info, hype_curve = _load_signals_summary(
            job_id,
            job_dir / "signals_normalized.json",
        )
        has_transcript = (job_dir / "transcription_words.json").is_file()
        return {
            **summary,
            "retry_count": retry_count,
            "max_retries": max_retries,
            "has_signals": signals_info is not None,
            "signals_info": signals_info,
            "hype_curve": hype_curve,
            "has_transcript": has_transcript,
            "candidates": sanitize_json_floats(candidates),
            "clips": [_serialize_clip(c, job, self.runner.is_clip_rerendering(c.id)) for c in clips],
            "logs": self.runner.get_logs(job_id, limit=500),
        }

    def list_clips(
        self,
        job_id: Optional[str] = None,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with get_readonly_session() as session:
            query = select(Clip)
            if job_id:
                query = query.where(Clip.job_id == job_id)
            if status:
                try:
                    st = ClipStatus(status)
                    query = query.where(Clip.status == st)
                except ValueError as exc:
                    raise APIError(400, f"Status de clipe inválido: '{status}'.") from exc
            clips = session.exec(query.order_by(Clip.created_at.desc())).all()
            if search:
                q = search.strip().lower()
                if q:
                    filtered_clips: List[Clip] = []
                    for c in clips:
                        try:
                            tags = json.loads(c.hashtags) if c.hashtags else []
                            if not isinstance(tags, list):
                                tags = []
                        except Exception:
                            tags = []
                        if (
                            q in (c.title_overlay or "").lower()
                            or q in (c.caption_text or "").lower()
                            or q in c.id.lower()
                            or any(q in str(t).lower() for t in tags)
                        ):
                            filtered_clips.append(c)
                    clips = filtered_clips
            if not clips:
                return []
            matched_job_ids = {c.job_id for c in clips}
            jobs_by_id: Dict[str, Job] = {
                j.id: j
                for j in session.exec(select(Job).where(Job.id.in_(matched_job_ids))).all()
            }
            for c in clips:
                session.expunge(c)
            for j in jobs_by_id.values():
                session.expunge(j)

        return [
            _serialize_clip(c, jobs_by_id.get(c.job_id), self.runner.is_clip_rerendering(c.id))
            for c in clips
        ]

    def update_clip(self, clip_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with get_session() as session:
            clip = session.get(Clip, clip_id)
            if not clip:
                raise APIError(404, f"Clipe '{clip_id}' não encontrado.")
            if "status" in body and body["status"] is not None:
                try:
                    clip.status = ClipStatus(str(body["status"]))
                except ValueError as exc:
                    raise APIError(400, f"Status inválido: '{body['status']}'.") from exc
            if "title_overlay" in body and body["title_overlay"] is not None:
                clip.title_overlay = str(body["title_overlay"])[:80]
            if "caption_text" in body and body["caption_text"] is not None:
                clip.caption_text = str(body["caption_text"])[:500]
            session.add(clip)
            session.commit()
            session.refresh(clip)
            job = session.get(Job, clip.job_id)
            session.expunge(clip)
            if job is not None:
                session.expunge(job)
        data = _serialize_clip(clip, job, self.runner.is_clip_rerendering(clip.id))
        self.runner.bus.publish("clip_updated", data)
        return data

    def reveal_clip(self, clip_id: str) -> Dict[str, Any]:
        with get_readonly_session() as session:
            clip = session.get(Clip, clip_id)
            if not clip or not clip.rendered_path:
                raise APIError(404, "Arquivo do clipe não encontrado.")
            target = Path(clip.rendered_path).resolve()
        if not target.is_file():
            raise APIError(404, "O arquivo .mp4 não está mais no disco.")

        if sys.platform == "win32":
            _reveal_in_windows_explorer(target)
        else:
            subprocess.Popen(["xdg-open", str(target.parent)], env=sanitized_subprocess_env())
        return {"ok": True, "path": str(target)}

    def open_known_folder(self, kind: str) -> Dict[str, Any]:
        paths = get_paths()
        mapping = {
            "output": paths.output_dir,
            "data": paths.data_dir,
            "presets": paths.presets_dir,
        }
        target = mapping.get(kind)
        if not target:
            raise APIError(400, f"Pasta desconhecida: '{kind}'.")
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(target)], env=sanitized_subprocess_env())
        return {"ok": True, "path": str(target)}

    def save_preset_payload(self, preset_id: Optional[str], body: Dict[str, Any]) -> Dict[str, Any]:
        raw_id = str(preset_id or body.get("creator_id") or "").strip()
        try:
            clean_id = sanitize_preset_name(raw_id)
        except ValueError as exc:
            raise APIError(400, "ID do preset inválido. Use apenas letras, números, '-' e '_'.") from exc

        payload = dict(body)
        if clean_id.lower() == "default":
            base_default = load_preset("default").model_dump(mode="json")
            for k, v in base_default.items():
                if k not in payload:
                    payload[k] = v
            if body.get("profile_version") is None:
                payload["profile_version"] = 2
        payload["creator_id"] = clean_id
        payload["camera_crop"] = _normalize_crop_dict(payload.get("camera_crop"))
        payload["camera_2_crop"] = _normalize_crop_dict(payload.get("camera_2_crop"))
        payload["gameplay_crop"] = _normalize_crop_dict(payload.get("gameplay_crop"))

        if isinstance(payload.get("camera_zones"), list):
            norm_zones: List[Dict[str, Any]] = []
            for z in payload["camera_zones"]:
                if not isinstance(z, dict):
                    continue
                zc = dict(z)
                zc["camera_crop"] = _normalize_crop_dict(zc.get("camera_crop"))
                zc["camera_2_crop"] = _normalize_crop_dict(zc.get("camera_2_crop"))
                zc["gameplay_crop"] = _normalize_crop_dict(zc.get("gameplay_crop"))
                norm_zones.append(zc)
            payload["camera_zones"] = norm_zones

        if isinstance(payload.get("subtitle_preset"), dict):
            sub = dict(payload["subtitle_preset"])
            font_name = str(sub.get("font_name") or "").strip()
            sub["font_name"] = font_name or "Montserrat ExtraBold"
            if sub.get("border_style") is None:
                sub.pop("border_style", None)
            elif isinstance(sub.get("border_style"), str):
                bs_str = sub["border_style"].strip()
                if not re.fullmatch(r"-?[0-9]+", bs_str):
                    raise APIError(422, "Dados do preset inválidos: border_style deve ser um inteiro.")
                sub["border_style"] = int(bs_str)
            if sub.get("back_color") is None or str(sub.get("back_color")).strip() == "":
                sub.pop("back_color", None)
            for int_key in ("margin_l", "margin_r"):
                if int_key not in sub:
                    continue
                if sub[int_key] is None:
                    sub.pop(int_key, None)
                elif isinstance(sub[int_key], float):
                    if not math.isfinite(sub[int_key]):
                        raise APIError(422, f"Valor numérico inválido para '{int_key}'.")
                    sub[int_key] = int(round(sub[int_key]))
            for float_key in ("outline_width", "shadow_depth"):
                if float_key in sub and sub[float_key] is None:
                    sub.pop(float_key, None)
            if sub.get("nle_template_id") == "":
                sub["nle_template_id"] = None
            payload["subtitle_preset"] = sub
        elif "subtitle_preset" in payload and payload["subtitle_preset"] is None:
            payload.pop("subtitle_preset", None)

        for default_key in ("irl_focus_mode", "no_face_behavior", "multi_cam_behavior", "camera_stability", "content_type"):
            if payload.get(default_key) in (None, ""):
                payload.pop(default_key, None)
        if "description" in payload:
            payload["description"] = str(payload.get("description") or "").strip()[:280]
        if payload.get("nle_framing_template_id") == "":
            payload["nle_framing_template_id"] = None

        try:
            if isinstance(payload.get("subtitle_preset"), dict):
                payload["subtitle_preset"] = SubtitlePreset.model_validate(payload["subtitle_preset"])

            preset = CreatorPreset.model_validate(payload)
        except Exception as exc:
            raise APIError(422, f"Dados do preset inválidos: {exc}") from exc

        save_preset(preset)
        res = _preset_to_dict(preset)
        self.runner.bus.publish("preset_saved", res)
        return res

    def _settings_write_lock_ctx(self):
        data_dir_lock = getattr(self.runner, "_data_dir_lock", None)
        if data_dir_lock is not None and hasattr(data_dir_lock, "write_lock"):
            return data_dir_lock.write_lock()
        if data_dir_lock is not None:
            return data_dir_lock
        return contextlib.nullcontext()

    def remove_preset(self, preset_id: str) -> Dict[str, Any]:
        try:
            clean_id = sanitize_preset_name(preset_id)
            removed = delete_preset(clean_id)
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc
        if not removed:
            raise APIError(404, f"Preset personalizado '{clean_id}' não encontrado.")
        if is_builtin_preset(clean_id):
            restored = load_preset(clean_id)
            self.runner.bus.publish("preset_saved", _preset_to_dict(restored))
        else:
            settings_changed = False
            with self._settings_write_lock_ctx():
                current_settings = load_settings()
                if current_settings.default_preset.lower() == clean_id.lower() and clean_id.lower() != "default":
                    updated_settings = current_settings.model_copy(update={"default_preset": "default"})
                    save_settings(updated_settings)
                    settings_changed = True
            if settings_changed:
                self.runner.bus.publish("settings_updated", settings_public_dict())
            self.runner.bus.publish("preset_deleted", {"creator_id": clean_id})
        return {"ok": True, "creator_id": clean_id}

    def update_settings_payload(self, body: Dict[str, Any]) -> Dict[str, Any]:
        clear_key = bool(body.get("clear_gemini_api_key"))
        new_key = (
            str(body["gemini_api_key"]).strip()
            if ("gemini_api_key" in body and body["gemini_api_key"] is not None)
            else ""
        )

        with self._settings_write_lock_ctx():
            current = load_settings()
            merged = current.model_dump()
            for key in merged:
                if key in body and body[key] is not None:
                    merged[key] = body[key]

            try:
                validated = AppSettings.model_validate(merged)
            except Exception as exc:
                raise APIError(422, f"Configuração inválida: {exc}") from exc

            norm_data_dir = _validate_optional_dir_path(validated.data_dir, "Diretório de dados (data_dir)")
            norm_output_dir = _validate_optional_dir_path(validated.output_dir, "Diretório de saída (output_dir)")
            if norm_data_dir != validated.data_dir or norm_output_dir != validated.output_dir:
                validated = validated.model_copy(
                    update={"data_dir": norm_data_dir, "output_dir": norm_output_dir}
                )

            if (
                "ffmpeg_path" in body
                and body["ffmpeg_path"] is not None
                and validated.ffmpeg_path != current.ffmpeg_path
            ):
                _validate_ffmpeg_path_exists(validated.ffmpeg_path)

            current_norm_data_dir = (
                str(Path(current.data_dir.strip()).expanduser()) if current.data_dir.strip() else ""
            )
            effective_old_data_dir = get_paths().data_dir
            has_rerenders = self.runner.has_active_rerenders()
            data_dir_changed = validated.data_dir != current_norm_data_dir
            if data_dir_changed and (self.runner.has_pending_or_active_jobs() or has_rerenders):
                raise APIError(
                    409,
                    "Aguarde ou cancele os jobs ativos/na fila e re-renderizações antes de alterar a pasta de dados (SQLite).",
                )

            keyring_mutated = False
            prev_stored_key: Optional[str] = None
            try:
                if clear_key:
                    prev_stored_key = get_stored_gemini_api_key()
                    delete_gemini_api_key()
                    keyring_mutated = True
                elif new_key:
                    prev_stored_key = get_stored_gemini_api_key()
                    try:
                        set_gemini_api_key(new_key)
                    except RuntimeError as exc:
                        raise APIError(503, str(exc)) from exc
                    keyring_mutated = True

                try:
                    save_settings(validated)
                except Exception:
                    if keyring_mutated:
                        try:
                            if prev_stored_key:
                                set_gemini_api_key(prev_stored_key)
                            else:
                                delete_gemini_api_key()
                        except Exception:
                            pass
                    raise

                effective_data_dir_changed = data_dir_changed or (get_paths().data_dir != effective_old_data_dir)
                if effective_data_dir_changed:
                    clear_signals_cache()
                    self.runner.on_data_dir_changed()
            finally:
                invalidate_health_cache()

        pub = settings_public_dict()
        self.runner.bus.publish("settings_updated", pub)
        return pub

    def test_gemini(self, body: Dict[str, Any]) -> Dict[str, Any]:
        candidate_key = str(body.get("api_key") or "").strip() or (get_gemini_api_key() or "")
        preferred = str(body.get("gemini_model") or load_settings().gemini_model or DEFAULT_GEMINI_MODEL)
        return validate_gemini_key(candidate_key, preferred_model=preferred)

    def _capture_frame_from_body(self, body: Dict[str, Any]) -> bytes:
        source = str(body.get("source") or "").strip()
        if not source or source.startswith("-"):
            raise APIError(400, "Fonte inválida para captura.")
        if not source.startswith("job:"):
            parsed = urlparse(source)
            if parsed.scheme.lower() in ("http", "https"):
                source = _validate_remote_url(source)
            elif parsed.scheme and len(parsed.scheme) > 1 and resolve_local_file_path(source) is None:
                raise APIError(400, "Fonte inválida para captura.")
        try:
            ts = float(body.get("timestamp", 5.0))
        except (TypeError, ValueError) as exc:
            raise APIError(400, "Timestamp inválido para captura.") from exc
        if not math.isfinite(ts):
            raise APIError(400, "Timestamp inválido (NaN/Inf).")
        settings = load_settings()
        try:
            return capture_frame_jpeg(
                source=source,
                timestamp=ts,
                ffmpeg_path=settings.ffmpeg_path.strip() or None,
            )
        except FileNotFoundError as exc:
            raise APIError(404, str(exc)) from exc
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc
        except Exception as exc:
            raise APIError(502, mask_secrets(str(exc))) from exc

    def capture_frame(self, body: Dict[str, Any]) -> bytes:
        return self._capture_frame_from_body(body)

    def suggest_preset_layout(self, body: Dict[str, Any]) -> Dict[str, Any]:
        jpeg_bytes = self._capture_frame_from_body(body)
        try:
            if "prefer_irl" in body and "prefer_irl" in inspect.signature(suggest_layout_from_jpeg).parameters:
                return suggest_layout_from_jpeg(jpeg_bytes, prefer_irl=bool(body.get("prefer_irl")))
            return suggest_layout_from_jpeg(jpeg_bytes)
        except Exception as exc:
            raise APIError(500, f"Falha na detecção automática de layout: {mask_secrets(str(exc))}") from exc

    def detect_preset_faces(self, body: Dict[str, Any]) -> Dict[str, Any]:
        jpeg_bytes = self._capture_frame_from_body(body)
        try:
            return detect_faces_from_jpeg(jpeg_bytes)
        except Exception as exc:
            raise APIError(500, f"Falha ao detectar rostos no quadro: {mask_secrets(str(exc))}") from exc

    def capture_clip_frame(self, clip_id: str, timestamp_rel: float = 1.0) -> bytes:
        try:
            ts_val = float(timestamp_rel)
        except (TypeError, ValueError) as exc:
            raise APIError(400, "Timestamp inválido.") from exc
        if not math.isfinite(ts_val):
            raise APIError(400, "Timestamp inválido (NaN/Inf).")
        with get_readonly_session() as session:
            clip = session.get(Clip, clip_id)
            if not clip:
                raise APIError(404, f"Clipe '{clip_id}' não encontrado.")
            job = session.get(Job, clip.job_id)
            if job is not None:
                session.expunge(job)
            session.expunge(clip)

        settings = load_settings()
        try:
            return capture_clip_raw_frame_jpeg(
                clip=clip,
                job=job,
                timestamp_rel=ts_val,
                ffmpeg_path=settings.ffmpeg_path.strip() or None,
            )
        except FileNotFoundError as exc:
            raise APIError(404, str(exc)) from exc
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc
        except Exception as exc:
            raise APIError(502, mask_secrets(str(exc))) from exc

    def detect_clip_faces(self, clip_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            ts_rel = float(body.get("timestamp", 1.0))
        except (TypeError, ValueError) as exc:
            raise APIError(400, "Timestamp inválido para detecção facial.") from exc
        if not math.isfinite(ts_rel):
            raise APIError(400, "Timestamp inválido (NaN/Inf).")
        jpeg_bytes = self.capture_clip_frame(clip_id, timestamp_rel=ts_rel)
        try:
            return detect_faces_from_jpeg(jpeg_bytes)
        except Exception as exc:
            raise APIError(500, f"Falha ao detectar rostos no clipe: {mask_secrets(str(exc))}") from exc

    def rerender_clip(self, clip_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        override_body = dict(body or {})
        for crop_key in ("camera_crop", "camera_2_crop", "gameplay_crop"):
            if crop_key in override_body and (
                override_body[crop_key] is None or isinstance(override_body[crop_key], dict)
            ):
                override_body[crop_key] = _normalize_crop_dict(override_body[crop_key])
        for opt_key in ("irl_focus_mode", "no_face_behavior", "multi_cam_behavior", "camera_stability", "subtitle_back_color"):
            if override_body.get(opt_key) == "":
                override_body[opt_key] = None
        if override_body.get("subtitle_border_style") is not None:
            bs = override_body["subtitle_border_style"]
            if isinstance(bs, str):
                bs_str = bs.strip()
                if not re.fullmatch(r"-?[0-9]+", bs_str):
                    raise APIError(
                        422,
                        "Override de renderização inválido: subtitle_border_style deve ser um inteiro.",
                    )
                override_body["subtitle_border_style"] = int(bs_str)
        try:
            return self.runner.rerender_clip(
                clip_id=clip_id,
                override_dict=override_body,
                serialize_fn=_serialize_clip,
            )
        except KeyError as exc:
            msg = str(exc.args[0] if exc.args else exc)
            raise APIError(404, msg) from exc
        except FileNotFoundError as exc:
            raise APIError(409, str(exc)) from exc
        except RuntimeError as exc:
            raise APIError(409, str(exc)) from exc
        except Exception as exc:
            raise APIError(422, f"Override de renderização inválido: {mask_secrets(str(exc))}") from exc

    def cancel_rerender_clip(self, clip_id: str) -> Dict[str, Any]:
        """Cancel an active or queued single-clip re-render."""
        ok = self.runner.cancel_rerender(clip_id)
        if not ok:
            with get_readonly_session() as session:
                exists = session.get(Clip, clip_id) is not None
            if not exists:
                raise APIError(404, f"Clipe '{clip_id}' não encontrado.")
            raise APIError(409, f"Clipe '{clip_id}' não possui re-renderização em andamento.")
        return {"ok": True, "id": clip_id, "cancelled": True}

    def export_diagnostics_zip(self, job_id: Optional[str] = None) -> bytes:
        """Bundle masked health, settings, jobs, and recent job logs/checkpoints into a ZIP archive."""
        paths = get_paths()
        jobs = self.list_jobs(limit=50)
        target_ids: List[str]
        if job_id and str(job_id).strip():
            target_ids = [str(job_id).strip()]
        else:
            target_ids = [str(j["id"]) for j in jobs[:3] if j.get("id")]

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "health.json",
                mask_secrets(
                    json.dumps(
                        sanitize_json_floats(collect_health(self.runner, refresh=False)),
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    )
                ),
            )
            diag_settings = dict(settings_public_dict())
            diag_settings.pop("api_key_preview", None)
            zf.writestr(
                "settings.json",
                mask_secrets(
                    json.dumps(
                        sanitize_json_floats(diag_settings),
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    )
                ),
            )
            zf.writestr(
                "jobs.json",
                mask_secrets(
                    json.dumps(
                        sanitize_json_floats(jobs),
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    )
                ),
            )
            for jid in target_ids:
                safe_jid = re.sub(r"[^a-zA-Z0-9_\-]", "_", jid)
                job_dir = paths.jobs_dir / safe_jid
                log_file = job_dir / "gui.log"
                if log_file.is_file():
                    try:
                        with self.runner._log_file_lock:
                            log_text = (
                                log_file.read_text(encoding="utf-8", errors="replace")
                                if log_file.is_file()
                                else ""
                            )
                        if log_text:
                            zf.writestr(
                                f"jobs/{safe_jid}/gui.log",
                                mask_secrets(log_text),
                            )
                    except OSError:
                        pass
                ckpt_file = job_dir / "checkpoint_state.json"
                if ckpt_file.is_file():
                    try:
                        zf.writestr(
                            f"jobs/{safe_jid}/checkpoint_state.json",
                            mask_secrets(ckpt_file.read_text(encoding="utf-8", errors="replace")),
                        )
                    except OSError:
                        pass
        return buf.getvalue()
