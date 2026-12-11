"""Cross-platform path resolution, resource discovery, and runtime configuration."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    load_dotenv()
except (PermissionError, OSError):
    pass


@dataclass(frozen=True)
class AppPaths:
    """Resolved runtime filesystem paths for AutoClip."""

    app_root: Path
    data_dir: Path
    jobs_dir: Path
    db_path: Path
    output_dir: Path
    presets_dir: Path
    builtin_presets_dir: Path
    fonts_dir: Path
    models_dir: Path
    settings_path: Path
    thumbnail_cache_dir: Path
    logs_dir: Path

    def ensure_dirs(self) -> None:
        """Ensure writable runtime directories exist."""
        for directory in (
            self.app_root,
            self.data_dir,
            self.jobs_dir,
            self.db_path.parent,
            self.output_dir,
            self.presets_dir,
            self.thumbnail_cache_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def default_cpu_threads() -> int:
    """Return sensible default CPU thread count for Whisper and FFmpeg workers."""
    return min(8, max(2, (os.cpu_count() or 4) // 2))


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(min_val, min(max_val, int(raw)))
    except ValueError:
        return default


class PipelineSettings(BaseModel):
    """Runtime settings for pipeline execution."""

    whisper_model: str = Field(
        default_factory=lambda: os.getenv("WHISPER_MODEL", "small").strip() or "small"
    )
    whisper_language: str = Field(
        default_factory=lambda: os.getenv("WHISPER_LANGUAGE", "auto").strip() or "auto"
    )
    whisper_device: str = Field(
        default_factory=lambda: os.getenv("WHISPER_DEVICE", "auto").strip() or "auto"
    )
    whisper_compute_type: str = Field(
        default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip() or "int8"
    )
    whisper_cpu_threads: int = Field(
        default_factory=lambda: _env_int("WHISPER_CPU_THREADS", default_cpu_threads(), 1, 32),
        ge=1,
        le=32,
    )
    whisper_beam_size: int = Field(default=3, ge=1, le=10)
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("AUTOCLIP_GEMINI_MODEL", "gemini-4-hydrogen").strip()
        or "gemini-4-hydrogen"
    )
    gemini_fallback_models: Tuple[str, ...] = ("gemini-3.8-flash", "gemini-2.5-flash")
    output_language: str = Field(
        default_factory=lambda: os.getenv("AUTOCLIP_OUTPUT_LANGUAGE", "pt-br").strip() or "pt-br"
    )
    disk_watermark: float = Field(default=0.85, ge=0.5, le=0.98)
    ffmpeg_path: Optional[str] = None
    render_threads: int = Field(default_factory=default_cpu_threads, ge=1, le=16)
    render_encoder: str = "auto"
    enable_parallel_render: bool = True
    enable_face_tracking: bool = True
    enable_scene_cut_snap: bool = True
    precise_segment_cuts: bool = True


def resource_dir() -> Path:
    """Return the root directory containing bundled assets (presets, fonts, web)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)

    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "configs" / "presets").exists():
        return repo_root

    pkg_data = Path(__file__).resolve().parents[1] / "_data"
    if pkg_data.exists():
        return pkg_data
    return repo_root


def builtin_presets_dir() -> Path:
    """Return read-only built-in presets directory."""
    return resource_dir() / "configs" / "presets"


def _bundled_assets_subdir(subdir: str) -> Path:
    """Return directory for a bundled assets subdirectory (fonts, models, etc.)."""
    candidate = resource_dir() / "assets" / subdir
    if candidate.exists():
        return candidate
    pkg_assets = Path(__file__).resolve().parents[1] / "_data" / "assets" / subdir
    if pkg_assets.exists():
        return pkg_assets
    return candidate


def bundled_fonts_dir() -> Path:
    """Return directory containing bundled TrueType subtitle fonts."""
    return _bundled_assets_subdir("fonts")


def bundled_models_dir() -> Path:
    """Return directory containing bundled ONNX vision models."""
    return _bundled_assets_subdir("models")


def web_dir() -> Path:
    """Return directory containing static frontend files for the desktop GUI."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        frozen_web = Path(sys._MEIPASS) / "src" / "gui" / "web"
        if frozen_web.exists():
            return frozen_web
    return Path(__file__).resolve().parents[1] / "gui" / "web"


def get_videos_dir() -> Path:
    """Resolve the user's OS Videos directory (supports localized Windows folders)."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            import uuid

            folder_id = uuid.UUID("{18989B1D-99B5-455B-841C-AB7C74E4DDFC}")
            guid_bytes = folder_id.bytes_le

            class GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", wintypes.BYTE * 8),
                ]

            guid = GUID.from_buffer_copy(guid_bytes)
            path_ptr = ctypes.c_wchar_p()
            shell32 = ctypes.windll.shell32
            ole32 = ctypes.windll.ole32
            hr = shell32.SHGetKnownFolderPath(
                ctypes.byref(guid), 0, None, ctypes.byref(path_ptr)
            )
            try:
                if hr == 0 and path_ptr.value:
                    return Path(path_ptr.value)
            finally:
                if path_ptr:
                    ole32.CoTaskMemFree(path_ptr)
        except Exception:
            pass
    return Path.home() / "Videos"


def default_app_root() -> Path:
    """Return OS-appropriate application data root (honors AUTOCLIP_APP_DIR)."""
    env_app = os.environ.get("AUTOCLIP_APP_DIR", "").strip()
    if env_app:
        return Path(env_app)
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / "AutoClip"

    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "autoclip"


def _read_bootstrap_dirs(settings_path: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Read user-configured data_dir/output_dir from settings.json if available."""
    if not settings_path.is_file():
        return None, None
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None, None
        data_raw = str(raw.get("data_dir") or "").strip()
        out_raw = str(raw.get("output_dir") or "").strip()
        return (
            Path(data_raw).expanduser() if data_raw else None,
            Path(out_raw).expanduser() if out_raw else None,
        )
    except Exception:
        return None, None


def get_paths(
    data_dir_override: Optional[Path] = None,
    output_dir_override: Optional[Path] = None,
) -> AppPaths:
    """Resolve current AutoClip filesystem paths with env and settings overrides."""
    app_root = default_app_root()
    settings_path = app_root / "settings.json"
    cfg_data_dir, cfg_output_dir = _read_bootstrap_dirs(settings_path)

    env_data = os.environ.get("AUTOCLIP_DATA_DIR", "").strip()
    if data_dir_override is not None:
        data_dir = Path(data_dir_override).expanduser()
    elif env_data:
        data_dir = Path(env_data).expanduser()
    elif cfg_data_dir is not None:
        data_dir = cfg_data_dir
    else:
        data_dir = app_root

    env_output = os.environ.get("AUTOCLIP_OUTPUT_DIR", "").strip()
    if output_dir_override is not None:
        output_dir = Path(output_dir_override).expanduser()
    elif env_output:
        output_dir = Path(env_output).expanduser()
    elif cfg_output_dir is not None:
        output_dir = cfg_output_dir
    else:
        output_dir = get_videos_dir() / "AutoClip"

    env_db = os.environ.get("AUTOCLIP_DB_PATH", "").strip()
    db_path = Path(env_db) if env_db else (data_dir / "autoclip.db")

    env_presets = os.environ.get("AUTOCLIP_PRESETS_DIR", "").strip()
    presets_dir = Path(env_presets) if env_presets else (data_dir / "presets")

    return AppPaths(
        app_root=app_root,
        data_dir=data_dir,
        jobs_dir=data_dir / "jobs",
        db_path=db_path,
        output_dir=output_dir,
        presets_dir=presets_dir,
        builtin_presets_dir=builtin_presets_dir(),
        fonts_dir=bundled_fonts_dir(),
        models_dir=bundled_models_dir(),
        settings_path=settings_path,
        thumbnail_cache_dir=data_dir / "cache" / "thumbnails",
        logs_dir=data_dir / "logs",
    )


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for safe single-quoted embedding inside FFmpeg filtergraphs."""
    return (
        path.resolve()
        .as_posix()
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "'\\\\\\''")
    )


def _windows_winget_bins(patterns: Tuple[str, ...]) -> list[Path]:
    """Locate binaries under Windows WinGet package directories."""
    if os.name != "nt":
        return []
    found: list[Path] = []
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
    if not winget_pkgs.is_dir():
        return found
    for pattern in patterns:
        for match in winget_pkgs.glob(pattern):
            if os.path.isfile(str(match)):
                found.append(match)
    return found


def discover_js_runtime() -> Tuple[Optional[str], Optional[str]]:
    """Locate an available JavaScript runtime (deno, node, or bun) for yt-dlp YouTube EJS."""
    candidates: list[Tuple[str, Optional[str], Tuple[str, ...]]] = [
        ("deno", shutil.which("deno"), ("DenoLand.Deno*/*/deno.exe", "DenoLand.Deno*/deno.exe")),
        ("node", shutil.which("node"), ("OpenJS.NodeJS*/*/node.exe", "OpenJS.NodeJS*/node.exe")),
        ("bun", shutil.which("bun"), ("Oven-sh.Bun*/*/bun.exe", "Oven-sh.Bun*/bun.exe")),
    ]
    for name, which_path, patterns in candidates:
        if which_path and os.path.isfile(which_path):
            return name, which_path
        for win_path in _windows_winget_bins(patterns):
            return name, str(win_path)
    return None, None


def _score_ffmpeg_candidate(path: Path) -> Tuple[int, str]:
    """Rank FFmpeg binaries so stable release builds precede git-master snapshots."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    lower = str(resolved).lower()
    if "yt-dlp.ffmpeg" in lower or "n-125875" in lower:
        return (2, lower)
    if "gyan.ffmpeg" in lower:
        return (0, lower)
    return (1, lower)


def discover_ffmpeg(configured_path: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Locate ffmpeg and ffprobe executables, avoiding known unstable PATH shadows when possible."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add_candidate(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved).lower()
        if key not in seen and os.path.isfile(str(resolved)):
            if os.name != "nt" and not os.access(str(resolved), os.X_OK):
                return
            seen.add(key)
            candidates.append(resolved)

    if configured_path:
        cfg = Path(configured_path).expanduser()
        if os.path.isdir(str(cfg)):
            _add_candidate(cfg / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
        else:
            _add_candidate(cfg)

    if not candidates:
        exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if not entry:
                continue
            _add_candidate(Path(entry.strip('"')) / exe_name)
        for win_cand in _windows_winget_bins(
            ("Gyan.FFmpeg*/*/bin/ffmpeg.exe", "Gyan.FFmpeg*/**/ffmpeg.exe")
        ):
            _add_candidate(win_cand)
        if os.name == "nt":
            _add_candidate(Path("C:/ffmpeg/bin/ffmpeg.exe"))
        if not candidates:
            which_ff = shutil.which("ffmpeg")
            if which_ff:
                _add_candidate(Path(which_ff))
        if candidates:
            candidates.sort(key=_score_ffmpeg_candidate)

    if not candidates:
        which_fp = shutil.which("ffprobe")
        return None, which_fp

    ffmpeg_exe = candidates[0]
    probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    sibling_probe = ffmpeg_exe.parent / probe_name
    if os.path.isfile(str(sibling_probe)):
        return str(ffmpeg_exe), str(sibling_probe)
    return str(ffmpeg_exe), shutil.which("ffprobe")
