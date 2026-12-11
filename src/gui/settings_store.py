"""Persistent application settings and Windows Credential Manager secret storage."""

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.core.config import PipelineSettings, default_app_root, default_cpu_threads, get_paths
from src.core.database import init_db, reset_engine
from src.core.fsm import atomic_replace_with_retry
from src.core.presets import sanitize_preset_name
from src.core.security import is_unc_path
from src.llm_engine.gemini_client import DEFAULT_GEMINI_MODEL

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "AutoClip"
KEYRING_USERNAME = "gemini_api_key"
_SETTINGS_LOCK = threading.Lock()
WHISPER_MODELS_ORDER = ("tiny", "base", "small", "medium", "large-v3")
ALLOWED_WHISPER_MODELS = frozenset(WHISPER_MODELS_ORDER)
ALLOWED_WHISPER_DEVICES = frozenset({"cpu", "cuda", "auto"})
ALLOWED_WHISPER_COMPUTE_TYPES = frozenset({"int8", "int8_float16", "float16", "float32", "default"})
ALLOWED_RENDER_ENCODERS = frozenset({"auto", "h264_nvenc", "h264_amf", "h264_qsv", "libx264"})


def _validate_choice(val: object, allowed: frozenset[str], label: str) -> str:
    cleaned = str(val or "").strip()
    if cleaned not in allowed:
        raise ValueError(f"{label} inválido: '{cleaned}'. Permitidos: {sorted(allowed)}")
    return cleaned


class AppSettings(BaseModel):
    """User-configurable desktop application settings."""

    whisper_model: str = "small"
    whisper_language: str = "auto"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = Field(default_factory=default_cpu_threads, ge=1, le=32)
    whisper_beam_size: int = Field(default=3, ge=1, le=10)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    output_language: str = "pt-br"
    default_max_clips: int = Field(default=3, ge=1, le=10)
    default_preset: str = "default"
    data_dir: str = ""
    output_dir: str = ""
    ffmpeg_path: str = ""
    disk_watermark: float = Field(default=0.85, ge=0.5, le=0.98)
    render_threads: int = Field(default_factory=default_cpu_threads, ge=1, le=16)
    render_encoder: str = "auto"
    enable_parallel_render: bool = True
    enable_face_tracking: bool = True
    enable_scene_cut_snap: bool = True
    theme: Literal["system", "dark", "light"] = "dark"
    setup_completed: bool = False

    @field_validator("whisper_model", mode="before")
    @classmethod
    def validate_whisper_model(cls, val: object) -> str:
        return _validate_choice(val, ALLOWED_WHISPER_MODELS, "Modelo Whisper")

    @field_validator("whisper_device", mode="before")
    @classmethod
    def validate_whisper_device(cls, val: object) -> str:
        return _validate_choice(val, ALLOWED_WHISPER_DEVICES, "Dispositivo Whisper")

    @field_validator("whisper_compute_type", mode="before")
    @classmethod
    def validate_whisper_compute_type(cls, val: object) -> str:
        return _validate_choice(val, ALLOWED_WHISPER_COMPUTE_TYPES, "Tipo de computação Whisper")

    @field_validator("render_encoder", mode="before")
    @classmethod
    def validate_render_encoder(cls, val: object) -> str:
        return _validate_choice(val, ALLOWED_RENDER_ENCODERS, "Encoder de renderização")

    @field_validator("ffmpeg_path", mode="before")
    @classmethod
    def validate_ffmpeg_path(cls, val: object) -> str:
        if val is None:
            return ""
        cleaned = str(val).strip()
        if not cleaned:
            return ""
        if "\x00" in cleaned:
            raise ValueError("Caminho do FFmpeg inválido (caractere nulo).")
        if is_unc_path(cleaned):
            raise ValueError("Caminhos de rede UNC não são permitidos para o FFmpeg.")
        candidate = Path(cleaned).expanduser()
        expected = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        if candidate.is_dir():
            return cleaned
        if candidate.is_file():
            if candidate.name.lower() != expected:
                raise ValueError(
                    f"O arquivo selecionado para o FFmpeg deve se chamar '{expected}'."
                )
            return cleaned
        if (
            not cleaned.endswith(("/", "\\"))
            and candidate.suffix.lower() in (".exe", ".bat", ".cmd", ".com", ".ps1", ".sh", ".py", ".dll")
            and candidate.name.lower() != expected
        ):
            raise ValueError(
                f"O arquivo selecionado para o FFmpeg deve se chamar '{expected}'."
            )
        return cleaned

    @field_validator("gemini_model", mode="before")
    @classmethod
    def validate_gemini_model(cls, val: object) -> str:
        cleaned = str(val or "").strip()
        if not cleaned:
            raise ValueError("Modelo Gemini padrão não pode ficar vazio.")
        return cleaned

    @field_validator("default_preset", mode="before")
    @classmethod
    def validate_default_preset(cls, val: object) -> str:
        cleaned = str(val or "").strip()
        if not cleaned:
            raise ValueError("Preset padrão inválido.")
        return sanitize_preset_name(cleaned)

    def to_pipeline_settings(self) -> PipelineSettings:
        """Convert UI settings to execution PipelineSettings."""
        return PipelineSettings(
            whisper_model=self.whisper_model,
            whisper_language=self.whisper_language,
            whisper_device=self.whisper_device,
            whisper_compute_type=self.whisper_compute_type,
            whisper_cpu_threads=self.whisper_cpu_threads,
            whisper_beam_size=self.whisper_beam_size,
            gemini_model=self.gemini_model,
            output_language=self.output_language,
            disk_watermark=self.disk_watermark,
            ffmpeg_path=self.ffmpeg_path.strip() or None,
            render_threads=self.render_threads,
            render_encoder=self.render_encoder,
            enable_parallel_render=self.enable_parallel_render,
            enable_face_tracking=self.enable_face_tracking,
            enable_scene_cut_snap=self.enable_scene_cut_snap,
        )


def _settings_file_path() -> Path:
    return default_app_root() / "settings.json"


def has_env_gemini_key() -> bool:
    """Return True if GEMINI_API_KEY is explicitly defined in process environment."""
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def get_stored_gemini_api_key() -> Optional[str]:
    """Read Gemini API key stored strictly in OS Credential Manager (keyring)."""
    try:
        import keyring

        stored = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        return stored.strip() if stored and stored.strip() else None
    except Exception:
        return None


def get_gemini_api_key() -> Optional[str]:
    """Read Gemini API key from environment override or OS credential store."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    return get_stored_gemini_api_key()


def set_gemini_api_key(api_key: str) -> None:
    """Persist Gemini API key securely in OS Credential Manager (keyring)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        delete_gemini_api_key()
        return
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, cleaned)
    except Exception as exc:
        raise RuntimeError(f"Não foi possível salvar a chave no cofre do sistema: {exc}") from exc


def delete_gemini_api_key() -> None:
    """Remove stored Gemini API key from OS Credential Manager if present."""
    try:
        import keyring

        keyring.delete_password(KEYRING_SERVICE, KEYRING_USERNAME)
    except Exception:
        pass


def load_settings() -> AppSettings:
    """Load persisted AppSettings from disk or return clean defaults."""
    path = _settings_file_path()
    with _SETTINGS_LOCK:
        if not path.is_file():
            return AppSettings()

        text: Optional[str] = None
        last_io_exc: Optional[OSError] = None
        corrupt_exc: Optional[Exception] = None
        for attempt in range(5):
            try:
                text = path.read_text(encoding="utf-8")
                break
            except FileNotFoundError:
                return AppSettings()
            except UnicodeDecodeError as exc:
                corrupt_exc = exc
                break
            except (PermissionError, OSError) as exc:
                last_io_exc = exc
                if attempt < 4:
                    time.sleep(0.05 * (attempt + 1))

        if text is None and corrupt_exc is None:
            raise last_io_exc if last_io_exc is not None else OSError(f"Falha ao ler {path}")

        raw: Any = None
        try:
            if corrupt_exc is not None:
                raise corrupt_exc
            raw = json.loads(text)  # type: ignore[arg-type]
            if isinstance(raw, dict):
                return AppSettings.model_validate(raw)
            raise ValueError("settings.json root is not a JSON object")
        except ValidationError as exc:
            locs = {err.get("loc") for err in exc.errors()}
            if isinstance(raw, dict) and locs == {("ffmpeg_path",)}:
                logger.warning(
                    "Invalid ffmpeg_path in settings.json (%s); clearing only ffmpeg_path and preserving remaining settings.",
                    exc,
                )
                fallback_raw = dict(raw)
                fallback_raw["ffmpeg_path"] = ""
                try:
                    return AppSettings.model_validate(fallback_raw)
                except (ValueError, ValidationError):
                    pass
            logger.warning("Corrupted settings.json at %s (%s); backing up to .json.bak and using defaults.", path, exc)
            try:
                shutil.copy2(path, path.with_suffix(".json.bak"))
            except OSError:
                pass
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Corrupted settings.json at %s (%s); backing up to .json.bak and using defaults.", path, exc)
            try:
                shutil.copy2(path, path.with_suffix(".json.bak"))
            except OSError:
                pass
    return AppSettings()


def save_settings(new_settings: AppSettings) -> AppSettings:
    """Atomically save AppSettings and re-initialize runtime paths/DB if needed."""
    with _SETTINGS_LOCK:
        old_paths = get_paths()
        raw_data_dir = new_settings.data_dir.strip()
        raw_out_dir = new_settings.output_dir.strip()
        data_override = Path(raw_data_dir).expanduser() if raw_data_dir else None
        out_override = Path(raw_out_dir).expanduser() if raw_out_dir else None
        if data_override is not None or out_override is not None:
            new_settings = new_settings.model_copy(
                update={
                    "data_dir": str(data_override) if data_override is not None else "",
                    "output_dir": str(out_override) if out_override is not None else "",
                }
            )
        if data_override is not None:
            data_override.mkdir(parents=True, exist_ok=True)
        if out_override is not None:
            out_override.mkdir(parents=True, exist_ok=True)

        path = _settings_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = new_settings.model_dump_json(indent=2)

        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="settings_", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            atomic_replace_with_retry(tmp_path, path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        # Recompute paths AFTER settings.json is written so clearing to "" falls back to defaults.
        effective_new_paths = get_paths()
        effective_new_paths.ensure_dirs()
        if old_paths.db_path != effective_new_paths.db_path:
            reset_engine()
            init_db()
    return new_settings


def settings_public_dict() -> Dict[str, Any]:
    """Return UI-safe settings dictionary (never exposing raw API key)."""
    s = load_settings()
    paths = get_paths()
    api_key = get_gemini_api_key()
    env_override = has_env_gemini_key()
    masked_preview = ""
    if api_key and len(api_key) >= 16:
        masked_preview = f"{api_key[:4]}...{api_key[-4:]}"
    elif api_key:
        masked_preview = "****"

    return {
        **s.model_dump(),
        "effective_data_dir": str(paths.data_dir),
        "effective_output_dir": str(paths.output_dir),
        "effective_presets_dir": str(paths.presets_dir),
        "effective_db_path": str(paths.db_path),
        "data_dir_from_env": bool(os.environ.get("AUTOCLIP_DATA_DIR", "").strip()),
        "output_dir_from_env": bool(os.environ.get("AUTOCLIP_OUTPUT_DIR", "").strip()),
        "has_api_key": bool(api_key),
        "api_key_from_env": env_override,
        "api_key_preview": masked_preview,
    }
