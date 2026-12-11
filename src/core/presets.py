"""Creator preset management, discovery, and serialization."""

import json
import logging
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Union

from src.core.config import builtin_presets_dir, get_paths
from src.core.fsm import _WINDOWS_RESERVED_NAMES, atomic_write_json
from src.core.models import (
    CameraStability,
    ContentType,
    CreatorPreset,
    LayoutMode,
    MultiCamBehavior,
    NoFaceBehavior,
    TrackingMode,
)

logger = logging.getLogger(__name__)

DEFAULT_PRESETS_DIR = builtin_presets_dir()
PRESET_NAME_REGEX = re.compile(r"\A[a-zA-Z0-9_\-]+\Z")


def sanitize_preset_name(name: str) -> str:
    """Validate and sanitize preset name to prevent path traversal (CWE-22)."""
    clean_name = name[:-5] if name.endswith(".json") else name
    if not PRESET_NAME_REGEX.fullmatch(clean_name):
        raise ValueError(
            f"Invalid preset name: '{name}'. Only alphanumeric characters, "
            f"underscores, and dashes are allowed."
        )
    if clean_name.upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(
            f"Invalid preset name: '{name}'. Reserved Windows device names are not allowed."
        )
    return clean_name


def _find_preset_file_in_dir(directory: Path, clean_name: str) -> Optional[Path]:
    """Locate a preset JSON file inside ``directory`` (case-insensitive fallback)."""
    resolved_dir = directory.resolve()
    if not resolved_dir.is_dir():
        return None
    exact = (resolved_dir / f"{clean_name}.json").resolve()
    if not exact.is_relative_to(resolved_dir):
        raise ValueError(f"Path traversal detected: '{clean_name}' resolves outside '{resolved_dir}'")
    if exact.is_file():
        return exact
    target_lower = clean_name.lower()
    for p in sorted(resolved_dir.glob("*.json")):
        if not p.is_file():
            continue
        if p.stem.lower() == target_lower:
            resolved_p = p.resolve()
            if not resolved_p.is_relative_to(resolved_dir):
                raise ValueError(f"Path traversal detected: '{clean_name}' resolves outside '{resolved_dir}'")
            return resolved_p
    return None


def get_preset_path(
    preset_name: str,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the filesystem path for a preset by name."""
    clean_name = sanitize_preset_name(preset_name)
    if base_dir is not None:
        directory = Path(base_dir).resolve()
        found = _find_preset_file_in_dir(directory, clean_name)
        if found is not None:
            return found
        target_path = (directory / f"{clean_name}.json").resolve()
        if not target_path.is_relative_to(directory):
            raise ValueError(f"Path traversal detected: '{preset_name}' resolves outside '{directory}'")
        return target_path

    user_dir = get_paths().presets_dir.resolve()
    user_found = _find_preset_file_in_dir(user_dir, clean_name)
    if user_found is not None:
        return user_found
    builtin_dir = builtin_presets_dir().resolve()
    builtin_found = _find_preset_file_in_dir(builtin_dir, clean_name)
    if builtin_found is not None:
        return builtin_found
    user_target = (user_dir / f"{clean_name}.json").resolve()
    if not user_target.is_relative_to(user_dir):
        raise ValueError(f"Path traversal detected: '{preset_name}' resolves outside '{user_dir}'")
    return user_target


def list_presets(
    base_dir: Optional[Union[str, Path]] = None,
) -> List[str]:
    """List all available preset names across user and built-in directories."""
    def _is_valid_stem(stem: str) -> bool:
        return bool(PRESET_NAME_REGEX.fullmatch(stem)) and stem.upper() not in _WINDOWS_RESERVED_NAMES

    if base_dir is not None:
        directory = Path(base_dir)
        if not directory.is_dir():
            return []
        if os.name == "nt":
            names_ci: Dict[str, str] = {}
            for p in sorted(directory.glob("*.json")):
                if p.is_file() and _is_valid_stem(p.stem):
                    names_ci.setdefault(p.stem.lower(), p.stem)
            return sorted(names_ci.values())
        return sorted(
            p.stem
            for p in directory.glob("*.json")
            if p.is_file() and _is_valid_stem(p.stem)
        )

    if os.name == "nt":
        names_ci = {}
        for directory in (builtin_presets_dir(), get_paths().presets_dir):
            if directory.is_dir():
                for p in sorted(directory.glob("*.json")):
                    if p.is_file() and _is_valid_stem(p.stem):
                        names_ci[p.stem.lower()] = p.stem
        return sorted(names_ci.values())

    names = set()
    for directory in (builtin_presets_dir(), get_paths().presets_dir):
        if directory.is_dir():
            for p in directory.glob("*.json"):
                if p.is_file() and _is_valid_stem(p.stem):
                    names.add(p.stem)
    return sorted(names)


def resolve_preset_id(
    preset_name: str,
    base_dir: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Resolve a preset identifier to its canonical stem (case-insensitive match)."""
    clean = sanitize_preset_name(preset_name)
    available = list_presets(base_dir=base_dir)
    if clean in available:
        return clean
    clean_lower = clean.lower()
    for cand in available:
        if cand.lower() == clean_lower:
            return cand
    return None


def is_builtin_preset(preset_name: str) -> bool:
    """Return True if a built-in preset with this name exists."""
    clean = sanitize_preset_name(preset_name)
    return _find_preset_file_in_dir(builtin_presets_dir(), clean) is not None


def is_user_preset(preset_name: str) -> bool:
    """Return True if a user preset override/custom file with this name exists."""
    clean = sanitize_preset_name(preset_name)
    return _find_preset_file_in_dir(get_paths().presets_dir, clean) is not None


def load_preset(
    name_or_path: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
) -> CreatorPreset:
    """Load a CreatorPreset by name or file path, with automatic fallback to default.

    Args:
        name_or_path: Preset name (e.g. 'video_youtube') or direct Path to JSON file.
        base_dir: Optional override for the presets directory.

    Returns:
        Validated CreatorPreset instance.
    """
    target_path: Optional[Path] = None
    loaded_by_name = True

    if isinstance(name_or_path, Path) and name_or_path.is_file():
        target_path = name_or_path.resolve()
        loaded_by_name = False
    elif base_dir is not None:
        directory = Path(base_dir).resolve()
        try:
            named_path = get_preset_path(str(name_or_path), base_dir=directory)
            if named_path.is_file():
                target_path = named_path
        except ValueError:
            target_path = None
        if target_path is None:
            default_path = (directory / "default.json").resolve()
            if default_path.is_file() and default_path.is_relative_to(directory):
                target_path = default_path
    else:
        try:
            named_path = get_preset_path(str(name_or_path))
            if named_path.is_file():
                target_path = named_path
        except ValueError:
            target_path = None
        if target_path is None:
            for directory in (get_paths().presets_dir.resolve(), builtin_presets_dir().resolve()):
                default_path = (directory / "default.json").resolve()
                if default_path.is_file() and default_path.is_relative_to(directory):
                    target_path = default_path
                    break

    def _normalize_loaded_preset(preset: CreatorPreset, src_path: Path) -> CreatorPreset:
        if loaded_by_name:
            try:
                preset.creator_id = sanitize_preset_name(src_path.stem)
            except ValueError:
                pass
        else:
            try:
                sanitize_preset_name(preset.creator_id)
            except ValueError:
                preset.creator_id = sanitize_preset_name(src_path.stem)
        return preset

    def _migrate_v1_default_if_needed(
        preset: CreatorPreset,
        raw_data: dict,
        src_path: Path,
    ) -> CreatorPreset:
        raw_version = raw_data.get("profile_version")
        try:
            ver = int(raw_version) if raw_version is not None else 1
        except (TypeError, ValueError):
            ver = 1
        if preset.creator_id.lower() != "default" or ver >= 2:
            return preset

        if (
            not raw_data.get("layout_mode") == "split_screen_preset"
            and raw_data.get("camera_crop") is None
            and raw_data.get("gameplay_crop") is None
            and raw_data.get("name") != "Live de Gameplay"
        ):
            return preset

        custom_name = raw_data.get("name")
        target_name = (
            str(custom_name)
            if isinstance(custom_name, str) and custom_name.strip() and custom_name != "Live de Gameplay"
            else "Diretor Automático"
        )

        # Upgrade legacy v1 default.json overrides to Auto Director v2 while keeping subtitles
        migrated = preset.model_copy(
            update={
                "profile_version": 2,
                "name": target_name,
                "description": (
                    "Enquadramento inteligente automático (1 pessoa em tela cheia, "
                    "2 pessoas divididas sem bordas) com legendas personalizáveis."
                ),
                "content_type": ContentType.VIDEO,
                "layout_mode": LayoutMode.AUTO_ADAPTIVE,
                "auto_face_tracking": True,
                "tracking_mode": TrackingMode.FOLLOW_SPEAKER,
                "auto_relocate_webcam": True,
                "scene_adaptive_layout": True,
                "multi_cam_behavior": MultiCamBehavior.AUTO_SPLIT,
                "camera_stability": CameraStability.TRIPOD,
                "no_face_behavior": NoFaceBehavior.LETTERBOX_BLUR,
                "camera_crop": None,
                "camera_2_crop": None,
                "gameplay_crop": None,
                "enable_cold_open": False,
            }
        )
        if base_dir is None:
            try:
                user_dir = get_paths().presets_dir.resolve()
                if src_path.resolve().is_relative_to(user_dir):
                    atomic_write_json(src_path.resolve(), migrated)
            except OSError:
                pass
        return migrated

    if target_path and target_path.is_file():
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            preset = CreatorPreset.model_validate(data)
            preset = _normalize_loaded_preset(preset, target_path)
            if isinstance(data, dict):
                preset = _migrate_v1_default_if_needed(preset, data, target_path)
            return preset
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to load preset from %s (%s); falling back to default.", target_path, exc)
            fallback_candidates: List[Path] = []
            if base_dir is not None:
                dir_resolved = Path(base_dir).resolve()
                base_default = (dir_resolved / "default.json").resolve()
                if base_default.is_relative_to(dir_resolved) and base_default != target_path:
                    fallback_candidates.append(base_default)
            else:
                user_dir = get_paths().presets_dir.resolve()
                builtin_dir = builtin_presets_dir().resolve()
                if target_path.stem.lower() != "default":
                    same_named_builtin = (builtin_dir / target_path.name).resolve()
                    if (
                        same_named_builtin.is_relative_to(builtin_dir)
                        and same_named_builtin != target_path
                    ):
                        fallback_candidates.append(same_named_builtin)
                user_default = (user_dir / "default.json").resolve()
                if user_default.is_relative_to(user_dir) and user_default != target_path:
                    fallback_candidates.append(user_default)
                builtin_default = (builtin_dir / "default.json").resolve()
                if builtin_default.is_relative_to(builtin_dir) and builtin_default != target_path:
                    fallback_candidates.append(builtin_default)

            for fb_path in fallback_candidates:
                if fb_path.is_file():
                    try:
                        with open(fb_path, "r", encoding="utf-8") as fb_file:
                            fb_data = json.load(fb_file)
                        fb_preset = CreatorPreset.model_validate(fb_data)
                        fb_preset = _normalize_loaded_preset(fb_preset, fb_path)
                        if isinstance(fb_data, dict):
                            fb_preset = _migrate_v1_default_if_needed(fb_preset, fb_data, fb_path)
                        return fb_preset
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass

    # If neither the requested preset nor default.json exists, return an in-memory default preset
    return CreatorPreset(
        profile_version=2,
        creator_id="default",
        name="Diretor Automático",
        description="Enquadramento inteligente automático (1 pessoa em tela cheia, 2 pessoas divididas sem bordas) com legendas personalizáveis.",
        content_type=ContentType.VIDEO,
        layout_mode=LayoutMode.AUTO_ADAPTIVE,
        auto_face_tracking=True,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_relocate_webcam=True,
        scene_adaptive_layout=True,
        multi_cam_behavior=MultiCamBehavior.AUTO_SPLIT,
        camera_stability=CameraStability.TRIPOD,
        no_face_behavior=NoFaceBehavior.LETTERBOX_BLUR,
        enable_cold_open=False,
    )


def save_preset(
    preset: CreatorPreset,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Save a CreatorPreset instance to its designated JSON file atomically."""
    directory = (
        Path(base_dir) if base_dir is not None else get_paths().presets_dir
    ).resolve()
    clean_id = sanitize_preset_name(preset.creator_id)
    directory.mkdir(parents=True, exist_ok=True)
    target_path = (directory / f"{clean_id}.json").resolve()
    if not target_path.is_relative_to(directory):
        raise ValueError(f"Path traversal detected in creator_id: '{preset.creator_id}'")
    return atomic_write_json(target_path, preset)


def delete_preset(
    preset_name: str,
    base_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a custom/user preset file. Built-in defaults cannot be deleted directly."""
    clean_name = sanitize_preset_name(preset_name)
    directory = (
        Path(base_dir) if base_dir is not None else get_paths().presets_dir
    ).resolve()
    target_path = _find_preset_file_in_dir(directory, clean_name)
    if target_path is None:
        if base_dir is None and is_builtin_preset(clean_name):
            raise ValueError(f"O preset padrão '{clean_name}' é embutido e não pode ser removido.")
        return False
    target_path.unlink()
    return True
