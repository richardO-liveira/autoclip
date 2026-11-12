"""Creator preset management, discovery, and serialization."""

import json
from pathlib import Path
from typing import List, Optional, Union

from src.core.fsm import atomic_write_json
from src.core.models import CreatorPreset

import re

DEFAULT_PRESETS_DIR = Path("/home/antigravity/configs/presets")
PRESET_NAME_REGEX = re.compile(r"^[a-zA-Z0-9_\-]+$")


def sanitize_preset_name(name: str) -> str:
    """Validate and sanitize preset name to prevent path traversal (CWE-22)."""
    clean_name = name[:-5] if name.endswith(".json") else name
    if not PRESET_NAME_REGEX.match(clean_name):
        raise ValueError(
            f"Invalid preset name: '{name}'. Only alphanumeric characters, "
            f"underscores, and dashes are allowed."
        )
    return clean_name


def get_preset_path(
    preset_name: str,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the filesystem path for a preset by name."""
    directory = (Path(base_dir) if base_dir is not None else DEFAULT_PRESETS_DIR).resolve()
    clean_name = sanitize_preset_name(preset_name)
    target_path = (directory / f"{clean_name}.json").resolve()
    if not target_path.is_relative_to(directory):
        raise ValueError(f"Path traversal detected: '{preset_name}' resolves outside '{directory}'")
    return target_path


def list_presets(
    base_dir: Optional[Union[str, Path]] = None,
) -> List[str]:
    """List all available preset names in the presets directory."""
    directory = Path(base_dir) if base_dir is not None else DEFAULT_PRESETS_DIR
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.glob("*.json") if p.is_file())


def load_preset(
    name_or_path: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
) -> CreatorPreset:
    """Load a CreatorPreset by name or file path, with automatic fallback to default.

    Args:
        name_or_path: Preset name (e.g. 'ishowspeed') or direct Path to JSON file.
        base_dir: Optional override for the presets directory.

    Returns:
        Validated CreatorPreset instance.
    """
    directory = (Path(base_dir) if base_dir is not None else DEFAULT_PRESETS_DIR).resolve()
    target_path: Optional[Path] = None

    if isinstance(name_or_path, Path) and name_or_path.is_file():
        target_path = name_or_path.resolve()
    elif isinstance(name_or_path, str) and name_or_path.endswith(".json") and Path(name_or_path).is_file() and ".." not in name_or_path:
        target_path = Path(name_or_path).resolve()
    else:
        try:
            named_path = get_preset_path(str(name_or_path), base_dir=directory)
            if named_path.is_file():
                target_path = named_path
        except ValueError:
            target_path = None

        if target_path is None:
            # Fallback to default preset
            default_path = (directory / "default.json").resolve()
            if default_path.is_file() and default_path.is_relative_to(directory):
                target_path = default_path

    if target_path and target_path.is_file():
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return CreatorPreset.model_validate(data)

    # If neither the requested preset nor default.json exists, return an in-memory default preset
    return CreatorPreset(
        creator_id="default",
        name="Default Entertainment",
    )


def save_preset(
    preset: CreatorPreset,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Save a CreatorPreset instance to its designated JSON file atomically."""
    directory = (Path(base_dir) if base_dir is not None else DEFAULT_PRESETS_DIR).resolve()
    clean_id = sanitize_preset_name(preset.creator_id)
    directory.mkdir(parents=True, exist_ok=True)
    target_path = (directory / f"{clean_id}.json").resolve()
    if not target_path.is_relative_to(directory):
        raise ValueError(f"Path traversal detected in creator_id: '{preset.creator_id}'")
    return atomic_write_json(target_path, preset)
