"""Central loader, synthetic data factories, and static fixture exporter for AutoClip."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure repository root is in sys.path when executed directly as script
_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.core.models import (
    CropBox,
    CreatorPreset,
    LayoutMode,
    NormalizedSignalPoint,
    PlatformType,
    SignalsData,
    SubtitlePreset,
    TranscriptionData,
    TranscriptionWord,
)
from tests.fixtures.generate_facecam_mock import get_facecam_mock_trajectory

FIXTURES_DIR = Path(__file__).resolve().parent
DATA_DIR = FIXTURES_DIR / "data"


def build_mock_transcription_words() -> List[Dict[str, Any]]:
    """Builds realistic 60s word timestamp stream matching audio spikes."""
    words = [
        # 15s - 30s: Banter
        {"word": "YO", "start": 15.20, "end": 15.50, "probability": 0.98},
        {"word": "CHAT", "start": 15.60, "end": 15.95, "probability": 0.99},
        {"word": "LOOK", "start": 16.05, "end": 16.35, "probability": 0.97},
        {"word": "AT", "start": 16.40, "end": 16.55, "probability": 0.98},
        {"word": "THIS", "start": 16.60, "end": 16.90, "probability": 0.99},
        {"word": "PACK", "start": 17.00, "end": 17.40, "probability": 0.96},
        {"word": "WE", "start": 18.10, "end": 18.30, "probability": 0.97},
        {"word": "ARE", "start": 18.35, "end": 18.55, "probability": 0.98},
        {"word": "ABOUT", "start": 18.60, "end": 18.95, "probability": 0.95},
        {"word": "TO", "start": 19.00, "end": 19.15, "probability": 0.99},
        {"word": "OPEN", "start": 19.20, "end": 19.60, "probability": 0.98},
        {"word": "THE", "start": 19.70, "end": 19.85, "probability": 0.99},
        {"word": "BEST", "start": 19.90, "end": 20.30, "probability": 0.97},
        {"word": "PACK", "start": 20.35, "end": 20.70, "probability": 0.98},
        {"word": "IN", "start": 21.00, "end": 21.20, "probability": 0.99},
        {"word": "THE", "start": 21.25, "end": 21.40, "probability": 0.99},
        {"word": "GAME", "start": 21.45, "end": 21.90, "probability": 0.97},
        {"word": "WATCH", "start": 23.00, "end": 23.40, "probability": 0.96},
        {"word": "THIS", "start": 23.45, "end": 23.80, "probability": 0.98},
        {"word": "RIGHT", "start": 24.00, "end": 24.30, "probability": 0.97},
        {"word": "NOW", "start": 24.35, "end": 24.70, "probability": 0.99},
        {"word": "PLEASE", "start": 26.00, "end": 26.40, "probability": 0.95},
        {"word": "GIVE", "start": 26.50, "end": 26.80, "probability": 0.96},
        {"word": "ME", "start": 26.85, "end": 27.05, "probability": 0.99},
        {"word": "RONALDO", "start": 27.10, "end": 27.80, "probability": 0.94},
        # 30s - 33s: Climax Scream
        {"word": "WAIT", "start": 29.80, "end": 30.10, "probability": 0.96},
        {"word": "NO", "start": 30.15, "end": 30.45, "probability": 0.98},
        {"word": "WAY", "start": 30.50, "end": 30.85, "probability": 0.97},
        {"word": "BRO", "start": 30.90, "end": 31.30, "probability": 0.95},
        {"word": "SIUUU", "start": 31.35, "end": 32.70, "probability": 0.89},
        {"word": "OH", "start": 32.75, "end": 32.95, "probability": 0.98},
        {"word": "MY", "start": 33.00, "end": 33.20, "probability": 0.99},
        {"word": "GOD", "start": 33.25, "end": 33.70, "probability": 0.97},
        # 33s - 50s: Reaction
        {"word": "WE", "start": 34.50, "end": 34.70, "probability": 0.99},
        {"word": "ACTUALLY", "start": 34.75, "end": 35.25, "probability": 0.97},
        {"word": "GOT", "start": 35.30, "end": 35.55, "probability": 0.99},
        {"word": "HIM", "start": 35.60, "end": 35.95, "probability": 0.98},
        {"word": "CHAT", "start": 36.50, "end": 36.85, "probability": 0.99},
        {"word": "DID", "start": 37.00, "end": 37.20, "probability": 0.98},
        {"word": "YOU", "start": 37.25, "end": 37.45, "probability": 0.99},
        {"word": "SEE", "start": 37.50, "end": 37.75, "probability": 0.98},
        {"word": "THAT", "start": 37.80, "end": 38.15, "probability": 0.99},
        {"word": "THIS", "start": 39.00, "end": 39.30, "probability": 0.97},
        {"word": "IS", "start": 39.35, "end": 39.55, "probability": 0.99},
        {"word": "UNREAL", "start": 39.60, "end": 40.20, "probability": 0.96},
        {"word": "I", "start": 41.00, "end": 41.15, "probability": 0.99},
        {"word": "CANNOT", "start": 41.20, "end": 41.60, "probability": 0.97},
        {"word": "BELIEVE", "start": 41.65, "end": 42.15, "probability": 0.98},
        {"word": "THIS", "start": 42.20, "end": 42.50, "probability": 0.99},
        {"word": "LEGENDARY", "start": 43.50, "end": 44.20, "probability": 0.95},
        {"word": "PULL", "start": 44.25, "end": 44.70, "probability": 0.98},
        {"word": "DROP", "start": 46.00, "end": 46.30, "probability": 0.97},
        {"word": "A", "start": 46.35, "end": 46.45, "probability": 0.99},
        {"word": "LIKE", "start": 46.50, "end": 46.85, "probability": 0.98},
        {"word": "RIGHT", "start": 47.00, "end": 47.30, "probability": 0.97},
        {"word": "NOW", "start": 47.35, "end": 47.75, "probability": 0.99},
    ]
    return words


def build_mock_heatmap_points() -> List[Dict[str, Any]]:
    """Builds synthetic YouTube most-replayed intensity points."""
    return [
        {"timestamp": 0.0, "intensity": 0.05},
        {"timestamp": 5.0, "intensity": 0.06},
        {"timestamp": 10.0, "intensity": 0.08},
        {"timestamp": 15.0, "intensity": 0.15},
        {"timestamp": 20.0, "intensity": 0.22},
        {"timestamp": 25.0, "intensity": 0.35},
        {"timestamp": 28.0, "intensity": 0.55},
        {"timestamp": 29.5, "intensity": 0.85},
        {"timestamp": 30.5, "intensity": 0.98},
        {"timestamp": 31.5, "intensity": 1.00},
        {"timestamp": 32.5, "intensity": 0.94},
        {"timestamp": 34.0, "intensity": 0.70},
        {"timestamp": 38.0, "intensity": 0.50},
        {"timestamp": 45.0, "intensity": 0.30},
        {"timestamp": 50.0, "intensity": 0.15},
        {"timestamp": 55.0, "intensity": 0.08},
        {"timestamp": 60.0, "intensity": 0.05},
    ]


def get_mock_preset_speed() -> CreatorPreset:
    """Returns official verified IShowSpeed preset configuration."""
    return CreatorPreset(
        creator_id="ishowspeed",
        name="IShowSpeed",
        platform=PlatformType.YOUTUBE,
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1440, y=600, width=480, height=480),
        gameplay_crop=CropBox(x=474, y=0, width=972, height=1080),
        subtitle_preset=SubtitlePreset(
            font_name="Montserrat ExtraBold",
            font_size=54,
            primary_color="&H00FFFFFF",
            highlight_color="&H0000FFFF",  # Bright yellow highlight
            outline_color="&H00000000",
            outline_width=4,
            shadow_depth=2,
            alignment=2,  # Centered bottom
            margin_v=280,
            words_per_line=3,
            uppercase=True,
        ),
        niche="gaming/reaction",
        focus_prompt="High energy scream spikes, energetic celebrations, dramatic reactions",
        min_virality_score=75.0,
        duration_target=(20.0, 60.0),
        enable_cold_open=True,
        cold_open_duration_seconds=2.5,
    )


def export_all_static_fixtures(target_dir: Union[Path, str] = DATA_DIR) -> None:
    """Exports all static JSON files: mock_transcription, mock_heatmap, facecam_trajectory."""
    d = Path(target_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)

    # 1. mock_transcription_words.json and mock_transcription.json
    words = build_mock_transcription_words()
    trans_payload = {
        "language": "en",
        "duration_seconds": 60.0,
        "words": words,
    }
    with open(d / "mock_transcription_words.json", "w", encoding="utf-8") as f:
        json.dump(trans_payload, f, indent=2)
    with open(d / "mock_transcription.json", "w", encoding="utf-8") as f:
        json.dump(trans_payload, f, indent=2)

    # 2. mock_heatmap.json
    heatmap_payload = {
        "video_id": "mock_speed_vod_01",
        "duration_seconds": 60.0,
        "points": build_mock_heatmap_points(),
    }
    with open(d / "mock_heatmap.json", "w", encoding="utf-8") as f:
        json.dump(heatmap_payload, f, indent=2)

    # 3. facecam_trajectory.json
    trajectory = get_facecam_mock_trajectory()
    traj_payload = [asdict(p) for p in trajectory]
    with open(d / "facecam_trajectory.json", "w", encoding="utf-8") as f:
        json.dump(traj_payload, f, indent=2)

    # 4. Save ishowspeed preset config to configs/presets/ishowspeed.json
    presets_dir = Path("/home/antigravity/configs/presets")
    presets_dir.mkdir(parents=True, exist_ok=True)
    speed_preset = get_mock_preset_speed()
    with open(presets_dir / "ishowspeed.json", "w", encoding="utf-8") as f:
        preset_json = speed_preset.model_dump_json(indent=2) if hasattr(speed_preset, "model_dump_json") else speed_preset.json(indent=2)
        f.write(preset_json)


def get_mock_transcription_data() -> TranscriptionData:
    """Loads mock transcription data model."""
    fpath = DATA_DIR / "mock_transcription_words.json"
    if not fpath.exists():
        export_all_static_fixtures(DATA_DIR)
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return TranscriptionData(**data)


def get_mock_heatmap_points() -> List[Dict[str, Any]]:
    """Loads mock heatmap points."""
    fpath = DATA_DIR / "mock_heatmap.json"
    if not fpath.exists():
        export_all_static_fixtures(DATA_DIR)
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("points", [])


def get_mock_signals_data() -> SignalsData:
    """Constructs a 60-point SignalsData object matching audio spikes and heatmap."""
    heat_pts = get_mock_heatmap_points()
    signals: List[NormalizedSignalPoint] = []

    for t in range(60):
        ts = float(t)
        # Audio level simulation
        if ts < 15.0:
            db = -60.0
            vad = 0.0
        elif ts < 30.0:
            db = -24.0
            vad = 0.85
        elif ts < 33.0:
            db = -1.5  # Scream spike
            vad = 1.00
        elif ts < 50.0:
            db = -14.0
            vad = 0.90
        else:
            db = -60.0
            vad = 0.0

        # Heatmap intensity lookup
        closest_heat = min(heat_pts, key=lambda p: abs(p["timestamp"] - ts))
        intensity = closest_heat["intensity"]

        # Composite hype calculation
        norm_audio = max(0.0, min(1.0, (db - (-60.0)) / 60.0))
        hype = round(0.40 * norm_audio + 0.30 * vad + 0.30 * intensity, 4)

        signals.append(
            NormalizedSignalPoint(
                timestamp=ts,
                audio_rms_db=db,
                vad_probability=vad,
                heatmap_intensity=intensity,
                chat_density=0.0,
                composite_hype_score=hype,
            )
        )

    return SignalsData(
        video_id="mock_speed_vod_01",
        duration_seconds=60.0,
        sampling_rate_hz=1.0,
        signals=signals,
    )


def main():
    parser = argparse.ArgumentParser(description="Export all static test fixture files.")
    parser.add_argument("--export-all", action="store_true", help="Generate all static JSON fixtures")
    parser.add_argument("--target-dir", type=str, default=str(DATA_DIR))
    args = parser.parse_args()

    export_all_static_fixtures(Path(args.target_dir))
    print(f"Successfully exported static fixtures to {args.target_dir}")


if __name__ == "__main__":
    main()
