"""Video Engine and Single-Pass FFmpeg Renderer for AutoClip."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional, Tuple

from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    LayoutMode,
    SubtitlePreset,
    TranscriptionWord,
)
from src.subtitles.ass_generator import compile_ass_subtitles


@dataclass
class RenderResult:
    """Result emitted by Video Engine render step."""
    output_path: Path
    duration_seconds: float
    file_size_bytes: int
    is_valid: bool
    clip_id: str
    metrics: Dict[str, Any] = field(default_factory=dict)


def apply_deadzone_hysteresis(
    detected_center_x: Optional[float],
    prev_camera_x: float,
    deadzone_px: float = 153.6,
    alpha: float = 0.12,
) -> float:
    """Deadzone Hysteresis Filter for camera tracking without jitter."""
    if detected_center_x is None:
        return prev_camera_x

    delta = detected_center_x - prev_camera_x
    if abs(delta) <= deadzone_px:
        return prev_camera_x

    if delta > 0:
        target = detected_center_x - deadzone_px
    else:
        target = detected_center_x + deadzone_px

    return prev_camera_x + alpha * (target - prev_camera_x)


def probe_video_dimensions(video_path: Path, timeout: int = 30) -> Tuple[int, int]:
    """Probe input video width and height using ffprobe, fallback to (1920, 1080)."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0 and res.stdout.strip():
            import json
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            if streams and "width" in streams[0] and "height" in streams[0]:
                w = int(streams[0]["width"])
                h = int(streams[0]["height"])
                if w > 0 and h > 0:
                    return w, h
    except Exception:
        pass
    return 1920, 1080


def build_corrected_split_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    top_crop: Optional[Tuple[int, int, int, int]] = (1440, 600, 480, 480),
    target_width: int = 1080,
    target_height: int = 1920,
    facecam_h: int = 720,
    gameplay_h: int = 1200,
) -> str:
    """Constructs verified, mathematically correct FFmpeg filtergraph for 9:16 split screen."""
    gameplay_aspect = target_width / gameplay_h
    source_aspect = source_width / source_height

    if source_aspect >= gameplay_aspect:
        crop_h = source_height
        crop_w = int(round(crop_h * gameplay_aspect))
        crop_x = int(round((source_width - crop_w) / 2))
        crop_y = 0
    else:
        crop_w = source_width
        crop_h = int(round(crop_w / gameplay_aspect))
        crop_x = 0
        crop_y = int(round((source_height - crop_h) / 2))

    # Ensure even dimensions for YUV420p compliance (MÉDIO-10)
    crop_w = crop_w - (crop_w % 2)
    crop_h = crop_h - (crop_h % 2)
    crop_x = crop_x - (crop_x % 2)
    crop_y = crop_y - (crop_y % 2)

    top_x, top_y, top_w, top_h = top_crop or (1440, 600, 480, 480)
    top_w = max(2, top_w - (top_w % 2))
    top_h = max(2, top_h - (top_h % 2))
    top_x = max(0, top_x - (top_x % 2))
    top_y = max(0, top_y - (top_y % 2))

    # Clamp top_crop within source dimensions
    if top_x + top_w > source_width:
        top_x = max(0, (source_width - top_w) - ((source_width - top_w) % 2))
    if top_y + top_h > source_height:
        top_y = max(0, (source_height - top_h) - ((source_height - top_h) % 2))

    filtergraph = (
        f"[0:v]crop=w={top_w}:h={top_h}:x={top_x}:y={top_y},"
        f"scale={target_width}:{facecam_h}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{facecam_h},setsar=1:1[top];"
        f"[0:v]crop=w={crop_w}:h={crop_h}:x={crop_x}:y={crop_y},"
        f"scale={target_width}:{gameplay_h},setsar=1:1[bot];"
        f"[top][bot]vstack=inputs=2,setsar=1:1,setdar=9/16[outv]"
    )
    return filtergraph


class VideoRenderEngine:
    """Production single-pass FFmpeg rendering engine."""

    def __init__(self, threads: int = 2):
        self.threads = threads

    def render_clip(
        self,
        source_video_path: Path,
        clip: ClipCandidate,
        words: list[TranscriptionWord],
        preset: CreatorPreset,
        output_path: Path,
        temp_dir: Optional[Path] = None,
    ) -> RenderResult:
        """Render a single 9:16 viral short with burned subtitles and EBU R128 loudness."""
        if not source_video_path.is_file():
            raise FileNotFoundError(f"Source video not found: {source_video_path}")

        work_dir = temp_dir or output_path.parent
        work_dir.mkdir(parents=True, exist_ok=True)
        ass_path = work_dir / f"{clip.clip_id}_subs.ass"

        # 1. Compile ASS subtitles
        compile_ass_subtitles(words, clip, preset.subtitle_preset, ass_path)

        # 2. Probe video dimensions (dynamic 720p/1080p support - CRÍTICO-13)
        source_w, source_h = probe_video_dimensions(source_video_path)

        # 3. Build filtergraph with proportional scaling and even crop coordinates (MÉDIO-10)
        scaled_top_crop = None
        if preset.camera_crop:
            scale_x = source_w / 1920.0
            scale_y = source_h / 1080.0
            tw = max(2, int(round(preset.camera_crop.width * scale_x)))
            th = max(2, int(round(preset.camera_crop.height * scale_y)))
            tx = int(round(preset.camera_crop.x * scale_x))
            ty = int(round(preset.camera_crop.y * scale_y))

            tw = max(2, tw - (tw % 2))
            th = max(2, th - (th % 2))
            tx = max(0, min(source_w - tw, tx - (tx % 2)))
            ty = max(0, min(source_h - th, ty - (ty % 2)))
            scaled_top_crop = (tx, ty, tw, th)

        split_fg = build_corrected_split_filtergraph(
            source_width=source_w,
            source_height=source_h,
            top_crop=scaled_top_crop,
            target_width=1080,
            target_height=1920,
            facecam_h=720,
            gameplay_h=1200,
        )

        escaped_ass = str(ass_path).replace(":", "\\:").replace("'", "\\'")
        full_filtergraph = (
            f"{split_fg};"
            f"[outv]ass={escaped_ass}[vout];"
            f"[0:a]loudnorm=I=-14.0:LRA=7.0:TP=-1.5[aout]"
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration = clip.duration

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{clip.start_time:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(source_video_path),
            "-filter_complex", full_filtergraph,
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-threads", str(self.threads),
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "48000",
            "-movflags", "+faststart",
            str(output_path),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"FFmpeg rendering timed out after 300 seconds for clip {clip.clip_id}"
            ) from e

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg rendering failed: {result.stderr[-500:]}")

        file_size = output_path.stat().st_size
        return RenderResult(
            output_path=output_path,
            duration_seconds=duration,
            file_size_bytes=file_size,
            is_valid=output_path.is_file() and file_size > 0,
            clip_id=clip.clip_id,
        )
