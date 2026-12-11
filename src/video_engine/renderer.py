"""Video Engine and Single-Pass FFmpeg Renderer for AutoClip."""

from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.analyzers.face_embedder import cosine_similarity
from src.analyzers.face_tracker import (
    CropKeyframe,
    FaceBox,
    VisionAnalysis,
    analyze_video_segment_vision,
    build_crop_track,
    write_sendcmd_script,
)
from src.analyzers.panel_framer import (
    _downsample_rgb_grid,
    compute_cinematic_portrait_crop,
    compute_dual_cam_viewports,
    detect_clean_panel_viewport,
    viewport_to_crop_box,
)
from src.analyzers.scene_detector import iter_sampled_video_frames
from src.analyzers.webcam_detector import (
    SceneCropDecision,
    WebcamOverlayBox,
    _crop_intersection_ratio,
    _filter_real_faces,
    _relocate_gameplay_away_from_cams,
    plan_hybrid_multicam_segments,
    resolve_scene_crops,
)
from src.core.config import discover_ffmpeg, escape_ffmpeg_filter_path, get_paths
from src.core.fsm import atomic_replace_with_retry
from src.core.models import (
    CameraStability,
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    IrlFocusMode,
    LayoutMode,
    MultiCamBehavior,
    NoFaceBehavior,
    SubtitlePreset,
    TrackingMode,
    TranscriptionWord,
    clamp_even_crop as _clamp_even_crop,
)
from src.core.security import sanitized_subprocess_env
from src.subtitles.ass_generator import compile_ass_subtitles
from src.video_engine.hw_accel import (
    BT709_COLOR_ARGS,
    HW_ENCODERS,
    HW_ENCODE_SEMAPHORE,
    build_video_encoder_args,
    resolve_encoder_args,
)

logger = logging.getLogger(__name__)
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

_SAFE_CLIP_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_BROADCAST_SCALE_FLAGS = "lanczos+accurate_rnd+full_chroma_int"
_STUDIO_DIVIDER_COLOR = "#0D0F14"
_PIP_BORDER_COLOR = "#0D0F14@0.85"
_VISION_CACHE_SCHEMA_VERSION = 2

_CAS_FILTER_SUPPORT_CACHE: Dict[str, bool] = {}
_CAS_FILTER_LOCK = threading.Lock()
_CAS_FILTER_LINE_RE = re.compile(r"(?m)^\s*[A-Z.]{2,}\s+cas\s+")


def clear_cas_filter_cache() -> None:
    """Clear cached FFmpeg CAS filter capability probe results."""
    with _CAS_FILTER_LOCK:
        _CAS_FILTER_SUPPORT_CACHE.clear()


def _ffmpeg_supports_cas(ffmpeg_bin: Optional[str] = None) -> bool:
    """Return True if the active FFmpeg binary supports the `cas` filter (cached)."""
    resolved_bin = ffmpeg_bin
    if not resolved_bin:
        try:
            discovered_bin, _ = discover_ffmpeg()
        except Exception:
            discovered_bin = None
        resolved_bin = discovered_bin or "ffmpeg"
    cache_key = str(resolved_bin)
    with _CAS_FILTER_LOCK:
        cached = _CAS_FILTER_SUPPORT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    supported = False
    try:
        res = subprocess.run(
            [resolved_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0:
            supported = bool(_CAS_FILTER_LINE_RE.search(res.stdout or ""))
    except Exception:
        supported = False

    with _CAS_FILTER_LOCK:
        _CAS_FILTER_SUPPORT_CACHE[cache_key] = supported
    return supported


def _build_adaptive_sharpen_filter(
    crop_w: int,
    crop_h: int,
    target_w: int,
    target_h: int,
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Build adaptive CAS (or unsharp fallback) filter scaled by real upscale ratio."""
    if crop_w <= 0 or crop_h <= 0 or target_w <= 0 or target_h <= 0:
        return ""
    upscale = max(float(target_w) / float(crop_w), float(target_h) / float(crop_h))
    if upscale <= 1.15:
        return ""
    t = min(1.0, max(0.0, (upscale - 1.15) / (3.5 - 1.15)))
    if _ffmpeg_supports_cas(ffmpeg_bin):
        strength = 0.18 + t * (0.42 - 0.18)
        return f"cas=strength={strength:.2f}"
    luma_amount = 0.25 + t * (0.50 - 0.25)
    return f"unsharp=3:3:{luma_amount:.2f}:3:3:0.0"


def _clamp_crop_1px(
    crop: Tuple[int, int, int, int],
    source_width: int,
    source_height: int,
) -> Tuple[int, int, int, int]:
    """Clamp crop to even (w, h) with 1px-precise (x, y) inside [0, source - dim]."""
    raw_x, raw_y, raw_w, raw_h = crop
    _, _, w, h = _clamp_even_crop((0, 0, raw_w, raw_h), source_width, source_height)
    x = max(0, min(max(0, int(source_width) - w), int(round(raw_x))))
    y = max(0, min(max(0, int(source_height) - h), int(round(raw_y))))
    return (x, y, w, h)


def _compute_adaptive_split_heights(
    top_w: int,
    top_h: int,
    target_width: int = 1080,
    target_height: int = 1920,
    default_facecam_h: int = 720,
) -> Tuple[int, int]:
    """Adaptively shrink facecam_h (540..680, even) when webcam crop is small to prevent pixelation."""
    facecam_h = int(default_facecam_h)
    if top_w > 0 and top_w < 360:
        t = max(0.0, min(1.0, float(top_w - 180) / float(360 - 180)))
        facecam_h = int(round(540.0 + t * (680.0 - 540.0)))
        facecam_h = max(540, min(680, facecam_h - (facecam_h % 2)))
    elif top_h > 0 and (float(default_facecam_h) / float(top_h)) > 3.0:
        facecam_h = int(round(float(top_h) * 2.8))
        facecam_h = max(540, min(680, facecam_h - (facecam_h % 2)))
    facecam_h = max(2, min(int(target_height) - 2, facecam_h - (facecam_h % 2)))
    gameplay_h = max(2, int(target_height) - facecam_h)
    gameplay_h -= gameplay_h % 2
    facecam_h = int(target_height) - gameplay_h
    return (facecam_h, gameplay_h)


def _sanitize_clip_id(clip_id: str) -> str:
    """Sanitize a clip_id into a safe single-segment filename stem."""
    cleaned = _SAFE_CLIP_ID_RE.sub("_", str(clip_id or "")).strip("._")
    return cleaned or "clip"


def _escape_filter_filename(value: str) -> str:
    """Escape a relative filename for safe single-quoted embedding inside an FFmpeg filtergraph."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "'\\\\\\''")
    )


def _is_nonempty_file(path: Path) -> bool:
    """Return True if path exists as a regular file with size > 0 bytes."""
    return path.is_file() and path.stat().st_size > 0


@dataclass
class RenderResult:
    """Result emitted by Video Engine render step."""
    output_path: Path
    duration_seconds: float
    file_size_bytes: int
    is_valid: bool
    clip_id: str
    metrics: Dict[str, Any] = field(default_factory=dict)


_MEDIA_PROBE_CACHE: Dict[Tuple[str, int, int], Tuple[int, int, bool, float]] = {}
_MEDIA_PROBE_LOCK = threading.Lock()


def clear_media_probe_cache() -> None:
    """Clear cached media stream probe results."""
    with _MEDIA_PROBE_LOCK:
        _MEDIA_PROBE_CACHE.clear()


def _is_attached_pic_ffprobe(stream: Dict[str, Any]) -> bool:
    disp = stream.get("disposition")
    if isinstance(disp, dict):
        try:
            return int(disp.get("attached_pic") or 0) == 1
        except (TypeError, ValueError):
            return False
    return False


def _extract_ffprobe_rotation_deg(v_stream: Dict[str, Any]) -> float:
    side_data_list = v_stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for sd in side_data_list:
            if isinstance(sd, dict) and sd.get("rotation") is not None:
                try:
                    return float(sd["rotation"])
                except (TypeError, ValueError):
                    pass
    tags = v_stream.get("tags")
    if isinstance(tags, dict):
        for k, v in tags.items():
            if str(k).lower() == "rotate" and v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
    return 0.0


def _is_attached_pic_av_stream(stream: Any) -> bool:
    disp = getattr(stream, "disposition", None)
    if disp is None:
        return False
    try:
        import av as _av

        attached_flag = getattr(getattr(_av.stream, "Disposition", None), "attached_pic", None)
        if attached_flag is not None and bool(disp & attached_flag):
            return True
    except Exception:
        pass
    return "attached_pic" in str(disp).lower()


def _parse_nonneg_duration(val: Any) -> Optional[float]:
    """Parse a finite non-negative duration float from ffprobe output, or return None."""
    if val is None:
        return None
    try:
        dur = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(dur) or dur < 0.0:
        return None
    return dur


def _probe_media_stream_and_duration(
    video_path: Path,
    timeout: int = 30,
    ffprobe_path: Optional[str] = None,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[int, int, bool, float]:
    """Probe input video width, height, audio presence, and duration via ffprobe."""
    cache_key: Optional[Tuple[str, int, int]] = None
    try:
        resolved = video_path.resolve()
        if resolved.is_file():
            st = resolved.stat()
            if st.st_size > 0:
                cache_key = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
                with _MEDIA_PROBE_LOCK:
                    cached = _MEDIA_PROBE_CACHE.get(cache_key)
                    if cached is not None:
                        return cached
    except OSError:
        cache_key = None

    if ffprobe_path:
        probe_bin = ffprobe_path
    else:
        _, discovered_probe = discover_ffmpeg(ffmpeg_path)
        probe_bin = discovered_probe or "ffprobe"
    cmd = [
        probe_bin,
        "-v", "error",
        "-show_entries",
        "stream=codec_type,width,height,duration:stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and res.stdout.strip():
            import json
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            v_stream = next(
                (
                    s
                    for s in streams
                    if isinstance(s, dict)
                    and s.get("codec_type") == "video"
                    and not _is_attached_pic_ffprobe(s)
                ),
                None,
            )
            has_audio = any(
                isinstance(s, dict) and s.get("codec_type") == "audio"
                for s in streams
            )
            dur = _parse_nonneg_duration((data.get("format") or {}).get("duration"))
            if dur is None and v_stream:
                dur = _parse_nonneg_duration(v_stream.get("duration"))
            if dur is None:
                dur = 0.0
            if v_stream and "width" in v_stream and "height" in v_stream:
                w = int(v_stream["width"])
                h = int(v_stream["height"])
                rot = _extract_ffprobe_rotation_deg(v_stream)
                if math.isfinite(rot) and abs(int(round(rot))) % 180 == 90:
                    w, h = h, w
                if w > 0 and h > 0:
                    out = (w, h, has_audio, dur)
                    if cache_key is not None:
                        with _MEDIA_PROBE_LOCK:
                            if len(_MEDIA_PROBE_CACHE) >= 256:
                                _MEDIA_PROBE_CACHE.clear()
                            _MEDIA_PROBE_CACHE[cache_key] = out
                    return out
            return 1920, 1080, has_audio, dur
    except Exception:
        pass
    try:
        import av

        with av.open(str(video_path)) as container:
            v_streams = [
                s
                for s in container.streams
                if s.type == "video" and not _is_attached_pic_av_stream(s)
            ]
            has_audio = any(s.type == "audio" for s in container.streams)
            dur = 0.0
            if container.duration is not None and container.duration > 0:
                dur = float(container.duration) / float(av.time_base)
            elif v_streams and v_streams[0].duration is not None and v_streams[0].time_base is not None:
                dur = max(0.0, float(v_streams[0].duration * v_streams[0].time_base))
            if v_streams:
                vs = v_streams[0]
                w = int(getattr(vs.codec_context, "width", 0) or getattr(vs, "width", 0) or 0)
                h = int(getattr(vs.codec_context, "height", 0) or getattr(vs, "height", 0) or 0)
                rot = 0.0
                meta = getattr(vs, "metadata", None)
                if isinstance(meta, dict):
                    for mk, mv in meta.items():
                        if str(mk).lower() == "rotate" and mv is not None:
                            try:
                                rot = float(mv)
                            except (TypeError, ValueError):
                                pass
                            break
                if rot == 0.0:
                    try:
                        for first_frame in container.decode(vs):
                            fr_rot = getattr(first_frame, "rotation", 0)
                            if fr_rot:
                                rot = float(fr_rot)
                            break
                    except Exception:
                        pass
                if abs(int(round(rot))) % 180 == 90:
                    w, h = h, w
                if w > 0 and h > 0:
                    out = (w, h, has_audio, dur)
                    if cache_key is not None:
                        with _MEDIA_PROBE_LOCK:
                            if len(_MEDIA_PROBE_CACHE) >= 256:
                                _MEDIA_PROBE_CACHE.clear()
                            _MEDIA_PROBE_CACHE[cache_key] = out
                    return out
            return 1920, 1080, has_audio, dur
    except Exception:
        pass
    raise RuntimeError(f"Failed to probe media stream: {video_path}")


def probe_media_info(
    video_path: Path,
    timeout: int = 30,
    ffprobe_path: Optional[str] = None,
) -> Tuple[int, int, bool]:
    """Probe input video width, height, and audio presence via ffprobe."""
    w, h, has_audio, _ = _probe_media_stream_and_duration(
        video_path, timeout=timeout, ffprobe_path=ffprobe_path
    )
    return w, h, has_audio


def probe_video_dimensions(
    video_path: Path,
    timeout: int = 30,
    ffprobe_path: Optional[str] = None,
) -> Tuple[int, int]:
    """Probe input video width and height using ffprobe, fallback to (1920, 1080)."""
    w, h, _ = probe_media_info(video_path, timeout=timeout, ffprobe_path=ffprobe_path)
    return w, h


def _default_aspect_crop(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> Tuple[int, int, int, int]:
    """Compute a centered, even-aligned crop box matching target aspect ratio."""
    target_aspect = target_width / target_height
    source_aspect = source_width / source_height
    if source_aspect >= target_aspect:
        ch = source_height
        cw = int(round(ch * target_aspect))
        cx = int(round((source_width - cw) / 2))
        cy = 0
    else:
        cw = source_width
        ch = int(round(cw / target_aspect))
        cx = 0
        cy = int(round((source_height - ch) / 2))
    return _clamp_even_crop((cx, cy, cw, ch), source_width, source_height)


def scale_preset_crop(
    box: CropBox,
    source_width: int,
    source_height: int,
    ref_width: float = 1920.0,
    ref_height: float = 1080.0,
) -> Tuple[int, int, int, int]:
    """Scale a CropBox from 1920x1080 preset reference space to actual source resolution."""
    scale_x = source_width / ref_width
    scale_y = source_height / ref_height
    tw = int(round(box.width * scale_x))
    th = int(round(box.height * scale_y))
    tx = int(round(box.x * scale_x))
    ty = int(round(box.y * scale_y))
    return _clamp_even_crop((tx, ty, tw, th), source_width, source_height)


def _scale_optional_crop_box(
    box: Optional[CropBox],
    source_width: int,
    source_height: int,
) -> Optional[CropBox]:
    """Scale an optional 1920x1080 CropBox into source resolution space."""
    if box is None:
        return None
    sx, sy, sw, sh = scale_preset_crop(box, source_width, source_height)
    return CropBox(x=sx, y=sy, width=sw, height=sh)


def build_corrected_split_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    top_crop: Optional[Tuple[int, int, int, int]] = None,
    target_width: int = 1080,
    target_height: int = 1920,
    facecam_h: Optional[int] = None,
    gameplay_h: Optional[int] = None,
    bottom_crop: Optional[Tuple[int, int, int, int]] = None,
    track_cmd_filename: Optional[str] = None,
    track_filter_name: str = "crop@track",
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Constructs verified, mathematically correct FFmpeg filtergraph for 9:16 split screen."""
    if top_crop is not None:
        clamp_fn = _clamp_crop_1px if track_cmd_filename else _clamp_even_crop
        top_x, top_y, top_w, top_h = clamp_fn(
            top_crop, source_width, source_height
        )
    else:
        top_x, top_y, top_w, top_h = scale_preset_crop(
            CropBox(x=1440, y=600, width=480, height=480),
            source_width,
            source_height,
        )

    if facecam_h is None and gameplay_h is None:
        eff_facecam_h, eff_gameplay_h = _compute_adaptive_split_heights(
            top_w,
            top_h,
            target_width=target_width,
            target_height=target_height,
            default_facecam_h=720,
        )
    elif facecam_h is not None and gameplay_h is None:
        eff_facecam_h = max(2, int(facecam_h) - (int(facecam_h) % 2))
        eff_gameplay_h = max(2, int(target_height) - eff_facecam_h)
    elif gameplay_h is not None and facecam_h is None:
        eff_gameplay_h = max(2, int(gameplay_h) - (int(gameplay_h) % 2))
        eff_facecam_h = max(2, int(target_height) - eff_gameplay_h)
    else:
        eff_facecam_h = int(facecam_h)
        eff_gameplay_h = int(gameplay_h)

    if bottom_crop is not None:
        bot_x, bot_y, bot_w, bot_h = _clamp_even_crop(
            bottom_crop, source_width, source_height
        )
        bot_sharp = _build_adaptive_sharpen_filter(
            bot_w, bot_h, target_width, eff_gameplay_h, ffmpeg_bin=ffmpeg_bin
        )
        bot_sharp_seg = f",{bot_sharp}" if bot_sharp else ""
        bottom_chain = (
            f"[0:V]crop=w={bot_w}:h={bot_h}:x={bot_x}:y={bot_y},"
            f"scale={target_width}:{eff_gameplay_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},"
            f"crop={target_width}:{eff_gameplay_h}{bot_sharp_seg},setsar=1:1[bot];"
        )
    else:
        crop_x, crop_y, crop_w, crop_h = _default_aspect_crop(
            source_width, source_height, target_width, eff_gameplay_h
        )
        bot_sharp = _build_adaptive_sharpen_filter(
            crop_w, crop_h, target_width, eff_gameplay_h, ffmpeg_bin=ffmpeg_bin
        )
        bot_sharp_seg = f",{bot_sharp}" if bot_sharp else ""
        bottom_chain = (
            f"[0:V]crop=w={crop_w}:h={crop_h}:x={crop_x}:y={crop_y},"
            f"scale={target_width}:{eff_gameplay_h}:flags={_BROADCAST_SCALE_FLAGS}{bot_sharp_seg},setsar=1:1[bot];"
        )

    top_sharp = _build_adaptive_sharpen_filter(
        top_w, top_h, target_width, eff_facecam_h, ffmpeg_bin=ffmpeg_bin
    )
    top_sharp_seg = f",{top_sharp}" if top_sharp else ""
    if track_cmd_filename:
        cmd_esc = _escape_filter_filename(track_cmd_filename)
        top_crop_chain = (
            f"[0:V]format=yuv444p,sendcmd=f='{cmd_esc}',{track_filter_name}=w={top_w}:h={top_h}:x={top_x}:y={top_y},"
        )
        top_tail = f"{top_sharp_seg},format=yuv420p,setsar=1:1[top];"
    else:
        top_crop_chain = f"[0:V]crop=w={top_w}:h={top_h}:x={top_x}:y={top_y},"
        top_tail = f"{top_sharp_seg},setsar=1:1[top];"

    div_y = max(0, eff_facecam_h - 2)
    filtergraph = (
        f"{top_crop_chain}"
        f"scale={target_width}:{eff_facecam_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},"
        f"crop={target_width}:{eff_facecam_h}{top_tail}"
        f"{bottom_chain}"
        f"[top][bot]vstack=inputs=2,"
        f"drawbox=x=0:y={div_y}:w={target_width}:h=4:color={_STUDIO_DIVIDER_COLOR}:t=fill,"
        f"setsar=1:1,setdar=9/16[outv]"
    )
    return filtergraph


def build_single_vertical_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    target_width: int = 1080,
    target_height: int = 1920,
    track_cmd_filename: Optional[str] = None,
    track_filter_name: str = "crop@track",
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Construct a single-frame non-distorting 9:16 crop+scale filtergraph."""
    if crop_box is not None:
        clamp_fn = _clamp_crop_1px if track_cmd_filename else _clamp_even_crop
        cx, cy, cw, ch = clamp_fn(crop_box, source_width, source_height)
    else:
        cx, cy, cw, ch = _default_aspect_crop(
            source_width, source_height, target_width, target_height
        )

    sharp = _build_adaptive_sharpen_filter(
        cw, ch, target_width, target_height, ffmpeg_bin=ffmpeg_bin
    )
    sharp_seg = f",{sharp}" if sharp else ""

    if track_cmd_filename:
        cmd_esc = _escape_filter_filename(track_cmd_filename)
        crop_stage = f"[0:V]format=yuv444p,sendcmd=f='{cmd_esc}',{track_filter_name}=w={cw}:h={ch}:x={cx}:y={cy},"
        tail = f"{sharp_seg},format=yuv420p,setsar=1:1,setdar=9/16[outv]"
    else:
        crop_stage = f"[0:V]crop=w={cw}:h={ch}:x={cx}:y={cy},"
        tail = f"{sharp_seg},setsar=1:1,setdar=9/16[outv]"

    return (
        f"{crop_stage}"
        f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},"
        f"crop={target_width}:{target_height}{tail}"
    )


def build_pip_overlay_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    cam_crop: Optional[Tuple[int, int, int, int]] = None,
    pip_position: str = "top_right",
    target_width: int = 1080,
    target_height: int = 1920,
    track_cmd_filename: Optional[str] = None,
    track_filter_name: str = "crop@track",
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Construct a blurred-vertical 16:9 foreground + floating webcam PiP filtergraph."""
    clamp_fn = _clamp_crop_1px if track_cmd_filename else _clamp_even_crop
    cx, cy, cw, ch = clamp_fn(
        cam_crop or (int(source_width * 0.72), int(source_height * 0.06), int(source_width * 0.25), int(source_height * 0.36)),
        source_width,
        source_height,
    )
    if track_cmd_filename:
        cmd_esc = _escape_filter_filename(track_cmd_filename)
        cam_stage = f"[0:V]format=yuv444p,sendcmd=f='{cmd_esc}',{track_filter_name}=w={cw}:h={ch}:x={cx}:y={cy},"
        cam_fmt_tail = ",format=yuv420p"
    else:
        cam_stage = f"[0:V]crop=w={cw}:h={ch}:x={cx}:y={cy},"
        cam_fmt_tail = ""

    if cw < 224:
        pip_w = max(280, min(400, int(round(cw * 1.8)) & ~1))
        pip_h = max(240, int(round(pip_w * 340.0 / 400.0)) & ~1) if ch > int(cw * 1.15) else -2
    else:
        pip_w = 400
        pip_h = 340 if ch > int(cw * 1.15) else -2

    eff_pip_h = pip_h if pip_h != -2 else max(2, int(round(pip_w * float(ch) / float(max(1, cw)))) & ~1)
    cam_sharp = _build_adaptive_sharpen_filter(cw, ch, pip_w, eff_pip_h, ffmpeg_bin=ffmpeg_bin)
    cam_sharp_seg = f",{cam_sharp}" if cam_sharp else ""

    scale_cam = (
        f"scale={pip_w}:{pip_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={pip_w}:{pip_h}"
        if pip_h != -2
        else f"scale={pip_w}:-2:flags={_BROADCAST_SCALE_FLAGS}"
    )
    if pip_position == "top_left":
        ox, oy = "44", "110"
    elif pip_position == "top_center":
        ox, oy = "(W-w)/2", "96"
    else:
        ox, oy = "W-w-44", "110"

    fg_target_h = max(2, int(round(target_width * float(source_height) / float(max(1, source_width)))) & ~1)
    fg_sharp = _build_adaptive_sharpen_filter(
        source_width, source_height, target_width, fg_target_h, ffmpeg_bin=ffmpeg_bin
    )
    fg_sharp_seg = f",{fg_sharp}" if fg_sharp else ""

    return (
        f"[0:V]scale={target_width}:{target_height}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},"
        f"crop={target_width}:{target_height},scale=360:640:flags=bilinear,gblur=sigma=18,"
        f"scale={target_width}:{target_height}:flags={_BROADCAST_SCALE_FLAGS},"
        f"eq=brightness=-0.12:saturation=0.92,setsar=1:1[bg];"
        f"[0:V]scale={target_width}:{target_height}:force_original_aspect_ratio=decrease:flags={_BROADCAST_SCALE_FLAGS},"
        f"scale=trunc(iw/2)*2:trunc(ih/2)*2:flags={_BROADCAST_SCALE_FLAGS}{fg_sharp_seg},setsar=1:1[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base];"
        f"{cam_stage}{scale_cam}{cam_sharp_seg}{cam_fmt_tail},"
        f"drawbox=x=0:y=0:w=iw:h=ih:color={_PIP_BORDER_COLOR}:t=3,setsar=1:1[cam];"
        f"[base][cam]overlay={ox}:{oy},setsar=1:1,setdar=9/16[outv]"
    )


def build_irl_letterbox_blur_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    target_width: int = 1080,
    target_height: int = 1920,
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Construct a 9:16 blurred-letterbox filtergraph for IRL 16:9 foreground without PiP."""
    if crop_box is not None:
        cx, cy, cw, ch = _clamp_even_crop(crop_box, source_width, source_height)
        src_crop = f"[0:V]crop=w={cw}:h={ch}:x={cx}:y={cy},"
        eff_sw, eff_sh = cw, ch
    else:
        src_crop = "[0:V]"
        eff_sw, eff_sh = source_width, source_height

    fg_target_h = max(2, int(round(target_width * float(eff_sh) / float(max(1, eff_sw)))) & ~1)
    fg_sharp = _build_adaptive_sharpen_filter(
        eff_sw, eff_sh, target_width, fg_target_h, ffmpeg_bin=ffmpeg_bin
    )
    fg_sharp_seg = f",{fg_sharp}" if fg_sharp else ""

    return (
        f"{src_crop}scale={target_width}:{target_height}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},"
        f"crop={target_width}:{target_height},scale=360:640:flags=bilinear,gblur=sigma=18,"
        f"scale={target_width}:{target_height}:flags={_BROADCAST_SCALE_FLAGS},"
        f"eq=brightness=-0.12:saturation=0.92,setsar=1:1[bg];"
        f"{src_crop}scale={target_width}:{target_height}:force_original_aspect_ratio=decrease:flags={_BROADCAST_SCALE_FLAGS},"
        f"scale=trunc(iw/2)*2:trunc(ih/2)*2:flags={_BROADCAST_SCALE_FLAGS}{fg_sharp_seg},setsar=1:1[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1:1,setdar=9/16[outv]"
    )


def build_dual_cam_split_filtergraph(
    source_width: int = 1920,
    source_height: int = 1080,
    cam1_crop: Optional[Tuple[int, int, int, int]] = None,
    cam2_crop: Optional[Tuple[int, int, int, int]] = None,
    gameplay_crop: Optional[Tuple[int, int, int, int]] = None,
    target_width: int = 1080,
    target_height: int = 1920,
    track_cmd_cam1: Optional[str] = None,
    track_cmd_cam2: Optional[str] = None,
    track_filter_cam1: str = "crop@track_cam1",
    track_filter_cam2: str = "crop@track_cam2",
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Construct a dual-streamer split 9:16 filtergraph (with optional gameplay below and per-cam sendcmd)."""
    clamp1_fn = _clamp_crop_1px if track_cmd_cam1 else _clamp_even_crop
    clamp2_fn = _clamp_crop_1px if track_cmd_cam2 else _clamp_even_crop

    if cam1_crop is not None:
        c1x, c1y, c1w, c1h = clamp1_fn(cam1_crop, source_width, source_height)
    else:
        c1x, c1y, c1w, c1h = scale_preset_crop(
            CropBox(x=40, y=120, width=614, height=486),
            source_width,
            source_height,
        )
    if cam2_crop is not None:
        c2x, c2y, c2w, c2h = clamp2_fn(cam2_crop, source_width, source_height)
    else:
        c2x, c2y, c2w, c2h = scale_preset_crop(
            CropBox(x=1190, y=120, width=614, height=486),
            source_width,
            source_height,
        )

    if track_cmd_cam1:
        cmd1_esc = _escape_filter_filename(track_cmd_cam1)
        cam1_stage = f"[0:V]format=yuv444p,sendcmd=f='{cmd1_esc}',{track_filter_cam1}=w={c1w}:h={c1h}:x={c1x}:y={c1y},"
        cam1_fmt_tail = ",format=yuv420p"
    else:
        cam1_stage = f"[0:V]crop=w={c1w}:h={c1h}:x={c1x}:y={c1y},"
        cam1_fmt_tail = ""

    if track_cmd_cam2:
        cmd2_esc = _escape_filter_filename(track_cmd_cam2)
        cam2_stage = f"[0:V]format=yuv444p,sendcmd=f='{cmd2_esc}',{track_filter_cam2}=w={c2w}:h={c2h}:x={c2x}:y={c2y},"
        cam2_fmt_tail = ",format=yuv420p"
    else:
        cam2_stage = f"[0:V]crop=w={c2w}:h={c2h}:x={c2x}:y={c2y},"
        cam2_fmt_tail = ""

    if gameplay_crop is not None:
        cam_h = 720
        gp_h = target_height - cam_h
        half_w = target_width // 2
        gpx, gpy, gpw, gph = _clamp_even_crop(gameplay_crop, source_width, source_height)
        c1_sharp = _build_adaptive_sharpen_filter(c1w, c1h, half_w, cam_h, ffmpeg_bin=ffmpeg_bin)
        c2_sharp = _build_adaptive_sharpen_filter(c2w, c2h, half_w, cam_h, ffmpeg_bin=ffmpeg_bin)
        gp_sharp = _build_adaptive_sharpen_filter(gpw, gph, target_width, gp_h, ffmpeg_bin=ffmpeg_bin)
        c1_s = f",{c1_sharp}" if c1_sharp else ""
        c2_s = f",{c2_sharp}" if c2_sharp else ""
        gp_s = f",{gp_sharp}" if gp_sharp else ""
        v_div_x = max(0, half_w - 2)
        h_div_y = max(0, cam_h - 2)
        return (
            f"{cam1_stage}"
            f"scale={half_w}:{cam_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={half_w}:{cam_h}{c1_s}{cam1_fmt_tail},setsar=1:1[cam1];"
            f"{cam2_stage}"
            f"scale={half_w}:{cam_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={half_w}:{cam_h}{c2_s}{cam2_fmt_tail},setsar=1:1[cam2];"
            f"[cam1][cam2]hstack=inputs=2,drawbox=x={v_div_x}:y=0:w=4:h={cam_h}:color={_STUDIO_DIVIDER_COLOR}:t=fill[cams];"
            f"[0:V]crop=w={gpw}:h={gph}:x={gpx}:y={gpy},"
            f"scale={target_width}:{gp_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={target_width}:{gp_h}{gp_s},setsar=1:1[bot];"
            f"[cams][bot]vstack=inputs=2,drawbox=x=0:y={h_div_y}:w={target_width}:h=4:color={_STUDIO_DIVIDER_COLOR}:t=fill,setsar=1:1,setdar=9/16[outv]"
        )

    half_h = target_height // 2
    c1_sharp = _build_adaptive_sharpen_filter(c1w, c1h, target_width, half_h, ffmpeg_bin=ffmpeg_bin)
    c2_sharp = _build_adaptive_sharpen_filter(c2w, c2h, target_width, half_h, ffmpeg_bin=ffmpeg_bin)
    c1_s = f",{c1_sharp}" if c1_sharp else ""
    c2_s = f",{c2_sharp}" if c2_sharp else ""
    h_div_y = max(0, half_h - 2)
    return (
        f"{cam1_stage}"
        f"scale={target_width}:{half_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={target_width}:{half_h}{c1_s}{cam1_fmt_tail},setsar=1:1[cam1];"
        f"{cam2_stage}"
        f"scale={target_width}:{half_h}:force_original_aspect_ratio=increase:flags={_BROADCAST_SCALE_FLAGS},crop={target_width}:{half_h}{c2_s}{cam2_fmt_tail},setsar=1:1[cam2];"
        f"[cam1][cam2]vstack=inputs=2,drawbox=x=0:y={h_div_y}:w={target_width}:h=4:color={_STUDIO_DIVIDER_COLOR}:t=fill,setsar=1:1,setdar=9/16[outv]"
    )


def build_filtergraph(
    preset: CreatorPreset,
    source_width: int,
    source_height: int,
    track_cmd_filename: Optional[str] = None,
    initial_crop_override: Optional[Tuple[int, int, int, int]] = None,
    track_filter_name: str = "crop@track",
    crop_ref_width: float = 1920.0,
    crop_ref_height: float = 1080.0,
    track_cmd_cam2: Optional[str] = None,
    initial_crop_2_override: Optional[Tuple[int, int, int, int]] = None,
    track_filter_cam2: str = "crop@track_cam2",
    ffmpeg_bin: Optional[str] = None,
) -> str:
    """Dispatch the appropriate 9:16 filtergraph based on preset layout_mode and crops."""
    if preset.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR:
        irl_crop = initial_crop_override or (
            scale_preset_crop(preset.camera_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.camera_crop
            else None
        )
        return build_irl_letterbox_blur_filtergraph(
            source_width=source_width,
            source_height=source_height,
            crop_box=irl_crop,
            ffmpeg_bin=ffmpeg_bin,
        )

    if preset.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE):
        single_crop = initial_crop_override or (
            scale_preset_crop(preset.camera_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.camera_crop
            else None
        )
        return build_single_vertical_filtergraph(
            source_width=source_width,
            source_height=source_height,
            crop_box=single_crop,
            track_cmd_filename=track_cmd_filename,
            track_filter_name=track_filter_name,
            ffmpeg_bin=ffmpeg_bin,
        )

    if preset.layout_mode == LayoutMode.PIP_OVERLAY:
        cam = initial_crop_override or (
            scale_preset_crop(preset.camera_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.camera_crop
            else None
        )
        return build_pip_overlay_filtergraph(
            source_width=source_width,
            source_height=source_height,
            cam_crop=cam,
            pip_position=preset.pip_position,
            track_cmd_filename=track_cmd_filename,
            track_filter_name=track_filter_name,
            ffmpeg_bin=ffmpeg_bin,
        )

    if preset.layout_mode == LayoutMode.DUAL_CAM_SPLIT:
        cam1 = initial_crop_override or (
            scale_preset_crop(preset.camera_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.camera_crop
            else None
        )
        cam2 = initial_crop_2_override or (
            scale_preset_crop(preset.camera_2_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.camera_2_crop
            else None
        )
        gp = (
            scale_preset_crop(preset.gameplay_crop, source_width, source_height, crop_ref_width, crop_ref_height)
            if preset.gameplay_crop
            else None
        )
        eff_filter_cam1 = (
            track_filter_name
            if (track_cmd_filename and track_filter_name != "crop@track")
            else "crop@track_cam1"
        )
        return build_dual_cam_split_filtergraph(
            source_width=source_width,
            source_height=source_height,
            cam1_crop=cam1,
            cam2_crop=cam2,
            gameplay_crop=gp,
            track_cmd_cam1=track_cmd_filename,
            track_cmd_cam2=track_cmd_cam2,
            track_filter_cam1=eff_filter_cam1,
            track_filter_cam2=track_filter_cam2,
            ffmpeg_bin=ffmpeg_bin,
        )

    scaled_top = initial_crop_override or (
        scale_preset_crop(preset.camera_crop, source_width, source_height, crop_ref_width, crop_ref_height)
        if preset.camera_crop
        else None
    )
    scaled_bot = (
        scale_preset_crop(preset.gameplay_crop, source_width, source_height, crop_ref_width, crop_ref_height)
        if preset.gameplay_crop
        else None
    )
    return build_corrected_split_filtergraph(
        source_width=source_width,
        source_height=source_height,
        top_crop=scaled_top,
        bottom_crop=scaled_bot,
        track_cmd_filename=track_cmd_filename,
        track_filter_name=track_filter_name,
        ffmpeg_bin=ffmpeg_bin,
    )


@dataclass
class SceneRenderSegment:
    """Contiguous timeline slice rendered with its own resolved layout and crops."""

    start_rel: float
    end_rel: float
    decision: SceneCropDecision
    track_cmd_filename: Optional[str] = None
    initial_crop_override: Optional[Tuple[int, int, int, int]] = None
    track_filter_name: str = "crop@track"
    crops_in_source_space: bool = False
    source_index: int = 0
    source_start_rel: Optional[float] = None
    source_end_rel: Optional[float] = None
    face_tracked: bool = False
    track_cmd_cam2_filename: Optional[str] = None
    initial_crop_2_override: Optional[Tuple[int, int, int, int]] = None
    track_filter_cam2: str = "crop@track_cam2"


def _crop_delta_px(a: Optional[CropBox], b: Optional[CropBox]) -> int:
    if a is None and b is None:
        return 0
    if a is None or b is None:
        return 9999
    return max(abs(a.x - b.x), abs(a.y - b.y), abs(a.width - b.width), abs(a.height - b.height))


def _init_crop_delta_px(
    a: Optional[Tuple[int, int, int, int]],
    b: Optional[Tuple[int, int, int, int]],
) -> int:
    if a is None and b is None:
        return 0
    if a is None or b is None:
        return 9999
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]), abs(a[3] - b[3]))


def _apply_render_override(
    preset: CreatorPreset,
    override: Optional[ClipRenderOverride],
) -> CreatorPreset:
    """Merge a per-clip override onto a copy of ``preset`` without mutating the original."""
    if override is None:
        return preset
    eff = preset.model_copy(deep=True)
    fields_set = getattr(override, "model_fields_set", set())
    if override.layout_mode is not None:
        eff.layout_mode = override.layout_mode
        if override.layout_mode in (
            LayoutMode.FACE_TRACKING_9_16,
            LayoutMode.IRL_ADAPTIVE,
            LayoutMode.IRL_LETTERBOX_BLUR,
        ):
            eff.gameplay_crop = None
            if override.camera_crop is None:
                eff.camera_crop = None
                if override.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE):
                    if eff.auto_face_tracking is False:
                        eff.auto_face_tracking = True
                    if override.tracking_mode is None and eff.tracking_mode == TrackingMode.STATIC:
                        if "reference_embeddings" in fields_set:
                            has_refs = bool(override.reference_embeddings)
                        else:
                            has_refs = bool(eff.face_references)
                        eff.tracking_mode = (
                            TrackingMode.LOCK_PRIMARY if has_refs else TrackingMode.FOLLOW_SPEAKER
                        )
    if override.tracking_mode is not None:
        eff.tracking_mode = override.tracking_mode
        if override.tracking_mode != TrackingMode.STATIC and eff.auto_face_tracking is not True:
            eff.auto_face_tracking = True
        elif override.tracking_mode == TrackingMode.STATIC:
            eff.auto_face_tracking = False
    if "camera_crop" in fields_set or override.camera_crop is not None:
        eff.camera_crop = override.camera_crop
    if "camera_2_crop" in fields_set or override.camera_2_crop is not None:
        eff.camera_2_crop = override.camera_2_crop
    if "gameplay_crop" in fields_set or override.gameplay_crop is not None:
        eff.gameplay_crop = override.gameplay_crop
    if override.pip_position is not None:
        eff.pip_position = override.pip_position
    if override.auto_relocate_webcam is not None:
        eff.auto_relocate_webcam = bool(override.auto_relocate_webcam)
    if override.scene_adaptive_layout is not None:
        eff.scene_adaptive_layout = bool(override.scene_adaptive_layout)
    if override.enable_cold_open is not None:
        eff.enable_cold_open = bool(override.enable_cold_open)
    if override.irl_focus_mode is not None:
        eff.irl_focus_mode = override.irl_focus_mode
    if override.no_face_behavior is not None:
        eff.no_face_behavior = override.no_face_behavior
    if getattr(override, "multi_cam_behavior", None) is not None:
        eff.multi_cam_behavior = override.multi_cam_behavior
    if getattr(override, "camera_stability", None) is not None:
        eff.camera_stability = override.camera_stability
    if override.subtitle_margin_v is not None:
        eff.subtitle_preset.margin_v = int(override.subtitle_margin_v)
    if override.subtitle_border_style is not None:
        eff.subtitle_preset.border_style = int(override.subtitle_border_style)  # type: ignore[assignment]
    if override.subtitle_back_color is not None:
        eff.subtitle_preset.back_color = str(override.subtitle_back_color)
    if "reference_embeddings" in fields_set or override.reference_embeddings is not None:
        if override.reference_embeddings:
            from src.core.models import FaceReference

            eff.face_references = [
                FaceReference(label="Clip Lock", embedding=[float(v) for v in emb])
                for emb in override.reference_embeddings
                if emb
            ]
        else:
            eff.face_references = []
    return eff


def _detect_face_relocation_cuts(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    jump_threshold: float = 0.28,
) -> List[float]:
    """Detect sudden sustained corner jumps of the primary streamer webcam (even without luma cuts)."""
    cuts: List[float] = []
    anchor_center: Optional[Tuple[float, float]] = None
    pending_t: Optional[float] = None
    pending_center: Optional[Tuple[float, float]] = None
    pending_streak = 0

    for ts, faces in sampled_faces:
        if not faces:
            continue
        best = max(
            faces,
            key=lambda f: (f.identity_score, 1.0 if f.is_webcam_box else 0.0, f.score),
        )
        cur = (best.cx, best.cy)
        if anchor_center is None:
            anchor_center = cur
            continue
        dist = ((cur[0] - anchor_center[0]) ** 2 + (cur[1] - anchor_center[1]) ** 2) ** 0.5
        if dist >= jump_threshold:
            if pending_center is not None:
                p_dist = ((cur[0] - pending_center[0]) ** 2 + (cur[1] - pending_center[1]) ** 2) ** 0.5
                if p_dist <= 0.14:
                    pending_streak += 1
                else:
                    pending_t = float(ts)
                    pending_center = cur
                    pending_streak = 1
            else:
                pending_t = float(ts)
                pending_center = cur
                pending_streak = 1

            if pending_streak >= 3 and pending_t is not None:
                cuts.append(round(pending_t, 3))
                anchor_center = pending_center
                pending_t = None
                pending_center = None
                pending_streak = 0
        else:
            pending_t = None
            pending_center = None
            pending_streak = 0
    return cuts


def _classify_frame_composition(faces: Sequence[FaceBox]) -> str:
    """Classify a single sampled frame's shot composition into none|single|dual|group."""
    real = _filter_real_faces(faces)
    if not real:
        return "none"
    if len(real) == 1:
        return "single"

    # Count distinct, spatially separated real faces
    distinct: List[FaceBox] = [real[0]]
    for cand in real[1:]:
        is_sep = True
        for sel in distinct:
            dist = float(math.hypot(sel.cx - cand.cx, sel.cy - cand.cy))
            dx = abs(sel.cx - cand.cx)
            if dx < 0.16 and dist < 0.18:
                is_sep = False
                break
            if sel.embedding is not None and cand.embedding is not None:
                if cosine_similarity(sel.embedding, cand.embedding) >= 0.60:
                    is_sep = False
                    break
        if is_sep:
            distinct.append(cand)
    if len(distinct) <= 1:
        return "single"
    if len(distinct) == 2:
        return "dual"
    return "group"


def _detect_composition_cuts(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    min_confirm_s: float = 0.45,
) -> List[float]:
    """Detect sustained transitions between single/dual/group/none shots even without luma cuts."""
    if len(sampled_faces) < 2:
        return []
    cuts: List[float] = []
    cur_state = _classify_frame_composition(sampled_faces[0][1])
    pending_state: Optional[str] = None
    pending_start_t: Optional[float] = None

    for ts, faces in sampled_faces[1:]:
        t = float(ts)
        st = _classify_frame_composition(faces)
        if st == cur_state:
            pending_state = None
            pending_start_t = None
            continue
        if pending_state != st:
            pending_state = st
            pending_start_t = t
        elif pending_start_t is not None and (t - pending_start_t) >= float(min_confirm_s):
            cuts.append(round(pending_start_t, 3))
            cur_state = st
            pending_state = None
            pending_start_t = None
    return cuts


def _detect_face_presence_cuts(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    min_confirm_s: float = 1.5,
) -> List[float]:
    """Detect sustained face-to-no-face or no-face-to-face transitions for IRL adaptive cuts."""
    if len(sampled_faces) < 2:
        return []
    cuts: List[float] = []
    cur_state = bool(sampled_faces[0][1])
    pending_state: Optional[bool] = None
    pending_start_t: Optional[float] = None

    for ts, faces in sampled_faces[1:]:
        t = float(ts)
        has_face = bool(faces)
        if has_face == cur_state:
            pending_state = None
            pending_start_t = None
            continue
        if pending_state != has_face:
            pending_state = has_face
            pending_start_t = t
        elif pending_start_t is not None and (t - pending_start_t) >= min_confirm_s:
            cuts.append(round(pending_start_t, 3))
            cur_state = has_face
            pending_state = None
            pending_start_t = None
    return cuts


_SRC_V_PAD_RE = re.compile(r"\[0:[vV]\]")


def _retarget_filtergraph_io(
    fg: str,
    src_pad: str,
    out_pad: str,
    split_prefix: str,
) -> str:
    """Retarget a standalone filtergraph's ``[0:V]``/``[0:v]`` inputs, ``[outv]`` output, and internal pads."""
    retargeted = re.sub(
        r"\[([A-Za-z_][A-Za-z0-9_]*)\]",
        lambda m: m.group(0) if m.group(1) == "outv" else f"[{split_prefix}_{m.group(1)}]",
        fg,
    )
    matches = list(_SRC_V_PAD_RE.finditer(retargeted))
    n_refs = len(matches)
    prefix = ""
    if n_refs > 1 and src_pad not in ("[0:V]", "[0:v]"):
        split_labels = [f"[{split_prefix}_{i}]" for i in range(n_refs)]
        prefix = f"{src_pad}split={n_refs}{''.join(split_labels)};"
        for lbl in split_labels:
            retargeted = _SRC_V_PAD_RE.sub(lbl, retargeted, count=1)
    elif n_refs >= 1 and src_pad not in ("[0:V]", "[0:v]"):
        retargeted = _SRC_V_PAD_RE.sub(src_pad, retargeted, count=1)

    if retargeted.endswith("[outv]"):
        retargeted = retargeted[:-6] + out_pad
    else:
        retargeted = retargeted.replace("[outv]", out_pad)
    return prefix + retargeted


_SUBTITLE_FILTER_ERROR_RE = re.compile(
    r"\[(?:Parsed_(?:ass|subtitles)_\d+|ass|subtitles)\s*@\s*[^\]]+\][^\r\n]*\b(?:error|failed|unable|could\s+not)\b|"
    r"ass_read_file\([^)\r\n]*\)\s*:|"
    r"could\s+not\s+create\s+a\s+libass\s+track|"
    r"error\s+initializing\s+filter\s+['\"]?(?:ass|subtitles)\b|"
    r"no\s+such\s+filter\s*:\s*['\"]?(?:ass|subtitles)\b|"
    r"fontconfig\s+error|"
    r"(?<!--enable-)libass[^\r\n]*\b(?:error|failed)\b",
    re.IGNORECASE,
)


def _has_subtitle_filter_error(stderr_text: Optional[str]) -> bool:
    """Return True only for real ASS/libass/fontconfig filter failures (never --enable-libass)."""
    return bool(_SUBTITLE_FILTER_ERROR_RE.search(stderr_text or ""))


def _compute_subtitle_safe_bottom_ratio(
    preset: CreatorPreset,
    layout_mode: Optional[LayoutMode] = None,
) -> float:
    """Compute normalized bottom safe-zone fraction reserved for subtitles in the face crop."""
    eff_layout = layout_mode or preset.layout_mode
    sub = getattr(preset, "subtitle_preset", None)
    if sub is None:
        return 0.0
    alignment = int(getattr(sub, "alignment", 2))
    if alignment not in (1, 2, 3):
        return 0.0
    margin_v = max(0, int(getattr(sub, "margin_v", 0)))
    if eff_layout in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE):
        return min(0.45, float(margin_v) / 1920.0)
    if eff_layout == LayoutMode.SPLIT_SCREEN_PRESET:
        return min(0.45, max(0.0, (float(margin_v) - 1200.0) / 720.0))
    return 0.0


def _compute_dual_split_divider_margin_v(sub_preset: SubtitlePreset) -> int:
    """Compute safe ASS MarginV placing subtitles on the 50/50 Dual-Cam central divider (~50% height)."""
    font_sz = int(getattr(sub_preset, "font_size", 54) or 54)
    return max(0, min(1600, 960 - int(round(font_sz * 0.60))))


def _slice_relative_words(
    words: Optional[Sequence[TranscriptionWord]],
    seg_start: float,
    seg_end: float,
) -> List[TranscriptionWord]:
    """Slice TranscriptionWord items overlapping [seg_start, seg_end] into segment-relative [0, dur] seconds."""
    if not words:
        return []
    s0 = float(seg_start)
    e0 = float(seg_end)
    dur = max(0.0, e0 - s0)
    if dur <= 0.0:
        return []
    out: List[TranscriptionWord] = []
    for w in words:
        if w.end > s0 and w.start < e0:
            ws = max(0.0, min(dur, float(w.start) - s0))
            we = max(ws, min(dur, float(w.end) - s0))
            out.append(
                TranscriptionWord(
                    word=w.word,
                    start=ws,
                    end=we,
                    probability=w.probability,
                )
            )
    return out


def _vision_analysis_to_dict(
    vis: VisionAnalysis,
    cache_key: str,
    crop_params_hash: str,
) -> Dict[str, Any]:
    """Serialize VisionAnalysis to a compact JSON-compatible dict."""
    serialized_faces: List[List[Any]] = []
    for ts, flist in vis.sampled_faces:
        items: List[Dict[str, Any]] = []
        for f in flist:
            item: Dict[str, Any] = {
                "b": [round(float(f.x1), 6), round(float(f.y1), 6), round(float(f.x2), 6), round(float(f.y2), 6)],
                "s": round(float(f.score), 5),
                "mm": round(float(f.mouth_motion), 5),
                "ids": round(float(f.identity_score), 5),
                "iw": bool(f.is_webcam_box),
            }
            if f.embedding is not None:
                item["emb"] = [round(float(v), 6) for v in f.embedding]
            if f.webcam_box is not None:
                item["wb"] = [round(float(v), 6) for v in f.webcam_box]
            if f.landmarks is not None:
                item["lm"] = [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in f.landmarks]
            if f.track_id is not None:
                item["tid"] = int(f.track_id)
            if f.av_speaker_score is not None:
                item["av"] = round(float(f.av_speaker_score), 5)
            items.append(item)
        serialized_faces.append([round(float(ts), 4), items])

    serialized_wboxes: List[Dict[str, Any]] = []
    for wb in vis.webcam_boxes or []:
        if isinstance(wb, WebcamOverlayBox):
            serialized_wboxes.append(
                {
                    "x1": round(float(wb.x1), 6),
                    "y1": round(float(wb.y1), 6),
                    "x2": round(float(wb.x2), 6),
                    "y2": round(float(wb.y2), 6),
                    "confidence": round(float(wb.confidence), 5),
                    "face_inside": bool(wb.face_inside),
                    "corner": str(wb.corner or ""),
                }
            )

    return {
        "schema_version": _VISION_CACHE_SCHEMA_VERSION,
        "cache_key": cache_key,
        "crop_params_hash": crop_params_hash,
        "scene_cuts": [round(float(c), 4) for c in vis.scene_cuts],
        "keyframes": [
            [round(float(k.timestamp), 4), int(k.x), int(k.y), int(k.width), int(k.height), bool(k.is_cut)]
            for k in vis.keyframes
        ],
        "faces_detected_count": int(vis.faces_detected_count),
        "sampled_faces": serialized_faces,
        "webcam_boxes": serialized_wboxes,
        "primary_embedding": [round(float(v), 6) for v in vis.primary_embedding] if vis.primary_embedding else None,
        "sampled_motion_centers": [
            [round(float(t), 4), ([round(float(mc[0]), 5), round(float(mc[1]), 5)] if mc is not None else None)]
            for t, mc in (vis.sampled_motion_centers or [])
        ],
        "audio_energy_curve": [
            [round(float(t), 4), round(float(v), 5)]
            for t, v in (vis.audio_energy_curve or [])
        ],
        "sampled_active_boxes": [
            [round(float(t), 4), [round(float(v), 4) for v in ab]]
            for t, ab in (getattr(vis, "sampled_active_boxes", None) or [])
        ],
    }


def _vision_analysis_from_dict(data: Dict[str, Any]) -> VisionAnalysis:
    """Reconstruct a VisionAnalysis instance from cached JSON payload."""
    sampled_faces: List[Tuple[float, List[FaceBox]]] = []
    for entry in data.get("sampled_faces", []):
        ts = float(entry[0])
        flist: List[FaceBox] = []
        for item in entry[1]:
            box = item["b"]
            emb_raw = item.get("emb")
            wb_raw = item.get("wb")
            lm_raw = item.get("lm")
            flist.append(
                FaceBox(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    score=float(item.get("s", 0.0)),
                    mouth_motion=float(item.get("mm", 0.0)),
                    embedding=tuple(float(v) for v in emb_raw) if emb_raw is not None else None,
                    identity_score=float(item.get("ids", 0.0)),
                    is_webcam_box=bool(item.get("iw", False)),
                    webcam_box=tuple(float(v) for v in wb_raw) if wb_raw is not None else None,  # type: ignore[arg-type]
                    landmarks=tuple((float(p[0]), float(p[1])) for p in lm_raw) if lm_raw is not None else None,
                    track_id=int(item["tid"]) if item.get("tid") is not None else None,
                    av_speaker_score=float(item["av"]) if item.get("av") is not None else None,
                )
            )
        sampled_faces.append((ts, flist))

    webcam_boxes = [
        WebcamOverlayBox(
            x1=float(wb["x1"]),
            y1=float(wb["y1"]),
            x2=float(wb["x2"]),
            y2=float(wb["y2"]),
            confidence=float(wb["confidence"]),
            face_inside=bool(wb.get("face_inside", True)),
            corner=str(wb.get("corner", "")),
        )
        for wb in data.get("webcam_boxes", [])
    ]
    keyframes = [
        CropKeyframe(
            timestamp=float(k[0]),
            x=int(k[1]),
            y=int(k[2]),
            width=int(k[3]),
            height=int(k[4]),
            is_cut=bool(k[5]),
        )
        for k in data.get("keyframes", [])
    ]
    motion_centers: List[Tuple[float, Optional[Tuple[float, float]]]] = [
        (float(t), (float(mc[0]), float(mc[1])) if mc is not None else None)
        for t, mc in data.get("sampled_motion_centers", [])
    ]
    audio_curve: List[Tuple[float, float]] = [
        (float(t), float(v))
        for t, v in data.get("audio_energy_curve", [])
    ]
    active_boxes: List[Tuple[float, Tuple[float, float, float, float]]] = [
        (float(t), (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])))
        for t, ab in data.get("sampled_active_boxes", [])
        if isinstance(ab, (list, tuple)) and len(ab) == 4
    ]
    prim_emb = data.get("primary_embedding")
    return VisionAnalysis(
        scene_cuts=[float(c) for c in data.get("scene_cuts", [])],
        keyframes=keyframes,
        faces_detected_count=int(data.get("faces_detected_count", 0)),
        sampled_faces=sampled_faces,
        webcam_boxes=webcam_boxes,
        primary_embedding=[float(v) for v in prim_emb] if prim_emb is not None else None,
        sampled_motion_centers=motion_centers,
        audio_energy_curve=audio_curve,
        sampled_active_boxes=active_boxes,
    )


def _build_vision_cache_key(
    src_abs: Path,
    clip_id: str,
    span_tag: str,
    start_time: float,
    end_time: float,
    source_w: int,
    source_h: int,
    sample_fps: float,
    is_static_mode: bool,
    reference_embeddings: Optional[Sequence[Sequence[float]]],
    vad_intervals: Optional[Sequence[Tuple[float, float]]],
) -> str:
    """Build deterministic SHA-256 cache key bound to source file state and vision params."""
    try:
        st = src_abs.stat()
        file_fp = f"{src_abs.resolve()}|{int(st.st_size)}|{int(st.st_mtime_ns)}"
    except OSError:
        file_fp = str(src_abs)

    payload = {
        "v": _VISION_CACHE_SCHEMA_VERSION,
        "clip_id": str(clip_id),
        "span": span_tag,
        "file": file_fp,
        "start": round(float(start_time), 3),
        "end": round(float(end_time), 3),
        "sw": int(source_w),
        "sh": int(source_h),
        "fps": round(float(sample_fps), 3),
        "static": bool(is_static_mode),
        "refs": [
            [round(float(v), 5) for v in emb]
            for emb in (reference_embeddings or [])
        ],
        "vad": [
            [round(float(s), 3), round(float(e), 3)]
            for s, e in (vad_intervals or [])
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_crop_params_hash(
    crop_w: int,
    crop_h: int,
    tracking_mode: str,
    no_face_behavior: str,
    irl_focus_mode: str,
    camera_stability: str,
    subtitle_safe_bottom_ratio: float,
    adaptive_zoom: bool,
    words: Optional[Sequence[TranscriptionWord]],
) -> str:
    payload = {
        "cw": int(crop_w),
        "ch": int(crop_h),
        "tm": str(tracking_mode),
        "nfb": str(no_face_behavior),
        "irl": str(irl_focus_mode),
        "stab": str(camera_stability),
        "sub_r": round(float(subtitle_safe_bottom_ratio), 4),
        "az": bool(adaptive_zoom),
        "words": [
            [round(float(w.start), 3), round(float(w.end), 3), str(w.word)]
            for w in (words or [])
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _get_or_analyze_vision(
    work_dir: Path,
    clip_id: str,
    span_tag: str,
    src_abs: Path,
    start_time: float,
    end_time: float,
    source_w: int,
    source_h: int,
    crop_w: int,
    crop_h: int,
    sample_fps: float,
    tracking_mode: str,
    reference_embeddings: Optional[Sequence[Sequence[float]]],
    vad_intervals: Optional[Sequence[Tuple[float, float]]],
    no_face_behavior: str,
    irl_focus_mode: str,
    cancel_event: Optional[threading.Event],
    camera_stability: str,
    subtitle_safe_bottom_ratio: float,
    adaptive_zoom: bool,
    audio_energy_curve: Optional[Sequence[Tuple[float, float]]],
    words: Optional[Sequence[TranscriptionWord]],
    even_step: bool = False,
) -> Tuple[VisionAnalysis, bool]:
    """Load cached VisionAnalysis when valid, or run ONNX vision analysis and persist JSON cache."""
    is_static = str(tracking_mode).lower() == "static"
    cache_key = _build_vision_cache_key(
        src_abs=src_abs,
        clip_id=clip_id,
        span_tag=span_tag,
        start_time=start_time,
        end_time=end_time,
        source_w=source_w,
        source_h=source_h,
        sample_fps=sample_fps,
        is_static_mode=is_static,
        reference_embeddings=reference_embeddings,
        vad_intervals=vad_intervals,
    )
    crop_hash = _build_crop_params_hash(
        crop_w=crop_w,
        crop_h=crop_h,
        tracking_mode=tracking_mode,
        no_face_behavior=no_face_behavior,
        irl_focus_mode=irl_focus_mode,
        camera_stability=camera_stability,
        subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
        adaptive_zoom=adaptive_zoom,
        words=words,
    )
    safe_clip = _sanitize_clip_id(clip_id)
    cache_dir = work_dir / "vision_cache"
    cache_file = cache_dir / f"{safe_clip}_{span_tag}.vision.json"

    if cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                isinstance(payload, dict)
                and payload.get("schema_version") == _VISION_CACHE_SCHEMA_VERSION
                and payload.get("cache_key") == cache_key
            ):
                vis = _vision_analysis_from_dict(payload)
                if payload.get("crop_params_hash") != crop_hash and vis.sampled_faces:
                    shifted_vad: Optional[List[Tuple[float, float]]] = None
                    if vad_intervals is not None:
                        t0 = float(start_time)
                        seg_dur = max(0.0, float(end_time) - t0)
                        shifted_vad = [
                            (max(0.0, float(vs) - t0), min(seg_dur, float(ve) - t0))
                            for vs, ve in vad_intervals
                            if min(seg_dur, float(ve) - t0) > max(0.0, float(vs) - t0)
                        ]
                    eff_refs = (
                        [list(r) for r in reference_embeddings]
                        if reference_embeddings
                        else ([vis.primary_embedding] if vis.primary_embedding else None)
                    )
                    vis.keyframes = build_crop_track(
                        sampled_faces=vis.sampled_faces,
                        scene_cuts=vis.scene_cuts,
                        source_width=source_w,
                        source_height=source_h,
                        crop_width=crop_w,
                        crop_height=crop_h,
                        tracking_mode=tracking_mode,
                        vad_intervals=shifted_vad,
                        reference_embeddings=eff_refs,
                        webcam_boxes=vis.webcam_boxes,
                        no_face_behavior=no_face_behavior,
                        irl_focus_mode=irl_focus_mode,
                        sampled_motion_centers=vis.sampled_motion_centers,
                        camera_stability=camera_stability,
                        subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
                        adaptive_zoom=adaptive_zoom,
                        audio_energy_curve=vis.audio_energy_curve or None,
                        words=words,
                        even_step=even_step,
                    )
                return vis, True
        except Exception as exc:
            logger.debug("Vision cache read skipped for %s: %s", cache_file.name, exc)

    vis = analyze_video_segment_vision(
        video_path=src_abs,
        start_time=start_time,
        end_time=end_time,
        source_width=source_w,
        source_height=source_h,
        crop_width=crop_w,
        crop_height=crop_h,
        sample_fps=sample_fps,
        tracking_mode=tracking_mode,
        reference_embeddings=reference_embeddings,
        vad_intervals=vad_intervals,
        no_face_behavior=no_face_behavior,
        irl_focus_mode=irl_focus_mode,
        cancel_event=cancel_event,
        camera_stability=camera_stability,
        subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
        adaptive_zoom=adaptive_zoom,
        audio_energy_curve=audio_energy_curve,
        words=words,
        even_step=even_step,
    )
    if cancel_event is None or not cancel_event.is_set():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_dir / f"{safe_clip}_{span_tag}.vision.part"
            serialized = _vision_analysis_to_dict(vis, cache_key=cache_key, crop_params_hash=crop_hash)
            tmp_cache.write_text(json.dumps(serialized, separators=(",", ":")), encoding="utf-8")
            atomic_replace_with_retry(tmp_cache, cache_file)
        except Exception as exc:
            logger.debug("Vision cache write skipped for %s: %s", cache_file.name, exc)
    return vis, False


class RenderCancelledError(RuntimeError):
    """Raised when clip rendering is aborted via cancel_event."""


class VideoRenderEngine:
    """Production single-pass FFmpeg rendering engine."""

    def __init__(
        self,
        threads: int = 2,
        ffmpeg_path: Optional[str] = None,
        encoder: str = "auto",
        enable_face_tracking: bool = True,
        on_proc_created: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
    ):
        self.threads = threads
        self.ffmpeg_path = ffmpeg_path
        self.encoder = encoder
        self.enable_face_tracking = enable_face_tracking
        self.on_proc_created = on_proc_created

    def _compute_tracking_plan(
        self,
        src_abs: Path,
        clip: ClipCandidate,
        preset: CreatorPreset,
        source_w: int,
        source_h: int,
        work_dir: Path,
        use_cold_open: bool,
        co_start: Optional[float],
        co_end: Optional[float],
        cold_open_dur: float,
        vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        cancel_event: Optional[threading.Event] = None,
        created_files: Optional[List[Path]] = None,
        words: Optional[Sequence[TranscriptionWord]] = None,
        audio_energy_curve: Optional[Sequence[Tuple[float, float]]] = None,
        cache_stats: Optional[Dict[str, bool]] = None,
    ) -> Tuple[Optional[str], Optional[Tuple[int, int, int, int]], int, Optional[VisionAnalysis], Optional[VisionAnalysis]]:
        """Run vision analysis and write sendcmd tracking script when face tracking is active."""
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError("Renderização cancelada pelo usuário.")
        need_vision = (
            self.enable_face_tracking
            and (
                preset.should_use_face_tracking()
                or preset.auto_relocate_webcam
                or preset.scene_adaptive_layout
                or preset.layout_mode in (
                    LayoutMode.AUTO_ADAPTIVE,
                    LayoutMode.PIP_OVERLAY,
                    LayoutMode.DUAL_CAM_SPLIT,
                    LayoutMode.IRL_ADAPTIVE,
                    LayoutMode.IRL_LETTERBOX_BLUR,
                )
            )
        )
        if not need_vision:
            return None, None, 0, None, None

        if preset.camera_crop is not None:
            _, _, crop_w, crop_h = scale_preset_crop(preset.camera_crop, source_w, source_h)
        elif preset.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE):
            _, _, crop_w, crop_h = _default_aspect_crop(source_w, source_h, 1080, 1920)
        else:
            cam_w = max(240, int(round(source_w * 0.30)))
            cam_h = max(160, int(round(cam_w * 2.0 / 3.0)))
            _, _, crop_w, crop_h = _clamp_even_crop((0, 0, cam_w, cam_h), source_w, source_h)

        raw_tmode = preset.effective_tracking_mode()
        if (
            getattr(preset, "multi_cam_behavior", MultiCamBehavior.HARD_CUT_SPEAKER) == MultiCamBehavior.LOCK_PRIMARY
            and raw_tmode == TrackingMode.FOLLOW_SPEAKER
        ):
            raw_tmode = TrackingMode.LOCK_PRIMARY
        eff_tmode = raw_tmode.value
        no_face_beh_val = preset.no_face_behavior.value
        irl_focus_val = preset.irl_focus_mode.value
        cam_stab_val = getattr(preset, "camera_stability", CameraStability.SMOOTH).value
        refs = preset.get_reference_embeddings() or None
        sub_bottom_ratio = _compute_subtitle_safe_bottom_ratio(preset, preset.layout_mode)
        use_adaptive_zoom = (
            preset.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE)
            and preset.camera_crop is None
        )

        # `vad_intervals` arriving at render_clip are clip-relative [0, clip.duration].
        # `analyze_video_segment_vision` expects source-absolute seconds and shifts by -start_time.
        main_vad: Optional[List[Tuple[float, float]]] = None
        if vad_intervals is not None:
            clip_s = float(clip.start_time)
            clip_e = float(clip.end_time)
            main_vad = []
            for vs, ve in vad_intervals:
                s_abs = max(clip_s, clip_s + float(vs))
                e_abs = min(clip_e, clip_s + float(ve))
                if e_abs > s_abs:
                    main_vad.append((round(s_abs, 3), round(e_abs, 3)))

        co_vis: Optional[VisionAnalysis] = None
        all_keyframes: List[CropKeyframe] = []
        scene_cuts_total = 0

        vision_sample_fps = 6.0 if preset.should_use_face_tracking() else 2.0
        main_words = _slice_relative_words(words, clip.start_time, clip.end_time)

        main_vis, main_hit = _get_or_analyze_vision(
            work_dir=work_dir,
            clip_id=clip.clip_id,
            span_tag="main",
            src_abs=src_abs,
            start_time=clip.start_time,
            end_time=clip.end_time,
            source_w=source_w,
            source_h=source_h,
            crop_w=crop_w,
            crop_h=crop_h,
            sample_fps=vision_sample_fps,
            tracking_mode=eff_tmode,
            reference_embeddings=refs,
            vad_intervals=main_vad,
            no_face_behavior=no_face_beh_val,
            irl_focus_mode=irl_focus_val,
            cancel_event=cancel_event,
            camera_stability=cam_stab_val,
            subtitle_safe_bottom_ratio=sub_bottom_ratio,
            adaptive_zoom=use_adaptive_zoom,
            audio_energy_curve=audio_energy_curve,
            words=main_words or None,
            even_step=False,
        )
        if cache_stats is not None:
            cache_stats["vision_cache_hit"] = bool(main_hit)
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError("Renderização cancelada pelo usuário.")
        scene_cuts_total += len(main_vis.scene_cuts)

        if use_cold_open and co_start is not None and co_end is not None and cold_open_dur > 0.0:
            co_vad: Optional[List[Tuple[float, float]]] = None
            if main_vad:
                overlapped = [
                    (round(max(float(co_start), s), 3), round(min(float(co_end), e), 3))
                    for s, e in main_vad
                    if e > float(co_start) and s < float(co_end)
                ]
                co_vad = overlapped or None

            co_refs = refs or (
                [main_vis.primary_embedding] if main_vis and main_vis.primary_embedding else None
            )
            co_words = _slice_relative_words(words, co_start, co_end)
            co_vis, co_hit = _get_or_analyze_vision(
                work_dir=work_dir,
                clip_id=clip.clip_id,
                span_tag="co",
                src_abs=src_abs,
                start_time=co_start,
                end_time=co_end,
                source_w=source_w,
                source_h=source_h,
                crop_w=crop_w,
                crop_h=crop_h,
                sample_fps=vision_sample_fps,
                tracking_mode=eff_tmode,
                reference_embeddings=co_refs,
                vad_intervals=co_vad,
                no_face_behavior=no_face_beh_val,
                irl_focus_mode=irl_focus_val,
                cancel_event=cancel_event,
                camera_stability=cam_stab_val,
                subtitle_safe_bottom_ratio=0.0,
                adaptive_zoom=False,
                audio_energy_curve=audio_energy_curve,
                words=co_words or None,
                even_step=False,
            )
            if cache_stats is not None:
                cache_stats["vision_cache_hit"] = bool(main_hit and co_hit)
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("Renderização cancelada pelo usuário.")
            scene_cuts_total += len(co_vis.scene_cuts)
            for kf in co_vis.keyframes:
                if kf.timestamp < cold_open_dur - 0.02:
                    all_keyframes.append(kf)

        has_samples = bool(main_vis and main_vis.sampled_faces) or bool(co_vis and co_vis.sampled_faces)
        will_use_scene_planner = has_samples and (
            preset.auto_relocate_webcam
            or preset.scene_adaptive_layout
            or preset.layout_mode in (
                LayoutMode.AUTO_ADAPTIVE,
                LayoutMode.IRL_ADAPTIVE,
                LayoutMode.IRL_LETTERBOX_BLUR,
            )
            or (preset.layout_mode == LayoutMode.DUAL_CAM_SPLIT and preset.should_use_face_tracking())
        )
        if will_use_scene_planner:
            return None, None, scene_cuts_total, co_vis, main_vis

        if not preset.should_use_face_tracking():
            return None, None, scene_cuts_total, co_vis, main_vis

        for idx, kf in enumerate(main_vis.keyframes):
            shifted_t = round(kf.timestamp + cold_open_dur, 3)
            is_cut = kf.is_cut or (use_cold_open and idx == 0)
            all_keyframes.append(
                CropKeyframe(
                    timestamp=shifted_t,
                    x=kf.x,
                    y=kf.y,
                    width=kf.width,
                    height=kf.height,
                    is_cut=is_cut,
                )
            )

        if not all_keyframes:
            return None, None, scene_cuts_total, co_vis, main_vis

        fixed_w = max(2, min(source_w & ~1, min(kf.width for kf in all_keyframes) & ~1))
        fixed_h = max(2, min(source_h & ~1, min(kf.height for kf in all_keyframes) & ~1))

        is_full_height_track = (
            preset.layout_mode == LayoutMode.FACE_TRACKING_9_16
            or crop_h >= int(source_h * 0.85)
        )
        clamp_to_camera_crop = False
        bx = by = bw = bh = 0
        if preset.camera_crop is not None and not is_full_height_track:
            bx, by, bw, bh = scale_preset_crop(preset.camera_crop, source_w, source_h)
            fixed_w = max(2, min(fixed_w, bw) & ~1)
            fixed_h = max(2, min(fixed_h, bh) & ~1)
            if fixed_w < bw or fixed_h < bh:
                clamp_to_camera_crop = True

        if (
            use_adaptive_zoom
            and not clamp_to_camera_crop
            and len({(kf.width, kf.height) for kf in all_keyframes}) > 1
        ):
            all_keyframes = [
                CropKeyframe(
                    timestamp=kf.timestamp,
                    x=kx,
                    y=ky,
                    width=kw,
                    height=kh,
                    is_cut=kf.is_cut,
                )
                for kf in all_keyframes
                for kx, ky, kw, kh in [_clamp_crop_1px((kf.x, kf.y, kf.width, kf.height), source_w, source_h)]
            ]
        elif clamp_to_camera_crop:
            unified_kfs: List[CropKeyframe] = []
            for kf in all_keyframes:
                nx = kf.x + (kf.width - fixed_w) // 2
                ny = kf.y + (kf.height - fixed_h) // 2
                kx = max(bx, min(bx + bw - fixed_w, nx))
                ky = max(by, min(by + bh - fixed_h, ny))
                kx = max(0, min(max(0, source_w - fixed_w), kx))
                ky = max(0, min(max(0, source_h - fixed_h), ky))
                unified_kfs.append(
                    CropKeyframe(
                        timestamp=kf.timestamp,
                        x=kx,
                        y=ky,
                        width=fixed_w,
                        height=fixed_h,
                        is_cut=kf.is_cut,
                    )
                )
            all_keyframes = unified_kfs
        else:
            unified_kfs = []
            for kf in all_keyframes:
                nx = kf.x + (kf.width - fixed_w) // 2
                ny = kf.y + (kf.height - fixed_h) // 2
                kx, ky, kw, kh = _clamp_crop_1px((nx, ny, fixed_w, fixed_h), source_w, source_h)
                unified_kfs.append(
                    CropKeyframe(
                        timestamp=kf.timestamp,
                        x=kx,
                        y=ky,
                        width=kw,
                        height=kh,
                        is_cut=kf.is_cut,
                    )
                )
            all_keyframes = unified_kfs

        total_faces = (co_vis.faces_detected_count if co_vis else 0) + (
            main_vis.faces_detected_count if main_vis else 0
        )
        motion_saliency_used = (
            preset.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.IRL_ADAPTIVE)
            and (
                preset.no_face_behavior == NoFaceBehavior.MOTION_SALIENCY
                or preset.irl_focus_mode == IrlFocusMode.OBJECT_MOTION
            )
            and (
                bool(co_vis and co_vis.sampled_motion_centers and any(mc is not None for _, mc in co_vis.sampled_motion_centers))
                or bool(main_vis and main_vis.sampled_motion_centers and any(mc is not None for _, mc in main_vis.sampled_motion_centers))
            )
        )
        has_xy_motion = len({(kf.x, kf.y, kf.width, kf.height) for kf in all_keyframes}) > 1
        if not has_xy_motion or (total_faces == 0 and not motion_saliency_used):
            return None, None, scene_cuts_total, co_vis, main_vis

        safe_clip_id = _sanitize_clip_id(clip.clip_id)
        cmd_path = work_dir / f"{safe_clip_id}_track.cmd"
        written = write_sendcmd_script(
            all_keyframes,
            cmd_path,
            source_width=source_w,
            source_height=source_h,
            even_step=False,
        )
        if not written:
            return None, None, scene_cuts_total, co_vis, main_vis
        if created_files is not None:
            created_files.append(written)

        first = all_keyframes[0]
        return written.name, (first.x, first.y, first.width, first.height), scene_cuts_total, co_vis, main_vis

    @staticmethod
    def _plan_dual_cam_tracking(
        sub_samples: Sequence[Tuple[float, Sequence[FaceBox]]],
        decision: SceneCropDecision,
        source_w: int,
        source_h: int,
        preset: CreatorPreset,
        eff_tmode: str,
        cam_stab_val: str,
        refs: Optional[List[List[float]]],
        seg_wboxes: Sequence[WebcamOverlayBox],
        sub_vad: Optional[Sequence[Tuple[float, float]]],
        work_dir: Path,
        clip_id: str,
        seg_prefix: str,
        idx_label: str,
        has_manual_margin_v: bool = False,
        audio_energy_curve: Optional[Sequence[Tuple[float, float]]] = None,
        created_files: Optional[List[Path]] = None,
        seg_frames_rgb: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[
        Optional[str],
        Optional[Tuple[int, int, int, int]],
        str,
        Optional[str],
        Optional[Tuple[int, int, int, int]],
        str,
        bool,
        bool,
    ]:
        """Run independent zero-lag offline tracking for cam1 and cam2 in DUAL_CAM_SPLIT."""
        is_2plus1 = decision.gameplay_crop is not None
        pane_w, pane_h = (540, 720) if is_2plus1 else (1080, 960)
        _, _, base_cw, base_ch = _default_aspect_crop(source_w, source_h, pane_w, pane_h)

        c1_tids = set(decision.cam1_track_ids or ())
        c2_tids = set(decision.cam2_track_ids or ())

        def _crop_center_norm(cb: Optional[CropBox], fallback_x: float) -> Tuple[float, float]:
            if cb is None:
                return (fallback_x, 0.5)
            return (
                (cb.x + 0.5 * cb.width) / float(max(1, source_w)),
                (cb.y + 0.5 * cb.height) / float(max(1, source_h)),
            )

        c1_cx, c1_cy = _crop_center_norm(decision.camera_crop, 0.25)
        c2_cx, c2_cy = _crop_center_norm(decision.camera_2_crop, 0.75)

        cam1_samples: List[Tuple[float, List[FaceBox]]] = []
        cam2_samples: List[Tuple[float, List[FaceBox]]] = []
        for ts_v, fl in sub_samples:
            f1_list: List[FaceBox] = []
            f2_list: List[FaceBox] = []
            for f in _filter_real_faces(fl):
                tid = getattr(f, "track_id", None)
                if c1_tids and tid in c1_tids:
                    f1_list.append(f)
                    continue
                if c2_tids and tid in c2_tids:
                    f2_list.append(f)
                    continue
                d1 = ((f.cx - c1_cx) ** 2 + (f.cy - c1_cy) ** 2) ** 0.5
                d2 = ((f.cx - c2_cx) ** 2 + (f.cy - c2_cy) ** 2) ** 0.5
                if d1 <= d2:
                    f1_list.append(f)
                else:
                    f2_list.append(f)
            cam1_samples.append((ts_v, f1_list))
            cam2_samples.append((ts_v, f2_list))

        n_samples = max(1, len(sub_samples))
        c1_face_frames = sum(1 for _, fl in cam1_samples if fl)
        c2_face_frames = sum(1 for _, fl in cam2_samples if fl)
        has_explicit_static_cams = preset.camera_crop is not None and preset.camera_2_crop is not None
        if not has_explicit_static_cams:
            min_req = 1 if n_samples <= 2 else max(2, int(math.ceil(n_samples * 0.35)))
            if c1_face_frames < min_req or c2_face_frames < min_req:
                return None, None, "crop@track", None, None, "crop@track_cam2", False, False

        def _median_face(samples: List[Tuple[float, List[FaceBox]]]) -> Optional[FaceBox]:
            all_f = [f for _, fl in samples for f in fl]
            if not all_f:
                return None
            mx = float(np.median([f.cx for f in all_f]))
            my = float(np.median([f.cy for f in all_f]))
            return min(all_f, key=lambda f: (f.cx - mx) ** 2 + (f.cy - my) ** 2)

        def _pane_crop_size(max_cb: Optional[CropBox], face_ref: Optional[FaceBox]) -> Tuple[int, int]:
            if max_cb is None:
                return base_cw, base_ch
            if face_ref is not None:
                vp_norm = (
                    max_cb.x / float(max(1, source_w)),
                    max_cb.y / float(max(1, source_h)),
                    (max_cb.x + max_cb.width) / float(max(1, source_w)),
                    (max_cb.y + max_cb.height) / float(max(1, source_h)),
                )
                _, _, cw, ch = compute_cinematic_portrait_crop(
                    face_ref,
                    vp_norm,
                    source_w,
                    source_h,
                    target_w=pane_w,
                    target_h=pane_h,
                )
                return cw, ch
            ar = float(pane_w) / float(max(1, pane_h))
            bw = max(64, max_cb.width - (max_cb.width % 2))
            bh = max(64, max_cb.height - (max_cb.height % 2))
            if (bw / float(bh)) >= ar:
                ch = bh
                cw = max(64, int(round(ch * ar)))
            else:
                cw = bw
                ch = max(64, int(round(cw / ar)))
            cw = min(bw, cw - (cw % 2))
            ch = min(bh, ch - (ch % 2))
            return max(2, cw), max(2, ch)

        bound_cam1 = decision.camera_crop
        bound_cam2 = decision.camera_2_crop
        med_f1 = _median_face(cam1_samples)
        med_f2 = _median_face(cam2_samples)

        def _envelope_face(samples: List[Tuple[float, List[FaceBox]]]) -> Optional[Tuple[float, float, float, float]]:
            all_f = [f for _, fl in samples for f in fl]
            if not all_f:
                return None
            return (
                min(float(f.x1) for f in all_f),
                min(float(f.y1) for f in all_f),
                max(float(f.x2) for f in all_f),
                max(float(f.y2) for f in all_f),
            )

        if (
            preset.camera_crop is None
            and preset.camera_2_crop is None
            and med_f1 is not None
            and med_f2 is not None
            and (
                bound_cam1 is None
                or bound_cam2 is None
                or _crop_intersection_ratio(bound_cam1, bound_cam2) > 0.05
            )
        ):
            bound_cam1, bound_cam2, _, _ = compute_dual_cam_viewports(
                seg_frames_rgb or (),
                med_f1,
                med_f2,
                source_w,
                source_h,
                pane_w=pane_w,
                pane_h=pane_h,
                face1_envelope=_envelope_face(cam1_samples),
                face2_envelope=_envelope_face(cam2_samples),
            )

        if bound_cam1 is not None and bound_cam2 is not None and not has_explicit_static_cams:
            if _crop_intersection_ratio(bound_cam1, bound_cam2) > 0.15:
                return None, None, "crop@track", None, None, "crop@track_cam2", False, False

        cw1, ch1 = _pane_crop_size(bound_cam1, med_f1)
        cw2, ch2 = _pane_crop_size(bound_cam2, med_f2)

        sub_safe_cam2 = 0.0
        if (
            not is_2plus1
            and has_manual_margin_v
            and preset.subtitle_preset.alignment in (1, 2, 3)
            and int(preset.subtitle_preset.margin_v) < 700
        ):
            sub_safe_cam2 = min(0.45, max(0.0, float(preset.subtitle_preset.margin_v) / 960.0))

        safe_clip_id = _sanitize_clip_id(clip_id)
        f1_name = f"crop@track_{seg_prefix}_{idx_label}_cam1"
        f2_name = f"crop@track_{seg_prefix}_{idx_label}_cam2"

        def _run_cam(
            samples: List[Tuple[float, List[FaceBox]]],
            cw: int,
            ch: int,
            max_cb: Optional[CropBox],
            sub_safe: float,
            f_target: str,
            suffix: str,
        ) -> Tuple[Optional[str], Optional[Tuple[int, int, int, int]], bool]:
            if not any(fl for _, fl in samples):
                if max_cb is not None:
                    return None, (max_cb.x, max_cb.y, max_cb.width, max_cb.height), False
                return None, None, False
            kfs = build_crop_track(
                sampled_faces=samples,
                scene_cuts=[],
                source_width=source_w,
                source_height=source_h,
                crop_width=cw,
                crop_height=ch,
                tracking_mode=eff_tmode,
                vad_intervals=sub_vad,
                reference_embeddings=refs or None,
                webcam_boxes=seg_wboxes,
                max_crop_box=max_cb,
                no_face_behavior=preset.no_face_behavior.value,
                irl_focus_mode=preset.irl_focus_mode.value,
                camera_stability=cam_stab_val,
                subtitle_safe_bottom_ratio=sub_safe,
                adaptive_zoom=False,
                audio_energy_curve=audio_energy_curve,
                even_step=False,
            )
            if not kfs:
                return None, None, False
            init_c = (kfs[0].x, kfs[0].y, kfs[0].width, kfs[0].height)
            has_mot = len({(kf.x, kf.y, kf.width, kf.height) for kf in kfs}) > 1
            cmd_n: Optional[str] = None
            if has_mot:
                cmd_p = work_dir / f"{safe_clip_id}_{seg_prefix}_{idx_label}_{suffix}.cmd"
                written = write_sendcmd_script(
                    kfs,
                    cmd_p,
                    filter_target=f_target,
                    source_width=source_w,
                    source_height=source_h,
                    even_step=False,
                )
                if written:
                    cmd_n = written.name
                    if created_files is not None:
                        created_files.append(written)
            return cmd_n, init_c, bool(cmd_n)

        cmd1, init1, trk1 = _run_cam(
            cam1_samples, cw1, ch1, bound_cam1, 0.0, f1_name, "cam1"
        )
        cmd2, init2, trk2 = _run_cam(
            cam2_samples, cw2, ch2, bound_cam2, sub_safe_cam2, f2_name, "cam2"
        )
        if not has_explicit_static_cams and (init1 is None or init2 is None):
            return None, None, "crop@track", None, None, "crop@track_cam2", False, False
        if init1 is not None and init2 is not None and not has_explicit_static_cams:
            c1_box = CropBox(x=init1[0], y=init1[1], width=init1[2], height=init1[3])
            c2_box = CropBox(x=init2[0], y=init2[1], width=init2[2], height=init2[3])
            if _crop_intersection_ratio(c1_box, c2_box) > 0.05:
                return None, None, "crop@track", None, None, "crop@track_cam2", False, False

        return cmd1, init1, f1_name, cmd2, init2, f2_name, (trk1 or trk2), True

    @staticmethod
    def _build_intervals_for_vis(
        vis: Optional[VisionAnalysis],
        seg_duration: float,
        offset_base: float,
        source_w: int,
        source_h: int,
        preset: CreatorPreset,
        work_dir: Path,
        clip_id: str,
        seg_prefix: str,
        vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        source_index: int = 0,
        created_files: Optional[List[Path]] = None,
        words: Optional[Sequence[TranscriptionWord]] = None,
        has_manual_margin_v: bool = False,
        src_abs: Optional[Path] = None,
        clip_start_abs: float = 0.0,
    ) -> List[SceneRenderSegment]:
        """Partition a vision-analyzed span into merged scene segments with resolved crops."""
        if vis is None or not vis.sampled_faces:
            if preset.layout_mode == LayoutMode.AUTO_ADAPTIVE:
                fallback_mode = LayoutMode.SPLIT_SCREEN_PRESET
            elif preset.layout_mode == LayoutMode.IRL_ADAPTIVE:
                if (
                    preset.irl_focus_mode == IrlFocusMode.ENVIRONMENT_WIDE
                    or (
                        preset.no_face_behavior == NoFaceBehavior.LETTERBOX_BLUR
                        and preset.irl_focus_mode != IrlFocusMode.OBJECT_MOTION
                    )
                ):
                    fallback_mode = LayoutMode.IRL_LETTERBOX_BLUR
                else:
                    fallback_mode = LayoutMode.FACE_TRACKING_9_16
            else:
                fallback_mode = preset.layout_mode
            return [
                SceneRenderSegment(
                    start_rel=round(offset_base, 3),
                    end_rel=round(offset_base + seg_duration, 3),
                    decision=SceneCropDecision(
                        layout_mode=fallback_mode,
                        camera_crop=(
                            None
                            if preset.layout_mode == LayoutMode.IRL_ADAPTIVE
                            and fallback_mode == LayoutMode.IRL_LETTERBOX_BLUR
                            else preset.camera_crop
                        ),
                        camera_2_crop=preset.camera_2_crop,
                        gameplay_crop=(
                            None
                            if preset.layout_mode in (LayoutMode.IRL_ADAPTIVE, LayoutMode.IRL_LETTERBOX_BLUR)
                            else preset.gameplay_crop
                        ),
                        pip_position=preset.pip_position,
                    ),
                    source_index=source_index,
                    source_start_rel=0.0,
                    source_end_rel=round(seg_duration, 3),
                    face_tracked=False,
                )
            ]

        raw_cuts = set(float(c) for c in vis.scene_cuts if 0.25 < float(c) < (seg_duration - 0.25))
        if preset.auto_relocate_webcam or preset.scene_adaptive_layout:
            for jcut in _detect_face_relocation_cuts(vis.sampled_faces):
                if 0.25 < jcut < (seg_duration - 0.25):
                    if not any(abs(jcut - ec) < 0.6 for ec in raw_cuts):
                        raw_cuts.add(jcut)
        if preset.scene_adaptive_layout and preset.layout_mode in (
            LayoutMode.AUTO_ADAPTIVE,
            LayoutMode.IRL_ADAPTIVE,
            LayoutMode.DUAL_CAM_SPLIT,
            LayoutMode.SPLIT_SCREEN_PRESET,
        ):
            for ccut in _detect_composition_cuts(vis.sampled_faces, min_confirm_s=0.45):
                if 0.25 < ccut < (seg_duration - 0.25):
                    if not any(abs(ccut - ec) < 0.45 for ec in raw_cuts):
                        raw_cuts.add(ccut)
        if (
            preset.layout_mode == LayoutMode.IRL_ADAPTIVE
            and preset.no_face_behavior == NoFaceBehavior.LETTERBOX_BLUR
            and preset.irl_focus_mode not in (IrlFocusMode.ENVIRONMENT_WIDE, IrlFocusMode.OBJECT_MOTION)
        ):
            for fcut in _detect_face_presence_cuts(vis.sampled_faces):
                if 0.25 < fcut < (seg_duration - 0.25):
                    if not any(abs(fcut - ec) < 0.6 for ec in raw_cuts):
                        raw_cuts.add(fcut)

        boundaries = [0.0] + sorted(raw_cuts) + [seg_duration]
        intervals: List[Tuple[float, float]] = [
            (boundaries[i], boundaries[i + 1])
            for i in range(len(boundaries) - 1)
            if (boundaries[i + 1] - boundaries[i]) > 0.05
        ]
        if not intervals:
            intervals = [(0.0, seg_duration)]

        def _interval_dom_comp(iv_s: float, iv_e: float) -> str:
            counts: Dict[str, int] = {}
            for ts_v, fs in vis.sampled_faces:
                if (iv_s - 1e-4) <= float(ts_v) <= (iv_e + 1e-4):
                    st = _classify_frame_composition(fs)
                    counts[st] = counts.get(st, 0) + 1
            if not counts:
                return "none"
            return max(counts, key=lambda k: counts[k])

        # Merge micro-blips (< 0.65s) or same-composition short segments (< 1.5s),
        # but NEVER merge a >= 0.65s single-person shot into a 2-person shot.
        merged_bounds: List[Tuple[float, float]] = []
        merged_comps: List[str] = []
        for s, e in intervals:
            comp = _interval_dom_comp(s, e)
            dur_iv = e - s
            if merged_bounds and (
                dur_iv < 0.65 or (dur_iv < 1.5 and merged_comps[-1] == comp)
            ):
                ps, _ = merged_bounds[-1]
                merged_bounds[-1] = (ps, e)
            else:
                merged_bounds.append((s, e))
                merged_comps.append(comp)
        if len(merged_bounds) >= 2:
            first_dur = merged_bounds[0][1] - merged_bounds[0][0]
            if first_dur < 0.65 or (first_dur < 1.5 and merged_comps[0] == merged_comps[1]):
                _, s2 = merged_bounds[1]
                merged_bounds[0:2] = [(merged_bounds[0][0], s2)]

        raw_tmode = preset.effective_tracking_mode()
        if (
            getattr(preset, "multi_cam_behavior", MultiCamBehavior.HARD_CUT_SPEAKER) == MultiCamBehavior.LOCK_PRIMARY
            and raw_tmode == TrackingMode.FOLLOW_SPEAKER
        ):
            raw_tmode = TrackingMode.LOCK_PRIMARY
        eff_tmode = raw_tmode.value
        cam_stab_val = getattr(preset, "camera_stability", CameraStability.SMOOTH).value
        refs: List[List[float]] = preset.get_reference_embeddings()
        if not refs and vis.primary_embedding:
            refs = [vis.primary_embedding]

        # Scale 1920x1080-referenced preset crops into actual source_w x source_h space
        # before resolve_scene_crops so scene decisions & bounds match real frame geometry.
        if (source_w, source_h) == (1920, 1080):
            scene_preset = preset
        else:
            scene_preset = preset.model_copy(deep=True)
            scene_preset.camera_crop = _scale_optional_crop_box(scene_preset.camera_crop, source_w, source_h)
            scene_preset.camera_2_crop = _scale_optional_crop_box(scene_preset.camera_2_crop, source_w, source_h)
            scene_preset.gameplay_crop = _scale_optional_crop_box(scene_preset.gameplay_crop, source_w, source_h)
            for z in scene_preset.camera_zones:
                z.camera_crop = _scale_optional_crop_box(z.camera_crop, source_w, source_h)
                z.camera_2_crop = _scale_optional_crop_box(z.camera_2_crop, source_w, source_h)
                z.gameplay_crop = _scale_optional_crop_box(z.gameplay_crop, source_w, source_h)

        segments: List[SceneRenderSegment] = []
        last_idx = len(merged_bounds) - 1
        for idx, (s, e) in enumerate(merged_bounds):
            is_last_seg = idx == last_idx

            def _in_seg_strict(t: float) -> bool:
                if is_last_seg:
                    return (s - 1e-4) <= t <= (e + 1e-4)
                return (s - 1e-4) <= t < (e - 1e-4)

            sub_samples = [
                (max(0.0, round(t - s, 3)), fs)
                for t, fs in vis.sampled_faces
                if _in_seg_strict(t)
            ]
            if not sub_samples:
                sub_samples = [
                    (max(0.0, round(t - s, 3)), fs)
                    for t, fs in vis.sampled_faces
                    if (s - 0.08) <= t <= (e + 0.08)
                ]
            if not sub_samples:
                sub_samples = [(0.0, [])]

            raw_motion = vis.sampled_motion_centers or []
            sub_motion = [
                (max(0.0, round(t - s, 3)), mc)
                for t, mc in raw_motion
                if _in_seg_strict(t)
            ]
            if not sub_motion and raw_motion:
                sub_motion = [
                    (max(0.0, round(t - s, 3)), mc)
                    for t, mc in raw_motion
                    if (s - 0.08) <= t <= (e + 0.08)
                ]
            seg_faces_only = [fs for _, fs in sub_samples]
            seg_wboxes = [
                wb
                for wb in (vis.webcam_boxes or [])
                if isinstance(wb, WebcamOverlayBox)
                and any(wb.contains_point(f.cx, f.cy, margin=0.05) for fs in seg_faces_only for f in fs)
            ]

            seg_len_outer = max(0.0, float(e) - float(s))
            outer_words = _slice_relative_words(words, s, e) if words else []
            outer_vad: Optional[List[Tuple[float, float]]] = None
            if vad_intervals is not None:
                outer_vad = []
                for vs, ve in vad_intervals:
                    rs = max(0.0, float(vs) - float(s))
                    re = min(seg_len_outer, float(ve) - float(s))
                    if re > rs:
                        outer_vad.append((round(rs, 3), round(re, 3)))

            raw_audio_curve = getattr(vis, "audio_energy_curve", None) or []
            outer_audio: Optional[List[Tuple[float, float]]] = None
            if raw_audio_curve:
                outer_audio = [
                    (max(0.0, round(float(at) - float(s), 3)), float(av))
                    for at, av in raw_audio_curve
                    if (float(s) - 0.1) <= float(at) <= (float(e) + 0.1)
                ] or None

            raw_frames_rgb = getattr(vis, "sampled_frames_rgb", None) or []
            seg_frames_rgb: List[np.ndarray] = [
                fr
                for t_r, fr in raw_frames_rgb
                if (s - 0.15) <= float(t_r) <= (e + 0.15)
            ]
            if not seg_frames_rgb and src_abs is not None and src_abs.is_file():
                try:
                    abs_win_s = max(0.0, float(clip_start_abs) + float(s))
                    abs_win_e = max(abs_win_s + 0.2, float(clip_start_abs) + float(e))
                    lazy_fps = min(1.5, 5.0 / max(1.0, abs_win_e - abs_win_s))
                    for _, fr_av in iter_sampled_video_frames(
                        src_abs, start_time=abs_win_s, end_time=abs_win_e, sample_fps=lazy_fps
                    ):
                        arr_rgb = fr_av.reformat(width=320, height=180, format="rgb24").to_ndarray()
                        seg_frames_rgb.append(arr_rgb)
                        if len(seg_frames_rgb) >= 5:
                            break
                except Exception:
                    pass

            raw_active_boxes = getattr(vis, "sampled_active_boxes", None) or []
            seg_active_list = [
                ab
                for t_a, ab in raw_active_boxes
                if (s - 0.15) <= float(t_a) <= (e + 0.15)
            ]
            seg_active_box: Optional[Tuple[float, float, float, float]] = None
            if seg_active_list:
                seg_active_box = (
                    float(np.median([b[0] for b in seg_active_list])),
                    float(np.median([b[1] for b in seg_active_list])),
                    float(np.median([b[2] for b in seg_active_list])),
                    float(np.median([b[3] for b in seg_active_list])),
                )

            hybrid_spans = plan_hybrid_multicam_segments(
                sampled_faces=sub_samples,
                seg_duration=seg_len_outer,
                webcam_boxes=seg_wboxes,
                source_width=source_w,
                source_height=source_h,
                preset=scene_preset,
                words=outer_words or None,
                vad_intervals=outer_vad,
                frames_rgb=seg_frames_rgb or None,
            )
            if hybrid_spans:
                span_items: List[Tuple[float, float, SceneCropDecision]] = hybrid_spans
            else:
                single_dec = resolve_scene_crops(
                    faces_per_frame=seg_faces_only,
                    webcam_boxes=seg_wboxes,
                    source_width=source_w,
                    source_height=source_h,
                    preset=scene_preset,
                    reference_embeddings=refs or None,
                    frames_rgb=seg_frames_rgb or None,
                    active_content_box=seg_active_box,
                )
                span_items = [(0.0, seg_len_outer, single_dec)]

            for sub_j, (hs, he, decision) in enumerate(span_items):
                abs_s = float(s) + float(hs)
                abs_e = float(s) + float(he)
                if (abs_e - abs_s) <= 0.02:
                    continue
                is_last_sub = (sub_j == len(span_items) - 1)
                if len(span_items) == 1:
                    span_samples = sub_samples
                    span_motion = sub_motion
                    span_vad = outer_vad
                    span_words = outer_words
                    span_audio = outer_audio
                else:
                    span_samples = [
                        (max(0.0, round(t - hs, 3)), fs)
                        for t, fs in sub_samples
                        if ((hs - 1e-4) <= t <= (he + 1e-4) if is_last_sub else (hs - 1e-4) <= t < (he - 1e-4))
                    ]
                    if not span_samples:
                        span_samples = [
                            (max(0.0, round(t - hs, 3)), fs)
                            for t, fs in sub_samples
                            if (hs - 0.10) <= t <= (he + 0.10)
                        ] or [(0.0, [])]
                    span_motion = [
                        (max(0.0, round(t - hs, 3)), mc)
                        for t, mc in sub_motion
                        if (hs - 0.08) <= t <= (he + 0.08)
                    ]
                    span_vad = None
                    if outer_vad is not None:
                        span_dur = max(0.0, float(he) - float(hs))
                        span_vad = [
                            (round(max(0.0, vs - hs), 3), round(min(span_dur, ve - hs), 3))
                            for vs, ve in outer_vad
                            if ve > hs and vs < he
                        ] or None
                    span_words = _slice_relative_words(outer_words, hs, he)
                    span_audio = (
                        [
                            (max(0.0, round(at - hs, 3)), av)
                            for at, av in outer_audio
                            if (hs - 0.1) <= at <= (he + 0.1)
                        ]
                        if outer_audio
                        else None
                    )

                idx_label = f"{idx}" if len(span_items) == 1 else f"{idx}_{sub_j}"
                track_cmd_name: Optional[str] = None
                init_crop: Optional[Tuple[int, int, int, int]] = None
                track_cmd_cam2_name: Optional[str] = None
                init_crop_2: Optional[Tuple[int, int, int, int]] = None
                target_filter_name = f"crop@track_{seg_prefix}_{idx_label}"
                target_filter_cam2 = f"crop@track_{seg_prefix}_{idx_label}_cam2"
                seg_face_tracked = False
                has_sub_faces = any(fs for _, fs in span_samples)

                if (
                    decision.layout_mode == LayoutMode.DUAL_CAM_SPLIT
                    and preset.effective_tracking_mode() != TrackingMode.STATIC
                    and has_sub_faces
                ):
                    (
                        track_cmd_name,
                        init_crop,
                        target_filter_name,
                        track_cmd_cam2_name,
                        init_crop_2,
                        target_filter_cam2,
                        seg_face_tracked,
                        dual_valid,
                    ) = VideoRenderEngine._plan_dual_cam_tracking(
                        sub_samples=span_samples,
                        decision=decision,
                        source_w=source_w,
                        source_h=source_h,
                        preset=preset,
                        eff_tmode=eff_tmode,
                        cam_stab_val=cam_stab_val,
                        refs=refs or None,
                        seg_wboxes=seg_wboxes,
                        sub_vad=span_vad,
                        work_dir=work_dir,
                        clip_id=clip_id,
                        seg_prefix=seg_prefix,
                        idx_label=idx_label,
                        has_manual_margin_v=has_manual_margin_v,
                        audio_energy_curve=span_audio,
                        created_files=created_files,
                        seg_frames_rgb=seg_frames_rgb or None,
                    )
                    if not dual_valid:
                        decision.layout_mode = LayoutMode.FACE_TRACKING_9_16
                        decision.camera_crop = (
                            viewport_to_crop_box(seg_active_box, source_w, source_h)
                            if (
                                seg_active_box is not None
                                and ((seg_active_box[2] - seg_active_box[0]) < 0.88 or (seg_active_box[3] - seg_active_box[1]) < 0.88)
                            )
                            else None
                        )
                        decision.camera_2_crop = None
                        decision.gameplay_crop = None
                        decision.cam1_track_ids = ()
                        decision.cam2_track_ids = ()
                        track_cmd_name = None
                        init_crop = None
                        track_cmd_cam2_name = None
                        init_crop_2 = None
                        target_filter_name = f"crop@track_{seg_prefix}_{idx_label}"
                        target_filter_cam2 = f"crop@track_{seg_prefix}_{idx_label}_cam2"

                if decision.layout_mode != LayoutMode.DUAL_CAM_SPLIT:
                    use_dynamic = (
                        preset.effective_tracking_mode() != TrackingMode.STATIC
                        and (
                            decision.layout_mode == LayoutMode.FACE_TRACKING_9_16
                            or (
                                decision.layout_mode in (LayoutMode.SPLIT_SCREEN_PRESET, LayoutMode.PIP_OVERLAY)
                                and preset.should_use_face_tracking()
                            )
                        )
                    )
                    motion_enabled = (
                        decision.layout_mode == LayoutMode.FACE_TRACKING_9_16
                        and (
                            preset.no_face_behavior == NoFaceBehavior.MOTION_SALIENCY
                            or preset.irl_focus_mode == IrlFocusMode.OBJECT_MOTION
                        )
                        and bool(vis.sampled_motion_centers)
                    )
                    if use_dynamic and (has_sub_faces or motion_enabled):
                        max_box: Optional[CropBox] = decision.camera_crop
                        if (
                            decision.layout_mode == LayoutMode.FACE_TRACKING_9_16
                            and max_box is None
                            and seg_active_box is not None
                            and ((seg_active_box[2] - seg_active_box[0]) < 0.88 or (seg_active_box[3] - seg_active_box[1]) < 0.88)
                        ):
                            max_box = viewport_to_crop_box(seg_active_box, source_w, source_h)

                        if decision.layout_mode == LayoutMode.FACE_TRACKING_9_16:
                            if max_box is not None:
                                _, _, cw, ch = _default_aspect_crop(max_box.width, max_box.height, 1080, 1920)
                            else:
                                _, _, cw, ch = _default_aspect_crop(source_w, source_h, 1080, 1920)
                        else:
                            cw = max(240, int(round(source_w * 0.30)))
                            ch = max(160, int(round(cw * 2.0 / 3.0)))
                            _, _, cw, ch = _clamp_even_crop((0, 0, cw, ch), source_w, source_h)
                        track_samples = span_samples
                        if decision.focus_track_ids:
                            focus_set = set(decision.focus_track_ids)
                            filtered = [
                                (t_s, [f for f in fs if f.track_id in focus_set] or fs)
                                for t_s, fs in span_samples
                            ]
                            if any(fs for _, fs in filtered):
                                track_samples = filtered
                        sub_kfs = build_crop_track(
                            sampled_faces=track_samples,
                            scene_cuts=[],
                            source_width=source_w,
                            source_height=source_h,
                            crop_width=cw,
                            crop_height=ch,
                            tracking_mode=eff_tmode,
                            vad_intervals=span_vad,
                            reference_embeddings=refs or None,
                            webcam_boxes=seg_wboxes,
                            max_crop_box=max_box,
                            no_face_behavior=preset.no_face_behavior.value,
                            irl_focus_mode=preset.irl_focus_mode.value,
                            sampled_motion_centers=span_motion or None,
                            camera_stability=cam_stab_val,
                            subtitle_safe_bottom_ratio=_compute_subtitle_safe_bottom_ratio(preset, decision.layout_mode),
                            adaptive_zoom=(decision.layout_mode == LayoutMode.FACE_TRACKING_9_16),
                            audio_energy_curve=span_audio,
                            words=span_words or None,
                            even_step=False,
                        )
                        if sub_kfs:
                            init_crop = (sub_kfs[0].x, sub_kfs[0].y, sub_kfs[0].width, sub_kfs[0].height)
                            has_motion = len({(kf.x, kf.y, kf.width, kf.height) for kf in sub_kfs}) > 1
                            if has_motion:
                                safe_clip_id = _sanitize_clip_id(clip_id)
                                cmd_path = work_dir / f"{safe_clip_id}_{seg_prefix}_{idx_label}.cmd"
                                written = write_sendcmd_script(
                                    sub_kfs,
                                    cmd_path,
                                    filter_target=target_filter_name,
                                    source_width=source_w,
                                    source_height=source_h,
                                    even_step=False,
                                )
                                if written:
                                    track_cmd_name = written.name
                                    if created_files is not None:
                                        created_files.append(written)
                            seg_face_tracked = bool(track_cmd_name) or (
                                decision.camera_crop is None
                                and decision.layout_mode == LayoutMode.FACE_TRACKING_9_16
                                and has_sub_faces
                            )

                seg = SceneRenderSegment(
                    start_rel=round(offset_base + abs_s, 3),
                    end_rel=round(offset_base + abs_e, 3),
                    decision=decision,
                    track_cmd_filename=track_cmd_name,
                    initial_crop_override=init_crop,
                    track_filter_name=target_filter_name,
                    crops_in_source_space=True,
                    source_index=source_index,
                    source_start_rel=round(abs_s, 3),
                    source_end_rel=round(abs_e, 3),
                    face_tracked=seg_face_tracked,
                    track_cmd_cam2_filename=track_cmd_cam2_name,
                    initial_crop_2_override=init_crop_2,
                    track_filter_cam2=target_filter_cam2,
                )

                # Merge adjacent segments sharing identical layout & ~24px crops
                if segments:
                    prev = segments[-1]
                    same_layout = prev.decision.layout_mode == seg.decision.layout_mode
                    both_static = (
                        (prev.track_cmd_filename is None)
                        and (seg.track_cmd_filename is None)
                        and (prev.track_cmd_cam2_filename is None)
                        and (seg.track_cmd_cam2_filename is None)
                    )
                    small_delta = (
                        _crop_delta_px(prev.decision.camera_crop, seg.decision.camera_crop) <= 24
                        and _crop_delta_px(prev.decision.camera_2_crop, seg.decision.camera_2_crop) <= 24
                        and _crop_delta_px(prev.decision.gameplay_crop, seg.decision.gameplay_crop) <= 24
                        and _init_crop_delta_px(prev.initial_crop_override, seg.initial_crop_override) <= 24
                        and _init_crop_delta_px(prev.initial_crop_2_override, seg.initial_crop_2_override) <= 24
                    )
                    if same_layout and both_static and small_delta and prev.decision.pip_position == seg.decision.pip_position:
                        prev.end_rel = seg.end_rel
                        prev.source_end_rel = seg.source_end_rel
                        prev.face_tracked = prev.face_tracked or seg.face_tracked
                        prev.decision.webcam_relocated = prev.decision.webcam_relocated or seg.decision.webcam_relocated
                        prev.decision.primary_lock_ratio = max(
                            prev.decision.primary_lock_ratio, seg.decision.primary_lock_ratio
                        )
                        continue

                segments.append(seg)

        return segments

    def _plan_clip_scenes(
        self,
        preset: CreatorPreset,
        source_w: int,
        source_h: int,
        duration: float,
        use_cold_open: bool,
        cold_open_dur: float,
        co_vis: Optional[VisionAnalysis],
        main_vis: Optional[VisionAnalysis],
        work_dir: Path,
        clip_id: str,
        vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        co_vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        created_files: Optional[List[Path]] = None,
        words: Optional[Sequence[TranscriptionWord]] = None,
        co_words: Optional[Sequence[TranscriptionWord]] = None,
        has_manual_margin_v: bool = False,
        src_abs: Optional[Path] = None,
        co_start_abs: float = 0.0,
        clip_start_abs: float = 0.0,
    ) -> List[SceneRenderSegment]:
        """Build scene timeline segments for cold open + main clip."""
        all_segs: List[SceneRenderSegment] = []
        has_co = bool(use_cold_open and cold_open_dur > 0.0)
        if has_co:
            co_segs = self._build_intervals_for_vis(
                vis=co_vis,
                seg_duration=cold_open_dur,
                offset_base=0.0,
                source_w=source_w,
                source_h=source_h,
                preset=preset,
                work_dir=work_dir,
                clip_id=clip_id,
                seg_prefix="co",
                vad_intervals=co_vad_intervals,
                source_index=0,
                created_files=created_files,
                words=co_words,
                has_manual_margin_v=has_manual_margin_v,
                src_abs=src_abs,
                clip_start_abs=co_start_abs,
            )
            if co_segs:
                co_segs[0].source_start_rel = 0.0
                for i in range(1, len(co_segs)):
                    co_segs[i].source_start_rel = co_segs[i - 1].source_end_rel
                co_segs[-1].source_end_rel = round(cold_open_dur, 3)
            all_segs.extend(co_segs)
        main_segs = self._build_intervals_for_vis(
            vis=main_vis,
            seg_duration=duration,
            offset_base=cold_open_dur if has_co else 0.0,
            source_w=source_w,
            source_h=source_h,
            preset=preset,
            work_dir=work_dir,
            clip_id=clip_id,
            seg_prefix="sc",
            vad_intervals=vad_intervals,
            source_index=(1 if has_co else 0),
            created_files=created_files,
            words=words,
            has_manual_margin_v=has_manual_margin_v,
            src_abs=src_abs,
            clip_start_abs=clip_start_abs,
        )
        if main_segs:
            main_segs[0].source_start_rel = 0.0
            for i in range(1, len(main_segs)):
                main_segs[i].source_start_rel = main_segs[i - 1].source_end_rel
            main_segs[-1].source_end_rel = round(duration, 3)
        all_segs.extend(main_segs)
        # Ensure contiguous boundaries starting at 0.0
        if all_segs:
            all_segs[0].start_rel = 0.0
            for i in range(1, len(all_segs)):
                all_segs[i].start_rel = all_segs[i - 1].end_rel
            all_segs[-1].end_rel = round((cold_open_dur if has_co else 0.0) + duration, 3)
        return all_segs

    @staticmethod
    def _decision_to_preset(base_preset: CreatorPreset, decision: SceneCropDecision) -> CreatorPreset:
        cfg = base_preset.model_copy(deep=False)
        cfg.layout_mode = decision.layout_mode
        cfg.camera_crop = decision.camera_crop
        cfg.camera_2_crop = decision.camera_2_crop
        cfg.gameplay_crop = decision.gameplay_crop
        cfg.pip_position = decision.pip_position
        return cfg

    @staticmethod
    def _ensure_non_overlapping_gameplay_crop(
        cfg: CreatorPreset,
        auto_relocate: bool,
        webcam_boxes: Optional[Sequence[WebcamOverlayBox]] = None,
        source_w: int = 1920,
        source_h: int = 1080,
        crops_in_source_space: bool = False,
    ) -> bool:
        """Populate cfg.gameplay_crop avoiding webcam overlap; return whether crops are in source space."""
        if not crops_in_source_space and (source_w, source_h) != (1920, 1080):
            cfg.camera_crop = _scale_optional_crop_box(cfg.camera_crop, source_w, source_h)
            cfg.camera_2_crop = _scale_optional_crop_box(cfg.camera_2_crop, source_w, source_h)
            cfg.gameplay_crop = _scale_optional_crop_box(cfg.gameplay_crop, source_w, source_h)
            crops_in_source_space = True

        if cfg.layout_mode != LayoutMode.SPLIT_SCREEN_PRESET or cfg.gameplay_crop is not None:
            return crops_in_source_space
        cams: List[CropBox] = [
            wb.to_crop_box(source_w, source_h)
            for wb in (webcam_boxes or [])
            if isinstance(wb, WebcamOverlayBox)
        ]
        if cfg.camera_crop is not None and auto_relocate:
            cams.append(cfg.camera_crop)
        if cams:
            cfg.gameplay_crop = _relocate_gameplay_away_from_cams(cams, None, source_w, source_h)
            return True
        return crops_in_source_space

    @staticmethod
    def _resolve_adaptive_fallback_layout(cfg: CreatorPreset) -> None:
        """Resolve adaptive layout placeholders into concrete renderable layouts."""
        if cfg.layout_mode == LayoutMode.AUTO_ADAPTIVE:
            cfg.layout_mode = (
                LayoutMode.SPLIT_SCREEN_PRESET
                if cfg.camera_crop is not None
                else LayoutMode.FACE_TRACKING_9_16
            )
        elif cfg.layout_mode == LayoutMode.IRL_ADAPTIVE:
            if (
                cfg.irl_focus_mode == IrlFocusMode.ENVIRONMENT_WIDE
                or (
                    cfg.no_face_behavior == NoFaceBehavior.LETTERBOX_BLUR
                    and cfg.irl_focus_mode != IrlFocusMode.OBJECT_MOTION
                )
            ):
                cfg.layout_mode = LayoutMode.IRL_LETTERBOX_BLUR
            else:
                cfg.layout_mode = LayoutMode.FACE_TRACKING_9_16

    def build_multisegment_filtergraph(
        self,
        segments: Sequence[SceneRenderSegment],
        base_preset: CreatorPreset,
        source_w: int,
        source_h: int,
        has_audio: bool,
        src_v_pad: str = "[0:V]",
        src_a_pad: str = "[0:a]",
        webcam_boxes: Optional[Sequence[WebcamOverlayBox]] = None,
        source_pads: Optional[Dict[int, Tuple[str, str]]] = None,
        ffmpeg_bin: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Build single-pass filtergraph handling 1 or multiple adaptive scenes.

        Returns ``(filtergraph_fragment_ending_in_outv, audio_source_label)``.
        """
        if len(segments) <= 1:
            seg = segments[0] if segments else None
            eff_p = self._decision_to_preset(base_preset, seg.decision) if seg else base_preset.model_copy(deep=False)
            self._resolve_adaptive_fallback_layout(eff_p)
            in_src = self._ensure_non_overlapping_gameplay_crop(
                eff_p,
                base_preset.auto_relocate_webcam,
                webcam_boxes,
                source_w=source_w,
                source_h=source_h,
                crops_in_source_space=bool(seg and seg.crops_in_source_space),
            )
            fg = build_filtergraph(
                eff_p,
                source_w,
                source_h,
                track_cmd_filename=seg.track_cmd_filename if seg else None,
                initial_crop_override=seg.initial_crop_override if seg else None,
                track_filter_name=(seg.track_filter_name if seg and seg.track_cmd_filename else "crop@track"),
                crop_ref_width=float(source_w if in_src else 1920),
                crop_ref_height=float(source_h if in_src else 1080),
                track_cmd_cam2=seg.track_cmd_cam2_filename if seg else None,
                initial_crop_2_override=seg.initial_crop_2_override if seg else None,
                track_filter_cam2=(seg.track_filter_cam2 if seg and seg.track_cmd_cam2_filename else "crop@track_cam2"),
                ffmpeg_bin=ffmpeg_bin,
            )
            if src_v_pad not in ("[0:V]", "[0:v]"):
                fg = _retarget_filtergraph_io(fg, src_v_pad, "[outv]", "singlev")
            return fg, (src_a_pad if has_audio else "")

        k = len(segments)
        parts: List[str] = []

        def _build_seg_layout_fg(seg: SceneRenderSegment, in_pad: str, out_pad: str, split_pfx: str) -> str:
            seg_preset = self._decision_to_preset(base_preset, seg.decision)
            self._resolve_adaptive_fallback_layout(seg_preset)
            in_src = self._ensure_non_overlapping_gameplay_crop(
                seg_preset,
                base_preset.auto_relocate_webcam,
                webcam_boxes,
                source_w=source_w,
                source_h=source_h,
                crops_in_source_space=seg.crops_in_source_space,
            )
            raw_fg = build_filtergraph(
                seg_preset,
                source_w,
                source_h,
                track_cmd_filename=seg.track_cmd_filename,
                initial_crop_override=seg.initial_crop_override,
                track_filter_name=seg.track_filter_name,
                crop_ref_width=float(source_w if in_src else 1920),
                crop_ref_height=float(source_h if in_src else 1080),
                track_cmd_cam2=seg.track_cmd_cam2_filename,
                initial_crop_2_override=seg.initial_crop_2_override,
                track_filter_cam2=seg.track_filter_cam2,
                ffmpeg_bin=ffmpeg_bin,
            )
            return _retarget_filtergraph_io(raw_fg, in_pad, out_pad, split_pfx)

        if source_pads:
            by_source: Dict[int, List[int]] = {}
            for idx, seg in enumerate(segments):
                by_source.setdefault(int(seg.source_index), []).append(idx)

            audio_pads_by_seg: Dict[int, str] = {}
            for src_idx, idxs in by_source.items():
                v_in, a_in = source_pads.get(src_idx, (src_v_pad, src_a_pad))
                if len(idxs) == 1:
                    seg_idx = idxs[0]
                    seg = segments[seg_idx]
                    parts.append(_build_seg_layout_fg(seg, v_in, f"[segv_{seg_idx}]", f"segsp_{seg_idx}"))
                    if has_audio:
                        audio_pads_by_seg[seg_idx] = a_in
                else:
                    m = len(idxs)
                    sv_labels = [f"[sv_{seg_idx}]" for seg_idx in idxs]
                    parts.append(f"{v_in}split={m}{''.join(sv_labels)}")
                    if has_audio:
                        sa_labels = [f"[sa_{seg_idx}]" for seg_idx in idxs]
                        parts.append(f"{a_in}asplit={m}{''.join(sa_labels)}")
                    for local_j, seg_idx in enumerate(idxs):
                        seg = segments[seg_idx]
                        raw_s = seg.source_start_rel if seg.source_start_rel is not None else seg.start_rel
                        raw_e = seg.source_end_rel if seg.source_end_rel is not None else seg.end_rel
                        s_t = max(0.0, float(raw_s))
                        e_t = max(s_t + 0.05, float(raw_e))
                        trv = f"[trv_{seg_idx}]"
                        parts.append(f"{sv_labels[local_j]}trim=start={s_t:.3f}:end={e_t:.3f},setpts=PTS-STARTPTS{trv}")
                        parts.append(_build_seg_layout_fg(seg, trv, f"[segv_{seg_idx}]", f"segsp_{seg_idx}"))
                        if has_audio:
                            tra = f"[tra_{seg_idx}]"
                            parts.append(f"{sa_labels[local_j]}atrim=start={s_t:.3f}:end={e_t:.3f},asetpts=PTS-STARTPTS{tra}")
                            audio_pads_by_seg[seg_idx] = tra

            concat_inputs = [
                f"[segv_{i}]{audio_pads_by_seg[i]}" if has_audio else f"[segv_{i}]"
                for i in range(k)
            ]
        else:
            sv_labels = [f"[sv_{i}]" for i in range(k)]
            parts.append(f"{src_v_pad}split={k}{''.join(sv_labels)}")

            if has_audio:
                sa_labels = [f"[sa_{i}]" for i in range(k)]
                parts.append(f"{src_a_pad}asplit={k}{''.join(sa_labels)}")

            concat_inputs = []
            for idx, seg in enumerate(segments):
                s_t = max(0.0, float(seg.start_rel))
                e_t = max(s_t + 0.05, float(seg.end_rel))
                trv = f"[trv_{idx}]"
                segv = f"[segv_{idx}]"
                parts.append(f"{sv_labels[idx]}trim=start={s_t:.3f}:end={e_t:.3f},setpts=PTS-STARTPTS{trv}")
                parts.append(_build_seg_layout_fg(seg, trv, segv, f"segsp_{idx}"))

                if has_audio:
                    tra = f"[tra_{idx}]"
                    parts.append(f"{sa_labels[idx]}atrim=start={s_t:.3f}:end={e_t:.3f},asetpts=PTS-STARTPTS{tra}")
                    concat_inputs.append(f"{segv}{tra}")
                else:
                    concat_inputs.append(segv)

        if has_audio:
            parts.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=1[outv][cata_ms]")
            return ";".join(parts), "[cata_ms]"

        parts.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=0[outv]")
        return ";".join(parts), ""

    @staticmethod
    def _build_ffmpeg_cmd(
        ffmpeg_cmd: str,
        input_args: List[str],
        full_filtergraph: str,
        has_audio: bool,
        video_enc_args: List[str],
        output_file: Path,
    ) -> List[str]:
        cmd = [
            ffmpeg_cmd, "-hide_banner", "-nostdin", "-y",
            *input_args,
            "-filter_complex", full_filtergraph,
            "-map", "[vout]",
        ]
        if has_audio:
            cmd.extend(["-map", "[aout]"])
        eff_enc_args = list(video_enc_args)
        if "-profile:v" not in eff_enc_args:
            eff_enc_args.extend(["-profile:v", "high"])
        for i in range(0, len(BT709_COLOR_ARGS), 2):
            flag, val = BT709_COLOR_ARGS[i], BT709_COLOR_ARGS[i + 1]
            if flag not in eff_enc_args:
                eff_enc_args.extend([flag, val])
        cmd.extend(eff_enc_args)
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        cmd.extend(["-movflags", "+faststart", str(output_file)])
        return cmd

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _run_ffmpeg_subprocess(
        cmd: List[str],
        work_dir: Path,
        total_duration: float,
        clip_id: str,
        tmp_out: Path,
    ) -> subprocess.CompletedProcess[str]:
        timeout_s = max(300, int(total_duration * 8))
        try:
            return subprocess.run(
                cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=sanitized_subprocess_env(),
                creationflags=_SUBPROCESS_FLAGS,
            )
        except subprocess.TimeoutExpired as e:
            VideoRenderEngine._safe_unlink(tmp_out)
            raise RuntimeError(
                f"FFmpeg rendering timed out after {timeout_s} seconds for clip {clip_id}"
            ) from e

    @staticmethod
    def _run_ffmpeg_subprocess_tracked(
        cmd: List[str],
        work_dir: Path,
        total_duration: float,
        clip_id: str,
        tmp_out: Path,
        on_proc_created: Callable[[Optional[subprocess.Popen]], None],
    ) -> subprocess.CompletedProcess[str]:
        timeout_s = max(300, int(total_duration * 8))
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=sanitized_subprocess_env(),
            creationflags=_SUBPROCESS_FLAGS,
            start_new_session=(sys.platform != "win32"),
        )
        try:
            try:
                on_proc_created(proc)
            except Exception:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired as e:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.communicate(timeout=5.0)
                except Exception:
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                VideoRenderEngine._safe_unlink(tmp_out)
                raise RuntimeError(
                    f"FFmpeg rendering timed out after {timeout_s} seconds for clip {clip_id}"
                ) from e
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=proc.returncode if proc.returncode is not None else 0,
                stdout=stdout,
                stderr=stderr,
            )
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.communicate(timeout=5.0)
                except Exception:
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            try:
                on_proc_created(None)
            except Exception:
                pass

    def _exec_ffmpeg(
        self,
        cmd: List[str],
        work_dir: Path,
        total_duration: float,
        clip_id: str,
        tmp_out: Path,
    ) -> subprocess.CompletedProcess[str]:
        cb = getattr(self, "on_proc_created", None)
        if cb is None:
            return self._run_ffmpeg_subprocess(
                cmd=cmd,
                work_dir=work_dir,
                total_duration=total_duration,
                clip_id=clip_id,
                tmp_out=tmp_out,
            )
        return self._run_ffmpeg_subprocess_tracked(
            cmd=cmd,
            work_dir=work_dir,
            total_duration=total_duration,
            clip_id=clip_id,
            tmp_out=tmp_out,
            on_proc_created=cb,
        )

    def render_clip(
        self,
        source_video_path: Path,
        clip: ClipCandidate,
        words: list[TranscriptionWord],
        preset: CreatorPreset,
        output_path: Path,
        temp_dir: Optional[Path] = None,
        render_override: Optional[ClipRenderOverride] = None,
        vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        cleanup_temp: Optional[bool] = None,
        cancel_event: Optional[threading.Event] = None,
        audio_energy_curve: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> RenderResult:
        """Render a single 9:16 viral short with burned subtitles and EBU R128 loudness."""
        eff_cancel = cancel_event or getattr(self, "cancel_event", None)

        def _raise_if_cancelled() -> None:
            if eff_cancel is not None and eff_cancel.is_set():
                raise RenderCancelledError("Renderização cancelada pelo usuário.")

        _raise_if_cancelled()
        eff_preset = _apply_render_override(preset, render_override)
        src_abs = Path(source_video_path).resolve()
        out_abs = Path(output_path).resolve()
        if not src_abs.is_file():
            raise FileNotFoundError(f"Source video not found: {source_video_path}")

        work_dir = (temp_dir or out_abs.parent).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        safe_clip_id = _sanitize_clip_id(clip.clip_id)
        ass_path = (work_dir / f"{safe_clip_id}_subs.ass").resolve()
        if ass_path.parent != work_dir:
            raise ValueError(f"Unsafe clip_id path resolution: {clip.clip_id}")

        ffmpeg_bin, ffprobe_bin = discover_ffmpeg(self.ffmpeg_path)
        ffmpeg_cmd = ffmpeg_bin or "ffmpeg"

        # 1. Probe video dimensions, audio stream presence, and total duration
        source_w, source_h, has_audio, media_duration = _probe_media_stream_and_duration(
            src_abs, ffprobe_path=ffprobe_bin, ffmpeg_path=self.ffmpeg_path
        )

        # Determine valid Cold Open teaser duration if enabled on preset & within media bounds
        duration = clip.duration
        co_start = clip.cold_open_start
        co_end = clip.cold_open_end
        cold_open_dur = 0.0
        cand_co_dur = (
            float(co_end - co_start)
            if (co_start is not None and co_end is not None and co_end > co_start)
            else 0.0
        )
        max_cold_open_total = min(
            180.0,
            max(65.0, float(eff_preset.duration_target[1]) + cand_co_dur),
        )
        use_cold_open = (
            eff_preset.enable_cold_open
            and co_start is not None
            and co_end is not None
            and 0.0 <= co_start < co_end
            and 0.5 <= (co_end - co_start) <= 5.0
            and (duration + (co_end - co_start)) <= max_cold_open_total
            and (media_duration <= 0.0 or co_end <= media_duration)
        )
        if use_cold_open and co_end is not None and co_start is not None:
            cold_open_dur = float(co_end - co_start)

        out_abs.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_abs.with_name(f"{out_abs.stem}.part.mp4")
        temp_files: list[Path] = []
        should_cleanup = (temp_dir is None) if cleanup_temp is None else bool(cleanup_temp)

        try:
            _raise_if_cancelled()

            has_manual_margin_v = bool(
                render_override is not None and render_override.subtitle_margin_v is not None
            )

            # 2. Single-pass vision analysis: scene cuts, webcam box detection, identity Re-ID, high-res AV ASD
            track_cmd_filename: Optional[str] = None
            initial_crop_override: Optional[Tuple[int, int, int, int]] = None
            scene_cuts_count = 0
            co_vis: Optional[VisionAnalysis] = None
            main_vis: Optional[VisionAnalysis] = None
            cache_stats: Dict[str, bool] = {"vision_cache_hit": False}
            try:
                (
                    track_cmd_filename,
                    initial_crop_override,
                    scene_cuts_count,
                    co_vis,
                    main_vis,
                ) = self._compute_tracking_plan(
                    src_abs=src_abs,
                    clip=clip,
                    preset=eff_preset,
                    source_w=source_w,
                    source_h=source_h,
                    work_dir=work_dir,
                    use_cold_open=use_cold_open,
                    co_start=co_start,
                    co_end=co_end,
                    cold_open_dur=cold_open_dur,
                    vad_intervals=vad_intervals,
                    cancel_event=eff_cancel,
                    created_files=temp_files,
                    words=words,
                    audio_energy_curve=audio_energy_curve,
                    cache_stats=cache_stats,
                )
            except RenderCancelledError:
                raise
            except Exception as exc:
                logger.warning("Rastreamento facial falhou para %s (%s); usando crop estático.", clip.clip_id, exc)
                track_cmd_filename = None
                initial_crop_override = None

            _raise_if_cancelled()

            # 3. Plan per-scene layouts, Hybrid Multi-Cam Director & Dual-Cam dynamic tracking
            segments: List[SceneRenderSegment] = []
            has_samples = bool(main_vis and main_vis.sampled_faces) or bool(co_vis and co_vis.sampled_faces)
            use_scene_planner = has_samples and (
                eff_preset.auto_relocate_webcam
                or eff_preset.scene_adaptive_layout
                or eff_preset.layout_mode in (
                    LayoutMode.AUTO_ADAPTIVE,
                    LayoutMode.IRL_ADAPTIVE,
                    LayoutMode.IRL_LETTERBOX_BLUR,
                )
                or (eff_preset.layout_mode == LayoutMode.DUAL_CAM_SPLIT and eff_preset.should_use_face_tracking())
            )
            if use_scene_planner:
                co_vad_rel: Optional[List[Tuple[float, float]]] = None
                if use_cold_open and co_start is not None and co_end is not None and vad_intervals is not None:
                    clip_s = float(clip.start_time)
                    overlapped_co: List[Tuple[float, float]] = []
                    for vs, ve in vad_intervals:
                        s_abs = max(float(co_start), clip_s + float(vs))
                        e_abs = min(float(co_end), clip_s + float(ve))
                        if e_abs > s_abs:
                            overlapped_co.append(
                                (round(s_abs - float(co_start), 3), round(e_abs - float(co_start), 3))
                            )
                    co_vad_rel = overlapped_co or None
                main_rel_words = _slice_relative_words(words, clip.start_time, clip.end_time)
                co_rel_words = (
                    _slice_relative_words(words, co_start, co_end)
                    if (use_cold_open and co_start is not None and co_end is not None)
                    else None
                )
                segments = self._plan_clip_scenes(
                    preset=eff_preset,
                    source_w=source_w,
                    source_h=source_h,
                    duration=duration,
                    use_cold_open=use_cold_open,
                    cold_open_dur=cold_open_dur,
                    co_vis=co_vis,
                    main_vis=main_vis,
                    work_dir=work_dir,
                    clip_id=clip.clip_id,
                    vad_intervals=vad_intervals,
                    co_vad_intervals=co_vad_rel,
                    created_files=temp_files,
                    words=main_rel_words or None,
                    co_words=co_rel_words or None,
                    has_manual_margin_v=has_manual_margin_v,
                    src_abs=src_abs,
                    co_start_abs=float(co_start) if co_start is not None else 0.0,
                    clip_start_abs=float(clip.start_time),
                )

            # 4. Compile ASS subtitles (smart central-divider MarginV in 50/50 Dual-Cam unless overridden)
            subtitles_burned = True
            try:
                eff_sub_preset = eff_preset.subtitle_preset
                seg_mv_overrides: Optional[List[Tuple[float, float, int]]] = None
                if not has_manual_margin_v and int(getattr(eff_sub_preset, "alignment", 2)) in (1, 2, 3):
                    divider_mv = _compute_dual_split_divider_margin_v(eff_sub_preset)
                    if segments:
                        dual_50_50 = [
                            (s.start_rel, s.end_rel)
                            for s in segments
                            if s.decision.layout_mode == LayoutMode.DUAL_CAM_SPLIT
                            and s.decision.gameplay_crop is None
                        ]
                        if dual_50_50 and len(dual_50_50) == len(segments):
                            eff_sub_preset = eff_sub_preset.model_copy(update={"margin_v": divider_mv})
                        elif dual_50_50:
                            seg_mv_overrides = [(ds, de, divider_mv) for ds, de in dual_50_50]
                    elif (
                        eff_preset.layout_mode == LayoutMode.DUAL_CAM_SPLIT
                        and eff_preset.gameplay_crop is None
                    ):
                        eff_sub_preset = eff_sub_preset.model_copy(update={"margin_v": divider_mv})

                compile_ass_subtitles(
                    words,
                    clip,
                    eff_sub_preset,
                    ass_path,
                    cold_open_offset=cold_open_dur,
                    subtitle_cold_open=use_cold_open,
                    segment_margin_v_overrides=seg_mv_overrides,
                )
                if ass_path.exists():
                    temp_files.append(ass_path)
            except Exception as exc:
                logger.warning("Compilação ASS falhou para %s (%s); renderizando sem legendas.", clip.clip_id, exc)
                subtitles_burned = False

            if not subtitles_burned:
                ass_filter = "null"
            else:
                ass_name_esc = _escape_filter_filename(ass_path.name)
                fonts_dir = get_paths().fonts_dir
                if fonts_dir.is_dir():
                    fonts_esc = escape_ffmpeg_filter_path(fonts_dir.resolve())
                    ass_filter = f"ass='{ass_name_esc}':fontsdir='{fonts_esc}'"
                else:
                    ass_filter = f"ass='{ass_name_esc}'"

            filter_parts: list[str] = []
            input_args: list[str] = []
            total_duration = duration
            vis_wboxes = [
                wb
                for v in (main_vis, co_vis)
                if v is not None
                for wb in (v.webcam_boxes or [])
            ]
            resolved_preset = eff_preset
            eff_cmd: Optional[str] = None

            if len(segments) >= 2:
                if use_cold_open and co_start is not None:
                    total_duration = cold_open_dur + duration
                    input_args.extend([
                        "-ss", f"{co_start:.3f}",
                        "-t", f"{cold_open_dur:.3f}",
                        "-i", str(src_abs),
                        "-ss", f"{clip.start_time:.3f}",
                        "-t", f"{duration:.3f}",
                        "-i", str(src_abs),
                    ])
                    if has_audio:
                        filter_parts.append(
                            "[0:V]setpts=PTS-STARTPTS[v0_co];"
                            "[1:V]setpts=PTS-STARTPTS[v1_main];"
                            "[0:a]asetpts=PTS-STARTPTS[a0_co];"
                            "[1:a]asetpts=PTS-STARTPTS[a1_main]"
                        )
                        src_pads = {0: ("[v0_co]", "[a0_co]"), 1: ("[v1_main]", "[a1_main]")}
                    else:
                        filter_parts.append(
                            "[0:V]setpts=PTS-STARTPTS[v0_co];"
                            "[1:V]setpts=PTS-STARTPTS[v1_main]"
                        )
                        src_pads = {0: ("[v0_co]", ""), 1: ("[v1_main]", "")}
                    ms_fg, audio_source_label = self.build_multisegment_filtergraph(
                        segments, eff_preset, source_w, source_h, has_audio=has_audio,
                        webcam_boxes=vis_wboxes,
                        source_pads=src_pads,
                        ffmpeg_bin=ffmpeg_cmd,
                    )
                    filter_parts.append(ms_fg)
                else:
                    input_args.extend([
                        "-ss", f"{clip.start_time:.3f}",
                        "-t", f"{duration:.3f}",
                        "-i", str(src_abs),
                    ])
                    if has_audio:
                        filter_parts.append("[0:V]setpts=PTS-STARTPTS[v0_ms];[0:a]asetpts=PTS-STARTPTS[a0_ms]")
                        ms_v_pad, ms_a_pad = "[v0_ms]", "[a0_ms]"
                    else:
                        filter_parts.append("[0:V]setpts=PTS-STARTPTS[v0_ms]")
                        ms_v_pad, ms_a_pad = "[v0_ms]", ""
                    ms_fg, audio_source_label = self.build_multisegment_filtergraph(
                        segments, eff_preset, source_w, source_h, has_audio=has_audio,
                        src_v_pad=ms_v_pad, src_a_pad=ms_a_pad,
                        webcam_boxes=vis_wboxes,
                        ffmpeg_bin=ffmpeg_cmd,
                    )
                    filter_parts.append(ms_fg)
            else:
                single_seg = segments[0] if len(segments) == 1 else None
                resolved_preset = (
                    self._decision_to_preset(eff_preset, single_seg.decision)
                    if single_seg is not None
                    else eff_preset.model_copy(deep=False)
                )
                self._resolve_adaptive_fallback_layout(resolved_preset)
                in_src = self._ensure_non_overlapping_gameplay_crop(
                    resolved_preset,
                    eff_preset.auto_relocate_webcam,
                    vis_wboxes,
                    source_w=source_w,
                    source_h=source_h,
                    crops_in_source_space=bool(single_seg and single_seg.crops_in_source_space),
                )
                can_use_top_track = (
                    single_seg is None
                    or (
                        single_seg.decision.layout_mode == eff_preset.layout_mode
                        and not single_seg.decision.webcam_relocated
                    )
                )
                if single_seg is not None:
                    if single_seg.track_cmd_filename:
                        eff_cmd = single_seg.track_cmd_filename
                    elif single_seg.initial_crop_override is None and can_use_top_track and resolved_preset.should_use_face_tracking():
                        eff_cmd = track_cmd_filename
                    else:
                        eff_cmd = None
                else:
                    eff_cmd = track_cmd_filename if can_use_top_track and resolved_preset.should_use_face_tracking() else None
                eff_init = (
                    single_seg.initial_crop_override
                    if single_seg is not None and single_seg.initial_crop_override is not None
                    else (initial_crop_override if can_use_top_track and eff_cmd else None)
                )
                eff_filter_name = (
                    single_seg.track_filter_name
                    if single_seg is not None and single_seg.track_cmd_filename
                    else "crop@track"
                )
                eff_cmd_cam2 = (
                    single_seg.track_cmd_cam2_filename
                    if single_seg is not None
                    else None
                )
                eff_init_2 = (
                    single_seg.initial_crop_2_override
                    if single_seg is not None
                    else None
                )
                eff_filter_cam2 = (
                    single_seg.track_filter_cam2
                    if single_seg is not None and single_seg.track_cmd_cam2_filename
                    else "crop@track_cam2"
                )
                video_fg = build_filtergraph(
                    resolved_preset,
                    source_w,
                    source_h,
                    track_cmd_filename=eff_cmd,
                    initial_crop_override=eff_init,
                    track_filter_name=eff_filter_name,
                    crop_ref_width=float(source_w if in_src else 1920),
                    crop_ref_height=float(source_h if in_src else 1080),
                    track_cmd_cam2=eff_cmd_cam2,
                    initial_crop_2_override=eff_init_2,
                    track_filter_cam2=eff_filter_cam2,
                    ffmpeg_bin=ffmpeg_cmd,
                )

                if use_cold_open and co_start is not None:
                    total_duration = cold_open_dur + duration
                    input_args.extend([
                        "-ss", f"{co_start:.3f}",
                        "-t", f"{cold_open_dur:.3f}",
                        "-i", str(src_abs),
                        "-ss", f"{clip.start_time:.3f}",
                        "-t", f"{duration:.3f}",
                        "-i", str(src_abs),
                    ])
                    n_v_refs = len(_SRC_V_PAD_RE.findall(video_fg))
                    v_pad = "[catv_raw]" if n_v_refs > 1 else "[catv]"
                    if has_audio:
                        filter_parts.append(
                            "[0:V]setpts=PTS-STARTPTS[v0];"
                            "[1:V]setpts=PTS-STARTPTS[v1];"
                            "[0:a]asetpts=PTS-STARTPTS[a0];"
                            "[1:a]asetpts=PTS-STARTPTS[a1];"
                            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1{v_pad}[cata]"
                        )
                        audio_source_label = "[cata]"
                    else:
                        filter_parts.append(
                            "[0:V]setpts=PTS-STARTPTS[v0];"
                            "[1:V]setpts=PTS-STARTPTS[v1];"
                            f"[v0][v1]concat=n=2:v=1:a=0{v_pad}"
                        )
                        audio_source_label = ""
                    if n_v_refs > 1:
                        split_labels = [f"[catv_{i}]" for i in range(n_v_refs)]
                        filter_parts.append(f"[catv_raw]split={n_v_refs}{''.join(split_labels)}")
                        retargeted_fg = video_fg
                        for lbl in split_labels:
                            retargeted_fg = _SRC_V_PAD_RE.sub(lbl, retargeted_fg, count=1)
                    else:
                        retargeted_fg = _SRC_V_PAD_RE.sub("[catv]", video_fg, count=1)
                    filter_parts.append(retargeted_fg)
                else:
                    input_args.extend([
                        "-ss", f"{clip.start_time:.3f}",
                        "-t", f"{duration:.3f}",
                        "-i", str(src_abs),
                    ])
                    filter_parts.append("[0:V]setpts=PTS-STARTPTS[v0]")
                    filter_parts.append(_retarget_filtergraph_io(video_fg, "[v0]", "[outv]", "v0sp"))
                    if has_audio:
                        filter_parts.append("[0:a]asetpts=PTS-STARTPTS[a0]")
                        audio_source_label = "[a0]"
                    else:
                        audio_source_label = ""

            filter_parts.append(f"[outv]{ass_filter}[vout]")
            if has_audio:
                filter_parts.append(
                    f"{audio_source_label}aresample=48000:dither_method=triangular,"
                    "aformat=sample_fmts=s16,loudnorm=I=-14.0:LRA=7.0:TP=-1.5,"
                    "aresample=48000[aout]"
                )

            full_filtergraph = ";".join(filter_parts)
            no_sub_fg = full_filtergraph.replace(f"[outv]{ass_filter}[vout]", "[outv]null[vout]")

            _raise_if_cancelled()

            chosen_encoder, video_enc_args = resolve_encoder_args(
                preferred=self.encoder,
                threads=self.threads,
                ffmpeg_path=ffmpeg_cmd,
            )
            did_hw_fallback = False
            subtitle_failed = False

            def _exec_with_sem(enc_name: str, run_cmd: List[str]) -> subprocess.CompletedProcess[str]:
                if enc_name in HW_ENCODERS:
                    with HW_ENCODE_SEMAPHORE:
                        return self._exec_ffmpeg(
                            cmd=run_cmd,
                            work_dir=work_dir,
                            total_duration=total_duration,
                            clip_id=clip.clip_id,
                            tmp_out=tmp_out,
                        )
                return self._exec_ffmpeg(
                    cmd=run_cmd,
                    work_dir=work_dir,
                    total_duration=total_duration,
                    clip_id=clip.clip_id,
                    tmp_out=tmp_out,
                )

            cmd = self._build_ffmpeg_cmd(
                ffmpeg_cmd=ffmpeg_cmd,
                input_args=input_args,
                full_filtergraph=full_filtergraph,
                has_audio=has_audio,
                video_enc_args=video_enc_args,
                output_file=tmp_out,
            )
            result = _exec_with_sem(chosen_encoder, cmd)
            _raise_if_cancelled()

            if (
                (result.returncode != 0 or not _is_nonempty_file(tmp_out))
                and subtitles_burned
                and _has_subtitle_filter_error(result.stderr)
            ):
                subtitle_failed = True
                logger.warning(
                    "Filtro de legendas falhou para %s (%s); tentando fallback sem hardsubs.",
                    clip.clip_id,
                    (result.stderr or "")[-250:] or "sem detalhes",
                )
                self._safe_unlink(tmp_out)
                _raise_if_cancelled()
                no_sub_cmd = self._build_ffmpeg_cmd(
                    ffmpeg_cmd=ffmpeg_cmd,
                    input_args=input_args,
                    full_filtergraph=no_sub_fg,
                    has_audio=has_audio,
                    video_enc_args=video_enc_args,
                    output_file=tmp_out,
                )
                no_sub_res = _exec_with_sem(chosen_encoder, no_sub_cmd)
                _raise_if_cancelled()
                if no_sub_res.returncode == 0 and _is_nonempty_file(tmp_out):
                    result = no_sub_res
                    subtitles_burned = False
                elif no_sub_res.stderr:
                    result = no_sub_res

            if (result.returncode != 0 or not _is_nonempty_file(tmp_out)) and chosen_encoder != "libx264":
                logger.warning(
                    "Encoder '%s' falhou para clipe %s (%s); tentando fallback para libx264.",
                    chosen_encoder,
                    clip.clip_id,
                    (result.stderr or "")[-250:] or "sem detalhes",
                )
                self._safe_unlink(tmp_out)
                _raise_if_cancelled()
                did_hw_fallback = True
                chosen_encoder = "libx264"
                fallback_args = build_video_encoder_args("libx264", threads=self.threads)
                use_subs_in_fallback = subtitles_burned and not subtitle_failed
                active_fg = full_filtergraph if use_subs_in_fallback else no_sub_fg
                fallback_cmd = self._build_ffmpeg_cmd(
                    ffmpeg_cmd=ffmpeg_cmd,
                    input_args=input_args,
                    full_filtergraph=active_fg,
                    has_audio=has_audio,
                    video_enc_args=fallback_args,
                    output_file=tmp_out,
                )
                result = self._exec_ffmpeg(
                    cmd=fallback_cmd,
                    work_dir=work_dir,
                    total_duration=total_duration,
                    clip_id=clip.clip_id,
                    tmp_out=tmp_out,
                )
                _raise_if_cancelled()
                if result.returncode == 0 and _is_nonempty_file(tmp_out):
                    if not use_subs_in_fallback:
                        subtitles_burned = False
                elif use_subs_in_fallback and _has_subtitle_filter_error(result.stderr):
                    subtitle_failed = True
                    logger.warning(
                        "Filtro de legendas falhou no fallback libx264 para %s (%s); tentando sem hardsubs.",
                        clip.clip_id,
                        (result.stderr or "")[-250:] or "sem detalhes",
                    )
                    self._safe_unlink(tmp_out)
                    _raise_if_cancelled()
                    no_sub_cpu_cmd = self._build_ffmpeg_cmd(
                        ffmpeg_cmd=ffmpeg_cmd,
                        input_args=input_args,
                        full_filtergraph=no_sub_fg,
                        has_audio=has_audio,
                        video_enc_args=fallback_args,
                        output_file=tmp_out,
                    )
                    no_sub_cpu_res = self._exec_ffmpeg(
                        cmd=no_sub_cpu_cmd,
                        work_dir=work_dir,
                        total_duration=total_duration,
                        clip_id=clip.clip_id,
                        tmp_out=tmp_out,
                    )
                    _raise_if_cancelled()
                    if no_sub_cpu_res.returncode == 0 and _is_nonempty_file(tmp_out):
                        result = no_sub_cpu_res
                        subtitles_burned = False
                    elif no_sub_cpu_res.stderr:
                        result = no_sub_cpu_res

            if result.returncode != 0 or not _is_nonempty_file(tmp_out):
                self._safe_unlink(tmp_out)
                raise RuntimeError(f"FFmpeg rendering failed: {(result.stderr or '')[-500:]}")

            _raise_if_cancelled()
            atomic_replace_with_retry(tmp_out, out_abs)
            file_size = out_abs.stat().st_size
        finally:
            if should_cleanup:
                for tf in dict.fromkeys(temp_files):
                    self._safe_unlink(tf)
            self._safe_unlink(tmp_out)

        layouts_used = (
            list(dict.fromkeys(s.decision.layout_mode.value for s in segments))
            if len(segments) >= 2
            else [resolved_preset.layout_mode.value]
        )
        relocated = any(s.decision.webcam_relocated for s in segments)
        lock_ratios = [s.decision.primary_lock_ratio for s in segments if s.decision.primary_lock_ratio > 0]
        avg_lock = round(sum(lock_ratios) / len(lock_ratios), 3) if lock_ratios else 0.0
        if len(segments) >= 2:
            any_tracking = any(
                s.track_cmd_filename is not None
                or s.track_cmd_cam2_filename is not None
                or s.face_tracked
                for s in segments
            )
        elif len(segments) == 1:
            any_tracking = bool(eff_cmd) or bool(segments[0].track_cmd_cam2_filename) or segments[0].face_tracked
        else:
            any_tracking = bool(eff_cmd)

        return RenderResult(
            output_path=out_abs,
            duration_seconds=total_duration,
            file_size_bytes=file_size,
            is_valid=out_abs.is_file() and file_size > 0,
            clip_id=clip.clip_id,
            metrics={
                "encoder_used": chosen_encoder,
                "hw_fallback": did_hw_fallback,
                "subtitles_burned": subtitles_burned,
                "face_tracking": any_tracking,
                "scene_cuts": scene_cuts_count,
                "scene_segments": max(1, len(segments)),
                "layout_modes_used": layouts_used,
                "webcam_relocated": relocated,
                "primary_lock_ratio": avg_lock,
                "vision_cache_hit": bool(cache_stats.get("vision_cache_hit", False)),
            },
        )
