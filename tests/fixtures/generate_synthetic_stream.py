"""Synthetic 1080p stream generator using FFmpeg lavfi.

Generates reproducible test streams rapidly without network traffic:
- Dynamic gameplay canvas (testsrc2)
- Simulated facecam overlay matching IShowSpeed preset (1440, 600, 480, 480)
- Multi-tier audio graph:
  - Ambient hum (-26 dBFS)
  - Conversational tone (-18 dBFS)
  - Climax scream spikes (-2 dBFS)
"""

import argparse
import math
from pathlib import Path
import subprocess
from typing import List, Literal, Optional, Tuple, Union


def decibels_to_linear(db: float) -> float:
    """Convert decibels relative to full scale (dBFS) to linear amplitude factor."""
    return round(10.0 ** (db / 20.0), 4)


def build_lavfi_filtergraph(
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    facecam_box: Optional[Tuple[int, int, int, int]] = (1440, 600, 480, 480),
    pattern: str = "testsrc2",
    scream_spikes: Optional[List[Tuple[float, float]]] = None,
    baseline_db: float = -26.0,
    speech_db: float = -18.0,
    scream_db: float = -2.0,
) -> Tuple[str, str]:
    """Returns (video_filter_str, audio_filter_str) for FFmpeg lavfi execution."""
    spikes = scream_spikes or [(30.0, 33.0)]

    # 1. Video Filtergraph
    # Draws simulated facecam box with border and distinct face anchor inside
    v_filters = []
    if facecam_box:
        x, y, w, h = facecam_box
        border_thickness = 4
        # Facecam frame background
        v_filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=blue@0.8:t=fill")
        # Facecam outer border
        v_filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=white:t={border_thickness}")
        # Inner face anchor
        inner_w = int(w * 0.42)
        inner_h = int(h * 0.42)
        inner_x = x + int((w - inner_w) / 2)
        inner_y = y + int((h - inner_h) / 2)
        v_filters.append(f"drawbox=x={inner_x}:y={inner_y}:w={inner_w}:h={inner_h}:color=yellow:t=fill")

    video_filter = ",".join(v_filters) if v_filters else "null"

    # 2. Audio Filtergraph
    # Linear scale factors
    vol_scream = decibels_to_linear(scream_db)
    vol_speech = decibels_to_linear(speech_db)
    vol_baseline = decibels_to_linear(baseline_db)

    # Build spike condition
    spike_conds = [f"between(t\\,{s:.2f}\\,{e:.2f})" for s, e in spikes]
    scream_expr = "+".join(spike_conds)

    audio_filter = (
        f"volume=eval=frame:volume='if({scream_expr}\\,{vol_scream}\\,"
        f"if(lt(mod(t\\,1.5)\\,0.7)\\,{vol_speech}\\,{vol_baseline}))'"
    )

    return video_filter, audio_filter


def generate_synthetic_stream(
    output_path: Union[Path, str],
    duration: float = 60.0,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    facecam_box: Optional[Tuple[int, int, int, int]] = (1440, 600, 480, 480),
    background_pattern: Literal["testsrc2", "mandelbrot", "smptebars"] = "testsrc2",
    scream_spikes: Optional[List[Tuple[float, float]]] = None,
    baseline_db: float = -26.0,
    speech_db: float = -18.0,
    scream_db: float = -2.0,
    overwrite: bool = True,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Executes FFmpeg subprocess to compile the synthetic stream MP4."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists() and not overwrite:
        return out

    spikes = scream_spikes or [(30.0, 33.0)]
    v_filter, a_filter = build_lavfi_filtergraph(
        width=width,
        height=height,
        fps=fps,
        facecam_box=facecam_box,
        pattern=background_pattern,
        scream_spikes=spikes,
        baseline_db=baseline_db,
        speech_db=speech_db,
        scream_db=scream_db,
    )

    cmd = [
        ffmpeg_path,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"{background_pattern}=size={width}x{height}:rate={fps}",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-filter_complex",
        f"[0:v]{v_filter}[v];[1:a]{a_filter}[a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-t",
        f"{duration:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(out),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg synthetic stream generation failed: {res.stderr[-500:]}")

    return out


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 1080p stream for AutoClip testing.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Destination MP4 file path")
    parser.add_argument("--duration", "-d", type=float, default=60.0, help="Duration in seconds (default: 60)")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    parser.add_argument("--facecam", type=str, default="1440,600,480,480", help="Facecam x,y,w,h or 'none'")
    parser.add_argument("--spikes", type=str, default="30.0:33.0", help="Scream spikes in format 'start:end,start2:end2'")
    parser.add_argument("--pattern", type=str, default="testsrc2", choices=["testsrc2", "mandelbrot", "smptebars"])

    args = parser.parse_args()

    facecam_box = None
    if args.facecam.lower() != "none":
        parts = [int(p.strip()) for p in args.facecam.split(",")]
        if len(parts) == 4:
            facecam_box = (parts[0], parts[1], parts[2], parts[3])

    scream_spikes = []
    if args.spikes.lower() != "none":
        for pair in args.spikes.split(","):
            if ":" in pair:
                s, e = pair.split(":")
                scream_spikes.append((float(s), float(e)))

    out = generate_synthetic_stream(
        output_path=args.output,
        duration=args.duration,
        fps=args.fps,
        facecam_box=facecam_box,
        background_pattern=args.pattern,
        scream_spikes=scream_spikes,
    )
    print(f"Generated synthetic stream: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
