"""Synthetic video and ground-truth face trajectory generator for Deadzone Hysteresis Filter testing.

Simulates 5 distinct spatial phases across a 22-second duration:
1. Stationary (0.0s - 5.0s): Center at (960, 540). Camera locked at 960 px.
2. Micro-Jitter (5.0s - 10.0s): +-10px oscillation (< 153.6px). Camera stays frozen at 960 px.
3. Large Step Jump (10.0s - 15.0s): Step to X=1300 (> 153.6px). Camera smoothly tracks (alpha=0.12).
4. Disappearance (15.0s - 18.0s): Face leaves frame. Camera holds last valid position.
5. Return to Center (18.0s - 22.0s): Re-appears at 960. Camera returns smoothly.
"""

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure repository root is in sys.path when executed directly as script
_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.video_engine.renderer import apply_deadzone_hysteresis


@dataclass
class FaceTrajectoryPoint:
    """Per-frame ground truth face coordinates and expected filtered camera X position."""
    timestamp: float
    frame_index: int
    visible: bool
    box_x: Optional[int]
    box_y: Optional[int]
    box_w: Optional[int]
    box_h: Optional[int]
    center_x: Optional[float]
    center_y: Optional[float]
    phase: str
    expected_camera_x: float


def get_facecam_mock_trajectory(
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    box_w: int = 240,
    box_h: int = 240,
    deadzone_px: float = 153.6,
    alpha: float = 0.12,
    total_duration: float = 22.0,
) -> List[FaceTrajectoryPoint]:
    """Computes exact per-frame coordinates and ground-truth filtered camera positions."""
    total_frames = int(round(total_duration * fps))
    points: List[FaceTrajectoryPoint] = []

    current_camera_x = float(width / 2.0)  # Initial camera center = 960.0

    for i in range(total_frames):
        t = i / fps

        # Phase selection
        if t < 5.0:
            phase = "stationary"
            visible = True
            c_x = 960.0
            c_y = 540.0
        elif t < 10.0:
            phase = "micro_jitter"
            visible = True
            # +-10px high-frequency sinusoidal oscillation
            c_x = 960.0 + 10.0 * math.sin(4.0 * math.pi * t)
            c_y = 540.0
        elif t < 15.0:
            phase = "step_jump"
            visible = True
            c_x = 1300.0  # Step shift +340px right
            c_y = 540.0
        elif t < 18.0:
            phase = "disappearance"
            visible = False
            c_x = None
            c_y = None
        else:
            phase = "return"
            visible = True
            c_x = 960.0
            c_y = 540.0

        # Calculate bounding box
        if visible and c_x is not None and c_y is not None:
            bx = int(round(c_x - box_w / 2.0))
            by = int(round(c_y - box_h / 2.0))
            bw = box_w
            bh = box_h
        else:
            bx = None
            by = None
            bw = None
            bh = None

        # Apply deadzone filter to ground-truth expected camera position
        current_camera_x = apply_deadzone_hysteresis(
            detected_center_x=c_x,
            prev_camera_x=current_camera_x,
            deadzone_px=deadzone_px,
            alpha=alpha,
        )

        points.append(
            FaceTrajectoryPoint(
                timestamp=round(t, 4),
                frame_index=i,
                visible=visible,
                box_x=bx,
                box_y=by,
                box_w=bw,
                box_h=bh,
                center_x=round(c_x, 2) if c_x is not None else None,
                center_y=round(c_y, 2) if c_y is not None else None,
                phase=phase,
                expected_camera_x=round(current_camera_x, 2),
            )
        )

    return points


def generate_facecam_mock_video(
    output_path: Union[Path, str],
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    box_w: int = 240,
    box_h: int = 240,
    overwrite: bool = True,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Renders 22-second synthetic MP4 with moving yellow face box."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists() and not overwrite:
        return out

    # FFmpeg drawbox expression matching the 5 trajectory phases
    # 0-5s: 840 (center 960)
    # 5-10s: 840 + 10*sin(4*PI*t)
    # 10-15s: 1180 (center 1300)
    # 15-18s: disabled / off-screen
    # 18-22s: 840
    bx_expr = "if(lt(t,5),840,if(lt(t,10),840+10*sin(4*PI*t),if(lt(t,15),1180,if(lt(t,18),-999,840))))"
    by_expr = "420"
    enable_expr = "not(between(t,15,18))"

    cmd = [
        ffmpeg_path,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={width}x{height}:r={fps}",
        "-vf",
        f"drawbox=x='{bx_expr}':y='{by_expr}':w={box_w}:h={box_h}:color=yellow:t=fill:enable='{enable_expr}'",
        "-t",
        "22.0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg facecam mock render failed: {res.stderr[-500:]}")

    return out


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic facecam video and trajectory.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Destination MP4 file path")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    out = generate_facecam_mock_video(output_path=args.output, fps=args.fps)
    print(f"Generated facecam mock video: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
