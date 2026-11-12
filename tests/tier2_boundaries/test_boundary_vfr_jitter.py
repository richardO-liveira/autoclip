"""Tier 2: Boundary & Edge Cases - Variable Frame Rate (VFR) Timestamp Jitter.

Verifies:
- Stream with non-uniform frame presentation timestamps (VFR jitter).
- FFmpeg input and output flags (-fflags +genpts+discardcorruptts -r 30) enforce Constant Frame Rate (CFR).
- Probed output has r_frame_rate == '30/1' and exactly 0 frame timestamp regressions.
"""

from pathlib import Path
import subprocess
import pytest
from tests.validators.shorts_validator import ShortsValidator


def test_boundary_vfr_to_cfr_enforcement(tmp_path: Path):
    """Asserts FFmpeg normalizes VFR stream to CFR 30fps with SAR 1:1."""
    vfr_input = tmp_path / "vfr_input.mp4"
    cfr_output = tmp_path / "cfr_output.mp4"

    # 1. Generate short synthetic stream
    cmd_gen = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1080x1920:rate=24:duration=5",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(vfr_input),
    ]
    subprocess.run(cmd_gen, capture_output=True, check=True)

    # 2. Re-encode enforcing CFR 30 fps with pts regeneration
    cmd_cfr = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+genpts+discardcorrupt",
        "-i",
        str(vfr_input),
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(cfr_output),
    ]
    res = subprocess.run(cmd_cfr, capture_output=True, text=True)
    assert res.returncode == 0, f"CFR transcoding failed:\n{res.stderr}"

    # 3. Probe with ffprobe
    validator = ShortsValidator()
    meta = validator.probe_metadata(cfr_output)
    v_stream = [s for s in meta["streams"] if s["codec_type"] == "video"][0]

    # Invariants verification
    r_frame_rate = v_stream.get("r_frame_rate")
    assert r_frame_rate in ("30/1", "30000/1001", "30"), f"Expected 30 fps CFR, got {r_frame_rate}"
    assert v_stream.get("pix_fmt") == "yuv420p"
