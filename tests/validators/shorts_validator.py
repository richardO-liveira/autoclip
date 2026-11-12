"""Automated format and compliance validator for AutoClip vertical shorts.

Inspects rendered MP4 shorts against strict platform ingestion standards:
- Resolution: 1080x1920 (9:16)
- SAR: 1:1, DAR: 9:16
- Video: h264, yuv420p
- Audio: aac, mono/stereo, 44.1k/48k, >=128k
- Container: mp4 with faststart (moov before mdat)
- Loudness: -14.0 LUFS +- 1.5 LUFS, True Peak <= -1.0 dBTP
- Duration: 15.0s - 65.0s
- File Size: 3MB - 60MB
- Subtitle: burned-in ASS text verification via OCR or frame differencing
"""

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class ValidationCheck:
    """Individual assertion check result."""
    name: str
    passed: bool
    expected: str
    actual: str
    details: str = ""


@dataclass
class ValidationReport:
    """Comprehensive validation report for a short."""
    path: Path
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    checks: List[ValidationCheck] = field(default_factory=list)

    def summary(self) -> str:
        """Format a human-readable failure or success summary."""
        lines = [
            "=" * 80,
            f"Short Validation {'PASSED' if self.is_valid else 'FAILED'}: {self.path}",
            "=" * 80,
        ]
        failed = [c for c in self.checks if not c.passed]
        passed = [c for c in self.checks if c.passed]

        if failed:
            lines.append(f"Failed Checks ({len(failed)}):")
            for c in failed:
                lines.append(
                    f"  ✖ [{c.name}]: Expected '{c.expected}', got '{c.actual}'"
                    + (f" ({c.details})" if c.details else "")
                )
        if passed:
            lines.append(f"Passed Checks ({len(passed)}):")
            for c in passed:
                lines.append(f"  ✔ [{c.name}]: {c.actual}")
        lines.append("=" * 80)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to serializable dictionary for JSON output."""
        return {
            "path": str(self.path),
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "expected": c.expected,
                    "actual": c.actual,
                    "details": c.details,
                }
                for c in self.checks
            ],
        }


class ShortsValidator:
    """Validates 9:16 vertical shorts against platform and project standards."""

    def __init__(
        self,
        ffprobe_path: str = "ffprobe",
        ffmpeg_path: str = "ffmpeg",
        tesseract_path: str = "/usr/bin/tesseract",
    ):
        self.ffprobe = ffprobe_path
        self.ffmpeg = ffmpeg_path
        self.tesseract = tesseract_path

    def validate_short(
        self,
        path: Union[str, Path],
        base_path: Optional[Union[str, Path]] = None,
        check_subtitles: bool = True,
        check_file_size: bool = True,
        min_size_bytes: int = 3 * 1024 * 1024,
        max_size_bytes: int = 60 * 1024 * 1024,
    ) -> ValidationReport:
        """Runs all 16 format and quality assertions on target short."""
        p = Path(path).resolve()
        errors: List[str] = []
        warnings: List[str] = []
        metrics: Dict[str, Any] = {}
        checks: List[ValidationCheck] = []

        def add_check(name: str, passed: bool, expected: str, actual: str, details: str = ""):
            checks.append(ValidationCheck(name=name, passed=passed, expected=expected, actual=actual, details=details))
            if not passed:
                errors.append(
                    f"{name} mismatch: expected '{expected}', got '{actual}'"
                    + (f" ({details})" if details else "")
                )

        # 1. Existence and File Extension
        if not p.is_file():
            add_check("File Path", False, "Existing file", "File not found")
            return ValidationReport(path=p, is_valid=False, errors=errors, checks=checks)

        if p.suffix.lower() != ".mp4":
            add_check("File Extension", False, ".mp4", p.suffix)
        else:
            add_check("File Extension", True, ".mp4", p.suffix)

        # File Size
        file_size = p.stat().st_size
        metrics["file_size_bytes"] = file_size
        if check_file_size:
            size_mb = file_size / (1024 * 1024)
            min_mb = min_size_bytes / (1024 * 1024)
            max_mb = max_size_bytes / (1024 * 1024)
            add_check(
                "File Size",
                min_size_bytes <= file_size <= max_size_bytes,
                f"{min_mb:.1f} MB - {max_mb:.1f} MB",
                f"{size_mb:.2f} MB",
            )

        # 2. ISOBMFF Faststart Atom Inspection (moov before mdat)
        faststart_ok, faststart_msg, atoms = self.check_faststart(p)
        metrics["atoms"] = atoms
        add_check("Faststart Atom", faststart_ok, "moov precedes mdat", faststart_msg)

        # 3. ffprobe metadata
        try:
            meta = self.probe_metadata(p)
        except Exception as e:
            add_check("ffprobe Metadata", False, "Valid JSON metadata", f"Probe error: {e}")
            return ValidationReport(path=p, is_valid=False, errors=errors, checks=checks, metrics=metrics)

        fmt = meta.get("format", {})
        streams = meta.get("streams", [])
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]

        # Container Format
        fmt_name = fmt.get("format_name", "")
        add_check("Container Format", "mp4" in fmt_name.lower(), "mov,mp4,...", fmt_name)

        # Duration
        duration = float(fmt.get("duration", 0.0))
        metrics["duration"] = duration
        add_check(
            "Duration",
            15.0 <= duration <= 65.0,
            "15.0s - 65.0s",
            f"{duration:.2f}s",
            "YouTube Shorts / TikTok duration bounds",
        )

        # Video Stream Validations
        if not v_streams:
            add_check("Video Stream", False, "1 video stream", "0 video streams")
        else:
            v = v_streams[0]
            w = int(v.get("width", 0))
            h = int(v.get("height", 0))
            sar = v.get("sample_aspect_ratio", "")
            dar = v.get("display_aspect_ratio", "")
            codec = v.get("codec_name", "").lower()
            pix_fmt = v.get("pix_fmt", "").lower()

            metrics["video"] = {
                "width": w,
                "height": h,
                "sar": sar,
                "dar": dar,
                "codec": codec,
                "pix_fmt": pix_fmt,
            }

            add_check("Resolution", w == 1080 and h == 1920, "1080x1920", f"{w}x{h}")
            add_check(
                "Sample Aspect Ratio (SAR)",
                sar in ("1:1", "1/1"),
                "1:1",
                sar or "unspecified",
                "Square pixels required",
            )
            add_check(
                "Display Aspect Ratio (DAR)",
                dar in ("9:16", "9/16"),
                "9:16",
                dar or "unspecified",
                "Vertical 9:16 DAR",
            )
            add_check("Video Codec", codec == "h264", "h264", codec)
            add_check("Pixel Format", pix_fmt == "yuv420p", "yuv420p", pix_fmt)

        # Audio Stream Validations
        if not a_streams:
            add_check("Audio Stream", False, "1 audio stream", "0 audio streams")
        else:
            a = a_streams[0]
            acodec = a.get("codec_name", "").lower()
            channels = int(a.get("channels", 0))
            sample_rate = int(a.get("sample_rate", 0))

            bit_rate_raw = a.get("bit_rate") or a.get("tags", {}).get("BPS") or fmt.get("bit_rate", 0)
            bit_rate = int(bit_rate_raw) if bit_rate_raw else 0

            metrics["audio"] = {
                "codec": acodec,
                "channels": channels,
                "sample_rate": sample_rate,
                "bit_rate": bit_rate,
            }

            add_check("Audio Codec", acodec == "aac", "aac", acodec)
            add_check("Audio Channels", channels in (1, 2), "1 or 2", str(channels))
            add_check(
                "Audio Sample Rate",
                sample_rate in (44100, 48000),
                "44100 or 48000 Hz",
                f"{sample_rate} Hz",
            )
            add_check(
                "Audio Bitrate",
                bit_rate >= 128000,
                ">= 128 kbps",
                f"{bit_rate // 1000} kbps" if bit_rate else "unknown",
            )

        # 4. Audio Loudness & True Peak (ffmpeg loudnorm pass)
        if a_streams:
            try:
                input_i, input_tp, input_lra = self.measure_audio_loudness(p)
                metrics["loudness"] = {
                    "input_i": input_i,
                    "input_tp": input_tp,
                    "input_lra": input_lra,
                }
                add_check(
                    "Integrated Loudness",
                    -15.5 <= input_i <= -12.5,
                    "-14.0 ± 1.5 LUFS [-15.5, -12.5]",
                    f"{input_i:.2f} LUFS",
                )
                add_check(
                    "True Peak",
                    input_tp <= -1.0,
                    "<= -1.0 dBTP",
                    f"{input_tp:.2f} dBTP",
                )
            except Exception as e:
                add_check("Audio Loudness", False, "Loudnorm measurement pass", f"Measurement failed: {e}")

        # 5. Subtitle Presence Verification
        if check_subtitles and v_streams and duration >= 1.0:
            b_path = Path(base_path).resolve() if base_path else None
            sub_ok, sub_msg, sub_data = self.verify_subtitles(p, duration=duration, base_path=b_path)
            metrics["subtitles"] = sub_data
            add_check("Subtitle Presence", sub_ok, "Burned-in subtitles detected", sub_msg)

        is_valid = len(errors) == 0
        return ValidationReport(
            path=p,
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            metrics=metrics,
            checks=checks,
        )

    def probe_metadata(self, path: Path) -> Dict[str, Any]:
        """Runs ffprobe and returns parsed JSON format and streams."""
        cmd = [
            self.ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    def check_faststart(self, path: Path) -> Tuple[bool, str, List[str]]:
        """Parses ISOBMFF box headers and verifies moov precedes mdat."""
        atoms: List[str] = []
        with open(path, "rb") as f:
            while True:
                header = f.read(8)
                if len(header) < 8:
                    break
                size, atom_type_bytes = struct.unpack(">I4s", header)
                atom_type = atom_type_bytes.decode("latin1", errors="replace")
                atoms.append(atom_type)
                if size == 0:
                    break
                elif size == 1:
                    ext_header = f.read(8)
                    if len(ext_header) < 8:
                        break
                    ext_size = struct.unpack(">Q", ext_header)[0]
                    if ext_size < 16:
                        break
                    f.seek(ext_size - 16, os.SEEK_CUR)
                else:
                    if size < 8:
                        break
                    f.seek(size - 8, os.SEEK_CUR)

        if "moov" not in atoms:
            return False, "Missing moov atom in container", atoms
        if "mdat" not in atoms:
            return False, "Missing mdat atom in container", atoms

        moov_idx = atoms.index("moov")
        mdat_idx = atoms.index("mdat")
        if moov_idx > mdat_idx:
            return False, f"mdat (idx {mdat_idx}) precedes moov (idx {moov_idx}); missing faststart", atoms

        return True, f"moov (idx {moov_idx}) precedes mdat (idx {mdat_idx})", atoms

    def measure_audio_loudness(self, path: Path) -> Tuple[float, float, float]:
        """Executes loudnorm measurement pass; returns (input_i, input_tp, input_lra)."""
        cmd = [
            self.ffmpeg,
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-14:LRA=7:TP=-1.0:print_format=json",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
        if not m:
            raise RuntimeError(
                f"Could not parse loudnorm measurement JSON from ffmpeg stderr: {res.stderr[-500:]}"
            )
        data = json.loads(m.group(0))
        return float(data["input_i"]), float(data["input_tp"]), float(data.get("input_lra", 0.0))

    def verify_subtitles(
        self,
        path: Path,
        duration: float,
        base_path: Optional[Path] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Verifies presence of burned-in ASS subtitles via OCR or frame differencing."""
        # Mode 1: Optical OCR via Tesseract
        sample_fractions = [0.25, 0.50, 0.75]
        all_detected_words: List[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            for frac in sample_fractions:
                ts = max(0.5, min(duration - 0.5, duration * frac))
                frame_png = Path(tmpdir) / f"sub_crop_{ts:.1f}.png"
                cmd = [
                    self.ffmpeg,
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(path),
                    "-vf",
                    "crop=980:550:50:1200",
                    "-vframes",
                    "1",
                    str(frame_png),
                ]
                subprocess.run(cmd, capture_output=True)
                if not frame_png.exists():
                    continue

                if os.path.exists(self.tesseract):
                    ocr_res = subprocess.run(
                        [self.tesseract, str(frame_png), "stdout", "--psm", "6"],
                        capture_output=True,
                        text=True,
                    )
                    words = re.findall(r"[A-Za-z0-9]{2,}", ocr_res.stdout)
                    all_detected_words.extend(words)

        if all_detected_words:
            unique_words = list(dict.fromkeys(all_detected_words))[:10]
            return True, f"Detected subtitle words: {unique_words}", {"words": unique_words, "method": "ocr"}

        # Mode 2: Frame Differencing against base_path if provided
        if base_path and base_path.exists():
            diff_cmd = [
                self.ffmpeg,
                "-i",
                str(path),
                "-i",
                str(base_path),
                "-filter_complex",
                "[0:v]crop=980:550:50:1200[v0];[1:v]crop=980:550:50:1200[v1];[v0][v1]blend=all_mode=difference,blackframe=99:32",
                "-f",
                "null",
                "-",
            ]
            diff_res = subprocess.run(diff_cmd, capture_output=True, text=True)
            if "Parsed_blackframe" in diff_res.stderr:
                return True, "Subtitles detected via frame difference against base", {"method": "diff"}

        return False, "No subtitle text detected in lower third (Y in [1200, 1750])", {"words": [], "method": "none"}


def assert_valid_short(
    path: Union[str, Path],
    base_path: Optional[Union[str, Path]] = None,
    check_subtitles: bool = True,
    check_file_size: bool = True,
    min_size_bytes: int = 3 * 1024 * 1024,
    max_size_bytes: int = 60 * 1024 * 1024,
    validator: Optional[ShortsValidator] = None,
) -> ValidationReport:
    """Pytest assertion helper verifying all platform requirements for a short."""
    if validator is None:
        validator = ShortsValidator()
    report = validator.validate_short(
        path,
        base_path=base_path,
        check_subtitles=check_subtitles,
        check_file_size=check_file_size,
        min_size_bytes=min_size_bytes,
        max_size_bytes=max_size_bytes,
    )
    if not report.is_valid:
        raise AssertionError(f"Short validation failed for {path}:\n{report.summary()}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Validate AutoClip vertical short video compliance.")
    parser.add_argument("short_path", type=str, help="Path to rendered short MP4 file")
    parser.add_argument("--base", type=str, default=None, help="Optional path to non-subtitled base video for frame differencing")
    parser.add_argument("--no-subtitles", action="store_true", help="Skip optical subtitle presence verification")
    parser.add_argument("--no-file-size", action="store_true", help="Skip file size bounds check")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--verbose", action="store_true", help="Print verbose details")

    args = parser.parse_args()
    target_path = Path(args.short_path)
    if not target_path.exists():
        sys.stderr.write(f"Fatal error: file does not exist: {target_path}\n")
        sys.exit(2)

    validator = ShortsValidator()
    try:
        report = validator.validate_short(
            path=target_path,
            base_path=args.base,
            check_subtitles=not args.no_subtitles,
            check_file_size=not args.no_file_size,
        )
    except Exception as exc:
        sys.stderr.write(f"Fatal error during validation: {exc}\n")
        sys.exit(2)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.summary())

    sys.exit(0 if report.is_valid else 1)


if __name__ == "__main__":
    main()
