"""Calibrated audio waveform synthesizer with zero external dependencies (wave, struct, math).

Generates exact decibel transitions and sudden energy jumps (Delta-dB > 15 dB/s):
- speed_scream_standard: 60s stream with -60dB -> -24dB -> -1.5dB scream -> -14dB -> -60dB
- pure_silence: 30s of digital zero
- clipped_square: 10s of 0 dBFS clipped square wave
- staircase: +3 dB steps every 2s
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import subprocess
from typing import List, Literal, Optional, Union
import wave


@dataclass
class AudioInterval:
    """Interval segment defining acoustic properties."""
    start_sec: float
    end_sec: float
    level_db: float
    frequency_hz: float = 440.0
    waveform: Literal["sine", "pulse", "silence", "noise", "square", "scream_harmonic"] = "sine"
    attack_ms: float = 10.0
    decay_ms: float = 10.0


def db_to_amplitude(db: float, max_amplitude: int = 32767) -> float:
    """Convert dBFS to peak linear amplitude."""
    if db <= -80.0:
        return 0.0
    return max_amplitude * (10.0 ** (db / 20.0))


def generate_calibrated_wav(
    output_path: Union[Path, str],
    intervals: List[AudioInterval],
    sample_rate: int = 48000,
    channels: int = 1,
    overwrite: bool = True,
) -> Path:
    """Generates 16-bit PCM WAV using Python standard library wave/struct."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists() and not overwrite:
        return out

    total_duration = max(iv.end_sec for iv in intervals) if intervals else 0.0
    total_samples = int(math.ceil(total_duration * sample_rate))

    try:
        import numpy as np
        has_numpy = True
    except ImportError:
        has_numpy = False

    if has_numpy:
        samples_arr = np.zeros(total_samples, dtype=np.int16)
        for iv in sorted(intervals, key=lambda x: x.start_sec):
            start_idx = int(iv.start_sec * sample_rate)
            end_idx = min(total_samples, int(iv.end_sec * sample_rate))
            dur_samples = end_idx - start_idx
            if dur_samples <= 0:
                continue

            target_amp = db_to_amplitude(iv.level_db)
            freq = iv.frequency_hz
            t = (np.arange(dur_samples, dtype=np.float64) + start_idx) / sample_rate

            gain = np.ones(dur_samples, dtype=np.float64)
            attack_samples = int((iv.attack_ms / 1000.0) * sample_rate)
            decay_samples = int((iv.decay_ms / 1000.0) * sample_rate)
            if attack_samples > 0 and attack_samples <= dur_samples:
                gain[:attack_samples] = np.arange(attack_samples, dtype=np.float64) / attack_samples
            if decay_samples > 0 and decay_samples <= dur_samples:
                gain[-decay_samples:] = np.arange(decay_samples, 0, -1, dtype=np.float64) / decay_samples

            current_amp = target_amp * gain

            if iv.waveform == "silence":
                val = np.zeros(dur_samples, dtype=np.float64)
            elif iv.waveform == "sine":
                val = current_amp * np.sin(2.0 * np.pi * freq * t)
            elif iv.waveform == "square":
                sin_v = np.sin(2.0 * np.pi * freq * t)
                val = np.where(sin_v >= 0, current_amp, -current_amp)
            elif iv.waveform == "scream_harmonic":
                val = current_amp * (
                    0.60 * np.sin(2.0 * np.pi * 850.0 * t)
                    + 0.30 * np.sin(2.0 * np.pi * 1200.0 * t)
                    + 0.10 * np.sin(2.0 * np.pi * 2100.0 * t)
                )
            elif iv.waveform == "pulse":
                cadence = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.5 * t))
                val = current_amp * cadence * np.sin(2.0 * np.pi * freq * t)
            else:
                val = current_amp * np.sin(2.0 * np.pi * freq * t)

            int_val = np.clip(np.round(val), -32768, 32767).astype(np.int16)
            samples_arr[start_idx:end_idx] = int_val

        if channels == 1:
            raw_data = samples_arr.tobytes()
        else:
            raw_data = np.repeat(samples_arr, 2).tobytes()
    else:
        # Pre-allocate sample buffer with zeros
        samples = [0] * total_samples

        for iv in sorted(intervals, key=lambda x: x.start_sec):
            start_idx = int(iv.start_sec * sample_rate)
            end_idx = min(total_samples, int(iv.end_sec * sample_rate))
            dur_samples = end_idx - start_idx
            if dur_samples <= 0:
                continue

            target_amp = db_to_amplitude(iv.level_db)
            freq = iv.frequency_hz

            for i in range(dur_samples):
                idx = start_idx + i
                t = (start_idx + i) / sample_rate

                # Envelope calculations (attack / decay smoothing)
                gain = 1.0
                attack_samples = int((iv.attack_ms / 1000.0) * sample_rate)
                decay_samples = int((iv.decay_ms / 1000.0) * sample_rate)
                if attack_samples > 0 and i < attack_samples:
                    gain = i / attack_samples
                elif decay_samples > 0 and (dur_samples - i) < decay_samples:
                    gain = (dur_samples - i) / decay_samples

                current_amp = target_amp * gain

                if iv.waveform == "silence":
                    val = 0.0
                elif iv.waveform == "sine":
                    val = current_amp * math.sin(2.0 * math.pi * freq * t)
                elif iv.waveform == "square":
                    sin_v = math.sin(2.0 * math.pi * freq * t)
                    val = current_amp if sin_v >= 0 else -current_amp
                elif iv.waveform == "scream_harmonic":
                    val = current_amp * (
                        0.60 * math.sin(2.0 * math.pi * 850.0 * t)
                        + 0.30 * math.sin(2.0 * math.pi * 1200.0 * t)
                        + 0.10 * math.sin(2.0 * math.pi * 2100.0 * t)
                    )
                elif iv.waveform == "pulse":
                    cadence = 0.5 * (1.0 + math.sin(2.0 * math.pi * 2.5 * t))
                    val = current_amp * cadence * math.sin(2.0 * math.pi * freq * t)
                else:
                    val = current_amp * math.sin(2.0 * math.pi * freq * t)

                int_val = max(-32768, min(32767, int(round(val))))
                samples[idx] = int_val

        if channels == 1:
            raw_data = struct.pack(f"<{len(samples)}h", *samples)
        else:
            interleaved = [val for s in samples for val in (s, s)]
            raw_data = struct.pack(f"<{len(interleaved)}h", *interleaved)

    # Write WAV file
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(raw_data)

    return out


def transcode_to_m4a(
    wav_path: Union[Path, str],
    m4a_path: Union[Path, str],
    bitrate: str = "192k",
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Transcodes WAV to AAC M4A via FFmpeg."""
    src = Path(wav_path).resolve()
    dst = Path(m4a_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(src),
        "-c:a",
        "aac",
        "-b:a",
        bitrate,
        "-ar",
        "48000",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode to m4a failed: {res.stderr[-500:]}")

    return dst


def get_standard_speed_intervals() -> List[AudioInterval]:
    """Returns the calibrated standard IShowSpeed scream profile (60s).

    Features sudden jump > 15 dB/s from -24 dBFS to -1.5 dBFS at t=30.0s.
    """
    return [
        AudioInterval(0.0, 15.0, level_db=-60.0, waveform="silence"),
        AudioInterval(15.0, 30.0, level_db=-24.0, frequency_hz=400.0, waveform="pulse"),
        # Climax scream spike: jump from -24 dB to -1.5 dB (Delta = +22.5 dB)
        AudioInterval(30.0, 33.0, level_db=-1.5, frequency_hz=850.0, waveform="scream_harmonic", attack_ms=5.0, decay_ms=10.0),
        AudioInterval(33.0, 50.0, level_db=-14.0, frequency_hz=500.0, waveform="pulse"),
        AudioInterval(50.0, 60.0, level_db=-60.0, waveform="silence"),
    ]


def generate_audio_spikes(
    output_path: Union[Path, str],
    profile: Literal["speed_scream_standard", "pure_silence", "clipped_square", "staircase", "custom"] = "speed_scream_standard",
    intervals: Optional[List[AudioInterval]] = None,
    format: Literal["wav", "m4a"] = "wav",
    sample_rate: int = 48000,
    overwrite: bool = True,
) -> Path:
    """Generates synthetic audio spikes according to profile."""
    out = Path(output_path).resolve()

    if profile == "speed_scream_standard":
        ivs = get_standard_speed_intervals()
    elif profile == "pure_silence":
        ivs = [AudioInterval(0.0, 30.0, level_db=-90.0, waveform="silence")]
    elif profile == "clipped_square":
        ivs = [AudioInterval(0.0, 10.0, level_db=0.0, frequency_hz=440.0, waveform="square", attack_ms=0.0, decay_ms=0.0)]
    elif profile == "staircase":
        ivs = []
        for i, db in enumerate(range(-48, 3, 3)):
            ivs.append(AudioInterval(float(i * 2), float((i + 1) * 2), level_db=float(db), frequency_hz=440.0))
    elif profile == "custom":
        if not intervals:
            raise ValueError("custom profile requires intervals argument")
        ivs = intervals
    else:
        raise ValueError(f"Unknown audio profile: {profile}")

    wav_target = out if format == "wav" else out.with_suffix(".tmp.wav")
    wav_path = generate_calibrated_wav(
        output_path=wav_target,
        intervals=ivs,
        sample_rate=sample_rate,
        overwrite=True,
    )

    if format == "m4a":
        m4a_path = transcode_to_m4a(wav_path, out)
        if wav_target.exists():
            wav_target.unlink()
        return m4a_path

    return wav_path


def main():
    parser = argparse.ArgumentParser(description="Generate calibrated synthetic audio spike waveforms.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Destination file (.wav or .m4a)")
    parser.add_argument(
        "--profile",
        "-p",
        type=str,
        default="speed_scream_standard",
        choices=["speed_scream_standard", "pure_silence", "clipped_square", "staircase"],
    )
    parser.add_argument("--format", "-f", type=str, default="wav", choices=["wav", "m4a"])
    parser.add_argument("--rate", "-r", type=int, default=48000)

    args = parser.parse_args()
    out = generate_audio_spikes(
        output_path=args.output,
        profile=args.profile,
        format=args.format,
        sample_rate=args.rate,
    )
    print(f"Generated calibrated audio: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
