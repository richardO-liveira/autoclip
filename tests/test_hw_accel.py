"""Tests for hardware encoder discovery, CLI flag generation, and render fallback."""

import subprocess

import pytest

from src.core.config import discover_ffmpeg
from src.core.models import ClipCandidate, CreatorPreset, LayoutMode
from src.video_engine import hw_accel
from src.video_engine.renderer import VideoRenderEngine


def test_build_video_encoder_args():
    nvenc = hw_accel.build_video_encoder_args("h264_nvenc")
    assert nvenc[:2] == ["-c:v", "h264_nvenc"]
    assert "yuv420p" in nvenc

    amf = hw_accel.build_video_encoder_args("h264_amf")
    assert amf[:2] == ["-c:v", "h264_amf"]

    qsv = hw_accel.build_video_encoder_args("h264_qsv")
    assert qsv[:2] == ["-c:v", "h264_qsv"]

    cpu = hw_accel.build_video_encoder_args("libx264", threads=0)
    assert cpu[:2] == ["-c:v", "libx264"]
    t_idx = cpu.index("-threads")
    assert cpu[t_idx + 1] == "1"


def test_discover_hw_encoders_caches_and_clears(monkeypatch):
    hw_accel.clear_encoder_cache()
    probe_calls = []

    monkeypatch.setattr(hw_accel, "discover_ffmpeg", lambda _p=None: ("fake-ffmpeg", None))

    def fake_probe(ffmpeg_bin, encoder, timeout=5):
        probe_calls.append((ffmpeg_bin, encoder))
        return encoder == "h264_nvenc"

    monkeypatch.setattr(hw_accel, "_probe_single_encoder", fake_probe)

    first = hw_accel.discover_hw_encoders()
    assert first == {
        "available": ["h264_nvenc", "libx264"],
        "recommended": "h264_nvenc",
        "gpu_accelerated": True,
    }
    assert len(probe_calls) == len(hw_accel.HW_ENCODERS)

    # Cached response should not re-probe
    second = hw_accel.discover_hw_encoders()
    assert second == first
    assert len(probe_calls) == len(hw_accel.HW_ENCODERS)

    # Mutating returned list must not corrupt cache
    second["available"].append("tampered")
    third = hw_accel.discover_hw_encoders()
    assert "tampered" not in third["available"]

    hw_accel.clear_encoder_cache()
    hw_accel.discover_hw_encoders()
    assert len(probe_calls) == len(hw_accel.HW_ENCODERS) * 2
    hw_accel.clear_encoder_cache()


def test_resolve_encoder_args_auto_and_fallback(monkeypatch):
    def fake_discover(ffmpeg_path=None, force_refresh=False):
        return {
            "available": ["h264_amf", "libx264"],
            "recommended": "h264_amf",
            "gpu_accelerated": True,
        }

    monkeypatch.setattr(hw_accel, "discover_hw_encoders", fake_discover)

    enc, args = hw_accel.resolve_encoder_args("auto", threads=4)
    assert enc == "h264_amf"
    assert args[:2] == ["-c:v", "h264_amf"]

    enc_explicit, _ = hw_accel.resolve_encoder_args("h264_amf", threads=4)
    assert enc_explicit == "h264_amf"

    enc_missing, args_missing = hw_accel.resolve_encoder_args("h264_qsv", threads=3)
    assert enc_missing == "libx264"
    assert args_missing[:2] == ["-c:v", "libx264"]

    enc_bogus, _ = hw_accel.resolve_encoder_args("unknown_enc", threads=2)
    assert enc_bogus == "h264_amf"

    # Explicit libx264 should bypass discovery
    monkeypatch.setattr(
        hw_accel,
        "discover_hw_encoders",
        lambda *a, **kw: pytest.fail("discover_hw_encoders should not run for libx264"),
    )
    enc_cpu, args_cpu = hw_accel.resolve_encoder_args("libx264", threads=2)
    assert enc_cpu == "libx264"
    assert "-threads" in args_cpu


def test_renderer_falls_back_to_libx264_on_hw_failure(tmp_path, monkeypatch):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin, "FFmpeg must be available for render fallback test"

    src_mp4 = tmp_path / "source.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "2.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda preferred="auto", threads=2, ffmpeg_path=None: (
            "h264_nvenc",
            hw_accel.build_video_encoder_args("h264_nvenc"),
        ),
    )

    recorded_cmds = []
    real_run = VideoRenderEngine._run_ffmpeg_subprocess

    def spy_run(*, cmd, work_dir, total_duration, clip_id, tmp_out):
        recorded_cmds.append(list(cmd))
        if len(recorded_cmds) == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "Simulated NVENC init error")
        return real_run(
            cmd=cmd,
            work_dir=work_dir,
            total_duration=total_duration,
            clip_id=clip_id,
            tmp_out=tmp_out,
        )

    monkeypatch.setattr(VideoRenderEngine, "_run_ffmpeg_subprocess", staticmethod(spy_run))

    engine = VideoRenderEngine(
        threads=2,
        ffmpeg_path=ffmpeg_bin,
        encoder="h264_nvenc",
        enable_face_tracking=False,
    )
    preset = CreatorPreset(
        creator_id="fallback_test",
        name="Fallback Test",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        enable_cold_open=False,
        auto_face_tracking=False,
    )
    clip = ClipCandidate(
        clip_id="clip_hw_fb",
        start_time=0.0,
        end_time=1.8,
        virality_score=80.0,
        hook_strength=0.6,
    )
    out_mp4 = tmp_path / "out" / "fallback.mp4"
    result = engine.render_clip(src_mp4, clip, [], preset, out_mp4, temp_dir=tmp_path / "work")

    assert len(recorded_cmds) == 2
    assert "h264_nvenc" in recorded_cmds[0]
    assert "libx264" in recorded_cmds[1]
    assert result.is_valid is True
    assert result.output_path.is_file()
    assert result.output_path.stat().st_size > 0
    assert result.metrics["encoder_used"] == "libx264"
    assert result.metrics["hw_fallback"] is True
