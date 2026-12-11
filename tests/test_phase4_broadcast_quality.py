"""Phase 4 verification suite: 1px anti-jitter, Lanczos + CAS/unsharp, small webcam protection,
studio polish, BT.709 / NVENC AQ, and persistent VisionAnalysis JSON cache."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from src.analyzers.face_tracker import (
    CropKeyframe,
    FaceBox,
    VisionAnalysis,
    build_crop_track,
    write_sendcmd_script,
)
from src.analyzers.webcam_detector import WebcamOverlayBox
from src.core.config import discover_ffmpeg
from src.core.models import (
    CameraStability,
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    LayoutMode,
    TrackingMode,
    TranscriptionWord,
)
from src.video_engine import hw_accel, renderer as renderer_mod
from src.video_engine.renderer import (
    VideoRenderEngine,
    _build_adaptive_sharpen_filter,
    _compute_adaptive_split_heights,
    build_corrected_split_filtergraph,
    build_dual_cam_split_filtergraph,
    build_irl_letterbox_blur_filtergraph,
    build_pip_overlay_filtergraph,
    build_single_vertical_filtergraph,
    clear_cas_filter_cache,
    probe_video_dimensions,
)


def test_phase4_1px_precision_sendcmd_and_yuv444p_dynamic_filtergraphs(tmp_path: Path) -> None:
    # 1. write_sendcmd_script defaults to even_step=False (1px smooth steps), w/h always even
    kfs = [
        CropKeyframe(0.0, 100, 10, 608, 720, is_cut=False),
        CropKeyframe(0.5, 115, 13, 608, 720, is_cut=False),
    ]
    cmd_1px = write_sendcmd_script(
        kfs,
        tmp_path / "track_1px.cmd",
        source_width=1920,
        source_height=1080,
    )
    assert cmd_1px is not None
    txt_1px = cmd_1px.read_text(encoding="utf-8")
    assert "x 115" in txt_1px
    assert "y 13" in txt_1px
    # Intermediate interpolated steps should include odd coordinates (not only even)
    xs_in_cmd = [
        int(line.split(" x ")[1].split(",")[0])
        for line in txt_1px.splitlines()
        if " x " in line
    ]
    assert any(x % 2 == 1 for x in xs_in_cmd)

    # even_step=True keeps legacy even-only behavior
    cmd_even = write_sendcmd_script(
        kfs,
        tmp_path / "track_even.cmd",
        source_width=1920,
        source_height=1080,
        even_step=True,
    )
    assert cmd_even is not None
    xs_even = [
        int(line.split(" x ")[1].split(",")[0])
        for line in cmd_even.read_text(encoding="utf-8").splitlines()
        if " x " in line
    ]
    assert all(x % 2 == 0 for x in xs_even)

    # 2. build_crop_track(even_step=False) emits 1px-precise x/y while keeping even width/height
    samples = [
        (0.0, [FaceBox(0.30, 0.25, 0.42, 0.55, score=0.95)]),
        (0.5, [FaceBox(0.305, 0.25, 0.425, 0.55, score=0.95)]),
        (1.0, [FaceBox(0.312, 0.25, 0.432, 0.55, score=0.95)]),
    ]
    kfs_1px = build_crop_track(
        sampled_faces=samples,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        even_step=False,
    )
    assert all(kf.width % 2 == 0 and kf.height % 2 == 0 for kf in kfs_1px)

    # 3. Dynamic filtergraphs wrap sendcmd+crop in yuv444p -> yuv420p; static ones do not
    fg_dyn = build_single_vertical_filtergraph(
        1920, 1080, crop_box=(655, 0, 608, 1080), track_cmd_filename="dyn.cmd"
    )
    assert "format=yuv444p,sendcmd=f='dyn.cmd',crop@track=w=608:h=1080:x=655:y=0" in fg_dyn
    assert "format=yuv420p" in fg_dyn

    fg_stat = build_single_vertical_filtergraph(1920, 1080, crop_box=(655, 0, 608, 1080))
    assert "format=yuv444p" not in fg_stat

    fg_split_dyn = build_corrected_split_filtergraph(
        1920, 1080, top_crop=(1441, 601, 478, 478), track_cmd_filename="top.cmd"
    )
    assert "format=yuv444p,sendcmd=f='top.cmd',crop@track=w=478:h=478:x=1441:y=601" in fg_split_dyn
    assert "format=yuv420p" in fg_split_dyn

    fg_pip_dyn = build_pip_overlay_filtergraph(
        1920, 1080, cam_crop=(1401, 61, 400, 300), track_cmd_filename="pip.cmd"
    )
    assert "format=yuv444p,sendcmd=f='pip.cmd',crop@track=w=400:h=300:x=1401:y=61" in fg_pip_dyn
    assert "format=yuv420p" in fg_pip_dyn

    fg_dual_dyn = build_dual_cam_split_filtergraph(
        1920,
        1080,
        cam1_crop=(41, 121, 614, 486),
        cam2_crop=(1191, 121, 614, 486),
        track_cmd_cam1="c1.cmd",
        track_cmd_cam2="c2.cmd",
    )
    assert "format=yuv444p,sendcmd=f='c1.cmd',crop@track_cam1=w=614:h=486:x=41:y=121" in fg_dual_dyn
    assert "format=yuv444p,sendcmd=f='c2.cmd',crop@track_cam2=w=614:h=486:x=1191:y=121" in fg_dual_dyn
    assert fg_dual_dyn.count("format=yuv420p") == 2


def test_phase4_lanczos_and_adaptive_sharpen_with_cas_and_unsharp_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_cas_filter_cache()

    # Probe with CAS supported (cached after first call)
    probe_calls = {"n": 0}

    def _fake_run_cas(cmd, **_kw):
        probe_calls["n"] += 1
        return SimpleNamespace(returncode=0, stdout=" TS cas               V->V       Contrast Adaptive Sharpen.\n")

    monkeypatch.setattr(renderer_mod.subprocess, "run", _fake_run_cas)

    assert _build_adaptive_sharpen_filter(1080, 1920, 1080, 1920, ffmpeg_bin="ff-cas") == ""
    assert _build_adaptive_sharpen_filter(1000, 1800, 1080, 1920, ffmpeg_bin="ff-cas") == ""
    s_mid = _build_adaptive_sharpen_filter(608, 1080, 1080, 1920, ffmpeg_bin="ff-cas")
    assert s_mid.startswith("cas=strength=")
    val_mid = float(s_mid.split("=")[-1])
    assert 0.18 <= val_mid <= 0.42

    s_high = _build_adaptive_sharpen_filter(300, 300, 1080, 1080, ffmpeg_bin="ff-cas")
    assert s_high == "cas=strength=0.42"
    assert probe_calls["n"] == 1  # cached

    # Fallback to unsharp when FFmpeg lacks `cas`
    clear_cas_filter_cache()
    monkeypatch.setattr(
        renderer_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=" TS unsharp           V->V       Sharpen\n"),
    )
    u_mid = _build_adaptive_sharpen_filter(608, 1080, 1080, 1920, ffmpeg_bin="ff-nocas")
    assert u_mid.startswith("unsharp=3:3:")
    assert u_mid.endswith(":3:3:0.0")
    amt = float(u_mid.split(":")[2])
    assert 0.25 <= amt <= 0.50
    clear_cas_filter_cache()

    # All 5 filtergraph builders use Lanczos broadcast flags
    lanczos_flag = "flags=lanczos+accurate_rnd+full_chroma_int"
    assert lanczos_flag in build_single_vertical_filtergraph(1920, 1080)
    assert lanczos_flag in build_corrected_split_filtergraph(1920, 1080)
    assert lanczos_flag in build_dual_cam_split_filtergraph(1920, 1080)
    assert lanczos_flag in build_pip_overlay_filtergraph(1920, 1080)
    assert lanczos_flag in build_irl_letterbox_blur_filtergraph(1920, 1080)


def test_phase4_small_webcam_anti_pixelation_and_studio_polish() -> None:
    # Small webcam (< 360px wide) shrinks facecam_h to 540..680 and expands gameplay_h
    fc_h, gp_h = _compute_adaptive_split_heights(220, 160)
    assert 540 <= fc_h <= 680
    assert fc_h % 2 == 0 and gp_h % 2 == 0
    assert fc_h + gp_h == 1920

    fg_small_split = build_corrected_split_filtergraph(
        1920, 1080, top_crop=(1680, 40, 220, 160)
    )
    # User camera_crop preserved intact
    assert "crop=w=220:h=160:x=1680:y=40" in fg_small_split
    assert f"scale=1080:{fc_h}:force_original_aspect_ratio=increase" in fg_small_split
    assert f"scale=1080:{gp_h}:" in fg_small_split
    assert f"drawbox=x=0:y={fc_h - 2}:w=1080:h=4:color=#0D0F14:t=fill" in fg_small_split

    # Normal webcam keeps 720 / 1200 + 4px studio divider
    fg_norm_split = build_corrected_split_filtergraph(1920, 1080, top_crop=(1440, 600, 480, 480))
    assert "scale=1080:720:force_original_aspect_ratio=increase" in fg_norm_split
    assert "drawbox=x=0:y=718:w=1080:h=4:color=#0D0F14:t=fill" in fg_norm_split

    # PiP small webcam reduces pip_w below 400 and adds subtle studio border + clean gblur bg
    fg_small_pip = build_pip_overlay_filtergraph(1920, 1080, cam_crop=(1700, 20, 180, 140))
    assert "scale=324:-2:flags=lanczos+accurate_rnd+full_chroma_int" in fg_small_pip
    assert "drawbox=x=0:y=0:w=iw:h=ih:color=#0D0F14@0.85:t=3" in fg_small_pip
    assert "scale=360:640:flags=bilinear,gblur=sigma=18" in fg_small_pip
    assert "eq=brightness=-0.12:saturation=0.92" in fg_small_pip
    assert "boxblur" not in fg_small_pip

    # Dual-cam 50/50 & 2+1 dividers
    fg_dual_5050 = build_dual_cam_split_filtergraph(1920, 1080)
    assert "drawbox=x=0:y=958:w=1080:h=4:color=#0D0F14:t=fill" in fg_dual_5050

    fg_dual_2p1 = build_dual_cam_split_filtergraph(
        1920, 1080, gameplay_crop=(480, 0, 960, 1080)
    )
    assert "drawbox=x=538:y=0:w=4:h=720:color=#0D0F14:t=fill" in fg_dual_2p1
    assert "drawbox=x=0:y=718:w=1080:h=4:color=#0D0F14:t=fill" in fg_dual_2p1


def test_phase4_bt709_and_nvenc_aq_probe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    hw_accel.clear_encoder_cache()

    for enc in ("h264_nvenc", "h264_amf", "h264_qsv", "libx264"):
        args = hw_accel.build_video_encoder_args(enc)
        assert "-profile:v" in args and args[args.index("-profile:v") + 1] == "high"
        assert "-colorspace" in args and args[args.index("-colorspace") + 1] == "bt709"
        assert "-color_primaries" in args and args[args.index("-color_primaries") + 1] == "bt709"
        assert "-color_trc" in args and args[args.index("-color_trc") + 1] == "bt709"

    nvenc_aq = hw_accel.build_video_encoder_args("h264_nvenc", nvenc_aq=True)
    assert "-spatial-aq" in nvenc_aq and "-temporal-aq" in nvenc_aq
    nvenc_no_aq = hw_accel.build_video_encoder_args("h264_nvenc", nvenc_aq=False)
    assert "-spatial-aq" not in nvenc_no_aq and "-temporal-aq" not in nvenc_no_aq

    # Simulate driver rejecting -spatial-aq/-temporal-aq -> probe falls back cleanly to NVENC without AQ
    probe_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd, **_kw):
        probe_cmds.append(list(cmd))
        if "h264_nvenc" in cmd and "-spatial-aq" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="Unrecognized option 'spatial-aq'")
        if "h264_nvenc" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unavailable")

    monkeypatch.setattr(hw_accel, "discover_ffmpeg", lambda _p=None: ("fake-ffmpeg-noaq", None))
    monkeypatch.setattr(hw_accel.subprocess, "run", _fake_subproc_run)

    chosen, resolved_args = hw_accel.resolve_encoder_args("auto")
    assert chosen == "h264_nvenc"
    assert "-spatial-aq" not in resolved_args
    assert "-temporal-aq" not in resolved_args
    assert "-colorspace" in resolved_args
    assert any("-spatial-aq" in c for c in probe_cmds)
    hw_accel.clear_encoder_cache()

    # _build_ffmpeg_cmd guarantees BT.709 + high profile even when custom encoder args omit them
    cmd = VideoRenderEngine._build_ffmpeg_cmd(
        ffmpeg_cmd="ffmpeg",
        input_args=["-i", "in.mp4"],
        full_filtergraph="[0:V]scale=1080:1920[vout]",
        has_audio=False,
        video_enc_args=["-c:v", "libx264"],
        output_file=Path("out.mp4"),
    )
    assert "-profile:v" in cmd and "bt709" in cmd


def test_phase4_vision_cache_hit_rerender_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"video-bytes-v1")

    analyze_calls = {"n": 0}
    sample_vis = VisionAnalysis(
        scene_cuts=[],
        keyframes=[
            CropKeyframe(0.0, 100, 0, 608, 1080, False),
            CropKeyframe(1.0, 201, 0, 608, 1080, False),
        ],
        faces_detected_count=2,
        sampled_faces=[
            (0.0, [FaceBox(0.20, 0.25, 0.30, 0.55, score=0.95, landmarks=((0.23, 0.35), (0.27, 0.35), (0.25, 0.41), (0.23, 0.47), (0.27, 0.47)), track_id=1)]),
            (1.0, [FaceBox(0.32, 0.25, 0.42, 0.55, score=0.95, landmarks=((0.35, 0.35), (0.39, 0.35), (0.37, 0.41), (0.35, 0.47), (0.39, 0.47)), track_id=1)]),
        ],
        webcam_boxes=[WebcamOverlayBox(0.02, 0.02, 0.24, 0.32, confidence=0.9, corner="top_left")],
        primary_embedding=[0.5, 0.5, 0.5, 0.5],
        sampled_motion_centers=[(0.0, (0.25, 0.40)), (1.0, (0.37, 0.40))],
        audio_energy_curve=[(0.0, 0.2), (1.0, 0.8)],
    )

    def _fake_analyze(**kwargs):
        analyze_calls["n"] += 1
        return sample_vis

    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", _fake_analyze)
    monkeypatch.setattr(renderer_mod, "_probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr(renderer_mod, "discover_ffmpeg", lambda *a, **kw: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(renderer_mod, "resolve_encoder_args", lambda **kw: ("libx264", hw_accel.build_video_encoder_args("libx264")))

    engine = VideoRenderEngine(encoder="libx264", enable_face_tracking=True)
    monkeypatch.setattr(
        engine,
        "_exec_ffmpeg",
        lambda cmd, work_dir, total_duration, clip_id, tmp_out: (
            tmp_out.write_bytes(b"ok"),
            subprocess.CompletedProcess(cmd, 0, "", ""),
        )[1],
    )

    work_dir = tmp_path / "work"
    clip = ClipCandidate(clip_id="cache_clip_1", start_time=0.0, end_time=4.0, virality_score=90.0)
    preset = CreatorPreset(
        creator_id="p_cache",
        name="Cache Test",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        auto_face_tracking=True,
        enable_cold_open=False,
        scene_adaptive_layout=False,
        auto_relocate_webcam=False,
    )

    # 1st render: cache miss -> runs ONNX vision once and persists JSON (surviving cleanup_temp=True)
    res1 = engine.render_clip(
        src_mp4,
        clip,
        [TranscriptionWord(word="oi", start=0.1, end=0.5)],
        preset,
        tmp_path / "out1.mp4",
        temp_dir=work_dir,
        cleanup_temp=True,
    )
    assert analyze_calls["n"] == 1
    assert res1.metrics["vision_cache_hit"] is False
    cache_file = work_dir / "vision_cache" / "cache_clip_1_main.vision.json"
    assert cache_file.is_file()

    # 2nd render (NLE re-render with updated MarginV + camera_stability): cache HIT, 0 ONNX calls
    res2 = engine.render_clip(
        src_mp4,
        clip,
        [TranscriptionWord(word="oi", start=0.1, end=0.5)],
        preset,
        tmp_path / "out2.mp4",
        temp_dir=work_dir,
        render_override=ClipRenderOverride(
            subtitle_margin_v=380,
            camera_stability=CameraStability.DYNAMIC,
        ),
        cleanup_temp=True,
    )
    assert analyze_calls["n"] == 1
    assert res2.metrics["vision_cache_hit"] is True

    # 3rd render after source video file changes -> cache invalidated, runs ONNX again
    src_mp4.write_bytes(b"video-bytes-v2-modified")
    res3 = engine.render_clip(
        src_mp4,
        clip,
        [TranscriptionWord(word="oi", start=0.1, end=0.5)],
        preset,
        tmp_path / "out3.mp4",
        temp_dir=work_dir,
        cleanup_temp=True,
    )
    assert analyze_calls["n"] == 2
    assert res3.metrics["vision_cache_hit"] is False


@pytest.mark.parametrize(
    "layout_mode,extra",
    [
        (LayoutMode.SPLIT_SCREEN_PRESET, {"camera_crop": CropBox(x=1600, y=40, width=240, height=180)}),
        (LayoutMode.DUAL_CAM_SPLIT, {"camera_crop": CropBox(x=40, y=100, width=500, height=400), "camera_2_crop": CropBox(x=1360, y=100, width=500, height=400)}),
        (LayoutMode.PIP_OVERLAY, {"camera_crop": CropBox(x=1650, y=40, width=220, height=160)}),
        (LayoutMode.IRL_LETTERBOX_BLUR, {}),
    ],
)
def test_phase4_real_ffmpeg_render_exact_1080x1920_and_bt709(
    tmp_path: Path,
    layout_mode: LayoutMode,
    extra: dict,
) -> None:
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    src_mp4 = tmp_path / "src_real.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "1.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    out_mp4 = tmp_path / f"out_{layout_mode.value}.mp4"
    preset = CreatorPreset(
        creator_id=f"p_{layout_mode.value}",
        name="Phase 4 Real",
        layout_mode=layout_mode,
        tracking_mode=TrackingMode.STATIC,
        auto_face_tracking=False,
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
        enable_cold_open=False,
        **extra,
    )
    clip = ClipCandidate(clip_id=f"real_{layout_mode.value}", start_time=0.0, end_time=1.0)
    engine = VideoRenderEngine(
        threads=2,
        ffmpeg_path=ffmpeg_bin,
        encoder="libx264",
        enable_face_tracking=False,
    )
    res = engine.render_clip(src_mp4, clip, [], preset, out_mp4, temp_dir=tmp_path / f"w_{layout_mode.value}")
    assert res.is_valid is True
    assert probe_video_dimensions(out_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)

    probe = subprocess.run(
        [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=color_space,color_primaries,color_transfer,profile",
            "-of", "json",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    v_stream = json.loads(probe.stdout)["streams"][0]
    assert v_stream["color_space"] == "bt709"
    assert v_stream["profile"] == "High"
