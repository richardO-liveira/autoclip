"""Tests for VideoRenderEngine crop scaling, layout modes, and ASS font rendering."""

import subprocess

from src.core.config import discover_ffmpeg
from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    CropBox,
    LayoutMode,
    TranscriptionWord,
)
from src.video_engine.renderer import (
    VideoRenderEngine,
    build_filtergraph,
    probe_video_dimensions,
    scale_preset_crop,
)


def test_scale_preset_crop_scales_to_720p_even():
    box = CropBox(x=1440, y=600, width=480, height=320)
    x, y, w, h = scale_preset_crop(box, 1280, 720)
    assert (x, y, w, h) == (960, 400, 320, 212)
    assert all(v % 2 == 0 for v in (x, y, w, h))


def test_build_filtergraph_split_and_single_modes():
    split_preset = CreatorPreset(
        creator_id="split_custom",
        name="Split Custom",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1200, y=500, width=600, height=400),
        gameplay_crop=CropBox(x=200, y=0, width=972, height=1080),
    )
    fg_split = build_filtergraph(split_preset, 1920, 1080)
    assert "crop=w=600:h=400:x=1200:y=500" in fg_split
    assert "crop=w=972:h=1080:x=200:y=0" in fg_split
    assert "vstack=inputs=2" in fg_split

    single_preset = CreatorPreset(
        creator_id="single_custom",
        name="Single",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        camera_crop=CropBox(x=656, y=0, width=608, height=1080),
    )
    fg_single = build_filtergraph(single_preset, 1920, 1080)
    assert "crop=w=608:h=1080:x=656:y=0" in fg_single
    assert "scale=1080:1920" in fg_single
    assert "vstack" not in fg_single


def test_render_clip_with_bundled_font_720p(isolated_app_env, tmp_path):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin

    src_video = tmp_path / "sample_720p.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=1280x720:rate=30",
            "-f", "lavfi",
            "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "3",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            str(src_video),
        ],
        check=True,
        capture_output=True,
    )

    preset = CreatorPreset(
        creator_id="single_720",
        name="Single 720p",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        camera_crop=CropBox(x=656, y=0, width=608, height=1080),
    )
    candidate = ClipCandidate(
        clip_id="clip_test_1",
        start_time=0.0,
        end_time=2.5,
        virality_score=88.0,
        hook_strength=0.9,
        suggested_title_overlay="TESTE PT-BR",
        caption_text="Legenda teste",
    )
    words = [
        TranscriptionWord(word="momento", start=0.2, end=0.9, probability=0.95),
        TranscriptionWord(word="insano", start=0.9, end=1.8, probability=0.96),
    ]

    out_mp4 = isolated_app_env["output_dir"] / "job_x" / "short_1.mp4"
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin)
    res = engine.render_clip(
        src_video,
        candidate,
        words,
        preset,
        out_mp4,
        temp_dir=tmp_path / "work",
    )

    assert res.is_valid is True
    assert res.output_path.is_file()
    assert res.file_size_bytes > 5000
    w, h = probe_video_dimensions(res.output_path, ffprobe_path=ffprobe_bin)
    assert (w, h) == (1080, 1920)


def test_render_split_screen_cold_open_and_silent_video(isolated_app_env, tmp_path):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin

    # 1. Split-screen with Cold Open teaser
    av_src = tmp_path / "split_av.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(av_src),
        ],
        check=True,
        capture_output=True,
    )
    split_preset = CreatorPreset(
        creator_id="split_cold",
        name="Split Cold Open",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1440, y=600, width=480, height=480),
        enable_cold_open=True,
    )
    cand_co = ClipCandidate(
        clip_id="clip_co_1",
        start_time=0.0,
        end_time=2.5,
        cold_open_start=3.0,
        cold_open_end=4.5,
        virality_score=92.0,
        hook_strength=0.95,
    )
    out_co = isolated_app_env["output_dir"] / "job_co" / "short_co.mp4"
    work_co = tmp_path / "work_co"
    words_co = [
        TranscriptionWord(word="Main", start=0.2, end=0.6),
        TranscriptionWord(word="clip", start=0.6, end=1.0),
        TranscriptionWord(word="Hook", start=3.1, end=3.6),
        TranscriptionWord(word="teaser", start=3.6, end=4.1),
    ]
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin)
    res_co = engine.render_clip(av_src, cand_co, words_co, split_preset, out_co, temp_dir=work_co)
    assert res_co.is_valid is True
    assert abs(res_co.duration_seconds - 4.0) < 0.05
    assert probe_video_dimensions(res_co.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)

    ass_lines = [
        ln for ln in (work_co / "clip_co_1_subs.ass").read_text(encoding="utf-8").splitlines()
        if ln.startswith("Dialogue:")
    ]
    assert len(ass_lines) == 4
    def _to_cs(ts: str) -> int:
        h, m, rest = ts.split(":")
        s, cs = rest.split(".")
        return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 100 + int(cs)
    spans = [(_to_cs(ln.split(",")[1]), _to_cs(ln.split(",")[2])) for ln in ass_lines]
    # First 2 events are Cold Open (< 150cs); next 2 are main clip (>= 150cs); zero overlaps
    assert spans[1][1] <= 150 <= spans[2][0]
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))

    # 2. Video-only (no audio track) should not crash on loudnorm
    silent_src = tmp_path / "silent_only.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-t", "3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(silent_src),
        ],
        check=True,
        capture_output=True,
    )
    single_preset = CreatorPreset(
        creator_id="single_silent",
        name="Silent Single",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        enable_cold_open=False,
    )
    cand_s = ClipCandidate(clip_id="clip_sil_1", start_time=0.0, end_time=2.0, virality_score=80.0, hook_strength=0.5)
    out_sil = isolated_app_env["output_dir"] / "job_sil" / "short_sil.mp4"
    res_sil = engine.render_clip(silent_src, cand_s, [], single_preset, out_sil, temp_dir=tmp_path / "work_sil")
    assert res_sil.is_valid is True
    assert probe_video_dimensions(res_sil.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)


def test_render_face_tracking_sendcmd_with_cold_open(isolated_app_env, tmp_path, monkeypatch):
    from src.analyzers.face_tracker import CropKeyframe, VisionAnalysis
    from src.core.config import discover_ffmpeg

    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    src_mp4 = tmp_path / "track_source.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "5.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    calls = []

    def fake_analyze(
        video_path,
        start_time,
        end_time,
        source_width,
        source_height,
        crop_width,
        crop_height,
        **kwargs,
    ):
        calls.append((start_time, end_time, crop_width, crop_height))
        max_x = max(0, source_width - crop_width)

        def clamp_x(val: int) -> int:
            return max(0, min(max_x, val)) & ~1

        if start_time == 0.0:
            return VisionAnalysis(
                scene_cuts=[],
                keyframes=[
                    CropKeyframe(0.0, clamp_x(40), 0, crop_width, crop_height, False),
                    CropKeyframe(0.5, clamp_x(220), 0, crop_width, crop_height, False),
                    CropKeyframe(1.0, clamp_x(420), 0, crop_width, crop_height, False),
                ],
                faces_detected_count=3,
            )
        return VisionAnalysis(
            scene_cuts=[1.2],
            keyframes=[
                CropKeyframe(0.0, clamp_x(120), 0, crop_width, crop_height, False),
                CropKeyframe(0.6, clamp_x(300), 0, crop_width, crop_height, False),
                CropKeyframe(1.2, clamp_x(600), 0, crop_width, crop_height, True),
            ],
            faces_detected_count=3,
        )

    monkeypatch.setattr("src.video_engine.renderer.analyze_video_segment_vision", fake_analyze)

    engine = VideoRenderEngine(
        threads=2,
        ffmpeg_path=ffmpeg_bin,
        encoder="libx264",
        enable_face_tracking=True,
    )
    preset = CreatorPreset(
        creator_id="track_co",
        name="Track Cold Open",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        enable_cold_open=True,
        auto_face_tracking=True,
    )
    cand = ClipCandidate(
        clip_id="clip_track_co",
        start_time=1.5,
        end_time=4.0,
        cold_open_start=0.0,
        cold_open_end=1.5,
        virality_score=90.0,
        hook_strength=0.95,
    )
    out_track = isolated_app_env["output_dir"] / "job_track" / "short_track.mp4"
    work_dir = tmp_path / "work_track_co"
    res = engine.render_clip(src_mp4, cand, [], preset, out_track, temp_dir=work_dir)

    assert len(calls) == 2
    assert res.is_valid is True
    assert res.metrics["face_tracking"] is True
    assert res.metrics["scene_cuts"] == 1
    assert probe_video_dimensions(res.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)

    cmd_files = list(work_dir.rglob("clip_track_co_track.cmd"))
    assert len(cmd_files) == 1
    cmd_text = cmd_files[0].read_text(encoding="utf-8")
    assert "0.000 [enter] crop@track x 40" in cmd_text
    assert "1.500 [enter] crop@track x 120" in cmd_text
    assert "2.700 [enter] crop@track x 600" in cmd_text


def test_default_preset_uses_split_screen_with_face_tracking_and_gameplay(isolated_app_env):
    from src.core.presets import load_preset

    preset = load_preset("default")
    assert preset.profile_version == 2
    assert preset.layout_mode == LayoutMode.AUTO_ADAPTIVE
    assert preset.should_use_face_tracking() is True

    explicit_split = preset.model_copy(
        update={
            "layout_mode": LayoutMode.SPLIT_SCREEN_PRESET,
        }
    )
    fg = build_filtergraph(explicit_split, 1920, 1080, track_cmd_filename="track.cmd")
    assert "sendcmd" in fg
    assert "[top]" in fg
    assert "[bot]" in fg
    assert "vstack=inputs=2" in fg


def test_render_clip_default_preset_clamps_webcam_and_avoids_gameplay_overlap(
    isolated_app_env, tmp_path, monkeypatch
):
    from src.analyzers.face_tracker import FaceBox, VisionAnalysis
    from src.analyzers.webcam_detector import WebcamOverlayBox, _crop_intersection_ratio

    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    src_mp4 = tmp_path / "src_1080p_sim.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "2.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    # Top-right corner webcam (~280x186 at 1280x720 -> ~420x280 at 1920x1080)
    wb = WebcamOverlayBox(x1=0.76, y1=0.02, x2=0.98, y2=0.28, confidence=0.95, corner="top_right")
    sampled_faces = [
        (0.0, [FaceBox(x1=0.83, y1=0.06, x2=0.91, y2=0.20, score=0.95, is_webcam_box=True)]),
        (0.8, [FaceBox(x1=0.84, y1=0.06, x2=0.92, y2=0.20, score=0.95, is_webcam_box=True)]),
        (1.6, [FaceBox(x1=0.85, y1=0.07, x2=0.93, y2=0.21, score=0.95, is_webcam_box=True)]),
    ]
    vis = VisionAnalysis(
        keyframes=[],
        scene_cuts=[],
        sampled_faces=sampled_faces,
        webcam_boxes=[wb],
        faces_detected_count=3,
    )

    import src.video_engine.renderer as renderer_mod
    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", lambda **kwargs: vis)

    preset = CreatorPreset(
        creator_id="default_sim",
        name="Default Sim",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        auto_face_tracking=True,
        camera_crop=None,
        gameplay_crop=None,
        enable_cold_open=False,
    )

    work_dir = tmp_path / "work_default_sim"
    work_dir.mkdir(parents=True, exist_ok=True)
    engine = VideoRenderEngine(
        threads=2,
        ffmpeg_path=ffmpeg_bin,
        encoder="libx264",
        enable_face_tracking=True,
    )

    # 1. Verify _build_intervals_for_vis produces webcam-clamped top tracking & 0-overlap gameplay
    segs = engine._build_intervals_for_vis(
        vis=vis,
        seg_duration=2.0,
        offset_base=0.0,
        source_w=1280,
        source_h=720,
        preset=preset,
        work_dir=work_dir,
        clip_id="clip_def_1",
        seg_prefix="sc",
    )
    assert len(segs) == 1
    seg = segs[0]
    assert seg.decision.camera_crop is not None
    assert seg.decision.gameplay_crop is not None
    assert _crop_intersection_ratio(seg.decision.camera_crop, seg.decision.gameplay_crop) == 0.0
    assert seg.track_cmd_filename is None
    assert seg.initial_crop_override is not None

    wb_720 = wb.to_crop_box(1280, 720)
    ix, iy, iw, ih = seg.initial_crop_override
    assert ix >= wb_720.x and iy >= wb_720.y
    assert ix + iw <= wb_720.x + wb_720.width
    assert iy + ih <= wb_720.y + wb_720.height

    # 2. End-to-end FFmpeg render succeeds cleanly
    cand = ClipCandidate(
        clip_id="clip_def_e2e",
        start_time=0.0,
        end_time=2.0,
        virality_score=90.0,
        hook_strength=0.9,
    )
    out_mp4 = isolated_app_env["output_dir"] / "job_def" / "short_def.mp4"
    res = engine.render_clip(src_mp4, cand, [], preset, out_mp4, temp_dir=work_dir)
    assert res.is_valid is True
    assert probe_video_dimensions(res.output_path, ffprobe_path=ffprobe_bin) == (1080, 1920)


def test_single_segment_sendcmd_filter_name_moves_crop_in_ffmpeg(
    isolated_app_env, tmp_path, monkeypatch
):
    from src.analyzers.face_tracker import FaceBox, VisionAnalysis
    from src.analyzers.webcam_detector import WebcamOverlayBox

    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    # Left half of top-right webcam is black (Y=16), right half is white (Y=235)
    # 1280x720 source; webcam at x=640..1280, y=0..360 (normalized x1=0.50, y1=0.0, x2=1.0, y2=0.50)
    # Left half of webcam: x=640..960 (black); right half: x=960..1280 (white)
    src_mp4 = tmp_path / "split_bw_cam.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=25:d=2.0",
            "-vf", "drawbox=x=960:y=0:w=320:h=360:color=white:t=fill",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    wb = WebcamOverlayBox(x1=0.50, y1=0.0, x2=1.0, y2=0.50, confidence=0.95, corner="top_right")
    sampled_faces = [
        (0.0, [FaceBox(x1=0.56, y1=0.10, x2=0.66, y2=0.32, score=0.95, is_webcam_box=True)]),
        (0.5, [FaceBox(x1=0.86, y1=0.10, x2=0.96, y2=0.32, score=0.95, is_webcam_box=True)]),
        (0.8, [FaceBox(x1=0.86, y1=0.10, x2=0.96, y2=0.32, score=0.95, is_webcam_box=True)]),
        (1.1, [FaceBox(x1=0.86, y1=0.10, x2=0.96, y2=0.32, score=0.95, is_webcam_box=True)]),
        (1.4, [FaceBox(x1=0.86, y1=0.10, x2=0.96, y2=0.32, score=0.95, is_webcam_box=True)]),
        (1.7, [FaceBox(x1=0.86, y1=0.10, x2=0.96, y2=0.32, score=0.95, is_webcam_box=True)]),
    ]
    vis = VisionAnalysis(
        keyframes=[],
        scene_cuts=[],
        sampled_faces=sampled_faces,
        webcam_boxes=[wb],
        faces_detected_count=3,
    )
    import src.video_engine.renderer as renderer_mod
    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", lambda **kwargs: vis)

    preset = CreatorPreset(
        creator_id="sendcmd_move",
        name="Sendcmd Move",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        auto_face_tracking=True,
        camera_crop=None,
        gameplay_crop=None,
        enable_cold_open=False,
    )
    cand = ClipCandidate(
        clip_id="clip_move_1",
        start_time=0.0,
        end_time=2.0,
        virality_score=90.0,
        hook_strength=0.9,
    )
    work_dir = tmp_path / "work_move"
    out_mp4 = isolated_app_env["output_dir"] / "job_move" / "short_move.mp4"
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin, encoder="libx264", enable_face_tracking=True)
    res = engine.render_clip(src_mp4, cand, [], preset, out_mp4, temp_dir=work_dir)
    assert res.is_valid is True

    # Verify .cmd target matches crop@track_sc_0
    cmd_files = list(work_dir.glob("*.cmd"))
    assert any("crop@track_sc_0" in p.read_text(encoding="utf-8") for p in cmd_files)

    # Probe frame luminance at t=0.1s (should be dark/left) vs t=1.6s (should be bright/right)
    def _top_luma_at(ts: float) -> float:
        p = subprocess.run(
            [
                ffmpeg_bin, "-nostdin", "-ss", f"{ts:.2f}", "-i", str(out_mp4),
                "-vframes", "1", "-vf", "crop=1080:720:0:0,signalstats", "-f", "null", "-",
            ],
            capture_output=True, text=True, check=True,
        )
        for line in p.stderr.splitlines():
            if "YAVG" in line:
                return float(line.split("YAVG:")[-1].strip().split()[0])
        # Fallback: extract via metadata print
        p2 = subprocess.run(
            [
                ffmpeg_bin, "-nostdin", "-ss", f"{ts:.2f}", "-i", str(out_mp4),
                "-vframes", "1", "-vf", "crop=1080:720:0:0,signalstats,metadata=print:file=-",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, check=True,
        )
        for line in p2.stdout.splitlines():
            if "lavfi.signalstats.YAVG=" in line:
                return float(line.split("=")[-1].strip())
        raise AssertionError("YAVG not found")

    y_early = _top_luma_at(0.10)
    y_late = _top_luma_at(1.70)
    assert y_early < 60.0, f"Expected dark top panel at t=0.10, got YAVG={y_early}"
    assert y_late > 160.0 and (y_late - y_early) > 120.0, (
        f"Expected bright top panel at t=1.70 after sendcmd move, got YAVG={y_late} (early={y_early})"
    )


def test_multisegment_filtergraph_relocates_gameplay_when_segment_has_no_faces():
    from src.analyzers.webcam_detector import SceneCropDecision, WebcamOverlayBox
    from src.video_engine.renderer import SceneRenderSegment

    engine = VideoRenderEngine(threads=2)
    base_preset = CreatorPreset(
        creator_id="ms_gp",
        name="MS GP",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1380, y=40, width=480, height=340),
        gameplay_crop=None,
        auto_relocate_webcam=True,
    )
    wb = WebcamOverlayBox(x1=0.71875, y1=0.037, x2=0.96875, y2=0.352, confidence=0.95, corner="top_right")
    seg0 = SceneRenderSegment(
        start_rel=0.0,
        end_rel=2.0,
        decision=SceneCropDecision(
            layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
            camera_crop=CropBox(x=1380, y=40, width=480, height=340),
            gameplay_crop=CropBox(x=408, y=0, width=972, height=1080),
        ),
    )
    # Segment 1 has no detected faces -> resolve_scene_crops returns gameplay_crop=None
    seg1 = SceneRenderSegment(
        start_rel=2.0,
        end_rel=4.0,
        decision=SceneCropDecision(
            layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
            camera_crop=CropBox(x=1380, y=40, width=480, height=340),
            gameplay_crop=None,
        ),
    )
    fg, _ = engine.build_multisegment_filtergraph(
        [seg0, seg1], base_preset, 1920, 1080, has_audio=False, webcam_boxes=[wb]
    )
    # Neither segment may fall back to centered x=474 (which overlaps x=1380..1860)
    assert "x=474:y=0" not in fg


def test_render_clip_cleanup_temp_with_temp_dir_and_long_cold_open(isolated_app_env, tmp_path, monkeypatch):
    from types import SimpleNamespace

    src_video = tmp_path / "long_source.mp4"
    src_video.write_bytes(b"fake-source")

    monkeypatch.setattr("src.video_engine.renderer.discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        "src.video_engine.renderer._probe_media_stream_and_duration",
        lambda *_a, **_kw: (1920, 1080, True, 240.0),
    )
    monkeypatch.setattr(
        "src.video_engine.renderer.resolve_encoder_args",
        lambda **_kw: ("libx264", ["-c:v", "libx264"]),
    )

    seen_cmds = []

    def _fake_run(cmd, work_dir, total_duration, clip_id, tmp_out):
        seen_cmds.append((list(cmd), total_duration))
        tmp_out.write_bytes(b"rendered-mp4")
        return SimpleNamespace(returncode=0, stderr="")

    engine = VideoRenderEngine(enable_face_tracking=False, encoder="libx264")
    monkeypatch.setattr(engine, "_run_ffmpeg_subprocess", _fake_run)

    # 1. Cold Open allowed for 90s clip + 3s teaser when duration_target max is 120s (93s > 65s)
    #    and temp_files cleaned up even when temp_dir is passed when cleanup_temp=True.
    long_preset = CreatorPreset(
        creator_id="long_co",
        name="Long Cold Open",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        duration_target=(60.0, 120.0),
        enable_cold_open=True,
    )
    long_clip = ClipCandidate(
        clip_id="long_co_1",
        start_time=20.0,
        end_time=110.0,
        cold_open_start=5.0,
        cold_open_end=8.0,
        virality_score=90.0,
    )
    words = [TranscriptionWord(word="Oi", start=20.5, end=21.0, probability=0.95)]
    work_dir = tmp_path / "work_clean"
    out_mp4 = tmp_path / "out" / "long_co_1.mp4"

    res = engine.render_clip(
        source_video_path=src_video,
        clip=long_clip,
        words=words,
        preset=long_preset,
        output_path=out_mp4,
        temp_dir=work_dir,
        cleanup_temp=True,
    )
    assert res.is_valid is True
    assert res.duration_seconds == 93.0
    assert seen_cmds[0][1] == 93.0
    assert seen_cmds[0][0].count("-i") == 2
    assert list(work_dir.glob("*.ass")) == []
    assert list(work_dir.glob("*.cmd")) == []
    assert list(out_mp4.parent.glob("*.part.mp4")) == []

    # 2. Hard cap at 180.0s blocks Cold Open when duration + cold_open > 180s
    seen_cmds.clear()
    too_long_preset = CreatorPreset(
        creator_id="cap_co",
        name="Cap Cold Open",
        layout_mode=LayoutMode.FACE_TRACKING_9_16,
        duration_target=(90.0, 180.0),
        enable_cold_open=True,
    )
    too_long_clip = ClipCandidate(
        clip_id="long_co_2",
        start_time=10.0,
        end_time=188.0,
        cold_open_start=1.0,
        cold_open_end=5.0,
        virality_score=90.0,
    )
    res_cap = engine.render_clip(
        source_video_path=src_video,
        clip=too_long_clip,
        words=[],
        preset=too_long_preset,
        output_path=tmp_path / "out" / "long_co_2.mp4",
        temp_dir=work_dir,
        cleanup_temp=True,
    )
    assert res_cap.duration_seconds == 178.0
    assert seen_cmds[0][0].count("-i") == 1
