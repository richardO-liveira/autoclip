"""Integration tests for PiP/Dual-Cam/Multisegment FFmpeg layouts and Re-Frame API."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request

from src.analyzers.face_tracker import FaceBox, VisionAnalysis
from src.analyzers.webcam_detector import WebcamOverlayBox
from src.core.config import discover_ffmpeg, get_paths
from src.core.database import get_session
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipStatus,
    CreatorPreset,
    CropBox,
    Job,
    JobStatus,
    LayoutMode,
    PlatformType,
    TranscriptionWord,
)
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer
from src.video_engine.renderer import (
    VideoRenderEngine,
    build_dual_cam_split_filtergraph,
    build_pip_overlay_filtergraph,
    probe_video_dimensions,
)


def _http(url: str, *, method: str = "GET", headers: dict | None = None, data: bytes | None = None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _create_sample_mp4(ffmpeg_bin: str, out_path, duration_s: float = 3.0) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=1280x720:rate=25",
            "-f", "lavfi",
            "-i", "sine=frequency=440:sample_rate=44100",
            "-t", f"{duration_s:.2f}",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "96k",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def test_pip_and_dual_cam_ffmpeg_renders(isolated_app_env, tmp_path):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin

    src_video = tmp_path / "src_pip_dual.mp4"
    _create_sample_mp4(ffmpeg_bin, src_video, duration_s=2.5)

    fg_pip = build_pip_overlay_filtergraph(
        source_width=1280,
        source_height=720,
        cam_crop=(880, 40, 360, 260),
        pip_position="top_right",
    )
    assert "gblur=sigma=18" in fg_pip and "overlay=" in fg_pip

    fg_dual = build_dual_cam_split_filtergraph(
        source_width=1280,
        source_height=720,
        cam1_crop=(40, 80, 440, 360),
        cam2_crop=(780, 80, 440, 360),
        gameplay_crop=(200, 0, 648, 720),
    )
    assert "hstack=inputs=2" in fg_dual and "vstack=inputs=2" in fg_dual

    engine = VideoRenderEngine(
        threads=2,
        ffmpeg_path=ffmpeg_bin,
        encoder="libx264",
        enable_face_tracking=False,
    )
    cand = ClipCandidate(
        clip_id="layout_render_1",
        start_time=0.0,
        end_time=2.5,
        virality_score=85.0,
        hook_strength=0.8,
        suggested_title_overlay="TEST LAYOUT",
    )
    words = [TranscriptionWord(word="TESTE", start=0.2, end=0.8, probability=0.95)]

    pip_preset = CreatorPreset(
        creator_id="pip_test",
        name="PiP Test",
        layout_mode=LayoutMode.PIP_OVERLAY,
        pip_position="top_left",
        camera_crop=CropBox(x=120, y=40, width=420, height=320),
        auto_relocate_webcam=False,
        scene_adaptive_layout=False,
    )
    pip_out = tmp_path / "out_pip.mp4"
    res_pip = engine.render_clip(
        source_video_path=src_video,
        clip=cand,
        words=words,
        preset=pip_preset,
        output_path=pip_out,
        temp_dir=tmp_path / "work_pip",
    )
    assert res_pip.is_valid
    assert probe_video_dimensions(pip_out, ffprobe_path=ffprobe_bin) == (1080, 1920)

    # Dual-cam 2-pane (without gameplay) AND 3-pane (with gameplay)
    for idx, gp_crop in enumerate((None, CropBox(x=474, y=0, width=972, height=1080))):
        dual_preset = CreatorPreset(
            creator_id=f"dual_test_{idx}",
            name="Dual Test",
            layout_mode=LayoutMode.DUAL_CAM_SPLIT,
            camera_crop=CropBox(x=60, y=100, width=600, height=480),
            camera_2_crop=CropBox(x=1200, y=100, width=600, height=480),
            gameplay_crop=gp_crop,
            auto_relocate_webcam=False,
            scene_adaptive_layout=False,
        )
        dual_out = tmp_path / f"out_dual_{idx}.mp4"
        res_dual = engine.render_clip(
            source_video_path=src_video,
            clip=cand,
            words=words,
            preset=dual_preset,
            output_path=dual_out,
            temp_dir=tmp_path / f"work_dual_{idx}",
        )
        assert res_dual.is_valid
        assert probe_video_dimensions(dual_out, ffprobe_path=ffprobe_bin) == (1080, 1920)


def test_render_clip_multisegment_scene_relocation(isolated_app_env, tmp_path, monkeypatch):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin

    src_video = tmp_path / "src_multiseg.mp4"
    _create_sample_mp4(ffmpeg_bin, src_video, duration_s=4.0)

    emb = tuple([1.0 if i == 0 else 0.0 for i in range(128)])
    wc_bl = WebcamOverlayBox(x1=0.02, y1=0.60, x2=0.28, y2=0.96, confidence=0.9, corner="bottom_left")
    wc_tr = WebcamOverlayBox(x1=0.72, y1=0.02, x2=0.98, y2=0.38, confidence=0.9, corner="top_right")

    sampled_faces = [
        (0.2, [FaceBox(x1=0.08, y1=0.68, x2=0.18, y2=0.86, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
        (1.0, [FaceBox(x1=0.08, y1=0.68, x2=0.18, y2=0.86, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
        (1.7, [FaceBox(x1=0.08, y1=0.68, x2=0.18, y2=0.86, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
        (2.2, [FaceBox(x1=0.78, y1=0.10, x2=0.88, y2=0.28, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
        (3.0, [FaceBox(x1=0.78, y1=0.10, x2=0.88, y2=0.28, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
        (3.7, [FaceBox(x1=0.78, y1=0.10, x2=0.88, y2=0.28, score=0.95, embedding=emb, identity_score=0.9, is_webcam_box=True)]),
    ]

    def _fake_vision(**kwargs):
        return VisionAnalysis(
            keyframes=[],
            scene_cuts=[2.0],
            sampled_faces=sampled_faces,
            webcam_boxes=[wc_bl, wc_tr],
            primary_embedding=list(emb),
        )

    import src.video_engine.renderer as renderer_mod
    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", _fake_vision)

    preset = CreatorPreset(
        creator_id="relocate_multi",
        name="Relocate Multi",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1380, y=40, width=480, height=340),
        gameplay_crop=CropBox(x=400, y=0, width=972, height=1080),
        auto_relocate_webcam=True,
        scene_adaptive_layout=True,
    )
    cand = ClipCandidate(
        clip_id="multiseg_clip",
        start_time=0.0,
        end_time=4.0,
        virality_score=90.0,
        hook_strength=0.9,
    )
    out_mp4 = tmp_path / "multiseg_out.mp4"
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin, encoder="libx264")
    res = engine.render_clip(
        source_video_path=src_video,
        clip=cand,
        words=[],
        preset=preset,
        output_path=out_mp4,
        temp_dir=tmp_path / "work_multiseg",
    )
    assert res.is_valid
    assert res.metrics["scene_segments"] >= 2
    assert res.metrics["webcam_relocated"] is True
    assert probe_video_dimensions(out_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)


def test_gui_rerender_workflow_end_to_end(isolated_app_env, tmp_path):
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin

    paths = get_paths()
    raw_mp4 = tmp_path / "raw_segment.mp4"
    _create_sample_mp4(ffmpeg_bin, raw_mp4, duration_s=3.0)

    out_dir = paths.output_dir / "job_reframe_e2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_mp4 = out_dir / "clip_reframe_1.mp4"
    _create_sample_mp4(ffmpeg_bin, rendered_mp4, duration_s=3.0)

    with get_session() as session:
        job = Job(
            id="job_reframe_e2e",
            source_url="https://example.invalid/stream.mp4",
            platform=PlatformType.LOCAL,
            creator_preset_id="default",
            status=JobStatus.COMPLETED,
        )
        clip = Clip(
            id="clip_reframe_1",
            job_id="job_reframe_e2e",
            start_time=0.0,
            end_time=3.0,
            virality_score=88.0,
            hook_strength=0.85,
            title_overlay="CLIPS TEST",
            raw_segment_path=str(raw_mp4),
            rendered_path=str(rendered_mp4),
            status=ClipStatus.RENDERED,
            file_size_bytes=rendered_mp4.stat().st_size,
        )
        session.add(job)
        session.add(clip)
        session.commit()

    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token, "Content-Type": "application/json"}

        # 1. Preset detect-faces endpoint
        st_pf, _, raw_pf = _http(
            f"{srv.base_url}/api/presets/detect-faces",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({"source": str(raw_mp4), "timestamp": 0.5}).encode("utf-8"),
        )
        assert st_pf == 200
        pf_json = json.loads(raw_pf.decode("utf-8"))
        assert "faces" in pf_json and "suggestion" in pf_json
        assert pf_json["width"] == 1280 and pf_json["height"] == 720

        # 2. Clip raw-frame endpoint
        st_rf, hdr_rf, raw_jpg = _http(
            f"{srv.base_url}/api/clips/clip_reframe_1/raw-frame",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({"timestamp": 1.0}).encode("utf-8"),
        )
        assert st_rf == 200
        assert hdr_rf.get("Content-Type") == "image/jpeg"
        assert raw_jpg.startswith(b"\xff\xd8")

        # 3. Clip detect-faces endpoint
        st_cf, _, raw_cf = _http(
            f"{srv.base_url}/api/clips/clip_reframe_1/detect-faces",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({"timestamp": 1.0}).encode("utf-8"),
        )
        assert st_cf == 200
        assert "faces" in json.loads(raw_cf.decode("utf-8"))

        # Fetch initial clip serialization + generate initial poster to test cache invalidation
        st_init, _, raw_init = _http(f"{srv.base_url}/api/clips?job_id=job_reframe_e2e", headers=tok_hdr)
        assert st_init == 200
        initial_clip = next(c for c in json.loads(raw_init.decode("utf-8"))["clips"] if c["id"] == "clip_reframe_1")
        assert initial_clip["can_rerender"] is True
        st_pos, _, _ = _http(f"{srv.base_url}{initial_clip['poster_url']}", headers={"X-AutoClip-Token": srv.auth_token})
        assert st_pos == 200

        # 4. Trigger async rerender to PiP overlay
        st_rr, _, raw_rr = _http(
            f"{srv.base_url}/api/clips/clip_reframe_1/rerender",
            method="POST",
            headers=tok_hdr,
            data=json.dumps({
                "layout_mode": "pip_overlay",
                "pip_position": "top_left",
                "tracking_mode": "static",
                "auto_relocate_webcam": False,
                "scene_adaptive_layout": False,
                "camera_crop": {"x": 800, "y": 40, "width": 440, "height": 320},
            }).encode("utf-8"),
        )
        assert st_rr == 202
        rr_resp = json.loads(raw_rr.decode("utf-8"))
        assert rr_resp["status"] == "rerendering"

        # Wait up to 25s for worker thread completion
        updated = None
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            st_c, _, raw_c = _http(f"{srv.base_url}/api/clips?job_id=job_reframe_e2e", headers=tok_hdr)
            assert st_c == 200
            cand_clip = next(c for c in json.loads(raw_c.decode("utf-8"))["clips"] if c["id"] == "clip_reframe_1")
            if not cand_clip["is_rerendering"] and cand_clip.get("render_meta"):
                updated = cand_clip
                break
            time.sleep(0.25)

        assert updated is not None, "Re-render did not finish within 25s"
        assert updated["render_override"]["layout_mode"] == "pip_overlay"
        assert updated["render_meta"]["layout_modes_used"] == ["pip_overlay"]
        assert updated["media_url"] != initial_clip["media_url"]
        assert probe_video_dimensions(rendered_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)
    finally:
        srv.stop()
        runner.shutdown()
