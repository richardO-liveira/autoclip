"""Regression tests for Grupo 2 (Motor de Pipeline, IA & Renderização)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import av
import pytest

from src.core.config import PipelineSettings, discover_ffmpeg, get_paths
from src.core.database import get_session, init_db
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipRenderOverride,
    ClipStatus,
    CreatorPreset,
    CropBox,
    FaceReference,
    Job,
    JobStatus,
    LayoutMode,
    PlatformType,
    SignalsData,
    SubtitlePreset,
    TrackingMode,
    TranscriptionData,
    TranscriptionWord,
    ViralClipsResponse,
)
from src.gui.api import APIRouter, _serialize_clip
from src.gui.job_runner import EventBus, JobRunner
from src.ingestors.ytdlp_ingestor import (
    download_video_segment,
    estimate_leading_drift,
    probe_segment_start_time,
)
from src.llm_engine.gemini_client import DEFAULT_GEMINI_MODEL, GeminiScoringClient
from src.pipeline import AutoClipPipeline, _is_valid_cached_segment
from src.subtitles.ass_generator import compile_ass_subtitles
from src.video_engine.renderer import _apply_render_override


WEB_DIR = Path(__file__).resolve().parents[1] / "src" / "gui" / "web"


def _create_test_mp4(ffmpeg_bin: str, out_path: Path, duration_s: float = 2.0) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            f"{duration_s:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


# ---------------------------------------------------------------------------
# 1. Explicit null preservation in render_override + dual_cam_split toggle
# ---------------------------------------------------------------------------


def test_render_override_preserves_explicit_nulls_and_dual_cam_toggle(tmp_path: Path) -> None:
    preset = CreatorPreset(
        creator_id="dual_gp_base",
        name="Dual + GP",
        layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
        camera_crop=CropBox(x=1300, y=500, width=480, height=320),
        camera_2_crop=CropBox(x=100, y=500, width=480, height=320),
        gameplay_crop=CropBox(x=400, y=0, width=972, height=1080),
        face_references=[FaceReference(label="Streamer", embedding=[1.0, 0.0, 0.0])],
    )

    # Explicit null clears gameplay_crop and reference_embeddings while keeping omitted camera_2_crop
    override = ClipRenderOverride.model_validate(
        {
            "layout_mode": "dual_cam_split",
            "camera_crop": {"x": 120, "y": 180, "width": 720, "height": 720},
            "gameplay_crop": None,
            "reference_embeddings": None,
        }
    )
    clip = Clip(
        id="c_null_ov",
        job_id="j_null_ov",
        start_time=0.0,
        end_time=10.0,
        virality_score=85.0,
    )
    clip.set_render_override(override)
    assert clip.render_override_json is not None
    raw_saved = json.loads(clip.render_override_json)
    assert "gameplay_crop" in raw_saved and raw_saved["gameplay_crop"] is None
    assert "reference_embeddings" in raw_saved and raw_saved["reference_embeddings"] is None
    assert "camera_2_crop" not in raw_saved

    reloaded = clip.get_render_override()
    assert reloaded is not None
    assert "gameplay_crop" in reloaded.model_fields_set
    assert "reference_embeddings" in reloaded.model_fields_set
    assert "camera_2_crop" not in reloaded.model_fields_set

    eff = _apply_render_override(preset, reloaded)
    assert eff.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert eff.gameplay_crop is None
    assert eff.face_references == []
    assert eff.camera_2_crop == preset.camera_2_crop

    # Explicit empty list [] also clears face_references, and explicit camera_crop=None clears preset camera_crop
    ov_clear_cam = ClipRenderOverride.model_validate(
        {
            "layout_mode": "split_screen_preset",
            "camera_crop": None,
            "reference_embeddings": [],
        }
    )
    eff_clear_cam = _apply_render_override(preset, ov_clear_cam)
    assert eff_clear_cam.camera_crop is None
    assert eff_clear_cam.gameplay_crop == preset.gameplay_crop
    assert eff_clear_cam.face_references == []

    # Backward compatibility: legacy SQLite JSON without gameplay_crop keeps preset's gameplay_crop & face_references
    clip.render_override_json = json.dumps({"layout_mode": "split_screen_preset", "subtitle_margin_v": 340})
    legacy_ov = clip.get_render_override()
    eff_legacy = _apply_render_override(preset, legacy_ov)
    assert eff_legacy.gameplay_crop == preset.gameplay_crop
    assert eff_legacy.camera_crop == preset.camera_crop
    assert len(eff_legacy.face_references) == 1
    assert eff_legacy.subtitle_preset.margin_v == 340

    # Serialization round-trip preserves explicit null fields for frontend draft hydration
    clip.set_render_override(override)
    serialized = _serialize_clip(clip, Job(id="j_null_ov", source_url="https://example.com/v"))
    assert "gameplay_crop" in serialized["render_override"]
    assert serialized["render_override"]["gameplay_crop"] is None

    # Frontend contracts: dual_cam_split gameplay toggle exists in drawer and ui.js
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="reframe-dual-gameplay"' in index_html
    assert 'id="reframe-dual-gameplay-wrap"' in index_html

    ui_js = (WEB_DIR / "js" / "ui.js").read_text(encoding="utf-8")
    assert "reframe-dual-gameplay" in ui_js
    assert "Array.isArray(reframeDraft.reference_embeddings)" in ui_js


# ---------------------------------------------------------------------------
# 2. Segment drift compensation does not blindly assume 100% leading excess
# ---------------------------------------------------------------------------


def test_estimate_leading_drift_and_probe_segment_start_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Tail-only excess (segment starts exactly at requested_start) -> 0.0 leading drift
    assert estimate_leading_drift(10.0, 20.0, 22.4, 10.0) == 0.0
    # Rebased-to-zero PTS -> unproven leading drift -> 0.0
    assert estimate_leading_drift(10.0, 20.0, 22.4, 0.0) == 0.0
    # Missing PTS -> 0.0
    assert estimate_leading_drift(10.0, 20.0, 22.4, None) == 0.0
    # Split excess: requested 10.0, segment starts at 8.8 (1.2s earlier), total excess 2.5s -> 1.2s
    assert estimate_leading_drift(10.0, 20.0, 22.5, 8.8) == pytest.approx(1.2)
    # Within 0.30s tolerance -> 0.0
    assert estimate_leading_drift(10.0, 20.0, 20.25, 9.8) == 0.0

    fake_probe_json = json.dumps(
        {
            "streams": [
                {"codec_type": "video", "disposition": {"attached_pic": 1}, "start_time": "0.000000"},
                {"codec_type": "video", "disposition": {"attached_pic": 0}, "start_time": "18.500000"},
            ],
            "format": {"start_time": "18.400000"},
        }
    )
    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=fake_probe_json, stderr=""),
    )
    assert probe_segment_start_time(tmp_path / "dummy.mp4", ffprobe_bin="ffprobe") == pytest.approx(18.5)


def test_recut_and_pipeline_preserve_start_on_tail_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Part A: _recut_drift_if_needed omits -ss when excess is at tail (or rebased to 0.0)
    captured_recut_cmds: list[list[str]] = []

    class _FakeYDL:
        def __init__(self, opts: dict) -> None:
            self._opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def download(self, _urls):
            out_prefix = self._opts["outtmpl"].replace(".%(ext)s", "")
            p = Path(f"{out_prefix}.mp4")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"seg_data")

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._resolve_ffmpeg_bins", lambda *_: ("ffmpeg", "ffprobe"))

    def _fake_subproc_tail(cmd, *a, **kw):
        if cmd[0] == "ffprobe":
            if "json" in cmd:
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"streams": [{"codec_type": "video", "start_time": "10.0"}], "format": {"start_time": "10.0"}}),
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="12.50\n", stderr="")
        captured_recut_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"recut_ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _fake_subproc_tail)
    download_video_segment("https://example.com/v", 10.0, 20.0, tmp_path / "tail.mp4", precise_cuts=False)
    assert len(captured_recut_cmds) == 1
    assert "-ss" not in captured_recut_cmds[0]
    assert "-t" in captured_recut_cmds[0]

    # When PTS proves 1.2s leading drift, -ss 1.200 IS passed
    captured_recut_cmds.clear()

    def _fake_subproc_lead(cmd, *a, **kw):
        if cmd[0] == "ffprobe":
            if "json" in cmd:
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"streams": [{"codec_type": "video", "start_time": "8.8"}], "format": {"start_time": "8.8"}}),
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="12.50\n", stderr="")
        captured_recut_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"recut_ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _fake_subproc_lead)
    download_video_segment("https://example.com/v", 10.0, 20.0, tmp_path / "lead.mp4", precise_cuts=False)
    assert len(captured_recut_cmds) == 1
    assert "-ss" in captured_recut_cmds[0]
    assert captured_recut_cmds[0][captured_recut_cmds[0].index("-ss") + 1] == "1.200"

    # Part B: AutoClipPipeline._stage_download_and_render preserves render_offset = margin_start on tail-only excess
    init_db()
    with get_session() as session:
        job = Job(id="j_drift_pipe", source_url="https://youtu.be/drift", status=JobStatus.LLM_SCORING)
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
        )
        cand = ClipCandidate(clip_id="c_drift", start_time=20.0, end_time=40.0, virality_score=88.0)
        trans = TranscriptionData(
            language="pt",
            duration_seconds=80.0,
            words=[TranscriptionWord(word="Alo", start=21.0, end=21.5)],
        )
        raw_seg = pipe.job_dir / "segments" / "c_drift_raw.mp4"
        raw_seg.parent.mkdir(parents=True, exist_ok=True)
        raw_seg.write_bytes(b"valid_cached_raw")

        captured_render_clips: list[ClipCandidate] = []
        fake_res = MagicMock(is_valid=True, file_size_bytes=1024, metrics={"encoder_used": "libx264"})

        def _fake_render(**kwargs):
            captured_render_clips.append(kwargs["clip"])
            return fake_res

        with (
            patch("src.pipeline._is_valid_cached_segment", return_value=True),
            patch("src.pipeline._probe_media_stream_and_duration", return_value=(1920, 1080, True, 27.0)),
            patch("src.pipeline.probe_segment_start_time", return_value=0.0),
            patch("src.pipeline.VideoRenderEngine") as ren_cls,
        ):
            ren_cls.return_value.render_clip.side_effect = _fake_render
            pipe._stage_download_and_render([cand], trans)

        # margin_start = 18.0; excess = 27 - 24 = 3s, PTS=0.0 (rebased) -> render_offset stays 18.0 -> clip.start_time = 2.0
        assert len(captured_render_clips) == 1
        assert captured_render_clips[0].start_time == pytest.approx(2.0)
        assert captured_render_clips[0].end_time == pytest.approx(22.0)


# ---------------------------------------------------------------------------
# 3. Short-video Gemini scoring & media_duration upper bound
# ---------------------------------------------------------------------------


def test_short_video_gemini_bounds_and_media_duration_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"

    class _SpyGenAIClient:
        def __init__(self, **_kw):
            def _gen(**gkw):
                payload = ViralClipsResponse(
                    window_index=0,
                    analyzed_duration_seconds=25.0,
                    candidates=[
                        ClipCandidate(
                            clip_id="short_ai_1",
                            start_time=1.0,
                            end_time=24.5,
                            virality_score=92.0,
                            suggested_title_overlay="REAÇÃO FINAL",
                            caption_text="Clímax visual após a última palavra.",
                            hashtags=["#shorts"],
                        )
                    ],
                ).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _SpyGenAIClient)

    # Preset with default (30, 65), video duration = 25s, last word ends at 18.5s
    preset = CreatorPreset(creator_id="default_short", name="Default", duration_target=(30.0, 65.0), min_virality_score=75.0)
    words = [
        TranscriptionWord(word="Inicio", start=1.0, end=2.0),
        TranscriptionWord(word="Fim", start=17.5, end=18.5),
    ]
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    cands = client.analyze_stream(
        words=words,
        signals=[],
        preset=preset,
        max_clips=3,
        media_duration=25.0,
    )
    # Must NOT reject the 23.5s clip or truncate end_time at last_word_end (18.5s)
    assert len(cands) == 1
    assert cands[0].clip_id == "short_ai_1"
    assert cands[0].end_time == pytest.approx(24.5)

    # Even shorter video (16s) with 12s candidate must also succeed with default (30, 65) preset
    class _SpyShortClient:
        def __init__(self, **_kw):
            def _gen(**gkw):
                payload = ViralClipsResponse(
                    window_index=0,
                    analyzed_duration_seconds=16.0,
                    candidates=[
                        ClipCandidate(
                            clip_id="ultra_short_1",
                            start_time=1.0,
                            end_time=14.0,
                            virality_score=89.0,
                            suggested_title_overlay="CLIPS CURTOS",
                        )
                    ],
                ).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _SpyShortClient)
    short_client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    short_cands = short_client.analyze_stream(
        words=[TranscriptionWord(word="Curto", start=1.0, end=12.0)],
        signals=[],
        preset=preset,
        max_clips=3,
        media_duration=16.0,
    )
    assert len(short_cands) == 1
    assert short_cands[0].clip_id == "ultra_short_1"

    # Pipeline._stage_llm_scoring passes media_duration to GeminiScoringClient.analyze_stream
    init_db()
    with get_session() as session:
        job = Job(
            id="j_short_pipe",
            source_url="https://youtu.be/short",
            duration_seconds=16.0,
            status=JobStatus.TRANSCRIBING,
        )
        session.add(job)
        session.commit()
        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            gemini_api_key="fake-key",
        )
        seen_media_dur: list[float | None] = []

        def _spy_analyze(self, *args, **kwargs):
            seen_media_dur.append(kwargs.get("media_duration"))
            return [ClipCandidate(clip_id="g1", start_time=1.0, end_time=14.0, virality_score=90.0)]

        monkeypatch.setattr("src.pipeline.GeminiScoringClient.analyze_stream", _spy_analyze)
        trans = TranscriptionData(language="pt", duration_seconds=16.0, words=[TranscriptionWord(word="Oi", start=1.0, end=3.0)])
        sigs = SignalsData(video_id="j_short_pipe", duration_seconds=16.0, signals=[])
        pipe._stage_llm_scoring(trans, sigs, max_clips=2)
        assert seen_media_dur == [pytest.approx(16.0)]


# ---------------------------------------------------------------------------
# 4. Cached raw segment validation on Resume + atomic .part writes
# ---------------------------------------------------------------------------


def test_cached_segment_ffprobe_validation_and_atomic_part_download(tmp_path: Path) -> None:
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    valid_mp4 = tmp_path / "valid.mp4"
    _create_test_mp4(ffmpeg_bin, valid_mp4, duration_s=3.0)
    assert _is_valid_cached_segment(valid_mp4, expected_duration=3.0, min_duration=2.0, ffmpeg_path=ffmpeg_bin) is True
    assert _is_valid_cached_segment(valid_mp4, expected_duration=20.0, min_duration=15.0, ffmpeg_path=ffmpeg_bin) is False

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"NOT_A_VALID_MP4_STREAM" * 100)
    assert _is_valid_cached_segment(corrupt_mp4, expected_duration=3.0, min_duration=1.0, ffmpeg_path=ffmpeg_bin) is False

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    assert _is_valid_cached_segment(empty_mp4, expected_duration=3.0, min_duration=1.0, ffmpeg_path=ffmpeg_bin) is False

    # Pipeline _download_one discards corrupt cache, downloads via .part.mp4, and reuses valid cache
    init_db()
    with get_session() as session:
        job = Job(id="j_cache_val", source_url="https://youtu.be/cache", status=JobStatus.DOWNLOADING_SEGMENTS)
        session.add(job)
        session.commit()

        pipe = AutoClipPipeline(
            job=job,
            session=session,
            base_jobs_dir=tmp_path / "jobs",
            output_shorts_dir=tmp_path / "out",
            settings=PipelineSettings(ffmpeg_path=ffmpeg_bin),
        )
        c_bad = ClipCandidate(clip_id="c_bad", start_time=0.0, end_time=3.0, virality_score=85.0)
        c_good = ClipCandidate(clip_id="c_good", start_time=5.0, end_time=8.0, virality_score=85.0)
        seg_dir = pipe.job_dir / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        bad_raw = seg_dir / "c_bad_raw.mp4"
        bad_raw.write_bytes(b"truncated_corrupt_data" * 50)
        good_raw = seg_dir / "c_good_raw.mp4"
        _create_test_mp4(ffmpeg_bin, good_raw, duration_s=3.0)

        dl_targets: list[str] = []

        def _fake_dl(url, start_time, end_time, output_path, precise_cuts=True):
            out = Path(output_path)
            dl_targets.append(out.name)
            _create_test_mp4(ffmpeg_bin, out, duration_s=3.0)
            return out

        fake_res = MagicMock(is_valid=True, file_size_bytes=4096, metrics={"encoder_used": "libx264"})
        trans = TranscriptionData(language="pt", duration_seconds=20.0, words=[])
        with patch("src.pipeline.YtDlpIngestor") as ing_cls, patch("src.pipeline.VideoRenderEngine") as ren_cls:
            ing_cls.return_value.download_video_segment.side_effect = _fake_dl
            ren_cls.return_value.render_clip.return_value = fake_res
            pipe._stage_download_and_render([c_bad, c_good], trans)

        # c_good was reused; c_bad was re-downloaded through atomic .part.mp4 and moved to c_bad_raw.mp4
        assert dl_targets == ["c_bad_raw.part.mp4"]
        assert not (seg_dir / "c_bad_raw.part.mp4").exists()
        assert _is_valid_cached_segment(bad_raw, expected_duration=5.0, min_duration=2.4, ffmpeg_path=ffmpeg_bin) is True


# ---------------------------------------------------------------------------
# 5. karaoke_fill ASS & live preview parity
# ---------------------------------------------------------------------------


def test_karaoke_fill_ass_reverts_spoken_words_and_supports_pop(tmp_path: Path) -> None:
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    clip = ClipCandidate(clip_id="c_kf_parity", start_time=0.0, end_time=3.5)
    words = [
        TranscriptionWord(word="AAA", start=0.0, end=1.0),
        TranscriptionWord(word="BBB", start=1.0, end=2.0),
        TranscriptionWord(word="CCC", start=2.0, end=3.0),
    ]
    preset = SubtitlePreset(
        font_name="Arial",
        font_size=60,
        primary_color="&H00FF0000",  # Blue in BGR
        highlight_color="&H0000FFFF",  # Yellow in BGR
        outline_color="&H00000000",
        outline_width=2.0,
        shadow_depth=0.0,
        alignment=5,
        margin_v=10,
        words_per_line=3,
        max_chars_per_line=30,
        reveal_mode="karaoke_fill",
        active_word_pop=True,
        linger_sec=0.0,
    )
    ass_path = tmp_path / "kf_parity.ass"
    compile_ass_subtitles(words, clip, preset, ass_path)
    ass_text = ass_path.read_text(encoding="utf-8")
    assert r"\1c&HFF0000&" in ass_text
    assert r"\fscx112\fscy112" in ass_text
    assert r"\r\2a&HFF&\1c&H00FFFF&" in ass_text

    # Render through real FFmpeg/libass and verify spoken words revert to blue primary_color
    out_mp4 = tmp_path / "kf_render.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1080x1920:d=3.0:r=10",
            "-vf",
            f"ass={ass_path.name}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
        cwd=str(tmp_path),
    )
    saw_t25 = False
    with av.open(str(out_mp4)) as container:
        for frame in container.decode(video=0):
            if abs(float(frame.time) - 2.5) <= 0.12:
                saw_t25 = True
                arr = frame.to_ndarray(format="rgb24")
                # At t=2.5s, AAA (left) and BBB (middle) have finished and must be blue (primary_color),
                # while CCC (right) is actively filling in yellow (highlight_color).
                left = arr[:, :450]
                right = arr[:, 650:]
                left_blue = int(((left[:, :, 2] > 180) & (left[:, :, 0] < 80)).sum())
                left_yellow = int(((left[:, :, 0] > 180) & (left[:, :, 1] > 180) & (left[:, :, 2] < 80)).sum())
                right_yellow = int(((right[:, :, 0] > 180) & (right[:, :, 1] > 180) & (right[:, :, 2] < 80)).sum())
                assert left_blue > 100
                assert left_yellow < 20
                assert right_yellow > 100
                break
    assert saw_t25 is True

    # Preview parity contract in crop-editor.js (keeps test_group5 invariant intact)
    crop_js = (WEB_DIR / "js" / "components" / "crop-editor.js").read_text(encoding="utf-8")
    assert "revealMode !== 'karaoke_fill'" not in crop_js
    assert "karaokeFillProgress" in crop_js
    assert "revealMode === 'karaoke_fill' && isActive" in crop_js
    assert "prevCtx.clip()" in crop_js


# ---------------------------------------------------------------------------
# 6. enable_cold_open exposed in Crop Studio Presets form
# ---------------------------------------------------------------------------


def test_presets_form_exposes_enable_cold_open_and_persists(tmp_path: Path) -> None:
    presets_js = (WEB_DIR / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    assert 'id="subtitles-studio-form"' in presets_js
    assert "api.savePreset('default', draft)" in presets_js

    init_db()
    runner = JobRunner(EventBus())
    router = APIRouter(runner)
    saved = router.save_preset_payload(
        "cold_open_ui_test",
        {
            "creator_id": "cold_open_ui_test",
            "name": "Cold Open Test",
            "enable_cold_open": False,
        },
    )
    assert saved["enable_cold_open"] is False
    listed = next(p for p in router.list_presets_detailed() if p["creator_id"] == "cold_open_ui_test")
    assert listed["enable_cold_open"] is False

    # Sanity check paths isolation worked
    assert get_paths().data_dir.is_relative_to(tmp_path)
