"""Regression tests for Group 3 audit fixes (A10-A16 and M11a-M11i)."""

import gc
import io
import json
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.analyzers.face_embedder import FaceEmbedder
from src.analyzers.face_tracker import FaceBox, analyze_video_segment_vision
from src.analyzers.layout_advisor import (
    REF_HEIGHT,
    REF_WIDTH,
    detect_faces_from_jpeg,
    suggest_layout_from_jpeg,
)
from src.analyzers.pcm_stream import stream_ffmpeg_pcm_chunks
from src.analyzers.vad_detector import _VadStateTracker
from src.analyzers.webcam_detector import SceneCropDecision
from src.core.models import (
    ClipCandidate,
    CreatorPreset,
    LayoutMode,
    SubtitlePreset,
    TrackingMode,
    TranscriptionWord,
)
from src.ingestors.heatmap_extractor import extract_youtube_heatmap
from src.ingestors.ytdlp_ingestor import (
    CorruptedAudioError,
    IngestionError,
    _ffprobe_local_metadata,
    download_video_segment,
    verify_extracted_audio,
)
from src.llm_engine.chunker import merge_overlapping_clips
from src.llm_engine.gemini_client import GeminiScoringClient, ViralClipsResponse, list_gemini_models
from src.subtitles.ass_generator import (
    _format_karaoke_text,
    _format_word_event,
    compile_ass_subtitles,
)
from src.transcription.whisper_engine import WhisperTranscriptionEngine, ensure_model
from src.video_engine import hw_accel
from src.video_engine.renderer import SceneRenderSegment, VideoRenderEngine


def test_a10_pcm_stream_waits_gracefully_after_clean_eof(monkeypatch, tmp_path: Path) -> None:
    audio_file = tmp_path / "a.m4a"
    audio_file.write_bytes(b"fake")

    pcm_bytes = struct.pack("<4h", 100, -100, 200, -200)
    poll_calls = {"n": 0}
    kill_called = {"flag": False}
    wait_called = {"flag": False}

    class _SlowExitProc:
        def __init__(self):
            self.stdout = io.BytesIO(pcm_bytes)
            self.stderr = io.BytesIO(b"")
            self.returncode = None

        def poll(self):
            poll_calls["n"] += 1
            # Simulate FFmpeg still tearing down on first poll() right after stdout EOF
            return None if self.returncode is None else self.returncode

        def wait(self, timeout=None):
            wait_called["flag"] = True
            self.returncode = 0
            return 0

        def kill(self):
            kill_called["flag"] = True
            self.returncode = -9

    monkeypatch.setattr("src.analyzers.pcm_stream.discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr("src.analyzers.pcm_stream.subprocess.Popen", lambda *a, **kw: _SlowExitProc())

    chunks = list(stream_ffmpeg_pcm_chunks(audio_file, chunk_bytes=8))
    assert b"".join(chunks) == pcm_bytes
    assert wait_called["flag"] is True
    assert kill_called["flag"] is False


def test_a11_multisegment_without_cold_open_normalizes_pts(monkeypatch, tmp_path: Path) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    out_mp4 = tmp_path / "out.mp4"

    captured_cmds = []

    def _fake_exec(cmd, work_dir, total_duration, clip_id, tmp_out):
        captured_cmds.append(list(cmd))
        tmp_out.write_bytes(b"rendered")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    engine = VideoRenderEngine(encoder="libx264", enable_face_tracking=True)
    monkeypatch.setattr("src.video_engine.renderer._probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, True, 20.0))
    monkeypatch.setattr("src.video_engine.renderer.resolve_encoder_args", lambda **kw: ("libx264", ["-c:v", "libx264"]))
    monkeypatch.setattr(
        engine,
        "_compute_tracking_plan",
        lambda *a, **kw: (None, None, 0, None, SimpleNamespace(sampled_faces=[(0.0, [])], webcam_boxes=[])),
    )
    monkeypatch.setattr(
        engine,
        "_plan_clip_scenes",
        lambda *a, **kw: [
            SceneRenderSegment(0.0, 5.0, SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16)),
            SceneRenderSegment(5.0, 10.0, SceneCropDecision(layout_mode=LayoutMode.SPLIT_SCREEN_PRESET)),
        ],
    )
    monkeypatch.setattr(engine, "_exec_ffmpeg", _fake_exec)

    preset = CreatorPreset(creator_id="p", name="P", layout_mode=LayoutMode.AUTO_ADAPTIVE, enable_cold_open=False)
    clip = ClipCandidate(clip_id="c_pts", start_time=0.0, end_time=10.0, virality_score=80.0)
    engine.render_clip(src_mp4, clip, [], preset, out_mp4, temp_dir=tmp_path / "w")

    fg_idx = captured_cmds[0].index("-filter_complex") + 1
    fg = captured_cmds[0][fg_idx]
    assert "[0:V]setpts=PTS-STARTPTS[v0_ms];[0:a]asetpts=PTS-STARTPTS[a0_ms]" in fg


def test_a12_subtitle_fallback_no_false_positive_on_pass_and_uses_hw_semaphore(monkeypatch, tmp_path: Path) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    out_mp4 = tmp_path / "out.mp4"

    monkeypatch.setattr("src.video_engine.renderer._probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr("src.video_engine.renderer.resolve_encoder_args", lambda **kw: ("h264_nvenc", ["-c:v", "h264_nvenc"]))

    # Case 1: Error containing "pass" and "assets" must NOT trigger subtitle-stripped retry
    calls_1 = []

    def _exec_pass_err(cmd, work_dir, total_duration, clip_id, tmp_out):
        calls_1.append(list(cmd))
        if len(calls_1) == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "NVENC first pass error in C:/assets/file")
        tmp_out.write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    engine = VideoRenderEngine(encoder="h264_nvenc", enable_face_tracking=False)
    monkeypatch.setattr(engine, "_exec_ffmpeg", _exec_pass_err)
    preset = CreatorPreset(creator_id="p", name="P", layout_mode=LayoutMode.FACE_TRACKING_9_16, enable_cold_open=False)
    clip = ClipCandidate(clip_id="c_sub1", start_time=0.0, end_time=5.0, virality_score=80.0)
    words = [TranscriptionWord(word="oi", start=0.2, end=0.8)]

    res1 = engine.render_clip(src_mp4, clip, words, preset, out_mp4, temp_dir=tmp_path / "w1")
    # Only initial NVENC + libx264 fallback (2 calls), NOT 3 calls with subtitle stripping
    assert len(calls_1) == 2
    assert res1.metrics["subtitles_burned"] is True

    # Case 2: Genuine libass failure acquires HW_ENCODE_SEMAPHORE during NVENC no-sub retry
    sem_events = []

    class _SpySemaphore:
        def __enter__(self):
            sem_events.append("enter")
            return self

        def __exit__(self, *args):
            sem_events.append("exit")

    monkeypatch.setattr("src.video_engine.renderer.HW_ENCODE_SEMAPHORE", _SpySemaphore())
    calls_2 = []

    def _exec_ass_err(cmd, work_dir, total_duration, clip_id, tmp_out):
        calls_2.append(list(cmd))
        if len(calls_2) == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "Error initializing filter 'ass': libass init failed")
        tmp_out.write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(engine, "_exec_ffmpeg", _exec_ass_err)
    res2 = engine.render_clip(src_mp4, clip, words, preset, tmp_path / "out2.mp4", temp_dir=tmp_path / "w2")
    assert len(calls_2) == 2
    assert res2.metrics["subtitles_burned"] is False
    assert sem_events == ["enter", "exit", "enter", "exit"]


def test_a13_layout_advisor_returns_1920x1080_reference_crops_for_720p_jpeg(monkeypatch) -> None:
    fake_face = FaceBox(x1=0.75, y1=0.70, x2=0.88, y2=0.88, score=0.95)
    fake_det = SimpleNamespace(available=True, detect_rgb=lambda _rgb: [fake_face])
    fake_emb = SimpleNamespace(embed_face=lambda _rgb, _f: (0.1, 0.2))

    class _FakeFrame:
        width = 1280
        height = 720

        def reformat(self, **_kw):
            return SimpleNamespace(to_ndarray=lambda: np.zeros((720, 1280, 3), dtype=np.uint8))

    class _FakeContainer:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def decode(self, video=0):
            return [_FakeFrame()]

    monkeypatch.setattr("src.analyzers.layout_advisor.av.open", lambda *_a, **_kw: _FakeContainer())
    monkeypatch.setattr("src.analyzers.layout_advisor.extract_face_thumbnail_b64", lambda *_a, **_kw: "b64")

    sug = suggest_layout_from_jpeg(b"fake-jpg", detector=fake_det)
    det_res = detect_faces_from_jpeg(b"fake-jpg", detector=fake_det, embedder=fake_emb)

    # Gameplay crop / camera crop must be scaled to 1920x1080 reference space, NOT 1280x720
    assert sug["layout_mode"] == LayoutMode.SPLIT_SCREEN_PRESET.value
    assert sug["gameplay_crop"]["height"] == REF_HEIGHT
    assert sug["gameplay_crop"]["width"] > 720
    assert sug["camera_crop"]["x"] + sug["camera_crop"]["width"] > 1280
    assert det_res["width"] == 1280
    assert det_res["height"] == 720
    assert det_res["suggestion"]["gameplay_crop"]["height"] == REF_HEIGHT


def test_a14_and_m11cd_ingestor_utf8_glob_escape_ffprobe_and_hook(monkeypatch, tmp_path: Path) -> None:
    # 1. UTF-8 metadata + malformed r_frame_rate + JSONDecodeError handling
    seen_runs = []

    def _mock_run_ok(cmd, **kwargs):
        seen_runs.append(kwargs)
        payload = {
            "format": {"duration": "12.5", "size": "1024", "bit_rate": "128000"},
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": None},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
            ],
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    vid = tmp_path / "video [LIVE] 😀.mp4"
    vid.write_bytes(b"vid")
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.discover_ffmpeg", lambda _p=None: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor.subprocess.run", _mock_run_ok)

    meta = _ffprobe_local_metadata(vid)
    assert meta["duration"] == 12.5
    assert meta["fps"] == 30.0
    assert seen_runs[0].get("encoding") == "utf-8"
    assert seen_runs[0].get("errors") == "replace"

    monkeypatch.setattr(
        "src.ingestors.ytdlp_ingestor.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "{not json", ""),
    )
    with pytest.raises(IngestionError, match="Invalid ffprobe JSON"):
        _ffprobe_local_metadata(vid)

    audio_f = tmp_path / "a.m4a"
    audio_f.write_bytes(b"a" * 2048)
    with pytest.raises(CorruptedAudioError, match="Invalid ffprobe JSON"):
        verify_extracted_audio(audio_f)

    # 2. glob.escape with '[' / ']' and progress_cb exception safety in yt-dlp download
    seg_target = tmp_path / "[LIVE] clip [1].mp4"
    hook_calls = {"n": 0}

    class _FakeYdl:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            for h in self.opts.get("progress_hooks", []):
                hook_calls["n"] += 1
                h({"status": "downloading", "total_bytes": 100, "downloaded_bytes": 50})
                h({"status": "finished"})
            tmp_seg = seg_target.with_name(f"{seg_target.stem}.seg_tmp.mp4")
            tmp_seg.write_bytes(b"segment-bytes")

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYdl)
    monkeypatch.setattr("src.ingestors.ytdlp_ingestor._log_segment_duration_drift", lambda *a, **kw: None)

    out_seg = download_video_segment("https://example.com/v", 0.0, 10.0, seg_target)
    assert out_seg == seg_target
    assert seg_target.is_file()


def test_m11d_ytdlp_progress_cb_exception_does_not_abort_audio_download(monkeypatch, tmp_path: Path) -> None:
    from src.ingestors.ytdlp_ingestor import _download_ytdlp_with_retries

    out_audio = tmp_path / "[LIVE] track.m4a"

    class _FakeAudioYdl:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            for h in self.opts.get("progress_hooks", []):
                h({"status": "downloading", "total_bytes": 100, "downloaded_bytes": 50})
                h({"status": "finished"})
            out_audio.write_bytes(b"m4a-bytes")
            return {}

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeAudioYdl)

    def _boom_cb(_r, _m):
        raise RuntimeError("UI callback failed")

    res = _download_ytdlp_with_retries("https://example.com/v", out_audio, progress_cb=_boom_cb)
    assert res == out_audio


def test_a15_merge_overlapping_clips_deduplicates_when_union_exceeds_max_duration(monkeypatch) -> None:
    c_low = ClipCandidate(clip_id="c1", start_time=0.0, end_time=45.0, virality_score=75.0)
    c_high = ClipCandidate(clip_id="c2", start_time=15.0, end_time=66.0, virality_score=93.0)
    # Union is 66s > max_duration 65s, but IoU = 30/66 = 0.454 >= 0.40 -> keep higher-scoring clip only
    merged = merge_overlapping_clips([c_low, c_high], iou_threshold=0.40, max_duration=65.0)
    assert len(merged) == 1
    assert merged[0].clip_id == "c2"
    assert merged[0].virality_score == 93.0

    # analyze_stream uses 1.15x duration_target[1] so 65s clips in a 60s target deduplicate cleanly
    class _SpyClient:
        def __init__(self, **_kw):
            def _gen(**_gkw):
                payload = ViralClipsResponse(
                    window_index=0,
                    analyzed_duration_seconds=900.0,
                    candidates=[
                        ClipCandidate(clip_id="w_a", start_time=700.0, end_time=765.0, virality_score=85.0),
                        ClipCandidate(clip_id="w_b", start_time=700.0, end_time=765.0, virality_score=91.0),
                    ],
                ).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen)

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _SpyClient)
    preset = CreatorPreset(creator_id="p", name="P", duration_target=(20.0, 60.0), min_virality_score=70.0)
    words = [
        TranscriptionWord(word="a", start=0.0, end=1.0),
        TranscriptionWord(word="b", start=1200.0, end=1201.0),
    ]
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    cands = client.analyze_stream(words=words, signals=[], preset=preset, max_clips=5)
    assert len(cands) == 1
    assert cands[0].virality_score == 91.0


def test_a16_and_m11g_whisper_cuda_fallback_on_no_vad_and_finite_timestamps_and_progress_ids(monkeypatch, tmp_path: Path) -> None:
    # 1. A16 + M11g finite check in transcribe()
    audio_f = tmp_path / "audio.m4a"
    audio_f.write_bytes(b"audio")

    class _FakeModel:
        def __init__(self, device_name: str):
            self.device_name = device_name

        def transcribe(self, path, vad_filter=True, **_kw):
            if vad_filter:
                return iter([]), SimpleNamespace(language="pt", duration=20.0)
            if self.device_name == "cuda":
                raise RuntimeError("CUDA out of memory")
            words = [
                SimpleNamespace(word="ok", start=1.0, end=1.5, probability=0.9),
                SimpleNamespace(word="bad_inf", start=float("inf"), end=float("inf"), probability=0.9),
                SimpleNamespace(word="ok2", start=2.0, end=2.5, probability=0.95),
            ]
            return iter([SimpleNamespace(words=words)]), SimpleNamespace(language="pt", duration=20.0)

    engine = WhisperTranscriptionEngine(model_size="small", device="cuda", compute_type="float16")
    engine._model = _FakeModel("cuda")
    monkeypatch.setattr(
        engine,
        "_fallback_to_cpu",
        lambda exc: (setattr(engine, "_model", _FakeModel("cpu")), setattr(engine, "device", "cpu")),
    )

    res = engine.transcribe(audio_f)
    assert [w.word for w in res.words] == ["ok", "ok2"]
    assert engine.device == "cpu"

    # 2. M11g: _ProgressTqdm monotonic _bar_id avoids id(self) collision after GC
    emitted = []

    def _fake_snapshot(repo_id, **kwargs):
        tqdm_cls = kwargs["tqdm_class"]
        b1 = tqdm_cls(unit="B", total=100, initial=0)
        b1.update(100)
        del b1
        gc.collect()
        b2 = tqdm_cls(unit="B", total=100, initial=0)
        b2.update(50)
        return str(tmp_path)

    monkeypatch.setattr("src.transcription.whisper_engine.huggingface_hub.snapshot_download", _fake_snapshot)
    ensure_model("small", on_progress=lambda d, t: emitted.append((d, t)))
    # Second bar should report cumulative 150/200 (NOT overwrite b1's 100 and regress to 50/100!)
    assert emitted[-1] == (150, 200)


def test_m11a_vad_min_speech_duration_ignores_hangover_silence() -> None:
    tracker = _VadStateTracker(threshold=0.5, min_speech_duration_s=0.20, sample_rate_hz=16000, hangover_duration_s=0.15)
    loud = np.full(480, 10000, dtype=np.int16)  # 30ms loud
    quiet = np.zeros(480, dtype=np.int16)  # 30ms silence

    # 2 loud frames = 0.06s < 0.20s min_speech_duration_s, followed by 0.21s silence
    tracker.process_frame(loud)
    tracker.process_frame(loud)
    for _ in range(7):
        tracker.process_frame(quiet)
    assert tracker.finalize() == []


def test_m11b_auto_adaptive_single_face_tracking_segment_does_not_inherit_3_2_webcam_crop(monkeypatch, tmp_path: Path) -> None:
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"mp4")
    out_mp4 = tmp_path / "out.mp4"

    captured_fg_calls = []

    def _spy_build_fg(preset, sw, sh, **kwargs):
        captured_fg_calls.append({"preset_mode": preset.layout_mode, **kwargs})
        return "[0:v]scale=1080:1920,setsar=1:1[outv]"

    engine = VideoRenderEngine(encoder="libx264", enable_face_tracking=True)
    monkeypatch.setattr("src.video_engine.renderer._probe_media_stream_and_duration", lambda *a, **kw: (1920, 1080, False, 10.0))
    monkeypatch.setattr("src.video_engine.renderer.resolve_encoder_args", lambda **kw: ("libx264", ["-c:v", "libx264"]))
    monkeypatch.setattr("src.video_engine.renderer.build_filtergraph", _spy_build_fg)
    monkeypatch.setattr(
        engine,
        "_compute_tracking_plan",
        lambda *a, **kw: ("track.cmd", (100, 100, 576, 384), 0, None, SimpleNamespace(sampled_faces=[(0.0, [])], webcam_boxes=[])),
    )
    monkeypatch.setattr(
        engine,
        "_plan_clip_scenes",
        lambda *a, **kw: [
            SceneRenderSegment(0.0, 5.0, SceneCropDecision(layout_mode=LayoutMode.FACE_TRACKING_9_16), track_cmd_filename=None)
        ],
    )
    monkeypatch.setattr(
        engine,
        "_exec_ffmpeg",
        lambda cmd, work_dir, total_duration, clip_id, tmp_out: (tmp_out.write_bytes(b"ok"), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
    )

    preset = CreatorPreset(creator_id="p", name="P", layout_mode=LayoutMode.AUTO_ADAPTIVE, enable_cold_open=False)
    clip = ClipCandidate(clip_id="c_m11b", start_time=0.0, end_time=5.0, virality_score=80.0)
    engine.render_clip(src_mp4, clip, [], preset, out_mp4, temp_dir=tmp_path / "w")

    assert captured_fg_calls
    assert captured_fg_calls[0]["initial_crop_override"] is None
    assert captured_fg_calls[0]["track_cmd_filename"] is None


def test_m11e_heatmap_extractor_falls_back_past_explicit_none_aliases() -> None:
    payload = {
        "heatmap": [
            {
                "start_time": None,
                "startMillis": 5000,
                "end_time": None,
                "durationMillis": 2500,
                "value": None,
                "intensity": 0.88,
            }
        ]
    }
    pts = extract_youtube_heatmap("https://youtube.com/watch?v=x", metadata=payload)
    assert len(pts) == 1
    assert pts[0]["start_time"] == 5.0
    assert pts[0]["end_time"] == 7.5
    assert pts[0]["intensity"] == 0.88


def test_m11f_gemini_no_redundant_tail_window_and_list_models_http_timeout(monkeypatch) -> None:
    seen_windows = []

    class _StubClient:
        def __init__(self, **_kw):
            def _gen(**gkw):
                payload = ViralClipsResponse(window_index=0, analyzed_duration_seconds=800.0, candidates=[]).model_dump_json()
                return SimpleNamespace(text=payload)

            self.models = SimpleNamespace(generate_content=_gen, list=lambda: [])

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _StubClient)
    client = GeminiScoringClient(api_key="fake-key", max_retries=1)
    monkeypatch.setattr(
        client,
        "_analyze_single_window",
        lambda idx, ws, we, *a, **kw: (seen_windows.append((idx, ws, we)), [])[1],
    )
    words = [
        TranscriptionWord(word="a", start=0.0, end=1.0),
        TranscriptionWord(word="b", start=799.0, end=800.0),
    ]
    client.analyze_stream(words=words, signals=[], preset=CreatorPreset(creator_id="p", name="P"))
    assert seen_windows == [(0, 0.0, 800.0)]

    seen_client_kwargs = []

    class _TimeoutSpyClient:
        def __init__(self, **kwargs):
            seen_client_kwargs.append(kwargs)
            self.models = SimpleNamespace(list=lambda: [])

    monkeypatch.setattr("src.llm_engine.gemini_client.genai.Client", _TimeoutSpyClient)
    list_gemini_models("fake-key")
    assert seen_client_kwargs and seen_client_kwargs[0].get("http_options") is not None


def test_m11h_analyze_video_segment_vision_uses_caller_embedder_without_refs(monkeypatch, tmp_path: Path) -> None:
    fake_video = tmp_path / "v.mp4"
    fake_video.write_bytes(b"v")

    class _FakeFrame:
        def reformat(self, width=320, height=240, format="rgb24"):
            if format == "gray":
                return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width), dtype=np.uint8))
            return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width, 3), dtype=np.uint8))

    monkeypatch.setattr(
        "src.analyzers.face_tracker.iter_sampled_video_frames",
        lambda *a, **kw: [(0.0, _FakeFrame())],
    )
    fake_det = SimpleNamespace(
        available=True,
        detect_rgb=lambda _rgb: [FaceBox(x1=0.2, y1=0.2, x2=0.4, y2=0.5, score=0.95)],
    )
    custom_embedder_calls = {"n": 0}

    class _CustomEmbedder(FaceEmbedder):
        def __init__(self):
            self._available = True

        def embed_face(self, rgb, face):
            custom_embedder_calls["n"] += 1
            return (1.0, 0.0, 0.0)

    monkeypatch.setattr(
        FaceEmbedder,
        "get_default",
        classmethod(lambda cls: (_ for _ in ()).throw(AssertionError("get_default() must not be called"))),
    )

    analyze_video_segment_vision(
        fake_video,
        start_time=0.0,
        end_time=1.0,
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        detector=fake_det,
        embedder=_CustomEmbedder(),
        reference_embeddings=None,
    )
    assert custom_embedder_calls["n"] >= 1


def test_m11i_ass_generator_strips_trailing_ampersand_and_preserves_zero_margins(tmp_path: Path) -> None:
    k_text = _format_karaoke_text(["ola", "mundo"], 0, "&H00FFFFFF&", "&H0000FFFF&")
    assert "&&" not in k_text
    assert r"{\c&H00FFFF&}ola{\c&HFFFFFF&}" in k_text

    sub_preset = SubtitlePreset.model_construct(
        font_name="Montserrat ExtraBold",
        font_size=72,
        primary_color="&H00FFFFFF&",
        highlight_color="&H0000FFFF&",
        outline_color="&H00000000&",
        back_color="&H80000000",
        outline_width=4,
        shadow_depth=2,
        border_style=1,
        margin_l=0,
        margin_r=0,
        margin_v=220,
        alignment=2,
        max_words_per_line=4,
        uppercase=True,
        reveal_mode="word",
        active_word_pop=False,
        pause_split_sec=0.45,
        split_on_punctuation=True,
    )
    w_text = _format_word_event(["ola", "mundo"], 0, sub_preset)
    assert "&&" not in w_text

    ass_out = tmp_path / "subs.ass"
    compile_ass_subtitles(
        [TranscriptionWord(word="ola", start=0.5, end=1.0)],
        ClipCandidate(clip_id="c_ass", start_time=0.0, end_time=2.0, virality_score=80.0),
        sub_preset,
        ass_out,
    )
    content = ass_out.read_text(encoding="utf-8")
    assert "&&" not in content
    # MarginL, MarginR, MarginV at end of Style line
    style_line = next(line for line in content.splitlines() if line.startswith("Style: TikTok,"))
    assert style_line.split(",")[-4:-1] == ["0", "0", str(sub_preset.margin_v)]
