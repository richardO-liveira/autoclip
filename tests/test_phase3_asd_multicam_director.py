"""Unit and FFmpeg integration tests for Phase 3:
1. High-resolution landmark-anchored ASD + audio-visual temporal correlation.
2. Whisper pause / speech-turn aligned speaker switching (no mid-word cuts, anti-ping-pong).
3. Dynamic Dual-Cam Split (independent cam1 + cam2 sendcmd) + central-divider ASS subtitles.
4. Track-ID / embedding participant clustering (2, 3+) & Hybrid Multi-Camera Director.
5. Built-in preset backward compatibility.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from src.analyzers.face_tracker import (
    FaceBox,
    VisionAnalysis,
    build_crop_track,
    compute_av_speaker_scores,
    compute_mouth_motion,
    extract_vocal_energy_envelope,
    segment_speech_turns,
)
from src.analyzers.webcam_detector import (
    cluster_scene_participants,
    plan_hybrid_multicam_segments,
    resolve_scene_crops,
)
from src.core.config import discover_ffmpeg
from src.core.models import (
    CameraStability,
    ClipCandidate,
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    LayoutMode,
    MultiCamBehavior,
    SubtitlePreset,
    TrackingMode,
    TranscriptionWord,
)
from src.core.presets import load_preset
from src.subtitles.ass_generator import compile_ass_subtitles
from src.video_engine.renderer import (
    VideoRenderEngine,
    build_dual_cam_split_filtergraph,
    probe_video_dimensions,
)


def _unit_vec(index: int, dim: int = 128) -> Tuple[float, ...]:
    arr = np.zeros(dim, dtype=np.float32)
    arr[index % dim] = 1.0
    return tuple(float(v) for v in arr)


def _landmarks_for_box(
    cx: float,
    cy: float,
    w: float = 0.14,
    h: float = 0.24,
    mouth_open_offset: float = 0.0,
) -> Tuple[Tuple[float, float], ...]:
    eye_y = cy - 0.14 * h
    nose_y = cy + 0.02 * h
    mouth_y = cy + 0.20 * h + mouth_open_offset * h
    return (
        (cx - 0.18 * w, eye_y),
        (cx + 0.18 * w, eye_y),
        (cx, nose_y),
        (cx - 0.15 * w, mouth_y),
        (cx + 0.15 * w, mouth_y),
    )


def _draw_synthetic_face(
    h: int,
    w: int,
    cx: float,
    cy: float,
    fw: float = 0.18,
    fh: float = 0.30,
    mouth_open: float = 0.0,
    brightness_shift: int = 0,
) -> Tuple[np.ndarray, FaceBox]:
    img = np.full((h, w, 3), np.clip(35 + brightness_shift, 0, 255), dtype=np.uint8)
    x1 = max(0, int(round((cx - 0.5 * fw) * w)))
    x2 = min(w, int(round((cx + 0.5 * fw) * w)))
    y1 = max(0, int(round((cy - 0.5 * fh) * h)))
    y2 = min(h, int(round((cy + 0.5 * fh) * h)))
    skin = np.clip(np.array([205, 165, 130]) + brightness_shift, 0, 255).astype(np.uint8)
    img[y1:y2, x1:x2] = skin

    # Eyes
    ey = int(round((cy - 0.14 * fh) * h))
    elx = int(round((cx - 0.18 * fw) * w))
    erx = int(round((cx + 0.18 * fw) * w))
    img[max(0, ey - 5) : min(h, ey + 5), max(0, elx - 8) : min(w, elx + 8)] = [20, 20, 25]
    img[max(0, ey - 5) : min(h, ey + 5), max(0, erx - 8) : min(w, erx + 8)] = [20, 20, 25]

    # Mouth (dark opening grows with mouth_open in [0, 1])
    my = int(round((cy + 0.20 * fh) * h))
    mlx = int(round((cx - 0.16 * fw) * w))
    mrx = int(round((cx + 0.16 * fw) * w))
    half_open = max(2, int(round((0.02 + 0.10 * mouth_open) * fh * h)))
    img[max(0, my - half_open) : min(h, my + half_open), max(0, mlx) : min(w, mrx)] = [25, 15, 20]

    lms = _landmarks_for_box(cx, cy, fw, fh, mouth_open_offset=0.05 * mouth_open)
    box = FaceBox(
        x1=cx - 0.5 * fw,
        y1=cy - 0.5 * fh,
        x2=cx + 0.5 * fw,
        y2=cy + 0.5 * fh,
        score=0.95,
        landmarks=lms,
        track_id=1,
    )
    return img, box


# ============================================================================
# 1. High-Res Landmark-Anchored ASD & Audio-Visual Correlation
# ============================================================================


def test_highres_mouth_motion_rejects_head_shift_and_lighting_flash() -> None:
    h, w = 720, 1280
    fr_closed, box_1 = _draw_synthetic_face(h, w, cx=0.50, cy=0.45, mouth_open=0.0)
    # Pure rigid head translation + lighting flash, mouth still closed
    fr_shifted, box_2 = _draw_synthetic_face(h, w, cx=0.54, cy=0.48, mouth_open=0.0, brightness_shift=35)
    # Actual mouth opening at same position
    fr_open, box_open = _draw_synthetic_face(h, w, cx=0.50, cy=0.45, mouth_open=1.0)

    rigid_motion = compute_mouth_motion(fr_closed, fr_shifted, box_2, prev_box=box_1)
    speech_motion = compute_mouth_motion(fr_closed, fr_open, box_open, prev_box=box_1)

    assert rigid_motion < 0.35, f"Rigid head translation/flash leaked into mouth_motion={rigid_motion}"
    assert speech_motion > 0.65, f"Real mouth opening too weak: mouth_motion={speech_motion}"
    assert speech_motion > rigid_motion * 2.0


def test_av_correlation_penalizes_silent_movement_and_elects_synced_speaker() -> None:
    # Person A (left) moves mouth in sync with speech bursts [0..1.0s] & [2.0..3.0s].
    # Person B (right) moves mouth heavily during silence [1.0..2.0s] (silent laugh/nod) and is still during speech.
    times = [round(i * 0.2, 2) for i in range(16)]  # 0.0 .. 3.0s
    audio_curve = []
    sampled = []
    for t in times:
        is_speech = (t < 0.95) or (t >= 1.95)
        a_val = 0.85 if is_speech else 0.02
        audio_curve.append((t, a_val))

        m_a = 0.80 if is_speech else 0.02
        m_b = 0.02 if is_speech else 0.95  # Laughing/moving in silence!
        f_a = FaceBox(0.15, 0.20, 0.29, 0.50, score=0.95, mouth_motion=m_a, track_id=1)
        f_b = FaceBox(0.71, 0.20, 0.85, 0.50, score=0.95, mouth_motion=m_b, track_id=2)
        sampled.append((t, [f_a, f_b]))

    av_scores = compute_av_speaker_scores(sampled, audio_energy_curve=audio_curve, window_s=0.80)
    # During speech (t=0.4, idx=2), A's AV score strongly dominates B
    assert av_scores[(2, 0)] > 0.45
    assert av_scores[(2, 1)] < 0.15
    # During silence (t=1.4, idx=7), B's silent mouth motion is strongly penalized
    assert av_scores[(7, 1)] < 0.15

    # build_crop_track with audio_energy_curve locks onto A and never jumps to silent-laughing B
    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        tracking_mode="follow_speaker",
        audio_energy_curve=audio_curve,
    )
    assert all(kf.x < 400 for kf in kfs), "Camera jumped to person moving in silence!"


def test_extract_vocal_energy_envelope_on_real_ffmpeg_audio(tmp_path: Path) -> None:
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    # 1.5s loud 600Hz tone + 1.5s silence
    mp4_path = tmp_path / "tone_silence.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=25:d=3.0",
            "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=16000:duration=1.5",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000:duration=1.5",
            "-filter_complex", "[1:a][2:a]concat=n=2:v=0:a=1[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )
    env = extract_vocal_energy_envelope(mp4_path, start_time=0.0, end_time=3.0, hop_s=0.05)
    assert len(env) >= 40
    early = [v for t, v in env if 0.2 <= t <= 1.2]
    late = [v for t, v in env if 1.8 <= t <= 2.8]
    assert early and late
    assert float(np.mean(early)) > 0.35
    assert float(np.mean(late)) < 0.15
    assert float(np.mean(early)) > float(np.mean(late)) * 3.0


# ============================================================================
# 2. Whisper Pause / Turn-Aligned Speaker Switching
# ============================================================================


def test_whisper_turn_alignment_never_cuts_mid_word_and_blocks_ping_pong() -> None:
    words = [
        # Turn 1: [0.0..1.4] continuous phrase (gap < 0.1s)
        TranscriptionWord(word="olha", start=0.10, end=0.50),
        TranscriptionWord(word="isso", start=0.55, end=0.95),
        TranscriptionWord(word="aqui", start=1.00, end=1.40),
        # Pause >= 0.25s (1.40 -> 1.80, midpoint 1.60)
        # Turn 2: brief 0.35s backchannel [1.80..2.15] -> should be absorbed (no ping-pong)
        TranscriptionWord(word="sim!", start=1.80, end=2.15),
        # Turn 3: [2.45..3.80]
        TranscriptionWord(word="então", start=2.45, end=3.00),
        TranscriptionWord(word="vamos", start=3.05, end=3.80),
    ]
    turns = segment_speech_turns(words, pause_threshold_s=0.25)
    assert len(turns) == 3
    # No turn boundary falls inside any word
    for ts_s, ts_e in turns:
        for w in words:
            assert not (w.start + 1e-3 < ts_s < w.end - 1e-3)
            assert not (w.start + 1e-3 < ts_e < w.end - 1e-3)

    # Now test build_crop_track:
    # Speaker B dominates mid-way through Turn 1 (t=0.8..1.2), but Turn 1 belongs to A overall;
    # Speaker B also dominates Turn 2 (short 0.35s backchannel < dwell=0.8s) and returns to A in Turn 3,
    # OR if Turn 3 is B (long turn), switch must happen cleanly at pause boundary (t >= 1.5), NEVER mid-word!
    long_words = [
        TranscriptionWord(word="eu", start=0.10, end=0.50),
        TranscriptionWord(word="falo", start=0.55, end=1.05),
        TranscriptionWord(word="tudo", start=1.10, end=1.50),
        # Pause 1.50 -> 1.90 (split ~1.70)
        TranscriptionWord(word="agora", start=1.90, end=2.40),
        TranscriptionWord(word="respondo", start=2.45, end=3.00),
        TranscriptionWord(word="tudo", start=3.05, end=3.60),
    ]
    sampled = []
    for i in range(19):  # 0.0 .. 3.6s step 0.2s
        t = round(i * 0.2, 2)
        # During Turn 1, A is dominant early (0.0..0.6) and overall, B briefly spikes at 1.0..1.4 mid-word "falo"/"tudo"
        if t < 1.0:
            ma, mb = 0.90, 0.05
        elif t < 1.6:
            ma, mb = 0.40, 0.65  # Mid-word spike at end of Turn 1
        else:
            ma, mb = 0.05, 0.95  # B owns Turn 2 completely
        sampled.append((
            t,
            [
                FaceBox(0.15, 0.20, 0.29, 0.50, score=0.95, mouth_motion=ma, track_id=1),
                FaceBox(0.71, 0.20, 0.85, 0.50, score=0.95, mouth_motion=mb, track_id=2),
            ],
        ))

    kfs = build_crop_track(
        sampled_faces=sampled,
        scene_cuts=[],
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        tracking_mode="follow_speaker",
        camera_stability="dynamic",
        words=long_words,
        turn_pause_s=0.25,
    )
    cut_kfs = [kf for kf in kfs if kf.is_cut]
    assert len(cut_kfs) == 1
    # Switch must occur at Turn 2 (>= 1.70s), NOT mid-word at 1.0..1.4s!
    assert cut_kfs[0].timestamp >= 1.70


# ============================================================================
# 3. Dynamic Dual-Cam Split (cam1 + cam2 sendcmd) + Central-Divider Subtitles
# ============================================================================


def test_dynamic_dual_cam_filtergraph_and_dual_sendcmd_generation(tmp_path: Path) -> None:
    fg_5050 = build_dual_cam_split_filtergraph(
        source_width=1920,
        source_height=1080,
        cam1_crop=(100, 100, 500, 440),
        cam2_crop=(1300, 100, 500, 440),
        track_cmd_cam1="c1.cmd",
        track_cmd_cam2="c2.cmd",
        track_filter_cam1="crop@track_cam1",
        track_filter_cam2="crop@track_cam2",
    )
    assert "sendcmd=f='c1.cmd',crop@track_cam1=" in fg_5050
    assert "sendcmd=f='c2.cmd',crop@track_cam2=" in fg_5050
    assert "vstack=inputs=2" in fg_5050

    fg_2plus1 = build_dual_cam_split_filtergraph(
        source_width=1920,
        source_height=1080,
        cam1_crop=(40, 40, 420, 420),
        cam2_crop=(1460, 40, 420, 420),
        gameplay_crop=(500, 0, 920, 1080),
        track_cmd_cam1="c1.cmd",
        track_cmd_cam2="c2.cmd",
    )
    assert "sendcmd=f='c1.cmd'" in fg_2plus1
    assert "sendcmd=f='c2.cmd'" in fg_2plus1
    assert "hstack=inputs=2" in fg_2plus1

    # _build_intervals_for_vis generates independent cam1 & cam2 .cmd scripts
    sampled_dual = []
    for i in range(7):  # 0.0 .. 3.0s
        t = round(i * 0.5, 2)
        dx1 = 0.04 * i
        dx2 = -0.04 * i
        sampled_dual.append((
            t,
            [
                FaceBox(0.10 + dx1, 0.22, 0.22 + dx1, 0.48, score=0.95, track_id=1),
                FaceBox(0.80 + dx2, 0.22, 0.92 + dx2, 0.48, score=0.95, track_id=2),
            ],
        ))
    vis = VisionAnalysis(scene_cuts=[], keyframes=[], faces_detected_count=14, sampled_faces=sampled_dual)
    preset = CreatorPreset(
        creator_id="dual_dyn",
        name="Dual Dynamic",
        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_face_tracking=True,
        camera_stability="dynamic",
        scene_adaptive_layout=False,
        auto_relocate_webcam=False,
    )
    eng = VideoRenderEngine(enable_face_tracking=True)
    segs = eng._build_intervals_for_vis(
        vis=vis,
        seg_duration=3.0,
        offset_base=0.0,
        source_w=1920,
        source_h=1080,
        preset=preset,
        work_dir=tmp_path,
        clip_id="dual_test",
        seg_prefix="sc",
    )
    assert len(segs) == 1
    seg = segs[0]
    assert seg.decision.layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert seg.track_cmd_filename is not None and (tmp_path / seg.track_cmd_filename).is_file()
    assert seg.track_cmd_cam2_filename is not None and (tmp_path / seg.track_cmd_cam2_filename).is_file()
    assert seg.track_cmd_filename != seg.track_cmd_cam2_filename
    assert seg.track_filter_name in (tmp_path / seg.track_cmd_filename).read_text(encoding="utf-8")
    assert seg.track_filter_cam2 in (tmp_path / seg.track_cmd_cam2_filename).read_text(encoding="utf-8")


def test_real_ffmpeg_dynamic_dual_cam_render_and_central_subtitles(
    isolate_autoclip_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert ffmpeg_bin and ffprobe_bin

    # 1280x720 video: left half black, right half white (cam1 moves black->white or vice versa)
    src_mp4 = tmp_path / "dual_src.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=25:d=2.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2.5",
            "-filter_complex", "[0:v]drawbox=x=320:y=0:w=640:h=720:color=white:t=fill[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    # Cam1 moves from left-black (cx=0.12) to center-white (cx=0.38)
    # Cam2 moves from right-black (cx=0.88) to center-white (cx=0.62)
    sampled = [
        (0.0, [FaceBox(0.06, 0.25, 0.18, 0.55, score=0.95, track_id=1), FaceBox(0.82, 0.25, 0.94, 0.55, score=0.95, track_id=2)]),
        (0.6, [FaceBox(0.16, 0.25, 0.28, 0.55, score=0.95, track_id=1), FaceBox(0.72, 0.25, 0.84, 0.55, score=0.95, track_id=2)]),
        (1.2, [FaceBox(0.32, 0.25, 0.44, 0.55, score=0.95, track_id=1), FaceBox(0.56, 0.25, 0.68, 0.55, score=0.95, track_id=2)]),
        (2.0, [FaceBox(0.34, 0.25, 0.46, 0.55, score=0.95, track_id=1), FaceBox(0.54, 0.25, 0.66, 0.55, score=0.95, track_id=2)]),
    ]
    vis = VisionAnalysis(scene_cuts=[], keyframes=[], faces_detected_count=8, sampled_faces=sampled)
    import src.video_engine.renderer as renderer_mod
    monkeypatch.setattr(renderer_mod, "analyze_video_segment_vision", lambda **kwargs: vis)

    preset = CreatorPreset(
        creator_id="dual_e2e",
        name="Dual E2E",
        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
        tracking_mode=TrackingMode.FOLLOW_SPEAKER,
        auto_face_tracking=True,
        camera_stability="dynamic",
        enable_cold_open=False,
        subtitle_preset=SubtitlePreset(font_size=56, margin_v=280, alignment=2),
    )
    cand = ClipCandidate(clip_id="dual_e2e_1", start_time=0.0, end_time=2.5, virality_score=90.0)
    words = [TranscriptionWord(word="DUAL", start=0.2, end=1.0), TranscriptionWord(word="CAM", start=1.1, end=2.0)]

    work_dir = tmp_path / "work_dual_e2e"
    out_mp4 = tmp_path / "dual_e2e.mp4"
    engine = VideoRenderEngine(threads=2, ffmpeg_path=ffmpeg_bin, encoder="libx264", enable_face_tracking=True)
    res = engine.render_clip(
        source_video_path=src_mp4,
        clip=cand,
        words=words,
        preset=preset,
        output_path=out_mp4,
        temp_dir=work_dir,
        cleanup_temp=False,
    )
    assert res.is_valid
    assert res.metrics["face_tracking"] is True
    assert probe_video_dimensions(out_mp4, ffprobe_path=ffprobe_bin) == (1080, 1920)

    # Automatic central-divider MarginV (~926) applied in ASS without manual override
    ass_text = (work_dir / "dual_e2e_1_subs.ass").read_text(encoding="utf-8")
    assert ",926,1" in ass_text

    # Manual override preserves user MarginV
    work_ov = tmp_path / "work_dual_ov"
    out_ov = tmp_path / "dual_ov.mp4"
    res_ov = engine.render_clip(
        source_video_path=src_mp4,
        clip=cand,
        words=words,
        preset=preset,
        output_path=out_ov,
        temp_dir=work_ov,
        render_override=ClipRenderOverride(subtitle_margin_v=180),
        cleanup_temp=False,
    )
    assert res_ov.is_valid
    ass_ov = (work_ov / "dual_e2e_1_subs.ass").read_text(encoding="utf-8")
    assert ",180,1" in ass_ov

    # Mixed Hybrid Director ASS per-segment MarginV test
    ass_mixed = tmp_path / "mixed.ass"
    compile_ass_subtitles(
        words=[
            TranscriptionWord(word="SOLO", start=0.2, end=1.0),
            TranscriptionWord(word="DUO", start=3.2, end=4.0),
        ],
        clip=ClipCandidate(clip_id="mix", start_time=0.0, end_time=5.0),
        preset=SubtitlePreset(margin_v=280),
        output_path=ass_mixed,
        segment_margin_v_overrides=[(2.5, 5.0, 926)],
    )
    mixed_lines = [ln for ln in ass_mixed.read_text(encoding="utf-8").splitlines() if ln.startswith("Dialogue:")]
    assert len(mixed_lines) == 2
    assert mixed_lines[0].split(",")[7] == "0"
    assert mixed_lines[1].split(",")[7] == "926"


# ============================================================================
# 4. Participant Clustering (2, 3+) & Hybrid Multi-Camera Director
# ============================================================================


def test_cluster_scene_participants_and_hybrid_director_transitions() -> None:
    emb1, emb2, emb3 = _unit_vec(1), _unit_vec(2), _unit_vec(3)

    # 3 participants: A (left, track_id=1) leans 0.16 across frames -> stays 1 participant via track_id!
    # Timeline (12s, 0.5s step -> 25 frames):
    # - [0.0 .. 5.0s]: A monologue (A av=0.85, B=0.02, C=0.02) -> >= 4.0s -> FACE_TRACKING_9_16
    # - [5.0 .. 9.0s]: A & B rapid dialogue (A & B both active, C silent/absent) -> DUAL_CAM_SPLIT (50/50)
    # - [9.0 .. 12.0s]: A, B, C all 3 reacting together -> IRL_LETTERBOX_BLUR
    sampled = []
    for i in range(25):
        t = round(i * 0.5, 2)
        lean = 0.08 * math.sin(t)  # Big lean that would break d<0.14 spatial-only clustering!
        if t < 5.0:
            faces = [
                FaceBox(0.10 + lean, 0.25, 0.22 + lean, 0.55, score=0.95, embedding=emb1, track_id=1, av_speaker_score=0.85),
                FaceBox(0.45, 0.25, 0.57, 0.55, score=0.94, embedding=emb2, track_id=2, av_speaker_score=0.02),
                FaceBox(0.78, 0.25, 0.90, 0.55, score=0.94, embedding=emb3, track_id=3, av_speaker_score=0.02),
            ]
        elif t < 9.0:
            faces = [
                FaceBox(0.10 + lean, 0.25, 0.22 + lean, 0.55, score=0.95, embedding=emb1, track_id=1, av_speaker_score=0.72),
                FaceBox(0.45, 0.25, 0.57, 0.55, score=0.94, embedding=emb2, track_id=2, av_speaker_score=0.68),
                FaceBox(0.78, 0.25, 0.90, 0.55, score=0.94, embedding=emb3, track_id=3, av_speaker_score=0.02),
            ]
        else:
            faces = [
                FaceBox(0.10 + lean, 0.25, 0.22 + lean, 0.55, score=0.95, embedding=emb1, track_id=1, av_speaker_score=0.62),
                FaceBox(0.45, 0.25, 0.57, 0.55, score=0.94, embedding=emb2, track_id=2, av_speaker_score=0.60),
                FaceBox(0.78, 0.25, 0.90, 0.55, score=0.94, embedding=emb3, track_id=3, av_speaker_score=0.58),
            ]
        sampled.append((t, faces))

    participants = cluster_scene_participants([fs for _, fs in sampled])
    assert len(participants) == 3

    collab_preset = load_preset("collab_multicam")
    assert collab_preset.multi_cam_behavior == MultiCamBehavior.AUTO_SPLIT

    segs = plan_hybrid_multicam_segments(
        sampled_faces=sampled,
        seg_duration=12.0,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=collab_preset,
    )
    assert len(segs) == 3
    assert segs[0][2].layout_mode == LayoutMode.FACE_TRACKING_9_16
    assert 1 in segs[0][2].focus_track_ids
    assert segs[1][2].layout_mode == LayoutMode.DUAL_CAM_SPLIT
    assert segs[2][2].layout_mode == LayoutMode.IRL_LETTERBOX_BLUR
    for s, e, _dec in segs:
        assert (e - s) >= 2.0, f"Segment shorter than 2.0s: {(s, e)}"

    # Short 1.0s solo island inside Dual-Cam must NOT create a frantic < 2.0s cut
    island_sampled = []
    for i in range(13):  # 0.0 .. 6.0s
        t = round(i * 0.5, 2)
        if 2.0 <= t <= 3.0:
            a1, a2 = 0.85, 0.02
        else:
            a1, a2 = 0.70, 0.65
        island_sampled.append((
            t,
            [
                FaceBox(0.12, 0.25, 0.24, 0.55, score=0.95, embedding=emb1, track_id=1, av_speaker_score=a1),
                FaceBox(0.76, 0.25, 0.88, 0.55, score=0.95, embedding=emb2, track_id=2, av_speaker_score=a2),
            ],
        ))
    island_segs = plan_hybrid_multicam_segments(
        sampled_faces=island_sampled,
        seg_duration=6.0,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=collab_preset,
    )
    assert len(island_segs) == 1
    assert island_segs[0][2].layout_mode == LayoutMode.DUAL_CAM_SPLIT


def test_3plus_group_reaction_resolve_scene_crops_and_builtin_presets() -> None:
    f1 = FaceBox(0.10, 0.25, 0.22, 0.55, score=0.95, track_id=1, av_speaker_score=0.55)
    f2 = FaceBox(0.44, 0.25, 0.56, 0.55, score=0.95, track_id=2, av_speaker_score=0.52)
    f3 = FaceBox(0.78, 0.25, 0.90, 0.55, score=0.95, track_id=3, av_speaker_score=0.50)

    collab = load_preset("default")
    dec = resolve_scene_crops(
        faces_per_frame=[[f1, f2, f3]] * 4,
        webcam_boxes=[],
        source_width=1920,
        source_height=1080,
        preset=collab,
    )
    assert dec.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR

    # Verify built-in default preset loads cleanly with Auto Director v2 compatibility
    p = load_preset("default")
    assert p.creator_id == "default"
    assert p.profile_version == 2
