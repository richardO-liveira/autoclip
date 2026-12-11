"""Scene cut detection and word-safe clip boundary snapping using PyAV + NumPy."""

import logging
import math
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import av
import numpy as np

from src.core.models import ClipCandidate, TranscriptionWord

logger = logging.getLogger(__name__)


def _is_attached_pic_stream(stream: object) -> bool:
    """Return True if a PyAV video stream is static cover art (attached_pic)."""
    disp = getattr(stream, "disposition", None)
    if disp is None:
        return False
    try:
        attached_flag = getattr(getattr(av.stream, "Disposition", None), "attached_pic", None)
        if attached_flag is not None and bool(disp & attached_flag):
            return True
    except Exception:
        pass
    return "attached_pic" in str(disp).lower()


def _extract_rotation_ccw_deg(frame: object, stream: object) -> int:
    """Return counterclockwise display rotation in {0, 90, 180, 270} degrees."""
    rot = getattr(frame, "rotation", None)
    rot_val: float = 0.0
    if isinstance(rot, (int, float)) and math.isfinite(float(rot)) and rot != 0:
        rot_val = float(rot)
    else:
        side_data = getattr(frame, "side_data", None)
        if side_data:
            try:
                it = side_data.values() if isinstance(side_data, dict) else iter(side_data)
                for sd in it:
                    sd_rot = sd.get("rotation") if isinstance(sd, dict) else getattr(sd, "rotation", None)
                    if isinstance(sd_rot, (int, float)) and math.isfinite(float(sd_rot)) and sd_rot != 0:
                        rot_val = float(sd_rot)
                        break
            except Exception:
                pass
    if rot_val == 0.0:
        meta = getattr(stream, "metadata", None)
        if isinstance(meta, dict):
            for mk, mv in meta.items():
                if str(mk).lower() == "rotate" and mv is not None:
                    try:
                        # Stream metadata 'rotate' is clockwise; invert to match frame.rotation (CCW).
                        parsed = -float(mv)
                        rot_val = parsed if math.isfinite(parsed) else 0.0
                    except (TypeError, ValueError):
                        rot_val = 0.0
                    break
    if not math.isfinite(rot_val):
        return 0
    norm = int(round(rot_val)) % 360
    return norm if norm in (90, 180, 270) else 0


def _resolve_base_pts_s(container: object, stream: object) -> Optional[float]:
    """Resolve base presentation timestamp offset in seconds for container/stream."""
    time_base = getattr(stream, "time_base", None)
    c_start = getattr(container, "start_time", None)
    if isinstance(c_start, (int, float)) and abs(c_start) < 10**15:
        return float(c_start) / float(av.time_base)
    s_start = getattr(stream, "start_time", None)
    if isinstance(s_start, (int, float)) and time_base is not None and abs(s_start) < 10**15:
        return float(s_start * time_base)
    return None


def iter_sampled_video_frames(
    video_path: Union[str, Path],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    sample_fps: float = 8.0,
) -> Iterator[Tuple[float, av.VideoFrame]]:
    """Decode and yield sampled PyAV VideoFrames in [start_time, end_time] with source timestamps."""
    path = Path(video_path)
    if not path.is_file():
        return

    min_step = 1.0 / max(0.5, float(sample_fps))
    start_t = max(0.0, float(start_time))
    end_t = float(end_time) if end_time is not None else None

    with av.open(str(path)) as container:
        video_streams = [
            s
            for s in container.streams
            if s.type == "video" and not _is_attached_pic_stream(s)
        ]
        if not video_streams:
            return
        stream = video_streams[0]
        stream.thread_type = "AUTO"
        time_base = getattr(stream, "time_base", None)

        base_pts_s = _resolve_base_pts_s(container, stream)

        if start_t > 0.5:
            try:
                seek_s = (base_pts_s + start_t) if base_pts_s is not None else start_t
                container.seek(int(seek_s * av.time_base), any_frame=False, backward=True)
            except Exception:
                pass

        next_sample_t = start_t

        def _iter_frames():
            if hasattr(container, "demux"):
                for packet in container.demux(stream):
                    try:
                        frames = packet.decode()
                    except Exception as exc:
                        logger.debug("Skipping corrupt video packet during PyAV decode: %s", exc)
                        continue
                    for frame in frames:
                        yield frame
            else:
                it = iter(container.decode(stream))
                while True:
                    try:
                        yield next(it)
                    except StopIteration:
                        break
                    except Exception as exc:
                        logger.debug("Skipping corrupt video frame during PyAV decode: %s", exc)
                        continue

        for frame in _iter_frames():
            if frame.time is not None:
                raw_t = float(frame.time)
            elif frame.pts is not None and time_base is not None:
                raw_t = float(frame.pts * time_base)
            else:
                continue

            if base_pts_s is None:
                base_pts_s = raw_t if start_t <= 0.5 else 0.0
            frame_t = raw_t - base_pts_s

            if frame_t < start_t - 0.02:
                continue
            if end_t is not None and frame_t > end_t + 0.05:
                break

            if frame_t >= next_sample_t - 1e-4:
                rot_ccw = _extract_rotation_ccw_deg(frame, stream)
                out_frame = frame
                if rot_ccw in (90, 180, 270):
                    try:
                        k = rot_ccw // 90
                        rgb_arr = frame.to_ndarray(format="rgb24")
                        rot_arr = np.ascontiguousarray(np.rot90(rgb_arr, k=k))
                        rot_frame = av.VideoFrame.from_ndarray(rot_arr, format="rgb24")
                        rot_frame.pts = getattr(frame, "pts", None)
                        rot_frame.time_base = getattr(frame, "time_base", None) or time_base
                        out_frame = rot_frame
                    except Exception as rot_exc:
                        logger.debug("Skipping frame rotation fallback (%s): %s", rot_ccw, rot_exc)
                yield frame_t, out_frame
                next_sample_t = frame_t + min_step


def detect_scene_cuts_from_luma(
    frames_gray: Iterable[Tuple[float, np.ndarray]],
    mad_threshold: float = 26.0,
    hist_threshold: float = 0.42,
    min_shot_len_s: float = 0.60,
) -> List[float]:
    """Detect shot transition timestamps from consecutive downsampled grayscale frames."""
    it = iter(frames_gray)
    first = next(it, None)
    if first is None:
        return []

    cuts: List[float] = []
    last_cut_t = -min_shot_len_s
    prev_t, prev_gray = first
    prev_hist = _normalized_luma_hist(prev_gray)

    for cur_t, cur_gray in it:
        cur_hist = _normalized_luma_hist(cur_gray)
        if cur_gray.shape == prev_gray.shape:
            mad = float(np.mean(np.abs(cur_gray.astype(np.int16) - prev_gray.astype(np.int16))))
        else:
            mad = mad_threshold
        hist_diff = 0.5 * float(np.sum(np.abs(cur_hist - prev_hist)))

        is_cut = (mad >= mad_threshold and hist_diff >= hist_threshold * 0.65) or (
            hist_diff >= hist_threshold
        )
        if is_cut and (cur_t - last_cut_t) >= min_shot_len_s:
            cuts.append(round(float(cur_t), 3))
            last_cut_t = float(cur_t)

        prev_t, prev_gray, prev_hist = cur_t, cur_gray, cur_hist

    return cuts


def _normalized_luma_hist(gray: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(gray, bins=16, range=(0, 256))
    total = float(hist.sum())
    if total <= 0.0:
        return np.zeros(16, dtype=np.float32)
    return hist.astype(np.float32) / total


def detect_scene_cuts(
    video_path: Union[str, Path],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    sample_fps: float = 8.0,
    mad_threshold: float = 26.0,
    hist_threshold: float = 0.42,
    min_shot_len_s: float = 0.60,
) -> List[float]:
    """Decode video window via PyAV and return timestamps of detected scene cuts in O(1) memory."""
    def _iter_luma_frames() -> Iterator[Tuple[float, np.ndarray]]:
        for frame_t, frame in iter_sampled_video_frames(
            video_path,
            start_time=start_time,
            end_time=end_time,
            sample_fps=sample_fps,
        ):
            try:
                gray = frame.reformat(width=160, height=90, format="gray").to_ndarray()
            except Exception as exc:
                logger.debug("Skipping unreadable frame during scene cut luma conversion: %s", exc)
                continue
            yield (frame_t, gray)

    return detect_scene_cuts_from_luma(
        _iter_luma_frames(),
        mad_threshold=mad_threshold,
        hist_threshold=hist_threshold,
        min_shot_len_s=min_shot_len_s,
    )


def refine_scene_cuts_frame_exact(
    video_path: Union[str, Path],
    candidate_cuts: Sequence[float],
    start_time: float,
    end_time: float,
    window_before_s: float = 0.25,
    window_after_s: float = 0.10,
) -> List[float]:
    """Refine coarse candidate scene cut timestamps to exact native-frame transitions via PyAV."""
    if not candidate_cuts:
        return []
    raw_sorted = sorted(float(c) for c in candidate_cuts)
    path = Path(video_path)
    if not path.is_file():
        return [round(c, 3) for c in raw_sorted]

    win_before = max(0.0, float(window_before_s))
    win_after = max(0.0, float(window_after_s))
    seg_start = max(0.0, float(start_time))
    seg_end = max(seg_start, float(end_time))

    try:
        container_ctx = av.open(str(path))
    except Exception as exc:
        logger.debug("Skipping frame-exact scene cut refinement (open failed): %s", exc)
        return [round(c, 3) for c in raw_sorted]

    refined: List[float] = []
    try:
        with container_ctx as container:
            video_streams = [
                s
                for s in container.streams
                if s.type == "video" and not _is_attached_pic_stream(s)
            ]
            if not video_streams:
                return [round(c, 3) for c in raw_sorted]

            stream = video_streams[0]
            stream.thread_type = "AUTO"
            time_base = getattr(stream, "time_base", None)
            base_pts_s = _resolve_base_pts_s(container, stream)

            for cand in raw_sorted:
                win_start = max(seg_start, cand - win_before)
                win_end = min(seg_end, cand + win_after)
                if win_end < win_start:
                    refined.append(round(cand, 3))
                    continue

                decode_start = max(0.0, win_start - 0.08)
                try:
                    seek_s = (base_pts_s + decode_start) if base_pts_s is not None else decode_start
                    container.seek(int(seek_s * av.time_base), any_frame=False, backward=True)
                except Exception:
                    pass

                prev_gray: Optional[np.ndarray] = None
                prev_hist: Optional[np.ndarray] = None
                best_score = -1.0
                best_mad = 0.0
                best_hist_diff = 0.0
                best_t: Optional[float] = None

                for packet in container.demux(stream):
                    try:
                        frames = packet.decode()
                    except Exception:
                        continue
                    stop_window = False
                    for frame in frames:
                        if frame.time is not None:
                            raw_t = float(frame.time)
                        elif frame.pts is not None and time_base is not None:
                            raw_t = float(frame.pts * time_base)
                        else:
                            continue

                        if base_pts_s is None:
                            base_pts_s = raw_t if decode_start <= 0.5 else 0.0
                        frame_t = raw_t - base_pts_s

                        if frame_t < decode_start - 0.02:
                            continue
                        if frame_t > win_end + 0.05:
                            stop_window = True
                            break

                        try:
                            gray = frame.reformat(width=160, height=90, format="gray").to_ndarray()
                        except Exception:
                            continue
                        cur_hist = _normalized_luma_hist(gray)

                        if prev_gray is not None and prev_hist is not None:
                            if (win_start - 1e-4) <= frame_t <= (win_end + 1e-4):
                                if gray.shape == prev_gray.shape:
                                    mad = float(
                                        np.mean(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)))
                                    )
                                else:
                                    mad = 26.0
                                hist_diff = 0.5 * float(np.sum(np.abs(cur_hist - prev_hist)))
                                score = 0.5 * (mad / 26.0) + 0.5 * (hist_diff / 0.42)
                                if score > best_score:
                                    best_score = score
                                    best_mad = mad
                                    best_hist_diff = hist_diff
                                    best_t = frame_t

                        prev_gray = gray
                        prev_hist = cur_hist

                    if stop_window:
                        break

                if best_t is not None and (best_mad >= 10.0 or best_hist_diff >= 0.15):
                    refined.append(round(float(best_t), 3))
                else:
                    refined.append(round(cand, 3))
    except Exception as exc:
        logger.debug("Frame-exact scene cut refinement fallback (%s); keeping coarse cuts.", exc)
        return [round(c, 3) for c in raw_sorted]

    deduped: List[float] = []
    for c in sorted(refined):
        if not deduped or (c - deduped[-1]) >= 0.15:
            deduped.append(c)
    return deduped


def detect_boundary_scene_cuts(
    video_path: Union[str, Path],
    start_time: float,
    end_time: float,
    tolerance_s: float = 1.5,
    sample_fps: float = 8.0,
    mad_threshold: float = 26.0,
    hist_threshold: float = 0.42,
    min_shot_len_s: float = 0.60,
) -> List[float]:
    """Decode only the two boundary windows around start_time and end_time to detect scene cuts."""
    tol = max(0.0, float(tolerance_s))
    s_t = max(0.0, float(start_time))
    e_t = max(s_t, float(end_time))

    w1_start = max(0.0, s_t - tol)
    w1_end = s_t + tol
    w2_start = max(0.0, e_t - tol)
    w2_end = e_t + tol

    if w2_start <= w1_end + 0.25:
        windows = [(min(w1_start, w2_start), max(w1_end, w2_end))]
    else:
        windows = [(w1_start, w1_end), (w2_start, w2_end)]

    cuts: List[float] = []
    for win_start, win_end in windows:
        if win_end <= win_start:
            continue
        cuts.extend(
            detect_scene_cuts(
                video_path,
                start_time=win_start,
                end_time=win_end,
                sample_fps=sample_fps,
                mad_threshold=mad_threshold,
                hist_threshold=hist_threshold,
                min_shot_len_s=min_shot_len_s,
            )
        )

    deduped: List[float] = []
    for c in sorted(cuts):
        if not deduped or (c - deduped[-1]) >= min_shot_len_s:
            deduped.append(c)
    return deduped


def _cuts_any_word(ts: float, words: Sequence[TranscriptionWord], margin_s: float = 0.04) -> bool:
    for w in words:
        if (w.start - margin_s) < ts < (w.end + margin_s):
            return True
    return False


def _drops_spoken_words(
    t_from: float,
    t_to: float,
    words: Sequence[TranscriptionWord],
) -> bool:
    """Return True if shrinking the clip across [t_from, t_to] would drop words."""
    lo, hi = min(t_from, t_to), max(t_from, t_to)
    for w in words:
        mid = 0.5 * (w.start + w.end)
        if lo <= mid <= hi:
            return True
    return False


def snap_candidate_to_scene_cuts(
    candidate: ClipCandidate,
    scene_cuts: Sequence[float],
    words: Sequence[TranscriptionWord] = (),
    duration_target: Tuple[float, float] = (20.0, 65.0),
    tolerance_s: float = 1.5,
    min_padding_s: float = 0.10,
) -> ClipCandidate:
    """Snap clip start/end to nearby scene cuts without bisecting or dropping words."""
    if not scene_cuts:
        return candidate

    orig_start = float(candidate.start_time)
    orig_end = float(candidate.end_time)
    orig_dur = orig_end - orig_start
    if orig_dur <= 1.0:
        return candidate

    min_allowed_dur = max(5.0, min(orig_dur, float(duration_target[0]) * 0.85))
    max_allowed_dur = max(orig_dur, float(duration_target[1]) * 1.10)

    new_start = orig_start
    start_candidates = [c for c in scene_cuts if abs(c - orig_start) <= tolerance_s]
    if start_candidates:
        closest = min(start_candidates, key=lambda c: abs(c - orig_start))
        snapped = max(0.0, round(closest + min_padding_s, 2))
        if (
            not _cuts_any_word(snapped, words)
            and not (snapped > orig_start and _drops_spoken_words(orig_start, snapped, words))
        ):
            new_start = snapped

    new_end = orig_end
    end_candidates = [c for c in scene_cuts if abs(c - orig_end) <= tolerance_s]
    if end_candidates:
        closest = min(end_candidates, key=lambda c: abs(c - orig_end))
        snapped = round(closest - min_padding_s, 2)
        if (
            snapped >= new_start + 1.0
            and not _cuts_any_word(snapped, words)
            and not (snapped < orig_end and _drops_spoken_words(snapped, orig_end, words))
        ):
            new_end = snapped

    new_dur = new_end - new_start
    if new_dur < min_allowed_dur or new_dur > max_allowed_dur:
        return candidate

    if new_start == orig_start and new_end == orig_end:
        return candidate

    return candidate.model_copy(update={"start_time": new_start, "end_time": new_end})
