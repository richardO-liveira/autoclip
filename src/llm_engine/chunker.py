"""Sliding window chunker and IoU interval deduplication for AutoClip LLM engine."""

from bisect import bisect_left, bisect_right
import re
from typing import List, Optional, Tuple
from src.core.models import ClipCandidate, NormalizedSignalPoint, TranscriptionData, TranscriptionWord


def calculate_temporal_iou(start1: float, end1: float, start2: float, end2: float) -> float:
    """Calculate temporal Intersection over Union (IoU) between two time intervals."""
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    intersection = max(0.0, inter_end - inter_start)

    union_start = min(start1, start2)
    union_end = max(end1, end2)
    union = max(0.0, union_end - union_start)

    if union <= 0.0:
        return 0.0
    return intersection / union


def _merge_pass(
    clips: List[ClipCandidate],
    iou_threshold: float,
    max_duration: float,
) -> Tuple[List[ClipCandidate], bool]:
    sorted_clips = sorted(clips, key=lambda c: (c.start_time, c.end_time))
    merged: List[ClipCandidate] = []
    changed = False

    for clip in sorted_clips:
        if not merged:
            merged.append(clip)
            continue

        merged_idx: Optional[int] = None
        dup_idx: Optional[int] = None
        matched_iou = 0.0
        for idx in range(len(merged) - 1, -1, -1):
            prev = merged[idx]
            iou = calculate_temporal_iou(prev.start_time, prev.end_time, clip.start_time, clip.end_time)
            inter = max(0.0, min(prev.end_time, clip.end_time) - max(prev.start_time, clip.start_time))
            dur_prev = max(0.001, prev.end_time - prev.start_time)
            dur_clip = max(0.001, clip.end_time - clip.start_time)
            containment = inter / min(dur_prev, dur_clip)
            if iou >= iou_threshold or containment >= 0.75:
                new_start = min(prev.start_time, clip.start_time)
                new_end = max(prev.end_time, clip.end_time)
                if (new_end - new_start) <= max_duration:
                    merged_idx = idx
                    matched_iou = iou
                    break
                if dup_idx is None:
                    dup_idx = idx

        if merged_idx is not None:
            changed = True
            prev = merged[merged_idx]
            new_start = min(prev.start_time, clip.start_time)
            new_end = max(prev.end_time, clip.end_time)
            best_candidate = prev if prev.virality_score >= clip.virality_score else clip
            all_hashtags = list(dict.fromkeys(prev.hashtags + clip.hashtags))
            base_id = re.sub(r"(?:_merged)+$", "", best_candidate.clip_id) or "clip"

            merged_candidate = ClipCandidate(
                clip_id=f"{base_id}_merged",
                start_time=new_start,
                end_time=new_end,
                cold_open_start=best_candidate.cold_open_start,
                cold_open_end=best_candidate.cold_open_end,
                virality_score=max(prev.virality_score, clip.virality_score),
                hook_strength=max(prev.hook_strength, clip.hook_strength),
                suggested_title_overlay=best_candidate.suggested_title_overlay,
                caption_text=best_candidate.caption_text,
                hashtags=all_hashtags,
                reasoning=best_candidate.reasoning or f"Merged intervals [{prev.start_time:.1f}, {prev.end_time:.1f}] and [{clip.start_time:.1f}, {clip.end_time:.1f}] (IoU: {matched_iou:.3f})",
            )
            merged[merged_idx] = merged_candidate
        elif dup_idx is not None:
            changed = True
            if clip.virality_score > merged[dup_idx].virality_score:
                merged[dup_idx] = clip
        else:
            merged.append(clip)

    return merged, changed


def merge_overlapping_clips(
    clips: List[ClipCandidate],
    iou_threshold: float = 0.40,
    max_duration: float = 65.0,
) -> List[ClipCandidate]:
    """Merge clip candidates whose temporal overlap IoU >= iou_threshold until convergence."""
    if not clips:
        return []

    current = list(clips)
    for _ in range(len(clips) + 1):
        current, changed = _merge_pass(current, iou_threshold=iou_threshold, max_duration=max_duration)
        if not changed:
            break
    return current


def build_window_prompt_text(
    words: List[TranscriptionWord],
    signals: List[NormalizedSignalPoint],
    window_start: float,
    window_end: float,
) -> str:
    """Format transcription words enriched with hype metrics for LLM input."""
    window_words = sorted(
        (w for w in words if w.end >= window_start and w.start <= window_end),
        key=lambda w: (w.start, w.end),
    )
    if not window_words:
        return "Nenhuma fala detectada nesta janela de tempo."

    # Sort signals once by timestamp so each chunk can aggregate peak/mean over [chunk_start, chunk_end]
    sorted_signals = sorted(signals, key=lambda p: p.timestamp) if signals else []
    signal_times = [float(p.timestamp) for p in sorted_signals]

    lines: list[str] = []
    current_chunk: list[str] = []
    chunk_start: Optional[float] = None
    prev_end: Optional[float] = None

    def _flush_chunk(c_start: float, c_end: float, chunk_words: list[str]) -> None:
        chunk_signals: List[NormalizedSignalPoint] = []
        if sorted_signals:
            lo = bisect_left(signal_times, c_start)
            hi = bisect_right(signal_times, c_end)
            if hi > lo:
                chunk_signals = sorted_signals[lo:hi]
            else:
                target_t = (c_start + c_end) / 2.0
                pos = bisect_left(signal_times, target_t)
                best_sig = None
                best_dist = 2.0001
                for cand_pos in (pos - 1, pos):
                    if 0 <= cand_pos < len(sorted_signals):
                        dist = abs(signal_times[cand_pos] - target_t)
                        if dist < best_dist:
                            best_dist = dist
                            best_sig = sorted_signals[cand_pos]
                if best_sig is not None:
                    chunk_signals = [best_sig]

        if chunk_signals:
            peak_hype = max(s.composite_hype_score for s in chunk_signals)
            peak_rms = max(s.audio_rms_db for s in chunk_signals)
            mean_rms = sum(s.audio_rms_db for s in chunk_signals) / len(chunk_signals)
            hype_str = (
                f"Hype: {int(round(peak_hype * 100))}/100, "
                f"RMS: {peak_rms:.1f}dB (avg {mean_rms:.1f}dB)"
            )
        else:
            hype_str = "Hype: N/A"

        lines.append(
            f"[{c_start:06.1f}s -> {c_end:06.1f}s] [{hype_str}] {' '.join(chunk_words)}"
        )

    last_idx = len(window_words) - 1
    for idx, w in enumerate(window_words):
        if current_chunk and prev_end is not None and (w.start - prev_end) >= 3.0:
            assert chunk_start is not None
            _flush_chunk(chunk_start, prev_end, current_chunk)
            current_chunk = []
            chunk_start = None
        if chunk_start is None:
            chunk_start = w.start
        current_chunk.append(w.word)
        prev_end = max(w.start, w.end)
        # Group into ~10-second readable conversational blocks
        if (prev_end - chunk_start) >= 10.0 or idx == last_idx:
            _flush_chunk(chunk_start, prev_end, current_chunk)
            current_chunk = []
            chunk_start = None
            prev_end = None

    return "\n".join(lines)
