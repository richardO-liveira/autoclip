"""Sliding window chunker and IoU interval deduplication for AutoClip LLM engine."""

from typing import List, Tuple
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


def merge_overlapping_clips(
    clips: List[ClipCandidate],
    iou_threshold: float = 0.40,
) -> List[ClipCandidate]:
    """Merge clip candidates whose temporal overlap IoU >= iou_threshold."""
    if not clips:
        return []

    sorted_clips = sorted(clips, key=lambda c: (c.start_time, c.end_time))
    merged: List[ClipCandidate] = []

    for clip in sorted_clips:
        if not merged:
            merged.append(clip)
            continue

        prev = merged[-1]
        iou = calculate_temporal_iou(prev.start_time, prev.end_time, clip.start_time, clip.end_time)

        if iou >= iou_threshold:
            new_start = min(prev.start_time, clip.start_time)
            new_end = max(prev.end_time, clip.end_time)

            # Abort merge if unified duration exceeds strict 60.0s YouTube Shorts limit (ALTO-09)
            if (new_end - new_start) > 60.0:
                merged.append(clip)
                continue

            best_candidate = prev if prev.virality_score >= clip.virality_score else clip
            all_hashtags = list(dict.fromkeys(prev.hashtags + clip.hashtags))

            merged_candidate = ClipCandidate(
                clip_id=f"{prev.clip_id}_{clip.clip_id}_merged",
                start_time=new_start,
                end_time=new_end,
                cold_open_start=best_candidate.cold_open_start,
                cold_open_end=best_candidate.cold_open_end,
                virality_score=max(prev.virality_score, clip.virality_score),
                hook_strength=max(prev.hook_strength, clip.hook_strength),
                suggested_title_overlay=best_candidate.suggested_title_overlay,
                caption_text=best_candidate.caption_text,
                hashtags=all_hashtags,
                reasoning=f"Merged intervals [{prev.start_time:.1f}, {prev.end_time:.1f}] and [{clip.start_time:.1f}, {clip.end_time:.1f}] (IoU: {iou:.3f})",
            )
            merged[-1] = merged_candidate
        else:
            merged.append(clip)

    return merged


def build_window_prompt_text(
    words: List[TranscriptionWord],
    signals: List[NormalizedSignalPoint],
    window_start: float,
    window_end: float,
) -> str:
    """Format transcription words enriched with hype metrics for LLM input."""
    window_words = [w for w in words if w.end >= window_start and w.start <= window_end]
    if not window_words:
        return "Nenhuma fala detectada nesta janela de tempo."

    # Map signals by integer second for fast lookup
    signals_by_sec = {int(p.timestamp): p for p in signals}

    lines: list[str] = []
    current_chunk: list[str] = []
    chunk_start = window_words[0].start
    chunk_end = window_words[0].end

    for w in window_words:
        current_chunk.append(w.word)
        chunk_end = w.end
        # Group into ~10-second readable conversational blocks
        if chunk_end - chunk_start >= 10.0 or w == window_words[-1]:
            mid_sec = int((chunk_start + chunk_end) / 2)
            sig = signals_by_sec.get(mid_sec)
            hype_str = f"Hype: {int(sig.composite_hype_score * 100)}/100, RMS: {sig.audio_rms_db:.1f}dB" if sig else "Hype: N/A"

            lines.append(
                f"[{chunk_start:06.1f}s -> {chunk_end:06.1f}s] [{hype_str}] {' '.join(current_chunk)}"
            )
            current_chunk = []
            chunk_start = chunk_end

    return "\n".join(lines)
