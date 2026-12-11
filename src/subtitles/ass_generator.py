"""Dynamic TikTok/Hormozi ASS Subtitle Generator for AutoClip."""

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import re
from typing import Any, List, Optional, Sequence, Tuple
from src.core.models import ClipCandidate, SubtitlePreset, TranscriptionWord

_MAX_WORD_SPAN_SEC = 1.0
_TERMINAL_PUNCT = (".", "?", "!", "…")
_SOFT_PUNCT = (",", ";", ":")
_HIDE_TAG = r"{\alpha&HFF&}"
_ASS_COLOR_RE = re.compile(r"^&H(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$")
_Item = Tuple[TranscriptionWord, str]


def _sanitize_ass_color(value: Any, default: str) -> str:
    """Validate and normalize ASS hex color literal (&HAABBGGRR or &HBBGGRR)."""
    cleaned = str(value or "").strip().rstrip("&")
    if cleaned.lower().startswith("&h"):
        cleaned = "&H" + cleaned[2:]
    if _ASS_COLOR_RE.match(cleaned):
        return cleaned.upper()
    return default


def _ass_inline_color(value: Any, default: str) -> str:
    """Return 6-digit &HBBGGRR color literal for ASS inline \\c/\\1c override tags."""
    col = _sanitize_ass_color(value, default)
    if len(col) == 10:  # &HAABBGGRR -> &HBBGGRR
        return "&H" + col[4:]
    return col


def _extract_ass_alpha(value: Any, default_aa: str = "00") -> str:
    """Extract 2-hex-digit ASS alpha byte AA from &HAABBGGRR (or '00' for 6-digit)."""
    col = _sanitize_ass_color(value, f"&H{default_aa}000000")
    if len(col) == 10:
        return col[2:4]
    if len(col) == 8:
        return "00"
    return default_aa


def _format_ass_cs(total_cs: int) -> str:
    """Format non-negative centiseconds into ASS timestamp string: H:MM:SS.cs."""
    total_cs = max(0, total_cs)
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp string: H:MM:SS.cs."""
    return _format_ass_cs(max(0, int(round(seconds * 100))))


@dataclass
class _RawWordEvent:
    chunk_texts: List[str]
    active_idx: int
    raw_start_cs: int
    raw_end_cs: int
    is_chunk_last: bool
    chunk_id: int = 0


@dataclass
class _TimedEvent:
    ev: _RawWordEvent
    s_cs: int
    e_cs: int


def _effective_end(w: TranscriptionWord) -> float:
    """Cap word end duration so Whisper-stretched word tails do not swallow pauses."""
    return min(w.end, w.start + _MAX_WORD_SPAN_SEC)


def _sanitize_word(raw: str, uppercase: bool) -> str:
    """Strip ASS override syntax characters and normalize whitespace."""
    cleaned = (
        raw.replace("\\", "")
        .replace("{", "")
        .replace("}", "")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )
    return cleaned.upper() if uppercase else cleaned


def _format_karaoke_text(
    chunk_texts: List[str],
    active_idx: int,
    primary_color: str,
    highlight_color: str,
) -> str:
    """Render a chunk line with ASS inline color highlighting on the active word."""
    p_col = _ass_inline_color(primary_color, "&HFFFFFF")
    h_col = _ass_inline_color(highlight_color, "&H00FFFF")
    parts: List[str] = []
    for idx, word_text in enumerate(chunk_texts):
        if idx == active_idx:
            parts.append(f"{{\\c{h_col}&}}{word_text}{{\\c{p_col}&}}")
        else:
            parts.append(word_text)
    return " ".join(parts)


def _format_word_event(
    chunk_texts: List[str],
    active_idx: int,
    preset: SubtitlePreset,
) -> str:
    """Render a single word-level Dialogue text according to reveal_mode and pop settings."""
    mode = preset.reveal_mode
    if mode == "chunk" and not preset.active_word_pop:
        return _format_karaoke_text(
            chunk_texts,
            active_idx,
            preset.primary_color,
            preset.highlight_color,
        )

    p_col = _ass_inline_color(preset.primary_color, "&HFFFFFF")
    h_col = _ass_inline_color(preset.highlight_color, "&H00FFFF")
    texts = chunk_texts[: active_idx + 1] if mode == "progressive_center" else chunk_texts
    pop = r"\t(0,80,\fscx112\fscy112)\t(80,160,\fscx100\fscy100)" if preset.active_word_pop else ""
    reset = r"\fscx100\fscy100" if preset.active_word_pop else ""
    parts: List[str] = []
    for idx, word_text in enumerate(texts):
        if idx == active_idx:
            parts.append(
                f"{{\\c{h_col}&{pop}}}{word_text}{{\\c{p_col}&{reset}}}"
            )
        elif idx == active_idx + 1 and mode == "progressive":
            parts.append(f"{_HIDE_TAG}{word_text}")
        else:
            parts.append(word_text)
    return " ".join(parts)


def _split_into_phrases(items: List[_Item], preset: SubtitlePreset) -> List[List[_Item]]:
    """Split sanitized word items on pause gaps >= pause_split_sec or terminal punctuation."""
    phrases: List[List[_Item]] = [[items[0]]]
    for prev, cur in zip(items, items[1:]):
        gap = cur[0].start - _effective_end(prev[0])
        hard_break = (
            (preset.pause_split_sec > 0.0 and gap >= preset.pause_split_sec)
            or (preset.split_on_punctuation and prev[1].endswith(_TERMINAL_PUNCT))
        )
        if hard_break:
            phrases.append([cur])
        else:
            phrases[-1].append(cur)
    return phrases


def _split_soft_clauses(phrase: List[_Item], enabled: bool) -> List[List[_Item]]:
    """Break phrases on soft punctuation (, ; :) when >= 2 words precede and >= 2 follow."""
    if not enabled or len(phrase) <= 2:
        return [phrase]
    clauses: List[List[_Item]] = [[]]
    total = len(phrase)
    for idx, item in enumerate(phrase):
        clauses[-1].append(item)
        remaining = total - idx - 1
        if item[1].endswith(_SOFT_PUNCT) and len(clauses[-1]) >= 2 and remaining >= 2:
            clauses.append([])
    return [c for c in clauses if c]


def _chunk_chars(chunk: List[_Item]) -> int:
    """Return rendered character width of a chunk including single inter-word spaces."""
    return sum(len(text) for _, text in chunk) + max(0, len(chunk) - 1)


def _balanced_chunks(clause: List[_Item], max_words: int, max_chars: int) -> List[List[_Item]]:
    """Split a clause into balanced chunks respecting words_per_line and max_chars_per_line."""
    n = len(clause)
    if n == 0:
        return []
    k = max(1, math.ceil(n / max_words))
    while True:
        sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
        chunks: List[List[_Item]] = []
        pos = 0
        for s in sizes:
            chunks.append(clause[pos : pos + s])
            pos += s
        fits = max_chars <= 0 or all(len(c) == 1 or _chunk_chars(c) <= max_chars for c in chunks)
        if fits or k >= n:
            return chunks
        k += 1


def _group_into_chunks(items: List[_Item], preset: SubtitlePreset) -> List[List[_Item]]:
    """Group sanitized words into pause-, punctuation-, and char-budget-aware chunks."""
    words_per_line = max(1, preset.words_per_line)
    chunks: List[List[_Item]] = []
    for phrase in _split_into_phrases(items, preset):
        for clause in _split_soft_clauses(phrase, preset.split_on_punctuation):
            chunks.extend(_balanced_chunks(clause, words_per_line, preset.max_chars_per_line))
    return chunks


def _allocate_timings(
    raw_events: List[_RawWordEvent],
    offset_cs: int,
    seg_end_cs: int,
    preset: SubtitlePreset,
) -> List[_TimedEvent]:
    """Resolve monotonic, non-overlapping centisecond intervals for raw word events."""
    n = len(raw_events)
    if n == 0:
        return []

    alloc_starts = [ev.raw_start_cs for ev in raw_events]
    alloc_ends = [ev.raw_end_cs for ev in raw_events]
    subdivided = [False] * n

    for k in range(1, n):
        if alloc_starts[k] < alloc_starts[k - 1]:
            alloc_starts[k] = alloc_starts[k - 1]

    # Distribute simultaneous start timestamps (common in Whisper outputs) cleanly
    idx = 0
    while idx < n:
        end_run = idx + 1
        while end_run < n and alloc_starts[end_run] == alloc_starts[idx]:
            end_run += 1
        run_len = end_run - idx
        if run_len > 1:
            run_start = alloc_starts[idx]
            if end_run < n:
                run_end_limit = min(seg_end_cs, alloc_starts[end_run])
            else:
                max_raw_end = max(raw_events[k].raw_end_cs for k in range(idx, end_run))
                run_end_limit = min(seg_end_cs, max(max_raw_end, run_start + run_len * 10))
            span = max(0, run_end_limit - run_start)
            if span >= run_len:
                for step in range(run_len):
                    k = idx + step
                    alloc_starts[k] = run_start + (step * span) // run_len
                    alloc_ends[k] = run_start + ((step + 1) * span) // run_len
                    subdivided[k] = True
            else:
                for step in range(run_len):
                    k = idx + step
                    alloc_starts[k] = run_start + step
                    alloc_ends[k] = run_start + step + 1
                    subdivided[k] = True
        idx = end_run

    for k in range(1, n):
        min_start = alloc_ends[k - 1] if subdivided[k - 1] else (alloc_starts[k - 1] + 1)
        if alloc_starts[k] < min_start:
            alloc_starts[k] = min_start
            if subdivided[k] and alloc_ends[k] <= alloc_starts[k]:
                alloc_ends[k] = alloc_starts[k] + 1

    max_gap_cs = int(round(preset.pause_split_sec * 100))
    fill_cs = max(25, max_gap_cs)
    linger_cs = int(round(preset.linger_sec * 100))

    timed: List[_TimedEvent] = []
    cursor_cs = offset_cs
    for k, ev in enumerate(raw_events):
        s_cs = max(cursor_cs, alloc_starts[k])
        next_s = min(seg_end_cs, alloc_starts[k + 1]) if k + 1 < n else seg_end_cs
        if s_cs >= next_s or s_cs >= seg_end_cs:
            continue

        if subdivided[k]:
            desired_e = alloc_ends[k]
        elif not ev.is_chunk_last and k + 1 < n:
            desired_e = max(ev.raw_end_cs, s_cs + 8)
            if 0 <= next_s - ev.raw_end_cs <= fill_cs:
                desired_e = next_s
        else:
            desired_e = max(ev.raw_end_cs + linger_cs, s_cs + 10)

        e_cs = min(next_s, seg_end_cs, max(s_cs + 1, desired_e))
        if e_cs <= s_cs:
            continue

        cursor_cs = e_cs
        timed.append(_TimedEvent(ev=ev, s_cs=s_cs, e_cs=e_cs))

    return timed


def _resolve_event_margin_v(
    start_cs: int,
    end_cs: int,
    overrides: Optional[Sequence[Tuple[float, float, int]]],
) -> int:
    """Resolve per-Dialogue MarginV override (0 = inherit Style default) for event midpoint."""
    if not overrides:
        return 0
    mid_s = 0.5 * float(start_cs + end_cs) / 100.0
    for ov_s, ov_e, ov_mv in overrides:
        if (float(ov_s) - 1e-4) <= mid_s <= (float(ov_e) + 1e-4):
            return max(0, min(1600, int(ov_mv)))
    return 0


def _format_karaoke_fill_lines(
    timed: List[_TimedEvent],
    highlight_color: str = "&H0000FFFF",
    primary_color: str = "&H00FFFFFF",
    active_word_pop: bool = False,
    outline_color: str = "&H00000000",
    back_color: str = "&H80000000",
    segment_margin_v_overrides: Optional[Sequence[Tuple[float, float, int]]] = None,
) -> List[str]:
    """Emit one ASS Dialogue per chunk using \\kf sweep, reverting sung words to primary_color."""
    h_col = _ass_inline_color(highlight_color, "&H00FFFF")
    p_col = _ass_inline_color(primary_color, "&HFFFFFF")
    outline_aa = _extract_ass_alpha(outline_color, "00")
    back_aa = _extract_ass_alpha(back_color, "80")
    lines: List[str] = []
    for _chunk_id, group_iter in itertools.groupby(timed, key=lambda t: t.ev.chunk_id):
        group = list(group_iter)
        start_cs = group[0].s_cs
        end_cs = group[-1].e_cs
        chunk_texts = group[0].ev.chunk_texts
        timed_by_idx = {t.ev.active_idx: t for t in group}
        next_start_by_idx = {
            group[i].ev.active_idx: (group[i + 1].s_cs if i + 1 < len(group) else end_cs)
            for i in range(len(group))
        }
        last_timed_idx = group[-1].ev.active_idx
        word_parts: List[str] = []
        for idx, word_text in enumerate(chunk_texts):
            t_ev = timed_by_idx.get(idx)
            if t_ev is None:
                if idx > 0:
                    word_parts.append(f"{{\\r}}{_HIDE_TAG}{word_text}")
                else:
                    word_parts.append(f"{_HIDE_TAG}{word_text}")
                continue
            if idx == last_timed_idx:
                if t_ev.ev.raw_end_cs > t_ev.s_cs:
                    sweep_end_cs = min(end_cs, t_ev.ev.raw_end_cs)
                else:
                    sweep_end_cs = min(end_cs, t_ev.e_cs)
                dur_cs = max(1, sweep_end_cs - t_ev.s_cs)
            else:
                dur_cs = max(1, next_start_by_idx[idx] - t_ev.s_cs)
            rel_s_ms = max(0, (t_ev.s_cs - start_cs) * 10)
            rel_e_ms = rel_s_ms + dur_cs * 10
            extra_tags: List[str] = []
            if idx > 0:
                extra_tags.append(rf"\r\2a&HFF&\1c{h_col}&")
                extra_tags.append(
                    rf"\3a&HFF&\4a&HFF&\t({rel_s_ms},{rel_s_ms},\3a&H{outline_aa}&\4a&H{back_aa}&)"
                )
            if idx < last_timed_idx and p_col != h_col:
                extra_tags.append(rf"\t({rel_e_ms},{rel_e_ms},\1c{p_col}&)")
            if active_word_pop:
                extra_tags.append(
                    rf"\t({rel_s_ms},{rel_s_ms + 80},\fscx112\fscy112)"
                    rf"\t({rel_s_ms + 80},{rel_s_ms + 160},\fscx100\fscy100)"
                )
            prefix = f"{{{''.join(extra_tags)}}}" if extra_tags else ""
            word_parts.append(f"{prefix}{{\\kf{dur_cs}}}{word_text}")
        line_text = rf"{{\2a&HFF&}}{{\1c{h_col}&}}" + " ".join(word_parts)
        mv_col = _resolve_event_margin_v(start_cs, end_cs, segment_margin_v_overrides)
        lines.append(
            f"Dialogue: 0,{_format_ass_cs(start_cs)},{_format_ass_cs(end_cs)},TikTok,,0,0,{mv_col},,{line_text}"
        )
    return lines


def _build_segment_dialogue_lines(
    words: List[TranscriptionWord],
    seg_start: float,
    seg_end: float,
    dst_offset: float,
    preset: SubtitlePreset,
    *,
    offset_cs_override: Optional[int] = None,
    max_end_cs: Optional[int] = None,
    style_outline_color: Optional[str] = None,
    style_back_color: Optional[str] = None,
    segment_margin_v_overrides: Optional[Sequence[Tuple[float, float, int]]] = None,
) -> List[str]:
    """Build strictly non-overlapping centisecond Dialogue events for [seg_start, seg_end]."""
    offset_cs = (
        max(0, int(offset_cs_override))
        if offset_cs_override is not None
        else max(0, int(round(dst_offset * 100)))
    )
    seg_dur = max(0.0, seg_end - seg_start)
    seg_dur_cs = int(round(seg_dur * 100))
    seg_end_cs = offset_cs + seg_dur_cs
    if max_end_cs is not None:
        seg_end_cs = min(seg_end_cs, max(0, int(max_end_cs)))
    if seg_end_cs <= offset_cs:
        return []

    matching = [
        w
        for w in words
        if (_effective_end(w) > seg_start and w.start < seg_end)
        or (seg_start <= w.start < seg_end and w.end == w.start)
    ]
    matching.sort(key=lambda w: (w.start, w.end))

    sanitized_items: List[_Item] = []
    for w in matching:
        text = _sanitize_word(w.word, preset.uppercase)
        if text:
            sanitized_items.append((w, text))

    if not sanitized_items:
        return []

    chunks = _group_into_chunks(sanitized_items, preset)
    raw_events: List[_RawWordEvent] = []
    for chunk_id, chunk in enumerate(chunks):
        chunk_texts = [item[1] for item in chunk]
        chunk_len = len(chunk)
        for active_idx, (target_word, _) in enumerate(chunk):
            rel_start = max(0.0, min(seg_dur, target_word.start - seg_start))
            rel_end = max(rel_start, min(seg_dur, _effective_end(target_word) - seg_start))
            raw_start_cs = offset_cs + int(round(rel_start * 100))
            raw_end_cs = offset_cs + int(round(rel_end * 100))
            raw_events.append(
                _RawWordEvent(
                    chunk_texts=chunk_texts,
                    active_idx=active_idx,
                    raw_start_cs=raw_start_cs,
                    raw_end_cs=max(raw_start_cs, raw_end_cs),
                    is_chunk_last=(active_idx == chunk_len - 1),
                    chunk_id=chunk_id,
                )
            )

    timed = _allocate_timings(raw_events, offset_cs, seg_end_cs, preset)
    if not timed:
        return []

    if preset.reveal_mode == "karaoke_fill":
        raw_border_style = getattr(preset, "border_style", 1)
        try:
            border_style = 3 if int(raw_border_style if raw_border_style is not None else 1) == 3 else 1
        except (TypeError, ValueError):
            border_style = 1
        eff_back = style_back_color or str(getattr(preset, "back_color", "&H80000000"))
        eff_outline = style_outline_color or (
            eff_back if border_style == 3 else str(getattr(preset, "outline_color", "&H00000000"))
        )
        return _format_karaoke_fill_lines(
            timed,
            highlight_color=preset.highlight_color,
            primary_color=preset.primary_color,
            active_word_pop=bool(preset.active_word_pop),
            outline_color=eff_outline,
            back_color=eff_back,
            segment_margin_v_overrides=segment_margin_v_overrides,
        )

    return [
        f"Dialogue: 0,{_format_ass_cs(t.s_cs)},{_format_ass_cs(t.e_cs)},TikTok,,0,0,"
        f"{_resolve_event_margin_v(t.s_cs, t.e_cs, segment_margin_v_overrides)},,"
        f"{_format_word_event(t.ev.chunk_texts, t.ev.active_idx, preset)}"
        for t in timed
    ]


def compile_ass_subtitles(
    words: List[TranscriptionWord],
    clip: ClipCandidate,
    preset: SubtitlePreset,
    output_path: Path,
    cold_open_offset: float = 0.0,
    subtitle_cold_open: bool = False,
    segment_margin_v_overrides: Optional[Sequence[Tuple[float, float, int]]] = None,
) -> Path:
    """Compile rapid-reading, word-highlighted ASS subtitles for 9:16 short."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_border_style = getattr(preset, "border_style", 1)
    try:
        border_style = 3 if int(raw_border_style if raw_border_style is not None else 1) == 3 else 1
    except (TypeError, ValueError):
        border_style = 1
    primary_col = _sanitize_ass_color(getattr(preset, "primary_color", "&H00FFFFFF"), "&H00FFFFFF")
    highlight_col = _sanitize_ass_color(getattr(preset, "highlight_color", "&H0000FFFF"), "&H0000FFFF")
    outline_col = _sanitize_ass_color(getattr(preset, "outline_color", "&H00000000"), "&H00000000")
    back_color = _sanitize_ass_color(getattr(preset, "back_color", "&H80000000"), "&H80000000")
    raw_ml = getattr(preset, "margin_l", 40)
    raw_mr = getattr(preset, "margin_r", 40)
    margin_l = int(raw_ml) if raw_ml is not None else 40
    margin_r = int(raw_mr) if raw_mr is not None else 40
    style_outline_col = back_color if border_style == 3 else outline_col
    safe_font_name = (
        str(getattr(preset, "font_name", "") or "")
        .replace(",", " ")
        .replace("\r", "")
        .replace("\n", "")
        .strip()
        or "Montserrat ExtraBold"
    )

    header = f"""[Script Info]
Title: AutoClip TikTok Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TikTok,{safe_font_name},{preset.font_size},{primary_col},{highlight_col},{style_outline_col},{back_color},-1,0,0,0,100,100,0,0,{border_style},{preset.outline_width},{preset.shadow_depth},{preset.alignment},{margin_l},{margin_r},{preset.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    dialogue_lines: List[str] = []
    safe_offset = max(0.0, float(cold_open_offset))
    offset_cs = max(0, int(round(safe_offset * 100)))

    if (
        subtitle_cold_open
        and offset_cs > 0
        and clip.cold_open_start is not None
        and clip.cold_open_end is not None
        and clip.cold_open_end > clip.cold_open_start
    ):
        dialogue_lines.extend(
            _build_segment_dialogue_lines(
                words,
                seg_start=clip.cold_open_start,
                seg_end=min(clip.cold_open_end, clip.cold_open_start + safe_offset),
                dst_offset=0.0,
                preset=preset,
                offset_cs_override=0,
                max_end_cs=offset_cs,
                style_outline_color=style_outline_col,
                style_back_color=back_color,
                segment_margin_v_overrides=segment_margin_v_overrides,
            )
        )

    dialogue_lines.extend(
        _build_segment_dialogue_lines(
            words,
            seg_start=clip.start_time,
            seg_end=clip.end_time,
            dst_offset=safe_offset,
            preset=preset,
            offset_cs_override=offset_cs,
            style_outline_color=style_outline_col,
            style_back_color=back_color,
            segment_margin_v_overrides=segment_margin_v_overrides,
        )
    )

    body = "\n".join(dialogue_lines)
    full_content = f"{header}{body}\n" if body else header
    output_path.write_text(full_content, encoding="utf-8")
    return output_path
