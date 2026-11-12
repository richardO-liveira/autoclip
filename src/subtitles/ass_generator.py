"""Dynamic TikTok/Hormozi ASS Subtitle Generator for AutoClip."""

from pathlib import Path
from typing import List
from src.core.models import ClipCandidate, SubtitlePreset, TranscriptionWord


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp string: H:MM:SS.cs."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def compile_ass_subtitles(
    words: List[TranscriptionWord],
    clip: ClipCandidate,
    preset: SubtitlePreset,
    output_path: Path,
    cold_open_offset: float = 0.0,
) -> Path:
    """Compile rapid-reading, word-highlighted ASS subtitles for 9:16 short."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = f"""[Script Info]
Title: AutoClip TikTok Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TikTok,{preset.font_name},{preset.font_size},{preset.primary_color},{preset.highlight_color},{preset.outline_color},&H80000000,-1,0,0,0,100,100,0,0,1,{preset.outline_width},{preset.shadow_depth},{preset.alignment},40,40,{preset.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    # Filter words strictly belonging to clip
    clip_words = [w for w in words if w.end >= clip.start_time and w.start <= clip.end_time]
    dialogue_lines: List[str] = []

    words_per_line = max(1, preset.words_per_line)

    # Chunk into 1 to N words per line
    for i in range(0, len(clip_words), words_per_line):
        chunk = clip_words[i : i + words_per_line]
        if not chunk:
            continue

        chunk_start_rel = max(0.0, chunk[0].start - clip.start_time) + cold_open_offset
        chunk_end_rel = max(chunk_start_rel + 0.1, chunk[-1].end - clip.start_time) + cold_open_offset

        # For each word in the chunk, generate an active highlight event
        for active_idx, target_word in enumerate(chunk):
            w_start_rel = max(0.0, target_word.start - clip.start_time) + cold_open_offset
            w_end_rel = max(w_start_rel + 0.08, target_word.end - clip.start_time) + cold_open_offset

            # Clamp highlight event to chunk boundaries
            event_start = max(chunk_start_rel, w_start_rel)
            event_end = min(chunk_end_rel, w_end_rel)

            if event_end <= event_start:
                event_end = event_start + 0.10

            text_parts = []
            for j, w in enumerate(chunk):
                clean_word = (
                    w.word.replace("\\", "")
                    .replace("{", "")
                    .replace("}", "")
                    .replace("\n", " ")
                    .replace("\r", " ")
                )
                raw_text = clean_word.upper() if preset.uppercase else clean_word
                if j == active_idx:
                    # Highlight color tag
                    text_parts.append(f"{{\\c{preset.highlight_color}&}}{raw_text}{{\\c{preset.primary_color}&}}")
                else:
                    text_parts.append(raw_text)

            line_text = " ".join(text_parts)
            dialogue_lines.append(
                f"Dialogue: 0,{format_ass_timestamp(event_start)},{format_ass_timestamp(event_end)},TikTok,,0,0,0,,{line_text}"
            )

    full_content = header + "\n".join(dialogue_lines) + "\n"
    output_path.write_text(full_content, encoding="utf-8")
    return output_path
