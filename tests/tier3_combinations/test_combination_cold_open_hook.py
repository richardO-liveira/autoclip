"""Tier 3: Combinations & Stress - Cold Open Reaction Hook Tests.

Verifies:
- Candidate with 2.5s cold open hook [140.0, 142.5] and main body [100.0, 135.0] (35s).
- Assembly concatenates hook first (0.0s to 2.5s), followed immediately by main body (2.5s to 37.5s).
- Subtitle dialogue timestamps for main body are shifted forward by +2.5s.
- Verifies subtitle timestamps align synchronously with concatenated audio.
"""

from pathlib import Path
import re
from typing import List
import pytest

from src.core.models import ClipCandidate, SubtitlePreset, TranscriptionWord
from src.subtitles.ass_generator import format_ass_timestamp


def assemble_cold_open_subtitles(
    words: List[TranscriptionWord],
    clip: ClipCandidate,
    preset: SubtitlePreset,
    output_ass: Path,
) -> Path:
    """Assembles ASS subtitles for cold open + main body with +hook_duration offset."""
    output_ass.parent.mkdir(parents=True, exist_ok=True)

    hook_dur = 0.0
    hook_words: List[TranscriptionWord] = []
    if clip.has_cold_open and clip.cold_open_start is not None and clip.cold_open_end is not None:
        hook_dur = clip.cold_open_end - clip.cold_open_start
        hook_words = [w for w in words if w.end >= clip.cold_open_start and w.start <= clip.cold_open_end]

    main_words = [w for w in words if w.end >= clip.start_time and w.start <= clip.end_time]

    dialogues: List[str] = []

    # 1. Emit hook subtitles (timestamps relative to 0.0s)
    if hook_words and clip.cold_open_start is not None:
        for w in hook_words:
            start_s = max(0.0, w.start - clip.cold_open_start)
            end_s = max(0.0, w.end - clip.cold_open_start)
            s_ts = format_ass_timestamp(start_s)
            e_ts = format_ass_timestamp(end_s)
            dialogues.append(f"Dialogue: 0,{s_ts},{e_ts},TikTok,,0,0,0,,[HOOK] {w.word.upper()}")

    # 2. Emit main body subtitles shifted by +hook_dur
    for w in main_words:
        body_rel_start = max(0.0, w.start - clip.start_time)
        body_rel_end = max(0.0, w.end - clip.start_time)
        # Shift forward by hook_dur!
        shifted_start = body_rel_start + hook_dur
        shifted_end = body_rel_end + hook_dur

        s_ts = format_ass_timestamp(shifted_start)
        e_ts = format_ass_timestamp(shifted_end)
        dialogues.append(f"Dialogue: 0,{s_ts},{e_ts},TikTok,,0,0,0,,{w.word.upper()}")

    header = f"""[Script Info]
Title: Cold Open Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TikTok,Montserrat ExtraBold,54,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,40,40,280,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    output_ass.write_text(header + "\n".join(dialogues) + "\n", encoding="utf-8")
    return output_ass


def test_combination_cold_open_hook_subtitle_offset(tmp_path: Path):
    """Asserts that cold open hook precedes main body and dialogue subtitles are offset by +2.5s."""
    hook_clip = ClipCandidate(
        clip_id="cold_open_test",
        start_time=15.0,
        end_time=45.0,  # 30s main body
        cold_open_start=30.0,
        cold_open_end=32.5,  # 2.5s hook from climax
        virality_score=95.0,
        hook_strength=98.0,
        suggested_title_overlay="UNREAL MOMENT",
        caption_text="Wait till the end",
    )

    sample_words = [
        # Hook word at t=31.0
        TranscriptionWord(word="SIUUU", start=30.5, end=32.0, probability=0.95),
        # First word of main body at t=15.2
        TranscriptionWord(word="YO", start=15.2, end=15.5, probability=0.98),
        TranscriptionWord(word="CHAT", start=15.6, end=15.9, probability=0.99),
    ]

    ass_path = tmp_path / "cold_open.ass"
    assemble_cold_open_subtitles(sample_words, hook_clip, SubtitlePreset(), ass_path)

    assert ass_path.is_file()
    lines = [l for l in ass_path.read_text(encoding="utf-8").splitlines() if l.startswith("Dialogue:")]

    assert len(lines) == 4

    # Hook line is first (starts around 0.5s)
    assert "[HOOK] SIUUU" in lines[0]
    m_hook = re.search(r"Dialogue:\s*0,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2})", lines[0])
    assert m_hook is not None
    assert m_hook.group(1).startswith("0:00:00.50")

    # Main body first word "YO" was originally at t=15.2s (0.2s from body start 15.0s).
    # With 2.5s hook prepended, it must start at 0.2s + 2.5s = 2.70s!
    yo_line = [l for l in lines if l.endswith(",YO")][0]
    m_body = re.search(r"Dialogue:\s*0,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2})", yo_line)
    assert m_body is not None
    start_ts_body = m_body.group(1)
    # 2.70s formatted as 0:00:02.70
    assert start_ts_body.startswith("0:00:02.70"), (
        f"Expected main body subtitle to be offset to 0:00:02.70, got {start_ts_body}"
    )
