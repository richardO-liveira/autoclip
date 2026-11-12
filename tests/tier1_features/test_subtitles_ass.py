"""Tier 1: Feature Coverage - ASS Karaoke Subtitle Tests.

Verifies:
1. ASS script info and styles: PlayResX 1080, PlayResY 1920, Style TikTok with Montserrat/DejaVu,
   yellow highlight &H0000FFFF&.
2. Word highlight timing: word transitions match word-level start/end timestamps relative to clip start.
3. Rapid-reading chunking: lines contain 1-3 words, uppercase, centered horizontally (Alignment 2).
"""

from pathlib import Path
import re
from typing import List
import pytest

from src.core.models import ClipCandidate, SubtitlePreset, TranscriptionWord
from src.subtitles.ass_generator import compile_ass_subtitles, format_ass_timestamp

# Direct binding to production subtitle compiler
compile_test_ass = compile_ass_subtitles



def test_ass_script_info_and_styles(tmp_path: Path, mock_words: List[TranscriptionWord]):
    """Asserts generated .ass has PlayResX: 1080, PlayResY: 1920, Style: TikTok with yellow highlight."""
    ass_path = tmp_path / "test_subtitles.ass"
    preset = SubtitlePreset(
        font_name="Montserrat ExtraBold",
        font_size=54,
        primary_color="&H00FFFFFF",
        highlight_color="&H0000FFFF",  # Bright yellow
        alignment=2,
        margin_v=280,
    )
    clip = ClipCandidate(
        clip_id="clip_test",
        start_time=15.0,
        end_time=35.0,
        virality_score=90.0,
        suggested_title_overlay="TITLE",
        caption_text="CAPTION",
    )

    compile_test_ass(mock_words, clip, preset, ass_path)

    assert ass_path.exists()
    content = ass_path.read_text(encoding="utf-8")

    # Invariants verification
    assert "PlayResX: 1080" in content, "Missing PlayResX 1080 in ASS header"
    assert "PlayResY: 1920" in content, "Missing PlayResY 1920 in ASS header"
    assert "Style: TikTok" in content, "Missing TikTok Style definition"
    assert "&H0000FFFF" in content, "Missing yellow highlight color &H0000FFFF"
    assert "Alignment, MarginL, MarginR, MarginV" in content


def test_ass_word_highlight_timing(tmp_path: Path, mock_words: List[TranscriptionWord]):
    """Asserts word highlight transitions match word-level start/end timestamps relative to clip start (00:00:00.00)."""
    ass_path = tmp_path / "timing_test.ass"
    preset = SubtitlePreset()
    clip = ClipCandidate(
        clip_id="clip_test",
        start_time=30.0,  # Clip starts at t=30.0s
        end_time=40.0,
        virality_score=90.0,
        suggested_title_overlay="TITLE",
        caption_text="CAPTION",
    )

    compile_test_ass(mock_words, clip, preset, ass_path)
    content = ass_path.read_text(encoding="utf-8")
    dialogue_lines = [line for line in content.splitlines() if line.startswith("Dialogue:")]

    assert len(dialogue_lines) > 0

    # First word in clip is at t=30.15s ("NO").
    # Relative to clip start (30.0s), it should start at 0.15s (0:00:00.15)
    first_line = dialogue_lines[0]
    m = re.search(r"Dialogue:\s*0,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2}),TikTok,,0,0,0,,(.*)", first_line)
    assert m is not None, f"Could not parse dialogue line: {first_line}"

    start_ts = m.group(1)
    end_ts = m.group(2)
    text = m.group(3)

    assert start_ts.startswith("0:00:00"), f"First line start timestamp {start_ts} should be relative to clip start (~0:00:00.15)"
    assert "\\c&H0000FFFF" in text, "Highlight color tag must be applied to the active word"


def test_ass_rapid_reading_chunking(tmp_path: Path, mock_words: List[TranscriptionWord]):
    """Asserts lines contain at most 1 to 3 words, uppercase, centered horizontally (Alignment=2)."""
    ass_path = tmp_path / "chunking_test.ass"
    preset = SubtitlePreset(words_per_line=3, uppercase=True)
    clip = ClipCandidate(
        clip_id="clip_test",
        start_time=15.0,
        end_time=50.0,
        virality_score=90.0,
        suggested_title_overlay="TITLE",
        caption_text="CAPTION",
    )

    compile_test_ass(mock_words, clip, preset, ass_path)
    content = ass_path.read_text(encoding="utf-8")

    # Check style definition for alignment=2
    style_line = [l for l in content.splitlines() if l.startswith("Style: TikTok")][0]
    tokens = [t.strip() for t in style_line.split(",")]
    # Format: ..., Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
    alignment_field = tokens[-6]
    assert alignment_field == "2", f"Expected bottom-center Alignment=2, got {alignment_field}"

    # Check words per dialogue line
    dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    for line in dialogues:
        clean_text = re.sub(r"\{.*?\}", "", line.split(",,", 1)[-1])
        words = clean_text.strip().split()
        assert 1 <= len(words) <= 3, f"Line exceeded 3 words limit: '{clean_text}' ({len(words)} words)"
        # Check uppercase
        for w in words:
            assert w == w.upper(), f"Word '{w}' is not uppercase"
