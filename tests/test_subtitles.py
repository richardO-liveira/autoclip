"""Tests for ASS subtitle timing integrity, de-collision, and Cold Open synchronization."""

import re
from pathlib import Path
from typing import List, Tuple

import pytest
from pydantic import ValidationError

from src.core.models import ClipCandidate, SubtitlePreset, TranscriptionWord
from src.subtitles.ass_generator import compile_ass_subtitles, format_ass_timestamp

_DIALOGUE_RE = re.compile(r"^Dialogue:\s*\d+,([^,]+),([^,]+),[^,]*,[^,]*,\d+,\d+,\d+,[^,]*,(.*)$")


def _ass_ts_to_cs(ts: str) -> int:
    h, m, rest = ts.strip().split(":")
    s, cs = rest.split(".")
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 100 + int(cs)


def _parse_dialogues(ass_path: Path) -> List[Tuple[int, int, str]]:
    events: List[Tuple[int, int, str]] = []
    for line in ass_path.read_text(encoding="utf-8").splitlines():
        m = _DIALOGUE_RE.match(line)
        if not m:
            continue
        events.append((_ass_ts_to_cs(m.group(1)), _ass_ts_to_cs(m.group(2)), m.group(3)))
    return events


def _strip_ass_tags(text: str) -> str:
    return re.sub(r"\{[^}]*\}", "", text)


def _visible_text(ass_text: str) -> str:
    visible_part = ass_text.split(r"{\alpha&HFF&}", 1)[0]
    return _strip_ass_tags(visible_part).strip()


def test_ass_subtitles_no_overlap_with_cold_open_offset(tmp_path):
    """Regression: cold_open_offset must never be added twice or cause stacked lines."""
    clip = ClipCandidate(
        clip_id="clip_01",
        start_time=10.0,
        end_time=25.0,
        cold_open_start=30.0,
        cold_open_end=32.7,
    )
    words = [
        TranscriptionWord(word="See", start=10.00, end=10.18),
        TranscriptionWord(word="anyone", start=10.20, end=10.45),
        TranscriptionWord(word="check", start=10.46, end=10.70),
        TranscriptionWord(word="their", start=11.00, end=11.20),
        TranscriptionWord(word="treaty.", start=11.22, end=11.50),
        TranscriptionWord(word="I", start=11.52, end=11.65),
    ]
    ass_path = tmp_path / "no_overlap.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=3), ass_path, cold_open_offset=2.70)

    events = _parse_dialogues(ass_path)
    assert len(events) == 6
    assert events[0][0] == 270
    for start_cs, end_cs, _ in events:
        assert end_cs > start_cs
        # Duration must reflect actual spoken word length (~13-30cs), never +2.78s double offset
        assert (end_cs - start_cs) <= 50
    for idx in range(len(events) - 1):
        assert events[idx][1] <= events[idx + 1][0], f"Overlap at event {idx}: {events[idx]} vs {events[idx + 1]}"


def test_ass_subtitles_identical_whisper_timestamps_decollided(tmp_path):
    """Simultaneous word starts (common in Whisper) must split cleanly without overlaps."""
    clip = ClipCandidate(clip_id="clip_same_ts", start_time=10.0, end_time=20.0)
    words = [
        TranscriptionWord(word="of", start=13.05, end=13.05),
        TranscriptionWord(word="girls,", start=13.05, end=13.05),
        TranscriptionWord(word="just", start=13.45, end=13.70),
        TranscriptionWord(word="got", start=13.75, end=13.95),
    ]
    ass_path = tmp_path / "same_ts.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=3), ass_path, cold_open_offset=2.70)

    events = _parse_dialogues(ass_path)
    assert len(events) == 4
    # Both colliding words at +3.05s get distinct non-overlapping slices within [575, 615]
    assert events[0][0] == 575
    assert events[0][1] == events[1][0]
    assert events[1][1] <= events[2][0]
    for start_cs, end_cs, _ in events:
        assert end_cs > start_cs
    for idx in range(len(events) - 1):
        assert events[idx][1] <= events[idx + 1][0]


def test_ass_subtitles_cold_open_synchronized_and_bounded(tmp_path):
    """Cold Open words appear within [0, offset] and never overlap main body words."""
    clip = ClipCandidate(
        clip_id="clip_co",
        start_time=10.0,
        end_time=20.0,
        cold_open_start=40.0,
        cold_open_end=42.5,
    )
    words = [
        TranscriptionWord(word="Main", start=10.0, end=10.4),
        TranscriptionWord(word="body", start=10.4, end=10.8),
        TranscriptionWord(word="line", start=10.8, end=11.3),
        TranscriptionWord(word="Hook", start=40.2, end=40.6),
        TranscriptionWord(word="first!", start=40.6, end=41.2),
    ]

    ass_body_only = tmp_path / "body_only.ass"
    compile_ass_subtitles(
        words, clip, SubtitlePreset(words_per_line=3), ass_body_only, cold_open_offset=2.5, subtitle_cold_open=False
    )
    ev_body = _parse_dialogues(ass_body_only)
    assert len(ev_body) == 3
    assert all(start_cs >= 250 for start_cs, _, _ in ev_body)

    ass_with_co = tmp_path / "with_co.ass"
    compile_ass_subtitles(
        words, clip, SubtitlePreset(words_per_line=3), ass_with_co, cold_open_offset=2.5, subtitle_cold_open=True
    )
    ev_co = _parse_dialogues(ass_with_co)
    assert len(ev_co) == 5
    # Cold open events precede offset 250cs
    assert ev_co[0][0] == 20
    assert ev_co[1][1] <= 250
    assert "HOOK FIRST!" in _strip_ass_tags(ev_co[0][2])
    # Main body starts at >= 250cs
    assert ev_co[2][0] == 250
    for idx in range(len(ev_co) - 1):
        assert ev_co[idx][1] <= ev_co[idx + 1][0]


def test_ass_subtitles_unsorted_overlapping_input_and_brace_sanitization(tmp_path):
    """Out-of-order/overlapping source timestamps and ASS braces never produce invalid intervals."""
    clip = ClipCandidate(clip_id="clip_edge", start_time=0.0, end_time=5.0)
    words = [
        TranscriptionWord(word="second", start=1.10, end=1.60),
        TranscriptionWord(word="{first}", start=0.50, end=1.40),
        TranscriptionWord(word="   ", start=1.50, end=1.60),
        TranscriptionWord(word="third", start=1.55, end=2.10),
    ]
    ass_path = tmp_path / "edge.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=2, uppercase=False), ass_path)

    events = _parse_dialogues(ass_path)
    assert len(events) == 3
    assert "{" not in _strip_ass_tags(events[0][2])
    assert _strip_ass_tags(events[0][2]) == "first second"
    for start_cs, end_cs, _ in events:
        assert start_cs < end_cs
    for idx in range(len(events) - 1):
        assert events[idx][1] <= events[idx + 1][0]
    assert format_ass_timestamp(0.0) == "0:00:00.00"


def test_pause_splits_chunk_and_hides_future_words(tmp_path):
    """Mid-sentence pause splits chunks and hides unspoken words until their start timestamp."""
    clip = ClipCandidate(clip_id="clip_pause", start_time=0.0, end_time=10.0)
    words = [
        TranscriptionWord(word="eu", start=1.00, end=1.15),
        TranscriptionWord(word="acredito", start=1.18, end=1.50),
        TranscriptionWord(word="que", start=2.10, end=2.25),
        TranscriptionWord(word="fadas", start=2.28, end=2.60),
        TranscriptionWord(word="não", start=2.62, end=2.80),
        TranscriptionWord(word="existem", start=2.82, end=3.20),
    ]
    ass_path = tmp_path / "pause.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=3), ass_path)

    events = _parse_dialogues(ass_path)
    assert len(events) == 6
    # First event ("EU"): neither "ACREDITO" nor "QUE" is visible yet; "QUE" isn't even in chunk 1
    assert _visible_text(events[0][2]) == "EU"
    assert "QUE" not in _strip_ass_tags(events[0][2])
    assert _visible_text(events[1][2]) == "EU ACREDITO"
    assert "QUE" not in _strip_ass_tags(events[1][2])
    # All events prior to "que" start (210cs) never display "QUE"
    for s_cs, e_cs, txt in events:
        if s_cs < 210:
            assert e_cs <= 210
            assert "QUE" not in _visible_text(txt)
    assert _visible_text(events[2][2]) == "QUE"


def test_progressive_never_reveals_word_before_its_start(tmp_path):
    """Every visible word in progressive mode must have start_cs <= event start_cs."""
    clip = ClipCandidate(clip_id="clip_prop", start_time=0.0, end_time=10.0)
    words = [
        TranscriptionWord(word="um", start=0.20, end=0.35),
        TranscriptionWord(word="dois", start=0.40, end=0.55),
        TranscriptionWord(word="tres", start=0.60, end=0.80),
        TranscriptionWord(word="quatro", start=1.30, end=1.50),
        TranscriptionWord(word="cinco", start=1.55, end=1.75),
        TranscriptionWord(word="seis", start=1.80, end=2.10),
        TranscriptionWord(word="sete", start=2.15, end=2.40),
    ]
    word_starts_cs = {w.word.upper(): int(round(w.start * 100)) for w in words}
    ass_path = tmp_path / "prop.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=3), ass_path)

    events = _parse_dialogues(ass_path)
    assert len(events) == len(words)
    for s_cs, _e_cs, raw_text in events:
        for token in _visible_text(raw_text).split():
            assert word_starts_cs[token] <= s_cs


def test_stretched_whisper_end_still_splits(tmp_path):
    """Whisper-stretched word end (>1.0s) is capped by _effective_end so pauses still split chunks."""
    clip = ClipCandidate(clip_id="clip_stretch", start_time=0.0, end_time=6.0)
    words = [
        TranscriptionWord(word="eu", start=0.00, end=0.20),
        TranscriptionWord(word="acredito", start=0.20, end=2.00),  # stretched across 1.8s gap
        TranscriptionWord(word="que", start=2.00, end=2.30),
    ]
    ass_path = tmp_path / "stretch.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(words_per_line=3, pause_split_sec=0.40), ass_path)

    events = _parse_dialogues(ass_path)
    assert len(events) == 3
    assert "QUE" not in _strip_ass_tags(events[0][2])
    assert "QUE" not in _strip_ass_tags(events[1][2])
    assert _visible_text(events[2][2]) == "QUE"


def test_terminal_and_soft_punctuation_breaks(tmp_path):
    """Terminal punctuation always breaks chunks; soft punctuation breaks >=2 words without 1-word orphans."""
    clip = ClipCandidate(clip_id="clip_punct", start_time=0.0, end_time=10.0)
    # Terminal punctuation breaks even with tiny 0.05s gap
    words_term = [
        TranscriptionWord(word="oi", start=0.00, end=0.15),
        TranscriptionWord(word="galera!", start=0.20, end=0.45),
        TranscriptionWord(word="tudo", start=0.50, end=0.70),
        TranscriptionWord(word="bem?", start=0.75, end=1.00),
    ]
    ass_term = tmp_path / "term.ass"
    compile_ass_subtitles(words_term, clip, SubtitlePreset(words_per_line=4), ass_term)
    ev_term = _parse_dialogues(ass_term)
    assert _strip_ass_tags(ev_term[0][2]) == "OI GALERA!"
    assert _strip_ass_tags(ev_term[2][2]) == "TUDO BEM?"

    # Soft punctuation: 4 words ("eu acho, que sim") splits 2+2, while 3 words ("a b, c") avoids 1-word orphan
    words_soft_4 = [
        TranscriptionWord(word="eu", start=0.00, end=0.15),
        TranscriptionWord(word="acho,", start=0.18, end=0.40),
        TranscriptionWord(word="que", start=0.42, end=0.60),
        TranscriptionWord(word="sim", start=0.62, end=0.85),
    ]
    ass_soft_4 = tmp_path / "soft4.ass"
    compile_ass_subtitles(words_soft_4, clip, SubtitlePreset(words_per_line=4), ass_soft_4)
    ev_soft_4 = _parse_dialogues(ass_soft_4)
    assert _strip_ass_tags(ev_soft_4[0][2]) == "EU ACHO,"
    assert _strip_ass_tags(ev_soft_4[2][2]) == "QUE SIM"

    words_soft_3 = [
        TranscriptionWord(word="a", start=0.00, end=0.10),
        TranscriptionWord(word="b,", start=0.12, end=0.30),
        TranscriptionWord(word="c", start=0.32, end=0.50),
    ]
    ass_soft_3 = tmp_path / "soft3.ass"
    compile_ass_subtitles(words_soft_3, clip, SubtitlePreset(words_per_line=3), ass_soft_3)
    ev_soft_3 = _parse_dialogues(ass_soft_3)
    assert _strip_ass_tags(ev_soft_3[0][2]) == "A B, C"


def test_balanced_chunks_and_max_chars_per_line(tmp_path):
    """4 words with words_per_line=3 balance 2+2; long words obey max_chars_per_line safely."""
    clip = ClipCandidate(clip_id="clip_bal", start_time=0.0, end_time=10.0)
    words_4 = [
        TranscriptionWord(word="um", start=0.0, end=0.2),
        TranscriptionWord(word="dois", start=0.22, end=0.4),
        TranscriptionWord(word="tres", start=0.42, end=0.6),
        TranscriptionWord(word="quatro", start=0.62, end=0.85),
    ]
    ass_bal = tmp_path / "bal.ass"
    compile_ass_subtitles(words_4, clip, SubtitlePreset(words_per_line=3, max_chars_per_line=22), ass_bal)
    ev_bal = _parse_dialogues(ass_bal)
    assert _strip_ass_tags(ev_bal[0][2]) == "UM DOIS"
    assert _strip_ass_tags(ev_bal[2][2]) == "TRES QUATRO"

    # Long Portuguese words + one ultra-long single word must not loop or exceed max_chars for multi-word chunks
    words_long = [
        TranscriptionWord(word="INCONSTITUCIONAL", start=0.0, end=0.4),
        TranscriptionWord(word="EXTRAORDINARIAMENTE", start=0.42, end=0.8),
        TranscriptionWord(word="SIM", start=0.82, end=1.0),
    ]
    ass_long = tmp_path / "long.ass"
    compile_ass_subtitles(words_long, clip, SubtitlePreset(words_per_line=3, max_chars_per_line=16), ass_long)
    ev_long = _parse_dialogues(ass_long)
    assert len(ev_long) == 3
    assert _strip_ass_tags(ev_long[0][2]) == "INCONSTITUCIONAL"
    assert _strip_ass_tags(ev_long[1][2]) == "EXTRAORDINARIAMENTE"
    assert _strip_ass_tags(ev_long[2][2]) == "SIM"


def test_linger_extends_but_never_overlaps_next(tmp_path):
    """linger_sec extends chunk-last word before a pause and clamps cleanly against next word start."""
    clip = ClipCandidate(clip_id="clip_linger", start_time=0.0, end_time=5.0)
    words = [
        TranscriptionWord(word="pausa.", start=0.50, end=0.80),  # +20cs linger -> 100cs
        TranscriptionWord(word="curta.", start=2.00, end=2.30),  # next at 2.40 -> clamped to 240cs
        TranscriptionWord(word="logo", start=2.40, end=2.70),
    ]
    ass_path = tmp_path / "linger.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(linger_sec=0.20), ass_path)

    events = _parse_dialogues(ass_path)
    assert len(events) == 3
    assert events[0] == (50, 100, events[0][2])
    assert events[1][1] == 240
    assert events[2][0] == 240
    for idx in range(len(events) - 1):
        assert events[idx][1] <= events[idx + 1][0]


def test_reveal_modes_chunk_progressive_center_and_karaoke_fill(tmp_path):
    """All reveal_mode variants and active_word_pop emit valid ASS without overlaps."""
    clip = ClipCandidate(clip_id="clip_modes", start_time=0.0, end_time=5.0)
    words = [
        TranscriptionWord(word="olha", start=0.20, end=0.50),
        TranscriptionWord(word="so", start=0.52, end=0.80),
        TranscriptionWord(word="isso", start=0.82, end=1.20),
    ]

    # 1. Legacy chunk mode shows full chunk immediately
    ass_chunk = tmp_path / "chunk.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(reveal_mode="chunk"), ass_chunk)
    ev_chunk = _parse_dialogues(ass_chunk)
    assert _visible_text(ev_chunk[0][2]) == "OLHA SO ISSO"

    # 2. progressive_center truncates unspoken words rather than hiding with alpha
    ass_center = tmp_path / "center.ass"
    compile_ass_subtitles(
        words, clip, SubtitlePreset(reveal_mode="progressive_center", active_word_pop=True), ass_center
    )
    ev_center = _parse_dialogues(ass_center)
    assert _strip_ass_tags(ev_center[0][2]) == "OLHA"
    assert _strip_ass_tags(ev_center[1][2]) == "OLHA SO"
    assert _strip_ass_tags(ev_center[2][2]) == "OLHA SO ISSO"
    assert r"\t(0,80,\fscx112\fscy112)" in ev_center[0][2]
    assert r"\fscx100\fscy100" in ev_center[0][2]

    # 3. karaoke_fill emits 1 Dialogue per chunk; \kf spans spoken duration (100cs) while Dialogue lingers (+20cs)
    ass_kf = tmp_path / "kf.ass"
    compile_ass_subtitles(words, clip, SubtitlePreset(reveal_mode="karaoke_fill", linger_sec=0.20), ass_kf)
    ev_kf = _parse_dialogues(ass_kf)
    assert len(ev_kf) == 1
    start_cs, end_cs, line = ev_kf[0]
    assert line.startswith(r"{\2a&HFF&}")
    kf_durs = [int(d) for d in re.findall(r"\\kf(\d+)", line)]
    assert len(kf_durs) == 3
    assert sum(kf_durs) == 100
    assert sum(kf_durs) < (end_cs - start_cs)


def test_subtitle_preset_backward_compatibility():
    """Legacy SubtitlePreset payloads validate with safe defaults; invalid reveal_mode fails."""
    legacy = SubtitlePreset.model_validate({"words_per_line": 4, "uppercase": False})
    assert legacy.words_per_line == 4
    assert legacy.uppercase is False
    assert legacy.reveal_mode == "progressive"
    assert legacy.pause_split_sec == 0.40
    assert legacy.split_on_punctuation is True
    assert legacy.max_chars_per_line == 22
    assert legacy.linger_sec == 0.20
    assert legacy.active_word_pop is False

    with pytest.raises(ValidationError):
        SubtitlePreset.model_validate({"reveal_mode": "unknown_mode"})
