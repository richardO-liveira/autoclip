# `src/subtitles` — Dynamic ASS Karaoke Generator (`GEMINI.md`)

## Key File
- `ass_generator.py` — `compile_ass_subtitles()`, `format_ass_timestamp()`, `_build_segment_dialogue_lines()`.

## Critical Invariants (Do Not Break)
1. **Strict Non-Overlapping Monotonic Centiseconds:**
   - Every emitted `Dialogue:` event MUST satisfy `0 <= start_cs < end_cs <= next_start_cs`.
   - Any overlap (`prev_end_cs > cur_start_cs`) causes `libass` (`Collisions: Normal`) to stack multiple subtitle lines vertically on screen.
   - Perform all timing math in integer centiseconds (`round(t * 100)` / `_format_ass_cs`) so float rounding never creates `1cs` overlaps.
2. **Single `cold_open_offset` Application:**
   - Apply `dst_offset` (`cold_open_offset`) **once** to relative segment timestamps `[0, seg_dur]`. Never add `cold_open_offset` again to already-offset `chunk_start_rel` or `w_start_rel` values.
3. **Simultaneous Whisper Timestamps & Sanitization:**
   - Sort words defensively by `(w.start, w.end)` and strip `\`, `{`, `}`, `\r`, `\n` via `_sanitize_word()`, skipping empty tokens.
   - When Whisper emits identical start timestamps for consecutive words, subdivide available centiseconds up to the next temporal anchor cleanly so every word gets a distinct non-overlapping slice.
4. **Cold Open Subtitling:**
   - `compile_ass_subtitles(..., cold_open_offset=cold_open_dur, subtitle_cold_open=use_cold_open)` compiles `[cold_open_start, cold_open_end]` at `dst_offset=0.0` (bounded `<= cold_open_dur`) followed by `[clip.start_time, clip.end_time]` at `dst_offset=cold_open_dur`.
   - `VideoRenderEngine.render_clip()` in `src/video_engine/renderer.py` passes `subtitle_cold_open=use_cold_open`.
5. **Progressive Sync, Pause/Punctuation Splitting & Linger:**
   - In progressive modes (`progressive`, `progressive_center`, `karaoke_fill`), unspoken words must NEVER be visible before their `start` timestamp (`{\alpha&HFF&}` hides future words in `progressive`, truncation hides them in `progressive_center`, `{\2a&HFF&}` + `\kf` hides them in `karaoke_fill`).
   - `_effective_end(w)` caps word tails at `_MAX_WORD_SPAN_SEC = 1.0` so Whisper-stretched word ends do not swallow inter-word pauses; `_effective_end` must NEVER alter `w.start`.
   - Phrases break rigidly on `gap >= pause_split_sec` or terminal punctuation, soft clauses break on `, ; :` only with `>= 2` words on both sides, and `_balanced_chunks` respects `words_per_line` and `max_chars_per_line`.
   - Trailing `linger_sec` on `is_chunk_last` is always clamped by `min(next_s, seg_end_cs, ...)` so it never overlaps the next event.

## Relevant Tests
- `tests/test_subtitles.py`
- `tests/gui/test_renderer_layouts.py`
