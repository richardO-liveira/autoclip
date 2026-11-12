# AutoClip E2E Testing Infrastructure Specification (TEST_INFRA.md)

## 1. Architectural Philosophy: Requirement-Driven Opaque-Box Testing
The AutoClip test suite is designed strictly as an **opaque-box, requirement-driven verification system**.
- Tests evaluate the system through its **public interface contracts**, file system deliverables, and database state transitions.
- Tests **never** couple to private internal helpers, variable names, or non-contractual implementation details.
- All testing runs deterministically offline without downloading multi-gigabyte streams from YouTube or exhausting Gemini API quotas.
- Clear mock boundaries isolate external networks (`yt-dlp`, Google Gemini API) while allowing optional live integration verification (`pytest -m live_api`).

---

## 2. Directory Layout & Test Suite Topology

```
tests/
├── __init__.py
├── conftest.py                          # Global pytest fixtures (synthetic files, DB sessions, presets)
├── fixtures/                            # Deterministic synthetic test fixture engines
│   ├── __init__.py
│   ├── generate_synthetic_stream.py     # FFmpeg lavfi 1080p60 generator (gameplay + facecam overlay)
│   ├── generate_audio_spikes.py         # Mathematical audio wave generator (Delta-dB > 15 dB/s)
│   ├── generate_facecam_mock.py         # Synthetic video with moving face box for hysteresis testing
│   ├── mock_data.py                     # Synthetic data factories and response mocks
│   ├── mock_transcription.json          # Pre-computed word-level timestamp dataset
│   └── mock_heatmap.json                # Synthetic YouTube most-replayed intensity points
├── validators/                          # Automated format & quality assertions
│   ├── __init__.py
│   └── shorts_validator.py              # Automated ffprobe validation engine for /home/antigravity/output/shorts/
├── tier1_features/                      # Tier 1: Feature Coverage (Component & Contract Isolation)
│   ├── __init__.py
│   ├── test_ingestor_ytdlp.py           # yt-dlp metadata query, surgical audio extraction
│   ├── test_analyzers_signals.py        # Audio RMS calculation, Silero VAD, multi-modal signal fusion
│   ├── test_transcription_whisper.py    # faster-whisper INT8 CPU with AVX-512, word timestamps
│   ├── test_llm_gemini.py               # Gemini structured outputs with Pydantic validation
│   ├── test_subtitles_ass.py            # TikTok dynamic ASS karaoke styling, word-by-word highlight
│   ├── test_video_engine.py             # Corrected filtergraph (crop 972x1080, scale 1080x1200, vstack, loudnorm, SAR 1:1, DAR 9:16)
│   └── test_storage_fsm.py              # SQLite WAL database, ACID job states, atomic checkpointing
├── tier2_boundaries/                    # Tier 2: Boundary & Edge Cases
│   ├── __init__.py
│   ├── test_boundary_silence.py         # Silence / 0 speech input handling
│   ├── test_boundary_white_noise.py     # 100% white noise / 0 dBFS clipped audio
│   ├── test_boundary_no_face.py         # Zero face detected / streamer exits frame fallback
│   ├── test_boundary_multi_face.py      # Multiple faces tracking & dominance selection
│   ├── test_boundary_non_16_9.py        # Non-16:9 input scaling (1920x1200, 1280x720, 4:3)
│   ├── test_boundary_clip_limits.py     # Boundary clips at stream edges (t=0s, t=T_end)
│   ├── test_boundary_empty_llm.py       # Empty candidate list from LLM handling
│   ├── test_boundary_gemini_429.py      # Gemini 429 rate limit backoff & jitter
│   └── test_boundary_vfr_jitter.py      # Variable Frame Rate (VFR) timestamp jitter & CFR enforcement
├── tier3_combinations/                  # Tier 3: Combinations & Stress
│   ├── __init__.py
│   ├── test_combination_iou_dedup.py    # IoU >= 0.40 temporal merge deduplication
│   ├── test_combination_cold_open_hook.py # Cold-open hook concatenation & ASS subtitle timestamp offset
│   ├── test_stress_2vcpu_throttling.py  # 2 vCPU render concurrency throttling
│   └── test_stress_disk_watermark_gc.py # 85% disk watermark FIFO Garbage Collection
└── tier4_e2e_workloads/                 # Tier 4: E2E Workload Scenarios
    ├── __init__.py
    ├── test_e2e_synthetic_full_pipeline.py # Full autonomous pipeline run on synthetic 10-15m stream
    ├── test_e2e_crash_resume_recovery.py # Crash & resume recovery (SIGKILL during render, idempotent resume from checkpoint_state.json)
    └── test_e2e_ishowspeed_benchmark.py  # IShowSpeed streamer profile benchmark
```

---

## 3. Automated Output Validator Specification (`tests/validators/shorts_validator.py`)

Every short exported to `/home/antigravity/output/shorts/{clip_id}.mp4` must be validated against `ShortsValidator.validate(mp4_path: Path) -> ValidationReport`:

| Parameter | Assertion | Validation Method |
|---|---|---|
| **Location** | Must exist inside `/home/antigravity/output/shorts/` | `path.parent.resolve() == Path('/home/antigravity/output/shorts').resolve()` |
| **Container** | Valid MP4 with `moov` atom at front (`+faststart`) | `ffprobe -v error -show_entries format=format_name,format_long_name` verifies `mov,mp4,m4a,3gp,3g2,mj2`; hex check verifies `moov` precedes `mdat` |
| **Dimensions** | Exactly `1080` width by `1920` height | `stream['width'] == 1080 and stream['height'] == 1920` |
| **Pixel Format** | `yuv420p` (8-bit 4:2:0) | `stream['pix_fmt'] == 'yuv420p'` |
| **Video Codec** | `h264` (AVC) | `stream['codec_name'] == 'h264'` |
| **Sample Aspect Ratio (SAR)** | Exactly `1:1` (square pixels) | `stream.get('sample_aspect_ratio') == '1:1'` |
| **Display Aspect Ratio (DAR)** | Exactly `9:16` | `stream.get('display_aspect_ratio') == '9:16'` |
| **Frame Rate** | Constant Frame Rate (`30/1` or `60/1` $\pm 0.05$) | `stream['r_frame_rate'] in ('30/1', '60/1')` |
| **Audio Codec** | `aac` (LC profile) | `stream['codec_name'] == 'aac'` |
| **Audio Channels** | 1 (Mono) or 2 (Stereo) | `stream['channels'] in (1, 2)` |
| **Audio Sample Rate** | `44100 Hz` or `48000 Hz` | `stream['sample_rate'] in ('44100', '48000')` |
| **Audio Bitrate** | $\ge 128 \text{ kbps}$ | `int(stream['bit_rate']) >= 128000` |
| **Integrated Loudness** | **-14.0 LUFS $\pm 1.5$** | `ffmpeg -i ... -af loudnorm=print_format=json -f null -` parses `output_i` in range $[-15.5, -12.5]$ |
| **True Peak** | $\le -1.0 \text{ dBTP}$ | `output_tp <= -1.0` |
| **Duration** | Between 15.0s and 65.0s | `15.0 <= float(format['duration']) <= 65.0` |
| **File Size** | Between 3 MB and 60 MB | `3 * 1024 * 1024 <= file_size <= 60 * 1024 * 1024` |
| **Subtitle Burn-in** | Non-empty text overlay burned into video | Frame diff inspection at lower third ($Y \in [1300, 1650]$) confirms pixel text presence |

---

## 4. Test Fixtures Generation Engine Specification (`tests/fixtures/`)

### 4.1 Synthetic Stream Generator (`generate_synthetic_stream.py`)
Generates reproducible test streams rapidly via FFmpeg `lavfi` without network traffic:
- **Command**:
  ```bash
  ffmpeg -y \
    -f lavfi -i "testsrc2=size=1920x1080:rate=30:duration={duration}" \
    -f lavfi -i "sine=frequency=440:duration={duration}" \
    -vf "drawbox=x=1440:y=600:w=480:h=480:color=red@0.8:t=fill" \
    -c:v libx264 -preset ultrafast -pix_fmt yuv420p \
    -c:a aac -b:a 128k \
    "{output_path}"
  ```
- **Customizable Attributes**:
  - Duration (default 30s for unit tests, 600s for E2E tests).
  - Facecam placement box simulation (coordinates $X, Y, W, H$).
  - Audio tone / speech simulation.

### 4.2 Synthetic Audio Spike Fixture (`generate_audio_spikes.py`)
Generates isolated `.wav` / `.m4a` files with exact decibel transitions ($\Delta\text{dB} > 15\text{ dB/s}$):
- Baseline segment ($t \in [0, 15\text{s}]$): Background hum (-28 dBFS).
- Speech burst ($t \in [15, 30\text{s}]$): Synthetic harmonic tones (-18 dBFS).
- Energy scream spike ($t \in [30, 33\text{s}]$): Multi-frequency blast (-1.5 dBFS, $\Delta\text{dB} = +16.5\text{ dB}$).
- Reaction chatter ($t \in [33, 50\text{s}]$): Moderate speech (-14 dBFS).
- Resolution segment ($t \in [50, 60\text{s}]$): Silence (-60 dBFS).

### 4.3 Facecam Mock Generator (`generate_facecam_mock.py`)
Produces synthetic video testing deadzone hysteresis filter:
- Phase 1 ($0-5\text{s}$): Stationary face at $(960, 540)$.
- Phase 2 ($5-10\text{s}$): Micro-jitter within $\pm 10$ pixels ($< \Delta_{deadzone} = 153$ pixels) $\to$ Camera center must remain locked.
- Phase 3 ($10-15\text{s}$): Step shift to $X=1300$ ($> \Delta_{deadzone}$) $\to$ Camera center smoothly damps towards target ($\alpha=0.12$).
- Phase 4 ($15-20\text{s}$): Streamer leaves frame $\to$ Camera maintains last valid position without crashing to $(0,0)$.

### 4.4 Mock Data Fixtures
- `mock_transcription.json`: 200 word entries with timestamps, probabilities, and punctuation.
- `mock_heatmap.json`: YouTube "most replayed" normalized array matching audio spike coordinates.
- `mock_data.py`: Pre-canned `ViralClipsResponse` and `ClipCandidate` instances.

---

## 5. Specification of the 4 Test Tiers

### Tier 1: Feature Coverage (`tests/tier1_features/`)
1. **`test_ingestor_ytdlp.py`**:
   - `test_ytdlp_metadata_query_without_video_download`: Verifies `yt-dlp` extracts title, duration, available audio formats, and heatmap without writing video frames to disk.
   - `test_ytdlp_surgical_audio_download`: Verifies audio extraction downloads low-bitrate m4a/opus (~64-128kbps), asserts output file exists, format is audio-only, file size $< 5\text{MB}$ per 5 minutes.
2. **`test_analyzers_signals.py`**:
   - `test_audio_rms_calculation_decibels`: Asserts RMS calculation on calibrated sine wave produces $\pm 0.5\text{ dB}$ accuracy against reference decibel curve.
   - `test_silero_vad_speech_intervals`: Asserts VAD emits discrete `(start, end)` tuples for voiced intervals and ignores silent pauses.
   - `test_signal_fusion_normalization`: Asserts composite hype score $H(t) = w_{audio} \cdot S_{audio} + w_{vad} \cdot S_{vad} + w_{heat} \cdot S_{heat}$ maps strictly to range $[0.0, 1.0]$.
3. **`test_transcription_whisper.py`**:
   - `test_faster_whisper_int8_cpu_config`: Asserts initialization enforces `device="cpu"`, `compute_type="int8"`, `cpu_threads=2`.
   - `test_whisper_word_timestamp_emission`: Asserts output words contain valid monotonic timestamps (`word.start <= word.end`) and confidence probabilities in $[0.0, 1.0]$.
4. **`test_llm_gemini.py`**:
   - `test_gemini_pydantic_schema_validation`: Asserts candidate parser strictly validates `ClipCandidate` fields (`virality_score` $0-100$, `duration` $20-65\text{s}$, `suggested_title_overlay` $\le 50$ chars).
   - `test_gemini_structured_output_serialization`: Asserts model returns valid JSON conforming to `ViralClipsResponse`.
5. **`test_subtitles_ass.py`**:
   - `test_ass_script_info_and_styles`: Asserts generated `.ass` has `PlayResX: 1080`, `PlayResY: 1920`, `Style: TikTok` with DejaVu Sans / Montserrat font, yellow highlight tag `&H0000FFFF&`.
   - `test_ass_word_highlight_timing`: Asserts word highlight transitions match word-level start/end timestamps and are relative to clip start ($00:00:00.00$).
   - `test_ass_rapid_reading_chunking`: Asserts lines contain at most 1 to 3 words, uppercase, centered horizontally (`Alignment=2`).
6. **`test_video_engine.py`**:
   - `test_filtergraph_mathematical_correction`: Asserts filtergraph generated for 1080p source contains `crop=w=972:h=1080:x=474:y=0`, `scale=1080:1200`, `setsar=1:1,setdar=9/16` and **never** the buggy `crop=w=1080:h=1200`.
   - `test_ffmpeg_split_screen_render_execution`: Executes filtergraph against synthetic stream and validates resulting MP4 using `ShortsValidator`.
   - `test_loudnorm_filter_parameters`: Asserts integrated loudness achieves $-14 \pm 1.5\text{ LUFS}$ and true peak $\le -1.0\text{ dBTP}$.
7. **`test_storage_fsm.py`**:
   - `test_sqlite_wal_pragmas`: Asserts database connection enables `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=5000;`.
   - `test_job_state_machine_transitions`: Asserts valid DAG transitions (`QUEUED` $\to$ `DOWNLOADING_AUDIO` $\to$ `ANALYZING_SIGNALS` $\to$ `TRANSCRIBING` $\to$ `LLM_SCORING` $\to$ `DOWNLOADING_SEGMENTS` $\to$ `RENDERING` $\to$ `COMPLETED`).
   - `test_atomic_checkpoint_persistence`: Verifies `checkpoint_state.json` is updated atomically via temp file replace to prevent corrupted state on abrupt process termination.

---

### Tier 2: Boundary & Edge Cases (`tests/tier2_boundaries/`)
1. **`test_boundary_silence.py`**:
   - Pure silence audio (amplitude 0).
   - VAD returns 0 segments, transcription returns 0 words.
   - Pipeline transitions to `COMPLETED_EMPTY` without throwing unhandled exceptions or calling Gemini API (0 tokens consumed).
2. **`test_boundary_white_noise.py`**:
   - 100% white noise or clipped square wave (0 dBFS).
   - Audio energy analyzer clamps decibels cleanly without `inf` / `NaN`.
   - Normalizer clamps score to 1.0.
3. **`test_boundary_no_face.py`**:
   - Face detection finds 0 faces in frame.
   - Fallback activates automatically to static preset (`split_screen_preset` or center crop) without FFmpeg filter reinitialization failure.
4. **`test_boundary_multi_face.py`**:
   - Multiple faces in frame (e.g. co-streamer, guests).
   - Face tracker locks onto dominant face (largest area $\times$ confidence). Hysteresis deadzone suppresses frame-to-frame jumping.
5. **`test_boundary_non_16_9.py`**:
   - Input video resolutions: 1920x1200 (16:10), 1280x720 (720p), 1440x1080 (4:3), 2560x1080 (21:9).
   - Layout composer dynamically calculates crop dimensions based on source width and height. Output short remains strictly 1080x1920 (9:16) with SAR 1:1.
6. **`test_boundary_clip_limits.py`**:
   - Clip requested at $t=0.5\text{s}$: safety margin $(t - 2\text{s})$ is clamped to $0.0\text{s}$ (no negative seek).
   - Clip requested at $t = T_{end} - 0.5\text{s}$: safety margin $(t + 2\text{s})$ is clamped to $T_{vod}$ (no seek past EOF).
7. **`test_boundary_empty_llm.py`**:
   - Gemini returns valid JSON with `candidates = []`.
   - Pipeline completes with status `COMPLETED`, 0 clips rendered, 0 render errors.
8. **`test_boundary_gemini_429.py`**:
   - Mock Gemini API returns HTTP 429 ResourceExhausted.
   - Tenacity retry handler executes exponential backoff with jitter (1s, 2s, 4s).
   - On retry exhaustion, job transitions to `FAILED` with explicit `error_message`, preserving checkpoint in `LLM_SCORING`.
9. **`test_boundary_vfr_jitter.py`**:
   - Synthetic stream with Variable Frame Rate (VFR) timestamps.
   - Single-pass FFmpeg command applies `-fflags +genpts+discardcorruptts -r 30` to force Constant Frame Rate (CFR 30fps), preventing audio/video sync drift.

---

### Tier 3: Combinations & Stress (`tests/tier3_combinations/`)
1. **`test_combination_iou_dedup.py`**:
   - Window 1 outputs clip $[100.0, 145.0]$ (45s).
   - Window 2 outputs clip $[110.0, 155.0]$ (45s).
   - Temporal intersection is $[110.0, 145.0]$ (35s), union is $[100.0, 155.0]$ (55s).
   - $\text{IoU} = 35 / 55 \approx 0.636 \ge 0.40 \to$ merged into continuous clip $[100.0, 155.0]$.
   - Boundary test: $\text{IoU} < 0.40$ keeps both clips separate.
2. **`test_combination_cold_open_hook.py`**:
   - Clip candidate with cold open hook $[140.0, 142.5]$ (2.5s) and main body $[100.0, 135.0]$ (35s).
   - Output video concatenates hook first, followed by main body.
   - Dialogue subtitles for main body are shifted forward by $+2.5\text{s}$. Asserts subtitle timestamps align with audio.
3. **`test_stress_2vcpu_throttling.py`**:
   - 5 clips approved simultaneously in single job.
   - System constraints: 2 vCPUs, 0B swap.
   - Asserts render worker enforces sequential rendering (`concurrency = 1`) and FFmpeg thread limits (`-threads 2`), preventing CPU lockup and memory thrashing.
4. **`test_stress_disk_watermark_gc.py`**:
   - Populate job directory with mock audio and raw segments until mock disk usage $> 85\%$.
   - Garbage collector executes FIFO deletion of `temp_audio` and `raw_segment` files from finished jobs (`can_delete=True`).
   - Asserts disk usage drops below $75\%$, while final rendered shorts in `/home/antigravity/output/shorts/` and JSON transcripts remain untouched.

---

### Tier 4: E2E Workload Scenarios (`tests/tier4_e2e_workloads/`)
1. **`test_e2e_synthetic_full_pipeline.py`**:
   - Generates 10-minute synthetic stream with gameplay, facecam box, speech audio, and 2 scream spikes.
   - Executes autonomous pipeline CLI: `autoclip run --url synthetic://... --preset ishowspeed`.
   - Verifies complete lifecycle: `QUEUED` $\to$ `DOWNLOADING_AUDIO` $\to$ `ANALYZING_SIGNALS` $\to$ `TRANSCRIBING` $\to$ `LLM_SCORING` $\to$ `DOWNLOADING_SEGMENTS` $\to$ `RENDERING` $\to$ `COMPLETED`.
   - Validates that generated shorts in `/home/antigravity/output/shorts/` pass 100% of `ShortsValidator` assertions.
2. **`test_e2e_crash_resume_recovery.py`**:
   - Starts job; forcibly issues `kill -9` to the worker process during `RENDERING` stage.
   - Restarts via `autoclip resume <job_id>`.
   - Asserts pipeline detects existing `audio.m4a`, `signals_normalized.json`, and `transcription_words.json`, skips re-downloading and re-transcription, and resumes rendering pending clips.
   - Verifies idempotent completion with zero file corruption.
3. **`test_e2e_ishowspeed_benchmark.py`**:
   - Runs full pipeline using the official `ishowspeed.json` preset against synthetic streamer audio/video:
     - Detects scream decibel spikes ($\Delta\text{dB} > 15\text{ dB/s}$).
     - Generates 1-to-3 word punchy dynamic ASS subtitles with yellow highlight.
     - Creates 1080x1920 vertical shorts with 1080x720 top facecam and 1080x1200 bottom gameplay.
     - Validates loudness at $-14.0 \pm 1.5\text{ LUFS}$ and faststart MP4 output.

---

## 6. Execution and Verification Guide

Run the test suite using pytest inside the virtual environment:

```bash
# Run all tests (Tiers 1 to 4)
/home/antigravity/.venv/bin/pytest tests/ -v

# Run by Tier
/home/antigravity/.venv/bin/pytest tests/tier1_features/ -v
/home/antigravity/.venv/bin/pytest tests/tier2_boundaries/ -v
/home/antigravity/.venv/bin/pytest tests/tier3_combinations/ -v
/home/antigravity/.venv/bin/pytest tests/tier4_e2e_workloads/ -v

# Fast run excluding slow CPU / live API tests
/home/antigravity/.venv/bin/pytest tests/ -m "not slow and not live_api" -v
```
