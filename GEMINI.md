# AutoClip — Project Context (`GEMINI.md`)

Desktop application (Windows, Python 3.12 + PyWebView + Vanilla ES Modules) that ingests long streams/videos, runs Faster-Whisper + signal fusion + Gemini scoring, and renders 9:16 vertical shorts with dynamic ASS karaoke subtitles via FFmpeg.

## Workspace & Environment
- Active root: `C:\autoclip` (always open this folder as the active workspace in new conversations).
- Virtualenv: `.\.venv\Scripts\python.exe` / `.\.venv\Scripts\pytest.exe`.
- Packaged app: `C:\autoclip\dist\AutoClip\AutoClip.exe` (Start Menu shortcut also points here).
- User data at runtime (`%LOCALAPPDATA%\AutoClip`): SQLite DB, `jobs/<job_id>/`, `output/`, `logs/`.

## Architecture Map
- `src/pipeline.py` — 7-stage `AutoClipPipeline` orchestrator (source download -> audio extraction -> Faster-Whisper transcription -> Gemini/fallback clip selection -> parallel segment downloads -> FFmpeg render + ASS burn -> completion).
- `src/core/` — `config.py` (`PipelineSettings`, `discover_ffmpeg`, `get_paths`), `models.py` (`Job`, `Clip`, `ClipCandidate`, `SubtitlePreset`, `CreatorPreset`, `TranscriptionWord`), `database.py`, `fsm.py`, `presets.py`, `storage.py`, `security.py`.
- `src/ingestors/` — `ytdlp_ingestor.py`, `heatmap_extractor.py`.
- `src/analyzers/` — `audio_analyzer.py`, `vad_detector.py`, `signal_fusion.py`.
- `src/transcription/` — `whisper_engine.py` (progress callbacks throttled to avoid IPC flooding).
- `src/llm_engine/` — `gemini_client.py` (`DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"`). See `src/llm_engine/GEMINI.md`.
- `src/subtitles/` — `ass_generator.py`. See `src/subtitles/GEMINI.md`.
- `src/video_engine/` — `renderer.py` (`VideoRenderEngine`, `build_filtergraph`, `scale_preset_crop`).
- `src/gui/` — Local HTTP/SSE server, subprocess `JobManager`, and frontend (`web/`). See `src/gui/GEMINI.md`.
- `packaging/` — `build.ps1` and `autoclip.spec` (PyInstaller build + `--self-test`).

## Mandatory Verification Commands
Run all of these from `C:\autoclip` after code changes:
1. Python test suite:
   ```powershell
   .\.venv\Scripts\pytest.exe -vv
   ```
2. Web JS syntax check (if any file under `src/gui/web/` changed):
   ```powershell
   Get-ChildItem -Path src\gui\web\js -Recurse -Filter *.js | ForEach-Object { node --check $_.FullName; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
   ```
3. Definitive `.exe` build & smoke test (stop any running `AutoClip.exe` first):
   ```powershell
   .\packaging\build.ps1
   .\dist\AutoClip\AutoClip.exe --self-test | Out-String
   ```

## Global Invariants
- Never hardcode secrets or API keys; use `mask_secrets()` on logs and `keyring`/settings store.
- Maintain Windows + PyInstaller (`_MEIPASS` / `sys.frozen`) path compatibility via `get_paths()`.
- Changes to `src/` or `configs/` are NOT reflected in `AutoClip.exe` until `.\packaging\build.ps1` is re-run.
