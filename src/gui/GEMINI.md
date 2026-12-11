# `src/gui` — Desktop GUI, Job Runner & Web Frontend (`GEMINI.md`)

## Key Files
- `app.py` — PyWebView desktop entrypoint & `--self-test` diagnostic mode.
- `server.py` — Local HTTP server (`127.0.0.1`), token auth (`X-AutoClip-Token`), Range `206` media streaming, SSE `/events`, and `DELETE /api/jobs/{id}`.
- `job_runner.py` — `EventBus` and `JobManager` managing queued/running worker subprocesses (`worker.py`).
- `web/index.html`, `web/css/app.css` — Single-page shell, modals (`#delete-job-dialog`, `#clip-player-dialog`), and styles.
- `web/js/store.js` — Reactive client store + SSE event handlers (`logsByJob` is a `Map`; always read via `store.getJobLogs(jobId)`).
- `web/js/ui.js` — Icons, toasts, modal dialog helpers (`setupDialogs`, `confirmDeleteJob`, `openClipPlayerModal`).
- `web/js/views/` — `workspace.js` (Produção / Fila e processamento), `clips.js`, `presets.js`, `settings.js`, `storage.js`.

## Critical Invariants (Do Not Break)
1. **Worker IPC Protocol (`@@AC@@`):**
   - `worker.py` emits structured JSON lines prefixed with `@@AC@@` (`progress`, `log`, `error`, `done`).
   - `_execute_worker` in `job_runner.py` MUST ignore whitespace-only stdout lines (`if not line.strip(): continue`) so `\r` progress padding from `yt-dlp` does not pollute `gui.log` or SSE `job_log`.
2. **HTML `<dialog>` `returnValue` Lifecycle (`ui.js`):**
   - `<form method="dialog">` sets `dlg.returnValue` (`"confirm"` / `"cancel"`) right before firing `'close'`.
   - NEVER reset `dlg.returnValue = ''` inside a global `'close'` listener in `setupDialogs()`, because that runs before `confirmDeleteJob()` reads `dlg.returnValue` and silently cancels deletion. Reset `dlg.returnValue = ''` *before* `dlg.showModal()` instead.
3. **Queue Row Buttons (`workspace.js` + `app.css`):**
   - Each row in `#ws-job-list` (`.job-list-item`) is a flex container with `.job-list-select` (`[data-select-job]`) and a sibling `.job-list-delete` (`[data-delete-job]`) — never nest `<button>` inside `<button>`.
   - Both `[data-delete-job]` and `#ws-delete-btn` share `handleDeleteJob(job)` and stay disabled while `store.isJobActive(job.status)` is true (`JobManager.delete_job` returns HTTP `409` on active/queued jobs).
4. **Gemini Model List (`settings.js`):**
   - Keep `BUILTIN_GEMINI_MODELS` aligned with `src/llm_engine/gemini_client.py` (`gemini-4-hydrogen` default).
5. **Theme Persistence (`store.js` & `index.html`):**
   - `localStorage` key `'autoclip.theme'` stores `'dark'`, `'light'`, or `'system'` (default `'dark'`); `<meta name="color-scheme" id="meta-color-scheme">` and `:root[data-theme]` stay synchronized so `light-dark()` tokens switch cleanly without FOUC.
6. **CSS Cascade Layers (`app.css`):**
   - Preserve `@layer reset, tokens, base, components, views, utilities;` order so utility overrides and component tokens remain deterministic under offline Chromium/WebView2.
7. **Clip Player Shortcuts & Inline Edit (`ui.js`):**
   - `#clip-player-dialog` supports keyboard review (`Space`/`K` Play/Pause, `J`/`L` ±5s, `A` Approve, `R` Reject, `ArrowLeft`/`ArrowRight` clip navigation) outside editable inputs and updates `title_overlay` / `caption_text` via `PATCH /api/clips/{id}`.
