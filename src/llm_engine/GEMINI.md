# `src/llm_engine` — Gemini Viral Scoring & Windowing (`GEMINI.md`)

## Key File
- `gemini_client.py` — `GeminiClient` (`google-genai` SDK wrapper), model configuration, retry policy, and candidate scoring.

## Critical Invariants (Do Not Break)
1. **Default Model:**
   - `DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"` (also mirrored as default in `src/core/config.py` `PipelineSettings.gemini_model`).
   - `_build_thinking_config(model)` adapts thinking parameters safely per model family (e.g. Gemini 4 / 3.x vs 2.5).
2. **Explicit Timeouts & Fast-Fail Retries:**
   - Every client call MUST enforce `HttpOptions(timeout=90000, retry_options=HttpRetryOptions(attempts=1))` so hung network requests cannot stall the pipeline indefinitely.
   - Retry loop (`max_retries=2`) ONLY retries transient errors (e.g. `429`, `5xx`, timeouts) and MUST fail fast on non-retryable client errors (`400`, `401`, `403`, `404`).
3. **Top-K Window Pre-Filtering for Long Streams:**
   - For long streams (e.g. 3-hour VODs), `analyze_stream()` pre-filters fusion windows down to `max(4, max_clips * 2)` top candidates before invoking Gemini in parallel (`ThreadPoolExecutor(max_workers=min(3, ...))`).
   - Partial window failures must degrade gracefully rather than aborting already-scored windows unless total failure occurs and fallback is disabled.

## Relevant Tests
- `tests/test_gemini_client.py`
