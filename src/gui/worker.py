"""Subprocess worker entrypoint for isolated AutoClip pipeline execution."""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import sys
import threading
from typing import Optional, Sequence

from src.core.config import get_paths
from src.core.database import get_session, init_db
from src.core.fsm import JobStateMachine, atomic_write_json, determine_resume_state
from src.core.models import Job, JobStatus
from src.core.security import SENSITIVE_SUBPROCESS_ENV_VARS, mask_secrets
from src.gui.settings_store import get_gemini_api_key, load_settings
from src.pipeline import AutoClipPipeline, ProgressEvent

PROTOCOL_PREFIX = "@@AC@@"
_EMIT_LOCK = threading.Lock()
_EVENTS_FH = None
_EVENTS_PATH = ""


def _close_events_file() -> None:
    """Flush and close the persistent worker events file handle if open."""
    global _EVENTS_FH, _EVENTS_PATH
    with _EMIT_LOCK:
        if _EVENTS_FH is not None:
            try:
                _EVENTS_FH.flush()
            except Exception:
                pass
            try:
                _EVENTS_FH.close()
            except Exception:
                pass
            _EVENTS_FH = None
        _EVENTS_PATH = ""


def _emit(payload: dict) -> None:
    """Emit a flushed JSON protocol line on stdout (and optional JSONL events file)."""
    global _EVENTS_FH, _EVENTS_PATH
    line = json.dumps(payload, ensure_ascii=False)
    events_file = os.environ.get("AUTOCLIP_EVENTS_FILE", "").strip()
    with _EMIT_LOCK:
        if events_file:
            try:
                if _EVENTS_FH is None or _EVENTS_FH.closed or _EVENTS_PATH != events_file:
                    if _EVENTS_FH is not None:
                        try:
                            _EVENTS_FH.close()
                        except Exception:
                            pass
                    _EVENTS_FH = open(events_file, "a", encoding="utf-8")
                    _EVENTS_PATH = events_file
                _EVENTS_FH.write(line + "\n")
                _EVENTS_FH.flush()
            except Exception:
                if _EVENTS_FH is not None:
                    try:
                        _EVENTS_FH.close()
                    except Exception:
                        pass
                    _EVENTS_FH = None
                _EVENTS_PATH = ""
        try:
            sys.stdout.write(f"{PROTOCOL_PREFIX}{line}\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            pass


class _ProtocolLogHandler(logging.Handler):
    """Forward structured Python log records from worker to the parent GUI runner."""

    def __init__(self, job_id: str, extra_secrets: Optional[Sequence[str]] = None) -> None:
        super().__init__()
        self.job_id = job_id
        self.extra_secrets: Optional[Sequence[str]] = extra_secrets

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = mask_secrets(self.format(record), extra_secrets=self.extra_secrets)
            level = record.levelname.lower()
            if level not in ("debug", "info", "warning", "error", "critical"):
                level = "info"
            _emit(
                {
                    "type": "log",
                    "job_id": self.job_id,
                    "level": "error" if level == "critical" else level,
                    "message": msg,
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception:
            pass


def run_worker(job_id: str, max_clips: int = 3) -> int:
    """Execute AutoClipPipeline for a single job with structured stdout progress."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    handler = _ProtocolLogHandler(job_id)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    root_logger = logging.getLogger("src")
    prev_propagate = root_logger.propagate
    root_logger.setLevel(logging.INFO)
    root_logger.propagate = False
    root_logger.addHandler(handler)

    paths = get_paths()
    paths.ensure_dirs()
    init_db()

    settings = load_settings()
    pipeline_settings = settings.to_pipeline_settings()
    meta_file = paths.jobs_dir / job_id / "gui_meta.json"
    pending_resume_stage = None
    if meta_file.is_file():
        try:
            job_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(job_meta, dict):
                lang_override = str(job_meta.get("whisper_language") or "").strip()
                if lang_override:
                    pipeline_settings.whisper_language = lang_override
                raw_pending = str(job_meta.get("pending_resume_stage") or "").strip()
                if raw_pending:
                    try:
                        pending_resume_stage = JobStatus(raw_pending)
                    except ValueError:
                        pending_resume_stage = None
                    job_meta["pending_resume_stage"] = None
                    try:
                        atomic_write_json(meta_file, job_meta)
                    except OSError:
                        pass
        except Exception:
            pass
    api_key = get_gemini_api_key()
    extra_secrets = [api_key] if api_key else None
    handler.extra_secrets = extra_secrets

    def _mask_detail(val):
        if isinstance(val, str):
            return mask_secrets(val, extra_secrets=extra_secrets)
        if isinstance(val, dict):
            return {k: _mask_detail(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_mask_detail(v) for v in val]
        return val

    def on_progress(ev: ProgressEvent) -> None:
        now = datetime.now(timezone.utc).isoformat()
        clean_msg = mask_secrets(ev.message, extra_secrets=extra_secrets)
        clean_detail = _mask_detail(ev.detail) if ev.detail is not None else None
        _emit(
            {
                "type": "progress",
                "job_id": job_id,
                "stage": ev.stage,
                "stage_progress": ev.stage_progress,
                "overall_progress": ev.overall_progress,
                "message": clean_msg,
                "level": ev.level,
                "detail": clean_detail,
                "ts": now,
            }
        )
        _emit(
            {
                "type": "log",
                "job_id": job_id,
                "level": ev.level if ev.level != "success" else "info",
                "message": clean_msg,
                "ts": now,
            }
        )

    saved_sensitive_env: dict[str, str] = {}
    for env_key in list(os.environ.keys()):
        if env_key.upper() in SENSITIVE_SUBPROCESS_ENV_VARS:
            saved_sensitive_env[env_key] = os.environ.pop(env_key)

    try:
        with get_session() as session:
            job = session.get(Job, job_id)
            if not job:
                _emit(
                    {
                        "type": "error",
                        "job_id": job_id,
                        "message": f"Job '{job_id}' não encontrado no banco de dados.",
                    }
                )
                return 1

            # Prepare resume transition cleanly if job previously failed or stopped mid-stage
            resume_stage = pending_resume_stage or determine_resume_state(
                job_id,
                base_jobs_dir=paths.jobs_dir,
                output_shorts_dir=paths.output_dir,
            )
            if resume_stage == JobStatus.COMPLETED:
                resume_stage = JobStatus.RENDERING
            if (pending_resume_stage is not None or job.status != JobStatus.QUEUED) and job.status != resume_stage:
                fsm = JobStateMachine(job, session, base_jobs_dir=paths.jobs_dir)
                fsm.transition_to(resume_stage, is_resume=True)

            pipeline = AutoClipPipeline(
                job=job,
                session=session,
                base_jobs_dir=paths.jobs_dir,
                output_shorts_dir=paths.output_dir,
                gemini_api_key=api_key,
                settings=pipeline_settings,
                progress_cb=on_progress,
            )
            rendered = pipeline.run(max_clips=max_clips)
            _emit(
                {
                    "type": "done",
                    "job_id": job_id,
                    "rendered_count": len(rendered),
                    "rendered_paths": [str(p) for p in rendered],
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
            )
            return 0

    except Exception as exc:
        masked = mask_secrets(str(exc), extra_secrets=extra_secrets)
        _emit(
            {
                "type": "error",
                "job_id": job_id,
                "message": masked,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        )
        return 1
    finally:
        for env_key, env_val in saved_sensitive_env.items():
            os.environ[env_key] = env_val
        root_logger.removeHandler(handler)
        root_logger.propagate = prev_propagate
        _close_events_file()


def main(argv=None) -> int:
    """CLI entrypoint for worker subprocess."""
    parser = argparse.ArgumentParser(description="AutoClip Pipeline Worker")
    parser.add_argument("--job-id", required=True, help="Target job ID to process")
    parser.add_argument("--max-clips", type=int, default=3, help="Maximum clips to render")
    args = parser.parse_args(argv)
    return run_worker(args.job_id, max_clips=args.max_clips)


if __name__ == "__main__":
    raise SystemExit(main())
