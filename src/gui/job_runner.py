"""Single-queue FIFO job orchestrator, SSE event bus, and log manager for the desktop GUI."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import glob
import inspect
import json
import logging
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from sqlalchemy import func
from sqlmodel import select

from src.core.config import get_paths
from src.core.database import get_readonly_session, get_session, init_db
from src.core.fsm import (
    InvalidStateTransitionError,
    JobStateMachine,
    atomic_replace_with_retry,
    atomic_write_json,
    determine_resume_state,
)
from src.core.models import (
    Clip,
    ClipCandidate,
    ClipRenderOverride,
    Job,
    JobStatus,
    PlatformType,
    StorageItem,
    TranscriptionData,
    TranscriptionWord,
)
from src.core.presets import load_preset
from src.core.security import mask_secrets, sanitized_subprocess_env
from src.gui.frames import (
    clear_frame_cache,
    has_clip_source_media,
    invalidate_clip_poster,
    resolve_clip_source_media,
)
from src.gui.settings_store import load_settings
from src.gui.worker import PROTOCOL_PREFIX
from src.ingestors.ytdlp_ingestor import resolve_local_file_path
from src.transcription.whisper_engine import ensure_model, is_model_cached
from src.video_engine.renderer import VideoRenderEngine

logger = logging.getLogger(__name__)

ACTIVE_JOB_STATUSES = {
    JobStatus.DOWNLOADING_AUDIO,
    JobStatus.ANALYZING_SIGNALS,
    JobStatus.TRANSCRIBING,
    JobStatus.LLM_SCORING,
    JobStatus.DOWNLOADING_SEGMENTS,
    JobStatus.RENDERING,
}

STAGE_PROGRESS_DEFAULTS = {
    JobStatus.QUEUED.value: 0.0,
    JobStatus.DOWNLOADING_AUDIO.value: 0.08,
    JobStatus.ANALYZING_SIGNALS.value: 0.20,
    JobStatus.TRANSCRIBING.value: 0.40,
    JobStatus.LLM_SCORING.value: 0.62,
    JobStatus.DOWNLOADING_SEGMENTS.value: 0.77,
    JobStatus.RENDERING.value: 0.90,
    JobStatus.COMPLETED.value: 1.0,
    JobStatus.FAILED.value: 0.0,
}

_RESUME_STAGE_ORDER = (
    JobStatus.DOWNLOADING_AUDIO,
    JobStatus.ANALYZING_SIGNALS,
    JobStatus.TRANSCRIBING,
    JobStatus.LLM_SCORING,
    JobStatus.DOWNLOADING_SEGMENTS,
    JobStatus.RENDERING,
)

_PROGRESS_STAGE_RANK = {
    JobStatus.QUEUED.value: 0,
    JobStatus.DOWNLOADING_AUDIO.value: 1,
    JobStatus.ANALYZING_SIGNALS.value: 2,
    JobStatus.TRANSCRIBING.value: 3,
    JobStatus.LLM_SCORING.value: 4,
    JobStatus.DOWNLOADING_SEGMENTS.value: 5,
    JobStatus.RENDERING.value: 6,
}

MAX_MEMORY_LOGS = 5000
MAX_LOG_CACHE_JOBS = 64
MAX_OPEN_LOG_HANDLES = 4
MAX_LOG_FILE_BYTES = 5 * 1024 * 1024
LOG_FILE_TRIM_KEEP_BYTES = 2 * 1024 * 1024


class EventBus:
    """Thread-safe Server-Sent Events (SSE) broadcaster."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: Set[queue.Queue] = set()
        self._closed = False

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._subscribers.add(q)
            if self._closed:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            targets = list(self._subscribers)
        for q in targets:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

    def publish(self, event_type: str, data: Dict[str, Any]) -> None:
        item = {"event": event_type, "data": data}
        with self._lock:
            if self._closed:
                return
            targets = list(self._subscribers)
        for q in targets:
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass


def _infer_platform(source: str) -> PlatformType:
    low = source.strip().lower()
    if low.startswith("file:") or resolve_local_file_path(source) is not None:
        return PlatformType.LOCAL
    if "twitch.tv" in low:
        return PlatformType.TWITCH
    if "kick.com" in low:
        return PlatformType.KICK
    return PlatformType.YOUTUBE


def _create_kill_on_close_job_object() -> Optional[int]:
    """Create a Win32 Job Object configured to kill child processes if parent exits."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return None

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(handle)
            return None
        return int(handle)
    except Exception:
        return None


def _assign_proc_to_job_object(job_handle: Optional[int], proc: subprocess.Popen) -> None:
    """Attach a spawned subprocess to the Win32 Job Object (best-effort)."""
    if sys.platform != "win32" or not job_handle or proc is None:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        proc_handle = getattr(proc, "_handle", None)
        if proc_handle:
            kernel32.AssignProcessToJobObject(wintypes.HANDLE(job_handle), wintypes.HANDLE(int(proc_handle)))
            return

        pid = getattr(proc, "pid", None)
        if not pid:
            return
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        opened = kernel32.OpenProcess(0x0100 | 0x0001 | 0x100000, False, int(pid))
        if opened:
            try:
                kernel32.AssignProcessToJobObject(wintypes.HANDLE(job_handle), opened)
            finally:
                kernel32.CloseHandle(opened)
    except Exception:
        pass


def _close_win32_job_object(job_handle: Optional[int]) -> None:
    if sys.platform != "win32" or not job_handle:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(job_handle))
    except Exception:
        pass


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate worker subprocess and all FFmpeg/yt-dlp child processes."""
    poll_fn = getattr(proc, "poll", None)

    def _is_done() -> bool:
        if not callable(poll_fn):
            return False
        try:
            return poll_fn() is not None
        except Exception:
            return False

    if _is_done():
        return
    if sys.platform == "win32":
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            res = subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                env=sanitized_subprocess_env(),
                creationflags=creation,
            )
            if res.returncode == 0 or _is_done():
                return
        except Exception:
            pass
    else:
        try:
            pgid = os.getpgid(proc.pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
                if _is_done():
                    return
        except Exception:
            pass
    if not _is_done():
        try:
            proc.kill()
        except Exception:
            pass


class _ReadWriteLock:
    """Reentrant-reader read/write lock serializing exclusive data_dir switches."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._reader_counts: Dict[int, int] = {}
        self._writer_thread: Optional[int] = None
        self._writer_depth = 0
        self._waiting_writers = 0

    def acquire_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_thread == tid:
                self._reader_counts[tid] = self._reader_counts.get(tid, 0) + 1
                return
            if self._reader_counts.get(tid, 0) > 0:
                self._reader_counts[tid] += 1
                return
            while self._writer_thread is not None or self._waiting_writers > 0:
                self._cond.wait()
            self._reader_counts[tid] = 1

    def release_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            cnt = self._reader_counts.get(tid, 0)
            if cnt <= 1:
                self._reader_counts.pop(tid, None)
            else:
                self._reader_counts[tid] = cnt - 1
            if not self._reader_counts:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_thread == tid:
                self._writer_depth += 1
                return
            self._waiting_writers += 1
            try:
                while self._writer_thread is not None or any(t != tid for t in self._reader_counts):
                    self._cond.wait()
                self._writer_thread = tid
                self._writer_depth = 1
            finally:
                self._waiting_writers -= 1

    def release_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_thread != tid:
                return
            self._writer_depth -= 1
            if self._writer_depth <= 0:
                self._writer_thread = None
                self._writer_depth = 0
                self._cond.notify_all()

    @contextlib.contextmanager
    def read_lock(self):
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextlib.contextmanager
    def write_lock(self):
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()


class JobRunner:
    """Manages FIFO job execution inside isolated subprocess workers."""

    def __init__(self, event_bus: Optional[EventBus] = None) -> None:
        self.bus = event_bus or EventBus()
        self._data_dir_lock = _ReadWriteLock()
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: Deque[Tuple[str, int]] = deque()
        self._queued_ids: Set[str] = set()
        self._active_job_id: Optional[str] = None
        self._active_proc: Optional[subprocess.Popen] = None
        self._cancelled_ids: Set[str] = set()
        self._progress: Dict[str, Dict[str, Any]] = {}
        self._logs: OrderedDict[str, Deque[Dict[str, Any]]] = OrderedDict()
        self._log_paths: Dict[str, Path] = {}
        self._meta_cache: Dict[str, Dict[str, Any]] = {}
        self._log_file_lock = threading.Lock()
        self._log_handles: OrderedDict[str, Tuple[Path, Any]] = OrderedDict()
        self._model_downloads: Dict[str, Dict[str, Any]] = {}
        self._resuming_ids: Set[str] = set()
        self._deleting_jobs: Set[str] = set()
        self._rerender_lock = threading.Lock()
        self._rerendering_clips: Set[str] = set()
        self._rerendering_jobs: Dict[str, str] = {}
        self._rerender_cancel_events: Dict[str, threading.Event] = {}
        self._active_rerender_clip_id: Optional[str] = None
        self._active_rerender_proc: Optional[subprocess.Popen] = None
        self._active_rerender_thread: Optional[threading.Thread] = None
        self._rerender_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="AutoClipRerender",
        )
        self._stop_requested = False
        self._worker_thread: Optional[threading.Thread] = None
        self._win32_job_handle: Optional[int] = _create_kill_on_close_job_object()

    def start(self) -> None:
        """Reconcile any leftover jobs from a previous session and start dispatcher."""
        init_db()
        get_paths().ensure_dirs()
        self.reconcile_interrupted_jobs()
        with self._lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._stop_requested = False
                self._worker_thread = threading.Thread(
                    target=self._dispatch_loop,
                    name="AutoClipJobDispatcher",
                    daemon=True,
                )
                self._worker_thread.start()

    def shutdown(self) -> None:
        """Stop dispatcher and terminate active worker process cleanly."""
        with self._lock:
            self._stop_requested = True
            proc = self._active_proc
            active_id = self._active_job_id
            if active_id:
                self._cancelled_ids.add(active_id)
            worker_thread = self._worker_thread
            job_handle = self._win32_job_handle
            self._win32_job_handle = None
            self._cv.notify_all()
        with self._rerender_lock:
            rerender_proc = self._active_rerender_proc
            rerender_thread = self._active_rerender_thread
            cancel_events = list(self._rerender_cancel_events.values())
        for ev in cancel_events:
            ev.set()
        try:
            if proc is not None:
                _kill_process_tree(proc)
            if rerender_proc is not None:
                _kill_process_tree(rerender_proc)
            if (
                worker_thread is not None
                and worker_thread.is_alive()
                and threading.current_thread() is not worker_thread
            ):
                worker_thread.join(timeout=2.0)
            try:
                self._rerender_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            if (
                rerender_thread is not None
                and rerender_thread.is_alive()
                and threading.current_thread() is not rerender_thread
            ):
                rerender_thread.join(timeout=2.0)
        finally:
            _close_win32_job_object(job_handle)
            self._close_all_log_handles()

    def __del__(self) -> None:
        try:
            self._close_all_log_handles()
        except Exception:
            pass

    def has_active_rerenders(self) -> bool:
        """Return whether any single-clip re-render is currently queued or running."""
        with self._rerender_lock:
            return bool(self._rerendering_clips)

    def is_clip_rerendering(self, clip_id: str) -> bool:
        """Return whether ``clip_id`` currently has a single-clip re-render in progress."""
        with self._rerender_lock:
            return clip_id in self._rerendering_clips

    def cancel_rerender(self, clip_id: str) -> bool:
        """Cancel an active or queued single-clip re-render and terminate its FFmpeg subprocess."""
        proc_to_kill: Optional[subprocess.Popen] = None
        was_queued_not_active = False
        job_id = ""
        with self._rerender_lock:
            if clip_id not in self._rerendering_clips:
                return False
            cancel_ev = self._rerender_cancel_events.get(clip_id)
            job_id = self._rerendering_jobs.get(clip_id, "")
            if cancel_ev is not None:
                cancel_ev.set()
            if self._active_rerender_clip_id == clip_id:
                proc_to_kill = self._active_rerender_proc
            else:
                was_queued_not_active = True
                self._rerendering_clips.discard(clip_id)
                self._rerendering_jobs.pop(clip_id, None)
                self._rerender_cancel_events.pop(clip_id, None)

        if proc_to_kill is not None:
            _kill_process_tree(proc_to_kill)
        if was_queued_not_active:
            self.bus.publish(
                "clip_rerender_cancelled",
                {"id": clip_id, "job_id": job_id, "cancelled": True},
            )
        return True

    def rerender_clip(
        self,
        clip_id: str,
        override_dict: Dict[str, Any],
        serialize_fn: Callable[[Clip, Optional[Job]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Validate override, persist it on ``Clip``, and schedule async single-clip re-render."""
        with self._data_dir_lock.read_lock():
            return self._rerender_clip_locked(clip_id, override_dict, serialize_fn)

    def _rerender_clip_locked(
        self,
        clip_id: str,
        override_dict: Dict[str, Any],
        serialize_fn: Callable[[Clip, Optional[Job]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        init_db()
        override = ClipRenderOverride.model_validate(override_dict or {})

        with get_session() as session:
            with self._lock, self._rerender_lock:
                clip = session.get(Clip, clip_id)
                if not clip:
                    raise KeyError(f"Clipe '{clip_id}' não encontrado.")
                if (
                    self._active_job_id == clip.job_id
                    or clip.job_id in self._queued_ids
                    or clip.job_id in self._resuming_ids
                ):
                    raise RuntimeError("Aguarde o job ativo ou na fila terminar antes de re-renderizar este clipe.")
                if clip.job_id in self._deleting_jobs:
                    raise RuntimeError("Este job está sendo excluído no momento.")
                if clip_id in self._rerendering_clips:
                    raise RuntimeError(f"Clipe '{clip_id}' já está sendo re-renderizado.")
                job = session.get(Job, clip.job_id)
                if not has_clip_source_media(clip, job):
                    raise FileNotFoundError(
                        "Arquivo de vídeo original/segmento bruto não está mais disponível no disco para re-renderizar."
                    )
                cancel_event = threading.Event()
                self._rerendering_clips.add(clip_id)
                self._rerendering_jobs[clip_id] = clip.job_id
                self._rerender_cancel_events[clip_id] = cancel_event

            try:
                clip.set_render_override(override)
                session.add(clip)
                session.commit()
                session.refresh(clip)
                job_id = clip.job_id
            except Exception:
                with self._rerender_lock:
                    if self._rerender_cancel_events.get(clip_id) is cancel_event:
                        self._rerendering_clips.discard(clip_id)
                        self._rerendering_jobs.pop(clip_id, None)
                        self._rerender_cancel_events.pop(clip_id, None)
                raise

        with self._rerender_lock:
            if (
                cancel_event.is_set()
                or self._stop_requested
                or clip_id not in self._rerendering_clips
                or self._rerender_cancel_events.get(clip_id) is not cancel_event
            ):
                if self._rerender_cancel_events.get(clip_id) is cancel_event:
                    self._rerendering_clips.discard(clip_id)
                    self._rerendering_jobs.pop(clip_id, None)
                    self._rerender_cancel_events.pop(clip_id, None)
                return {
                    "ok": True,
                    "id": clip_id,
                    "job_id": job_id,
                    "status": "cancelled",
                    "cancelled": True,
                }

        self.bus.publish("clip_rerendering", {"id": clip_id, "job_id": job_id})

        cancelled_after_publish = False
        submit_error: Optional[BaseException] = None
        with self._rerender_lock:
            if (
                cancel_event.is_set()
                or self._stop_requested
                or clip_id not in self._rerendering_clips
                or self._rerender_cancel_events.get(clip_id) is not cancel_event
            ):
                if self._rerender_cancel_events.get(clip_id) is cancel_event:
                    self._rerendering_clips.discard(clip_id)
                    self._rerendering_jobs.pop(clip_id, None)
                    self._rerender_cancel_events.pop(clip_id, None)
                cancelled_after_publish = True
            else:
                try:
                    self._rerender_executor.submit(
                        self._run_rerender_worker,
                        clip_id,
                        override,
                        serialize_fn,
                        cancel_event,
                    )
                except Exception as exc:
                    if self._rerender_cancel_events.get(clip_id) is cancel_event:
                        self._rerendering_clips.discard(clip_id)
                        self._rerendering_jobs.pop(clip_id, None)
                        self._rerender_cancel_events.pop(clip_id, None)
                    submit_error = exc

        if cancelled_after_publish:
            self.bus.publish(
                "clip_rerender_cancelled",
                {"id": clip_id, "job_id": job_id, "cancelled": True},
            )
            return {
                "ok": True,
                "id": clip_id,
                "job_id": job_id,
                "status": "cancelled",
                "cancelled": True,
            }

        if submit_error is not None:
            self.bus.publish(
                "clip_rerender_failed",
                {
                    "id": clip_id,
                    "job_id": job_id,
                    "error": mask_secrets(str(submit_error)),
                },
            )
            raise submit_error

        return {"ok": True, "id": clip_id, "job_id": job_id, "status": "rerendering"}

    def _run_rerender_worker(
        self,
        clip_id: str,
        override: ClipRenderOverride,
        serialize_fn: Callable[[Clip, Optional[Job]], Dict[str, Any]],
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        job_id = ""
        eff_cancel_event = cancel_event or threading.Event()
        published_terminal = False
        with self._rerender_lock:
            if (
                eff_cancel_event.is_set()
                or self._stop_requested
                or self._rerender_cancel_events.get(clip_id) not in (None, eff_cancel_event)
            ):
                return
            job_id = self._rerendering_jobs.get(clip_id, "")
            self._active_rerender_thread = threading.current_thread()
            self._active_rerender_clip_id = clip_id
        try:
            if eff_cancel_event.is_set() or self._stop_requested:
                return
            with get_readonly_session() as session:
                clip = session.get(Clip, clip_id)
                if not clip:
                    return
                job_id = clip.job_id
                job = session.get(Job, job_id)
                resolved = resolve_clip_source_media(clip, job)
                if resolved is None:
                    raise FileNotFoundError("Segmento de vídeo bruto não encontrado.")
                src_path, raw_offset = resolved

                rel_start = max(0.0, float(clip.start_time) - raw_offset)
                rel_end = max(rel_start + 0.5, float(clip.end_time) - raw_offset)
                rel_co_start: Optional[float] = None
                rel_co_end: Optional[float] = None
                if (
                    clip.cold_open_start is not None
                    and clip.cold_open_end is not None
                    and clip.cold_open_start < clip.cold_open_end
                ):
                    s_co = float(clip.cold_open_start) - raw_offset
                    e_co = float(clip.cold_open_end) - raw_offset
                    if s_co >= 0.0 and e_co > s_co:
                        rel_co_start = s_co
                        rel_co_end = e_co

                cand = ClipCandidate(
                    clip_id=clip.id,
                    start_time=rel_start,
                    end_time=rel_end,
                    cold_open_start=rel_co_start,
                    cold_open_end=rel_co_end,
                    virality_score=clip.virality_score,
                    hook_strength=clip.hook_strength,
                    suggested_title_overlay=clip.title_overlay or "",
                    caption_text=clip.caption_text or "",
                    hashtags=clip.get_hashtags(),
                    reasoning="",
                )

                job_dir = get_paths().jobs_dir / job_id
                trans_file = (
                    Path(job.transcription_path)
                    if job and job.transcription_path
                    else (job_dir / "transcription_words.json")
                )
                norm_sig = job_dir / "signals_normalized.json"
                sig_file = (
                    Path(job.signals_path)
                    if job and job.signals_path
                    else (norm_sig if norm_sig.is_file() else (job_dir / "signals.json"))
                )
                preset_id = (job.creator_preset_id if job else None) or "default"
                out_path = (
                    Path(clip.rendered_path)
                    if clip.rendered_path
                    else (get_paths().output_dir / f"{clip.id}.mp4")
                )
                temp_dir = job_dir / "temp"
                clip_start = float(clip.start_time)
                clip_end = float(clip.end_time)
                clip_co_end = (
                    float(clip.cold_open_end)
                    if clip.cold_open_end is not None
                    else None
                )

            words: List[TranscriptionWord] = []
            word_upper = (max(clip_end, clip_co_end) if clip_co_end is not None else clip_end) + 2.0
            if trans_file.is_file():
                try:
                    td = TranscriptionData.model_validate_json(trans_file.read_text(encoding="utf-8"))
                    for w in td.words:
                        if w.end >= raw_offset and w.start <= word_upper:
                            ws = max(0.0, w.start - raw_offset)
                            we = max(ws, w.end - raw_offset)
                            words.append(
                                TranscriptionWord(
                                    word=w.word,
                                    start=ws,
                                    end=we,
                                    probability=w.probability,
                                )
                            )
                except Exception:
                    words = []

            clip_vad: Optional[List[Tuple[float, float]]] = None
            if sig_file.is_file():
                try:
                    sig_raw = json.loads(sig_file.read_text(encoding="utf-8"))
                    step_dt = 1.0 / max(0.1, float(sig_raw.get("sampling_rate_hz", 1.0)))
                    intervals: List[Tuple[float, float]] = []
                    cur_s: Optional[float] = None
                    cur_e = 0.0
                    for pt in sig_raw.get("signals", []):
                        ts = float(pt.get("timestamp", 0.0))
                        if float(pt.get("vad_probability", 0.0)) >= 0.45:
                            if cur_s is None:
                                cur_s = ts
                            cur_e = ts + step_dt
                        elif cur_s is not None:
                            intervals.append((cur_s, cur_e))
                            cur_s = None
                    if cur_s is not None:
                        intervals.append((cur_s, cur_e))
                    clip_vad = [
                        (
                            round(max(0.0, s - clip_start), 3),
                            round(min(cand.duration, e - clip_start), 3),
                        )
                        for s, e in intervals
                        if e >= clip_start and s <= clip_end
                    ] or None
                except Exception:
                    clip_vad = None

            preset = load_preset(preset_id)

            with self._lock:
                if self._stop_requested or eff_cancel_event.is_set():
                    return

            def _on_rerender_proc(proc: Optional[subprocess.Popen]) -> None:
                with self._lock, self._rerender_lock:
                    self._active_rerender_proc = proc
                    stop_now = self._stop_requested or eff_cancel_event.is_set()
                    jh = self._win32_job_handle
                if proc is not None:
                    if stop_now:
                        _kill_process_tree(proc)
                    else:
                        _assign_proc_to_job_object(jh, proc)

            settings = load_settings()
            threads = int(settings.render_threads or max(1, (os.cpu_count() or 2) // 2))
            engine = VideoRenderEngine(
                threads=threads,
                ffmpeg_path=settings.ffmpeg_path.strip() or None,
                encoder=settings.render_encoder or "auto",
                enable_face_tracking=bool(settings.enable_face_tracking),
            )
            if hasattr(engine, "on_proc_created"):
                engine.on_proc_created = _on_rerender_proc
            engine.cancel_event = eff_cancel_event  # type: ignore[attr-defined]
            render_kwargs: Dict[str, Any] = {
                "source_video_path": src_path,
                "clip": cand,
                "words": words,
                "preset": preset,
                "output_path": out_path,
                "temp_dir": temp_dir,
                "render_override": override,
                "vad_intervals": clip_vad,
                "cleanup_temp": True,
            }
            try:
                if "cancel_event" in inspect.signature(engine.render_clip).parameters:
                    render_kwargs["cancel_event"] = eff_cancel_event
            except (TypeError, ValueError):
                pass
            res = engine.render_clip(**render_kwargs)

            if eff_cancel_event.is_set() or self._stop_requested:
                return

            invalidate_clip_poster(clip_id)

            with get_session() as session:
                clip_db = session.get(Clip, clip_id)
                if clip_db:
                    clip_db.rendered_path = str(res.output_path)
                    clip_db.file_size_bytes = res.file_size_bytes
                    clip_db.render_meta_json = json.dumps(res.metrics) if res.metrics else None
                    session.add(clip_db)
                    session.commit()
                    session.refresh(clip_db)
                    job_db = session.get(Job, clip_db.job_id)
                    payload = serialize_fn(clip_db, job_db)
                else:
                    payload = {"id": clip_id}

            with self._rerender_lock:
                if self._rerender_cancel_events.get(clip_id) in (None, eff_cancel_event):
                    self._rerendering_clips.discard(clip_id)
                    self._rerendering_jobs.pop(clip_id, None)
                    self._rerender_cancel_events.pop(clip_id, None)
                if self._active_rerender_clip_id == clip_id:
                    self._active_rerender_proc = None
                    self._active_rerender_clip_id = None
            self.bus.publish("clip_updated", payload)
            published_terminal = True
        except Exception as exc:
            with self._rerender_lock:
                if self._rerender_cancel_events.get(clip_id) in (None, eff_cancel_event):
                    self._rerendering_clips.discard(clip_id)
                    self._rerendering_jobs.pop(clip_id, None)
                    self._rerender_cancel_events.pop(clip_id, None)
                if self._active_rerender_clip_id == clip_id:
                    self._active_rerender_proc = None
                    self._active_rerender_clip_id = None
            if not eff_cancel_event.is_set() and not self._stop_requested:
                self.bus.publish(
                    "clip_rerender_failed",
                    {
                        "id": clip_id,
                        "job_id": job_id,
                        "error": mask_secrets(str(exc)),
                    },
                )
                published_terminal = True
        finally:
            with self._rerender_lock:
                if self._rerender_cancel_events.get(clip_id) in (None, eff_cancel_event):
                    self._rerendering_clips.discard(clip_id)
                    self._rerendering_jobs.pop(clip_id, None)
                    self._rerender_cancel_events.pop(clip_id, None)
                if self._active_rerender_clip_id == clip_id:
                    self._active_rerender_proc = None
                    self._active_rerender_clip_id = None
                if self._active_rerender_thread is threading.current_thread():
                    self._active_rerender_thread = None
            if not published_terminal and eff_cancel_event.is_set() and not self._stop_requested:
                self.bus.publish(
                    "clip_rerender_cancelled",
                    {"id": clip_id, "job_id": job_id, "cancelled": True},
                )

    def has_active_job(self) -> bool:
        with self._lock:
            return self._active_job_id is not None

    def has_pending_or_active_jobs(self) -> bool:
        with self._lock:
            return (
                self._active_job_id is not None
                or len(self._queue) > 0
                or bool(self._resuming_ids)
                or bool(self._deleting_jobs)
            )

    def on_data_dir_changed(self) -> None:
        """Clear path/job caches bound to previous data_dir and reconcile the new database."""
        self._close_all_log_handles()
        with self._lock:
            self._queue.clear()
            self._queued_ids.clear()
            self._log_paths.clear()
            self._meta_cache.clear()
            self._logs.clear()
            self._progress.clear()
            self._cancelled_ids.clear()
        clear_frame_cache()
        self.reconcile_interrupted_jobs()
        with self._lock:
            self._cv.notify_all()

    def _job_log_path(self, job_id: str) -> Path:
        with self._lock:
            cached = self._log_paths.get(job_id)
            if cached is not None:
                return cached
        job_dir = get_paths().jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "gui.log"
        with self._lock:
            self._log_paths[job_id] = log_path
        return log_path

    def _meta_path(self, job_id: str) -> Path:
        job_dir = get_paths().jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir / "gui_meta.json"

    def _read_job_meta(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            cached = self._meta_cache.get(job_id)
            if cached is not None:
                return dict(cached)
        meta = get_paths().jobs_dir / job_id / "gui_meta.json"
        data: Dict[str, Any] = {}
        if meta.is_file():
            try:
                loaded = json.loads(meta.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass
        with self._lock:
            self._meta_cache[job_id] = dict(data)
        return dict(data)

    def _read_max_clips(self, job_id: str, fallback: int = 3) -> int:
        data = self._read_job_meta(job_id)
        if data:
            try:
                return max(1, min(10, int(data.get("max_clips", fallback))))
            except Exception:
                pass
        return fallback

    def _write_job_meta(self, job_id: str, meta_updates: Dict[str, Any]) -> None:
        with self._lock:
            meta = self._meta_path(job_id)
            existing: Dict[str, Any] = {}
            if meta.is_file():
                try:
                    loaded = json.loads(meta.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}
            existing.update(meta_updates)
            atomic_write_json(meta, existing)
            self._meta_cache[job_id] = dict(existing)

    def _trim_log_file_if_needed(self, log_path: Path, current_size: int) -> None:
        if current_size <= MAX_LOG_FILE_BYTES:
            return
        keep = min(LOG_FILE_TRIM_KEEP_BYTES, max(1, MAX_LOG_FILE_BYTES // 2))
        tmp_path = log_path.with_name(f".{log_path.name}.tmp")
        try:
            with open(log_path, "rb") as rf:
                rf.seek(max(0, current_size - keep), os.SEEK_SET)
                tail = rf.read()
            nl = tail.find(b"\n")
            if nl >= 0:
                tail = tail[nl + 1:]
            else:
                tail = tail.decode("utf-8", errors="replace").encode("utf-8")
            tmp_path.write_bytes(tail)
            atomic_replace_with_retry(tmp_path, log_path)
        except OSError:
            pass
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _read_disk_logs(self, job_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        log_path = get_paths().jobs_dir / job_id / "gui.log"
        if not log_path.is_file():
            return []
        entries: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(limit)))
        try:
            with self._log_file_lock:
                if not log_path.is_file():
                    return []
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            parsed = json.loads(line)
                            if isinstance(parsed, dict):
                                entries.append(parsed)
                            else:
                                entries.append({"ts": "", "level": "info", "message": line})
                        except json.JSONDecodeError:
                            entries.append({"ts": "", "level": "info", "message": line})
        except (OSError, UnicodeDecodeError):
            return []
        return list(entries)

    def _close_log_handle_locked(self, job_id: str) -> None:
        """Close and evict a cached log file handle (caller holds ``self._log_file_lock``)."""
        entry = self._log_handles.pop(job_id, None)
        if entry is None:
            return
        _, fh = entry
        try:
            fh.close()
        except OSError:
            pass

    def _close_all_log_handles(self) -> None:
        """Close all open cached ``gui.log`` handles cleanly."""
        with self._log_file_lock:
            for _, fh in list(self._log_handles.values()):
                try:
                    fh.close()
                except OSError:
                    pass
            self._log_handles.clear()

    def _get_or_open_log_handle_locked(self, job_id: str, log_path: Path) -> Any:
        """Return an open append handle for ``log_path`` (caller holds ``self._log_file_lock``)."""
        existing = self._log_handles.get(job_id)
        if existing is not None:
            cached_path, fh = existing
            if cached_path == log_path and not fh.closed and log_path.exists():
                self._log_handles.move_to_end(job_id)
                return fh
            self._close_log_handle_locked(job_id)

        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(log_path, "a", encoding="utf-8", buffering=1)
        self._log_handles[job_id] = (log_path, fh)
        self._log_handles.move_to_end(job_id)
        while len(self._log_handles) > MAX_OPEN_LOG_HANDLES:
            _, (_, old_fh) = self._log_handles.popitem(last=False)
            try:
                old_fh.close()
            except OSError:
                pass
        return fh

    def _append_log(self, job_id: str, level: str, message: str, ts: Optional[str] = None) -> None:
        timestamp = ts or datetime.now(timezone.utc).isoformat()
        clean_msg = mask_secrets(message)
        entry = {"ts": timestamp, "level": level, "message": clean_msg}
        with self._lock:
            needs_seed = job_id not in self._logs
        disk_seed = self._read_disk_logs(job_id, limit=MAX_MEMORY_LOGS) if needs_seed else []
        with self._lock:
            buf = self._logs.get(job_id)
            if buf is None:
                buf = deque(disk_seed, maxlen=MAX_MEMORY_LOGS)
                self._logs[job_id] = buf
            else:
                self._logs.move_to_end(job_id)
            buf.append(entry)
            while len(self._logs) > MAX_LOG_CACHE_JOBS:
                self._logs.popitem(last=False)
        try:
            log_path = self._job_log_path(job_id)
            line_text = json.dumps(entry, ensure_ascii=False) + "\n"
            with self._log_file_lock:
                fh = self._get_or_open_log_handle_locked(job_id, log_path)
                fh.write(line_text)
                fh.flush()
                size_now = fh.tell()
                if size_now > MAX_LOG_FILE_BYTES:
                    self._close_log_handle_locked(job_id)
                    self._trim_log_file_if_needed(log_path, size_now)
        except OSError:
            with self._log_file_lock:
                self._close_log_handle_locked(job_id)
        self.bus.publish("job_log", {"job_id": job_id, **entry})

    def get_logs(self, job_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        """Return recent structured logs for a job (memory first, disk fallback)."""
        with self._lock:
            if job_id in self._logs and self._logs[job_id]:
                self._logs.move_to_end(job_id)
                return list(self._logs[job_id])[-limit:]

        return self._read_disk_logs(job_id, limit=limit)

    def get_live_progress(self, job_id: str, status: str) -> Dict[str, Any]:
        """Return current stage progress percentage and message for a job."""
        with self._lock:
            if job_id in self._progress:
                return dict(self._progress[job_id])
        return {
            "stage": status,
            "stage_progress": 1.0 if status == JobStatus.COMPLETED.value else 0.0,
            "overall_progress": STAGE_PROGRESS_DEFAULTS.get(status, 0.0),
            "message": "",
        }

    def reconcile_interrupted_jobs(self) -> None:
        """Mark any abandoned active jobs as FAILED and re-enqueue QUEUED jobs."""
        paths = get_paths()
        with get_session() as session:
            jobs = session.exec(select(Job).order_by(Job.created_at.asc())).all()
            for job in jobs:
                if job.status in ACTIVE_JOB_STATUSES:
                    job.status = JobStatus.FAILED
                    job.error_message = (
                        "Execução interrompida antes de concluir. "
                        "Use 'Retomar' para continuar da última etapa salva."
                    )
                    job.updated_at = datetime.now(timezone.utc)
                    session.add(job)
                elif job.status == JobStatus.QUEUED:
                    max_clips = self._read_max_clips(job.id, load_settings().default_max_clips)
                    with self._lock:
                        if job.id not in self._queued_ids:
                            self._queue.append((job.id, max_clips))
                            self._queued_ids.add(job.id)
            session.commit()

    def enqueue_job(
        self,
        source_url: str,
        preset_id: str = "default",
        max_clips: int = 3,
        whisper_language: Optional[str] = None,
    ) -> Job:
        """Create a Job DB record and push it onto the FIFO worker queue."""
        with self._data_dir_lock.read_lock():
            return self._enqueue_job_locked(
                source_url=source_url,
                preset_id=preset_id,
                max_clips=max_clips,
                whisper_language=whisper_language,
            )

    def _enqueue_job_locked(
        self,
        source_url: str,
        preset_id: str = "default",
        max_clips: int = 3,
        whisper_language: Optional[str] = None,
    ) -> Job:
        init_db()
        paths = get_paths()
        paths.ensure_dirs()

        import uuid

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        platform = _infer_platform(source_url)
        clean_clips = max(1, min(10, int(max_clips)))

        with get_session() as session:
            job = Job(
                id=job_id,
                source_url=source_url.strip(),
                platform=platform,
                creator_preset_id=preset_id or "default",
                status=JobStatus.QUEUED,
            )
            session.add(job)
            session.commit()
            session.refresh(job)

            fsm = JobStateMachine(job, session, base_jobs_dir=paths.jobs_dir)
            fsm.save_checkpoint(
                {
                    "source_url": job.source_url,
                    "preset": job.creator_preset_id,
                    "max_clips": clean_clips,
                }
            )
            self._write_job_meta(
                job_id,
                {
                    "max_clips": clean_clips,
                    "whisper_language": whisper_language or load_settings().whisper_language,
                },
            )
            with self._lock:
                self._progress[job_id] = {
                    "stage": JobStatus.QUEUED.value,
                    "stage_progress": 0.0,
                    "overall_progress": 0.0,
                    "message": "Na fila de processamento...",
                }
            job_data = self._serialize_job_summary(job, clips_count=0)
            session.expunge(job)

        self._append_log(job_id, "info", f"Job na fila ({platform.value}, preset '{preset_id}', até {clean_clips} clipes).")
        with self._lock:
            self._queue.append((job_id, clean_clips))
            self._queued_ids.add(job_id)
            self._cv.notify_all()

        self.bus.publish("job_created", job_data)
        self.bus.publish("job_updated", job_data)
        return job

    def resume_job(self, job_id: str, from_stage: Optional[str] = None) -> Job:
        """Re-enqueue a failed or interrupted job starting at its verified checkpoint or a chosen stage."""
        with self._data_dir_lock.read_lock():
            return self._resume_job_locked(job_id, from_stage=from_stage)

    def _resume_job_locked(self, job_id: str, from_stage: Optional[str] = None) -> Job:
        paths = get_paths()
        requested_stage: Optional[JobStatus] = None
        clean_stage = str(from_stage or "").strip()
        if clean_stage:
            try:
                requested_stage = JobStatus(clean_stage)
            except ValueError as exc:
                raise ValueError(f"Estágio de retomada inválido: '{clean_stage}'.") from exc
            if requested_stage not in _RESUME_STAGE_ORDER:
                raise ValueError(f"Estágio de retomada inválido: '{clean_stage}'.")

        with self._lock, self._rerender_lock:
            if (
                self._active_job_id == job_id
                or job_id in self._queued_ids
                or job_id in self._resuming_ids
            ):
                raise RuntimeError("Este job já está em execução ou na fila.")
            if job_id in self._deleting_jobs:
                raise RuntimeError("Este job está sendo excluído no momento.")
            if job_id in self._rerendering_jobs.values():
                raise RuntimeError("Aguarde a re-renderização de clipe deste job concluir antes de retomá-lo.")
            self._resuming_ids.add(job_id)
            self._cancelled_ids.discard(job_id)

        try:
            with get_session() as session:
                job = session.get(Job, job_id)
                if not job:
                    raise KeyError(f"Job '{job_id}' não encontrado.")
                if job.status == JobStatus.COMPLETED:
                    raise RuntimeError("Não é possível retomar um job já concluído.")

                if job.retry_count >= job.max_retries:
                    job.max_retries = job.retry_count + 1
                    session.add(job)
                    session.commit()

                job_dir = paths.jobs_dir / job_id
                if requested_stage is not None:
                    idx = _RESUME_STAGE_ORDER.index(requested_stage)
                    existing_clips = (
                        session.exec(select(Clip).where(Clip.job_id == job_id)).all()
                        if idx <= 5
                        else []
                    )
                    if idx <= 5:
                        rendered_candidates: List[Path] = []
                        for clip in existing_clips:
                            if clip.rendered_path:
                                rendered_candidates.append(Path(clip.rendered_path))
                        escaped_job = glob.escape(job_id)
                        if paths.output_dir.is_dir():
                            for scan_dir in (
                                paths.output_dir,
                                paths.output_dir / "approved",
                                paths.output_dir / "rejected",
                            ):
                                if scan_dir.is_dir():
                                    rendered_candidates.extend(scan_dir.glob(f"{escaped_job}_*.mp4"))
                        seen_render_paths: Set[str] = set()
                        for rp in rendered_candidates:
                            rp_key = str(rp)
                            if rp_key in seen_render_paths:
                                continue
                            seen_render_paths.add(rp_key)
                            if rp.is_file():
                                try:
                                    rp.unlink(missing_ok=True)
                                except OSError as exc:
                                    if rp.exists():
                                        raise RuntimeError(
                                            "Não foi possível remover um clipe renderizado em uso por outro programa. "
                                            "Feche o player e tente novamente."
                                        ) from exc

                    def _safe_unlink(p: Path) -> None:
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass

                    cleared_item_types: Set[str] = set()
                    if idx <= 0:
                        for ext in ("m4a", "wav", "mp3", "aac", "opus"):
                            _safe_unlink(job_dir / f"audio.{ext}")
                        job.audio_path = None
                        cleared_item_types.add("temp_audio")
                    if idx <= 1:
                        _safe_unlink(job_dir / "signals_normalized.json")
                        _safe_unlink(job_dir / "signals.json")
                        job.signals_path = None
                        cleared_item_types.add("signals_json")
                    if idx <= 2:
                        _safe_unlink(job_dir / "transcription_words.json")
                        job.transcription_path = None
                        cleared_item_types.add("transcription_json")
                    if idx <= 3:
                        _safe_unlink(job_dir / "llm_candidates.json")
                        cleared_item_types.add("llm_json")
                    if idx <= 4:
                        shutil.rmtree(job_dir / "segments", ignore_errors=True)
                        cleared_item_types.update({"raw_segment", "temp_work"})
                    if idx <= 5:
                        shutil.rmtree(job_dir / "rendered", ignore_errors=True)
                        if paths.output_dir.is_dir():
                            shutil.rmtree(paths.output_dir / job_id, ignore_errors=True)
                        cleared_item_types.add("final_render")
                        for clip in existing_clips:
                            invalidate_clip_poster(clip.id)
                            session.delete(clip)
                    if cleared_item_types:
                        stale_items = session.exec(
                            select(StorageItem).where(
                                StorageItem.job_id == job_id,
                                StorageItem.item_type.in_(cleared_item_types),
                            )
                        ).all()
                        for si in stale_items:
                            session.delete(si)
                    if idx <= 5 or cleared_item_types:
                        session.commit()
                    target = requested_stage
                else:
                    target = determine_resume_state(
                        job_id,
                        base_jobs_dir=paths.jobs_dir,
                        output_shorts_dir=paths.output_dir,
                    )

                effective_stage = JobStatus.RENDERING if target == JobStatus.COMPLETED else target
                fsm = JobStateMachine(job, session, base_jobs_dir=paths.jobs_dir)
                self._write_job_meta(job_id, {"pending_resume_stage": effective_stage.value})
                if job.status != JobStatus.QUEUED:
                    fsm.transition_to(JobStatus.QUEUED, is_resume=True)
                session.refresh(job)
                clips_count = self._count_job_clips(session, job_id)
                max_clips = self._read_max_clips(job_id, load_settings().default_max_clips)
                with self._lock:
                    self._progress[job_id] = {
                        "stage": job.status.value,
                        "stage_progress": 0.0,
                        "overall_progress": STAGE_PROGRESS_DEFAULTS.get(job.status.value, 0.0),
                        "message": f"Retomando a partir de '{target.value}'...",
                    }
                summary = self._serialize_job_summary(job, clips_count=clips_count)
                session.expunge(job)

            def _abort_cancelled_resume() -> Job:
                with get_session() as cancel_session:
                    c_job = cancel_session.get(Job, job_id)
                    if c_job and c_job.status != JobStatus.COMPLETED:
                        c_job.status = JobStatus.FAILED
                        c_job.error_message = "Cancelado pelo usuário durante retomada."
                        c_job.updated_at = datetime.now(timezone.utc)
                        cancel_session.add(c_job)
                        cancel_session.commit()
                        cancel_session.refresh(c_job)
                    if c_job:
                        clips_cnt = self._count_job_clips(cancel_session, job_id)
                        with self._lock:
                            self._progress[job_id] = {
                                "stage": JobStatus.FAILED.value,
                                "stage_progress": 0.0,
                                "overall_progress": 0.0,
                                "message": c_job.error_message or "Cancelado pelo usuário.",
                            }
                        c_summary = self._serialize_job_summary(c_job, clips_count=clips_cnt)
                        cancel_session.expunge(c_job)
                        self._append_log(job_id, "warning", "Retomada cancelada pelo usuário.")
                        self.bus.publish("job_updated", c_summary)
                        return c_job
                return job

            with self._lock:
                if job_id in self._cancelled_ids:
                    self._cancelled_ids.discard(job_id)
                    cancelled_during_resume = True
                elif self._active_job_id == job_id or job_id in self._queued_ids:
                    raise RuntimeError("Este job já está em execução ou na fila.")
                else:
                    cancelled_during_resume = False

            if cancelled_during_resume:
                return _abort_cancelled_resume()

            self._append_log(job_id, "info", f"Retomando job a partir de '{target.value}'.")
            cancelled_after_log = False
            with self._lock:
                if job_id in self._cancelled_ids:
                    self._cancelled_ids.discard(job_id)
                    cancelled_after_log = True
                elif self._active_job_id == job_id or job_id in self._queued_ids:
                    raise RuntimeError("Este job já está em execução ou na fila.")
                else:
                    self._queue.append((job_id, max_clips))
                    self._queued_ids.add(job_id)
                    self._resuming_ids.discard(job_id)
                    self._cv.notify_all()
            if cancelled_after_log:
                return _abort_cancelled_resume()
            self.bus.publish("job_updated", summary)
            return job
        finally:
            with self._lock:
                self._resuming_ids.discard(job_id)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or currently executing job."""
        with self._data_dir_lock.read_lock():
            return self._cancel_job_locked(job_id)

    def _cancel_job_locked(self, job_id: str) -> bool:
        proc_to_kill: Optional[subprocess.Popen] = None
        removed_from_queue = False

        with self._lock:
            if job_id in self._queued_ids:
                self._queue = deque((jid, mc) for jid, mc in self._queue if jid != job_id)
                self._queued_ids.discard(job_id)
                removed_from_queue = True
            elif self._active_job_id == job_id:
                proc_to_kill = self._active_proc
                poll_fn = getattr(proc_to_kill, "poll", None)
                if proc_to_kill is None or (not callable(poll_fn)) or poll_fn() is None:
                    self._cancelled_ids.add(job_id)
                if proc_to_kill is None:
                    return True
            elif job_id in self._resuming_ids:
                self._cancelled_ids.add(job_id)
                return True

        if proc_to_kill is not None:
            self._append_log(job_id, "warning", "Cancelando execução a pedido do usuário...")
            _kill_process_tree(proc_to_kill)
            return True

        if removed_from_queue:
            with get_session() as session:
                job = session.get(Job, job_id)
                if job and job.status != JobStatus.COMPLETED:
                    job.status = JobStatus.FAILED
                    job.error_message = "Cancelado pelo usuário na fila."
                    job.updated_at = datetime.now(timezone.utc)
                    session.add(job)
                    session.commit()
                    session.refresh(job)
                    clips_count = self._count_job_clips(session, job_id)
                    with self._lock:
                        self._progress[job_id] = {
                            "stage": JobStatus.FAILED.value,
                            "stage_progress": 0.0,
                            "overall_progress": 0.0,
                            "message": job.error_message,
                        }
                    summary = self._serialize_job_summary(job, clips_count=clips_count)
                    self.bus.publish("job_updated", summary)
            self._append_log(job_id, "warning", "Cancelado pelo usuário na fila.")
            return True

        return False

    def delete_job(self, job_id: str, delete_clips: bool = False) -> None:
        """Delete a non-running job, its working directory, and optionally its final clips."""
        with self._data_dir_lock.read_lock():
            return self._delete_job_locked(job_id, delete_clips=delete_clips)

    def _delete_job_locked(self, job_id: str, delete_clips: bool = False) -> None:
        with self._lock, self._rerender_lock:
            if (
                self._active_job_id == job_id
                or job_id in self._queued_ids
                or job_id in self._resuming_ids
            ):
                raise RuntimeError("Cancele o job em execução antes de excluí-lo.")
            if job_id in self._deleting_jobs:
                raise RuntimeError("Este job já está sendo excluído.")
            if job_id in self._rerendering_jobs.values():
                raise RuntimeError("Aguarde a re-renderização de clipe deste job concluir antes de excluí-lo.")
            self._deleting_jobs.add(job_id)

        try:
            paths = get_paths()
            clip_ids: List[str] = []
            with get_session() as session:
                job = session.get(Job, job_id)
                if not job:
                    raise KeyError(f"Job '{job_id}' não encontrado.")

                clips = session.exec(select(Clip).where(Clip.job_id == job_id)).all()
                clip_ids = [c.id for c in clips]
                if delete_clips:
                    render_paths: List[Path] = []
                    for clip in clips:
                        if clip.rendered_path:
                            render_paths.append(Path(clip.rendered_path))
                    job_out_dir = paths.output_dir / job_id
                    if job_out_dir.is_dir():
                        render_paths.extend(job_out_dir.glob("*.mp4"))
                    escaped_job = glob.escape(job_id)
                    if paths.output_dir.is_dir():
                        for scan_dir in (
                            paths.output_dir,
                            paths.output_dir / "approved",
                            paths.output_dir / "rejected",
                        ):
                            if scan_dir.is_dir():
                                render_paths.extend(scan_dir.glob(f"{escaped_job}_*.mp4"))

                    seen_paths: Set[str] = set()
                    for rp in render_paths:
                        rp_key = os.path.normcase(str(rp)) if os.name == "nt" else str(rp)
                        if rp_key in seen_paths:
                            continue
                        seen_paths.add(rp_key)
                        if rp.is_file():
                            try:
                                rp.unlink(missing_ok=True)
                            except OSError as exc:
                                if rp.exists():
                                    raise RuntimeError(
                                        "Não foi possível remover um clipe renderizado em uso por outro programa. "
                                        "Feche o player e tente novamente."
                                    ) from exc

                storage_items = session.exec(
                    select(StorageItem).where(StorageItem.job_id == job_id)
                ).all()
                for item in storage_items:
                    session.delete(item)
                for clip in clips:
                    session.delete(clip)
                session.delete(job)
                session.commit()

            for cid in clip_ids:
                try:
                    invalidate_clip_poster(cid)
                except OSError:
                    pass

            with self._log_file_lock:
                self._close_log_handle_locked(job_id)

            job_dir = paths.jobs_dir / job_id
            if job_dir.is_dir():
                shutil.rmtree(job_dir, ignore_errors=True)
            if delete_clips:
                job_out_dir = paths.output_dir / job_id
                if job_out_dir.is_dir():
                    shutil.rmtree(job_out_dir, ignore_errors=True)

            with self._lock:
                self._logs.pop(job_id, None)
                self._log_paths.pop(job_id, None)
                self._progress.pop(job_id, None)
                self._meta_cache.pop(job_id, None)
            self.bus.publish("job_deleted", {"id": job_id, "delete_clips": delete_clips})
        finally:
            with self._lock:
                self._deleting_jobs.discard(job_id)

    def start_model_download(self, model_size: str) -> Dict[str, Any]:
        """Download a Faster-Whisper model asynchronously in background."""
        with self._lock:
            existing = self._model_downloads.get(model_size)
            if existing and existing.get("status") == "downloading":
                return dict(existing)

        cached = is_model_cached(model_size)

        with self._lock:
            existing = self._model_downloads.get(model_size)
            if existing and existing.get("status") == "downloading":
                return dict(existing)
            if cached:
                state = {
                    "model": model_size,
                    "status": "ready",
                    "progress": 1.0,
                    "message": "Modelo já disponível no cache.",
                }
                self._model_downloads[model_size] = state
                return dict(state)
            state = {
                "model": model_size,
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "message": f"Baixando Whisper '{model_size}'...",
            }
            self._model_downloads[model_size] = state

        self.bus.publish("model_download", state)

        def _worker() -> None:
            last_emit_time = 0.0
            last_emit_pct = -1

            def _on_progress(downloaded: int, total: int) -> None:
                nonlocal last_emit_time, last_emit_pct
                if total <= 0:
                    return
                ratio = max(0.0, min(1.0, downloaded / total))
                pct = int(round(ratio * 100))
                now = time.monotonic()
                if (now - last_emit_time) < 0.4 and abs(pct - last_emit_pct) < 2 and pct < 100:
                    return
                last_emit_time = now
                last_emit_pct = pct
                dl_mb = downloaded / (1024 * 1024)
                tot_mb = total / (1024 * 1024)
                prog_state = {
                    "model": model_size,
                    "status": "downloading",
                    "progress": round(ratio, 4),
                    "downloaded_bytes": downloaded,
                    "total_bytes": total,
                    "message": f"Baixando Whisper '{model_size}'... {pct}% ({dl_mb:.1f} MB / {tot_mb:.1f} MB)",
                }
                with self._lock:
                    self._model_downloads[model_size] = prog_state
                self.bus.publish("model_download", prog_state)

            try:
                try:
                    path = ensure_model(model_size, on_progress=_on_progress)
                except TypeError:
                    path = ensure_model(model_size)
                done_state = {
                    "model": model_size,
                    "status": "ready",
                    "progress": 1.0,
                    "message": f"Modelo '{model_size}' pronto em {path}.",
                }
            except Exception as exc:
                done_state = {
                    "model": model_size,
                    "status": "failed",
                    "progress": 0.0,
                    "message": f"Falha ao baixar '{model_size}': {mask_secrets(str(exc))}",
                }
            with self._lock:
                self._model_downloads[model_size] = done_state
            self.bus.publish("model_download", done_state)

        threading.Thread(target=_worker, daemon=True, name=f"WhisperDL-{model_size}").start()
        return dict(state)

    def get_model_status(self, model_size: str) -> Dict[str, Any]:
        with self._lock:
            in_prog = self._model_downloads.get(model_size)
            if in_prog and in_prog.get("status") == "downloading":
                return dict(in_prog)
        cached = is_model_cached(model_size)
        return {
            "model": model_size,
            "status": "ready" if cached else "missing",
            "message": "Instalado no cache local" if cached else "Não baixado ainda",
        }

    @staticmethod
    def _count_job_clips(session: Any, job_id: str) -> int:
        res = session.exec(select(func.count(Clip.id)).where(Clip.job_id == job_id)).one()
        if isinstance(res, tuple):
            return int(res[0] or 0)
        return int(res or 0)

    def _serialize_job_summary(self, job: Job, clips_count: int) -> Dict[str, Any]:
        prog = self.get_live_progress(job.id, job.status.value)
        meta = self._read_job_meta(job.id)
        last_active_stage = meta.get("last_active_stage")
        last_stage_progress = self._safe_float(meta.get("last_stage_progress"), 0.0)
        raw_dur = job.duration_seconds
        duration_seconds: Optional[float] = None
        if raw_dur is not None:
            try:
                dur_f = float(raw_dur)
                if math.isfinite(dur_f):
                    duration_seconds = dur_f
            except (TypeError, ValueError):
                duration_seconds = None
        return {
            "id": job.id,
            "source_url": mask_secrets(job.source_url),
            "platform": job.platform.value,
            "creator_preset_id": job.creator_preset_id,
            "status": job.status.value,
            "error_message": mask_secrets(job.error_message) if job.error_message else None,
            "duration_seconds": duration_seconds,
            "clips_count": clips_count,
            "progress": self._safe_float(prog.get("overall_progress"), 0.0),
            "stage_progress": self._safe_float(prog.get("stage_progress"), 0.0),
            "progress_message": prog.get("message", ""),
            "last_active_stage": last_active_stage,
            "last_stage_progress": last_stage_progress,
            "created_at": job.created_at.isoformat(),
            "updated_at": job.updated_at.isoformat(),
        }

    def _dispatch_loop(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stop_requested:
                    self._cv.wait(timeout=1.0)
                if self._stop_requested:
                    return
                job_id, max_clips = self._queue.popleft()
                self._queued_ids.discard(job_id)
                if job_id in self._cancelled_ids:
                    self._cancelled_ids.discard(job_id)
                    continue
                self._active_job_id = job_id

            try:
                self._execute_worker(job_id, max_clips)
            except Exception as exc:
                err_msg = mask_secrets(str(exc)) or exc.__class__.__name__
                logger.exception("Unhandled error executing worker for job %s", job_id)
                self._append_log(job_id, "error", f"Erro interno ao executar worker: {err_msg}")
                summary: Optional[Dict[str, Any]] = None
                try:
                    with get_session() as session:
                        job = session.get(Job, job_id)
                        if job and not job.status.is_terminal():
                            try:
                                JobStateMachine(job, session, base_jobs_dir=get_paths().jobs_dir).fail(
                                    err_msg
                                )
                            except InvalidStateTransitionError:
                                job.status = JobStatus.FAILED
                                job.error_message = err_msg
                                job.updated_at = datetime.now(timezone.utc)
                                session.add(job)
                                session.commit()
                                session.refresh(job)
                        if job:
                            if job.status != JobStatus.COMPLETED:
                                with self._lock:
                                    self._progress[job_id] = {
                                        "stage": JobStatus.FAILED.value,
                                        "stage_progress": 0.0,
                                        "overall_progress": 0.0,
                                        "message": err_msg,
                                    }
                            clips_count = self._count_job_clips(session, job_id)
                            summary = self._serialize_job_summary(job, clips_count=clips_count)
                except Exception:
                    logger.exception("Failed to mark job %s as FAILED after dispatcher exception", job_id)
                    with self._lock:
                        self._progress[job_id] = {
                            "stage": JobStatus.FAILED.value,
                            "stage_progress": 0.0,
                            "overall_progress": 0.0,
                            "message": err_msg,
                        }
                if summary is not None:
                    self.bus.publish("job_updated", summary)
            finally:
                with self._lock:
                    self._active_job_id = None
                    self._active_proc = None
                with self._log_file_lock:
                    self._close_log_handle_locked(job_id)

    def _build_worker_command(self, job_id: str, max_clips: int) -> List[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, "--worker", job_id, "--max-clips", str(max_clips)]
        return [
            sys.executable,
            "-m",
            "src.gui.worker",
            "--job-id",
            job_id,
            "--max-clips",
            str(max_clips),
        ]

    @staticmethod
    def _safe_float(val: Any, default: float = 0.0) -> float:
        try:
            num = float(val)
            return num if math.isfinite(num) else default
        except (TypeError, ValueError):
            return default

    def _execute_worker(self, job_id: str, max_clips: int) -> None:
        cmd = self._build_worker_command(job_id, max_clips)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        events_file = get_paths().jobs_dir / job_id / "worker_events.jsonl"
        events_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            events_file.unlink(missing_ok=True)
        except OSError:
            pass
        env["AUTOCLIP_EVENTS_FILE"] = str(events_file)

        creation = (
            (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
            if sys.platform == "win32"
            else 0
        )

        self._append_log(job_id, "info", "Iniciando processo de corte...")
        proc: Optional[subprocess.Popen] = None
        aborted_before_spawn = False
        with self._lock:
            self._meta_cache.pop(job_id, None)
            if job_id in self._cancelled_ids or self._stop_requested:
                aborted_before_spawn = True
            else:
                popen_kwargs: Dict[str, Any] = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "env": env,
                    "creationflags": creation,
                }
                if sys.platform != "win32":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
                self._active_proc = proc
                _assign_proc_to_job_object(self._win32_job_handle, proc)

        last_error_msg: Optional[str] = None
        last_stage = JobStatus.QUEUED.value
        last_stage_prog = 0.0
        rc = 0
        seen_event_sigs: Set[Tuple[str, str, str]] = set()
        seen_progress_sigs: Set[Tuple[str, str, float, float]] = set()

        def _apply_protocol_payload(payload: Dict[str, Any], *, from_fallback: bool = False) -> None:
            nonlocal last_error_msg, last_stage, last_stage_prog
            if not isinstance(payload, dict):
                return
            payload_job_id = payload.get("job_id")
            if not isinstance(payload_job_id, str) or payload_job_id != job_id:
                return
            ptype = str(payload.get("type") or "")
            if ptype not in ("progress", "log", "error", "done"):
                return
            sig = (ptype, str(payload.get("ts") or ""), str(payload.get("message") or ""))
            if ptype in ("log", "error", "done") and sig in seen_event_sigs:
                return
            if ptype in ("log", "error", "done"):
                seen_event_sigs.add(sig)

            if ptype == "progress":
                prog = {
                    "stage": payload.get("stage", JobStatus.QUEUED.value),
                    "stage_progress": self._safe_float(payload.get("stage_progress", 0.0), 0.0),
                    "overall_progress": self._safe_float(payload.get("overall_progress", 0.0), 0.0),
                    "message": mask_secrets(str(payload.get("message") or "")),
                }
                st_val = str(prog["stage"])
                st_prog = float(prog["stage_progress"])
                ov_prog = float(prog["overall_progress"])
                prog_sig = (st_val, str(payload.get("ts") or ""), st_prog, ov_prog)
                if from_fallback:
                    if prog_sig in seen_progress_sigs:
                        return
                    seen_progress_sigs.add(prog_sig)
                    if st_val not in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
                        new_rank = _PROGRESS_STAGE_RANK.get(st_val)
                        cur_rank = _PROGRESS_STAGE_RANK.get(last_stage)
                        if (
                            new_rank is None
                            or cur_rank is None
                            or new_rank > cur_rank
                            or (new_rank == cur_rank and st_prog >= last_stage_prog)
                        ):
                            last_stage = st_val
                            last_stage_prog = st_prog
                    return
                seen_progress_sigs.add(prog_sig)
                if st_val not in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
                    last_stage = st_val
                    last_stage_prog = st_prog
                with self._lock:
                    self._progress[job_id] = prog
                self.bus.publish("job_progress", {"job_id": job_id, **prog})
            elif ptype == "log":
                self._append_log(
                    job_id,
                    str(payload.get("level", "info")),
                    str(payload.get("message", "")),
                    ts=payload.get("ts"),
                )
            elif ptype == "error":
                last_error_msg = mask_secrets(str(payload.get("message") or "Erro desconhecido no worker."))
                self._append_log(job_id, "error", last_error_msg)
            elif ptype == "done":
                self._append_log(
                    job_id,
                    "info",
                    f"Worker finalizado com {payload.get('rendered_count', 0)} clipes.",
                )

        if not aborted_before_spawn and proc is not None:
            wait_completed = False
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    first_idx = line.find(PROTOCOL_PREFIX)
                    if first_idx >= 0:
                        matched_idx: Optional[int] = None
                        payload: Optional[Dict[str, Any]] = None
                        try:
                            parsed = json.loads(line[first_idx + len(PROTOCOL_PREFIX):])
                            if isinstance(parsed, dict):
                                matched_idx = first_idx
                                payload = parsed
                        except json.JSONDecodeError:
                            pass

                        if payload is None:
                            search_end = len(line)
                            while search_end > first_idx + 1:
                                ridx = line.rfind(PROTOCOL_PREFIX, first_idx + 1, search_end)
                                if ridx < 0:
                                    break
                                try:
                                    parsed = json.loads(line[ridx + len(PROTOCOL_PREFIX):])
                                    if isinstance(parsed, dict):
                                        matched_idx = ridx
                                        payload = parsed
                                        break
                                except json.JSONDecodeError:
                                    pass
                                search_end = ridx

                        if payload is not None and matched_idx is not None:
                            if matched_idx > 0:
                                prefix_frag = line[:matched_idx].strip()
                                if prefix_frag:
                                    self._append_log(job_id, "info", prefix_frag)
                            _apply_protocol_payload(payload)
                        else:
                            self._append_log(job_id, "info", line)
                    else:
                        self._append_log(job_id, "info", line)

                rc = proc.wait()
                wait_completed = True
            finally:
                poll_fn = getattr(proc, "poll", None)
                still_running = (poll_fn() is None) if callable(poll_fn) else (not wait_completed)
                if still_running:
                    _kill_process_tree(proc)
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                if proc.stdout is not None:
                    close_fn = getattr(proc.stdout, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

            # Fallback: recover any protocol events written to AUTOCLIP_EVENTS_FILE if stdout dropped/interleaved them
            if events_file.is_file():
                try:
                    for ev_line in events_file.read_text(encoding="utf-8", errors="replace").splitlines():
                        ev_clean = ev_line.strip()
                        if not ev_clean:
                            continue
                        try:
                            ev_payload = json.loads(ev_clean)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev_payload, dict) and ev_payload.get("type") in (
                            "progress",
                            "log",
                            "error",
                            "done",
                        ):
                            _apply_protocol_payload(ev_payload, from_fallback=True)
                except OSError:
                    pass
                finally:
                    try:
                        events_file.unlink(missing_ok=True)
                    except OSError:
                        pass

        with self._lock:
            was_cancelled = aborted_before_spawn or (job_id in self._cancelled_ids)
            self._cancelled_ids.discard(job_id)

        with get_session() as session:
            job = session.get(Job, job_id)
            if job:
                if was_cancelled and job.status != JobStatus.COMPLETED:
                    job.status = JobStatus.FAILED
                    job.error_message = "Cancelado pelo usuário."
                    job.updated_at = datetime.now(timezone.utc)
                    session.add(job)
                    session.commit()
                    session.refresh(job)
                elif job.status == JobStatus.COMPLETED:
                    with self._lock:
                        self._progress[job_id] = {
                            "stage": JobStatus.COMPLETED.value,
                            "stage_progress": 1.0,
                            "overall_progress": 1.0,
                            "message": "Concluído!",
                        }
                elif rc != 0 and not job.status.is_terminal():
                    err_text = last_error_msg or f"Worker encerrou com código {rc}."
                    try:
                        JobStateMachine(job, session, base_jobs_dir=get_paths().jobs_dir).fail(err_text)
                    except InvalidStateTransitionError:
                        job.status = JobStatus.FAILED
                        job.error_message = err_text
                        job.updated_at = datetime.now(timezone.utc)
                        session.add(job)
                        session.commit()
                        session.refresh(job)
                elif not job.status.is_terminal():
                    err_text = last_error_msg or "Worker encerrou sem concluir o job."
                    try:
                        JobStateMachine(job, session, base_jobs_dir=get_paths().jobs_dir).fail(err_text)
                    except InvalidStateTransitionError:
                        job.status = JobStatus.FAILED
                        job.error_message = err_text
                        job.updated_at = datetime.now(timezone.utc)
                        session.add(job)
                        session.commit()
                        session.refresh(job)

                with self._lock:
                    self._meta_cache.pop(job_id, None)
                    if job.status == JobStatus.FAILED:
                        self._progress[job_id] = {
                            "stage": JobStatus.FAILED.value,
                            "stage_progress": 0.0,
                            "overall_progress": 0.0,
                            "message": mask_secrets(job.error_message or "Falha na execução."),
                        }

                if job.status == JobStatus.FAILED:
                    try:
                        self._write_job_meta(
                            job_id,
                            {
                                "last_active_stage": last_stage,
                                "last_stage_progress": last_stage_prog,
                            },
                        )
                    except OSError:
                        pass

                clips_count = self._count_job_clips(session, job_id)
                summary = self._serialize_job_summary(job, clips_count=clips_count)
                self.bus.publish("job_updated", summary)
                if job.status == JobStatus.COMPLETED:
                    self.bus.publish(
                        "job_completed",
                        {
                            **summary,
                            "job_id": job_id,
                            "clips_count": clips_count,
                            "message": f"Corte finalizado! {clips_count} clipes salvos.",
                        },
                    )
