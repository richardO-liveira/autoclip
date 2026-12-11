"""Streaming FFmpeg 16-bit mono PCM decoder shared across audio/VAD analyzers."""

from pathlib import Path
import subprocess
import sys
import threading
from typing import Iterator, Optional, Union

from src.core.config import discover_ffmpeg
from src.core.security import sanitized_subprocess_env

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_MAX_STDERR_BYTES = 65536


def stream_ffmpeg_pcm_chunks(
    audio_path: Union[str, Path],
    chunk_bytes: int,
    sample_rate_hz: int = 16000,
    timeout_s: float = 1800.0,
    error_context: str = "audio",
    ffmpeg_path: Optional[str] = None,
) -> Iterator[bytes]:
    """Stream 16-bit signed mono PCM chunks from FFmpeg without unbounded RAM usage.

    Handles background stderr draining (preventing pipe deadlocks), kill timeout,
    carry-byte alignment across odd read boundaries, and non-zero exit verification.
    """
    if int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    p = Path(audio_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    read_size = max(2, int(chunk_bytes))
    ffmpeg_bin, _ = discover_ffmpeg(ffmpeg_path)
    cmd = [
        ffmpeg_bin or "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(p),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate_hz),
        "-",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=sanitized_subprocess_env(),
        creationflags=_SUBPROCESS_FLAGS,
    )
    stderr_buf = bytearray()

    def _drain_stderr() -> None:
        try:
            if proc.stderr is None:
                return
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                b = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", errors="replace")
                if len(b) >= _MAX_STDERR_BYTES:
                    stderr_buf[:] = b[-_MAX_STDERR_BYTES:]
                else:
                    stderr_buf.extend(b)
                    excess = len(stderr_buf) - _MAX_STDERR_BYTES
                    if excess > 0:
                        del stderr_buf[:excess]
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    kill_timer = threading.Timer(timeout_s, _on_timeout)
    kill_timer.daemon = True
    kill_timer.start()

    completed_cleanly = False
    carry = b""
    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(read_size)
            if not raw:
                break
            if carry:
                raw = carry + raw
                carry = b""
            if len(raw) % 2 != 0:
                carry = raw[-1:]
                raw = raw[:-1]
            if not raw:
                continue
            yield raw

        completed_cleanly = True
    finally:
        kill_timer.cancel()
        if completed_cleanly and not timed_out.is_set():
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
        else:
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        stderr_thread.join(timeout=2.0)
        if proc.stdout and not getattr(proc.stdout, "closed", False):
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr and not getattr(proc.stderr, "closed", False):
            try:
                proc.stderr.close()
            except Exception:
                pass

    stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace").strip()

    if timed_out.is_set():
        raise TimeoutError(f"FFmpeg {error_context} decode timed out after {timeout_s}s")
    if completed_cleanly and proc.returncode not in (0, None):
        raise RuntimeError(
            f"FFmpeg {error_context} decode failed (exit {proc.returncode}): {stderr_text or 'no stderr'}"
        )
