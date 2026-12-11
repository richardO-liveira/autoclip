"""Authenticated localhost HTTP server with SSE live stream and HTTP Range media streaming."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import mimetypes
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import stat
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from src.core.config import web_dir
from src.core.database import get_readonly_session
from src.core.fsm import InvalidStateTransitionError
from src.core.models import Clip, Job
from src.core.presets import list_presets, load_preset, resolve_preset_id, sanitize_preset_name
from src.core.security import mask_secrets, sanitize_json_floats
from src.gui.api import APIError, APIRouter, _preset_to_dict, collect_health
from src.gui.frames import get_or_create_clip_poster_bytes
from src.gui.job_runner import EventBus, JobRunner
from src.gui.settings_store import ALLOWED_WHISPER_MODELS, load_settings, settings_public_dict

COOKIE_NAME = "autoclip_session"
BOOTSTRAP_NONCE_TTL_SECONDS = 60.0
_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
_VALID_UI_THEMES = frozenset({"dark", "light", "system"})


def _inject_theme_into_index_html(html_bytes: bytes, theme: str) -> bytes:
    """Inject saved UI theme into served index.html to prevent dark-to-light FOUC."""
    safe_theme = theme if theme in _VALID_UI_THEMES else "dark"
    meta_scheme = "light dark" if safe_theme == "system" else safe_theme
    text = html_bytes.decode("utf-8")
    if re.search(r"<html\b[^>]*\bdata-theme=", text, flags=re.IGNORECASE):
        text = re.sub(
            r'(<html\b[^>]*\bdata-theme=)["\'][^"\']*["\']',
            rf'\1"{safe_theme}"',
            text,
            count=1,
            flags=re.IGNORECASE,
        )
    else:
        text = re.sub(
            r"<html\b",
            f'<html data-theme="{safe_theme}"',
            text,
            count=1,
            flags=re.IGNORECASE,
        )
    text = re.sub(
        r'(<meta\b[^>]*\bname=["\']color-scheme["\'][^>]*\bcontent=)["\'][^"\']*["\']',
        rf'\1"{meta_scheme}"',
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    return text.encode("utf-8")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Constante JSON não permitida: {token}")


def _dumps_json_safe(data: Any) -> str:
    return json.dumps(sanitize_json_floats(data), ensure_ascii=False, allow_nan=False)


def _validate_whisper_model_name(model: str) -> str:
    """Validate Whisper model identifier against known faster-whisper models."""
    clean = str(model or "").strip()
    if not clean or clean not in ALLOWED_WHISPER_MODELS:
        raise APIError(400, f"Modelo Whisper inválido: '{clean}'.")
    return clean

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'self';"
)


class _AutoClipHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        RequestHandlerClass: Any,
        *,
        router: APIRouter,
        bus: EventBus,
        auth_token: str,
        static_dir: Path,
    ) -> None:
        self.router = router
        self.bus = bus
        self.auth_token = auth_token
        self.static_dir = static_dir.resolve()
        self._nonce_lock = threading.Lock()
        self._bootstrap_nonces: Dict[str, float] = {}
        self._active_sockets_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._conn_semaphore = threading.BoundedSemaphore(64)
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self) -> None:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_semaphore.acquire(timeout=5.0):
            self.shutdown_request(request)
            return
        with self._active_sockets_lock:
            self._active_sockets.add(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            with self._active_sockets_lock:
                self._active_sockets.discard(request)
            self._conn_semaphore.release()
            self.shutdown_request(request)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_sockets_lock:
                self._active_sockets.discard(request)
            self._conn_semaphore.release()

    def close_active_connections(self) -> None:
        with self._active_sockets_lock:
            sockets = list(self._active_sockets)
            self._active_sockets.clear()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def issue_bootstrap_nonce(self, ttl_seconds: float = BOOTSTRAP_NONCE_TTL_SECONDS) -> str:
        nonce = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._nonce_lock:
            expired = [k for k, exp in self._bootstrap_nonces.items() if exp <= now]
            for k in expired:
                self._bootstrap_nonces.pop(k, None)
            self._bootstrap_nonces[nonce] = now + max(1.0, float(ttl_seconds))
        return nonce

    def consume_bootstrap_nonce(self, candidate: str) -> bool:
        if not candidate:
            return False
        now = time.monotonic()
        with self._nonce_lock:
            expired = [k for k, exp in self._bootstrap_nonces.items() if exp <= now]
            for k in expired:
                self._bootstrap_nonces.pop(k, None)
            matched_key: Optional[str] = None
            for key in self._bootstrap_nonces:
                if hmac.compare_digest(key, candidate):
                    matched_key = key
            if matched_key is None:
                return False
            self._bootstrap_nonces.pop(matched_key, None)
            return True


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".js":
        return "application/javascript; charset=utf-8"
    if ext == ".css":
        return "text/css; charset=utf-8"
    if ext == ".html":
        return "text/html; charset=utf-8"
    if ext == ".svg":
        return "image/svg+xml"
    if ext == ".ico":
        return "image/x-icon"
    if ext == ".json":
        return "application/json; charset=utf-8"
    if ext == ".woff2":
        return "font/woff2"
    if ext == ".woff":
        return "font/woff"
    if ext == ".ttf":
        return "font/ttf"
    if ext == ".webp":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class AutoClipRequestHandler(BaseHTTPRequestHandler):
    """Handles static web UI assets, JSON API endpoints, SSE events, and MP4 byte-ranges."""

    protocol_version = "HTTP/1.1"
    timeout = 30.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default stderr HTTP noise inside GUI desktop app
        return

    @property
    def srv(self) -> _AutoClipHTTPServer:
        return self.server  # type: ignore[return-value]

    def _allowed_hosts(self) -> set[str]:
        port = self.srv.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        return hosts

    def _check_host_header(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host in self._allowed_hosts()

    def _check_origin_for_mutation(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip().lower()
        if not origin:
            return True
        port = self.srv.server_port
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if port == 80:
            allowed.update({"http://127.0.0.1", "http://localhost"})
        return origin in allowed

    def _extract_header_token(self) -> str:
        return (self.headers.get("X-AutoClip-Token") or "").strip()

    def _extract_cookie_token(self) -> str:
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            for part in raw_cookie.split(";"):
                name, sep, value = part.partition("=")
                if sep and name.strip() == COOKIE_NAME:
                    return value.strip().strip('"')
        return ""

    def _extract_session_token(self) -> str:
        header_tok = self._extract_header_token()
        if header_tok:
            return header_tok
        return self._extract_cookie_token()

    def _has_valid_header_token(self) -> bool:
        tok = self._extract_header_token()
        return bool(tok) and hmac.compare_digest(tok, self.srv.auth_token)

    def _is_authenticated(self) -> bool:
        tok = self._extract_session_token()
        return bool(tok) and hmac.compare_digest(tok, self.srv.auth_token)

    def _send_security_headers(self) -> None:
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, status: int, data: Any) -> None:
        if status == 500:
            self.close_connection = True
        raw = _dumps_json_safe(data).encode("utf-8")
        try:
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        data: bytes,
        cache: str = "no-store",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        try:
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", cache)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True

    def _read_json_body(self) -> Dict[str, Any]:
        te = (self.headers.get("Transfer-Encoding") or "").strip()
        if te:
            self.close_connection = True
            raise APIError(411, "Transfer-Encoding não é suportado; informe Content-Length.")
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len or 0)
        except ValueError as exc:
            self.close_connection = True
            raise APIError(400, "Cabeçalho Content-Length inválido.") from exc
        if length < 0:
            self.close_connection = True
            raise APIError(400, "Cabeçalho Content-Length inválido.")
        if length == 0:
            return {}
        if length > 2 * 1024 * 1024:
            self.close_connection = True
            raise APIError(413, "Corpo da requisição excede o limite de 2 MB.")
        try:
            raw = self.rfile.read(length)
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
            raise
        except TimeoutError as exc:
            self.close_connection = True
            raise APIError(408, "Tempo limite excedido ao ler o corpo da requisição.") from exc
        except OSError as exc:
            self.close_connection = True
            raise APIError(400, "Falha ao ler o corpo da requisição.") from exc
        if len(raw) < length:
            self.close_connection = True
            raise APIError(400, "Corpo da requisição truncado.")
        try:
            parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(parsed, dict):
                raise APIError(400, "JSON inválido: esperado objeto.")
            return parsed
        except UnicodeDecodeError as exc:
            raise APIError(400, "Codificação UTF-8 inválida.") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise APIError(400, f"JSON inválido: {exc}") from exc

    def _handle_bootstrap_token_redirect(self, parsed) -> bool:
        qs = parse_qs(parsed.query, keep_blank_values=True)
        if "token" not in qs:
            return False
        url_tok = (qs.get("token") or [""])[0]
        if url_tok and self.srv.consume_bootstrap_nonce(url_tok):
            try:
                self.send_response(302)
                self._send_security_headers()
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Set-Cookie",
                    f"{COOKIE_NAME}={self.srv.auth_token}; HttpOnly; SameSite=Strict; Path=/",
                )
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
            except _CLIENT_DISCONNECT_ERRORS:
                self.close_connection = True
            return True
        self.close_connection = True
        self._send_json(401, {"error": "Token de inicialização inválido ou expirado."})
        return True

    def _serve_static(self, url_path: str) -> None:
        try:
            rel = unquote(url_path.lstrip("/")) or "index.html"
            if "\\" in rel or "\x00" in rel or rel.startswith("/"):
                self._send_json(404, {"error": "Recurso estático não encontrado."})
                return
            rel_path = Path(rel)
            if (
                rel_path.anchor
                or rel_path.drive
                or rel_path.is_absolute()
                or ".." in rel_path.parts
            ):
                self._send_json(404, {"error": "Recurso estático não encontrado."})
                return
            target = (self.srv.static_dir / rel_path).resolve()
            if not target.is_relative_to(self.srv.static_dir) or not target.is_file():
                self._send_json(404, {"error": "Recurso estático não encontrado."})
                return
            data = target.read_bytes()
        except (ValueError, OSError):
            self._send_json(404, {"error": "Recurso estático não encontrado."})
            return
        is_index = target == (self.srv.static_dir / "index.html")
        if is_index:
            try:
                theme = load_settings().theme
            except Exception:
                theme = "dark"
            data = _inject_theme_into_index_html(data, theme)
        mime = _guess_mime(target)
        if is_index:
            cache = "no-store"
        elif target.suffix.lower() in (".html", ".js", ".css"):
            cache = "no-cache"
        else:
            cache = "max-age=300"
        self._send_bytes(200, mime, data, cache=cache)

    def _serve_sse(self) -> None:
        if self.command == "HEAD":
            try:
                self.close_connection = True
                self.send_response(200)
                self._send_security_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            except _CLIENT_DISCONNECT_ERRORS:
                self.close_connection = True
            return
        sub = self.srv.bus.subscribe()
        headers_sent = False
        try:
            snap = {
                "jobs": self.srv.router.list_jobs(),
                "health": collect_health(self.srv.router.runner),
            }
            snap_payload = f"event: snapshot\ndata: {_dumps_json_safe(snap)}\n\n".encode("utf-8")

            self.close_connection = True
            self.send_response(200)
            self._send_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True

            self.wfile.write(b"retry: 3000\n\n")
            self.wfile.write(snap_payload)
            self.wfile.flush()

            while True:
                try:
                    item = sub.get(timeout=15.0)
                    if item is None:
                        break
                    msg = f"event: {item['event']}\ndata: {_dumps_json_safe(item['data'])}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception:
            if not headers_sent:
                raise
            # Headers have already been committed for SSE; close quietly without corrupting stream.
            self.close_connection = True
        finally:
            self.close_connection = True
            self.srv.bus.unsubscribe(sub)

    def _serve_clip_media(self, clip_id: str) -> None:
        with get_readonly_session() as session:
            clip = session.get(Clip, clip_id)
            if not clip or not clip.rendered_path:
                self._send_json(404, {"error": "Clipe não encontrado."})
                return
            file_path = Path(clip.rendered_path)

        try:
            f = open(file_path, "rb")
        except OSError:
            self._send_json(404, {"error": "Arquivo MP4 do clipe não encontrado no disco."})
            return

        try:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                self._send_json(404, {"error": "Arquivo MP4 do clipe não encontrado no disco."})
                return
            total_size = st.st_size
            range_hdr = (self.headers.get("Range") or "").strip()
            start = 0
            end = total_size - 1
            status = 200

            def _send_416() -> None:
                self.send_response(416)
                self._send_security_headers()
                self.send_header("Content-Range", f"bytes */{total_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()

            if range_hdr:
                if total_size == 0:
                    _send_416()
                    return
                m = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr)
                if not m:
                    _send_416()
                    return
                r_start, r_end = m.group(1), m.group(2)
                if r_start == "" and r_end == "":
                    _send_416()
                    return
                if r_start == "" and r_end != "":
                    suffix = int(r_end)
                    start = max(0, total_size - suffix)
                    end = total_size - 1
                elif r_start != "":
                    start = int(r_start)
                    end = int(r_end) if r_end != "" else (total_size - 1)
                if start > end or start >= total_size:
                    _send_416()
                    return
                end = min(end, total_size - 1)
                status = 206

            length = max(0, end - start + 1) if total_size > 0 else 0
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            if self.command == "HEAD" or length <= 0:
                return

            chunk_size = 64 * 1024
            remaining = length
            f.seek(start)
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
        except (*_CLIENT_DISCONNECT_ERRORS, OSError):
            self.close_connection = True
        finally:
            try:
                f.close()
            except OSError:
                pass

    def _serve_clip_poster(self, clip_id: str) -> None:
        with get_readonly_session() as session:
            clip = session.get(Clip, clip_id)
            if not clip:
                self._send_json(404, {"error": "Clipe não encontrado."})
                return
            session.expunge(clip)
        poster_bytes = get_or_create_clip_poster_bytes(clip, load_settings().ffmpeg_path.strip() or None)
        if not poster_bytes:
            self._send_json(404, {"error": "Miniatura indisponível."})
            return
        self._send_bytes(200, "image/jpeg", poster_bytes, cache="max-age=300")

    def _guard_request(self, is_mutation: bool = False) -> bool:
        if not self._check_host_header():
            self.close_connection = True
            self._send_json(403, {"error": "Cabeçalho Host não autorizado."})
            return False
        if not self._is_authenticated():
            self.close_connection = True
            self._send_json(401, {"error": "Sessão local inválida ou expirada."})
            return False
        if is_mutation and not self._has_valid_header_token():
            self.close_connection = True
            self._send_json(403, {"error": "Cabeçalho X-AutoClip-Token obrigatório para mutações."})
            return False
        if is_mutation and not self._check_origin_for_mutation():
            self.close_connection = True
            self._send_json(403, {"error": "Origem não permitida."})
            return False
        return True

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_host_header():
            self._send_json(403, {"error": "Cabeçalho Host não autorizado."})
            return

        parsed = urlparse(self.path)
        path = parsed.path

        if self.command != "HEAD" and path == "/" and self._handle_bootstrap_token_redirect(parsed):
            return

        # Static frontend entry & assets require valid localhost Host (and session cookie for sensitive endpoints)
        if not path.startswith("/api/") and not path.startswith("/media/") and path != "/events":
            self._serve_static(path)
            return

        if not self._is_authenticated():
            self._send_json(401, {"error": "Sessão local inválida ou expirada."})
            return

        try:
            if path == "/events":
                self._serve_sse()
                return
            if path == "/api/bootstrap":
                boot_payload = dict(self.srv.router.get_bootstrap())
                boot_payload["csrf_token"] = self.srv.auth_token
                self._send_json(200, boot_payload)
                return
            if path == "/api/health":
                qs = parse_qs(parsed.query)
                refresh = (qs.get("refresh") or [""])[0] in ("1", "true", "yes")
                self._send_json(200, collect_health(self.srv.router.runner, refresh=refresh))
                return
            if path == "/api/jobs":
                self._send_json(200, {"jobs": self.srv.router.list_jobs()})
                return
            if path == "/api/clips":
                qs = parse_qs(parsed.query)
                clips = self.srv.router.list_clips(
                    job_id=(qs.get("job_id") or [None])[0],
                    status=(qs.get("status") or [None])[0],
                    search=(qs.get("search") or [None])[0],
                )
                self._send_json(200, {"clips": clips})
                return
            if path == "/api/presets":
                self._send_json(200, {"presets": self.srv.router.list_presets_detailed()})
                return
            if path == "/api/settings":
                self._send_json(200, settings_public_dict())
                return
            if path == "/api/settings/whisper-status":
                qs = parse_qs(parsed.query)
                model = _validate_whisper_model_name((qs.get("model") or [load_settings().whisper_model])[0])
                self._send_json(200, self.srv.router.runner.get_model_status(model))
                return
            if path == "/api/diagnostics/export":
                qs = parse_qs(parsed.query)
                jid = (qs.get("job_id") or [None])[0]
                archive = self.srv.router.export_diagnostics_zip(job_id=jid)
                self._send_bytes(
                    200,
                    "application/zip",
                    archive,
                    cache="no-store",
                    extra_headers={"Content-Disposition": 'attachment; filename="autoclip-diagnostics.zip"'},
                )
                return

            m_job = re.fullmatch(r"/api/jobs/([a-zA-Z0-9_\-]+)", path)
            if m_job:
                self._send_json(200, self.srv.router.get_job_detail(m_job.group(1)))
                return

            m_logs = re.fullmatch(r"/api/jobs/([a-zA-Z0-9_\-]+)/logs", path)
            if m_logs:
                qs = parse_qs(parsed.query)
                try:
                    raw_limit = int((qs.get("limit") or ["500"])[0])
                except ValueError as exc:
                    raise APIError(400, "Parâmetro 'limit' inválido.") from exc
                limit = max(10, min(5000, raw_limit))
                self._send_json(200, {"logs": self.srv.router.runner.get_logs(m_logs.group(1), limit=limit)})
                return

            m_preset = re.fullmatch(r"/api/presets/([a-zA-Z0-9_\-]+)", path)
            if m_preset:
                try:
                    pid = sanitize_preset_name(m_preset.group(1))
                except ValueError as exc:
                    raise APIError(400, str(exc)) from exc
                canonical_pid = resolve_preset_id(pid)
                if canonical_pid is None:
                    self._send_json(404, {"error": f"Preset '{pid}' não encontrado."})
                    return
                p = load_preset(canonical_pid)
                if p.creator_id.lower() != canonical_pid.lower():
                    raise APIError(422, f"Preset '{canonical_pid}' está corrompido no disco.")
                self._send_json(200, _preset_to_dict(p))
                return

            m_clip_media = re.fullmatch(r"/media/clip/([a-zA-Z0-9_\-]+)", path)
            if m_clip_media:
                self._serve_clip_media(m_clip_media.group(1))
                return

            m_clip_poster = re.fullmatch(r"/media/poster/([a-zA-Z0-9_\-]+)", path)
            if m_clip_poster:
                self._serve_clip_poster(m_clip_poster.group(1))
                return

            m_clip_raw = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/raw-frame", path)
            if m_clip_raw:
                qs = parse_qs(parsed.query)
                try:
                    t_rel = float((qs.get("t") or qs.get("timestamp") or ["1.0"])[0])
                except (TypeError, ValueError) as exc:
                    raise APIError(400, "Parâmetro de tempo inválido.") from exc
                if not math.isfinite(t_rel):
                    raise APIError(400, "Parâmetro de tempo inválido (NaN/Inf).")
                jpeg = self.srv.router.capture_clip_frame(m_clip_raw.group(1), timestamp_rel=t_rel)
                self._send_bytes(200, "image/jpeg", jpeg, cache="no-store")
                return

            self._send_json(404, {"error": "Endpoint não encontrado."})
        except APIError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            self._send_json(500, {"error": mask_secrets(str(exc))})

    def do_POST(self) -> None:  # noqa: N802
        if not self._guard_request(is_mutation=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            if path == "/api/jobs":
                created = self.srv.router.create_job(body)
                self._send_json(201, created)
                return
            if path == "/api/presets":
                saved = self.srv.router.save_preset_payload(None, body)
                self._send_json(201, saved)
                return
            if path == "/api/frames/capture":
                jpeg = self.srv.router.capture_frame(body)
                self._send_bytes(200, "image/jpeg", jpeg, cache="no-store")
                return
            if path == "/api/presets/suggest-layout":
                self._send_json(200, self.srv.router.suggest_preset_layout(body))
                return
            if path == "/api/presets/detect-faces":
                self._send_json(200, self.srv.router.detect_preset_faces(body))
                return
            if path == "/api/settings/test-gemini":
                self._send_json(200, self.srv.router.test_gemini(body))
                return
            if path == "/api/settings/download-whisper":
                model = _validate_whisper_model_name(str(body.get("model") or load_settings().whisper_model))
                self._send_json(200, self.srv.router.runner.start_model_download(model))
                return
            if path == "/api/system/open-folder":
                self._send_json(200, self.srv.router.open_known_folder(str(body.get("kind") or "")))
                return
            if path == "/api/native/pick-file":
                if self.srv.router.native_bridge:
                    picked = self.srv.router.native_bridge.pick_video_file()
                    self._send_json(200, {"supported": True, "path": picked or ""})
                else:
                    self._send_json(
                        200,
                        {"supported": False, "message": "Seletor nativo disponível apenas na janela desktop. Cole ou arraste o arquivo."},
                    )
                return
            if path == "/api/native/pick-folder":
                if self.srv.router.native_bridge:
                    picked = self.srv.router.native_bridge.pick_folder(str(body.get("initial_dir") or ""))
                    self._send_json(200, {"supported": True, "path": picked or ""})
                else:
                    self._send_json(
                        200,
                        {"supported": False, "message": "Seletor de pasta disponível apenas na janela desktop."},
                    )
                return

            m_cancel = re.fullmatch(r"/api/jobs/([a-zA-Z0-9_\-]+)/cancel", path)
            if m_cancel:
                job_id = m_cancel.group(1)
                ok = self.srv.router.runner.cancel_job(job_id)
                if not ok:
                    with get_readonly_session() as session:
                        exists = session.get(Job, job_id) is not None
                    if not exists:
                        raise APIError(404, f"Job '{job_id}' não encontrado.")
                    raise APIError(409, f"Job '{job_id}' não está ativo ou na fila para cancelamento.")
                self._send_json(200, {"ok": True, "id": job_id})
                return

            m_resume = re.fullmatch(r"/api/jobs/([a-zA-Z0-9_\-]+)/resume", path)
            if m_resume:
                qs = parse_qs(parsed.query)
                raw_stage = body.get("from_stage") if isinstance(body, dict) else None
                if not raw_stage:
                    raw_stage = (qs.get("from_stage") or [None])[0]
                from_stage = str(raw_stage).strip() if raw_stage else None
                try:
                    if from_stage:
                        job = self.srv.router.runner.resume_job(m_resume.group(1), from_stage=from_stage)
                    else:
                        job = self.srv.router.runner.resume_job(m_resume.group(1))
                    self._send_json(200, {"ok": True, "id": job.id, "status": job.status.value})
                except ValueError as exc:
                    raise APIError(400, str(exc)) from exc
                except KeyError as exc:
                    msg = str(exc.args[0] if exc.args else exc)
                    raise APIError(404, msg) from exc
                except (RuntimeError, InvalidStateTransitionError) as exc:
                    raise APIError(409, str(exc)) from exc
                return

            m_reveal = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/reveal", path)
            if m_reveal:
                self._send_json(200, self.srv.router.reveal_clip(m_reveal.group(1)))
                return

            m_raw_frame = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/raw-frame", path)
            if m_raw_frame:
                try:
                    t_rel = float(body.get("timestamp", 1.0))
                except (TypeError, ValueError) as exc:
                    raise APIError(400, "Timestamp inválido.") from exc
                jpeg = self.srv.router.capture_clip_frame(m_raw_frame.group(1), timestamp_rel=t_rel)
                self._send_bytes(200, "image/jpeg", jpeg, cache="no-store")
                return

            m_clip_faces = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/detect-faces", path)
            if m_clip_faces:
                self._send_json(200, self.srv.router.detect_clip_faces(m_clip_faces.group(1), body))
                return

            m_rerender = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/rerender", path)
            if m_rerender:
                self._send_json(202, self.srv.router.rerender_clip(m_rerender.group(1), body))
                return

            m_cancel_rerender = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)/cancel-rerender", path)
            if m_cancel_rerender:
                self._send_json(200, self.srv.router.cancel_rerender_clip(m_cancel_rerender.group(1)))
                return

            self._send_json(404, {"error": "Endpoint não encontrado."})
        except APIError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            self._send_json(500, {"error": mask_secrets(str(exc))})

    def do_PUT(self) -> None:  # noqa: N802
        if not self._guard_request(is_mutation=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/api/settings":
                self._send_json(200, self.srv.router.update_settings_payload(body))
                return
            m_preset = re.fullmatch(r"/api/presets/([a-zA-Z0-9_\-]+)", path)
            if m_preset:
                self._send_json(200, self.srv.router.save_preset_payload(m_preset.group(1), body))
                return
            self._send_json(404, {"error": "Endpoint não encontrado."})
        except APIError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            self._send_json(500, {"error": mask_secrets(str(exc))})

    def do_PATCH(self) -> None:  # noqa: N802
        if not self._guard_request(is_mutation=True):
            return
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
            m_clip = re.fullmatch(r"/api/clips/([a-zA-Z0-9_\-]+)", parsed.path)
            if m_clip:
                self._send_json(200, self.srv.router.update_clip(m_clip.group(1), body))
                return
            self._send_json(404, {"error": "Endpoint não encontrado."})
        except APIError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            self._send_json(500, {"error": mask_secrets(str(exc))})

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._guard_request(is_mutation=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            m_job = re.fullmatch(r"/api/jobs/([a-zA-Z0-9_\-]+)", path)
            if m_job:
                qs = parse_qs(parsed.query)
                del_clips = (qs.get("delete_clips") or ["0"])[0] in ("1", "true", "yes")
                try:
                    self.srv.router.runner.delete_job(m_job.group(1), delete_clips=del_clips)
                    self._send_json(200, {"ok": True, "id": m_job.group(1)})
                except KeyError as exc:
                    msg = str(exc.args[0] if exc.args else exc)
                    raise APIError(404, msg) from exc
                except (RuntimeError, InvalidStateTransitionError) as exc:
                    raise APIError(409, str(exc)) from exc
                return

            m_preset = re.fullmatch(r"/api/presets/([a-zA-Z0-9_\-]+)", path)
            if m_preset:
                self._send_json(200, self.srv.router.remove_preset(m_preset.group(1)))
                return

            self._send_json(404, {"error": "Endpoint não encontrado."})
        except APIError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except _CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            self._send_json(500, {"error": mask_secrets(str(exc))})


class LocalGUIServer:
    """Lifecycle wrapper around the authenticated localhost HTTP server."""

    def __init__(
        self,
        runner: JobRunner,
        *,
        port: int = 0,
        native_bridge: Any = None,
        static_dir: Optional[Path] = None,
        auth_token: Optional[str] = None,
    ) -> None:
        self.runner = runner
        self.bus = runner.bus
        self.router = APIRouter(runner, native_bridge=native_bridge)
        self.auth_token = auth_token or secrets.token_urlsafe(32)
        self.static_dir = static_dir or web_dir()
        self._httpd = _AutoClipHTTPServer(
            ("127.0.0.1", port),
            AutoClipRequestHandler,
            router=self.router,
            bus=self.bus,
            auth_token=self.auth_token,
            static_dir=self.static_dir,
        )
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def bootstrap_url(self) -> str:
        nonce = self._httpd.issue_bootstrap_nonce()
        return f"{self.base_url}/?token={nonce}"

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="AutoClipHTTPServer",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        try:
            if hasattr(self.bus, "shutdown"):
                self.bus.shutdown()
            elif hasattr(self.bus, "_lock") and hasattr(self.bus, "_subscribers"):
                with self.bus._lock:
                    subs = list(self.bus._subscribers)
                for q in subs:
                    try:
                        q.put_nowait(None)
                    except queue.Full:
                        pass
            self._httpd.shutdown()
            self._httpd.close_active_connections()
            self._httpd.server_close()
            if (
                self._thread is not None
                and self._thread.is_alive()
                and threading.current_thread() is not self._thread
            ):
                self._thread.join(timeout=2.0)
        except Exception:
            pass
