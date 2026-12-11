"""Desktop window launcher, CLI modes (--browser, --self-test, --worker), and single-instance lock."""

import argparse
from contextlib import contextmanager
import importlib
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from pathlib import Path
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import TYPE_CHECKING, Iterator, Optional

from src.core.config import default_app_root, get_paths, resource_dir, web_dir
from src.core.security import sanitized_subprocess_env

if TYPE_CHECKING:
    from src.gui.job_runner import JobRunner

WINDOW_TITLE = "AutoClip"


def _resolve_window_background_color(theme: str) -> str:
    """Resolve initial native WebView2 window background color from saved UI theme."""
    if theme == "light":
        return "#eff1f5"
    if theme == "system" and sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                if int(val) == 1:
                    return "#eff1f5"
        except Exception:
            pass
    return "#0b0c10"


class _NativeBridge:
    """Minimal safe OS dialog bridge exposed to authenticated local UI."""

    def __init__(self, runner: "JobRunner") -> None:
        self.runner = runner
        self.window = None

    def pick_video_file(self) -> Optional[str]:
        if self.window is None:
            return None
        import webview

        result = self.window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=(
                "Vídeos (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.ts;*.m4v)",
                "Todos os arquivos (*.*)",
            ),
        )
        if result and len(result) > 0:
            return str(result[0])
        return None

    def pick_folder(self, initial_dir: str = "") -> Optional[str]:
        if self.window is None:
            return None
        import webview

        start_dir = initial_dir if initial_dir and os.path.isdir(initial_dir) else ""
        result = self.window.create_file_dialog(
            webview.FileDialog.FOLDER,
            directory=start_dir,
        )
        if result and len(result) > 0:
            return str(result[0])
        return None


@contextmanager
def _single_instance_lock() -> Iterator[bool]:
    """Acquire exclusive per-user process lock so only one GUI instance owns SQLite/worker."""
    lock_dir = default_app_root()
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / "app.lock"
    fh = open(lock_file, "a+b")
    locked = False
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError:
                locked = False
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError:
                locked = False

        if locked:
            fh.seek(0)
            fh.truncate()
            fh.write(str(os.getpid()).encode("ascii"))
            fh.flush()
        yield locked
    finally:
        if locked:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _notify_windows(title: str, message: str) -> None:
    """Best-effort desktop balloon notification via PowerShell/WinRT when job completes."""
    if sys.platform != "win32":
        return
    try:
        ps_script = (
            "[void][System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms');"
            "$n = New-Object System.Windows.Forms.NotifyIcon;"
            "$n.Icon = [System.Drawing.SystemIcons]::Information;"
            "$n.Visible = $true;"
            "$n.ShowBalloonTip(4000, $env:AC_NOTIFY_TITLE, $env:AC_NOTIFY_MSG, [System.Windows.Forms.ToolTipIcon]::Info);"
            "Start-Sleep -Milliseconds 4200;"
            "$n.Dispose()"
        )
        env = sanitized_subprocess_env()
        env["AC_NOTIFY_TITLE"] = title
        env["AC_NOTIFY_MSG"] = message
        import subprocess

        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        def _reap_notify() -> None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
            except Exception:
                pass

        threading.Thread(target=_reap_notify, daemon=True, name="AutoClipNotifyReaper").start()
    except Exception:
        pass


def _attach_completion_notifier(runner: "JobRunner") -> None:
    """Listen for job completion events to surface an OS notification when app is minimized."""
    import queue

    sub = runner.bus.subscribe()

    def _loop() -> None:
        try:
            while not getattr(runner, "_stop_requested", False):
                try:
                    ev = sub.get(timeout=2.0)
                except queue.Empty:
                    continue
                except Exception:
                    continue
                if ev is None:
                    break
                if ev.get("event") == "job_completed":
                    data = ev.get("data") or {}
                    _notify_windows(
                        "AutoClip — Clipes concluídos",
                        data.get("message") or "Seus clipes estão prontos!",
                    )
        finally:
            runner.bus.unsubscribe(sub)

    threading.Thread(target=_loop, daemon=True, name="AutoClipNotifier").start()


def _run_self_test() -> int:
    """Headless startup check used to verify packaged EXE & runtime prerequisites."""
    from src.gui.job_runner import EventBus, JobRunner
    from src.gui.server import LocalGUIServer

    required_modules = (
        "faster_whisper",
        "ctranslate2",
        "onnxruntime",
        "soundfile",
        "keyring",
        "av",
        "yt_dlp",
        "google.genai",
    )
    for mod_name in required_modules:
        importlib.import_module(mod_name)

    web_root = web_dir()
    required_web = ("index.html", "css/app.css", "js/main.js", "js/views/workspace.js")
    web_assets_ok = all((web_root / rel).is_file() for rel in required_web)
    if not web_assets_ok:
        raise RuntimeError(f"Assets web ausentes em {web_root}")

    paths = get_paths()
    paths.ensure_dirs()
    runner = JobRunner(EventBus())
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"{server.base_url}/api/health",
            headers={"X-AutoClip-Token": server.auth_token},
        )
        with opener.open(req, timeout=10) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HTTP {resp.status} from /api/health")
            health = json.loads(resp.read().decode("utf-8"))

        req_root = urllib.request.Request(server.base_url)
        with opener.open(req_root, timeout=10) as resp_root:
            if resp_root.status != 200:
                raise RuntimeError(f"Unexpected HTTP {resp_root.status} from /")

        from src.analyzers.face_embedder import FaceEmbedder
        from src.analyzers.face_tracker import UltraFaceDetector, YuNetFaceDetector

        face_model_ok = (paths.models_dir / "version-RFB-320.onnx").is_file() and UltraFaceDetector.get_default().available
        yunet_model_ok = (paths.models_dir / "face_detection_yunet_2023mar.onnx").is_file() and YuNetFaceDetector.get_default().yunet_available
        face_embedder_ok = (paths.models_dir / "mobilefacenet.onnx").is_file() and FaceEmbedder.get_default().onnx_available

        summary = {
            "ok": True,
            "imports_ok": True,
            "web_assets_ok": web_assets_ok,
            "ffmpeg_ok": health.get("ffmpeg_ok"),
            "ffmpeg_path": health.get("ffmpeg_path"),
            "face_model_ok": face_model_ok,
            "yunet_model_ok": yunet_model_ok,
            "face_embedder_ok": face_embedder_ok,
            "hw_encoders": health.get("hw_encoders"),
            "presets_dir": str(paths.builtin_presets_dir),
            "fonts_dir": str(paths.fonts_dir),
            "models_dir": str(paths.models_dir),
            "web_dir": str(web_root),
        }
        payload = json.dumps(summary, ensure_ascii=False, indent=2)
        if sys.stdout is not None:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            print(payload)
        return 0
    finally:
        server.stop()
        runner.shutdown()


def _run_browser_mode(port: int, open_browser: bool, print_url: bool) -> int:
    """Serve the GUI in a local browser tab (development/inspection mode)."""
    with _single_instance_lock() as acquired:
        if not acquired:
            print(
                "O AutoClip já está aberto em outra instância.",
                file=sys.stderr,
            )
            return 1

        from src.gui.job_runner import EventBus, JobRunner
        from src.gui.server import LocalGUIServer

        runner = JobRunner(EventBus())
        runner.start()
        server = LocalGUIServer(runner, port=port)
        server.start()
        try:
            if print_url or not open_browser:
                print(f"AutoClip GUI disponível em: {server.bootstrap_url}", flush=True)
            if open_browser:
                webbrowser.open(server.bootstrap_url)
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            return 0
        finally:
            server.stop()
            runner.shutdown()


def _run_desktop_window(port: int) -> int:
    """Launch native desktop pywebview EdgeChromium window."""
    try:
        import webview
        from webview.dom import DOMEventHandler
    except ImportError as exc:
        print(
            "pywebview não está instalado. Execute 'pip install -e .[gui]' ou abra com --browser.",
            file=sys.stderr,
        )
        return 1

    with _single_instance_lock() as acquired:
        if not acquired:
            if sys.platform == "win32":
                try:
                    import ctypes

                    ctypes.windll.user32.MessageBoxW(
                        None,
                        "O AutoClip já está aberto em outra janela.",
                        "AutoClip",
                        0x40,
                    )
                except Exception:
                    pass
            return 0

        from src.gui.job_runner import EventBus, JobRunner
        from src.gui.server import LocalGUIServer
        from src.gui.settings_store import load_settings

        runner = JobRunner(EventBus())
        runner.start()
        _attach_completion_notifier(runner)
        bridge = _NativeBridge(runner)
        server = LocalGUIServer(runner, port=port, native_bridge=bridge)
        server.start()

        try:
            initial_theme = load_settings().theme
        except Exception:
            initial_theme = "dark"

        icon_candidate = web_dir() / "img" / "icon.ico"
        icon_arg = str(icon_candidate) if icon_candidate.is_file() else None

        window = webview.create_window(
            WINDOW_TITLE,
            url=server.bootstrap_url,
            width=1340,
            height=850,
            min_size=(1024, 680),
            background_color=_resolve_window_background_color(initial_theme),
            text_select=True,
            draggable=False,
            confirm_close=False,
        )
        bridge.window = window

        def on_closing() -> bool:
            has_job = runner.has_active_job()
            has_rerender = runner.has_active_rerenders()
            if not has_job and not has_rerender:
                return True
            if window is None:
                return True
            msg = (
                "Há um vídeo sendo processado no momento. Se você fechar agora, a etapa atual será interrompida (você poderá retomá-la depois).\n\nDeseja realmente sair?"
                if has_job
                else "Há uma re-renderização de clipe em andamento no momento. Se você fechar agora, ela será interrompida.\n\nDeseja realmente sair?"
            )
            return bool(
                window.create_confirmation_dialog(
                    "Processamento em andamento" if not has_job else "Corte em andamento",
                    msg,
                )
            )

        def on_loaded() -> None:
            if window is None:
                return
            try:
                def handle_drop(event: dict) -> None:
                    files = (event.get("dataTransfer") or {}).get("files") or []
                    for f in files:
                        full_path = f.get("pywebviewFullPath")
                        if full_path:
                            runner.bus.publish("file_dropped", {"path": str(full_path)})
                            break

                doc = window.dom.document
                doc.events.dragover += DOMEventHandler(lambda _e: None, prevent_default=True)
                doc.events.drop += DOMEventHandler(handle_drop, prevent_default=True)
            except Exception:
                pass

        if window is not None:
            window.events.closing += on_closing
            window.events.loaded += on_loaded

        try:
            webview.start(icon=icon_arg, private_mode=True)
        finally:
            server.stop()
            runner.shutdown()
        return 0


def main(argv=None) -> int:
    """Main entrypoint for AutoClip Desktop GUI (`autoclip-gui` / `AutoClip.exe`)."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Immediate dispatch for frozen subprocess workers (avoids launching GUI twice)
    if args_list and args_list[0] == "--worker":
        worker_parser = argparse.ArgumentParser(add_help=False)
        worker_parser.add_argument("--worker", required=True)
        worker_parser.add_argument("--max-clips", type=int, default=3)
        wargs, _ = worker_parser.parse_known_args(args_list)
        from src.gui.worker import run_worker

        return run_worker(wargs.worker, max_clips=wargs.max_clips)

    parser = argparse.ArgumentParser(description="AutoClip Desktop Application")
    parser.add_argument("--browser", action="store_true", help="Run HTTP UI for system web browser")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab in --browser mode")
    parser.add_argument("--print-url", action="store_true", help="Print authenticated bootstrap URL")
    parser.add_argument("--port", type=int, default=0, help="Bind local HTTP server to specific port (default random)")
    parser.add_argument("--self-test", action="store_true", help="Run non-interactive startup health check and exit")
    parsed = parser.parse_args(args_list)

    if parsed.self_test:
        return _run_self_test()
    if parsed.browser:
        return _run_browser_mode(parsed.port, open_browser=not parsed.no_open, print_url=parsed.print_url)
    return _run_desktop_window(parsed.port)


if __name__ == "__main__":
    raise SystemExit(main())
