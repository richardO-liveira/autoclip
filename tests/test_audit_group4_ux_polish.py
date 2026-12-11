"""Regression tests for Group 4 (UX Polish) audit fixes."""

import http.client
import json
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace

import pytest

from src.core.config import web_dir
from src.core.database import get_session, init_db
from src.core.models import Clip, ClipStatus, Job, JobStatus, PlatformType
from src.gui import api as api_mod
from src.gui import app as app_mod
from src.gui import job_runner as job_runner_mod
from src.gui.job_runner import JobRunner
from src.gui.server import LocalGUIServer
from src.gui.settings_store import AppSettings, save_settings


def _seed_job_and_clip(
    tmp_path: Path,
    *,
    job_id: str = "job_g4_1",
    clip_id: str = "clip_g4_1",
) -> tuple[Path, Path]:
    init_db()
    raw_src = tmp_path / f"{clip_id}_raw.mp4"
    raw_src.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    rendered = tmp_path / f"{clip_id}_out.mp4"
    rendered.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    with get_session() as session:
        if session.get(Job, job_id) is None:
            session.add(
                Job(
                    id=job_id,
                    source_url=str(raw_src),
                    platform=PlatformType.LOCAL,
                    creator_preset_id="default",
                    status=JobStatus.COMPLETED,
                )
            )
        if session.get(Clip, clip_id) is None:
            session.add(
                Clip(
                    id=clip_id,
                    job_id=job_id,
                    start_time=0.0,
                    end_time=12.0,
                    virality_score=88.0,
                    rendered_path=str(rendered),
                    status=ClipStatus.RENDERED,
                )
            )
        session.commit()
    return raw_src, rendered


def _drain_bus(sub) -> list[dict]:
    events = []
    while True:
        try:
            item = sub.get_nowait()
        except Exception:
            break
        if item is not None:
            events.append(item)
    return events


# ---------------------------------------------------------------------------
# Item 4: POST /api/clips/{id}/cancel-rerender & JobRunner.cancel_rerender
# ---------------------------------------------------------------------------


def test_g4_4_cancel_rerender_auth_and_error_codes(tmp_path: Path) -> None:
    _seed_job_and_clip(tmp_path)
    runner = JobRunner()
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        # Unauthenticated -> 401
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("POST", "/api/clips/clip_g4_1/cancel-rerender", body=b"{}")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 401

        # Cookie without X-AutoClip-Token -> 403
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request(
            "POST",
            "/api/clips/clip_g4_1/cancel-rerender",
            body=b"{}",
            headers={"Cookie": f"autoclip_session={server.auth_token}"},
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 403

        headers = {
            "X-AutoClip-Token": server.auth_token,
            "Content-Type": "application/json",
        }

        # Unknown clip -> 404
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("POST", "/api/clips/missing_clip/cancel-rerender", body=b"{}", headers=headers)
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 404
        assert "não encontrado" in body["error"].lower()

        # Existing clip not re-rendering -> 409
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("POST", "/api/clips/clip_g4_1/cancel-rerender", body=b"{}", headers=headers)
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 409
        assert "re-renderização" in body["error"].lower()
    finally:
        server.stop()
        runner.shutdown()


def test_g4_4_cancel_active_rerender_kills_proc_and_emits_cancelled_sse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_job_and_clip(tmp_path)
    runner = JobRunner()
    sub = runner.bus.subscribe()
    server = LocalGUIServer(runner, port=0)
    server.start()

    render_started = threading.Event()
    killed_procs: list[object] = []
    fake_proc = SimpleNamespace(pid=424242)

    class _FakeEngine:
        def __init__(self, **_kwargs) -> None:
            self.on_proc_created = None
            self.cancel_event = None

        def render_clip(self, **kwargs):
            cancel_ev = kwargs.get("cancel_event") or self.cancel_event
            if self.on_proc_created:
                self.on_proc_created(fake_proc)
            render_started.set()
            assert cancel_ev is not None
            assert cancel_ev.wait(timeout=5.0), "cancel_event was not signalled"
            if self.on_proc_created:
                self.on_proc_created(None)
            raise RuntimeError("Render aborted by cancel_event")

    monkeypatch.setattr(job_runner_mod, "VideoRenderEngine", _FakeEngine)
    monkeypatch.setattr(
        job_runner_mod,
        "_kill_process_tree",
        lambda proc: killed_procs.append(proc),
    )

    try:
        headers = {
            "X-AutoClip-Token": server.auth_token,
            "Content-Type": "application/json",
        }
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request(
            "POST",
            "/api/clips/clip_g4_1/rerender",
            body=json.dumps({"layout_mode": "face_tracking_9_16"}),
            headers=headers,
        )
        rr_resp = conn.getresponse()
        rr_resp.read()
        conn.close()
        assert rr_resp.status == 202
        assert render_started.wait(timeout=3.0)
        assert runner.is_clip_rerendering("clip_g4_1") is True

        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("POST", "/api/clips/clip_g4_1/cancel-rerender", body=b"{}", headers=headers)
        cancel_resp = conn.getresponse()
        cancel_body = json.loads(cancel_resp.read().decode("utf-8"))
        conn.close()
        assert cancel_resp.status == 200
        assert cancel_body == {"ok": True, "id": "clip_g4_1", "cancelled": True}

        deadline = time.monotonic() + 3.0
        while runner.is_clip_rerendering("clip_g4_1") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runner.is_clip_rerendering("clip_g4_1") is False
        assert killed_procs == [fake_proc]

        time.sleep(0.05)
        events = _drain_bus(sub)
        names = [e["event"] for e in events]
        assert "clip_rerendering" in names
        assert "clip_rerender_cancelled" in names
        assert "clip_rerender_failed" not in names
        assert "clip_updated" not in names
        cancelled_ev = next(e for e in events if e["event"] == "clip_rerender_cancelled")
        assert cancelled_ev["data"] == {"id": "clip_g4_1", "job_id": "job_g4_1", "cancelled": True}
    finally:
        runner.bus.unsubscribe(sub)
        server.stop()
        runner.shutdown()


def test_g4_4_cancel_queued_rerender_does_not_kill_active_rerender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_job_and_clip(tmp_path, job_id="job_g4_q", clip_id="clip_q_1")
    _seed_job_and_clip(tmp_path, job_id="job_g4_q", clip_id="clip_q_2")
    runner = JobRunner()
    sub = runner.bus.subscribe()

    first_started = threading.Event()
    allow_first_finish = threading.Event()
    rendered_ids: list[str] = []
    killed_procs: list[object] = []
    proc_a = SimpleNamespace(pid=11111)

    class _FakeEngine:
        def __init__(self, **_kwargs) -> None:
            self.on_proc_created = None
            self.cancel_event = None

        def render_clip(self, **kwargs):
            cid = kwargs["clip"].clip_id
            rendered_ids.append(cid)
            if cid == "clip_q_1":
                if self.on_proc_created:
                    self.on_proc_created(proc_a)
                first_started.set()
                assert allow_first_finish.wait(timeout=5.0)
                if self.on_proc_created:
                    self.on_proc_created(None)
            out_path = Path(kwargs["output_path"])
            out_path.write_bytes(b"mp4")
            return SimpleNamespace(output_path=out_path, file_size_bytes=3, metrics={})

    monkeypatch.setattr(job_runner_mod, "VideoRenderEngine", _FakeEngine)
    monkeypatch.setattr(job_runner_mod, "_kill_process_tree", lambda p: killed_procs.append(p))

    try:
        runner.rerender_clip("clip_q_1", {"layout_mode": "face_tracking_9_16"}, api_mod._serialize_clip)
        assert first_started.wait(timeout=3.0)
        runner.rerender_clip("clip_q_2", {"layout_mode": "face_tracking_9_16"}, api_mod._serialize_clip)
        assert runner.is_clip_rerendering("clip_q_2") is True

        assert runner.cancel_rerender("clip_q_2") is True
        assert runner.is_clip_rerendering("clip_q_2") is False
        assert runner.is_clip_rerendering("clip_q_1") is True
        assert killed_procs == []

        allow_first_finish.set()
        deadline = time.monotonic() + 3.0
        while runner.has_active_rerenders() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runner.has_active_rerenders() is False
        assert rendered_ids == ["clip_q_1"]

        events = _drain_bus(sub)
        cancelled_evs = [e for e in events if e["event"] == "clip_rerender_cancelled"]
        assert len(cancelled_evs) == 1
        assert cancelled_evs[0]["data"]["id"] == "clip_q_2"
        assert any(e["event"] == "clip_updated" and e["data"]["id"] == "clip_q_1" for e in events)
    finally:
        allow_first_finish.set()
        runner.bus.unsubscribe(sub)
        runner.shutdown()


# ---------------------------------------------------------------------------
# Item 6: Server-side theme injection into index.html + desktop window bg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("theme", "expected_scheme"),
    [
        ("light", "light"),
        ("dark", "dark"),
        ("system", "light dark"),
    ],
)
def test_g4_6_server_injects_saved_theme_into_index_html(
    theme: str,
    expected_scheme: str,
) -> None:
    save_settings(AppSettings(theme=theme))  # type: ignore[arg-type]
    init_db()
    runner = JobRunner()
    server = LocalGUIServer(runner, port=0)
    server.start()
    try:
        for req_path in ("/", "/index.html"):
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
            conn.request("GET", req_path)
            resp = conn.getresponse()
            html = resp.read().decode("utf-8")
            cache_hdr = resp.getheader("Cache-Control")
            conn.close()
            assert resp.status == 200
            assert cache_hdr == "no-store"
            assert re.search(rf'<html\b[^>]*\bdata-theme="{re.escape(theme)}"', html)
            assert re.search(
                rf'<meta\b[^>]*\bname="color-scheme"[^>]*\bcontent="{re.escape(expected_scheme)}"',
                html,
            )
    finally:
        server.stop()
        runner.shutdown()


def test_g4_6_desktop_window_background_and_private_mode_preserved() -> None:
    assert app_mod._resolve_window_background_color("light") != "#0b0c10"
    assert app_mod._resolve_window_background_color("dark") == "#0b0c10"
    app_py = Path(app_mod.__file__).read_text(encoding="utf-8")
    assert "private_mode=True" in app_py
    assert "_resolve_window_background_color" in app_py


# ---------------------------------------------------------------------------
# Items 1-7: Frontend UX contract assertions
# ---------------------------------------------------------------------------


def test_g4_frontend_ux_polish_contracts() -> None:
    root = web_dir()
    index_html = (root / "index.html").read_text(encoding="utf-8")
    app_css = (root / "css" / "app.css").read_text(encoding="utf-8")
    ui_js = (root / "js" / "ui.js").read_text(encoding="utf-8")
    api_js = (root / "js" / "api.js").read_text(encoding="utf-8")
    store_js = (root / "js" / "store.js").read_text(encoding="utf-8")
    main_js = (root / "js" / "main.js").read_text(encoding="utf-8")
    settings_js = (root / "js" / "views" / "settings.js").read_text(encoding="utf-8")
    presets_js = (root / "js" / "views" / "presets.js").read_text(encoding="utf-8")
    workspace_js = (root / "js" / "views" / "workspace.js").read_text(encoding="utf-8")
    clips_js = (root / "js" / "views" / "clips.js").read_text(encoding="utf-8")

    # Item 1: shared setButtonBusy + spinner CSS + fallback timers
    assert ".btn-spinner" in app_css
    assert "export function setButtonBusy(" in ui_js
    assert "setButtonBusy(submitBtn, true, 'Iniciando…')" in ui_js
    assert "setButtonBusy(saveBtn, true, 'Salvando…')" in ui_js
    assert "setButtonBusy(saveBtn, true, 'Salvando…')" in settings_js
    assert "setButtonBusy(saveBtn, true, 'Salvando…')" in presets_js
    assert "setButtonBusy(btn, true, 'Cancelando…')" in workspace_js
    assert "setButtonBusy(btn, true, 'Retomando…')" in workspace_js
    assert "cancelFallbackTimer" in workspace_js
    assert "resumeFallbackTimer" in workspace_js

    # Item 2: undoable Gemini key removal, coherent badge, password visibility reset
    assert ".badge-warning" in app_css
    assert "Cancelar remoção" in settings_js
    assert "Será removida ao salvar" in settings_js
    assert "resetApiKeyVisibility" in settings_js

    # Item 3: job detail Biblioteca button filters clips view by job param
    assert "#clips/${encodeURIComponent(job.id)}" in workspace_js
    assert "export function renderClips(container, { param = null, isStale = null, signal = null } = {})" in clips_js
    assert "let filterJob = initialParam;" in clips_js

    # Item 4: cancel re-render UI button, API client, SSE handling
    assert 'id="reframe-cancel-btn"' in index_html
    assert "cancelRerenderClip(clipId)" in api_js
    assert "'clip_rerender_cancelled'" in api_js
    assert "case 'clip_rerender_cancelled':" in store_js
    assert "store.on('clip_rerender_cancelled'" in main_js
    assert "reframe-cancel-btn" in ui_js
    assert "clip_rerender_cancelled" in ui_js
    assert "clip_rerender_cancelled" in clips_js
    assert "clip_rerender_cancelled" in workspace_js

    # Item 5: inline validation errors in workspace & subtitles studio controls
    assert 'data-error="ws-source-err"' in workspace_js
    assert 'id="ws-auto-director-card"' in workspace_js
    assert "setFieldError(sourceInput" in workspace_js
    assert 'id="subtitles-studio-form"' in presets_js
    assert 'id="sub-font-size"' in presets_js

    # Item 6: store reads server-injected dataset.theme before localStorage
    assert "document.documentElement?.dataset?.theme" in store_js
    assert "data-theme=" not in index_html

    # Item 7: styled <dialog> confirmDialog replaces window.confirm() in presets leave guard
    assert 'id="confirm-dialog"' in index_html
    assert "export function confirmDialog(" in ui_js
    assert "confirmDialog({" in presets_js
    assert "window.confirm(" not in presets_js
