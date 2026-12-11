"""Integration tests for LocalGUIServer HTTP routes, auth, CSP, Range 206, SSE, and frames."""

import json
import subprocess
import urllib.error
import urllib.request

from src.core.config import discover_ffmpeg
from src.core.database import get_session
from src.core.models import (
    Clip,
    ClipStatus,
    Job,
    JobStatus,
    PlatformType,
)
from src.gui.job_runner import EventBus, JobRunner
from src.gui.server import LocalGUIServer


def _http(url, *, method="GET", headers=None, data=None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_server_auth_headers_api_presets_and_desktop_assets(isolated_app_env, monkeypatch):
    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        # Unauthenticated API call fails with 401
        st, _, _ = _http(f"{srv.base_url}/api/bootstrap")
        assert st == 401

        # Foreign Origin mutation fails with 403
        st_orig, _, _ = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**tok_hdr, "Origin": "https://evil.example", "Content-Type": "application/json"},
            data=b"{}",
        )
        assert st_orig == 403

        # Static entry serves CSP and HTML
        st_root, hdr_root, html_bytes = _http(f"{srv.base_url}/")
        assert st_root == 200
        assert "Content-Security-Policy" in hdr_root
        assert b"AutoClip" in html_bytes

        # Bootstrap succeeds with token
        st_boot, _, raw_boot = _http(f"{srv.base_url}/api/bootstrap", headers=tok_hdr)
        assert st_boot == 200
        boot = json.loads(raw_boot.decode("utf-8"))
        assert "health" in boot and "presets" in boot and "settings" in boot
        preset_ids = [p["creator_id"] for p in boot["presets"]]
        assert preset_ids[0] == "default"
        assert "ishowspeed" not in preset_ids
        assert all(p.get("description") and p.get("content_type") in ("video", "live") for p in boot["presets"])

        # Preset create -> read -> delete lifecycle
        new_preset = json.dumps(
            {
                "creator_id": "api_preset_test",
                "name": "API Preset",
                "description": "Preset de teste para vídeos normais.",
                "content_type": "video",
                "layout_mode": "split_screen_preset",
                "camera_crop": {"x": 1441, "y": 601, "width": 481, "height": 321},
            }
        ).encode("utf-8")
        st_create, _, raw_create = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**tok_hdr, "Content-Type": "application/json"},
            data=new_preset,
        )
        assert st_create == 201
        created = json.loads(raw_create.decode("utf-8"))
        assert created["content_type"] == "video"
        assert created["description"] == "Preset de teste para vídeos normais."
        # Crops normalized to even integers
        assert created["camera_crop"]["x"] % 2 == 0
        assert created["camera_crop"]["width"] % 2 == 0

        st_del, _, _ = _http(
            f"{srv.base_url}/api/presets/api_preset_test",
            method="DELETE",
            headers=tok_hdr,
        )
        assert st_del == 200

        # Desktop SPA assets load cleanly
        st_ws, _, ws_bytes = _http(f"{srv.base_url}/js/views/workspace.js")
        assert st_ws == 200
        assert b"renderWorkspace" in ws_bytes

        st_ico, hdr_ico, ico_bytes = _http(f"{srv.base_url}/img/icon.svg")
        assert st_ico == 200
        assert "image/svg+xml" in hdr_ico.get("Content-Type", "")
        assert b"<svg" in ico_bytes

        st_font, hdr_font, font_bytes = _http(
            f"{srv.base_url}/fonts/PlusJakartaSans-Variable.woff2"
        )
        assert st_font == 200
        assert "font/woff2" in hdr_font.get("Content-Type", "")
        assert font_bytes.startswith(b"wOF2")

        # /api/health reports ready=True with FFmpeg even without Gemini API key
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setattr("src.gui.api.get_gemini_api_key", lambda: None)
        st_health, _, raw_health = _http(f"{srv.base_url}/api/health?refresh=1", headers=tok_hdr)
        assert st_health == 200
        health = json.loads(raw_health.decode("utf-8"))
        assert health["ffmpeg_ok"] is True
        assert health["ffprobe_ok"] is True
        assert health["gemini_ready"] is False
        assert health["ready"] is True
    finally:
        srv.stop()
        runner.shutdown()


def test_server_range_206_clips_poster_and_capture_frame(isolated_app_env, tmp_path):
    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    sample_mp4 = tmp_path / "clip_sample.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=640x360:rate=25",
            "-t", "2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    with get_session() as session:
        session.add(
            Job(
                id="job_media_1",
                source_url=str(sample_mp4),
                platform=PlatformType.LOCAL,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id="clip_media_1",
                job_id="job_media_1",
                start_time=0.0,
                end_time=2.0,
                virality_score=95.0,
                title_overlay="CLIQUE INCRÍVEL",
                caption_text="Teste",
                hashtags='["#shorts"]',
                rendered_path=str(sample_mp4),
                file_size_bytes=sample_mp4.stat().st_size,
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())
    runner.start()
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        tok_hdr = {"X-AutoClip-Token": srv.auth_token}

        # HTTP Range 206 video streaming
        st_rng, hdr_rng, body_rng = _http(
            f"{srv.base_url}/media/clip/clip_media_1",
            headers={**tok_hdr, "Range": "bytes=0-1023"},
        )
        assert st_rng == 206
        assert hdr_rng.get("Accept-Ranges") == "bytes"
        assert hdr_rng.get("Content-Range", "").startswith("bytes 0-1023/")
        assert len(body_rng) == 1024

        # Invalid Range returns 416
        st_416, _, _ = _http(
            f"{srv.base_url}/media/clip/clip_media_1",
            headers={**tok_hdr, "Range": "bytes=99999999-999999999"},
        )
        assert st_416 == 416

        # Cached poster JPEG
        st_post, hdr_post, body_post = _http(
            f"{srv.base_url}/media/poster/clip_media_1",
            headers=tok_hdr,
        )
        assert st_post == 200
        assert hdr_post.get("Content-Type") == "image/jpeg"
        assert body_post[:2] == b"\xff\xd8"

        # Capture frame via job:ID
        st_cap, _, body_cap = _http(
            f"{srv.base_url}/api/frames/capture",
            method="POST",
            headers={**tok_hdr, "Content-Type": "application/json"},
            data=json.dumps({"source": "job:job_media_1", "timestamp": 0.5}).encode("utf-8"),
        )
        assert st_cap == 200
        assert body_cap[:2] == b"\xff\xd8"

        # PATCH clip status and editable metadata
        st_patch, _, raw_patch = _http(
            f"{srv.base_url}/api/clips/clip_media_1",
            method="PATCH",
            headers={**tok_hdr, "Content-Type": "application/json"},
            data=json.dumps({
                "status": "APPROVED",
                "title_overlay": "Hook Atualizado",
                "caption_text": "Legenda editada no player",
            }).encode("utf-8"),
        )
        assert st_patch == 200
        patched_clip = json.loads(raw_patch.decode("utf-8"))
        assert patched_clip["status"] == "APPROVED"
        assert patched_clip["title_overlay"] == "Hook Atualizado"
        assert patched_clip["caption_text"] == "Legenda editada no player"

        # SSE stream delivers snapshot
        req_sse = urllib.request.Request(f"{srv.base_url}/events", headers=tok_hdr)
        with urllib.request.urlopen(req_sse, timeout=5) as sse_resp:
            assert sse_resp.status == 200
            buf = ""
            for _ in range(8):
                buf += sse_resp.read1(1024).decode("utf-8", errors="replace")
                if "event: snapshot" in buf:
                    break
            assert "event: snapshot" in buf

        # Active job deletion returns HTTP 409 conflict
        with runner._lock:
            runner._active_job_id = "job_media_1"
        try:
            st_conflict, _, _ = _http(
                f"{srv.base_url}/api/jobs/job_media_1",
                method="DELETE",
                headers=tok_hdr,
            )
            assert st_conflict == 409
        finally:
            with runner._lock:
                runner._active_job_id = None

        # Delete completed job with delete_clips=1 returns HTTP 200 and cleans MP4 + DB
        st_del, _, raw_del = _http(
            f"{srv.base_url}/api/jobs/job_media_1?delete_clips=1",
            method="DELETE",
            headers=tok_hdr,
        )
        assert st_del == 200
        assert json.loads(raw_del.decode("utf-8"))["ok"] is True
        assert not sample_mp4.exists()

        _, _, raw_jobs = _http(f"{srv.base_url}/api/jobs", headers=tok_hdr)
        assert all(j["id"] != "job_media_1" for j in json.loads(raw_jobs.decode("utf-8"))["jobs"])
    finally:
        srv.stop()
        runner.shutdown()


def test_server_single_use_bootstrap_nonce_csrf_nan_cancel_and_416_headers(isolated_app_env, tmp_path):
    import http.client
    from urllib.parse import urlparse

    ffmpeg_bin, _ = discover_ffmpeg()
    assert ffmpeg_bin

    sample_mp4 = tmp_path / "clip_416.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=320x180:rate=25",
            "-t", "1",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    with get_session() as session:
        session.add(
            Job(
                id="job_done_cancel",
                source_url=str(sample_mp4),
                platform=PlatformType.LOCAL,
                creator_preset_id="default",
                status=JobStatus.COMPLETED,
            )
        )
        session.add(
            Clip(
                id="clip_416_1",
                job_id="job_done_cancel",
                start_time=0.0,
                end_time=1.0,
                virality_score=80.0,
                rendered_path=str(sample_mp4),
                file_size_bytes=sample_mp4.stat().st_size,
                status=ClipStatus.RENDERED,
            )
        )
        session.commit()

    runner = JobRunner(EventBus())
    srv = LocalGUIServer(runner, port=0)
    srv.start()
    try:
        # 1. Bootstrap URL issues single-use nonce -> 302 Set-Cookie, replay -> 401, raw auth_token -> 401
        boot_url = srv.bootstrap_url
        parsed_boot = urlparse(boot_url)
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.request("GET", f"{parsed_boot.path}?{parsed_boot.query}")
            r1 = conn.getresponse()
            r1.read()
            assert r1.status == 302
            assert (r1.getheader("Cache-Control") or "").lower() == "no-store"
            set_cookie = r1.getheader("Set-Cookie") or ""
            assert f"autoclip_session={srv.auth_token}" in set_cookie
        finally:
            conn.close()

        st_replay, _, _ = _http(boot_url)
        assert st_replay == 401

        st_raw_tok, _, _ = _http(f"{srv.base_url}/?token={srv.auth_token}")
        assert st_raw_tok == 401

        # 2. Cookie alone works for GET /api/bootstrap (exposing csrf_token) but fails 403 on mutations
        cookie_hdr = {"Cookie": f"autoclip_session={srv.auth_token}"}
        st_boot, _, raw_boot = _http(f"{srv.base_url}/api/bootstrap", headers=cookie_hdr)
        assert st_boot == 200
        assert json.loads(raw_boot.decode("utf-8"))["csrf_token"] == srv.auth_token

        st_csrf_block, _, _ = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**cookie_hdr, "Content-Type": "application/json"},
            data=b'{"creator_id":"blocked","name":"Blocked"}',
        )
        assert st_csrf_block == 403

        st_csrf_wrong, _, _ = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers={**cookie_hdr, "X-AutoClip-Token": "wrong", "Content-Type": "application/json"},
            data=b'{"creator_id":"blocked","name":"Blocked"}',
        )
        assert st_csrf_wrong == 401

        # 3. Non-finite JSON constants (NaN/Infinity) rejected with 400 at HTTP layer
        tok_hdr = {"X-AutoClip-Token": srv.auth_token, "Content-Type": "application/json"}
        st_nan, _, _ = _http(
            f"{srv.base_url}/api/presets",
            method="POST",
            headers=tok_hdr,
            data=b'{"creator_id":"nan_http","name":"NaN","min_virality_score":NaN}',
        )
        assert st_nan == 400

        # 4. /cancel on nonexistent job -> 404; on completed (non-active) job -> 409
        st_c404, _, _ = _http(
            f"{srv.base_url}/api/jobs/job_does_not_exist/cancel",
            method="POST",
            headers=tok_hdr,
            data=b"{}",
        )
        assert st_c404 == 404

        st_c409, _, _ = _http(
            f"{srv.base_url}/api/jobs/job_done_cancel/cancel",
            method="POST",
            headers=tok_hdr,
            data=b"{}",
        )
        assert st_c409 == 409

        # 5. 416 Range response still includes security headers
        st_416, hdr_416, _ = _http(
            f"{srv.base_url}/media/clip/clip_416_1",
            headers={"X-AutoClip-Token": srv.auth_token, "Range": "bytes=9999999-99999999"},
        )
        assert st_416 == 416
        lower_hdrs = {k.lower(): v for k, v in hdr_416.items()}
        assert "content-security-policy" in lower_hdrs
        assert lower_hdrs.get("x-content-type-options") == "nosniff"
        assert lower_hdrs.get("referrer-policy") == "no-referrer"
    finally:
        srv.stop()
        runner.shutdown()
