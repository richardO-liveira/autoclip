"""Regression test for worker_events.jsonl fallback recovery and cleanup in JobRunner."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

from src.core.config import get_paths
from src.core.database import init_db, reset_engine
from src.gui.job_runner import EventBus, JobRunner


def test_execute_worker_reads_events_file_fallback_before_cleanup(monkeypatch, tmp_path: Path) -> None:
    """JobRunner._execute_worker must process worker_events.jsonl before unlinking it."""
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(tmp_path / "output"))
    reset_engine()
    init_db()

    job_id = "job_wave1_test"
    events_file = get_paths().jobs_dir / job_id / "worker_events.jsonl"

    class _FakeProc:
        def __init__(self, env: dict) -> None:
            self.pid = 99999
            self.stdout = io.StringIO("")  # Simulate dropped stdout protocol lines
            ev_path = Path(env["AUTOCLIP_EVENTS_FILE"])
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            ev_path.write_text(
                json.dumps(
                    {
                        "type": "log",
                        "job_id": job_id,
                        "level": "info",
                        "message": "evento recuperado via fallback",
                        "ts": "2026-11-18T00:00:00Z",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "type": "done",
                        "job_id": job_id,
                        "rendered_count": 2,
                        "ts": "2026-11-18T00:00:01Z",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

        def wait(self) -> int:
            return 0

        def poll(self):
            return 0

    def _fake_popen(*_args, **kwargs):
        return _FakeProc(kwargs["env"])

    monkeypatch.setattr("src.gui.job_runner.subprocess.Popen", _fake_popen)

    runner = JobRunner(EventBus())
    runner._execute_worker(job_id, max_clips=2)

    logs = runner.get_logs(job_id, limit=50)
    messages = [entry["message"] for entry in logs]
    assert "evento recuperado via fallback" in messages
    assert any("2 clipes" in msg for msg in messages)
    assert not events_file.exists()
