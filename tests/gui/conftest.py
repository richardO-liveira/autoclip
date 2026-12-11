"""Shared isolation fixtures for GUI backend tests."""

import sys
from types import SimpleNamespace

import pytest

from src.core.database import init_db, reset_engine
from src.gui.api import _HEALTH_CACHE


@pytest.fixture
def isolated_app_env(tmp_path, monkeypatch):
    """Isolate filesystem paths, SQLite engine, keyring store, and health cache."""
    app_dir = tmp_path / "app_data"
    out_dir = tmp_path / "videos_out"
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(app_dir))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(out_dir))
    monkeypatch.delenv("AUTOCLIP_STORAGE_DIR", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    vault = {}
    fake_keyring = SimpleNamespace(
        get_password=lambda svc, usr: vault.get((svc, usr)),
        set_password=lambda svc, usr, val: vault.__setitem__((svc, usr), val),
        delete_password=lambda svc, usr: vault.pop((svc, usr), None),
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)

    reset_engine()
    _HEALTH_CACHE["data"] = None
    init_db()
    yield {"app_dir": app_dir, "output_dir": out_dir, "vault": vault}
    reset_engine()
    _HEALTH_CACHE["data"] = None
