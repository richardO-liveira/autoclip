"""Global pytest fixtures for the AutoClip automated test suite."""

import os
from pathlib import Path
import tempfile
from typing import Generator
import pytest
from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy import Engine, event

# Bootstrap test-isolated AUTOCLIP_* dirs before src.core.database defines DEFAULT_DB_PATH
_PYTEST_BOOT_DIR = Path(tempfile.mkdtemp(prefix="autoclip_pytest_boot_"))
os.environ.setdefault("AUTOCLIP_APP_DIR", str(_PYTEST_BOOT_DIR / "app"))
os.environ.setdefault("AUTOCLIP_OUTPUT_DIR", str(_PYTEST_BOOT_DIR / "output"))

from src.core.config import discover_ffmpeg
from src.core.database import reset_engine


@pytest.fixture(autouse=True)
def isolate_autoclip_env(tmp_path: Path, monkeypatch):
    """Isolate DB/storage/output paths and prioritize healthy FFmpeg per test."""
    app_dir = tmp_path / "_autoclip_app"
    out_dir = tmp_path / "_autoclip_out"
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(app_dir))
    monkeypatch.setenv("AUTOCLIP_OUTPUT_DIR", str(out_dir))
    for var in ("AUTOCLIP_DATA_DIR", "AUTOCLIP_DB_PATH", "AUTOCLIP_PRESETS_DIR"):
        monkeypatch.delenv(var, raising=False)

    ff_bin, _ = discover_ffmpeg()
    if ff_bin:
        ff_dir = str(Path(ff_bin).parent)
        cur_path = os.environ.get("PATH", "")
        if not cur_path.lower().startswith(ff_dir.lower()):
            monkeypatch.setenv("PATH", f"{ff_dir}{os.pathsep}{cur_path}")

    reset_engine()
    yield
    reset_engine()


@pytest.fixture(autouse=True)
def default_mock_gemini_key(monkeypatch):
    """Ensure tests have GEMINI_API_KEY configured unless overridden per test."""
    if not os.environ.get("GEMINI_API_KEY"):
        monkeypatch.setenv("GEMINI_API_KEY", "AQ.test_mock_gemini_api_key_placeholder")


@pytest.fixture
def db_engine(tmp_path: Path) -> Generator[Engine, None, None]:
    """Creates an isolated temporary SQLite database configured with WAL mode."""
    db_file = tmp_path / "test_autoclip.db"
    engine = create_engine(f"sqlite:///{db_file}", echo=False)

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    from src.core.models import Job, Clip, StorageItem  # noqa: F401
    SQLModel.metadata.create_all(engine)

    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """Provides a transactional database session rolled back after test."""
    with Session(db_engine) as session:
        yield session
