"""Global pytest fixtures for the AutoClip automated test suite.

Provides session-scoped and function-scoped fixtures:
- Synthetic 1080p stream MP4
- Calibrated audio spike WAV and M4A
- Facecam mock video with trajectory
- Mock transcripts, heatmaps, and signals
- Streamer presets (IShowSpeed)
- SQLite WAL temporary test database session
- ShortsValidator instance
"""

from pathlib import Path
from typing import Generator, List
import pytest
from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy import Engine, event

import os
from src.core.models import (
    CreatorPreset,
    SignalsData,
    TranscriptionData,
    TranscriptionWord,
)

@pytest.fixture(autouse=True)
def default_mock_gemini_key(monkeypatch):
    """Ensure tests have GEMINI_API_KEY configured for client instantiations."""
    if not os.environ.get("GEMINI_API_KEY"):
        monkeypatch.setenv("GEMINI_API_KEY", "AQ.Ab8RN6IGzt9Kg6rkP1ZBkVLlDbVLjQA5StHTg1TtJWdNLNXzYw")

from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream
from tests.fixtures.generate_audio_spikes import generate_audio_spikes
from tests.fixtures.generate_facecam_mock import generate_facecam_mock_video
from tests.fixtures.mock_data import (
    get_mock_heatmap_points,
    get_mock_preset_speed,
    get_mock_signals_data,
    get_mock_transcription_data,
)
from tests.validators.shorts_validator import ShortsValidator


# ============================================================================
# Session-Scoped Synthetic Media Fixtures
# ============================================================================

@pytest.fixture(scope="session")
def session_temp_dir(tmp_path_factory) -> Path:
    """Session-level temporary directory for heavy generated artifacts."""
    return tmp_path_factory.mktemp("session_media")


@pytest.fixture(scope="session")
def synthetic_stream_path(session_temp_dir: Path) -> Path:
    """Generates a 30-second synthetic 1080p stream with facecam and scream spike."""
    stream_file = session_temp_dir / "synthetic_stream_30s.mp4"
    if not stream_file.exists():
        generate_synthetic_stream(
            output_path=stream_file,
            duration=30.0,
            fps=30,
            facecam_box=(1440, 600, 480, 480),
            scream_spikes=[(15.0, 18.0)],  # Scream spike inside 30s window
        )
    return stream_file


@pytest.fixture(scope="session")
def audio_spike_wav_path(session_temp_dir: Path) -> Path:
    """Generates calibrated audio waveform WAV with delta-dB > 15 dB/s."""
    wav_file = session_temp_dir / "audio_spike_standard.wav"
    if not wav_file.exists():
        generate_audio_spikes(
            output_path=wav_file,
            profile="speed_scream_standard",
            format="wav",
        )
    return wav_file


@pytest.fixture(scope="session")
def audio_spike_m4a_path(session_temp_dir: Path) -> Path:
    """Generates calibrated AAC M4A audio file."""
    m4a_file = session_temp_dir / "audio_spike_standard.m4a"
    if not m4a_file.exists():
        generate_audio_spikes(
            output_path=m4a_file,
            profile="speed_scream_standard",
            format="m4a",
        )
    return m4a_file


@pytest.fixture(scope="session")
def facecam_mock_video_path(session_temp_dir: Path) -> Path:
    """Generates 22-second synthetic facecam video for deadzone testing."""
    facecam_file = session_temp_dir / "facecam_mock_22s.mp4"
    if not facecam_file.exists():
        generate_facecam_mock_video(
            output_path=facecam_file,
            fps=30,
        )
    return facecam_file


# ============================================================================
# Data & Preset Fixtures
# ============================================================================

@pytest.fixture
def mock_transcription() -> TranscriptionData:
    """Provides word-level mock transcription data."""
    return get_mock_transcription_data()


@pytest.fixture
def mock_words(mock_transcription: TranscriptionData) -> List[TranscriptionWord]:
    """Provides list of transcribed words."""
    return mock_transcription.words


@pytest.fixture
def mock_heatmap():
    """Provides list of YouTube most-replayed intensity points."""
    return get_mock_heatmap_points()


@pytest.fixture
def mock_signals() -> SignalsData:
    """Provides full normalized multi-modal signals."""
    return get_mock_signals_data()


@pytest.fixture
def speed_preset() -> CreatorPreset:
    """Provides standard IShowSpeed creator profile."""
    return get_mock_preset_speed()


# ============================================================================
# Validator Fixture
# ============================================================================

@pytest.fixture
def validator() -> ShortsValidator:
    """Provides an initialized ShortsValidator instance."""
    return ShortsValidator()


# ============================================================================
# SQLite WAL Database Fixtures
# ============================================================================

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

    # Import SQLModel metadata and create all tables
    from src.core.models import Job, Clip, StorageItem  # Ensure registered
    SQLModel.metadata.create_all(engine)

    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """Provides a transactional database session rolled back after test."""
    with Session(db_engine) as session:
        yield session
