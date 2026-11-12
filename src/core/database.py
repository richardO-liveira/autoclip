"""Database connection, WAL configuration, and session management."""

from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, create_engine

# Default database storage location
DEFAULT_DB_PATH = Path("/home/antigravity/storage/autoclip.db")

# Cached default engine instance
_engine: Optional[Engine] = None


@event.listens_for(Engine, "connect")
def configure_sqlite_connection(dbapi_connection, connection_record):
    """Enforce SQLite WAL mode, foreign keys, busy timeout, and normal sync."""
    cursor = dbapi_connection.cursor()
    try:
        # Enable WAL mode for high concurrency
        cursor.execute("PRAGMA journal_mode=WAL;")
        # Prevent locked database errors during concurrent reads/writes
        cursor.execute("PRAGMA busy_timeout=5000;")
        # NORMAL synchronous mode reduces fsync overhead while remaining safe in WAL
        cursor.execute("PRAGMA synchronous=NORMAL;")
        # Enforce foreign key constraints and cascading deletes
        cursor.execute("PRAGMA foreign_keys=ON;")
    finally:
        cursor.close()


def get_engine(db_url: Optional[str] = None) -> Engine:
    """Retrieve or create a SQLAlchemy/SQLModel Engine with SQLite WAL configuration."""
    global _engine
    connect_args = {"check_same_thread": False, "timeout": 30.0}

    if db_url is not None:
        if db_url.startswith("sqlite"):
            return create_engine(db_url, echo=False, connect_args=connect_args)
        return create_engine(db_url, echo=False)

    if _engine is None:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{DEFAULT_DB_PATH}"
        _engine = create_engine(url, echo=False, connect_args=connect_args)
    return _engine


def init_db(engine_override: Optional[Engine] = None) -> None:
    """Initialize all database tables defined in SQLModel metadata."""
    engine = engine_override or get_engine()
    SQLModel.metadata.create_all(engine)


@contextmanager
def get_session(engine_override: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Provide a transactional database session scope."""
    engine = engine_override or get_engine()
    with Session(engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
