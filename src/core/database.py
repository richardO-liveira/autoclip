"""Database connection, WAL configuration, and session management."""

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Generator, Optional
import weakref

from sqlalchemy import Engine, event
from sqlalchemy.engine import URL
from sqlmodel import Session, SQLModel, create_engine

from src.core.config import get_paths

# Default database storage location
DEFAULT_DB_PATH = get_paths().db_path
_INITIAL_DEFAULT_DB_PATH = DEFAULT_DB_PATH

# Cached default engine instance and initialization lock
_engine: Optional[Engine] = None
_url_engines: dict[str, Engine] = {}
_engine_lock = threading.RLock()
_INITIALIZED_ENGINES: weakref.WeakSet[Engine] = weakref.WeakSet()


@event.listens_for(Engine, "connect")
def configure_sqlite_connection(dbapi_connection, connection_record):
    """Enforce SQLite WAL mode, foreign keys, busy timeout, and normal sync."""
    mod_name = getattr(type(dbapi_connection), "__module__", "")
    if "sqlite" not in mod_name.lower():
        return
    dbapi_connection.isolation_level = None
    cursor = dbapi_connection.cursor()
    try:
        # Apply busy_timeout first so WAL mode negotiation respects the lock wait
        cursor.execute("PRAGMA busy_timeout=30000;")
        # Enable WAL mode for high concurrency
        cursor.execute("PRAGMA journal_mode=WAL;")
        # NORMAL synchronous mode reduces fsync overhead while remaining safe in WAL
        cursor.execute("PRAGMA synchronous=NORMAL;")
        # Enforce foreign key constraints and cascading deletes
        cursor.execute("PRAGMA foreign_keys=ON;")
    finally:
        cursor.close()


@event.listens_for(Engine, "begin")
def _begin_sqlite_transaction(conn):
    """Emit explicit BEGIN for pysqlite connections so SAVEPOINTs remain transactional."""
    if conn.dialect.name != "sqlite":
        return
    if conn.get_execution_options().get("sqlite_begin_immediate"):
        conn.exec_driver_sql("BEGIN IMMEDIATE")
    else:
        conn.exec_driver_sql("BEGIN")


def reset_engine() -> None:
    """Dispose and clear the cached default SQLAlchemy engine."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
            _engine = None
        for eng in _url_engines.values():
            eng.dispose()
        _url_engines.clear()
        _INITIALIZED_ENGINES.clear()


def get_engine(db_url: Optional[str] = None) -> Engine:
    """Retrieve or create a SQLAlchemy/SQLModel Engine with SQLite WAL configuration."""
    global _engine
    connect_args = {"check_same_thread": False, "timeout": 30.0}

    if db_url is not None:
        with _engine_lock:
            cached = _url_engines.get(db_url)
            if cached is None:
                if db_url.startswith("sqlite"):
                    cached = create_engine(db_url, echo=False, connect_args=connect_args)
                else:
                    cached = create_engine(db_url, echo=False)
                _url_engines[db_url] = cached
            return cached

    with _engine_lock:
        if _engine is None:
            target_db = (
                DEFAULT_DB_PATH
                if DEFAULT_DB_PATH != _INITIAL_DEFAULT_DB_PATH
                else get_paths().db_path
            )
            target_db.parent.mkdir(parents=True, exist_ok=True)
            url = URL.create(drivername="sqlite", database=str(target_db))
            _engine = create_engine(url, echo=False, connect_args=connect_args)
        return _engine


_CLIPS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cold_open_start", "REAL"),
    ("cold_open_end", "REAL"),
    ("raw_offset", "REAL DEFAULT 0.0"),
    ("render_override_json", "TEXT"),
    ("render_meta_json", "TEXT"),
)


def _migrate_clips_columns(engine: Engine) -> None:
    """Idempotently add newly introduced columns onto existing SQLite clips tables."""
    if engine.dialect.name != "sqlite":
        return

    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    with engine.connect().execution_options(sqlite_begin_immediate=True) as conn:
        with conn.begin():
            rows = conn.execute(text("PRAGMA table_info(clips)")).fetchall()
            if not rows:
                return
            existing = {str(row[1]) for row in rows}
            for col_name, col_def in _CLIPS_MIGRATION_COLUMNS:
                if col_name not in existing:
                    try:
                        conn.execute(text(f"ALTER TABLE clips ADD COLUMN {col_name} {col_def}"))
                    except OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise


def init_db(engine_override: Optional[Engine] = None) -> None:
    """Initialize all database tables defined in SQLModel metadata."""
    import src.core.models  # noqa: F401

    with _engine_lock:
        engine = engine_override or get_engine()
        if engine in _INITIALIZED_ENGINES:
            return
        SQLModel.metadata.create_all(engine)
        _migrate_clips_columns(engine)
        _INITIALIZED_ENGINES.add(engine)


@contextmanager
def get_session(engine_override: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Provide a transactional database session scope."""
    engine = engine_override or get_engine()
    with Session(engine, expire_on_commit=False) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


@contextmanager
def get_readonly_session(engine_override: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Provide a read-only database session scope that does not issue an implicit commit."""
    engine = engine_override or get_engine()
    with Session(engine, expire_on_commit=False) as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise
