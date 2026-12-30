"""Supabase PostgreSQL database engine, session management, and health checks.

Uses SQLAlchemy 2.x with Psycopg 3 (`postgresql+psycopg://...`).
Never falls back to SQLite and never exposes credentials in logs or API responses.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Generator, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger("visionlogix.database")

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load root .env once without overwriting environment variables already set
load_dotenv(dotenv_path=ENV_PATH, override=False)

DATABASE_PROVIDER = "Supabase PostgreSQL"

_state_lock = threading.Lock()
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None

_db_status: Dict[str, Any] = {
    "configured": False,
    "connected": False,
    "provider": DATABASE_PROVIDER,
    "app_env": os.getenv("APP_ENV", "development"),
    "tables_initialized": False,
    "last_connected_at": None,
    "last_checked_at": None,
    "last_error": None,
    "host_hint": None,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_database_url(raw_url: str) -> str:
    """Validate and normalize a PostgreSQL DATABASE_URL for SQLAlchemy + Psycopg 3."""
    url = raw_url.strip()
    if not url:
        raise ValueError("DATABASE_URL is empty.")

    lower = url.lower()
    if lower.startswith("sqlite"):
        raise ValueError(
            "SQLite is not permitted for VisionLogix production database. "
            "Configure a Supabase PostgreSQL DATABASE_URL."
        )

    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]

    if not url.startswith("postgresql+psycopg://"):
        raise ValueError(
            "DATABASE_URL must use the PostgreSQL Psycopg 3 scheme "
            "(postgresql+psycopg://...)."
        )

    return url


def _extract_safe_host_hint(url: str) -> Optional[str]:
    """Return a credential-free host indicator (never user/password/query)."""
    try:
        parsed = urlparse(url)
        if not parsed.hostname:
            return None
        # Only expose host domain class, never full private connection details if desired
        host = parsed.hostname
        if "supabase" in host.lower():
            return "supabase-managed-host"
        return host
    except Exception:
        return None


def _sanitize_error(exc: Exception) -> str:
    """Strip any potential credentials or connection URLs from error strings."""
    msg = str(exc)
    raw_url = os.getenv("DATABASE_URL", "")
    if raw_url:
        msg = msg.replace(raw_url, "[REDACTED_DATABASE_URL]")
        try:
            parsed = urlparse(raw_url)
            if parsed.password:
                msg = msg.replace(parsed.password, "[REDACTED]")
            if parsed.username:
                msg = msg.replace(parsed.username, "[REDACTED_USER]")
        except Exception:
            pass
    # Also redact bracketed placeholder/password leaks from malformed URL parse errors
    msg = re.sub(r"\[[^\]]+\]", "[REDACTED]", msg)
    if "does not appear to be an IPv4 or IPv6 address" in msg:
        return "Malformed DATABASE_URL: remove square brackets around the password and URL-encode special characters (e.g. '@' -> '%40')."
    # Keep message concise for status responses and logs
    if len(msg) > 260:
        msg = msg[:257] + "..."
    return msg


def _is_placeholder_url(url: str) -> bool:
    markers = ("YOUR_PASSWORD", "YOUR_HOST", "PROJECT_REF", "CHANGE_ME")
    upper = url.upper()
    return any(m in upper for m in markers)


def _get_configured_url() -> Optional[str]:
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw or _is_placeholder_url(raw):
        return None
    return raw


def _build_engine(normalized_url: str) -> Engine:
    """Create a SQLAlchemy 2.x Engine tuned for Supabase PostgreSQL."""
    parsed = urlparse(normalized_url)
    connect_args: Dict[str, Any] = {
        "connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT_SEC", "5")),
    }
    # Supabase Transaction Pooler (port 6543) does not support persistent prepared statements
    if parsed.port == 6543:
        connect_args["prepare_threshold"] = None

    return create_engine(
        normalized_url,
        pool_pre_ping=True,
        pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE_SEC", "1800")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT_SEC", "10")),
        connect_args=connect_args,
        future=True,
    )


def get_engine() -> Optional[Engine]:
    """Return the active SQLAlchemy engine, or None if DATABASE_URL is missing/invalid."""
    global _engine, _session_factory

    with _state_lock:
        if _engine is not None:
            return _engine

        raw_url = _get_configured_url()
        _db_status["app_env"] = os.getenv("APP_ENV", "development")

        if not raw_url:
            _db_status["configured"] = False
            _db_status["connected"] = False
            _db_status["last_error"] = (
                "DATABASE_URL is not configured in .env. "
                "Provide your Supabase PostgreSQL connection string."
            )
            return None

        try:
            normalized = _normalize_database_url(raw_url)
            _engine = _build_engine(normalized)
            _session_factory = sessionmaker(
                bind=_engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
                class_=Session,
            )
            _db_status["configured"] = True
            _db_status["host_hint"] = _extract_safe_host_hint(normalized)
            _db_status["last_error"] = None
            return _engine
        except Exception as exc:
            safe_err = _sanitize_error(exc)
            _db_status["configured"] = False
            _db_status["connected"] = False
            _db_status["last_error"] = safe_err
            logger.error("Failed to initialize database engine: %s", safe_err)
            return None


def get_session_factory() -> Optional[sessionmaker[Session]]:
    """Return the SQLAlchemy session factory, initializing the engine if needed."""
    if _session_factory is None:
        get_engine()
    return _session_factory


def is_configured() -> bool:
    """Return True if a non-placeholder PostgreSQL DATABASE_URL is present."""
    return _get_configured_url() is not None


def is_available() -> bool:
    """Return True if the last connection check succeeded."""
    with _state_lock:
        return bool(_db_status["connected"])


def reset_engine() -> None:
    """Dispose existing engine and clear cached state (useful for tests or env reloads)."""
    global _engine, _session_factory
    with _state_lock:
        if _engine is not None:
            try:
                _engine.dispose()
            except Exception:
                pass
        _engine = None
        _session_factory = None
        _db_status.update(
            {
                "configured": False,
                "connected": False,
                "app_env": os.getenv("APP_ENV", "development"),
                "tables_initialized": False,
                "last_connected_at": None,
                "last_checked_at": None,
                "last_error": None,
                "host_hint": None,
            }
        )


def dispose_engine() -> None:
    """Safely close all pooled database connections on application shutdown."""
    global _engine, _session_factory
    with _state_lock:
        if _engine is not None:
            try:
                _engine.dispose()
                logger.info("Database connection pool disposed cleanly.")
            except Exception as exc:
                logger.warning("Error disposing database pool: %s", _sanitize_error(exc))
        _engine = None
        _session_factory = None
        _db_status["connected"] = False


def check_connection(update_status: bool = True) -> Dict[str, Any]:
    """Execute a lightweight `SELECT 1` ping against Supabase PostgreSQL."""
    engine = get_engine()
    checked_at = _utcnow().isoformat()

    if engine is None:
        if update_status:
            with _state_lock:
                _db_status["connected"] = False
                _db_status["last_checked_at"] = checked_at
        return get_db_status()

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        if update_status:
            with _state_lock:
                _db_status["connected"] = True
                _db_status["last_connected_at"] = checked_at
                _db_status["last_checked_at"] = checked_at
                _db_status["last_error"] = None
    except Exception as exc:
        safe_err = _sanitize_error(exc)
        if update_status:
            with _state_lock:
                _db_status["connected"] = False
                _db_status["last_checked_at"] = checked_at
                _db_status["last_error"] = safe_err
        logger.warning("Supabase PostgreSQL health check failed: %s", safe_err)

    return get_db_status()


def mark_db_error(exc: Exception) -> None:
    """Record a runtime DB error safely without crashing calling services."""
    safe_err = _sanitize_error(exc)
    with _state_lock:
        _db_status["connected"] = False
        _db_status["last_checked_at"] = _utcnow().isoformat()
        _db_status["last_error"] = safe_err


def mark_db_success() -> None:
    """Record a successful DB operation timestamp."""
    now_iso = _utcnow().isoformat()
    with _state_lock:
        _db_status["connected"] = True
        _db_status["last_connected_at"] = now_iso
        _db_status["last_checked_at"] = now_iso
        _db_status["last_error"] = None


def get_db_status() -> Dict[str, Any]:
    """Return a sanitized snapshot of current database connection status."""
    with _state_lock:
        return dict(_db_status)


def init_db(seed_defaults: bool = True) -> bool:
    """Create all PostgreSQL tables if missing and optionally seed default shelves.

    Returns True on success, False if DB is unconfigured or unavailable.
    Never raises so FastAPI and camera/YOLO loops stay online.
    """
    skip_auto = os.getenv("DB_SKIP_AUTO_CREATE", "false").strip().lower() in ("1", "true", "yes")
    if skip_auto:
        logger.info("DB_SKIP_AUTO_CREATE enabled; skipping automatic table creation.")
        return False

    engine = get_engine()
    if engine is None:
        logger.warning(
            "Supabase PostgreSQL is not configured (DATABASE_URL missing). "
            "VisionLogix will continue running without database persistence."
        )
        return False

    try:
        # Import models so SQLAlchemy metadata contains all 8 tables
        from src.models import Base  # noqa: F401

        Base.metadata.create_all(bind=engine)
        mark_db_success()
        with _state_lock:
            _db_status["tables_initialized"] = True
        logger.info("Supabase PostgreSQL tables verified/initialized successfully.")

        if seed_defaults:
            _seed_default_shelves()

        return True
    except (SQLAlchemyError, OSError, Exception) as exc:
        mark_db_error(exc)
        logger.error(
            "Failed to initialize Supabase PostgreSQL tables: %s. "
            "Camera and YOLO inference remain unaffected.",
            _sanitize_error(exc),
        )
        return False


def _seed_default_shelves() -> None:
    """Ensure the 6 baseline 3D virtual warehouse shelves exist without overwriting live data."""
    default_shelves = [
        {"shelf_code": "A-101", "position_x": -3.0, "position_y": 0.6, "position_z": -1.5, "capacity": 35000.0, "occupied_volume": 22750.0, "status": "occupied"},
        {"shelf_code": "A-102", "position_x": -3.0, "position_y": 1.8, "position_z": -1.5, "capacity": 45000.0, "occupied_volume": 9000.0, "status": "available"},
        {"shelf_code": "B-201", "position_x": 0.0, "position_y": 0.6, "position_z": -1.5, "capacity": 60000.0, "occupied_volume": 6000.0, "status": "available"},
        {"shelf_code": "B-202", "position_x": 0.0, "position_y": 1.8, "position_z": -1.5, "capacity": 60000.0, "occupied_volume": 27000.0, "status": "available"},
        {"shelf_code": "C-301", "position_x": 3.0, "position_y": 0.6, "position_z": -1.5, "capacity": 120000.0, "occupied_volume": 36000.0, "status": "available"},
        {"shelf_code": "C-302", "position_x": 3.0, "position_y": 1.8, "position_z": -1.5, "capacity": 120000.0, "occupied_volume": 0.0, "status": "available"},
    ]

    try:
        from src.repositories.warehouse_repo import WarehouseRepository

        with session_scope() as session:
            if session is None:
                return
            repo = WarehouseRepository(session)
            repo.ensure_shelves_exist(default_shelves)
    except Exception as exc:
        logger.warning("Could not seed default shelves: %s", _sanitize_error(exc))


@contextmanager
def session_scope() -> Generator[Optional[Session], None, None]:
    """Transactional context manager for background services and repositories.

    Yields None if the database is not configured, allowing callers to skip safely.
    """
    factory = get_session_factory()
    if factory is None:
        yield None
        return

    session = factory()
    try:
        yield session
        session.commit()
        mark_db_success()
    except Exception as exc:
        try:
            session.rollback()
        except Exception:
            pass
        if isinstance(exc, (SQLAlchemyError, OSError)):
            mark_db_error(exc)
        raise
    finally:
        session.close()


def get_db() -> Generator[Optional[Session], None, None]:
    """FastAPI dependency yielding a database session with guaranteed cleanup."""
    factory = get_session_factory()
    if factory is None:
        yield None
        return

    session = factory()
    try:
        yield session
    except Exception as exc:
        try:
            session.rollback()
        except Exception:
            pass
        if isinstance(exc, (SQLAlchemyError, OSError)):
            mark_db_error(exc)
        raise
    finally:
        session.close()
