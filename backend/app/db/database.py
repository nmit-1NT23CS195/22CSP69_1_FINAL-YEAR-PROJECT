"""
database.py
===========
SQLAlchemy engine + session factory for the PlaceBuddy PostgreSQL database.
"""

import os
import logging
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

logger = logging.getLogger(__name__)


def _read_env_var(key: str, default: str | None = None) -> str | None:
    """Read a variable from os.environ or fallback to backend/app/.env."""
    value = os.environ.get(key)
    if value is not None and value != "":
        return value

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(f"{key}="):
                    raw = line.split("=", 1)[1].strip()
                    if (raw.startswith('"') and raw.endswith('"')) or (
                        raw.startswith("'") and raw.endswith("'")
                    ):
                        raw = raw[1:-1]
                    return raw
    return default


def _read_int_env(key: str, default: int) -> int:
    raw = _read_env_var(key)
    if raw is None:
        return default
    try:
        val = int(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


DATABASE_URL: str = _read_env_var("DATABASE_URL", "") or ""

if not DATABASE_URL:
    logger.error(
        "DATABASE_URL is not set. Add it to backend/app/.env.\n"
        "Example: DATABASE_URL=postgresql://postgres:password@localhost:5432/placebuddy_db"
    )

DB_POOL_SIZE: int = _read_int_env("DB_POOL_SIZE", 3)
DB_MAX_OVERFLOW: int = _read_int_env("DB_MAX_OVERFLOW", 5)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=False,
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=DB_POOL_SIZE,
        max_overflow=DB_MAX_OVERFLOW,
        echo=False,
    )

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


def get_db():
    """Yield one independent DB session per FastAPI request and guarantee close."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
