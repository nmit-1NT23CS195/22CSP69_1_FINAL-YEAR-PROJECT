"""
app/core/config.py
==================
Centralized environment configuration for PlaceBuddy backend.
Reads from os.environ first, falling back to backend/app/.env.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

_DEFAULT_DEV_SECRET = "placebuddy-dev-secret-key-2026-nmit"

_DEFAULT_ORIGINS = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:5174,"
    "http://127.0.0.1:5174,"
    "http://localhost:5175,"
    "http://127.0.0.1:5175,"
    "http://localhost:3000"
)


def read_env_var(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read an env var from process environment or backend/app/.env."""
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    if _ENV_PATH.exists():
        with open(_ENV_PATH, "r", encoding="utf-8") as fh:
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


APP_ENV: str = (read_env_var("APP_ENV", os.getenv("APP_ENV", "development")) or "development").strip().lower()
_raw_secret = read_env_var("SECRET_KEY")

if APP_ENV == "production":
    if not _raw_secret or len(_raw_secret) < 32 or _raw_secret == _DEFAULT_DEV_SECRET:
        raise RuntimeError(
            "Invalid SECRET_KEY for production (APP_ENV=production): SECRET_KEY must be set, "
            "at least 32 characters long, and must not equal the development default."
        )

SECRET_KEY: str = _raw_secret or _DEFAULT_DEV_SECRET


def get_allowed_origins() -> Tuple[List[str], Optional[str]]:
    """
    Parse ALLOWED_ORIGINS into (allow_origins, allow_origin_regex).
    When ALLOWED_ORIGINS == '*', enables allow_origin_regex='.*' so
    allow_credentials=True remains valid across deployed frontends.
    """
    raw = (read_env_var("ALLOWED_ORIGINS", _DEFAULT_ORIGINS) or _DEFAULT_ORIGINS).strip()
    if raw == "*":
        return ([], ".*")
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return (origins or ["http://localhost:5173", "http://127.0.0.1:5173"], None)
