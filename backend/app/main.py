import json
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.routes import roles
from app.api.routes import resume, skills, ats
from app.api.routes import mcq_router
from app.api.routes import assessment_router
from app.api.routes import interview_router
from app.api.routes import prs
from app.api.routes import auth_router
from app.core.config import get_allowed_origins, read_env_var
from app.db.database import engine, get_db
from app.db import models  # noqa: F401 — ensures ORM models are registered before create_all
from app.services.prs_service import get_prs_service

# ---------------------------------------------------------------------------
# Global ROLES_DB — loaded ONCE at startup from the enriched dictionary.
# ats_service.py imports this to avoid per-request disk I/O.
# ---------------------------------------------------------------------------
_DATA_DIR = Path(__file__).resolve().parent / "data"
_ROLES_DB_PATH = _DATA_DIR / "enriched_roles_dictionary.json"

try:
    with open(_ROLES_DB_PATH, "r", encoding="utf-8") as _fh:
        ROLES_DB: dict = json.load(_fh)
except Exception as _e:
    import logging
    logging.getLogger(__name__).error("Failed to load ROLES_DB: %s", _e)
    ROLES_DB: dict = {}

_APP_ENV = (read_env_var("APP_ENV", "development") or "development").strip().lower()
_IS_PROD = _APP_ENV == "production"

app = FastAPI(
    title="PlaceBuddy ATS System",
    description="Intelligent Applicant Tracking System backend for the PlaceBuddy placement readiness platform.",
    version="1.0.0",
    docs_url=None if _IS_PROD else "/docs",
    redoc_url=None if _IS_PROD else "/redoc",
)


@app.get("/health", tags=["Health"])
def health_check(db: Session = Depends(get_db)) -> dict:
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}")

# ---------------------------------------------------------------------------
# CORS — allow the React/Vite dev server & deployed origins to call the API
# ---------------------------------------------------------------------------
_allowed_origins, _allow_origin_regex = get_allowed_origins()
_cors_kwargs: dict = {
    "allow_credentials": True,
    "allow_methods": ["*"],
    "allow_headers": ["*"],
}
if _allow_origin_regex:
    _cors_kwargs["allow_origin_regex"] = _allow_origin_regex
else:
    _cors_kwargs["allow_origins"] = _allowed_origins

app.add_middleware(CORSMiddleware, **_cors_kwargs)

# ---------------------------------------------------------------------------
# Database — create all tables on startup + apply idempotent column migrations
# ---------------------------------------------------------------------------
models.Base.metadata.create_all(bind=engine)
models.run_startup_migrations(engine)
get_prs_service()

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(resume.router, prefix="/resume", tags=["Resume"])
app.include_router(skills.router, prefix="/skills", tags=["Skills"])
app.include_router(ats.router, prefix="/ats", tags=["ATS Score"])
app.include_router(roles.router)
app.include_router(mcq_router.router, prefix="/api/mcq", tags=["MCQ Engine"])
app.include_router(assessment_router.router, prefix="/api/assessment", tags=["Assessment Stream"])
app.include_router(interview_router.router, prefix="/api/interview", tags=["Mock Interview"])
app.include_router(prs.router, prefix="/api/prs", tags=["PRS Engine"])
app.include_router(auth_router.router, prefix="/api/auth", tags=["Authentication"])