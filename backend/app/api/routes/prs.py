"""
app/api/routes/prs.py
=====================
Placement Readiness Score (PRS) API Endpoints.

Routes (mounted under /api/prs):
    GET  /api/prs/profile  — fetch StudentProfile (CGPA, cgpa_source, target_role)
    POST /api/prs/profile  — upsert user-confirmed CGPA (0.0–10.0) & target_role
    GET  /api/prs/compute  — compute live PRS (cold-start heuristic or hybrid ML)
    GET  /api/prs/history  — fetch chronological PRSHistory snapshots for sparkline
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import PRSHistory, StudentProfile
from app.services.prs_service import get_prs_service

router = APIRouter()


class StudentProfileUpdateRequest(BaseModel):
    user_id: str = Field(default="default_user")
    cgpa: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    target_role: Optional[str] = Field(default=None)

    @field_validator("user_id")
    @classmethod
    def _clean_user_id(cls, v: str) -> str:
        cleaned = (v or "default_user").strip()
        return cleaned or "default_user"


def _profile_to_dict(user_id: str, profile: Optional[StudentProfile]) -> dict:
    if profile is None:
        return {
            "user_id": user_id,
            "cgpa": None,
            "normalized_cgpa": None,
            "cgpa_source": None,
            "target_role": None,
            "updated_at": None,
        }
    return {
        "user_id": profile.user_id,
        "cgpa": profile.cgpa,
        "normalized_cgpa": profile.normalized_cgpa,
        "cgpa_source": profile.cgpa_source,
        "target_role": profile.target_role,
        "updated_at": profile.updated_at.isoformat() if profile.updated_at else None,
    }


@router.get("/profile", summary="Get StudentProfile CGPA and target role")
def get_prs_profile(
    user_id: str = Query(default="default_user"),
    db: Session = Depends(get_db),
) -> dict:
    norm_user = (user_id or "default_user").strip() or "default_user"
    profile = db.query(StudentProfile).filter(StudentProfile.user_id == norm_user).first()
    return _profile_to_dict(norm_user, profile)


@router.post("/profile", summary="Update StudentProfile CGPA (0–10) and target role")
def update_prs_profile(
    payload: StudentProfileUpdateRequest,
    db: Session = Depends(get_db),
) -> dict:
    norm_user = payload.user_id
    role_clean = payload.target_role.strip() if payload.target_role and payload.target_role.strip() else None

    if payload.cgpa is not None and not (0.0 <= payload.cgpa <= 10.0):
        raise HTTPException(status_code=422, detail="cgpa must be between 0.0 and 10.0.")

    profile = db.query(StudentProfile).filter(StudentProfile.user_id == norm_user).first()
    if profile is None:
        profile = StudentProfile(
            user_id=norm_user,
            cgpa=round(float(payload.cgpa), 2) if payload.cgpa is not None else None,
            normalized_cgpa=round(float(payload.cgpa) / 10.0, 4) if payload.cgpa is not None else None,
            cgpa_source="user" if payload.cgpa is not None else None,
            target_role=role_clean,
        )
        db.add(profile)
    else:
        if payload.cgpa is not None:
            profile.cgpa = round(float(payload.cgpa), 2)
            profile.normalized_cgpa = round(float(payload.cgpa) / 10.0, 4)
            profile.cgpa_source = "user"
        if role_clean is not None:
            profile.target_role = role_clean

    db.commit()
    db.refresh(profile)
    return _profile_to_dict(norm_user, profile)


@router.get("/compute", summary="Compute current Placement Readiness Score")
def compute_prs(
    user_id: str = Query(default="default_user"),
    persist: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    prs_service = get_prs_service()
    return prs_service.compute_prs(db=db, user_id=user_id, persist=persist)


@router.get("/history", summary="Fetch chronological PRSHistory snapshots")
def get_prs_history(
    user_id: str = Query(default="default_user"),
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[dict]:
    norm_user = (user_id or "default_user").strip() or "default_user"
    rows = (
        db.query(PRSHistory)
        .filter(PRSHistory.user_id == norm_user)
        .order_by(PRSHistory.created_at.desc(), PRSHistory.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()  # chronological ascending order for sparkline rendering
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "prs_score": round(float(r.prs_score), 2),
            "stage": r.stage or "final",
            "mode": r.mode,
            "alpha_used": r.alpha_used,
            "xgb_prob": r.xgb_prob,
            "lstm_prob": r.lstm_prob,
            "feature_vector": r.feature_vector_json,
            "attributions": r.attributions_json,
            "weakest_module": r.weakest_module,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
