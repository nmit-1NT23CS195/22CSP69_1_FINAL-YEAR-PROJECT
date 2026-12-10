"""
app/api/routes/auth_router.py
=============================
Per-student authentication and profile bootstrap using Python stdlib crypto
(PBKDF2-HMAC-SHA256 password hashing + HMAC-SHA256 signed Bearer tokens).
Zero external native auth dependencies required on Windows or Linux.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import SECRET_KEY
from app.db.database import get_db
from app.db.models import AssessmentEvent, StudentProfile, User

router = APIRouter()

_TOKEN_TTL_SECONDS = 7 * 24 * 3600
_PBKDF2_ITERATIONS = 120_000
_DEMO_EMAIL = "demo.student@nmit.ac.in"
_DEMO_NAME = "Demo Student"


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=255)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=255)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=255)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${dk}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_s, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iter_s),
        ).hex()
        return hmac.compare_digest(dk, expected_hex)
    except Exception:
        return False


def create_signed_token(user: User) -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    now = int(time.time())
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": user.user_id,
                "email": user.email,
                "full_name": user.full_name,
                "iat": now,
                "exp": now + _TOKEN_TTL_SECONDS,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def decode_signed_token(token: str) -> Dict[str, Any]:
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise ValueError("Malformed token")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(
            hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}")


def _user_dict(user: User) -> Dict[str, Any]:
    return {
        "user_id": user.user_id,
        "full_name": user.full_name,
        "email": user.email,
    }


def _ensure_student_profile(db: Session, user_id: str) -> StudentProfile:
    profile = db.query(StudentProfile).filter(StudentProfile.user_id == user_id).first()
    if profile is None:
        profile = StudentProfile(user_id=user_id)
        db.add(profile)
        db.commit()
        db.refresh(profile)
    return profile


@router.post("/register", summary="Register a new student account")
def register_user(payload: RegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    if "@" not in email_norm or "." not in email_norm.split("@")[-1]:
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")

    existing = (
        db.query(User)
        .filter((User.email == email_norm) | (User.user_id == email_norm))
        .first()
    )
    if existing is not None:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    user = User(
        user_id=email_norm,
        full_name=payload.full_name.strip(),
        email=email_norm,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Email already registered")

    _ensure_student_profile(db, user.user_id)
    token = create_signed_token(user)
    return {"token": token, "user": _user_dict(user)}


@router.post("/login", summary="Sign in with student email and password")
def login_user(payload: LoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    user = (
        db.query(User)
        .filter((User.email == email_norm) | (User.user_id == email_norm))
        .first()
    )
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    _ensure_student_profile(db, user.user_id)
    token = create_signed_token(user)
    return {"token": token, "user": _user_dict(user)}


@router.post("/demo", summary="One-click Demo Student login (isolated ephemeral demo user)")
def demo_login(db: Session = Depends(get_db)) -> Dict[str, Any]:
    demo_uid = f"demo_{secrets.token_hex(4)}@demo.placebuddy.local"
    user = User(
        user_id=demo_uid,
        full_name=_DEMO_NAME,
        email=demo_uid,
        password_hash=hash_password(secrets.token_hex(16)),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    _ensure_student_profile(db, user.user_id)
    token = create_signed_token(user)
    return {"token": token, "user": _user_dict(user)}


@router.get("/me", summary="Validate bearer token and hydrate student profile")
def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")

    token = authorization.split(" ", 1)[1].strip()
    claims = decode_signed_token(token)
    uid = str(claims.get("sub") or "").strip().lower()
    if not uid:
        raise HTTPException(status_code=401, detail="Invalid token subject.")

    user = db.query(User).filter(User.user_id == uid).first()
    if user is None:
        raise HTTPException(status_code=401, detail="Account no longer exists.")

    profile = db.query(StudentProfile).filter(StudentProfile.user_id == uid).first()
    event_count = db.query(AssessmentEvent).filter(AssessmentEvent.user_id == uid).count()
    has_profile = bool(
        profile
        and (
            (profile.target_role and profile.target_role.strip())
            or profile.cgpa is not None
            or event_count > 0
        )
    )

    return {
        "user": _user_dict(user),
        "has_profile": has_profile,
        "target_role": profile.target_role if profile else None,
        "cgpa": profile.cgpa if profile else None,
        "cgpa_source": profile.cgpa_source if profile else None,
        "event_count": event_count,
    }
