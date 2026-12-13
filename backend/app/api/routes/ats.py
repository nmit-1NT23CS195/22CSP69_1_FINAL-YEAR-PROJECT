"""
ats.py
======
ATS scoring endpoint.

Accepts multipart/form-data with:
    - resume    : UploadFile  (required) — the candidate's resume (PDF / DOCX / TXT)
    - jd_text   : str         (optional) — raw job description pasted by the user
    - role      : str         (optional) — job role name for role-based skill lookup

Priority for JD source (handled inside run_pipeline):
    jd_bytes (file) > jd_text (raw text) > role (lookup)
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import Any, Dict, List, Optional

from app.core.security import get_current_user_id
from app.core.uploads import MAX_RESUME_BYTES, read_upload_with_limit
from app.db.database import get_db
from app.db.models import ATSAnalysisHistory
from app.services.ats_service import run_pipeline, run_core_pipeline, run_deep_pipeline
from app.services.prs_service import record_ats_telemetry_and_cgpa
from app.services.resume_service import extract_text
from app.api.schemas import ATSAnalysisResponse

router = APIRouter()

_SENTINEL_VALUES = {"", "string", "null", "none", "undefined"}


class DeepAnalysisRequest(BaseModel):
    """JSON payload for the /score/deep endpoint."""
    resume_text: str = ""
    jd_text: str = ""          # Optional when job_role is provided
    job_role: Optional[str] = None
    skill_matrix: Optional[List[Dict[str, Any]]] = None
    resume_sections: Optional[Dict[str, str]] = None


@router.post("/score", response_model=ATSAnalysisResponse)
async def score_resume(
    resume: UploadFile = File(..., description="Resume file (PDF, DOCX, or TXT)"),
    jd_file: Optional[UploadFile] = File(None, description="Job description file"),
    jd_text: str = Form("", description="Raw job description text"),
    role: str = Form("", description="Job role name for role-based skill lookup"),
) -> ATSAnalysisResponse:
    """
    Run the full ATS analysis pipeline on an uploaded resume.

    Returns a rich JSON payload containing:
    - `ats_score`                  — composite placement-readiness score (0–100)
    - `metrics_breakdown`          — 7-signal weighted breakdown
    - `technical_skills`           — matched & missing skills vs. the JD
    - `soft_skills_found`          — soft skills detected in the resume
    - `action_verbs_found`         — action verbs detected
    - `semantic_similarity_score`  — sentence-transformer cosine similarity
    - `tfidf_analysis`             — TF-IDF keyword analysis
    - `estimated_experience`       — NER-based years-of-experience estimate
    - `contextual_skill_weights`   — section-aware skill confidence weights
    - `llm_enriched_skills`        — LLM-extracted skill → YoE mapping
    - `resume_sections`            — structured section previews
    """
    # ── Sanitise text inputs ────────────────────────────────────────────
    # Ignore Swagger default placeholder values that can leak through
    if jd_text and jd_text.strip().lower() in _SENTINEL_VALUES:
        jd_text = None
    if role and role.strip().lower() in _SENTINEL_VALUES:
        role = None

    # ── Read resume bytes (streaming capped) ────────────────────────────
    resume_bytes: bytes = await read_upload_with_limit(resume, MAX_RESUME_BYTES, check_pdf_magic=True)
    if not resume_bytes:
        raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")

    resume_filename: str = resume.filename or ""

    # ── Read JD bytes (if uploaded, streaming capped) ───────────────────
    jd_bytes: Optional[bytes] = None
    jd_filename: str = ""
    if jd_file:
        jd_bytes = await read_upload_with_limit(jd_file, MAX_RESUME_BYTES, check_pdf_magic=True)
        jd_filename = jd_file.filename or ""

    # ── Validate: at least one JD source must be supplied ──────────────
    if not jd_bytes and not jd_text and not role:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'jd_file', 'jd_text' (job description) or 'role' (job role name).",
        )

    # ── Run the pipeline (async — runs both LLM calls concurrently) ────
    result: Dict[str, Any] = await run_pipeline(
        resume_bytes=resume_bytes,
        resume_filename=resume_filename,
        jd_text=jd_text,
        jd_bytes=jd_bytes,
        jd_filename=jd_filename,
        role=role,
    )

    # Propagate pipeline-level errors as HTTP 422
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    return ATSAnalysisResponse(
        ats_score=result["ats_score"],
        keyword_metrics=result.get("keyword_metrics", {}),
        matched_skills=result.get("technical_skills", {}).get("matched", []),
        missing_skills=result.get("technical_skills", {}).get("missing", []),
        contextual_skill_weights=result.get("contextual_skill_weights", {}),
        estimated_experience=result.get("estimated_experience", {}),
        soft_skills_found=result.get("soft_skills_found", []),
        action_verbs_found=result.get("action_verbs_found", []),
        llm_enriched_skills=result.get("llm_enriched_skills", {}),
        cognitive_analysis=result.get("cognitive_analysis") or {}
    )


# ---------------------------------------------------------------------------
# TWO-STAGE ENDPOINTS
# /score/core  — heavy: file upload + all deterministic layers + CoreLLM
# /score/deep  — light: raw strings only + DeepLLM (no parsing overhead)
# ---------------------------------------------------------------------------

@router.post("/score/core")
async def score_resume_core(
    resume: Optional[UploadFile] = File(None, description="Resume file (PDF, DOCX, or TXT)"),
    resume_file: Optional[UploadFile] = File(None, description="Alias for resume file"),
    resume_text: Optional[str] = Form(None, description="Optional raw resume text when no file is uploaded"),
    resume_file_name: Optional[str] = Form(None, description="Optional filename when submitting cached resume text"),
    jd_file: Optional[UploadFile] = File(None, description="Job description file"),
    jd_text: str = Form("", description="Raw job description text"),
    job_description: str = Form("", description="Alias for jd_text"),
    role: str = Form("", description="Job role name for role-based skill lookup"),
    target_role: str = Form("", description="Alias for role"),
    user_id: str = Form("default_user", description="Caller user identifier for PRS telemetry"),
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Stage 1 of the two-stage pipeline.

    Runs all deterministic layers (TF-IDF, pgvector, NLP, YoE) and the
    CoreScoringSchema LLM call.  Returns the full core payload plus
    `extracted_resume_text` and `extracted_jd_text` — passthrough tokens
    for the frontend to hand to /score/deep without re-uploading the file.
    """
    eff_jd_text = (jd_text or job_description or "").strip()
    eff_role = (role or target_role or "").strip()
    eff_upload = resume if resume is not None else resume_file

    if eff_jd_text.lower() in _SENTINEL_VALUES:
        eff_jd_text = ""
    if eff_role.lower() in _SENTINEL_VALUES:
        eff_role = ""

    if eff_upload is not None:
        resume_bytes: bytes = await read_upload_with_limit(eff_upload, MAX_RESUME_BYTES, check_pdf_magic=True)
        resume_filename: str = eff_upload.filename or ""
    elif resume_text and resume_text.strip():
        resume_bytes = resume_text.strip().encode("utf-8")
        resume_filename = "resume.txt"
    else:
        raise HTTPException(status_code=400, detail="Provide either a 'resume_file' or non-empty 'resume_text'.")

    if not resume_bytes:
        raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")

    jd_bytes: Optional[bytes] = None
    jd_filename: str = ""
    if jd_file:
        jd_bytes = await read_upload_with_limit(jd_file, MAX_RESUME_BYTES, check_pdf_magic=True)
        jd_filename = jd_file.filename or ""

    if not jd_bytes and not eff_jd_text and not eff_role:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'jd_file', 'jd_text' or 'role'.",
        )

    result: Dict[str, Any] = await run_core_pipeline(
        resume_bytes=resume_bytes,
        resume_filename=resume_filename,
        jd_text=eff_jd_text or None,
        jd_bytes=jd_bytes,
        jd_filename=jd_filename,
        role=eff_role or None,
    )

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    # Non-blocking PRS telemetry + 3-tier resume Education CGPA fallback
    record_ats_telemetry_and_cgpa(
        db=db,
        user_id=current_user_id,
        target_role=eff_role,
        overall_score=float(result.get("ats_score", 0.0)),
        resume_sections=result.get("resume_sections"),
        resume_text=result.get("extracted_resume_text", ""),
    )

    # Persist per-student ATS analysis history
    hist_file_name = (
        (eff_upload.filename if eff_upload is not None and getattr(eff_upload, "filename", "") else None)
        or (resume_file_name.strip() if resume_file_name and resume_file_name.strip() else None)
        or "Cached Resume"
    )[:255]
    hist_target_role = (eff_role or ("Custom JD" if eff_jd_text or jd_bytes else "General"))[:120]
    cog_roles = (result.get("cognitive_analysis") or {}).get("best_fit_roles") or []
    hist_best_fit = (
        (cog_roles[0].get("role") if cog_roles and isinstance(cog_roles[0], dict) else None)
        or result.get("best_fit_role")
        or "N/A"
    )
    hist_entry = ATSAnalysisHistory(
        user_id=current_user_id,
        file_name=hist_file_name,
        target_role=hist_target_role,
        best_fit_role=str(hist_best_fit)[:120],
        ats_score=int(round(float(result.get("ats_score", 0.0)))),
    )
    db.add(hist_entry)
    db.commit()
    db.refresh(hist_entry)
    result["history_entry"] = {
        "id": hist_entry.id,
        "user_id": hist_entry.user_id,
        "file_name": hist_entry.file_name,
        "target_role": hist_entry.target_role,
        "best_fit_role": hist_entry.best_fit_role,
        "ats_score": hist_entry.ats_score,
        "created_at": hist_entry.created_at.isoformat() if hist_entry.created_at else None,
    }

    return result


@router.get("/history")
def get_ats_history(
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """Return the authenticated student's latest 20 Cognitive ATS analyses."""
    rows = (
        db.query(ATSAnalysisHistory)
        .filter(ATSAnalysisHistory.user_id == current_user_id)
        .order_by(ATSAnalysisHistory.created_at.desc(), ATSAnalysisHistory.id.desc())
        .limit(20)
        .all()
    )
    return [
        {
            "id": row.id,
            "user_id": row.user_id,
            "file_name": row.file_name,
            "target_role": row.target_role,
            "best_fit_role": row.best_fit_role,
            "ats_score": row.ats_score,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]


@router.delete("/history/{item_id}")
def delete_ats_history_item(
    item_id: int,
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete a single ATS history item belonging exclusively to the authenticated student."""
    deleted = (
        db.query(ATSAnalysisHistory)
        .filter(
            ATSAnalysisHistory.id == item_id,
            ATSAnalysisHistory.user_id == current_user_id,
        )
        .delete(synchronize_session=False)
    )
    db.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="History entry not found.")
    return {"deleted_id": item_id}


@router.delete("/history")
def clear_ats_history(
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Clear all ATS history entries belonging exclusively to the authenticated student."""
    deleted_count = (
        db.query(ATSAnalysisHistory)
        .filter(ATSAnalysisHistory.user_id == current_user_id)
        .delete(synchronize_session=False)
    )
    db.commit()
    return {"deleted_count": int(deleted_count)}


@router.post("/score/deep")
async def score_resume_deep(
    request: Request,
    current_user_id: str = Depends(get_current_user_id),
) -> Dict[str, Any]:
    """
    Stage 2 of the two-stage pipeline.

    Accepts EITHER application/json (DeepAnalysisRequest) OR multipart/form-data
    containing `resume_file` (PDF/DOCX/TXT) or `resume_text` plus `jd_text` / `job_role`.
    """
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("resume_file") or form.get("resume")
        raw_resume_text = str(form.get("resume_text") or "").strip()

        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await read_upload_with_limit(upload, MAX_RESUME_BYTES, check_pdf_magic=True)
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")
            resolved_resume_text = extract_text(raw_bytes, getattr(upload, "filename", "") or "")
        elif raw_resume_text:
            resolved_resume_text = raw_resume_text
        else:
            raise HTTPException(status_code=400, detail="Provide either a 'resume_file' or non-empty 'resume_text'.")

        resolved_jd_text = str(form.get("jd_text") or form.get("job_description") or "").strip()
        resolved_role = str(form.get("job_role") or form.get("role") or "").strip() or None
        if resolved_jd_text.lower() in _SENTINEL_VALUES:
            resolved_jd_text = ""
        if resolved_role and resolved_role.lower() in _SENTINEL_VALUES:
            resolved_role = None

        if not resolved_jd_text and not resolved_role:
            raise HTTPException(status_code=422, detail="Provide either jd_text or job_role.")

        return await run_deep_pipeline(
            resume_text=resolved_resume_text,
            jd_text=resolved_jd_text,
            job_role=resolved_role,
        )

    try:
        raw_json = await request.json()
        payload = DeepAnalysisRequest(**raw_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON request payload: {exc}")

    if not payload.resume_text or not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text must not be empty.")
    if not payload.jd_text.strip() and not payload.job_role:
        raise HTTPException(status_code=422, detail="Provide either jd_text or job_role.")

    return await run_deep_pipeline(
        resume_text=payload.resume_text,
        jd_text=payload.jd_text,
        job_role=payload.job_role,
        skill_matrix=payload.skill_matrix,
        resume_sections=payload.resume_sections,
    )

