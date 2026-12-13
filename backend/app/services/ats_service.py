"""
ats_service.py
==============
Main ATS pipeline orchestrator.

This is the central entry point that coordinates all services:
    1. Text extraction (resume_service)
    2. Section segmentation (resume_service)
    3. NLP skill extraction with FlashText (nlp_service)
    4. Contextual weighting (nlp_service)
    5. Soft skills & action verbs extraction (nlp_service)
    6. TF-IDF keyword analysis (tfidf_service)
    7. Semantic vector similarity (semantic_service)
    8. Years of experience estimation (experience_service)
    9. LLM-enriched extraction (llm_service)
    10. Composite scoring (scoring_service)

CRITICAL CONTRACT:
    - run_pipeline() signature is UNCHANGED.
    - All original return dict keys are PRESERVED.
    - New keys are ADDED to the return payload.
    - All new service calls are wrapped in try/except for graceful degradation.
"""

import logging
from typing import Any, Dict, List, Optional, Set

from app.services.resume_service import extract_text, parse_resume_sections
from app.services.nlp_service import (
    extract_skills,
    extract_skills_with_context,
    extract_soft_skills,
    extract_action_verbs,
)
from app.services.data_repository import get_repository
from app.services.role_service import (
    get_role_certifications,
    get_role_entry,
    get_role_requirements,
    get_role_tiered_concepts,
    infer_role_seniority,
    resolve_role_key,
)
from app.services.skill_loader import load_priority_skills
from app.services.scoring_service import compute_smart_ats_score, compute_tiered_concept_score

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Role Pipeline — Semantic Certification Matching
# ---------------------------------------------------------------------------

def _compute_cert_matches(
    role_certs: List[str],
    resume_text: str,
    threshold: float = 0.55,
) -> List[str]:
    """
    Use the shared all-MiniLM-L6-v2 model to find which role certifications
    have a strong semantic match inside the resume text.

    Args:
        role_certs:   List of certification names from the enriched dictionary.
        resume_text:  Full resume text to search within.
        threshold:    Cosine similarity threshold (default 0.55).

    Returns:
        List of certification strings that semantically appear in the resume.
    """
    if not role_certs:
        return []
    try:
        from app.services.semantic_service import _get_model
        import numpy as np
        model = _get_model()
        if model is None:
            return []
        cert_embeddings = model.encode(
            role_certs, normalize_embeddings=True, show_progress_bar=False
        )
        # Encode the full resume as a single query vector
        resume_vec = model.encode(
            resume_text[:5000], normalize_embeddings=True, show_progress_bar=False
        ).reshape(1, -1)
        sims = (resume_vec @ cert_embeddings.T)[0]  # shape: (n_certs,)
        matched = [
            role_certs[i]
            for i, score in enumerate(sims)
            if float(score) >= threshold
        ]
        logger.info(
            "[RolePipeline] Cert matching: %d/%d certs matched (threshold=%.2f)",
            len(matched), len(role_certs), threshold,
        )
        return matched
    except Exception as exc:
        logger.error("[RolePipeline] Cert matching failed: %s", exc)
        return []


def _detect_certifications_bonus(
    role_certs: List[str],
    resume_text: str,
) -> tuple[List[str], float]:
    """
    Certifications are a pure modest bonus (+3 to +5 pts max, 0 penalty if absent).
    """
    if not resume_text or not resume_text.strip():
        return [], 0.0

    low_text = resume_text.lower()
    matched: List[str] = []
    seen: Set[str] = set()

    # Fast exact/substring checks against role certs + semantic similarity when available
    for cert in role_certs or []:
        c_low = cert.strip().lower()
        if c_low and c_low in low_text and cert not in seen:
            seen.add(cert)
            matched.append(cert)

    for sem_cert in _compute_cert_matches([c for c in (role_certs or []) if c not in seen], resume_text):
        if sem_cert not in seen:
            seen.add(sem_cert)
            matched.append(sem_cert)

    # Also recognize common industry cert patterns when explicitly stated
    common_patterns = [
        ("AWS Certified", "aws certified"),
        ("Google Cloud Certified", "google cloud certified"),
        ("Kubernetes Certified (CKA/CKAD)", "certified kubernetes"),
        ("HashiCorp Certified Terraform", "terraform associate"),
        ("Oracle Certified Java", "oracle certified"),
        ("Microsoft Certified Azure", "microsoft certified: azure"),
    ]
    if any(k in low_text for k in ("certif", "credential")):
        for label, needle in common_patterns:
            if needle in low_text and label not in seen:
                seen.add(label)
                matched.append(label)

    if not matched:
        return [], 0.0
    bonus = min(5.0, 3.0 + float(len(matched) - 1) * 1.0)
    return matched, round(bonus, 2)


def _dedupe_preserve(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = str(raw).strip()
        if not s:
            continue
        low = s.lower()
        if low not in seen:
            seen.add(low)
            out.append(s)
    return out


def _compute_deterministic_best_fit_roles(
    resume_skills: List[str],
    target_role: Optional[str] = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Deterministic fallback for Best Fit Roles when Gemini is unavailable.
    Scores role overlap against the canonical roles dictionary without hardcoding N/A.
    """
    resume_set = {s.strip().lower() for s in resume_skills if s and s.strip()}
    if not resume_set:
        return []

    roles_dict = get_repository().get_roles_dictionary()
    target_key = resolve_role_key(target_role) if target_role else None
    scored: List[tuple[float, int, str, List[str]]] = []

    for r_key, entry in roles_dict.items():
        tiered = entry.get("tiered_skills")
        req_terms: List[str] = []
        if isinstance(tiered, dict):
            for t_name in ("tier1", "tier2"):
                for grp in tiered.get(t_name, []):
                    opts = [str(o).strip().lower() for o in grp.get("options", []) if str(o).strip()]
                    if opts:
                        req_terms.extend(opts)
        if not req_terms:
            req_terms = [str(s).strip().lower() for s in entry.get("skills", []) if str(s).strip()]

        req_set = set(req_terms)
        if not req_set:
            continue

        hits = sorted(resume_set & req_set)
        if not hits:
            continue

        # Balance overlap ratio with absolute concept depth
        ratio = len(hits) / max(1, min(len(req_set), 10))
        pct = min(95.0, ratio * 100.0)
        if target_key and r_key == target_key:
            pct = min(98.0, pct + 3.0)
        display = str(entry.get("display_name") or r_key).title()
        scored.append((pct, len(hits), display, hits))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {
            "role": display,
            "match_percentage": int(round(pct)),
            "reasoning": f"Deterministic skill overlap: matched {cnt} concepts ({', '.join(hits[:4])}).",
        }
        for pct, cnt, display, hits in scored[:top_k]
    ]


def _build_deterministic_skill_matrix(
    tiered_eval: Dict[str, Any],
    matched_skills: List[str],
    missing_skills: List[str],
) -> Dict[str, List[str]]:
    """Build deterministic verified/unverified/missing skill buckets."""
    verified = _dedupe_preserve(tiered_eval.get("matched_concepts") or matched_skills)
    unverified = _dedupe_preserve(tiered_eval.get("unverified_concepts") or [])
    missing_tier = (tiered_eval.get("missing_tier1_gaps") or []) + (
        tiered_eval.get("missing_tier2_gaps") or []
    )
    missing = _dedupe_preserve(missing_tier or missing_skills)
    return {
        "verified_competencies": verified,
        "unverified_skills": unverified,
        "missing_skills": missing,
    }


def _build_areas_to_fortify(
    tiered_eval: Dict[str, Any],
    has_explicit_jd: bool,
) -> List[str]:
    """
    Build clean actionable improvement areas:
      - Tier 1 and Tier 2 concept gaps
      - Unverified claimed skills lacking project proof
      - NEVER list missing certifications
      - NEVER emit 'Missing target JD keywords' when no JD was supplied
      - Separate Tier 3 senior tools from junior required gaps
    """
    areas: List[str] = []
    for gap in tiered_eval.get("missing_tier1_gaps", [])[:4]:
        areas.append(f"Core Primitive Gap: {gap}")
    for gap in tiered_eval.get("missing_tier2_gaps", [])[:3]:
        areas.append(f"Supporting Ecosystem Gap: {gap}")
    unverified = tiered_eval.get("unverified_concepts", [])
    if unverified:
        areas.append(f"Add project/experience proof for: {', '.join(unverified[:4])}")
    return areas


async def run_pipeline(
    resume_bytes: bytes,
    resume_filename: str = "",
    jd_text: Optional[str] = None,
    jd_bytes: Optional[bytes] = None,
    jd_filename: str = "",
    role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the full ATS analysis pipeline.

    SIGNATURE PRESERVED — no changes to input arguments or their types.

    Pipeline stages:
        1. Extract text from resume (with OCR fallback for scanned PDFs).
        2. Determine JD source (file upload > raw text > role lookup).
        3. Parse resume into structured sections.
        4. Extract skills with contextual weighting.
        5. Run TF-IDF analysis.
        6. Compute semantic similarity.
        7. Estimate years of experience.
        8. Attempt LLM-enriched extraction.
        9. Compute composite ATS score.
        10. Build and return the result payload.

    Args:
        resume_bytes:    Raw bytes of the uploaded resume file.
        resume_filename: Original filename of the resume.
        jd_text:         Raw job description text (optional).
        jd_bytes:        Raw bytes of an uploaded JD file (optional).
        jd_filename:     Original filename of the JD file (optional).
        role:            Job role name for role-based skill lookup (optional).

    Returns:
        Dict containing ATS score, matched/missing skills, and all analytics.
        Returns {"error": "..."} if no valid JD source is provided.
    """
    # ==================================================================
    # STAGE 1: Resume Text Extraction
    # ==================================================================
    resume_text: str = extract_text(resume_bytes, resume_filename)
    logger.info("Resume text extracted: %d characters", len(resume_text))

    # ==================================================================
    # STAGE 2: Job Description Source Selection (priority order)
    # ==================================================================
    final_jd_text: str = ""
    jd_skills: List[str] = []
    has_explicit_jd: bool = bool((jd_bytes and len(jd_bytes) > 0) or (jd_text and jd_text.strip()))
    tiered_concepts: Optional[Dict[str, Any]] = None
    seniority = infer_role_seniority(role) if role else "mid"
    role_certs: List[str] = get_role_certifications(role) if role else []

    if jd_bytes:
        # Priority 1: Uploaded JD file
        final_jd_text = extract_text(jd_bytes, jd_filename)
        jd_skills = extract_skills(final_jd_text)
        if role and role.strip():
            tiered_concepts = get_role_tiered_concepts(role)

    elif jd_text and jd_text.strip():
        # Priority 2: Raw JD text
        final_jd_text = jd_text
        jd_skills = extract_skills(final_jd_text)
        if role and role.strip():
            tiered_concepts = get_role_tiered_concepts(role)

    elif role and role.strip():
        # Priority 3: Role-based tiered concept lookup (certifications excluded)
        tiered_concepts = get_role_tiered_concepts(role)
        jd_skills = [s.lower() for s in get_role_requirements(role)]
        if not jd_skills:
            jd_skills = extract_skills(role) or [
                s.lower() for s in get_role_requirements("software engineer")
            ]
        final_jd_text = tiered_concepts.get("synthesized_jd") or (" ".join(jd_skills) if jd_skills else role.strip())

    # ------------------------------------------------------------------
    # Validate: at least one JD source must be provided
    # ------------------------------------------------------------------
    if not jd_skills and not final_jd_text:
        return {"error": "No valid job description or role provided"}

    # ==================================================================
    # STAGE 3: Resume Section Segmentation
    # ==================================================================
    resume_sections: Dict[str, str] = {}
    try:
        resume_sections = parse_resume_sections(resume_text)
        logger.info(
            "Resume sections parsed: %s",
            {k: len(v) for k, v in resume_sections.items() if v},
        )
    except Exception as exc:
        logger.error("Section parsing failed: %s — using full text", exc)
        resume_sections = {"other": resume_text}

    # ==================================================================
    # STAGE 4: Skill Extraction with Contextual Weighting
    # ==================================================================
    # Dynamic Extraction: ensure role-specific requirements are searched
    resume_skills: List[str] = extract_skills(resume_text, custom_skills=jd_skills)

    # Section-aware extraction for contextual weights
    contextual_weights: Dict[str, float] = {}
    try:
        _, contextual_weights = extract_skills_with_context(
            resume_text, resume_sections, custom_skills=jd_skills
        )
        logger.info(
            "Contextual weights computed: %d skills with 2x weight",
            sum(1 for w in contextual_weights.values() if w == 2.0),
        )
    except Exception as exc:
        logger.error("Contextual extraction failed: %s", exc)
        contextual_weights = {s: 1.0 for s in resume_skills}

    # ==================================================================
    # STAGE 5: Advanced NLP Extractions
    # ==================================================================
    soft_skills: List[str] = extract_soft_skills(resume_text)
    action_verbs: List[str] = extract_action_verbs(resume_text)

    # ==================================================================
    # STAGE 6: TF-IDF Keyword Analysis (graceful degradation)
    # ==================================================================
    tfidf_result: Dict[str, Any] = {
        "tfidf_score": 0.0,
        "top_jd_keywords": [],
        "matched_count": 0,
        "total_analyzed": 0,
    }
    try:
        from app.services.tfidf_service import compute_tfidf_analysis
        tfidf_result = compute_tfidf_analysis(final_jd_text, resume_text)
        logger.info("TF-IDF score: %.4f", tfidf_result["tfidf_score"])
    except Exception as exc:
        logger.error("TF-IDF analysis failed: %s — using default 0.0", exc)

    # ==================================================================
    # STAGE 7: Semantic Vector Similarity (graceful degradation)
    # ==================================================================
    semantic_score: float = 0.0
    try:
        from app.services.semantic_service import compute_semantic_similarity
        semantic_score = compute_semantic_similarity(final_jd_text, resume_text)
        logger.info("Semantic similarity: %.4f", semantic_score)
    except Exception as exc:
        logger.error("Semantic similarity failed: %s — using default 0.0", exc)

    # ==================================================================
    # STAGE 8: Years of Experience Estimation (graceful degradation)
    # ==================================================================
    experience_data: Dict[str, Any] = {"total_yoe": 0.0, "experience_entries": []}
    try:
        from app.services.experience_service import extract_experience
        # Prefer the experience section if available, else use full text
        experience_text: str = resume_sections.get("experience", resume_text)
        experience_data = extract_experience(experience_text)
        logger.info("Estimated YoE: %.1f", experience_data["total_yoe"])
    except Exception as exc:
        logger.error("Experience extraction failed: %s", exc)

    # ==================================================================
    # STAGE 9: Concurrent LLM Cognitive Analysis
    # Fires CoreScoringSchema + DeepAnalysisSchema in parallel via
    # asyncio.gather(). Wall-clock time ≈ max(T_core, T_deep) not their sum.
    # ==================================================================
    cognitive_analysis: Dict[str, Any] = {}
    try:
        from app.services.llm_service import run_cognitive_analysis_concurrent
        cognitive_analysis = await run_cognitive_analysis_concurrent(
            resume_text,
            final_jd_text,
            seniority=seniority,
            role_name=role or "",
        )
        if cognitive_analysis:
            logger.info("Concurrent cognitive analysis completed via LLM.")
    except Exception as exc:
        logger.error("LLM Cognitive analysis failed: %s", exc)

    llm_skills = {}
    llm_diagnosis_score = 0.0
    llm_available = False
    if cognitive_analysis:
        skill_matrix = cognitive_analysis.get("skill_matrix", [])
        if isinstance(skill_matrix, list):
            for item in skill_matrix:
                if isinstance(item, dict):
                    skill_name = item.get("skill_name")
                    if skill_name:
                        llm_skills[skill_name] = float(item.get("estimated_yoe", 0.0))
        llm_diagnosis_score = float(cognitive_analysis.get("llm_diagnosis_score", 0.0))
        llm_available = bool(cognitive_analysis.get("_llm_available", False))

    # ==================================================================
    # STAGE 10: Composite Scoring (75/25 + Tiered Concepts + Bonus Certs)
    # ==================================================================
    priority_skills: Set[str] = load_priority_skills()
    matched_certs, cert_bonus = _detect_certifications_bonus(role_certs, resume_text)

    score_data: Dict[str, Any] = compute_smart_ats_score(
        jd_text=final_jd_text,
        resume_text=resume_text,
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        priority_skills=priority_skills,
        soft_skills=soft_skills,
        action_verbs=action_verbs,
        semantic_score=semantic_score,
        tfidf_score=tfidf_result["tfidf_score"],
        contextual_weights=contextual_weights,
        llm_diagnosis_score=llm_diagnosis_score,
        tiered_concepts=tiered_concepts,
        certification_bonus=cert_bonus,
        llm_available=llm_available,
        has_explicit_jd=has_explicit_jd,
    )
    tiered_eval = score_data.get("tiered_evaluation", {})
    areas_to_fortify = _build_areas_to_fortify(tiered_eval, has_explicit_jd)

    # ==================================================================
    # STAGE 11: Build Result Payload
    # ==================================================================
    # BUG FIX: Missing Skills — strict lowercase normalization + None safety
    # The original `list(set(jd_skills) - set(resume_skills))` failed when:
    #   - Case differed ("Python" vs "python")
    #   - Whitespace differed (" react " vs "react")
    #   - Either list was None/empty
    jd_normalized: Set[str] = {
        s.strip().lower() for s in (jd_skills or []) if s and s.strip()
    }
    resume_normalized: Set[str] = {
        s.strip().lower() for s in (resume_skills or []) if s and s.strip()
    }

    matched_skills: List[str] = sorted(jd_normalized & resume_normalized)
    missing_skills: List[str] = sorted(jd_normalized - resume_normalized)

    # ------------------------------------------------------------------
    # Construct the final return dict
    # CRITICAL: All original keys are preserved. New keys are ADDED.
    # ------------------------------------------------------------------
    result: Dict[str, Any] = {
        # ── Original keys (PRESERVED) ──────────────────────────────
        "ats_score": score_data["overall_score"],
        "overall_score": score_data["overall_score"],
        "technical_skills": {
            "matched": matched_skills,
            "missing": missing_skills,
        },
        "soft_skills_found": soft_skills,
        "action_verbs_count": len(action_verbs),
        "action_verbs_found": action_verbs,
        "metrics_breakdown": score_data["breakdown"],
        "areas_to_fortify": areas_to_fortify,
        "missing_tier3_optional": tiered_eval.get("missing_tier3_optional", []),
        "tiered_breakdown": tiered_eval,
        "certification_bonus": cert_bonus,
        "matched_certifications": matched_certs,

        # ── New keys (ADDED for downstream ML feature engineering) ──
        "keyword_metrics": {
            "semantic_similarity": round(semantic_score, 4),
            "tfidf_score": tfidf_result["tfidf_score"],
            "keyword_match": score_data["breakdown"]["keyword_score"],
        },
        "tfidf_analysis": {
            "score": tfidf_result["tfidf_score"],
            "top_jd_keywords": tfidf_result["top_jd_keywords"],
            "matched_count": tfidf_result["matched_count"],
            "total_analyzed": tfidf_result["total_analyzed"],
        },
        "estimated_experience": experience_data,
        "resume_sections": {
            k: v[:500] if v else ""  # Truncate section previews for payload size
            for k, v in resume_sections.items()
        },
        "contextual_skill_weights": contextual_weights,
        "llm_enriched_skills": llm_skills,
        "cognitive_analysis": cognitive_analysis,
    }

    logger.info(
        "Pipeline complete — ATS Score: %.2f | Skills: %d matched, %d missing | YoE: %.1f",
        result["ats_score"],
        len(matched_skills),
        len(missing_skills),
        experience_data["total_yoe"],
    )

    return result


# ===========================================================================
# TWO-STAGE PIPELINE FUNCTIONS
# Powers the /ats/score/core and /ats/score/deep endpoints.
# ===========================================================================

async def run_core_pipeline(
    resume_bytes: bytes,
    resume_filename: str = "",
    jd_text: Optional[str] = None,
    jd_bytes: Optional[bytes] = None,
    jd_filename: str = "",
    role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Stage 1 pipeline: runs ALL deterministic layers + CoreScoringSchema LLM call.

    Returns the full core payload PLUS `extracted_resume_text` (raw string) so
    the caller can hand it directly to run_deep_pipeline() without re-parsing.
    """
    # ── Text extraction ────────────────────────────────────────────────
    resume_text: str = extract_text(resume_bytes, resume_filename)
    logger.info("[CorePipeline] Resume extracted: %d chars", len(resume_text))

    # ── JD source resolution ───────────────────────────────────────────
    final_jd_text: str = ""
    jd_skills: List[str] = []
    has_explicit_jd: bool = bool((jd_bytes and len(jd_bytes) > 0) or (jd_text and jd_text.strip()))
    tiered_concepts: Optional[Dict[str, Any]] = None
    seniority = infer_role_seniority(role) if role else "mid"
    role_certs: List[str] = get_role_certifications(role) if role else []

    if jd_bytes:
        final_jd_text = extract_text(jd_bytes, jd_filename)
        jd_skills = extract_skills(final_jd_text)
        if role and role.strip():
            tiered_concepts = get_role_tiered_concepts(role)
    elif jd_text and jd_text.strip():
        final_jd_text = jd_text
        jd_skills = extract_skills(final_jd_text)
        if role and role.strip():
            tiered_concepts = get_role_tiered_concepts(role)
    elif role and role.strip():
        tiered_concepts = get_role_tiered_concepts(role)
        jd_skills = [s.lower() for s in get_role_requirements(role)]
        if not jd_skills:
            jd_skills = extract_skills(role) or [
                s.lower() for s in get_role_requirements("software engineer")
            ]
        final_jd_text = tiered_concepts.get("synthesized_jd") or (" ".join(jd_skills) if jd_skills else role.strip())

    if not jd_skills and not final_jd_text:
        return {"error": "No valid job description or role provided"}

    # ── Section segmentation ───────────────────────────────────────────
    resume_sections: Dict[str, str] = {}
    try:
        resume_sections = parse_resume_sections(resume_text)
    except Exception as exc:
        logger.error("[CorePipeline] Section parsing failed: %s", exc)
        resume_sections = {"other": resume_text}

    # ── Skill extraction ───────────────────────────────────────────────
    resume_skills: List[str] = extract_skills(resume_text, custom_skills=jd_skills)
    contextual_weights: Dict[str, float] = {}
    try:
        _, contextual_weights = extract_skills_with_context(
            resume_text, resume_sections, custom_skills=jd_skills
        )
    except Exception as exc:
        logger.error("[CorePipeline] Contextual extraction failed: %s", exc)
        contextual_weights = {s: 1.0 for s in resume_skills}

    soft_skills: List[str] = extract_soft_skills(resume_text)
    action_verbs: List[str] = extract_action_verbs(resume_text)

    # ── TF-IDF ────────────────────────────────────────────────────────
    tfidf_result: Dict[str, Any] = {"tfidf_score": 0.0, "top_jd_keywords": [], "matched_count": 0, "total_analyzed": 0}
    try:
        from app.services.tfidf_service import compute_tfidf_analysis
        tfidf_result = compute_tfidf_analysis(final_jd_text, resume_text)
    except Exception as exc:
        logger.error("[CorePipeline] TF-IDF failed: %s", exc)

    # ── Semantic similarity ────────────────────────────────────────────
    semantic_score: float = 0.0
    try:
        from app.services.semantic_service import compute_semantic_similarity
        semantic_score = compute_semantic_similarity(final_jd_text, resume_text)
    except Exception as exc:
        logger.error("[CorePipeline] Semantic failed: %s", exc)

    # ── Years of experience ────────────────────────────────────────────
    experience_data: Dict[str, Any] = {"total_yoe": 0.0, "experience_entries": []}
    try:
        from app.services.experience_service import extract_experience
        experience_data = extract_experience(resume_sections.get("experience", resume_text))
    except Exception as exc:
        logger.error("[CorePipeline] YoE extraction failed: %s", exc)

    # ── Core LLM call ─────────────────────────────────────────────────
    core_analysis: Dict[str, Any] = {}
    role_mode_context = ""
    matched_certs, cert_bonus = _detect_certifications_bonus(role_certs, resume_text)

    if role and role.strip() and tiered_concepts is not None:
        role_entry = get_role_entry(role)
        display_role = role_entry.get("display_name", role) if role_entry else role
        t1_desc = ", ".join(g.get("concept", "") for g in tiered_concepts.get("tier1", []))
        t2_desc = ", ".join(g.get("concept", "") for g in tiered_concepts.get("tier2", []))
        role_mode_context = (
            f"Target Role: {role} ({display_role}, {seniority} level)\n"
            f"Tier 1 Core Concepts (60%): {t1_desc or 'N/A'}\n"
            f"Tier 2 Supporting Ecosystem (30%): {t2_desc or 'N/A'}\n"
            f"Bonus Certifications Detected (never penalize if absent): {', '.join(matched_certs) or 'None'}"
        )

    try:
        from app.services.llm_service import run_core_analysis
        core_analysis = await run_core_analysis(
            resume_text,
            final_jd_text,
            role_mode_context=role_mode_context,
            seniority=seniority,
            role_name=role or "",
        )
        if matched_certs:
            core_analysis["matched_certifications"] = matched_certs
        logger.info("[CorePipeline] Core LLM analysis complete.")
    except Exception as exc:
        logger.error("[CorePipeline] Core LLM failed: %s", exc)

    # ── Scoring ───────────────────────────────────────────────────────
    priority_skills: Set[str] = load_priority_skills()
    llm_diagnosis_score = float(core_analysis.get("llm_diagnosis_score", 0.0))
    llm_available = bool(core_analysis.get("_llm_available", False))

    score_data: Dict[str, Any] = compute_smart_ats_score(
        jd_text=final_jd_text,
        resume_text=resume_text,
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        priority_skills=priority_skills,
        soft_skills=soft_skills,
        action_verbs=action_verbs,
        semantic_score=semantic_score,
        tfidf_score=tfidf_result["tfidf_score"],
        contextual_weights=contextual_weights,
        llm_diagnosis_score=llm_diagnosis_score,
        tiered_concepts=tiered_concepts,
        certification_bonus=cert_bonus,
        llm_available=llm_available,
        has_explicit_jd=has_explicit_jd,
    )
    tiered_eval = score_data.get("tiered_evaluation", {})
    areas_to_fortify = _build_areas_to_fortify(tiered_eval, has_explicit_jd)

    # ── Skill diff ────────────────────────────────────────────────────
    jd_normalized: Set[str] = {s.strip().lower() for s in (jd_skills or []) if s and s.strip()}
    resume_normalized: Set[str] = {s.strip().lower() for s in (resume_skills or []) if s and s.strip()}
    matched_skills: List[str] = sorted(jd_normalized & resume_normalized)
    missing_skills: List[str] = sorted(jd_normalized - resume_normalized)

    det_matrix = _build_deterministic_skill_matrix(tiered_eval, matched_skills, missing_skills)
    core_analysis = dict(core_analysis or {})

    if not core_analysis.get("best_fit_roles"):
        core_analysis["best_fit_roles"] = _compute_deterministic_best_fit_roles(
            resume_skills=resume_skills,
            target_role=role,
            top_k=3,
        )

    if not core_analysis.get("skill_matrix"):
        core_analysis["skill_matrix"] = [
            {
                "skill_name": s,
                "estimated_yoe": 1.0,
                "proficiency_score": 100,
                "context_proof": "Verified in project/experience bullets",
            }
            for s in det_matrix["verified_competencies"][:8]
        ] + [
            {
                "skill_name": s,
                "estimated_yoe": 0.3,
                "proficiency_score": 45,
                "context_proof": "Listed in skills section without project proof",
            }
            for s in det_matrix["unverified_skills"][:6]
        ]

    top_fit = (core_analysis.get("best_fit_roles") or [{}])[0]
    best_fit_role = str(top_fit.get("role") or (role.title() if role else "N/A"))
    best_fit_match_pct = int(round(float(top_fit.get("match_percentage") or 0)))

    llm_skills = {}
    for item in core_analysis.get("skill_matrix", []):
        if isinstance(item, dict) and item.get("skill_name"):
            llm_skills[item["skill_name"]] = float(item.get("estimated_yoe", 0.0))

    logger.info(
        "[CorePipeline] Done — Score: %.2f | %d matched | %d missing",
        score_data["overall_score"], len(matched_skills), len(missing_skills),
    )

    return {
        # Core scoring data
        "ats_score":               score_data["overall_score"],
        "overall_score":           score_data["overall_score"],
        "technical_skills":        {"matched": matched_skills, "missing": missing_skills},
        "verified_competencies":   det_matrix["verified_competencies"],
        "unverified_claims":       det_matrix["unverified_skills"],
        "critical_skill_gaps":     det_matrix["missing_skills"],
        "core_skill_matrix":       det_matrix,
        "best_fit_role":           best_fit_role,
        "best_fit_match_pct":      best_fit_match_pct,
        "soft_skills_found":       soft_skills,
        "action_verbs_count":      len(action_verbs),
        "action_verbs_found":      action_verbs,
        "metrics_breakdown":       score_data["breakdown"],
        "areas_to_fortify":        areas_to_fortify,
        "missing_tier3_optional":  tiered_eval.get("missing_tier3_optional", []),
        "tiered_breakdown":        tiered_eval,
        "certification_bonus":     cert_bonus,
        "keyword_metrics": {
            "semantic_similarity": round(semantic_score, 4),
            "tfidf_score":         tfidf_result["tfidf_score"],
            "keyword_match":       score_data["breakdown"]["keyword_score"],
        },
        "tfidf_analysis":          {"score": tfidf_result["tfidf_score"], "top_jd_keywords": tfidf_result["top_jd_keywords"], "matched_count": tfidf_result["matched_count"], "total_analyzed": tfidf_result["total_analyzed"]},
        "estimated_experience":    experience_data,
        "resume_sections":         {k: v[:500] if v else "" for k, v in resume_sections.items()},
        "contextual_skill_weights": contextual_weights,
        "llm_enriched_skills":     llm_skills,
        "cognitive_analysis":      core_analysis,
        "matched_certifications":  matched_certs,
        # ── Passed to /score/deep to skip re-parsing ──────────────────
        "extracted_resume_text":   resume_text,
        "extracted_jd_text":       final_jd_text if has_explicit_jd else "",
        # ── Mode flag so frontend knows which card to show ─────────────
        "analysis_mode":           "jd" if has_explicit_jd else "role",
        # Legacy schema keys
        "matched_skills":  matched_skills,
        "missing_skills":  missing_skills,
    }


async def run_deep_pipeline(
    resume_text: str,
    jd_text: str,
    job_role: Optional[str] = None,
    skill_matrix: list = None,
    resume_sections: dict = None,
) -> Dict[str, Any]:
    """
    Stage 2 pipeline: receives pre-extracted text + optional structured data.

    Role Mode: when job_role is supplied, synthesizes a JD string from ROLES_DB
    (skills + certifications) and passes it as jd_text so the Deep LLM generates
    role-specific interview questions without any prompt-schema changes.

    JD Mode: when jd_text is provided directly, uses it as-is (original behaviour).
    """
    # ── Role Mode: synthesize a JD from the enriched dictionary ──────────
    effective_jd = jd_text
    if job_role and job_role.strip():
        try:
            role_entry = get_role_entry(job_role)
            if role_entry:
                skills_str = ", ".join(role_entry.get("skills", [])[:30]) or "N/A"
                certs_str  = ", ".join(role_entry.get("certifications", [])) or "None"
                display    = role_entry.get("display_name", job_role)
                effective_jd = (
                    f"Job Role: {display}. "
                    f"Required Skills: {skills_str}. "
                    f"Optional Bonus Certifications (never penalize if absent): {certs_str}."
                )
                logger.info(
                    "[DeepPipeline] Role Mode — synthesized JD for '%s' (%d chars)",
                    display, len(effective_jd),
                )
            else:
                logger.warning("[DeepPipeline] Role key '%s' not found in ROLES_DB", job_role)
        except Exception as exc:
            logger.error("[DeepPipeline] JD synthesis failed: %s", exc)

    if not effective_jd.strip():
        effective_jd = f"Role: {job_role or 'Software Engineer'}"

    # ── Fire the Deep LLM with whichever JD we resolved ──────────────────
    deep_analysis: Dict[str, Any] = {}
    try:
        from app.services.llm_service import run_deep_analysis
        deep_analysis = await run_deep_analysis(
            resume_text=resume_text,
            jd_text=effective_jd,
            skill_matrix=skill_matrix,
            resume_sections=resume_sections,
        )
        logger.info("[DeepPipeline] Deep LLM analysis complete.")
    except Exception as exc:
        logger.error("[DeepPipeline] Deep LLM failed: %s", exc)

    deep_matrix = deep_analysis.get("skill_matrix") or {}
    has_deep_matrix = any(
        bool(deep_matrix.get(k))
        for k in ("verified_competencies", "unverified_skills", "missing_skills")
    )
    if not has_deep_matrix:
        try:
            sections = resume_sections or parse_resume_sections(resume_text)
            role_reqs = [s.lower() for s in get_role_requirements(job_role)] if job_role else extract_skills(effective_jd)
            res_skills, ctx_weights = extract_skills_with_context(resume_text, sections, custom_skills=role_reqs)
            tiered = get_role_tiered_concepts(job_role) if job_role else None
            t_eval = compute_tiered_concept_score(tiered, role_reqs, res_skills, load_priority_skills(), ctx_weights)
            req_set = {s.strip().lower() for s in role_reqs if s and s.strip()}
            res_set = {s.strip().lower() for s in res_skills if s and s.strip()}
            deep_matrix = _build_deterministic_skill_matrix(
                t_eval,
                sorted(req_set & res_set),
                sorted(req_set - res_set),
            )
        except Exception as exc:
            logger.error("[DeepPipeline] Deterministic skill matrix fallback failed: %s", exc)
            deep_matrix = {
                "verified_competencies": [],
                "unverified_skills": [],
                "missing_skills": [],
            }

    return {
        "skill_matrix":     deep_matrix,
        "brutal_questions": deep_analysis.get("brutal_questions", []),
        "dsa_bridges":      deep_analysis.get("dsa_bridges", []),
    }