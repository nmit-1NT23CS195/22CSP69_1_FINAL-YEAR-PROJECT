"""
scoring_service.py
==================
Multi-signal concept-tiered scoring engine for the ATS pipeline.

Features:
    1. 3-Tier Role Concept Weighting:
       - Tier 1 (60%): Core role primitives (concept-group aware)
       - Tier 2 (30%): Supporting production ecosystem
       - Tier 3 (10% on Junior/Mid; promoted on Senior/DevOps): Senior differentiators
    2. Evidence Proof Multiplier:
       - Verified in Projects/Experience: 1.0x credit
       - Listed only in Skills/Unverified: 0.55x credit
       - Missing: 0.0x credit
    3. Bonus-Only Certifications (+0 to +5 pts max, zero penalty)
    4. 75% Deterministic / 25% LLM Composite (no artificial score floor;
       renormalizes across deterministic slice if LLM is unavailable).
"""

import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

_STOP_WORDS: Optional[Set[str]] = None

_TIER3_INFRA_TERMS: frozenset[str] = frozenset({
    "kubernetes", "helm", "argocd", "terraform", "infrastructure as code",
    "aws cloudformation", "ansible", "puppet", "chef", "configuration management",
    "build systems", "jenkins", "spinnaker", "tekton", "kubeflow", "istio",
})


def _get_stop_words() -> Set[str]:
    global _STOP_WORDS
    if _STOP_WORDS is not None:
        return _STOP_WORDS

    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise ImportError("SpaCy model unavailable")
        _STOP_WORDS = nlp.Defaults.stop_words
        return _STOP_WORDS
    except Exception:
        _STOP_WORDS = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "could", "should", "may", "might", "shall",
            "can", "need", "must", "it", "its", "this", "that", "these",
            "those", "i", "me", "my", "we", "our", "you", "your", "he",
            "him", "his", "she", "her", "they", "them", "their", "what",
            "which", "who", "whom", "how", "when", "where", "why", "not",
            "no", "nor", "so", "if", "then", "than", "too", "very", "just",
            "about", "above", "after", "again", "all", "also", "any", "as",
            "because", "before", "between", "both", "each", "few", "here",
            "into", "more", "most", "other", "out", "over", "own", "same",
            "some", "such", "through", "under", "until", "up", "while",
        }
        return _STOP_WORDS


def get_weight(skill: str, priority_skills: Set[str]) -> int:
    """Return the weight multiplier for a skill (5x for priority, 1x standard)."""
    return 5 if skill in priority_skills else 1


def _evidence_multiplier(skill: str, resume_set: Set[str], contextual_weights: Optional[Dict[str, float]]) -> float:
    """
    Evidence Proof Multiplier:
      - Verified in Experience/Projects (contextual >= 2.0): 1.0x
      - Listed only in Skills / unverified (< 2.0):       0.55x
      - Missing:                                           0.0x
    """
    if skill not in resume_set:
        return 0.0
    if contextual_weights is None:
        return 1.0
    return 1.0 if contextual_weights.get(skill, 1.0) >= 2.0 else 0.55


def compute_weighted_skill_score(
    required_skills: List[str],
    resume_skills: List[str],
    priority_skills: Set[str],
    contextual_weights: Optional[Dict[str, float]] = None,
) -> float:
    """Weighted skill match score in [0.0, 1.0] using 1.0x / 0.55x / 0.0x evidence proof."""
    if not required_skills:
        return 0.0

    required_set: Set[str] = {s.strip().lower() for s in required_skills if s and s.strip()}
    resume_set: Set[str] = {s.strip().lower() for s in resume_skills if s and s.strip()}

    total_weight = 0.0
    matched_weight = 0.0
    for skill in required_set:
        base_weight = get_weight(skill, priority_skills)
        total_weight += float(base_weight)
        matched_weight += float(base_weight) * _evidence_multiplier(skill, resume_set, contextual_weights)

    return matched_weight / total_weight if total_weight > 0 else 0.0


def compute_tiered_concept_score(
    tiered_concepts: Optional[Dict[str, Any]],
    jd_skills: List[str],
    resume_skills: List[str],
    priority_skills: Set[str],
    contextual_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute 3-tier role/JD concept coverage with 1.0x / 0.55x / 0.0x evidence proof.
    Never applies an artificial score floor.
    """
    resume_set: Set[str] = {s.strip().lower() for s in resume_skills if s and s.strip()}

    if not tiered_concepts:
        req_set = [s.strip().lower() for s in jd_skills if s and s.strip()]
        t1 = [{"concept": s.title(), "options": [s]} for s in req_set if s in priority_skills and s not in _TIER3_INFRA_TERMS]
        t2 = [{"concept": s.title(), "options": [s]} for s in req_set if s not in priority_skills and s not in _TIER3_INFRA_TERMS]
        t3 = [{"concept": s.title(), "options": [s]} for s in req_set if s in _TIER3_INFRA_TERMS]
        if not t1 and t2:
            split = max(1, (len(t2) + 1) // 2)
            t1, t2 = t2[:split], t2[split:]
        tiered_concepts = {
            "seniority": "mid",
            "tier1": t1,
            "tier2": t2,
            "tier3": t3,
            "weights": {"tier1": 0.60, "tier2": 0.30, "tier3": 0.10},
        }

    raw_weights = dict(tiered_concepts.get("weights", {"tier1": 0.60, "tier2": 0.30, "tier3": 0.10}))
    tiers_map = {
        "tier1": tiered_concepts.get("tier1", []),
        "tier2": tiered_concepts.get("tier2", []),
        "tier3": tiered_concepts.get("tier3", []),
    }

    tier_scores: Dict[str, float] = {}
    missing_by_tier: Dict[str, List[str]] = {"tier1": [], "tier2": [], "tier3": []}
    matched_concepts: List[str] = []
    unverified_concepts: List[str] = []

    active_weight_sum = 0.0
    for t_key, slots in tiers_map.items():
        w = float(raw_weights.get(t_key, 0.0))
        if not slots or w <= 0.0:
            tier_scores[t_key] = 0.0
            continue
        active_weight_sum += w
        slot_sum = 0.0
        for slot in slots:
            concept_name = str(slot.get("concept") or "Skill")
            options = [str(o).strip().lower() for o in slot.get("options", []) if str(o).strip()]
            best_credit = 0.0
            best_opt = ""
            for opt in options:
                c = _evidence_multiplier(opt, resume_set, contextual_weights)
                if c > best_credit:
                    best_credit = c
                    best_opt = opt
            slot_sum += best_credit
            if best_credit >= 1.0:
                matched_concepts.append(best_opt or concept_name)
            elif best_credit > 0.0:
                unverified_concepts.append(best_opt or concept_name)
            else:
                examples = ", ".join(o.title() for o in options[:3])
                missing_by_tier[t_key].append(f"{concept_name} ({examples})" if examples else concept_name)
        tier_scores[t_key] = slot_sum / len(slots)

    if active_weight_sum <= 0.0:
        composite_skill = compute_weighted_skill_score(jd_skills, resume_skills, priority_skills, contextual_weights)
    else:
        composite_skill = sum(
            (float(raw_weights.get(t_key, 0.0)) / active_weight_sum) * tier_scores[t_key]
            for t_key in ("tier1", "tier2", "tier3")
            if tiers_map[t_key] and float(raw_weights.get(t_key, 0.0)) > 0.0
        )

    return {
        "skill_score": round(min(max(composite_skill, 0.0), 1.0), 4),
        "tier1_score": round(tier_scores["tier1"] * 100.0, 2),
        "tier2_score": round(tier_scores["tier2"] * 100.0, 2),
        "tier3_score": round(tier_scores["tier3"] * 100.0, 2),
        "weights": raw_weights,
        "seniority": tiered_concepts.get("seniority", "mid"),
        "missing_tier1_gaps": missing_by_tier["tier1"],
        "missing_tier2_gaps": missing_by_tier["tier2"],
        "missing_tier3_optional": missing_by_tier["tier3"],
        "matched_concepts": matched_concepts,
        "unverified_concepts": unverified_concepts,
    }


def compute_ats_score(required_skills: List[str], resume_skills: List[str]) -> float:
    required_set: Set[str] = {s.strip().lower() for s in required_skills if s}
    resume_set: Set[str] = {s.strip().lower() for s in resume_skills if s}
    if not required_set:
        return 0.0
    return len(required_set & resume_set) / len(required_set)


def compute_keyword_score(resume_text: str, jd_text: str) -> float:
    if not jd_text or not jd_text.strip() or not resume_text or not resume_text.strip():
        return 0.0
    stop_words = _get_stop_words()
    resume_words = {
        word.strip(".,:;()[]{}").lower()
        for word in resume_text.split()
        if word.strip(".,:;()[]{}").lower() not in stop_words and len(word.strip(".,:;()[]{}")) > 1
    }
    jd_words = {
        word.strip(".,:;()[]{}").lower()
        for word in jd_text.split()
        if word.strip(".,:;()[]{}").lower() not in stop_words and len(word.strip(".,:;()[]{}")) > 1
    }
    if not jd_words:
        return 0.0
    return len(resume_words & jd_words) / len(jd_words)


def compute_quality_score(resume_text: str) -> float:
    if not resume_text or not resume_text.strip():
        return 0.0
    word_count = len(resume_text.split())
    if word_count < 200:
        return 0.4
    if word_count <= 400:
        return 0.8
    if word_count <= 800:
        return 1.0
    if word_count <= 1000:
        return 0.7
    return 0.4


def compute_smart_ats_score(
    jd_text: str,
    resume_text: str,
    jd_skills: List[str],
    resume_skills: List[str],
    priority_skills: Set[str],
    soft_skills: Optional[List[str]] = None,
    action_verbs: Optional[List[str]] = None,
    semantic_score: float = 0.0,
    tfidf_score: float = 0.0,
    contextual_weights: Optional[Dict[str, float]] = None,
    llm_diagnosis_score: float = 0.0,
    tiered_concepts: Optional[Dict[str, Any]] = None,
    certification_bonus: float = 0.0,
    llm_available: Optional[bool] = None,
    has_explicit_jd: bool = True,
) -> Dict[str, Any]:
    """
    Compute composite ATS score using:
      - 75% Deterministic Multi-Signal Engine (no artificial floor)
      - 25% Gemini LLM Qualitative Audit (renormalizes to 100% deterministic if LLM unavailable)
      - +0 to +5 additive bonus for matched certifications (zero penalty if absent)
    """
    soft_skills = soft_skills or []
    action_verbs = action_verbs or []

    tiered_eval = compute_tiered_concept_score(
        tiered_concepts=tiered_concepts,
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        priority_skills=priority_skills,
        contextual_weights=contextual_weights,
    )
    technical_score = tiered_eval["skill_score"] * 100.0

    semantic_display = min(max(float(semantic_score), 0.0), 1.0) * 100.0
    tfidf_display = min(max(float(tfidf_score), 0.0), 1.0) * 100.0
    soft_skills_score = min(len(soft_skills) / 3.0, 1.0) * 100.0
    action_verbs_score = min(len(action_verbs) / 5.0, 1.0) * 100.0
    keyword_score = compute_keyword_score(resume_text, jd_text) * 100.0
    quality_score = compute_quality_score(resume_text) * 100.0

    # Pure deterministic composite (weights sum to 1.00; no score floor).
    # In Role Mode (no custom JD), rely on Tiered Concepts + Semantic Alignment +
    # Structure/Impact so candidates are not penalized by TF-IDF/keyword bag-of-words
    # against mutually exclusive alternative languages/frameworks in the role profile.
    if has_explicit_jd:
        det_weights = {
            "technical": 0.55,
            "semantic_similarity": 0.20,
            "tfidf_relevance": 0.10,
            "keyword_match": 0.05,
            "layout_formatting": 0.04,
            "resume_impact_verbs": 0.04,
            "soft_skills": 0.02,
        }
    else:
        det_weights = {
            "technical": 0.65,
            "semantic_similarity": 0.25,
            "tfidf_relevance": 0.00,
            "keyword_match": 0.00,
            "layout_formatting": 0.04,
            "resume_impact_verbs": 0.04,
            "soft_skills": 0.02,
        }

    deterministic_pipeline = (
        (technical_score * det_weights["technical"])
        + (semantic_display * det_weights["semantic_similarity"])
        + (tfidf_display * det_weights["tfidf_relevance"])
        + (keyword_score * det_weights["keyword_match"])
        + (quality_score * det_weights["layout_formatting"])
        + (action_verbs_score * det_weights["resume_impact_verbs"])
        + (soft_skills_score * det_weights["soft_skills"])
    )

    use_llm = llm_available if llm_available is not None else (llm_diagnosis_score > 0.0)
    clamped_llm = min(max(float(llm_diagnosis_score), 0.0), 1.0)
    if use_llm:
        base_composite = (0.75 * deterministic_pipeline) + (0.25 * (clamped_llm * 100.0))
    else:
        # Renormalize cleanly across deterministic slice when Gemini is rate-limited/unavailable
        base_composite = deterministic_pipeline

    bonus = min(5.0, max(0.0, float(certification_bonus)))
    final_score = min(100.0, max(0.0, base_composite + bonus))

    logger.info(
        "Smart ATS Score: %.2f (det=%.2f, llm_used=%s, llm=%.2f, cert_bonus=+%.1f) | "
        "Tech=%.1f (T1=%.1f T2=%.1f T3=%.1f) Sem=%.1f TFIDF=%.1f",
        final_score,
        deterministic_pipeline,
        use_llm,
        clamped_llm,
        bonus,
        technical_score,
        tiered_eval["tier1_score"],
        tiered_eval["tier2_score"],
        tiered_eval["tier3_score"],
        semantic_display,
        tfidf_display,
    )

    return {
        "overall_score": round(final_score, 2),
        "tiered_evaluation": tiered_eval,
        "certification_bonus": round(bonus, 2),
        "breakdown": {
            "technical_score": round(technical_score, 2),
            "soft_skills_score": round(soft_skills_score, 2),
            "action_verbs_score": round(action_verbs_score, 2),
            "keyword_score": round(keyword_score, 2),
            "quality_score": round(quality_score, 2),
            "semantic_similarity_score": round(semantic_display, 2),
            "tfidf_relevance_score": round(tfidf_display, 2),
            "deterministic_score": round(deterministic_pipeline, 2),
            "llm_score": round(clamped_llm * 100.0, 2) if use_llm else None,
            "certification_bonus": round(bonus, 2),
            "tier_scores": {
                "tier1": tiered_eval["tier1_score"],
                "tier2": tiered_eval["tier2_score"],
                "tier3": tiered_eval["tier3_score"],
            },
            "weights": {
                **det_weights,
                "hybrid_deterministic": 0.75 if use_llm else 1.0,
                "hybrid_llm": 0.25 if use_llm else 0.0,
            },
        },
    }
