"""
role_service.py
===============
Service for looking up job roles and their required skills/certifications.

Refactored from CSV-based pandas reads to the Repository Pattern data layer.
Retains rapidfuzz for fuzzy role-name matching when exact match fails.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from rapidfuzz import process, fuzz, utils

from app.services.data_repository import get_repository

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical role aliases (maps UI/Onboarding short names to dictionary keys)
# ---------------------------------------------------------------------------
ROLE_ALIASES: Dict[str, str] = {
    "full stack": "full stack developer",
    "full-stack": "full stack developer",
    "fullstack": "full stack developer",
    "full stack engineer": "full stack developer",
    "full-stack developer": "full stack developer",
    "full-stack engineer": "full stack developer",
    "fullstack developer": "full stack developer",
    "fullstack engineer": "full stack developer",
    "frontend": "front end developer",
    "front end": "front end developer",
    "front-end": "front end developer",
    "frontend engineer": "front end developer",
    "front-end engineer": "front end developer",
    "front end engineer": "front end developer",
    "frontend developer": "front end developer",
    "front-end developer": "front end developer",
    "backend": "back end developer",
    "back end": "back end developer",
    "back-end": "back end developer",
    "backend engineer": "back end developer",
    "back-end engineer": "back end developer",
    "back end engineer": "back end developer",
    "backend developer": "back end developer",
    "back-end developer": "back end developer",
    "ai/ml engineer": "machine learning engineer",
    "ai/ml": "machine learning engineer",
    "ai ml engineer": "machine learning engineer",
    "ml engineer": "machine learning engineer",
    "machine learning": "machine learning engineer",
    "ml": "machine learning engineer",
    "ai engineer": "artificial intelligence engineer",
    "ai": "artificial intelligence engineer",
    "artificial intelligence": "artificial intelligence engineer",
    "sde": "software development engineer",
    "swe": "software engineer",
    "software": "software engineer",
    "software eng": "software engineer",
    "devops": "devops engineer",
    "sre": "sre engineer",
    "site reliability engineer": "sre engineer",
    "cloud": "cloud engineer",
    "data science": "data scientist",
    "ds": "data scientist",
    "data analytics": "data analyst",
    "qa": "qa engineer",
    "qa automation": "qa engineer",
    "quality assurance engineer": "qa engineer",
    "ui/ux": "ux/ui designer",
    "ui/ux designer": "ux/ui designer",
    "ux/ui": "ux/ui designer",
    "ui ux designer": "ux/ui designer",
    "pm": "product manager",
    "cybersecurity": "cybersecurity engineer",
    "security": "security engineer",
    "infosec": "cybersecurity engineer",
    "mobile": "mobile developer",
    "mobile engineer": "mobile developer",
}


def _normalize_role_text(role_name: str) -> str:
    return re.sub(r"\s+", " ", (role_name or "").strip().lower())


_SENIORITY_PREFIX_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[- ]level|entry|fresher|intern|graduate|associate|trainee|"
    r"mid[- ]level|mid|senior|sr\.?|lead|staff|principal)\b",
    re.IGNORECASE,
)

_INFRA_ROLE_KEYWORDS = ("devops", "sre", "cloud", "build", "infrastructure", "platform")
_TIER3_INFRA_TERMS = frozenset({
    "kubernetes", "helm", "argocd", "terraform", "infrastructure as code",
    "aws cloudformation", "ansible", "puppet", "chef", "configuration management",
    "build systems", "jenkins", "spinnaker", "tekton", "kubeflow", "istio",
})


def infer_role_seniority(role_name: Optional[str]) -> str:
    """Infer target role seniority: 'junior' | 'mid' | 'senior'."""
    low = _normalize_role_text(role_name or "")
    if re.search(r"\b(junior|jr\.?|entry[- ]level|entry|fresher|intern|graduate|associate|trainee)\b", low):
        return "junior"
    if re.search(r"\b(senior|sr\.?|lead|staff|principal|architect)\b", low):
        return "senior"
    return "mid"


def _strip_seniority(norm_role: str) -> str:
    stripped = _SENIORITY_PREFIX_RE.sub("", norm_role)
    return re.sub(r"\s+", " ", stripped).strip(" -_/")


def resolve_role_key(role_name: str) -> Optional[str]:
    """
    Resolve a user/UI role string to a canonical key in the roles dictionary.

    Resolution order:
        1. Exact case-insensitive key match.
        2. Canonical ROLE_ALIASES mapping (with and without seniority prefix).
        3. Exact case-insensitive match against entry display_name.
        4. Case-insensitive rapidfuzz WRatio fuzzy match (threshold >= 70) on stripped role.
    """
    norm = _normalize_role_text(role_name)
    if not norm:
        return None

    repo = get_repository()
    roles_dict = repo.get_roles_dictionary()
    if not roles_dict:
        return None

    candidates = [norm]
    stripped = _strip_seniority(norm)
    if stripped and stripped != norm:
        candidates.append(stripped)

    for cand in candidates:
        if cand in roles_dict:
            return cand
        aliased = ROLE_ALIASES.get(cand)
        if aliased and aliased in roles_dict:
            logger.info("Alias match: '%s' -> '%s'", role_name, aliased)
            return aliased
        for key, entry in roles_dict.items():
            if _normalize_role_text(entry.get("display_name", "")) == cand:
                return key

    query_for_fuzzy = stripped or norm
    keys = list(roles_dict.keys())
    match = process.extractOne(
        query_for_fuzzy,
        keys,
        scorer=fuzz.WRatio,
        processor=utils.default_process,
    )
    if match and match[1] >= 70:
        logger.info("Fuzzy match: '%s' -> '%s' (score: %.1f)", role_name, match[0], match[1])
        return match[0]

    logger.warning(
        "No match found for role '%s' (best fuzzy score: %.1f)",
        role_name,
        match[1] if match else 0,
    )
    return None


def get_role_entry(role_name: str) -> Optional[Dict[str, Any]]:
    """Return the full roles-dictionary entry for a role string (alias/fuzzy aware)."""
    key = resolve_role_key(role_name)
    if key is None:
        return None
    return get_repository().get_roles_dictionary().get(key)


# ---------------------------------------------------------------------------
# GET ALL ROLES (USED BY API)
# ---------------------------------------------------------------------------

def get_all_roles() -> List[str]:
    """
    Return a list of all known job role display names.

    Previously loaded from CSV via pandas on every call.
    Now served from LRU-cached JSON via the repository.
    """
    repo = get_repository()
    roles: List[str] = repo.get_all_role_names()
    logger.debug("get_all_roles() returned %d roles", len(roles))
    return roles


# ---------------------------------------------------------------------------
# GET ROLE REQUIREMENTS (USED IN ATS PIPELINE)
# ---------------------------------------------------------------------------

def get_role_requirements(role_name: str) -> List[str]:
    """
    Return technical skills required for a given role (certifications excluded — bonus only).
    """
    entry = get_role_entry(role_name)
    if entry is None:
        return []

    tiered = entry.get("tiered_skills")
    if isinstance(tiered, dict):
        seen: set[str] = set()
        flat: List[str] = []
        for tier_key in ("tier1", "tier2", "tier3"):
            for grp in tiered.get(tier_key, []):
                for opt in grp.get("options", []):
                    opt_low = opt.strip().lower()
                    if opt_low and opt_low not in seen:
                        seen.add(opt_low)
                        flat.append(opt_low)
        if flat:
            return flat

    skills: List[str] = list(entry.get("skills", []))
    logger.info("Resolved role '%s' — %d technical skills (certifications excluded)", role_name, len(skills))
    return skills


def get_role_certifications(role_name: str) -> List[str]:
    """Return optional bonus certifications associated with a role."""
    entry = get_role_entry(role_name)
    if entry is None:
        return []
    return list(entry.get("certifications", []))


def get_role_tiered_concepts(role_name: str) -> Dict[str, Any]:
    """
    Return seniority-calibrated 3-tier concept buckets and synthesized JD text
    for the target role.

    On Junior/Mid non-DevOps roles: Tier 1 = 60%, Tier 2 = 30%, Tier 3 = 10%.
    On Senior or DevOps/SRE/Cloud roles: infrastructure/orchestration tools
    are promoted into Tier 1/Tier 2 (weights 0.55 / 0.35 / 0.10).
    """
    seniority = infer_role_seniority(role_name)
    norm_role = _normalize_role_text(role_name)
    is_infra_role = any(k in norm_role for k in _INFRA_ROLE_KEYWORDS)
    entry = get_role_entry(role_name) or {}

    tiered = entry.get("tiered_skills")
    if isinstance(tiered, dict):
        tier1 = [dict(g) for g in tiered.get("tier1", [])]
        tier2 = [dict(g) for g in tiered.get("tier2", [])]
        tier3 = [dict(g) for g in tiered.get("tier3", [])]
    else:
        raw_skills = [s.strip().lower() for s in entry.get("skills", []) if s and s.strip()]
        t1_raw, t2_raw, t3_raw = [], [], []
        for idx, sk in enumerate(raw_skills):
            if sk in _TIER3_INFRA_TERMS and not is_infra_role:
                t3_raw.append(sk)
            elif idx < max(1, (len(raw_skills) + 1) // 2):
                t1_raw.append(sk)
            else:
                t2_raw.append(sk)
        tier1 = [{"concept": s.title(), "options": [s]} for s in t1_raw]
        tier2 = [{"concept": s.title(), "options": [s]} for s in t2_raw]
        tier3 = [{"concept": s.title(), "options": [s]} for s in t3_raw]

    # On Senior or DevOps roles, promote Tier 3 orchestration/IaC concepts into Tier 2
    if (seniority == "senior" or is_infra_role) and tier3:
        tier2 = tier2 + tier3
        tier3 = []
        weights = {"tier1": 0.60, "tier2": 0.40, "tier3": 0.00}
    else:
        weights = {"tier1": 0.60, "tier2": 0.30, "tier3": 0.10}

    # Synthesize dense canonical role JD text for semantic + TF-IDF alignment
    t1_terms = [opt for g in tier1 for opt in g.get("options", [])[:4]]
    t2_terms = [opt for g in tier2 for opt in g.get("options", [])[:3]]
    display = entry.get("display_name") or role_name
    synthesized_jd = (
        f"Target Role: {role_name} ({display}, {seniority} level). "
        f"Core Primitives: {', '.join(t1_terms)}. "
        f"Supporting Production Ecosystem: {', '.join(t2_terms)}."
    ).strip()

    return {
        "seniority": seniority,
        "is_infra_role": is_infra_role,
        "tier1": tier1,
        "tier2": tier2,
        "tier3": tier3,
        "weights": weights,
        "synthesized_jd": synthesized_jd,
    }