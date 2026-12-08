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


def resolve_role_key(role_name: str) -> Optional[str]:
    """
    Resolve a user/UI role string to a canonical key in the roles dictionary.

    Resolution order:
        1. Exact case-insensitive key match.
        2. Canonical ROLE_ALIASES mapping.
        3. Exact case-insensitive match against entry display_name.
        4. Case-insensitive rapidfuzz WRatio fuzzy match (threshold >= 70).
    """
    norm = _normalize_role_text(role_name)
    if not norm:
        return None

    repo = get_repository()
    roles_dict = repo.get_roles_dictionary()
    if not roles_dict:
        return None

    if norm in roles_dict:
        return norm

    aliased = ROLE_ALIASES.get(norm)
    if aliased and aliased in roles_dict:
        logger.info("Alias match: '%s' -> '%s'", role_name, aliased)
        return aliased

    for key, entry in roles_dict.items():
        if _normalize_role_text(entry.get("display_name", "")) == norm:
            return key

    keys = list(roles_dict.keys())
    match = process.extractOne(
        norm,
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
    Return a combined list of skills and certifications required for a given role.

    Uses canonical alias normalization, exact lookup, and case-insensitive
    rapidfuzz fallback via resolve_role_key().
    """
    entry = get_role_entry(role_name)
    if entry is None:
        return []

    combined: List[str] = list(entry.get("skills", []))
    combined.extend(entry.get("certifications", []))
    logger.info("Resolved role '%s' — %d requirements", role_name, len(combined))
    return combined