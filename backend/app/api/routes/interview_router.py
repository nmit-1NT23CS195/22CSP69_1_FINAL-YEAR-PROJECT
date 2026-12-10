"""
interview_router.py — Module D: Video-Based Mock Interview
==========================================================
FastAPI router exposing two endpoints:

  GET  /api/interview/questions   — Fetch 5 questions for a target role.
  POST /api/interview/submit      — Accept 5 video uploads, process them
                                    concurrently, evaluate answers with one
                                    batched LLM call, and return a full report.

Architectural constraints enforced here:
  * ``asyncio.to_thread`` wraps all CPU-bound ``MediaProcessor.process_video``
    calls to prevent event-loop stalls.
  * ALL temporary files (video + extracted WAV) are deleted in a ``finally``
    block regardless of success or failure.
  * A single video failure does NOT abort the remaining 4 evaluations —
    ``asyncio.gather(..., return_exceptions=True)`` is used and each exception
    is converted to a stub result.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import tempfile
from datetime import datetime, timezone
from statistics import mean
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.security import get_current_user_id
from app.core.uploads import ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_BYTES, read_upload_with_limit
from app.db.database import get_db
from app.db.models import AssessmentEvent, InterviewQuestion, InterviewResult
from app.services.interview_evaluation_service import get_interview_evaluator
from app.services.media_processing_service import MediaProcessor

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Hardcoded fallback questions — used to pad when the DB has fewer than 5
# rows for the requested role.  Covers the most common placement scenarios.
# ---------------------------------------------------------------------------
_FALLBACK_QUESTIONS: list[dict] = [
    {
        "id": -1,
        "question_text": "Tell me about yourself and your background.",
        "question_type": "behavioral",
        "difficulty": "easy",
        "rubric": (
            "Look for a structured self-introduction covering education, relevant "
            "experience, and career goals. Award points for conciseness, relevance "
            "to the role, and professional tone."
        ),
        "tags": ["introduction", "communication"],
    },
    {
        "id": -2,
        "question_text": (
            "Describe a challenging project you worked on. What was your role, "
            "what obstacles did you face, and what was the outcome?"
        ),
        "question_type": "behavioral",
        "difficulty": "medium",
        "rubric": (
            "Evaluate using the STAR framework: Situation clarity, specific Task "
            "ownership, concrete Actions taken, and measurable Result. Deduct for "
            "vague or hypothetical answers."
        ),
        "tags": ["STAR", "problem-solving", "teamwork"],
    },
    {
        "id": -3,
        "question_text": (
            "Explain the difference between a stack and a queue, and give a "
            "real-world use-case for each."
        ),
        "question_type": "technical",
        "difficulty": "easy",
        "rubric": (
            "Award full marks for correct LIFO vs FIFO explanation, appropriate "
            "use-cases (e.g. undo-redo for stack; print spooler/BFS for queue), "
            "and clear articulation. Partial marks for correct concept with weak example."
        ),
        "tags": ["data-structures", "fundamentals"],
    },
    {
        "id": -4,
        "question_text": "Where do you see yourself in the next 3 to 5 years?",
        "question_type": "behavioral",
        "difficulty": "easy",
        "rubric": (
            "Look for realistic career goals aligned with the applied role, "
            "evidence of self-awareness, and genuine motivation. Flag overly "
            "generic or company-specific answers."
        ),
        "tags": ["career-goals", "motivation"],
    },
    {
        "id": -5,
        "question_text": (
            "What is the time complexity of searching in a balanced BST versus "
            "an unsorted array? Explain your reasoning."
        ),
        "question_type": "technical",
        "difficulty": "medium",
        "rubric": (
            "Full marks: O(log n) for balanced BST with correct justification "
            "(height ≈ log n), O(n) for linear scan. Partial: correct values "
            "without justification. Zero: incorrect values."
        ),
        "tags": ["algorithms", "complexity", "data-structures"],
    },
    {
        "id": -6,
        "question_text": (
            "Tell me about a time you disagreed with a team member. How did you "
            "resolve it?"
        ),
        "question_type": "behavioral",
        "difficulty": "medium",
        "rubric": (
            "Assess empathy, communication strategy, and outcome. Reward "
            "collaborative resolution over 'I convinced them I was right.' "
            "STAR structure expected."
        ),
        "tags": ["conflict-resolution", "teamwork", "STAR"],
    },
    {
        "id": -7,
        "question_text": "Explain REST vs GraphQL and when you would choose each.",
        "question_type": "technical",
        "difficulty": "medium",
        "rubric": (
            "Award points for: REST statelessness/HTTP verbs, GraphQL single "
            "endpoint/query flexibility, over-fetching/under-fetching contrast, "
            "and a justified real-world scenario for each. Deduct for factual errors."
        ),
        "tags": ["api-design", "REST", "GraphQL"],
    },
    {
        "id": -8,
        "question_text": "What is your greatest strength and how have you demonstrated it professionally?",
        "question_type": "behavioral",
        "difficulty": "easy",
        "rubric": (
            "Look for a specific, role-relevant strength backed by a concrete "
            "example. Generic self-praise without evidence should score low."
        ),
        "tags": ["self-awareness", "communication"],
    },
]


# ---------------------------------------------------------------------------
# Canonical role aliasing & strict difficulty helpers
# ---------------------------------------------------------------------------
_ROLE_ALIASES: dict[str, str] = {
    "full stack": "Full Stack Developer",
    "fullstack": "Full Stack Developer",
    "full-stack": "Full Stack Developer",
    "full stack developer": "Full Stack Developer",
    "full stack engineer": "Full Stack Developer",
    "fullstack developer": "Full Stack Developer",
    "fullstack engineer": "Full Stack Developer",
    "mern": "Full Stack Developer",
    "mern developer": "Full Stack Developer",
    "backend": "Backend Developer",
    "backend dev": "Backend Developer",
    "backend engineer": "Backend Developer",
    "backend developer": "Backend Developer",
    "frontend": "Frontend Developer",
    "frontend dev": "Frontend Developer",
    "frontend engineer": "Frontend Developer",
    "frontend developer": "Frontend Developer",
    "data analyst": "Data Analyst",
    "data analytics": "Data Analyst",
    "data": "Data Analyst",
    "ml": "ML Engineer",
    "ml engineer": "ML Engineer",
    "machine learning": "ML Engineer",
    "machine learning engineer": "ML Engineer",
    "ai engineer": "ML Engineer",
    "ai/ml engineer": "ML Engineer",
    "ai ml engineer": "ML Engineer",
    "data scientist": "ML Engineer",
    "devops": "DevOps Engineer",
    "devops engineer": "DevOps Engineer",
    "sre": "DevOps Engineer",
    "cloud engineer": "DevOps Engineer",
    "software engineer": "Software Engineer",
    "sde": "Software Engineer",
    "swe": "Software Engineer",
    "software developer": "Software Engineer",
}

_ADJACENT_DIFFICULTIES: dict[str, tuple[str, ...]] = {
    "easy": ("medium",),
    "medium": ("easy", "hard"),
    "hard": ("medium",),
}


def normalize_role(role: Optional[str]) -> str:
    """Map frontend/ATS role variants deterministically to canonical DB role names."""
    if not role:
        return "Software Engineer"
    cleaned = " ".join(role.strip().lower().replace("_", " ").replace("/", " / ").split())
    cleaned_no_slash = " ".join(cleaned.replace("/", " ").split())
    if cleaned in _ROLE_ALIASES:
        return _ROLE_ALIASES[cleaned]
    if cleaned_no_slash in _ROLE_ALIASES:
        return _ROLE_ALIASES[cleaned_no_slash]
    # Substring fallback across known aliases (longest key first)
    for alias in sorted(_ROLE_ALIASES.keys(), key=len, reverse=True):
        if alias in cleaned_no_slash:
            return _ROLE_ALIASES[alias]
    return "Software Engineer"


def normalize_difficulty(difficulty: Optional[str]) -> str:
    """Normalize difficulty strictly to 'easy' | 'medium' | 'hard'."""
    d = (difficulty or "medium").strip().lower()
    return d if d in {"easy", "medium", "hard"} else "medium"


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------
class QuestionOut(BaseModel):
    id: int
    role: Optional[str] = None
    question_text: str
    question_type: str
    difficulty: str
    tags: Optional[list] = None


class QuestionsResponse(BaseModel):
    role: str
    normalized_role: str
    requested_difficulty: str
    difficulty_mismatch_count: int = 0
    questions: List[QuestionOut]
    personalized_count: int = 0
    source: str  # 'database' | 'fallback' | 'mixed'


# ---------------------------------------------------------------------------
# GET /api/interview/questions
# ---------------------------------------------------------------------------
@router.get(
    "/questions",
    response_model=QuestionsResponse,
    summary="Fetch 5 skill-aware interview questions with strict difficulty matching",
    tags=["Mock Interview"],
)
async def get_interview_questions(
    role: str = "Software Engineer",
    difficulty: str = "medium",
    skills: Optional[str] = None,
    question_type: Optional[str] = None,
    db: Session = Depends(get_db),
) -> QuestionsResponse:
    """Return 5 unique interview questions assembled across skill, role-core, and behavioral slots.

    Priority order (strict difficulty preservation):
      - Priority 1: Exact ``normalized_role`` (or matched ``skills`` tag) + exact ``difficulty``.
      - Priority 2: Relax ``role`` to ``"Software Engineer"`` / ``"General"`` (then any role)
                    while keeping ``difficulty`` strictly unchanged.
      - Priority 3: Last resort only — relax to an *adjacent* difficulty
                    (``easy -> medium``, ``hard -> medium``, ``medium -> easy/hard``).
                    Never jumps directly from ``easy`` to ``hard`` or vice versa.
    """
    canonical_role = normalize_role(role)
    canonical_role_low = canonical_role.lower()
    difficulty_normalised = normalize_difficulty(difficulty)
    adjacent_diffs = _ADJACENT_DIFFICULTIES[difficulty_normalised]

    parsed_skills: list[str] = []
    if skills:
        seen_s: set[str] = set()
        for raw_s in skills.split(","):
            norm_s = raw_s.strip().lower()
            if norm_s and norm_s not in seen_s:
                seen_s.add(norm_s)
                parsed_skills.append(norm_s)

    def _row_to_dict(row: InterviewQuestion) -> dict:
        return {
            "id": row.id,
            "role": (row.role or "General").strip(),
            "role_low": (row.role or "general").strip().lower(),
            "question_text": row.question_text,
            "question_type": (row.question_type or "technical").strip().lower(),
            "difficulty": normalize_difficulty(row.difficulty),
            "rubric": row.rubric,
            "tags": [str(t).strip().lower() for t in (row.tags or []) if str(t).strip()],
        }

    all_db_rows = [_row_to_dict(r) for r in db.query(InterviewQuestion).all()]

    def _tags_match_skills(q_tags: list[str], skill_list: list[str]) -> list[str]:
        if not q_tags or not skill_list:
            return []
        tag_set = set(q_tags)
        matched = []
        for sk in skill_list:
            if sk in tag_set or any(sk in t or t in sk for t in tag_set if len(t) >= 2 and len(sk) >= 2):
                matched.append(sk)
        return matched

    selected: list[dict] = []
    seen_ids: set[int] = set()
    personalized_count = 0

    def _pick(pool: list[dict], count: int) -> list[dict]:
        avail = [q for q in pool if q["id"] not in seen_ids]
        if not avail or count <= 0:
            return []
        chosen = random.sample(avail, min(count, len(avail)))
        for q in chosen:
            seen_ids.add(q["id"])
        return chosen

    # Legacy optional question_type filter override (keeps strict difficulty)
    if question_type:
        qt_norm = question_type.strip().lower()
        p1 = [
            q for q in all_db_rows
            if q["question_type"] == qt_norm
            and q["difficulty"] == difficulty_normalised
            and (q["role_low"] == canonical_role_low or (qt_norm == "behavioral" and q["role_low"] == "general"))
        ]
        selected.extend(_pick(p1, 5))
        if len(selected) < 5:
            p2 = [
                q for q in all_db_rows
                if q["question_type"] == qt_norm and q["difficulty"] == difficulty_normalised
            ]
            selected.extend(_pick(p2, 5 - len(selected)))
        if len(selected) < 5:
            for adj in adjacent_diffs:
                p3 = [q for q in all_db_rows if q["question_type"] == qt_norm and q["difficulty"] == adj]
                selected.extend(_pick(p3, 5 - len(selected)))
        source = "database" if len(selected) == 5 else ("fallback" if not selected else "mixed")
        if len(selected) < 5:
            fb = [
                {**q, "role": "General", "role_low": "general"}
                for q in _FALLBACK_QUESTIONS if q["id"] not in seen_ids
            ]
            fb_same = [q for q in fb if q["difficulty"] == difficulty_normalised]
            selected.extend(_pick(fb_same, 5 - len(selected)))
            if len(selected) < 5:
                for adj in adjacent_diffs:
                    selected.extend(_pick([q for q in fb if q["difficulty"] == adj], 5 - len(selected)))
        mismatch = sum(1 for q in selected if q["difficulty"] != difficulty_normalised)
        return QuestionsResponse(
            role=canonical_role_low,
            normalized_role=canonical_role,
            requested_difficulty=difficulty_normalised,
            difficulty_mismatch_count=mismatch,
            questions=[
                QuestionOut(
                    id=q["id"], role=q.get("role"), question_text=q["question_text"],
                    question_type=q["question_type"], difficulty=q["difficulty"],
                    rubric=q["rubric"], tags=q.get("tags"),
                )
                for q in selected
            ],
            personalized_count=0,
            source=source,
        )

    # ── Slots 1–2: Resume skill-personalized technical questions (EXACT difficulty) ─
    if parsed_skills:
        skill_candidates = []
        for q in all_db_rows:
            if q["id"] in seen_ids:
                continue
            if q["question_type"] != "technical" or q["difficulty"] != difficulty_normalised:
                continue
            matched_sk = _tags_match_skills(q["tags"], parsed_skills)
            if matched_sk:
                if q["role_low"] == canonical_role_low:
                    role_pref = 0
                elif q["role_low"] in ("general", "software engineer"):
                    role_pref = 1
                else:
                    role_pref = 2
                best_skill_idx = min(parsed_skills.index(ms) for ms in matched_sk)
                skill_candidates.append((role_pref, best_skill_idx, -len(matched_sk), q, matched_sk[0]))

        if skill_candidates:
            random.shuffle(skill_candidates)
            skill_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            used_skills: set[str] = set()
            for _, _, _, q, primary_sk in skill_candidates:
                if len(selected) >= 2:
                    break
                if q["id"] not in seen_ids and primary_sk not in used_skills:
                    selected.append(q)
                    seen_ids.add(q["id"])
                    used_skills.add(primary_sk)
                    personalized_count += 1
            for _, _, _, q, _ in skill_candidates:
                if len(selected) >= 2:
                    break
                if q["id"] not in seen_ids:
                    selected.append(q)
                    seen_ids.add(q["id"])
                    personalized_count += 1

    # ── Slots 1–4 remainder: Priority 1 — Exact role + exact difficulty (technical) ─
    if len(selected) < 4:
        p1_tech = [
            q for q in all_db_rows
            if q["question_type"] == "technical"
            and q["difficulty"] == difficulty_normalised
            and q["role_low"] == canonical_role_low
        ]
        selected.extend(_pick(p1_tech, 4 - len(selected)))

    # ── Priority 2 — Relax role to Software Engineer / General (STRICT exact difficulty) ─
    if len(selected) < 4:
        p2_swe_gen = [
            q for q in all_db_rows
            if q["question_type"] == "technical"
            and q["difficulty"] == difficulty_normalised
            and q["role_low"] in ("software engineer", "general")
        ]
        selected.extend(_pick(p2_swe_gen, 4 - len(selected)))

    if len(selected) < 4:
        p2_any_role = [
            q for q in all_db_rows
            if q["question_type"] == "technical"
            and q["difficulty"] == difficulty_normalised
        ]
        selected.extend(_pick(p2_any_role, 4 - len(selected)))

    # ── Priority 3 — Last resort: adjacent difficulty ONLY (never easy <-> hard) ─
    if len(selected) < 4:
        for adj_diff in adjacent_diffs:
            p3_role = [
                q for q in all_db_rows
                if q["question_type"] == "technical"
                and q["difficulty"] == adj_diff
                and q["role_low"] in (canonical_role_low, "software engineer", "general")
            ]
            selected.extend(_pick(p3_role, 4 - len(selected)))
            if len(selected) < 4:
                p3_any = [
                    q for q in all_db_rows
                    if q["question_type"] == "technical" and q["difficulty"] == adj_diff
                ]
                selected.extend(_pick(p3_any, 4 - len(selected)))
            if len(selected) >= 4:
                break

    # ── Slot 5: Behavioral STAR question (STRICT exact difficulty first) ───────
    if len(selected) < 5:
        beh_p1 = [
            q for q in all_db_rows
            if q["question_type"] == "behavioral"
            and q["difficulty"] == difficulty_normalised
            and q["role_low"] in (canonical_role_low, "general", "software engineer")
        ]
        selected.extend(_pick(beh_p1, 1))

    if len(selected) < 5:
        beh_p2 = [
            q for q in all_db_rows
            if q["question_type"] == "behavioral"
            and q["difficulty"] == difficulty_normalised
        ]
        selected.extend(_pick(beh_p2, 1))

    if len(selected) < 5:
        for adj_diff in adjacent_diffs:
            beh_p3 = [
                q for q in all_db_rows
                if q["question_type"] == "behavioral" and q["difficulty"] == adj_diff
            ]
            selected.extend(_pick(beh_p3, 1))
            if len(selected) >= 5:
                break

    # ── Final DB safety pad (exact diff -> adjacent diff) ─────────────────────
    if len(selected) < 5:
        selected.extend(_pick(
            [q for q in all_db_rows if q["difficulty"] == difficulty_normalised],
            5 - len(selected),
        ))
    if len(selected) < 5:
        for adj_diff in adjacent_diffs:
            selected.extend(_pick(
                [q for q in all_db_rows if q["difficulty"] == adj_diff],
                5 - len(selected),
            ))

    source = "database"
    if len(selected) < 5:
        fb_pool = [
            {**q, "role": "General", "role_low": "general"}
            for q in _FALLBACK_QUESTIONS if q["id"] not in seen_ids
        ]
        before = len(selected)
        selected.extend(_pick(
            [q for q in fb_pool if q["difficulty"] == difficulty_normalised],
            5 - len(selected),
        ))
        if len(selected) < 5:
            for adj_diff in adjacent_diffs:
                selected.extend(_pick(
                    [q for q in fb_pool if q["difficulty"] == adj_diff],
                    5 - len(selected),
                ))
        source = "fallback" if before == 0 else "mixed"
        logger.warning(
            "Insufficient DB questions for role=%r (%s) difficulty=%r — padded %d from static fallbacks.",
            role, canonical_role, difficulty_normalised, len(selected) - before,
        )

    mismatch_count = sum(1 for q in selected if q["difficulty"] != difficulty_normalised)
    questions_out = [
        QuestionOut(
            id=q["id"],
            role=q["role"],
            question_text=q["question_text"],
            question_type=q["question_type"],
            difficulty=q["difficulty"],
            tags=q.get("tags"),
        )
        for q in selected
    ]
    return QuestionsResponse(
        role=canonical_role_low,
        normalized_role=canonical_role,
        requested_difficulty=difficulty_normalised,
        difficulty_mismatch_count=mismatch_count,
        questions=questions_out,
        personalized_count=personalized_count,
        source=source,
    )


# ---------------------------------------------------------------------------
# POST /api/interview/submit
# ---------------------------------------------------------------------------
@router.post(
    "/submit",
    summary="Submit 5 video responses for evaluation",
    tags=["Mock Interview"],
)
async def submit_interview(
    video_1: UploadFile = File(..., description="Video for question 1"),
    video_2: UploadFile = File(..., description="Video for question 2"),
    video_3: UploadFile = File(..., description="Video for question 3"),
    video_4: UploadFile = File(..., description="Video for question 4"),
    video_5: UploadFile = File(..., description="Video for question 5"),
    question_ids: str = Form(
        ...,
        description='JSON-encoded list of 5 question IDs, e.g. "[1,2,3,4,5]"',
    ),
    target_role: str = Form(
        "general",
        description="Target role string used to tag the saved result (e.g. 'backend developer').",
    ),
    user_id: str = Form(
        "default_user",
        description="Caller identifier (email or UUID). Defaults to 'default_user' if omitted.",
    ),
    difficulty: str = Form(
        "medium",
        description="Difficulty level selected by the user: 'easy', 'medium', or 'hard'.",
    ),
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Accept 5 video uploads + 5 question IDs, process and evaluate them.

    Processing pipeline per video (runs concurrently via ``asyncio.gather``):
      1. Save upload to a temp ``.webm`` file.
      2. ``MediaProcessor.process_video`` (in a thread) → transcript + metrics.
      3. All 5 transcripts batched into ONE ``InterviewEvaluator.evaluate`` call.
      4. Composite score computed; full JSON report returned.

    Failure isolation: an error on any single video produces a stub result with
    ``errors`` populated; the other 4 evaluations continue unaffected.
    """
    # -- Parse & validate question IDs -----------------------------------------
    try:
        q_ids: list[int] = json.loads(question_ids)
        if not isinstance(q_ids, list) or len(q_ids) != 5:
            raise ValueError("Must provide exactly 5 question IDs.")
        q_ids = [int(qid) for qid in q_ids]
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid question_ids: {exc}",
        ) from exc

    # -- Fetch questions from DB (fallback rows have negative ids) -------------
    db_questions: list[dict] = []
    for qid in q_ids:
        if qid < 0:
            # Fallback question — look up in _FALLBACK_QUESTIONS
            fb = next((q for q in _FALLBACK_QUESTIONS if q["id"] == qid), None)
            if fb is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Fallback question id={qid} not found.",
                )
            db_questions.append(fb)
        else:
            row = db.query(InterviewQuestion).filter(InterviewQuestion.id == qid).first()
            if row is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"InterviewQuestion id={qid} not found in database.",
                )
            db_questions.append(
                {
                    "id": row.id,
                    "question_text": row.question_text,
                    "question_type": row.question_type,
                    "difficulty": row.difficulty,
                    "rubric": row.rubric,
                    "tags": row.tags,
                }
            )

    uploads: list[UploadFile] = [video_1, video_2, video_3, video_4, video_5]
    temp_paths: list[str] = []

    # -- Save uploads, process & evaluate (cleanup guaranteed by finally) -----
    try:
        for upload in uploads:
            raw_ext = os.path.splitext(upload.filename or "")[1].strip().lower()
            suffix = raw_ext if raw_ext in ALLOWED_VIDEO_EXTENSIONS else ".webm"
            contents = await read_upload_with_limit(upload, MAX_VIDEO_BYTES, check_pdf_magic=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(contents)
                temp_paths.append(tmp.name)
            logger.debug("Saved upload %r → %s", upload.filename, temp_paths[-1])

        processor = MediaProcessor()

        # Run all 5 videos concurrently; return_exceptions keeps failures local.
        raw_results = await asyncio.gather(
            *[asyncio.to_thread(processor.process_video, path) for path in temp_paths],
            return_exceptions=True,
        )

        # Normalise results — convert exceptions to stub dicts
        processing_errors: list[Optional[str]] = []
        results: list[dict] = []
        for i, res in enumerate(raw_results):
            if isinstance(res, Exception):
                err_msg = f"Video {i + 1} processing failed: {res}"
                logger.error(err_msg)
                processing_errors.append(err_msg)
                results.append(
                    {
                        "transcript": "",
                        "acoustics": {},
                        "vision": {},
                        "errors": [str(res)],
                    }
                )
            else:
                processing_errors.append(None)
                results.append(res)

        # -- Build inputs for evaluator ----------------------------------------
        transcripts: list[str] = [r.get("transcript", "") for r in results]
        questions_text: list[str] = [q["question_text"] for q in db_questions]
        rubrics: list[str] = [q["rubric"] for q in db_questions]
        difficulties: list[str] = [q["difficulty"] for q in db_questions]

        # -- Single batched LLM evaluation call --------------------------------
        evaluator = get_interview_evaluator()
        evaluation = await evaluator.evaluate(
            questions=questions_text,
            transcripts=transcripts,
            rubrics=rubrics,
            difficulties=difficulties,
        )
        if getattr(evaluation, "evaluation_failed", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="AI interview grader temporarily rate-limited; please retry submission",
            )

        # -- Composite score (difficulty-adjusted, computed inside evaluator) --
        scores = [ev.weighted_score for ev in evaluation.evaluations]
        raw_composite   = round(mean(scores) if scores else 0.0, 2)
        composite_score = evaluation.adjusted_composite_score

        # -- Build the full report payload -------------------------------------
        generated_at = datetime.now(timezone.utc).isoformat()
        report = {
            "composite_score": composite_score,
            "difficulty": difficulty.strip().lower() or "medium",
            "difficulty_multiplier": evaluation.difficulty_multiplier,
            "raw_composite_score": round(mean([ev.weighted_score for ev in evaluation.evaluations]) if evaluation.evaluations else 0.0, 2),
            "total_questions": 5,
            "evaluations": [ev.model_dump() for ev in evaluation.evaluations],
            "acoustic_metrics": [r.get("acoustics", {}) for r in results],
            "vision_metrics": [r.get("vision", {}) for r in results],
            "questions": [
                {
                    "id": q["id"],
                    "question_text": q["question_text"],
                    "question_type": q["question_type"],
                    "difficulty": q["difficulty"],
                }
                for q in db_questions
            ],
            "processing_errors": processing_errors,
            "generated_at": generated_at,
        }

        # -- Persist InterviewResult + AssessmentEvent in same transaction -----
        # Non-fatal: a DB write failure must NOT prevent the client from
        # receiving the evaluation report it already paid compute cost for.
        result_id: Optional[int] = None
        norm_user = current_user_id
        norm_role = (target_role or "general").strip().lower() or "general"
        norm_diff = (difficulty or "medium").strip().lower() or "medium"
        normalized_score = round(min(max(composite_score / 100.0, 0.0), 1.0), 4)

        try:
            db_result = InterviewResult(
                user_id=norm_user,
                target_role=norm_role,
                difficulty=norm_diff,
                overall_score=composite_score,
                normalized_score=normalized_score,
                detailed_report=report,
            )
            db.add(db_result)
            db.flush()  # populate db_result.id before adding AssessmentEvent

            assessment_event = AssessmentEvent(
                user_id=norm_user,
                module_type="interview",
                raw_score=composite_score,
                normalized_score=normalized_score,
                difficulty_multiplier=evaluation.difficulty_multiplier,
                metadata_json={
                    "result_id": db_result.id,
                    "target_role": norm_role,
                    "difficulty": norm_diff,
                    "raw_composite_score": raw_composite,
                    "question_ids": q_ids,
                },
            )
            db.add(assessment_event)
            db.commit()
            db.refresh(db_result)
            result_id = db_result.id
            logger.info(
                "Persisted InterviewResult id=%d + AssessmentEvent  user=%r  role=%r  diff=%r  score=%.2f (norm=%.4f)",
                result_id,
                db_result.user_id,
                db_result.target_role,
                norm_diff,
                composite_score,
                normalized_score,
            )
        except Exception as db_err:
            db.rollback()
            logger.error(
                "Failed to persist InterviewResult/AssessmentEvent — DB error: %s", db_err, exc_info=True
            )

        # -- Return report to client -------------------------------------------
        return {**report, "result_id": result_id, "normalized_score": normalized_score}

    finally:
        # -- Cleanup: delete ALL temp video files (WAVs deleted inside process_video)
        for path in temp_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
                    logger.debug("Cleaned up temp file: %s", path)
            except OSError as cleanup_err:
                logger.warning("Could not delete temp file %s: %s", path, cleanup_err)


# ---------------------------------------------------------------------------
# GET /api/interview/latest
# ---------------------------------------------------------------------------
@router.get(
    "/latest",
    summary="Fetch latest mock interview score summary for a user",
    tags=["Mock Interview"],
)
async def get_latest_interview_result(
    current_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Return latest InterviewResult summary or ``{"latest": null}`` if none exists."""
    latest_row = (
        db.query(InterviewResult)
        .filter(InterviewResult.user_id == current_user_id)
        .order_by(InterviewResult.created_at.desc(), InterviewResult.id.desc())
        .first()
    )
    if latest_row is None:
        return {"latest": None}

    norm_score = (
        latest_row.normalized_score
        if (
            latest_row.normalized_score is not None
            and (latest_row.normalized_score > 0 or (latest_row.overall_score or 0.0) <= 0)
        )
        else round(min(max((latest_row.overall_score or 0.0) / 100.0, 0.0), 1.0), 4)
    )
    return {
        "id": latest_row.id,
        "overall_score": latest_row.overall_score,
        "normalized_score": norm_score,
        "difficulty": latest_row.difficulty or "medium",
        "target_role": latest_row.target_role,
        "created_at": latest_row.created_at.isoformat() if latest_row.created_at else None,
    }
