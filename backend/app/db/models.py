"""
models.py
=========
SQLAlchemy ORM models for the PlaceBuddy assessment engine.

TWO TABLES
----------
1. mcq_questions  (Model: Question)
   Existing schema — untouched. Stores technical/forensic MCQ questions
   generated and cached by the Gemini-powered mcq_router.

2. aptitude_questions  (Model: AptitudeQuestion)
   Dedicated table for the Foundational Aptitude & Reasoning Assessment.
   Stores pre-seeded and Gemini-generated quantitative, logical, and
   verbal ability questions.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TABLE 1: mcq_questions
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Column Details
~~~~~~~~~~~~~~
id              SERIAL PRIMARY KEY
skill           VARCHAR(120) NOT NULL
                Normalized lowercase skill name (e.g. "react", "kubernetes").
forensic_tier   VARCHAR(10) NOT NULL
                One of: 'Green' | 'Yellow' | 'Red'.
difficulty      VARCHAR(20) NOT NULL  default='medium'
                One of: 'easy' | 'medium' | 'hard'.
seniority_tier  VARCHAR(20) nullable
                One of: 'junior' | 'mid' | 'senior'.
question_text   TEXT NOT NULL
options         JSON NOT NULL  (Array of exactly 4 answer strings)
correct_answer  VARCHAR(512) NOT NULL
explanation     TEXT NOT NULL

Indexes
~~~~~~~
ix_mcq_skill            -- single-column fast lookup by skill name
ix_mcq_skill_diff_tier  -- composite (skill, difficulty, forensic_tier)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TABLE 2: aptitude_questions
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Column Details
~~~~~~~~~~~~~~
id              SERIAL PRIMARY KEY
category        VARCHAR(50) NOT NULL
                One of: 'quantitative' | 'logical' | 'verbal'.
                Indexed for category-filtered lookups.
topic           VARCHAR(100) nullable
                Sub-topic within the category.
                e.g. 'Percentages', 'Syllogisms', 'Reading Comprehension'.
                Indexed for granular topic lookups.
difficulty      VARCHAR(20) NOT NULL  default='medium'
                One of: 'easy' | 'medium' | 'hard'.
                Indexed for difficulty-filtered lookups.
question_text   TEXT NOT NULL
options         TEXT NOT NULL  (JSON-serialised list of exactly 4 strings)
correct_answer  VARCHAR(255) NOT NULL
explanation     TEXT nullable

Indexes
~~~~~~~
ix_aptitude_category    -- single-column for category lookups
ix_aptitude_topic       -- single-column for topic lookups
ix_aptitude_difficulty  -- single-column for difficulty lookups
ix_aptitude_lookup      -- composite (category, difficulty); primary cache access pattern
3. interview_questions  (Model: InterviewQuestion)
   Question bank for the Video-Based Mock Interview module (Module D).
   Stores behavioral and technical questions keyed by target role.

4. interview_results  (Model: InterviewResult)
   Persists each completed mock interview evaluation session.
   ``detailed_report`` stores the full JSON report (evaluations, acoustic
   metrics, vision metrics) for downstream PRS engine consumption.
"""

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, JSON, Index, inspect, text
from sqlalchemy.sql import func
from app.db.database import Base


# ═══════════════════════════════════════════════════════════════════════════
#  TABLE 1 — mcq_questions
#  Technical / forensic assessment cache.  ORIGINAL SCHEMA — DO NOT MODIFY.
# ═══════════════════════════════════════════════════════════════════════════

class Question(Base):
    """Technical MCQ question cache — one row per question."""

    __tablename__ = "mcq_questions"

    id: int = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # -- Skill metadata --------------------------------------------------------
    skill: str          = Column(String(120), nullable=False)
    forensic_tier: str  = Column(String(10),  nullable=False)   # Green | Yellow | Red

    # -- Difficulty / seniority metadata ---------------------------------------
    difficulty: str      = Column(String(20), nullable=False, default="medium")
    seniority_tier: str  = Column(String(20), nullable=True)

    # -- Question content ------------------------------------------------------
    question_text: str  = Column(Text,        nullable=False)
    options: list       = Column(JSON,        nullable=False)    # List[str] — 4 items
    correct_answer: str = Column(String(512), nullable=False)
    explanation: str    = Column(Text,        nullable=False)

    # -- Indexes ---------------------------------------------------------------
    __table_args__ = (
        Index("ix_mcq_skill",           "skill"),
        Index("ix_mcq_skill_diff_tier", "skill", "difficulty", "forensic_tier"),
    )

    def __repr__(self) -> str:
        return (
            f"<Question id={self.id} skill={self.skill!r} "
            f"tier={self.forensic_tier!r} diff={self.difficulty!r} "
            f"q={self.question_text[:40]!r}>"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  TABLE 2 — aptitude_questions
#  Foundational Aptitude & Reasoning Assessment (quantitative / logical / verbal).
# ═══════════════════════════════════════════════════════════════════════════

class AptitudeQuestion(Base):
    """
    Aptitude assessment question — one row per question.

    `options` is stored as a JSON string (TEXT column) so that the table
    is portable across DB engines.  The router serialises/deserialises with
    json.loads / json.dumps.
    """

    __tablename__ = "aptitude_questions"

    id: int = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # -- Category & topic ------------------------------------------------------
    category: str  = Column(String(50),  nullable=False)   # quantitative | logical | verbal
    topic: str     = Column(String(100), nullable=True)     # e.g. "Percentages", "Syllogisms"

    # -- Difficulty ------------------------------------------------------------
    difficulty: str = Column(String(20), nullable=False, default="medium")

    # -- Question content ------------------------------------------------------
    question_text: str  = Column(Text,        nullable=False)
    options: str        = Column(Text,        nullable=False)   # JSON string → List[str]
    correct_answer: str = Column(String(255), nullable=False)
    explanation: str    = Column(Text,        nullable=True)

    # -- Indexes ---------------------------------------------------------------
    __table_args__ = (
        Index("ix_aptitude_category",   "category"),
        Index("ix_aptitude_topic",      "topic"),
        Index("ix_aptitude_difficulty", "difficulty"),
        Index("ix_aptitude_lookup",     "category", "difficulty"),
    )

    def __repr__(self) -> str:
        return (
            f"<AptitudeQuestion id={self.id} category={self.category!r} "
            f"topic={self.topic!r} diff={self.difficulty!r} "
            f"q={self.question_text[:40]!r}>"
        )


# ---------------------------------------------------------------------------
# InterviewQuestion — Module D: Video-Based Mock Interview
# ---------------------------------------------------------------------------
class InterviewQuestion(Base):
    """Stores behavioral and technical interview questions used in the
    video-based mock interview module.

    Columns
    -------
    id            : Auto-incrementing primary key.
    role          : Target job role (lowercase, e.g. "backend developer").
    question_text : Full question text presented to the candidate.
    question_type : ``'behavioral'`` or ``'technical'``.
    difficulty    : ``'easy'``, ``'medium'``, or ``'hard'`` (default ``'medium'``).
    rubric        : Guidance text passed to the LLM evaluator to grade the answer.
    tags          : Optional JSON list of skill/topic tags (e.g. ``["python", "api"]``).
    """

    __tablename__ = "interview_questions"

    id            = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    role          = Column(String(120), nullable=False)
    question_text = Column(Text,        nullable=False)
    question_type = Column(String(30),  nullable=False)   # 'behavioral' | 'technical'
    difficulty    = Column(String(20),  nullable=False, server_default="medium")
    rubric        = Column(Text,        nullable=False)
    tags          = Column(JSON,        nullable=True)     # List[str] serialised as JSON

    # -- Indexes ---------------------------------------------------------------
    __table_args__ = (
        Index("ix_interview_role",      "role"),
        Index("ix_interview_role_type", "role", "question_type"),
    )

    def __repr__(self) -> str:
        return (
            f"<InterviewQuestion id={self.id} role={self.role!r} "
            f"type={self.question_type!r} diff={self.difficulty!r} "
            f"q={self.question_text[:40]!r}>"
        )


# ---------------------------------------------------------------------------
# InterviewResult — Module D: persisted evaluation sessions
# ---------------------------------------------------------------------------
class InterviewResult(Base):
    """Stores the outcome of each completed mock interview session.

    One row is written by ``POST /api/interview/submit`` immediately before
    the JSON report is returned to the client.  The ``detailed_report``
    column holds the entire evaluation payload (per-question scores,
    transcripts, acoustic metrics, vision metrics) so the PRS engine can
    consume it without re-running the pipeline.

    Columns
    -------
    id              : Auto-incrementing primary key.
    user_id         : Caller-supplied identifier (email or UUID).  Defaults to
                      ``"anonymous"`` until authentication is wired in.
    target_role     : Role the candidate practiced (e.g. ``"backend developer"``).
    overall_score   : Composite weighted score (0–10 float), mean of 5 answers.
    detailed_report : Full JSON report dict — evaluations, acoustic_metrics,
                      vision_metrics, questions, processing_errors.
    created_at      : UTC timestamp set automatically at insert time.
    """

    __tablename__ = "interview_results"

    id               = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id          = Column(String(255), nullable=False, default="default_user", server_default="default_user")
    target_role      = Column(String(120), nullable=False)
    difficulty       = Column(String(20),  nullable=False, default="medium", server_default="medium")
    overall_score    = Column(Float,       nullable=False)
    normalized_score = Column(Float,       nullable=False, default=0.0, server_default="0.0")
    detailed_report  = Column(JSON,        nullable=False)   # full report dict
    created_at       = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # -- Indexes ---------------------------------------------------------------
    __table_args__ = (
        Index("ix_result_user_id",    "user_id"),
        Index("ix_result_role",       "target_role"),
        Index("ix_result_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<InterviewResult id={self.id} user={self.user_id!r} "
            f"role={self.target_role!r} diff={self.difficulty!r} "
            f"score={self.overall_score}>"
        )


# ---------------------------------------------------------------------------
# AssessmentEvent — Unified PRS telemetry handoff across Modules A–D
# ---------------------------------------------------------------------------
class AssessmentEvent(Base):
    """Unified normalized assessment event table for the Placement Readiness Score (PRS) engine."""

    __tablename__ = "assessment_events"

    id                    = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id               = Column(String(255), nullable=False, default="default_user", server_default="default_user", index=True)
    module_type           = Column(String(30),  nullable=False)   # "ats" | "technical" | "aptitude" | "interview"
    raw_score             = Column(Float,       nullable=False)   # 0–100
    normalized_score      = Column(Float,       nullable=False)   # 0.0–1.0
    difficulty_multiplier = Column(Float,       nullable=False, default=1.0, server_default="1.0")
    session_id            = Column(String(120), nullable=True, index=True)
    metadata_json         = Column(JSON,        nullable=True)
    created_at            = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )

    __table_args__ = (
        Index("ix_assessment_event_user_module", "user_id", "module_type"),
    )

    def __repr__(self) -> str:
        return (
            f"<AssessmentEvent id={self.id} user={self.user_id!r} "
            f"module={self.module_type!r} raw={self.raw_score} norm={self.normalized_score}>"
        )


# ---------------------------------------------------------------------------
# User, StudentProfile & PRSHistory — Auth Isolation & PRS Engine
# ---------------------------------------------------------------------------
class User(Base):
    """Registered student or demo account for per-student data isolation."""

    __tablename__ = "users"

    id            = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id       = Column(String(255), nullable=False, unique=True, index=True)
    full_name     = Column(String(255), nullable=False)
    email         = Column(String(255), nullable=False, unique=True, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at    = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class StudentProfile(Base):
    """Stores student-level metadata including 3-tier CGPA for PRS computation."""

    __tablename__ = "student_profiles"

    id              = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id         = Column(String(255), nullable=False, unique=True, index=True, default="default_user", server_default="default_user")
    cgpa            = Column(Float,       nullable=True)
    normalized_cgpa = Column(Float,       nullable=True)
    cgpa_source     = Column(String(40),  nullable=True)   # "user" | "resume_extracted"
    target_role     = Column(String(120), nullable=True)
    updated_at      = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class PRSHistory(Base):
    """Stores chronological Placement Readiness Score (PRS) snapshots."""

    __tablename__ = "prs_history"

    id                  = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id             = Column(String(255), nullable=False, index=True, default="default_user", server_default="default_user")
    prs_score           = Column(Float,       nullable=False)
    mode                = Column(String(40),  nullable=False)   # "cold_start_heuristic" | "hybrid_ensemble"
    alpha_used          = Column(Float,       nullable=True)
    xgb_prob            = Column(Float,       nullable=True)
    lstm_prob           = Column(Float,       nullable=True)
    feature_vector_json = Column(JSON,        nullable=False)   # [C, A, Q_tech, S_ATS, I_v]
    attributions_json   = Column(JSON,        nullable=True)
    weakest_module      = Column(String(60),  nullable=True)
    stage               = Column(String(20),  nullable=True, default="final", server_default="final")
    created_at          = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )


class ATSAnalysisHistory(Base):
    """Per-student persisted Cognitive ATS evaluation history."""

    __tablename__ = "ats_analysis_history"

    id            = Column(Integer,     primary_key=True, index=True, autoincrement=True)
    user_id       = Column(String(255), nullable=False, index=True)
    file_name     = Column(String(255), nullable=False)
    target_role   = Column(String(120), nullable=False)
    best_fit_role = Column(String(120), nullable=True)
    ats_score     = Column(Integer,     nullable=False)
    created_at    = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )

    __table_args__ = (
        Index("ix_ats_history_user_created", "user_id", "created_at"),
    )


# ---------------------------------------------------------------------------
# Idempotent startup migration for additive columns on existing tables
# ---------------------------------------------------------------------------
def _add_missing_columns(conn, dialect: str, table_name: str, columns: list[tuple[str, str, str]]) -> None:
    """Safely add additive columns on PostgreSQL or SQLite without breaking existing rows."""
    inspector = inspect(conn)
    if not inspector.has_table(table_name):
        return
    if dialect == "postgresql":
        for col_name, pg_type, _ in columns:
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {col_name} {pg_type}"))
    else:
        existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
        for col_name, _, sqlite_type in columns:
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {sqlite_type}"))


def run_startup_migrations(db_engine) -> None:
    """Safely add newly introduced columns to existing PostgreSQL/SQLite tables."""
    dialect = db_engine.dialect.name
    with db_engine.begin() as conn:
        if dialect == "postgresql":
            acquired = conn.execute(text("SELECT pg_try_advisory_xact_lock(8842101)")).scalar()
            if not acquired:
                return

        _add_missing_columns(
            conn,
            dialect,
            "interview_results",
            [
                ("user_id", "VARCHAR(255) NOT NULL DEFAULT 'default_user'", "VARCHAR(255) NOT NULL DEFAULT 'default_user'"),
                ("difficulty", "VARCHAR(20) NOT NULL DEFAULT 'medium'", "VARCHAR(20) NOT NULL DEFAULT 'medium'"),
                ("normalized_score", "DOUBLE PRECISION NOT NULL DEFAULT 0.0", "FLOAT NOT NULL DEFAULT 0.0"),
            ],
        )
        _add_missing_columns(
            conn,
            dialect,
            "assessment_events",
            [
                ("user_id", "VARCHAR(255) NOT NULL DEFAULT 'default_user'", "VARCHAR(255) NOT NULL DEFAULT 'default_user'"),
                ("module_type", "VARCHAR(30) NOT NULL DEFAULT 'ats'", "VARCHAR(30) NOT NULL DEFAULT 'ats'"),
                ("raw_score", "DOUBLE PRECISION NOT NULL DEFAULT 0.0", "FLOAT NOT NULL DEFAULT 0.0"),
                ("normalized_score", "DOUBLE PRECISION NOT NULL DEFAULT 0.0", "FLOAT NOT NULL DEFAULT 0.0"),
                ("difficulty_multiplier", "DOUBLE PRECISION NOT NULL DEFAULT 1.0", "FLOAT NOT NULL DEFAULT 1.0"),
                ("session_id", "VARCHAR(120)", "VARCHAR(120)"),
                ("metadata_json", "JSON", "JSON"),
                ("created_at", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "DATETIME"),
            ],
        )
        if inspect(conn).has_table("assessment_events"):
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_assessment_user_mod_session "
                    "ON assessment_events (user_id, module_type, session_id) "
                    "WHERE session_id IS NOT NULL"
                )
            )
        _add_missing_columns(
            conn,
            dialect,
            "student_profiles",
            [
                ("cgpa", "DOUBLE PRECISION", "FLOAT"),
                ("normalized_cgpa", "DOUBLE PRECISION", "FLOAT"),
                ("cgpa_source", "VARCHAR(40)", "VARCHAR(40)"),
                ("target_role", "VARCHAR(120)", "VARCHAR(120)"),
                ("updated_at", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "DATETIME"),
            ],
        )
        _add_missing_columns(
            conn,
            dialect,
            "prs_history",
            [
                ("alpha_used", "DOUBLE PRECISION", "FLOAT"),
                ("xgb_prob", "DOUBLE PRECISION", "FLOAT"),
                ("lstm_prob", "DOUBLE PRECISION", "FLOAT"),
                ("feature_vector_json", "JSON", "JSON"),
                ("attributions_json", "JSON", "JSON"),
                ("weakest_module", "VARCHAR(60)", "VARCHAR(60)"),
                ("stage", "VARCHAR", "VARCHAR"),
                ("created_at", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "DATETIME"),
            ],
        )
        _add_missing_columns(
            conn,
            dialect,
            "users",
            [
                ("user_id", "VARCHAR(255) NOT NULL DEFAULT 'default_user'", "VARCHAR(255) NOT NULL DEFAULT 'default_user'"),
                ("full_name", "VARCHAR(255) NOT NULL DEFAULT ''", "VARCHAR(255) NOT NULL DEFAULT ''"),
                ("email", "VARCHAR(255) NOT NULL DEFAULT ''", "VARCHAR(255) NOT NULL DEFAULT ''"),
                ("password_hash", "VARCHAR(255) NOT NULL DEFAULT ''", "VARCHAR(255) NOT NULL DEFAULT ''"),
                ("created_at", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "DATETIME"),
            ],
        )
        if dialect == "postgresql":
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS ats_analysis_history (
                        id SERIAL PRIMARY KEY,
                        user_id VARCHAR(255) NOT NULL,
                        file_name VARCHAR(255) NOT NULL,
                        target_role VARCHAR(120) NOT NULL,
                        best_fit_role VARCHAR(120),
                        ats_score INTEGER NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
        else:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS ats_analysis_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id VARCHAR(255) NOT NULL,
                        file_name VARCHAR(255) NOT NULL,
                        target_role VARCHAR(120) NOT NULL,
                        best_fit_role VARCHAR(120),
                        ats_score INTEGER NOT NULL,
                        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
            )
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_ats_history_user_id ON ats_analysis_history (user_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_ats_history_user_created ON ats_analysis_history (user_id, created_at)"))
