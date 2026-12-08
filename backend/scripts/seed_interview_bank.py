"""
backend/scripts/seed_interview_bank.py
--------------------------------------
Idempotent seeder & sync tool for the Module D (Video-Based Mock Interview)
405-question bank.

Reads:
  - backend/data/interview_bank/role_questions.json        (210 role-specific technical)
  - backend/data/interview_bank/skill_questions.json       (150 skill-specific technical)
  - backend/data/interview_bank/behavioral_questions.json  (45 behavioral STAR)

Modes:
  Default (no flags):
    Inserts any missing questions deduplicated by ``question_text.strip().lower()``;
    skips existing rows without modifying them.
  ``--sync``:
    1. Upserts all 405 canonical rows (updating ``role``, ``question_type``,
       ``difficulty``, ``rubric``, and ``tags`` on existing matching rows while
       preserving their primary-key IDs).
    2. Audits any legacy rows not in the 3 JSON files and removes stale
       uncalibrated/duplicate legacy rows safely (after verifying no FK
       references point to ``interview_questions``).

Usage (from repo root OR from backend/):
    python backend/scripts/seed_interview_bank.py
    python backend/scripts/seed_interview_bank.py --sync
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from sqlalchemy import inspect

# ---------------------------------------------------------------------------
# Bootstrap: ensure backend/ is on sys.path and load .env if present
# ---------------------------------------------------------------------------
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_ENV_FILE = _BACKEND_DIR / "app" / ".env"
if _ENV_FILE.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=_ENV_FILE)
    except ImportError:
        pass

from app.db.database import SessionLocal, engine          # noqa: E402
from app.db import models                                  # noqa: E402
from app.db.models import InterviewQuestion                # noqa: E402

_BANK_DIR = _BACKEND_DIR / "data" / "interview_bank"
_BANK_FILES = (
    "role_questions.json",
    "skill_questions.json",
    "behavioral_questions.json",
)


def _load_bank_items() -> list[dict]:
    items: list[dict] = []
    for fname in _BANK_FILES:
        fpath = _BANK_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing interview bank file: {fpath}")
        with open(fpath, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {fpath}")
        items.extend(data)
    return items


def _has_external_fks() -> bool:
    insp = inspect(engine)
    for tbl in insp.get_table_names():
        for fk in insp.get_foreign_keys(tbl):
            if fk.get("referred_table") == InterviewQuestion.__tablename__:
                return True
    return False


def main(sync: bool = False) -> None:
    print("=" * 72)
    print(f"PlaceBuddy — Module D Interview Question Bank Seeder (sync={sync})")
    print("=" * 72)

    # Ensure tables & any additive columns exist safely
    models.Base.metadata.create_all(bind=engine)
    if hasattr(models, "run_startup_migrations"):
        models.run_startup_migrations(engine)

    bank_items = _load_bank_items()
    print(f"[LOAD] Loaded {len(bank_items)} canonical questions from {_BANK_DIR}")

    bank_by_norm: dict[str, dict] = {}
    for item in bank_items:
        q_text = (item.get("question_text") or "").strip()
        if q_text:
            bank_by_norm[q_text.lower()] = item

    db = SessionLocal()
    try:
        existing_rows = db.query(InterviewQuestion).all()
        existing_by_norm: dict[str, InterviewQuestion] = {}
        duplicate_rows: list[InterviewQuestion] = []

        for row in existing_rows:
            norm = (row.question_text or "").strip().lower()
            if norm in existing_by_norm:
                duplicate_rows.append(row)
            else:
                existing_by_norm[norm] = row

        inserted = 0
        updated = 0
        skipped = 0
        removed_legacy = 0

        for item in bank_items:
            q_text = (item.get("question_text") or "").strip()
            norm_text = q_text.lower()
            if not norm_text:
                continue

            role_val = (item.get("role") or "General").strip()
            q_type = (item.get("question_type") or "technical").strip().lower()
            diff_val = (item.get("difficulty") or "medium").strip().lower()
            rubric_val = (item.get("rubric") or "").strip()
            tags_val = [
                str(t).strip().lower()
                for t in (item.get("tags") or [])
                if str(t).strip()
            ]

            existing_row = existing_by_norm.get(norm_text)
            if existing_row is not None:
                if sync:
                    changed = (
                        existing_row.role != role_val
                        or existing_row.question_type != q_type
                        or existing_row.difficulty != diff_val
                        or existing_row.rubric != rubric_val
                        or (existing_row.tags or []) != tags_val
                    )
                    if changed:
                        existing_row.role = role_val
                        existing_row.question_type = q_type
                        existing_row.difficulty = diff_val
                        existing_row.rubric = rubric_val
                        existing_row.tags = tags_val
                        updated += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1
                continue

            record = InterviewQuestion(
                role=role_val,
                question_text=q_text,
                question_type=q_type,
                difficulty=diff_val,
                rubric=rubric_val,
                tags=tags_val,
            )
            db.add(record)
            existing_by_norm[norm_text] = record
            inserted += 1

        # Audit & clean legacy rows during --sync when safe (no external FKs)
        if sync:
            legacy_rows = [
                row for norm, row in existing_by_norm.items()
                if norm not in bank_by_norm
            ] + duplicate_rows

            if legacy_rows:
                if _has_external_fks():
                    print(
                        f"[WARN] Found {len(legacy_rows)} legacy/duplicate rows, "
                        "but external FKs exist; marking role='Archived Legacy' instead of deleting."
                    )
                    for row in legacy_rows:
                        row.role = "Archived Legacy"
                else:
                    for row in legacy_rows:
                        db.delete(row)
                        removed_legacy += 1

        db.commit()
        print(
            f"[DONE] inserted={inserted}, updated={updated}, "
            f"unchanged_skipped={skipped}, legacy_removed={removed_legacy}"
        )

        # Query full table to print grouped summary
        all_rows = db.query(
            InterviewQuestion.role,
            InterviewQuestion.question_type,
            InterviewQuestion.difficulty,
        ).all()

        counts = Counter(
            (
                (r.role or "").strip(),
                (r.question_type or "").strip().lower(),
                (r.difficulty or "").strip().lower(),
            )
            for r in all_rows
        )

        print(f"\n[SUMMARY] Total questions in interview_questions: {len(all_rows)}")
        print("-" * 64)
        print(f"{'Role':<24} | {'Type':<12} | {'Difficulty':<10} | {'Count':>5}")
        print("-" * 64)
        for (role_k, type_k, diff_k), cnt in sorted(counts.items()):
            print(f"{role_k:<24} | {type_k:<12} | {diff_k:<10} | {cnt:>5}")
        print("-" * 64)

    except Exception as exc:
        db.rollback()
        print(f"[ERROR] Seeding failed: {exc}")
        raise
    finally:
        db.close()

    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed/sync the 405-question interview bank.")
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Upsert canonical attributes and remove uncalibrated legacy rows.",
    )
    args = parser.parse_args()
    main(sync=args.sync)
