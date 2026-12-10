"""
backend/scripts/export_cohort_dataset.py
----------------------------------------
Exports anonymized PostgreSQL student profiles and chronological AssessmentEvent
trajectories into a CSV compatible with ``train_prs_models.py``.

Usage:
    python scripts/export_cohort_dataset.py --output data/nmit_cohort_export.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.db.database import SessionLocal
from app.db.models import AssessmentEvent, StudentProfile
from app.services.prs_service import EVENT_MODULES


def _hash_user_id(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]


def export_cohort(output_path: Path) -> pd.DataFrame:
    db = SessionLocal()
    try:
        profiles = db.query(StudentProfile).all()
        events = (
            db.query(AssessmentEvent)
            .order_by(AssessmentEvent.user_id.asc(), AssessmentEvent.created_at.asc(), AssessmentEvent.id.asc())
            .all()
        )
    finally:
        db.close()

    profile_map: Dict[str, StudentProfile] = {p.user_id: p for p in profiles}
    events_by_user: Dict[str, List[AssessmentEvent]] = {}
    for ev in events:
        events_by_user.setdefault(ev.user_id, []).append(ev)

    all_users = sorted(set(profile_map.keys()) | set(events_by_user.keys()))
    rows: List[Dict[str, Any]] = []

    for uid in all_users:
        prof = profile_map.get(uid)
        user_events = events_by_user.get(uid, [])

        latest_norm: Dict[str, Any] = {m: np.nan for m in EVENT_MODULES}
        encoded_seq: List[List[float]] = []
        prev_ts = None

        for ev in user_events:
            mod = (ev.module_type or "").strip().lower()
            score = round(min(max(float(ev.normalized_score or 0.0), 0.0), 1.0), 4)
            if mod in latest_norm:
                latest_norm[mod] = score

            one_hot = [1.0 if mod == m else 0.0 for m in EVENT_MODULES]
            if prev_ts is not None and ev.created_at is not None:
                delta_days = round(max(0.0, (ev.created_at - prev_ts).total_seconds() / 86400.0), 4)
            else:
                delta_days = 0.0
            if ev.created_at is not None:
                prev_ts = ev.created_at

            encoded_seq.append([*one_hot, score, delta_days])

        cgpa_norm = (
            round(float(prof.normalized_cgpa), 4)
            if (prof is not None and prof.normalized_cgpa is not None)
            else (
                round(float(prof.cgpa) / 10.0, 4)
                if (prof is not None and prof.cgpa is not None)
                else np.nan
            )
        )

        rows.append(
            {
                "user_hash": _hash_user_id(uid),
                "target_role": prof.target_role if prof else None,
                "cgpa_norm": cgpa_norm,
                "aptitude_norm": latest_norm["aptitude"],
                "technical_norm": latest_norm["technical"],
                "ats_norm": latest_norm["ats"],
                "interview_norm": latest_norm["interview"],
                "events_json": json.dumps(encoded_seq, separators=(",", ":")),
                "placed": np.nan,
            }
        )

    cols = [
        "user_hash",
        "target_role",
        "cgpa_norm",
        "aptitude_norm",
        "technical_norm",
        "ats_norm",
        "interview_norm",
        "events_json",
        "placed",
    ]
    df = pd.DataFrame(rows, columns=cols)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(df)} student cohort rows to {output_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PostgreSQL cohort records to harmonized CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_BACKEND_DIR / "data" / "nmit_cohort_export.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()
    export_cohort(args.output)


if __name__ == "__main__":
    main()
