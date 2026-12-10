"""
backend/scripts/prepare_prs_dataset.py
--------------------------------------
Harmonizes the 62,500 placement records across 4 CSVs in ``backend/data/prs_raw/``
into PlaceBuddy's normalized [0, 1] 5-feature + temporal event schema:
    backend/data/prs_harmonized.csv

Columns emitted:
    user_id, cohort, split_hint, cgpa_norm, aptitude_norm, technical_norm,
    ats_norm, interview_norm, events_json, placed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_RAW_DIR = _BACKEND_DIR / "data" / "prs_raw"
_OUT_PATH = _BACKEND_DIR / "data" / "prs_harmonized.csv"

_EVENT_MODULES = ["ats", "technical", "aptitude", "interview"]
_MOD_COLS = ["ats_norm", "technical_norm", "aptitude_norm", "interview_norm"]


def _build_cohort_a(df: pd.DataFrame, cohort_name: str, split_hint: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["user_id"] = [f"{cohort_name}_{sid}" for sid in df["Student_ID"].tolist()]
    out["cohort"] = cohort_name
    out["split_hint"] = split_hint
    out["cgpa_norm"] = np.clip(df["CGPA"].astype(float) / 10.0, 0.0, 1.0)
    out["aptitude_norm"] = np.clip(df["Aptitude_Test_Score"].astype(float) / 100.0, 0.0, 1.0)
    out["technical_norm"] = np.clip(df["Coding_Skills"].astype(float) / 10.0, 0.0, 1.0)
    out["ats_norm"] = np.clip(
        0.45 * (df["Projects"].astype(float) / 6.0)
        + 0.30 * (df["Certifications"].astype(float) / 3.0)
        + 0.25 * (df["Internships"].astype(float) / 3.0),
        0.0,
        1.0,
    )
    # Use Communication_Skills (exclude Soft_Skills_Rating uncorrelated noise)
    out["interview_norm"] = np.clip(df["Communication_Skills"].astype(float) / 10.0, 0.0, 1.0)
    out["placed"] = (df["Placement_Status"].astype(str).str.strip().str.lower() == "placed").astype(int)
    return out


def _build_cohort_b(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["user_id"] = [f"cohort_b_{sid}" for sid in df["StudentID"].tolist()]
    out["cohort"] = "cohort_b"
    out["split_hint"] = "train_val"
    out["cgpa_norm"] = np.clip(df["CGPA"].astype(float) / 10.0, 0.0, 1.0)
    out["aptitude_norm"] = np.clip(df["AptitudeTestScore"].astype(float) / 100.0, 0.0, 1.0)
    out["technical_norm"] = np.nan
    out["ats_norm"] = np.clip(
        0.45 * (df["Projects"].astype(float) / 3.0)
        + 0.30 * (df["Workshops/Certifications"].astype(float) / 3.0)
        + 0.25 * (df["Internships"].astype(float) / 2.0),
        0.0,
        1.0,
    )
    out["interview_norm"] = np.clip(df["SoftSkillsRating"].astype(float) / 5.0, 0.0, 1.0)
    out["placed"] = (df["PlacementStatus"].astype(str).str.strip().str.lower() == "placed").astype(int)
    return out


def _build_cohort_c(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["user_id"] = [f"cohort_c_{sid}" for sid in df["student_id"].tolist()]
    out["cohort"] = "cohort_c"
    out["split_hint"] = "train_val"
    out["cgpa_norm"] = (df["CGPA"].astype(float) / 4.0).clip(0.0, 1.0)
    out["aptitude_norm"] = ((df["IQ"].astype(float) - 50.0) / 100.0).clip(0.0, 1.0)
    out["technical_norm"] = np.nan

    def _map_intern(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        if s == "yes":
            return 0.75
        if s == "no":
            return 0.35
        return np.nan

    out["ats_norm"] = df["internship_completion"].map(_map_intern)
    out["interview_norm"] = np.nan
    out["placed"] = (df["placement"].astype(str).str.strip().str.lower() == "placed").astype(int)
    return out


def _generate_trajectories(df: pd.DataFrame, seed: int = 42) -> List[str]:
    """Generate deterministic anchored multi-attempt AssessmentEvent sequences ending at final scores."""
    rng = np.random.default_rng(seed)
    n = len(df)
    seq_lengths = rng.integers(1, 6, size=n)  # 1..5 events per student
    vals = df[_MOD_COLS].to_numpy(dtype=np.float64)
    placed_arr = df["placed"].to_numpy(dtype=int)

    events_out: List[str] = []
    for i in range(n):
        row_scores = vals[i]
        avail_idx = [j for j in range(4) if not np.isnan(row_scores[j])]
        if not avail_idx:
            events_out.append("[]")
            continue

        t = int(seq_lengths[i])
        is_placed = int(placed_arr[i]) == 1

        # Build sequence of modules across t steps, guaranteeing final step uses observed final score
        chosen_mods = [avail_idx[int(rng.integers(0, len(avail_idx)))] for _ in range(t)]
        # Ensure distinct final coverage where possible
        events = []
        last_seen_idx = {}
        for step, mod_i in enumerate(chosen_mods):
            last_seen_idx[mod_i] = step

        for step, mod_i in enumerate(chosen_mods):
            final_s = float(row_scores[mod_i])
            if step == last_seen_idx[mod_i]:
                score = final_s
            else:
                if is_placed:
                    # Placed candidates show realistic upward progression toward final score
                    offset = float(rng.uniform(0.06, 0.22))
                    score = max(0.0, final_s - offset)
                else:
                    # Unplaced candidates show flatter or slightly noisy progression
                    jitter = float(rng.uniform(-0.04, 0.04))
                    score = min(1.0, max(0.0, final_s + jitter))
            delta_days = 0.0 if step == 0 else float(rng.integers(1, 16))
            events.append(
                {
                    "module": _EVENT_MODULES[mod_i],
                    "score": round(score, 4),
                    "delta_days": delta_days,
                }
            )

        events_out.append(json.dumps(events, separators=(",", ":")))
    return events_out


def harmonize_datasets(raw_dir: Path = _RAW_DIR, out_path: Path = _OUT_PATH) -> pd.DataFrame:
    train_df = pd.read_csv(raw_dir / "train.csv")
    test_df = pd.read_csv(raw_dir / "test.csv")
    b_df = pd.read_csv(raw_dir / "placementdata.csv")
    c_df = pd.read_csv(raw_dir / "student_placement_dataset_realistic.csv")

    parts = [
        _build_cohort_a(train_df, "cohort_a_train", "train_val"),
        _build_cohort_a(test_df, "cohort_a_test", "test"),
        _build_cohort_b(b_df),
        _build_cohort_c(c_df),
    ]
    combined = pd.concat(parts, ignore_index=True)

    for col in ["cgpa_norm", "aptitude_norm", "technical_norm", "ats_norm", "interview_norm"]:
        combined[col] = combined[col].round(4)

    combined["events_json"] = _generate_trajectories(combined, seed=42)
    cols = [
        "user_id",
        "cohort",
        "split_hint",
        "cgpa_norm",
        "aptitude_norm",
        "technical_norm",
        "ats_norm",
        "interview_norm",
        "events_json",
        "placed",
    ]
    combined = combined[cols]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    print(f"Wrote harmonized dataset: {out_path} ({len(combined):,} rows)")
    print("Cohort counts:", combined["cohort"].value_counts().to_dict())
    print("Positive label rate:", round(float(combined["placed"].mean()), 4))
    print("Missingness rates:", combined[["cgpa_norm", "aptitude_norm", "technical_norm", "ats_norm", "interview_norm"]].isna().mean().round(4).to_dict())
    return combined


if __name__ == "__main__":
    harmonize_datasets()
