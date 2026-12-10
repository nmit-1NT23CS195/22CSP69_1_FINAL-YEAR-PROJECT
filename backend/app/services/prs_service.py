"""
app/services/prs_service.py
===========================
Placement Readiness Score (PRS) Engine — Two-Phase Predictive Service
+ 3-Tier Resume CGPA Extractor & Unified Telemetry Hooks.

Phases:
    1. Cold-Start Heuristic (`mode = "cold_start_heuristic"`):
       Active whenever trained model artifacts (xgb_prs.json, lstm_prs.pt,
       prs_config.json) are absent. Dynamically renormalises domain weights
       over available signals in [C, A, Q_tech, S_ATS, I_v].
    2. Hybrid ML Ensemble (`mode = "hybrid_ensemble"`):
       Fuses XGBoost tabular predictions (native NaN handling for missing
       modules) with PyTorch PRSLSTMNet temporal event-sequence predictions,
       plus TreeExplainer SHAP attributions.

Concurrency Safety:
    All heavy C-extensions (numpy, xgboost, torch, shap) are imported once at
    top-level module scope with availability flags; trained model artifacts
    are loaded once at FastAPI startup via get_prs_service().
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

try:
    import xgboost as xgb  # type: ignore
    XGB_AVAILABLE: bool = True
except ImportError:
    xgb = None  # type: ignore[assignment]
    XGB_AVAILABLE = False

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    TORCH_AVAILABLE: bool = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import shap  # type: ignore
    SHAP_AVAILABLE: bool = True
except ImportError:
    shap = None  # type: ignore[assignment]
    SHAP_AVAILABLE = False

from app.db.models import AssessmentEvent, PRSHistory, StudentProfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURE_ORDER: List[str] = ["cgpa", "aptitude", "technical", "ats", "interview"]
EVENT_MODULES: List[str] = ["ats", "technical", "aptitude", "interview"]
CORE_PREREQ_MODULES: List[str] = ["ats", "technical", "aptitude"]

COLD_START_WEIGHTS: Dict[str, float] = {
    "cgpa":      0.20,
    "aptitude":  0.15,
    "technical": 0.25,
    "ats":       0.15,
    "interview": 0.25,
}

MODULE_LABELS: Dict[str, str] = {
    "cgpa":      "Academic CGPA",
    "aptitude":  "Aptitude & Reasoning",
    "technical": "Technical Diagnostic",
    "ats":       "Cognitive ATS Resume",
    "interview": "Video Mock Interview",
}

MODULE_SHORT_NAMES: Dict[str, str] = {
    "cgpa":      "Academic CGPA",
    "ats":       "Module A (ATS Resume)",
    "technical": "Module B (Technical MCQ)",
    "aptitude":  "Module C (Aptitude)",
    "interview": "Module D (Video Interview)",
}

_BACKEND_DIR: Path = Path(__file__).resolve().parent.parent.parent
DEFAULT_ARTIFACT_DIR: Path = _BACKEND_DIR / "models" / "prs"


# ---------------------------------------------------------------------------
# PyTorch LSTM Architecture (shared by inference & train_prs_models.py)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:
    class PRSLSTMNet(nn.Module):
        """Temporal sequence network over ordered AssessmentEvent tuples."""

        def __init__(self, input_dim: int = 6, hidden_dim: int = 32, dropout: float = 0.25) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
            if lengths is not None:
                packed = nn.utils.rnn.pack_padded_sequence(
                    x, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                _, (h_n, _) = self.lstm(packed)
            else:
                _, (h_n, _) = self.lstm(x)
            h_last = self.dropout(h_n[-1])
            return self.head(h_last).squeeze(-1)
else:
    PRSLSTMNet = None  # type: ignore[misc,assignment]


# ---------------------------------------------------------------------------
# 3-Tier Resume CGPA Extractor & Unified Telemetry Hooks
# ---------------------------------------------------------------------------
_CGPA_FORWARD_RE = re.compile(
    r"(?i)\b(?:cgpa|c\.g\.p\.a\.?|cpi|gpa)\b\s*[:=\-]?\s*(\d{1,2}(?:\.\d{1,3})?)(?:\s*/\s*(10(?:\.0+)?|4(?:\.0+)?))?(?!\s*%)"
)
_CGPA_REVERSE_RE = re.compile(
    r"(?i)(?<!\d)(\d{1,2}(?:\.\d{1,3})?)\s*/\s*(10(?:\.0+)?|4(?:\.0+)?)\s*(?:cgpa|c\.g\.p\.a\.?|cpi|gpa)\b"
)


def _normalize_extracted_cgpa(raw_val: float, scale_str: Optional[str]) -> Optional[float]:
    """Validate and scale extracted GPA/CGPA to a 0–10 scale."""
    if raw_val <= 0:
        return None
    if scale_str:
        scale = float(scale_str)
        if abs(scale - 4.0) < 1e-6:
            if raw_val <= 4.0:
                return round((raw_val / 4.0) * 10.0, 2)
            return None
        if abs(scale - 10.0) < 1e-6:
            if raw_val <= 10.0:
                return round(raw_val, 2)
            return None
        return None

    # Infer 4.0 scale when an unscaled GPA value is below 4.0 (e.g. GPA: 3.8 -> 9.5 / 10.0)
    if 0.0 < raw_val < 4.0:
        return round((raw_val / 4.0) * 10.0, 2)
    # Unscaled CGPA/CPI/GPA (4.0–10.0 range stays on the 10-point scale)
    if 4.0 <= raw_val <= 10.0:
        return round(raw_val, 2)
    return None


def extract_cgpa_from_resume(
    resume_sections: Optional[Dict[str, str]],
    resume_text: str = "",
) -> Optional[float]:
    """
    Extract CGPA cleanly from the parsed Education section first, falling back
    to full resume text only when no Education section is populated.
    Ignores bare '%' percentages so 10th/12th board marks are never captured.
    """
    education_text = (resume_sections or {}).get("education", "") or ""
    search_space = education_text.strip() if education_text.strip() else (resume_text or "")
    if not search_space:
        return None

    for pattern in (_CGPA_FORWARD_RE, _CGPA_REVERSE_RE):
        for match in pattern.finditer(search_space):
            try:
                val = float(match.group(1))
                scale_str = match.group(2) if match.lastindex and match.lastindex >= 2 else None
                normalized = _normalize_extracted_cgpa(val, scale_str)
                if normalized is not None:
                    return normalized
            except (TypeError, ValueError):
                continue
    return None


def record_ats_telemetry_and_cgpa(
    db: Session,
    user_id: str,
    target_role: str,
    overall_score: float,
    resume_sections: Optional[Dict[str, str]],
    resume_text: str,
) -> None:
    """
    Non-blocking telemetry hook for Module A (/ats/score/core).
    Writes an AssessmentEvent ('ats') and opportunistically sets
    StudentProfile.cgpa ('resume_extracted') when no user-confirmed CGPA exists.
    """
    norm_user = (user_id or "default_user").strip() or "default_user"
    norm_score = round(min(max(float(overall_score) / 100.0, 0.0), 1.0), 4)
    role_clean = (target_role or "").strip() or None

    try:
        db.add(
            AssessmentEvent(
                user_id=norm_user,
                module_type="ats",
                raw_score=round(float(overall_score), 2),
                normalized_score=norm_score,
                difficulty_multiplier=1.0,
                metadata_json={"role": role_clean or "custom_jd"},
            )
        )

        extracted_cgpa = extract_cgpa_from_resume(resume_sections, resume_text)
        profile = db.query(StudentProfile).filter(StudentProfile.user_id == norm_user).first()

        if profile is None:
            profile = StudentProfile(
                user_id=norm_user,
                cgpa=extracted_cgpa,
                normalized_cgpa=round(extracted_cgpa / 10.0, 4) if extracted_cgpa is not None else None,
                cgpa_source="resume_extracted" if extracted_cgpa is not None else None,
                target_role=role_clean,
            )
            db.add(profile)
        else:
            if role_clean:
                profile.target_role = role_clean
            if extracted_cgpa is not None and (profile.cgpa is None or profile.cgpa_source != "user"):
                profile.cgpa = extracted_cgpa
                profile.normalized_cgpa = round(extracted_cgpa / 10.0, 4)
                profile.cgpa_source = "resume_extracted"

        db.commit()
        logger.info(
            "[PRS Telemetry] Recorded ATS event for user=%r score=%.2f cgpa=%s",
            norm_user, overall_score, extracted_cgpa,
        )
    except Exception as exc:
        logger.warning("[PRS Telemetry] Non-fatal ATS telemetry failure: %s", exc)
        db.rollback()


# ---------------------------------------------------------------------------
# PRSService — Two-Phase Predictive Engine
# ---------------------------------------------------------------------------
class PRSService:
    """Loads optional trained XGBoost + PyTorch LSTM artifacts and computes PRS."""

    def __init__(self, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> None:
        self.artifact_dir = artifact_dir
        self.xgb_model = None
        self.shap_explainer = None
        self.lstm_model = None
        self.config: Dict[str, Any] = {}
        self.hybrid_ready: bool = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        xgb_path = self.artifact_dir / "xgb_prs.json"
        lstm_path = self.artifact_dir / "lstm_prs.pt"
        cfg_path = self.artifact_dir / "prs_config.json"

        if not (xgb_path.exists() and lstm_path.exists() and cfg_path.exists()):
            logger.info(
                "[PRSService] Trained artifacts not found in %s — running in Phase 1 cold-start heuristic mode.",
                self.artifact_dir,
            )
            return

        if not (XGB_AVAILABLE and TORCH_AVAILABLE):
            logger.warning(
                "[PRSService] Missing ML runtime (xgb=%s, torch=%s) — falling back to cold-start heuristic.",
                XGB_AVAILABLE, TORCH_AVAILABLE,
            )
            return

        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                self.config = json.load(fh)

            model = xgb.XGBClassifier()
            model.load_model(str(xgb_path))
            self.xgb_model = model

            if SHAP_AVAILABLE:
                try:
                    bg_raw = self.config.get("background_data")
                    if isinstance(bg_raw, list) and len(bg_raw) > 0:
                        bg_arr = np.array(
                            [[np.nan if v is None else float(v) for v in row] for row in bg_raw],
                            dtype=np.float32,
                        )
                        self.shap_explainer = shap.TreeExplainer(
                            self.xgb_model,
                            data=bg_arr,
                            feature_perturbation="interventional",
                            model_output="probability",
                        )
                    else:
                        self.shap_explainer = shap.TreeExplainer(self.xgb_model)
                except Exception as exc:
                    logger.warning("[PRSService] TreeExplainer init warning: %s", exc)
                    self.shap_explainer = None

            hidden_dim = int(self.config.get("lstm_hidden_dim", 32))
            dropout = float(self.config.get("lstm_dropout", 0.25))
            lstm = PRSLSTMNet(input_dim=6, hidden_dim=hidden_dim, dropout=dropout)
            state = torch.load(str(lstm_path), map_location="cpu", weights_only=True)
            lstm.load_state_dict(state)
            lstm.eval()
            self.lstm_model = lstm
            self.hybrid_ready = True
            logger.info("[PRSService] Phase 2 hybrid ensemble loaded successfully (alpha=%.2f).", float(self.config.get("alpha", 0.6)))
        except Exception as exc:
            logger.error("[PRSService] Failed to load Phase 2 artifacts cleanly (%s) — falling back to cold-start.", exc)
            self.xgb_model = None
            self.lstm_model = None
            self.shap_explainer = None
            self.hybrid_ready = False

    def _encode_event_sequence(self, events: List[AssessmentEvent]) -> np.ndarray:
        """Encode ordered AssessmentEvent rows into shape (T, 6)."""
        seq = np.zeros((len(events), 6), dtype=np.float32)
        prev_ts = None
        for idx, ev in enumerate(events):
            mod = (ev.module_type or "").strip().lower()
            if mod in EVENT_MODULES:
                seq[idx, EVENT_MODULES.index(mod)] = 1.0
            seq[idx, 4] = float(min(max(ev.normalized_score or 0.0, 0.0), 1.0))
            if prev_ts is not None and ev.created_at is not None:
                delta_days = max(0.0, (ev.created_at - prev_ts).total_seconds() / 86400.0)
                seq[idx, 5] = float(min(delta_days / 30.0, 1.0))
            if ev.created_at is not None:
                prev_ts = ev.created_at
        return seq

    @staticmethod
    def _sigmoid(z: float) -> float:
        z_clamped = min(max(z, -30.0), 30.0)
        return 1.0 / (1.0 + math.exp(-z_clamped))

    @staticmethod
    def _logit(p: float) -> float:
        p_clamped = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p_clamped / (1.0 - p_clamped))

    def _compute_shap_attributions(self, x_arr: np.ndarray, present_map: Dict[str, Optional[float]]) -> tuple[Dict[str, Optional[float]], Optional[float]]:
        """Compute probability-space SHAP attributions (PRS percentage points, 0–100)."""
        if self.xgb_model is None:
            return {k: None for k in FEATURE_ORDER}, None

        try:
            base_value_pct: Optional[float] = None
            is_prob_space = False
            if self.shap_explainer is not None:
                vals = self.shap_explainer.shap_values(x_arr)
                if isinstance(vals, list):
                    vals = vals[-1]
                arr = np.asarray(vals, dtype=np.float64)
                if arr.ndim == 3:
                    arr = arr[:, :, -1]
                vec = arr[0]
                exp_val = getattr(self.shap_explainer, "expected_value", None)
                if isinstance(exp_val, (list, tuple, np.ndarray)):
                    exp_val = float(np.asarray(exp_val).ravel()[-1])
                elif exp_val is not None:
                    exp_val = float(exp_val)
                model_out = getattr(self.shap_explainer, "model_output", None)
                is_prob_space = model_out == "probability"
                if is_prob_space and exp_val is not None:
                    base_value_pct = round(exp_val * 100.0, 2)
            else:
                booster = self.xgb_model.get_booster()
                dmat = xgb.DMatrix(x_arr, feature_names=FEATURE_ORDER)
                contribs = booster.predict(dmat, pred_contribs=True)[0]
                vec = contribs[:-1]

            scale = 100.0 if is_prob_space else 25.0
            attrs = {
                feat: round(float(vec[i]) * scale, 2) if present_map[feat] is not None else None
                for i, feat in enumerate(FEATURE_ORDER)
            }
            return attrs, base_value_pct
        except Exception as exc:
            logger.warning("[PRSService] SHAP attribution failed: %s", exc)
            return {k: None for k in FEATURE_ORDER}, None

    def _pick_weakest_and_recommendation(
        self,
        signals: Dict[str, Optional[float]],
        prs_stage: str,
        missing_prerequisites: List[str],
    ) -> tuple[str, str, str]:
        """Select highest-leverage weakest or missing signal, copy, and CTA label."""
        if prs_stage == "locked" and missing_prerequisites:
            next_mod = missing_prerequisites[0]
            mod_name = MODULE_SHORT_NAMES[next_mod]
            rem = ", ".join(MODULE_SHORT_NAMES[m] for m in missing_prerequisites)
            return (
                next_mod,
                f"Complete {rem} to unlock your baseline Placement Readiness Score.",
                f"Start {mod_name}",
            )

        completed = {k: v for k, v in signals.items() if v is not None}
        missing = [k for k, v in signals.items() if v is None]

        if not completed:
            return (
                "onboarding",
                "Enter your CGPA or complete any diagnostic module (ATS, Technical MCQ, Aptitude, or Video Interview) to unlock your Placement Readiness Score.",
                "Run First Diagnostic",
            )

        weakest_completed = min(completed, key=lambda k: completed[k])
        if completed[weakest_completed] < 0.65 or not missing:
            pct = completed[weakest_completed] * 100.0
            mod_name = MODULE_SHORT_NAMES[weakest_completed]
            if weakest_completed == "cgpa":
                return (
                    weakest_completed,
                    f"Update {mod_name} to raise your {pct:.1f}% score—your lowest signal pulling PRS down.",
                    "Update CGPA Above",
                )
            return (
                weakest_completed,
                f"Retake {mod_name} to raise your {pct:.1f}% score—your lowest signal pulling PRS down.",
                f"Retake {mod_name}",
            )

        highest_missing = max(missing, key=lambda k: COLD_START_WEIGHTS[k])
        mod_name = MODULE_SHORT_NAMES[highest_missing]
        if highest_missing == "cgpa":
            return (
                highest_missing,
                "Add your Academic CGPA (0–10 scale) to unlock full readiness calibration.",
                "Add Academic CGPA",
            )
        return (
            highest_missing,
            f"Complete {mod_name} to unlock full readiness calibration.",
            f"Start {mod_name}",
        )

    @staticmethod
    def _format_signal_list(items: List[Dict[str, Any]]) -> str:
        parts = [f"{item['label']} ({item['score_pct']:.1f}%)" for item in items]
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        if len(parts) == 2:
            return f"{parts[0]} and {parts[1]}"
        return f"{', '.join(parts[:-1])}, and {parts[-1]}"

    def _build_explanation(
        self,
        prs_stage: str,
        prs_score: Optional[float],
        signals: Dict[str, Optional[float]],
        shap_attributions: Dict[str, Optional[float]],
        missing_prerequisites: List[str],
    ) -> Dict[str, Any]:
        """Generate deterministic plain-language PRS explanation grounded in student metrics."""
        drivers: List[Dict[str, Any]] = []
        drags: List[Dict[str, Any]] = []
        completed_entries: List[Dict[str, Any]] = []

        for key in FEATURE_ORDER:
            norm_val = signals[key]
            if norm_val is None:
                continue
            pct = round(norm_val * 100.0, 1)
            shap_val = shap_attributions.get(key)
            entry = {
                "key": key,
                "label": MODULE_LABELS[key],
                "score_pct": pct,
                "shap_attribution": shap_val,
            }
            completed_entries.append(entry)

            is_drag = pct < 55.0 or (shap_val is not None and shap_val < -1.0 and pct < 70.0)
            is_driver = pct >= 70.0 or (shap_val is not None and shap_val > 1.0 and pct >= 55.0)
            if is_drag:
                drags.append(entry)
            elif is_driver:
                drivers.append(entry)

        drivers.sort(
            key=lambda x: (x["shap_attribution"] if x["shap_attribution"] is not None else -999.0, x["score_pct"]),
            reverse=True,
        )
        drags.sort(
            key=lambda x: (x["shap_attribution"] if x["shap_attribution"] is not None else x["score_pct"]),
        )

        if prs_stage == "locked":
            rem_names = ", ".join(MODULE_SHORT_NAMES[m] for m in missing_prerequisites)
            cgpa_note = (
                f" Your Academic CGPA ({signals['cgpa'] * 100.0:.1f}%) is recorded,"
                if signals.get("cgpa") is not None
                else ""
            )
            return {
                "headline": "Baseline Calibration in Progress",
                "summary": (
                    f"PlaceBuddy holds back the PRS until Modules A, B, and C are completed so academic CGPA alone does not create a premature or misleading score.{cgpa_note} "
                    f"Finish {rem_names} to unlock your initial Placement Readiness Score."
                ),
                "drivers": drivers,
                "drags": drags,
            }

        assert prs_score is not None
        sorted_desc = sorted(completed_entries, key=lambda x: x["score_pct"], reverse=True)
        sorted_asc = sorted(completed_entries, key=lambda x: x["score_pct"])

        if prs_score < 45.0:
            strong_items = [e for e in sorted_desc if e["score_pct"] >= 65.0][:3]
            weak_items = drags[:3] if drags else sorted_asc[:2]
            strong_list = self._format_signal_list(strong_items)
            weak_list = self._format_signal_list(weak_items)

            if strong_items and weak_items:
                summary = (
                    f"Your {strong_list} show solid academic/core fundamentals, but your PRS ({prs_score:.1f}/100) is held down "
                    f"because {weak_list} act as hiring-funnel gatekeepers—strong grades alone cannot offset weak interview delivery or an unoptimized resume."
                )
            else:
                summary = (
                    f"Your current PRS is {prs_score:.1f}/100 because {weak_list or 'multiple screening signals'} remain below campus-placement thresholds. "
                    "Raising your lowest gatekeeper module will deliver the fastest score recovery."
                )
            return {
                "headline": "Needs Focus — Hiring-Funnel Bottleneck",
                "summary": summary,
                "drivers": drivers,
                "drags": drags,
            }

        if prs_score < 70.0:
            top_drivers = drivers[:2] if drivers else sorted_desc[:2]
            top_list = self._format_signal_list(top_drivers)
            lowest = sorted_asc[0] if sorted_asc else None
            if prs_stage == "provisional" and signals.get("interview") is None:
                target_note = (
                    "completing Module D (Video Mock Interview) will replace this provisional baseline with your final live readiness score"
                    if not drags
                    else f"raising {drags[0]['label']} ({drags[0]['score_pct']:.1f}%) and completing Module D (Video Mock Interview) will unlock the 70+ placement-ready tier"
                )
            elif lowest is not None:
                target_note = f"lifting {lowest['label']} from {lowest['score_pct']:.1f}% toward 70%+ is the single highest-leverage step to unlock the 70+ placement-ready tier"
            else:
                target_note = "improving your lowest module score will unlock the 70+ placement-ready tier"

            return {
                "headline": "Building Momentum",
                "summary": (
                    f"{top_list} are your strongest positive contributors so far ({prs_score:.1f}/100 PRS); "
                    f"{target_note}."
                ),
                "drivers": drivers,
                "drags": drags,
            }

        top_drivers = drivers[:3] if drivers else sorted_desc[:2]
        top_list = self._format_signal_list(top_drivers)
        lowest = sorted_asc[0] if sorted_asc else None
        if prs_stage == "provisional" and signals.get("interview") is None:
            opt_note = "Complete Module D (Video Mock Interview) to lock in your verified final PRS."
        elif lowest is not None and lowest["score_pct"] < 85.0:
            opt_note = (
                f"Marginal improvement in {lowest['label']} ({lowest['score_pct']:.1f}%) offers the best remaining headroom."
            )
        else:
            opt_note = "All measured signals are well balanced—periodic retakes will keep your live trajectory current."

        return {
            "headline": "Placement Ready",
            "summary": (
                f"Your {prs_score:.1f}/100 PRS is sustained by strong performance across {top_list}. {opt_note}"
            ),
            "drivers": drivers,
            "drags": drags,
        }

    def compute_prs(
        self,
        db: Session,
        user_id: str = "default_user",
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Compute live PRS for `user_id`, enforcing 3-stage unlock lifecycle and persisting unlocked snapshots."""
        norm_user = (user_id or "default_user").strip() or "default_user"

        profile = db.query(StudentProfile).filter(StudentProfile.user_id == norm_user).first()
        cgpa_raw = profile.cgpa if profile else None
        cgpa_source = profile.cgpa_source if profile else None
        cgpa_norm = profile.normalized_cgpa if profile else (round(cgpa_raw / 10.0, 4) if cgpa_raw is not None else None)

        events: List[AssessmentEvent] = (
            db.query(AssessmentEvent)
            .filter(AssessmentEvent.user_id == norm_user)
            .order_by(AssessmentEvent.created_at.desc(), AssessmentEvent.id.desc())
            .limit(50)
            .all()
        )
        events.reverse()

        latest_scores: Dict[str, Optional[float]] = {m: None for m in EVENT_MODULES}
        latest_raw: Dict[str, Optional[float]] = {m: None for m in EVENT_MODULES}
        for ev in events:
            mod = (ev.module_type or "").strip().lower()
            if mod in latest_scores:
                latest_scores[mod] = round(min(max(float(ev.normalized_score), 0.0), 1.0), 4)
                latest_raw[mod] = round(float(ev.raw_score), 2)

        if len(events) == 50:
            for mod in EVENT_MODULES:
                if latest_scores[mod] is None:
                    older_ev = (
                        db.query(AssessmentEvent)
                        .filter(
                            AssessmentEvent.user_id == norm_user,
                            AssessmentEvent.module_type == mod,
                        )
                        .order_by(AssessmentEvent.created_at.desc(), AssessmentEvent.id.desc())
                        .first()
                    )
                    if older_ev is not None:
                        latest_scores[mod] = round(min(max(float(older_ev.normalized_score), 0.0), 1.0), 4)
                        latest_raw[mod] = round(float(older_ev.raw_score), 2)

        signals: Dict[str, Optional[float]] = {
            "cgpa":      cgpa_norm,
            "aptitude":  latest_scores["aptitude"],
            "technical": latest_scores["technical"],
            "ats":       latest_scores["ats"],
            "interview": latest_scores["interview"],
        }
        feature_vector: List[Optional[float]] = [signals[k] for k in FEATURE_ORDER]
        available_keys = [k for k in FEATURE_ORDER if signals[k] is not None]
        completed_modules_count = sum(1 for m in EVENT_MODULES if latest_scores[m] is not None)

        missing_prerequisites = [m for m in CORE_PREREQ_MODULES if signals[m] is None]
        if missing_prerequisites:
            prs_stage = "locked"
        elif signals["interview"] is None:
            prs_stage = "provisional"
        else:
            prs_stage = "final"

        alpha_used: Optional[float] = None
        xgb_prob: Optional[float] = None
        lstm_prob: Optional[float] = None
        shap_base_value: Optional[float] = None
        shap_attributions: Dict[str, Optional[float]] = {k: None for k in FEATURE_ORDER}

        if prs_stage == "locked" or not available_keys:
            mode = "hybrid_ensemble" if self.hybrid_ready else "cold_start_heuristic"
            prs_score: Optional[float] = None
            eff_weights = {k: 0.0 for k in FEATURE_ORDER}
        elif self.hybrid_ready and self.xgb_model is not None:
            mode = "hybrid_ensemble"
            total_avail_w = sum(COLD_START_WEIGHTS[k] for k in available_keys)
            eff_weights = {
                k: round(COLD_START_WEIGHTS[k] / total_avail_w, 4) if signals[k] is not None else 0.0
                for k in FEATURE_ORDER
            }
            prior_prob = sum(eff_weights[k] * float(signals[k]) for k in available_keys)

            x_arr = np.array(
                [[v if v is not None else np.nan for v in feature_vector]],
                dtype=np.float32,
            )
            xgb_prob = float(self.xgb_model.predict_proba(x_arr)[0, 1])

            if len(events) >= 2 and self.lstm_model is not None:
                seq = self._encode_event_sequence(events)
                seq_t = torch.from_numpy(seq).unsqueeze(0)
                with torch.no_grad():
                    logit = float(self.lstm_model(seq_t).item())
                lstm_prob = self._sigmoid(logit)
                cfg_alpha = float(self.config.get("alpha", 0.80))
                alpha_used = min(max(cfg_alpha, 0.70), 0.85) if cfg_alpha < 1.0 else 0.80
                raw_prob = alpha_used * xgb_prob + (1.0 - alpha_used) * lstm_prob
            else:
                alpha_used = 1.0
                raw_prob = xgb_prob

            temperature = float(self.config.get("temperature", 1.0) or 1.0)
            if abs(temperature - 1.0) > 1e-6:
                ensemble_prob = self._sigmoid(self._logit(raw_prob) / temperature)
            else:
                ensemble_prob = raw_prob

            # Smooth 80/20 calibration with domain-weighted readiness prior to prevent synthetic cliff collapses
            final_prob = 0.80 * ensemble_prob + 0.20 * prior_prob
            prs_score = round(min(max(final_prob * 100.0, 0.0), 100.0), 2)
            shap_attributions, shap_base_value = self._compute_shap_attributions(x_arr, signals)
        else:
            mode = "cold_start_heuristic"
            total_avail_w = sum(COLD_START_WEIGHTS[k] for k in available_keys)
            eff_weights = {
                k: round(COLD_START_WEIGHTS[k] / total_avail_w, 4) if signals[k] is not None else 0.0
                for k in FEATURE_ORDER
            }
            weighted_sum = sum(eff_weights[k] * float(signals[k]) for k in available_keys)
            prs_score = round(min(max(weighted_sum * 100.0, 0.0), 100.0), 2)

        weakest_area, recommendation, weakest_cta = self._pick_weakest_and_recommendation(
            signals, prs_stage, missing_prerequisites
        )
        explanation = self._build_explanation(
            prs_stage=prs_stage,
            prs_score=prs_score,
            signals=signals,
            shap_attributions=shap_attributions,
            missing_prerequisites=missing_prerequisites,
        )

        module_breakdown = []
        for key in FEATURE_ORDER:
            norm_val = signals[key]
            pct_val = round(norm_val * 100.0, 1) if norm_val is not None else None
            module_breakdown.append(
                {
                    "key": key,
                    "label": MODULE_LABELS[key],
                    "normalized_score": norm_val,
                    "score_pct": pct_val,
                    "raw_score": round(cgpa_raw, 2) if key == "cgpa" and cgpa_raw is not None else latest_raw.get(key),
                    "weight": eff_weights.get(key, 0.0),
                    "base_weight": COLD_START_WEIGHTS[key],
                    "shap_attribution": shap_attributions.get(key),
                    "available": norm_val is not None,
                }
            )

        if persist and prs_stage != "locked" and prs_score is not None:
            try:
                last_hist = (
                    db.query(PRSHistory)
                    .filter(PRSHistory.user_id == norm_user)
                    .order_by(PRSHistory.created_at.desc(), PRSHistory.id.desc())
                    .first()
                )
                changed = (
                    last_hist is None
                    or abs(float(last_hist.prs_score) - prs_score) >= 0.5
                    or last_hist.feature_vector_json != feature_vector
                    or last_hist.mode != mode
                    or (last_hist.stage or "final") != prs_stage
                )
                if changed:
                    db.add(
                        PRSHistory(
                            user_id=norm_user,
                            prs_score=prs_score,
                            mode=mode,
                            alpha_used=alpha_used,
                            xgb_prob=round(xgb_prob, 4) if xgb_prob is not None else None,
                            lstm_prob=round(lstm_prob, 4) if lstm_prob is not None else None,
                            feature_vector_json=feature_vector,
                            attributions_json=shap_attributions,
                            weakest_module=weakest_area,
                            stage=prs_stage,
                        )
                    )
                    db.commit()
            except Exception as exc:
                logger.warning("[PRSService] Non-fatal PRSHistory write error: %s", exc)
                db.rollback()

        return {
            "user_id": norm_user,
            "prs_score": prs_score,
            "prs_stage": prs_stage,
            "missing_prerequisites": missing_prerequisites,
            "mode": mode,
            "alpha_used": alpha_used,
            "xgb_prob": round(xgb_prob, 4) if xgb_prob is not None else None,
            "lstm_prob": round(lstm_prob, 4) if lstm_prob is not None else None,
            "cgpa": cgpa_raw,
            "cgpa_source": cgpa_source,
            "target_role": profile.target_role if profile else None,
            "signals": signals,
            "module_breakdown": module_breakdown,
            "shap_base_value": shap_base_value,
            "shap_attributions": shap_attributions,
            "weakest_area": weakest_area,
            "weakest_cta": weakest_cta,
            "recommendation": recommendation,
            "explanation": explanation,
            "completed_count": completed_modules_count,
            "event_count": len(events),
        }


# ---------------------------------------------------------------------------
# Module-level Singleton (loaded once at FastAPI startup)
# ---------------------------------------------------------------------------
_prs_service_instance: Optional[PRSService] = None


def get_prs_service() -> PRSService:
    global _prs_service_instance
    if _prs_service_instance is None:
        _prs_service_instance = PRSService()
    return _prs_service_instance
