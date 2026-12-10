"""
backend/scripts/train_prs_models.py
-----------------------------------
Offline trainer and 4-way Table V ablation runner for the PlaceBuddy PRS Engine.

Trains:
    1. XGBoost Tabular Branch (xgb_prs.json) with native NaN handling
    2. PyTorch PRSLSTMNet Temporal Branch (lstm_prs.pt) using pack_padded_sequence
    3. Sequence-aware validation alpha grid search (0.00..1.00) + temperature scaling

Evaluates 4 baselines on held-out test split (ROC-AUC, Brier Score, 10-bin ECE):
    Row 1: Cold-Start Heuristic
    Row 2: XGBoost Only
    Row 3: PyTorch LSTM Only
    Row 4: Hybrid Ensemble (tuned alpha + temperature calibration)
Plus high-shift multi-attempt subgroup AUC comparison (Row 3 vs Row 4).

Usage:
    python backend/scripts/train_prs_models.py
    python backend/scripts/train_prs_models.py --dry-run-synthetic --output-dir /tmp/prs_verify_artifacts
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import xgboost as xgb

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.prs_service import (
    COLD_START_WEIGHTS,
    EVENT_MODULES,
    FEATURE_ORDER,
    PRSLSTMNet,
)

_DEFAULT_CSV = _BACKEND_DIR / "data" / "prs_harmonized.csv"
_DEFAULT_OUT = _BACKEND_DIR / "models" / "prs"
_NORM_COLS = ["cgpa_norm", "aptitude_norm", "technical_norm", "ats_norm", "interview_norm"]


# ---------------------------------------------------------------------------
# Helpers: Metrics & Calibration
# ---------------------------------------------------------------------------
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _logit_arr(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def cold_start_predict(X: np.ndarray) -> np.ndarray:
    """Vectorized Phase 1 cold-start heuristic over X with NaNs."""
    w = np.array([COLD_START_WEIGHTS[k] for k in FEATURE_ORDER], dtype=np.float64)
    valid = ~np.isnan(X)
    num = np.where(valid, X * w[None, :], 0.0).sum(axis=1)
    den = np.where(valid, w[None, :], 0.0).sum(axis=1)
    preds = np.where(den > 0.0, num / np.maximum(den, 1e-8), 0.5)
    return np.clip(preds, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Sequence Encoding & PyTorch Dataset
# ---------------------------------------------------------------------------
def encode_sequences(events_col: pd.Series) -> Tuple[List[np.ndarray], np.ndarray]:
    seqs: List[np.ndarray] = []
    lengths: List[int] = []
    for raw in events_col.tolist():
        try:
            events = json.loads(raw) if isinstance(raw, str) else (raw or [])
        except Exception:
            events = []
        if not events:
            seqs.append(np.zeros((1, 6), dtype=np.float32))
            lengths.append(1)
            continue
        arr = np.zeros((len(events), 6), dtype=np.float32)
        for idx, ev in enumerate(events):
            if isinstance(ev, (list, tuple)) and len(ev) >= 6:
                arr[idx, :4] = [float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3])]
                arr[idx, 4] = float(np.clip(float(ev[4]), 0.0, 1.0))
                arr[idx, 5] = float(min(max(float(ev[5]), 0.0) / 30.0, 1.0))
            elif isinstance(ev, dict):
                mod = str(ev.get("module", "")).strip().lower()
                if mod in EVENT_MODULES:
                    arr[idx, EVENT_MODULES.index(mod)] = 1.0
                arr[idx, 4] = float(np.clip(float(ev.get("score", 0.0)), 0.0, 1.0))
                arr[idx, 5] = float(min(max(float(ev.get("delta_days", 0.0)), 0.0) / 30.0, 1.0))
        seqs.append(arr)
        lengths.append(len(events))
    return seqs, np.array(lengths, dtype=np.int64)


class SequenceDataset(Dataset):
    def __init__(self, seqs: List[np.ndarray], lengths: np.ndarray, y: np.ndarray) -> None:
        self.seqs = seqs
        self.lengths = lengths
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], int(self.lengths[idx]), float(self.y[idx])


def _collate_sequences(batch):
    max_len = max(item[1] for item in batch)
    bsz = len(batch)
    x_pad = torch.zeros((bsz, max_len, 6), dtype=torch.float32)
    lens = torch.zeros(bsz, dtype=torch.long)
    ys = torch.zeros(bsz, dtype=torch.float32)
    for i, (seq, ln, label) in enumerate(batch):
        x_pad[i, :ln, :] = torch.from_numpy(seq)
        lens[i] = ln
        ys[i] = label
    return x_pad, lens, ys


@torch.no_grad()
def predict_lstm(model: PRSLSTMNet, seqs: List[np.ndarray], lengths: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    loader = DataLoader(SequenceDataset(seqs, lengths, np.zeros(len(seqs))), batch_size=batch_size, shuffle=False, collate_fn=_collate_sequences)
    probs = []
    for x_pad, lens, _ in loader:
        logits = model(x_pad, lens)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# Synthetic Dry-Run Data Generator
# ---------------------------------------------------------------------------
def build_synthetic_dataset(n: int = 1600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.beta(4.0, 2.5, size=(n, 5))
    latent = 0.20 * X[:, 0] + 0.15 * X[:, 1] + 0.25 * X[:, 2] + 0.15 * X[:, 3] + 0.25 * X[:, 4]
    logits = (latent - 0.60) * 8.0 + rng.normal(0.0, 0.5, size=n)
    placed = (rng.random(n) < _sigmoid_arr(logits)).astype(int)

    # Inject realistic NaNs (cohort B/C missing patterns)
    X_nan = X.copy()
    mask_tech = rng.random(n) < 0.20
    mask_iv = rng.random(n) < 0.10
    X_nan[mask_tech, 2] = np.nan
    X_nan[mask_iv, 4] = np.nan

    events_col = []
    for i in range(n):
        avail = [(j - 1 if j > 0 else 0, float(X_nan[i, col])) for j, col in [(3, 3), (2, 2), (1, 1), (4, 4)] if not np.isnan(X_nan[i, col])]
        # Re-map column index -> EVENT_MODULES index: ats(3->0), technical(2->1), aptitude(1->2), interview(4->3)
        col_to_ev = {3: 0, 2: 1, 1: 2, 4: 3}
        ev_items = [(EVENT_MODULES[col_to_ev[col]], float(X_nan[i, col])) for col in (3, 2, 1, 4) if not np.isnan(X_nan[i, col])]
        t = int(rng.integers(1, 6))
        seq = []
        for s in range(t):
            mod, f_score = ev_items[s % len(ev_items)]
            delta = 0.0 if s == 0 else float(rng.integers(1, 12))
            val = f_score if s == t - 1 else (max(0.0, f_score - 0.12) if placed[i] else f_score)
            seq.append({"module": mod, "score": round(val, 4), "delta_days": delta})
        events_col.append(json.dumps(seq))

    return pd.DataFrame(
        {
            "user_id": [f"syn_{i}" for i in range(n)],
            "cohort": "synthetic",
            "split_hint": "train_val",
            "cgpa_norm": X_nan[:, 0],
            "aptitude_norm": X_nan[:, 1],
            "technical_norm": X_nan[:, 2],
            "ats_norm": X_nan[:, 3],
            "interview_norm": X_nan[:, 4],
            "events_json": events_col,
            "placed": placed,
        }
    )


# ---------------------------------------------------------------------------
# Main Training & Evaluation Pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate(
    df: pd.DataFrame,
    output_dir: Path,
    epochs: int = 12,
    seed: int = 42,
) -> Dict:
    np.random.seed(seed)
    torch.manual_seed(seed)

    has_explicit_test = "split_hint" in df.columns and bool((df["split_hint"] == "test").any())
    if has_explicit_test:
        test_df = df[df["split_hint"] == "test"].reset_index(drop=True)
        tv_df = df[df["split_hint"] != "test"].reset_index(drop=True)
        train_df, val_df = train_test_split(
            tv_df, test_size=0.15, stratify=tv_df["placed"], random_state=seed
        )
    else:
        train_val_df, test_df = train_test_split(
            df, test_size=0.15, stratify=df["placed"], random_state=seed
        )
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.17647, stratify=train_val_df["placed"], random_state=seed
        )

    X_train = train_df[_NORM_COLS].to_numpy(dtype=np.float32)
    y_train = train_df["placed"].to_numpy(dtype=np.int64)
    X_val = val_df[_NORM_COLS].to_numpy(dtype=np.float32)
    y_val = val_df["placed"].to_numpy(dtype=np.int64)
    X_test = test_df[_NORM_COLS].to_numpy(dtype=np.float32)
    y_test = test_df["placed"].to_numpy(dtype=np.int64)

    # 1. Train XGBoost Branch (monotonically constrained + smoothed to prevent step cliffs)
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=50,
        reg_lambda=10.0,
        monotone_constraints=(1, 1, 1, 1, 1),
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Stratified 100-row background matrix for interventional probability-space SHAP
    bg_count = min(100, len(X_train))
    if bg_count >= 10 and len(np.unique(y_train)) > 1 and bg_count < len(X_train):
        bg_sample, _ = train_test_split(
            X_train, train_size=bg_count, stratify=y_train, random_state=seed
        )
    else:
        bg_sample = X_train[:bg_count]
    background_data = [
        [None if np.isnan(float(v)) else round(float(v), 4) for v in row]
        for row in bg_sample
    ]

    # 2. Train PyTorch PRSLSTMNet Branch
    seqs_train, lens_train = encode_sequences(train_df["events_json"])
    seqs_val, lens_val = encode_sequences(val_df["events_json"])
    seqs_test, lens_test = encode_sequences(test_df["events_json"])

    lstm_model = PRSLSTMNet(input_dim=6, hidden_dim=32, dropout=0.25)
    train_loader = DataLoader(
        SequenceDataset(seqs_train, lens_train, y_train),
        batch_size=256 if len(train_df) >= 256 else 64,
        shuffle=True,
        collate_fn=_collate_sequences,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)

    best_val_loss = float("inf")
    best_state = {k: v.clone() for k, v in lstm_model.state_dict().items()}
    for epoch in range(epochs):
        lstm_model.train()
        for x_pad, lens, yb in train_loader:
            optimizer.zero_grad()
            logits = lstm_model(x_pad, lens)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        p_val_l = np.clip(predict_lstm(lstm_model, seqs_val, lens_val), 1e-6, 1.0 - 1e-6)
        val_bce = float(-np.mean(y_val * np.log(p_val_l) + (1 - y_val) * np.log(1 - p_val_l)))
        if val_bce < best_val_loss:
            best_val_loss = val_bce
            best_state = {k: v.clone() for k, v in lstm_model.state_dict().items()}

    lstm_model.load_state_dict(best_state)
    lstm_model.eval()

    # 3. Validation Alpha Grid Search (bounded [0.70, 0.85] for t >= 2) + Temperature Calibration
    p_val_x = xgb_model.predict_proba(X_val)[:, 1]
    p_val_l = predict_lstm(lstm_model, seqs_val, lens_val)

    best_alpha = 0.80
    best_brier = float("inf")
    for alpha in [0.70, 0.75, 0.80, 0.85]:
        alpha_eff = np.where(lens_val < 2, 1.0, float(alpha))
        p_blend = alpha_eff * p_val_x + (1.0 - alpha_eff) * p_val_l
        brier = float(brier_score_loss(y_val, p_blend))
        if brier < best_brier:
            best_brier = brier
            best_alpha = float(alpha)
    if best_alpha >= 1.0 or best_alpha < 0.70 or best_alpha > 0.85:
        best_alpha = 0.80

    alpha_val_eff = np.where(lens_val < 2, 1.0, best_alpha)
    p_val_blend = alpha_val_eff * p_val_x + (1.0 - alpha_val_eff) * p_val_l
    val_ece = compute_ece(y_val, p_val_blend)

    temperature = 1.0
    if val_ece > 0.05:
        val_logits = _logit_arr(p_val_blend)

        def _nll(temp: float) -> float:
            scaled = np.clip(_sigmoid_arr(val_logits / temp), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y_val * np.log(scaled) + (1 - y_val) * np.log(1 - scaled)))

        res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
        if res.success and res.x > 0:
            temperature = round(float(res.x), 4)

    # 4. Held-Out Test Split Evaluation (4-Way Ablation)
    p_test_cold = cold_start_predict(X_test)
    p_test_xgb = xgb_model.predict_proba(X_test)[:, 1]
    p_test_lstm = predict_lstm(lstm_model, seqs_test, lens_test)
    alpha_test_eff = np.where(lens_test < 2, 1.0, best_alpha)
    p_test_hybrid_raw = alpha_test_eff * p_test_xgb + (1.0 - alpha_test_eff) * p_test_lstm
    p_test_hybrid = _sigmoid_arr(_logit_arr(p_test_hybrid_raw) / temperature) if abs(temperature - 1.0) > 1e-6 else p_test_hybrid_raw

    ablation = []
    for name, probs in [
        ("Row 1: Cold-Start Heuristic", p_test_cold),
        ("Row 2: XGBoost Only", p_test_xgb),
        ("Row 3: PyTorch LSTM Only", p_test_lstm),
        (f"Row 4: Hybrid Ensemble (alpha={best_alpha:.2f})", p_test_hybrid),
    ]:
        auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
        brier = float(brier_score_loss(y_test, probs))
        ece = compute_ece(y_test, probs)
        ablation.append({"model": name, "roc_auc": round(auc, 4), "brier": round(brier, 4), "ece": round(ece, 4)})

    # High-shift multi-attempt subgroup check (seq_len >= 3)
    multi_mask = lens_test >= 3
    high_shift = {}
    if int(multi_mask.sum()) > 10 and len(np.unique(y_test[multi_mask])) > 1:
        high_shift = {
            "count": int(multi_mask.sum()),
            "lstm_only_auc": round(float(roc_auc_score(y_test[multi_mask], p_test_lstm[multi_mask])), 4),
            "hybrid_auc": round(float(roc_auc_score(y_test[multi_mask], p_test_hybrid[multi_mask])), 4),
        }

    # Export artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    xgb_model.save_model(str(output_dir / "xgb_prs.json"))
    torch.save(lstm_model.state_dict(), str(output_dir / "lstm_prs.pt"))
    cfg = {
        "alpha": best_alpha,
        "temperature": temperature,
        "val_ece_pre_calibration": round(val_ece, 4),
        "lstm_input_dim": 6,
        "lstm_hidden_dim": 32,
        "lstm_dropout": 0.25,
        "feature_order": FEATURE_ORDER,
        "event_modules": EVENT_MODULES,
        "background_data": background_data,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "ablation": ablation,
        "high_shift_subgroup": high_shift,
    }
    with open(output_dir / "prs_config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    print("\n=== PRS 4-Way Test Ablation ===")
    for row in ablation:
        print(f"  {row['model']:<44} ROC-AUC={row['roc_auc']:.4f}  Brier={row['brier']:.4f}  ECE={row['ece']:.4f}")
    if high_shift:
        print(f"  High-shift multi-attempt (n={high_shift['count']}): LSTM AUC={high_shift['lstm_only_auc']:.4f} vs Hybrid AUC={high_shift['hybrid_auc']:.4f}")
    print(f"Saved artifacts to: {output_dir}\n")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlaceBuddy PRS Hybrid Ensemble & run 4-way ablation.")
    parser.add_argument("--data-csv", type=Path, default=_DEFAULT_CSV, help="Path to harmonized CSV")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Generate synthetic data for CI/smoke verification")
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_OUT, help="Directory for xgb_prs.json, lstm_prs.pt, prs_config.json")
    parser.add_argument("--epochs", type=int, default=12, help="LSTM training epochs")
    args = parser.parse_args()

    if args.dry_run_synthetic:
        df = build_synthetic_dataset(n=1600, seed=42)
        epochs = min(args.epochs, 6)
    else:
        if not args.data_csv.exists():
            raise FileNotFoundError(
                f"Harmonized dataset not found at {args.data_csv}. Run prepare_prs_dataset.py first or pass --dry-run-synthetic."
            )
        df = pd.read_csv(args.data_csv)
        epochs = args.epochs

    train_and_evaluate(df=df, output_dir=args.output_dir, epochs=epochs, seed=42)


if __name__ == "__main__":
    main()
