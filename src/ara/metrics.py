"""Metrics, stratified bootstrap, and significance tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABELS = (0, 1)
LABEL_NAMES = ("OBJ", "SUBJ")


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    precision, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(macro),
        "f1_obj": float(per_class[0]),
        "f1_subj": float(per_class[1]),
        "precision_obj": float(precision[0]),
        "precision_subj": float(precision[1]),
        "recall_obj": float(recall[0]),
        "recall_subj": float(recall[1]),
        "support_obj": int(support[0]),
        "support_subj": int(support[1]),
        "accuracy": float(np.mean(y_true == y_pred)),
        "confusion": matrix.astype(int).tolist(),
    }


def threshold_predictions(prob_subj, threshold: float) -> np.ndarray:
    return (np.asarray(prob_subj) >= float(threshold)).astype(int)


def _stratified_indices(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    chunks = []
    for label in LABELS:
        positions = np.where(y_true == label)[0]
        if len(positions):
            chunks.append(rng.choice(positions, size=len(positions), replace=True))
    if not chunks:
        raise ValueError("cannot bootstrap an empty label vector")
    return np.concatenate(chunks)


def bootstrap_ci(
    y_true,
    y_pred,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = _stratified_indices(y_true, rng)
        scores[index] = f1_score(
            y_true[sample], y_pred[sample], labels=LABELS, average="macro", zero_division=0
        )
    return {
        "mean": float(scores.mean()),
        "low": float(np.quantile(scores, alpha / 2)),
        "high": float(np.quantile(scores, 1 - alpha / 2)),
        "n_boot": int(n_boot),
    }


def paired_bootstrap(
    y_true,
    pred_a,
    pred_b,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Paired stratified bootstrap for macro-F1 difference (A - B)."""
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = _stratified_indices(y_true, rng)
        score_a = f1_score(
            y_true[sample], pred_a[sample], labels=LABELS, average="macro", zero_division=0
        )
        score_b = f1_score(
            y_true[sample], pred_b[sample], labels=LABELS, average="macro", zero_division=0
        )
        deltas[index] = score_a - score_b
    p_value = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {
        "mean_delta": float(deltas.mean()),
        "low": float(np.quantile(deltas, alpha / 2)),
        "high": float(np.quantile(deltas, 1 - alpha / 2)),
        "p_value": min(1.0, p_value),
        "n_boot": int(n_boot),
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {
        "a_correct_b_wrong": a_only,
        "b_correct_a_wrong": b_only,
        "discordant": discordant,
        "p_value": p_value,
    }


def fold_metrics(y_true, y_pred, folds) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    folds = np.asarray(folds, dtype=int)
    rows = []
    for fold in sorted(set(folds.tolist())):
        mask = folds == fold
        row = compute_metrics(y_true[mask], y_pred[mask])
        row["fold"] = int(fold)
        rows.append(row)
    macro = np.array([row["macro_f1"] for row in rows], dtype=float)
    return {
        "per_fold": rows,
        "macro_f1_mean": float(macro.mean()) if len(macro) else float("nan"),
        "macro_f1_sd": float(macro.std(ddof=1)) if len(macro) > 1 else 0.0,
    }
