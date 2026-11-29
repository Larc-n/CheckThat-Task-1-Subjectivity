"""Metrics, threshold sweep and bootstrap utilities."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def subj_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
    ece_bins: int = 15,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    subj_p, subj_r, subj_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average="macro", zero_division=0
    )
    obj_p, obj_r, obj_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0], average="macro", zero_division=0
    )
    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "macro_f1": float(macro_f),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "subj_f1": float(subj_f),
        "subj_precision": float(subj_p),
        "subj_recall": float(subj_r),
        "obj_f1": float(obj_f),
        "obj_precision": float(obj_p),
        "obj_recall": float(obj_r),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        metrics["ece"] = expected_calibration_error(y_true, probs, ece_bins)
        metrics["brier"] = float(np.mean((probs - y_true) ** 2))
    return metrics


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15
) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    confidence = np.maximum(probs, 1.0 - probs)
    predictions = (probs >= 0.5).astype(int)
    correct = (predictions == y_true).astype(float)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        low, high = boundaries[index], boundaries[index + 1]
        if index == 0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return float(ece)


def sweep_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    start: float = 0.10,
    end: float = 0.90,
    step: float = 0.01,
) -> dict[str, Any]:
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    rows: list[dict[str, float]] = []
    for threshold in np.arange(start, end + 1e-9, step):
        predictions = (probs >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(round(threshold, 4)),
                "macro_f1": macro_f1(y_true, predictions),
                "subj_f1": subj_f1(y_true, predictions),
            }
        )
    best = max(rows, key=lambda row: (row["macro_f1"], row["subj_f1"], -abs(row["threshold"] - 0.5)))
    return {
        "threshold": float(best["threshold"]),
        "macro_f1": float(best["macro_f1"]),
        "subj_f1": float(best["subj_f1"]),
        "grid": rows,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_samples, dtype=float)
    for index in range(n_samples):
        sample = rng.integers(0, n, n)
        scores[index] = macro_f1(y_true[sample], y_pred[sample])
    alpha = (1.0 - confidence) / 2.0
    return {
        "point": macro_f1(y_true, y_pred),
        "mean": float(scores.mean()),
        "ci_low": float(np.quantile(scores, alpha)),
        "ci_high": float(np.quantile(scores, 1.0 - alpha)),
        "n_samples": int(n_samples),
    }


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_samples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_samples, dtype=float)
    for index in range(n_samples):
        sample = rng.integers(0, n, n)
        deltas[index] = macro_f1(y_true[sample], pred_a[sample]) - macro_f1(
            y_true[sample], pred_b[sample]
        )
    alpha = (1.0 - confidence) / 2.0
    point = macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
    left = (1.0 + float(np.sum(deltas <= 0.0))) / (1.0 + n_samples)
    right = (1.0 + float(np.sum(deltas >= 0.0))) / (1.0 + n_samples)
    return {
        "delta": float(point),
        "mean": float(deltas.mean()),
        "ci_low": float(np.quantile(deltas, alpha)),
        "ci_high": float(np.quantile(deltas, 1.0 - alpha)),
        "p_value": float(min(1.0, 2.0 * min(left, right))),
        "n_samples": int(n_samples),
    }
