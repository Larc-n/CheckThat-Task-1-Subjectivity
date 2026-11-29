"""Threshold calibration, prior estimation, and prior-aware threshold selection."""

from __future__ import annotations

import numpy as np

from .metrics import compute_metrics, threshold_predictions

THRESHOLDS = np.round(np.arange(0.30, 0.7001, 0.01), 2)


def sweep_thresholds(y_true, prob_subj, thresholds=THRESHOLDS) -> list[dict]:
    rows = []
    for threshold in thresholds:
        row = compute_metrics(y_true, threshold_predictions(prob_subj, threshold))
        row["threshold"] = float(threshold)
        rows.append(row)
    return rows


def best_threshold(y_true, prob_subj, thresholds=THRESHOLDS) -> dict:
    rows = sweep_thresholds(y_true, prob_subj, thresholds)
    best = max(rows, key=lambda row: (row["macro_f1"], -abs(row["threshold"] - 0.5)))
    return best


def nested_threshold(y_true, prob_subj, folds, thresholds=THRESHOLDS) -> dict:
    """Choose a threshold on the other folds, then apply it to the held-out fold."""
    y_true = np.asarray(y_true, dtype=int)
    prob_subj = np.asarray(prob_subj, dtype=float)
    folds = np.asarray(folds, dtype=int)
    predictions = np.zeros(len(y_true), dtype=int)
    chosen = []
    for fold in sorted(set(folds.tolist())):
        train_mask = folds != fold
        valid_mask = folds == fold
        selected = best_threshold(y_true[train_mask], prob_subj[train_mask], thresholds)
        chosen.append({"fold": int(fold), "threshold": float(selected["threshold"])})
        predictions[valid_mask] = threshold_predictions(prob_subj[valid_mask], selected["threshold"])
    return {
        "metrics": compute_metrics(y_true, predictions),
        "predictions": predictions,
        "chosen": chosen,
    }


def weighted_macro_f1(y_true, y_pred, weights) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    weights = np.asarray(weights, dtype=float)
    scores = []
    for label in (0, 1):
        true_positive = float(weights[(y_true == label) & (y_pred == label)].sum())
        false_positive = float(weights[(y_true != label) & (y_pred == label)].sum())
        false_negative = float(weights[(y_true == label) & (y_pred != label)].sum())
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def best_weighted_threshold(y_true, prob_subj, weights, thresholds=THRESHOLDS) -> dict:
    best = None
    for threshold in thresholds:
        predictions = threshold_predictions(prob_subj, threshold)
        score = weighted_macro_f1(y_true, predictions, weights)
        candidate = {"threshold": float(threshold), "weighted_macro_f1": score}
        if best is None or (score, -abs(threshold - 0.5)) > (
            best["weighted_macro_f1"],
            -abs(best["threshold"] - 0.5),
        ):
            best = candidate
    if best is None:
        raise ValueError("empty threshold grid")
    return best


def em_prior(
    prob_subj,
    source_prior: float,
    max_iter: int = 200,
    tolerance: float = 1e-9,
) -> dict:
    """Saerens et al. EM estimate of the target SUBJ prior under label shift."""
    prob_subj = np.clip(np.asarray(prob_subj, dtype=float), 1e-9, 1 - 1e-9)
    source_prior = float(np.clip(source_prior, 1e-9, 1 - 1e-9))
    source = np.array([1.0 - source_prior, source_prior])
    target = source.copy()
    for _ in range(max_iter):
        ratio = target / source
        posterior = np.stack(
            [(1.0 - prob_subj) * ratio[0], prob_subj * ratio[1]], axis=1
        )
        posterior /= posterior.sum(axis=1, keepdims=True)
        updated = posterior.mean(axis=0)
        if np.max(np.abs(updated - target)) < tolerance:
            target = updated
            break
        target = updated
    return {"subj_prior": float(target[1]), "obj_prior": float(target[0])}


def importance_weights(y_true, source_prior: float, target_prior: float) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    source = np.array([1.0 - source_prior, source_prior])
    target = np.array([1.0 - target_prior, target_prior])
    weights = target[y_true] / np.maximum(source[y_true], 1e-12)
    return weights / weights.mean()


def prior_adjusted_threshold(
    y_true,
    prob_subj,
    source_prior: float,
    target_prior: float,
    thresholds=THRESHOLDS,
) -> dict:
    weights = importance_weights(y_true, source_prior, target_prior)
    selected = best_weighted_threshold(y_true, prob_subj, weights, thresholds)
    predictions = threshold_predictions(prob_subj, selected["threshold"])
    return {
        "threshold": selected["threshold"],
        "weighted_macro_f1": selected["weighted_macro_f1"],
        "metrics_at_threshold": compute_metrics(y_true, predictions),
        "weights": weights,
    }
