"""Weighted soft voting, nested threshold selection, and prior-aware evaluation."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .calibration import THRESHOLDS, em_prior, prior_adjusted_threshold
from .metrics import (
    bootstrap_ci,
    compute_metrics,
    fold_metrics,
    mcnemar,
    paired_bootstrap,
    threshold_predictions,
)


def simplex_weights(step: float = 0.05, count: int = 3) -> list[tuple[float, ...]]:
    units = int(round(1 / step))
    weights = [
        tuple(value / units for value in combo)
        for combo in itertools.product(range(units + 1), repeat=count)
        if sum(combo) == units
    ]
    return sorted(weights)


def macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for label in (0, 1):
        true_positive = float(np.sum((y_true == label) & (y_pred == label)))
        false_positive = float(np.sum((y_true != label) & (y_pred == label)))
        false_negative = float(np.sum((y_true == label) & (y_pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def best_threshold_fast(
    y_true: np.ndarray, prob: np.ndarray, thresholds=THRESHOLDS
) -> float:
    best_score = -1.0
    best_threshold = 0.5
    for threshold in thresholds:
        score = macro_f1_binary(y_true, prob >= threshold)
        if (score, -abs(threshold - 0.5)) > (best_score, -abs(best_threshold - 0.5)):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def nested_predictions(y_true: np.ndarray, prob: np.ndarray, folds: np.ndarray) -> dict:
    predictions = np.zeros(len(y_true), dtype=int)
    chosen = []
    for fold in sorted(set(folds.tolist())):
        mask = folds == fold
        threshold = best_threshold_fast(y_true[~mask], prob[~mask])
        chosen.append({"fold": int(fold), "threshold": threshold})
        predictions[mask] = (prob[mask] >= threshold).astype(int)
    return {"predictions": predictions, "chosen": chosen}


def weighted_probability(probabilities: np.ndarray, weights: tuple[float, ...]) -> np.ndarray:
    return np.average(probabilities, axis=0, weights=weights)


def nested_weight_predictions(oof: dict[str, dict], step: float = 0.05) -> dict:
    """Leave-one-fold-out weight and threshold selection, so the score is not the
    maximum that the search itself saw."""
    names = list(oof)
    y_true = oof[names[0]]["y"]
    folds = oof[names[0]]["folds"]
    matrix = np.vstack([oof[name]["prob"] for name in names])
    predictions = np.zeros(len(y_true), dtype=int)
    chosen = []
    for fold in sorted(set(folds.tolist())):
        outer = folds == fold
        inner = {
            name: {
                key: oof[name][key][~outer]
                for key in ("y", "prob", "folds")
            }
            for name in names
        }
        selection = choose_weights(inner, step=step)
        weights = tuple(selection["weights"][name] for name in names)
        threshold = best_threshold_fast(
            y_true[~outer], weighted_probability(matrix[:, ~outer], weights)
        )
        predictions[outer] = (
            weighted_probability(matrix[:, outer], weights) >= threshold
        ).astype(int)
        chosen.append(
            {
                "fold": int(fold),
                "threshold": threshold,
                "weights": dict(zip(names, weights)),
            }
        )
    return {
        "predictions": predictions,
        "chosen": chosen,
        "macro_f1": macro_f1_binary(y_true, predictions),
    }


def choose_weights(oof: dict[str, dict], step: float = 0.05) -> dict:
    names = list(oof)
    y_true = oof[names[0]]["y"]
    folds = oof[names[0]]["folds"]
    for name in names[1:]:
        if not np.array_equal(oof[name]["y"], y_true):
            raise ValueError(f"{name}: OOF labels do not match {names[0]}")
        if not np.array_equal(oof[name]["folds"], folds):
            raise ValueError(f"{name}: OOF folds do not match {names[0]}")
    matrix = np.vstack([oof[name]["prob"] for name in names])

    scored = []
    for weights in simplex_weights(step=step, count=len(names)):
        probability = weighted_probability(matrix, weights)
        nested = nested_predictions(y_true, probability, folds)
        score = macro_f1_binary(y_true, nested["predictions"])
        scored.append(
            {
                "weights": dict(zip(names, weights)),
                "nested_macro_f1": float(score),
                "thresholds": nested["chosen"],
                "predictions": nested["predictions"],
            }
        )
    best = max(scored, key=lambda row: (row["nested_macro_f1"], row["weights"][names[0]]))
    equal_weights = tuple(1 / len(names) for _ in names)
    equal_probability = weighted_probability(matrix, equal_weights)
    equal_nested = nested_predictions(y_true, equal_probability, folds)
    equal = {
        "weights": dict(zip(names, equal_weights)),
        "nested_macro_f1": macro_f1_binary(y_true, equal_nested["predictions"]),
        "thresholds": equal_nested["chosen"],
        "predictions": equal_nested["predictions"],
    }
    best["equal_weights"] = equal
    best["oof_matrix"] = matrix
    best["names"] = names
    return best


def evaluate_predictions(
    y_true: np.ndarray,
    probability: np.ndarray,
    folds: np.ndarray,
    threshold: float,
    reference_probability: np.ndarray | None = None,
) -> dict:
    at_half = compute_metrics(y_true, threshold_predictions(probability, 0.5))
    at_threshold = compute_metrics(y_true, threshold_predictions(probability, threshold))
    nested = nested_predictions(y_true, probability, folds)
    ci = bootstrap_ci(y_true, threshold_predictions(probability, threshold))
    result = {
        "n": int(len(y_true)),
        "t05": at_half,
        "calibrated": at_threshold,
        "threshold": float(threshold),
        "nested": {
            "macro_f1": macro_f1_binary(y_true, nested["predictions"]),
            "thresholds": nested["chosen"],
        },
        "ci": ci,
        "folds": fold_metrics(
            y_true, threshold_predictions(probability, threshold), folds
        ),
    }
    if reference_probability is not None:
        result["paired_vs_reference"] = paired_bootstrap(
            y_true,
            threshold_predictions(probability, threshold),
            threshold_predictions(reference_probability, threshold),
        )
        result["mcnemar_vs_reference"] = mcnemar(
            y_true,
            threshold_predictions(probability, threshold),
            threshold_predictions(reference_probability, threshold),
        )
    return result


def disagreement(probabilities: list[np.ndarray], threshold: float = 0.5) -> dict:
    predictions = [(probability >= threshold).astype(int) for probability in probabilities]
    rates = {}
    for left in range(len(predictions)):
        for right in range(left + 1, len(predictions)):
            rates[f"{left}-{right}"] = float(np.mean(predictions[left] != predictions[right]))
    return rates


def prior_variant(
    y_oof: np.ndarray,
    oof_probability: np.ndarray,
    target_probability: np.ndarray,
    source_prior: float,
) -> dict:
    estimate = em_prior(target_probability, source_prior=source_prior)
    adjusted = prior_adjusted_threshold(
        y_oof,
        oof_probability,
        source_prior=source_prior,
        target_prior=estimate["subj_prior"],
    )
    return {
        "target_prior": estimate,
        "threshold": adjusted["threshold"],
        "metrics": adjusted["metrics_at_threshold"],
        "target_predictions": threshold_predictions(
            target_probability, adjusted["threshold"]
        ),
    }


def load_oof(run_dir: str | Path) -> dict:
    data = np.load(Path(run_dir) / "oof.npz", allow_pickle=True)
    return {
        "row_ids": data["row_ids"],
        "y": data["y"],
        "prob": data["prob"],
        "folds": data["folds"],
    }


def load_split_predictions(run_dir: str | Path, split: str) -> dict:
    data = np.load(Path(run_dir) / f"pred_{split}.npz", allow_pickle=True)
    return {
        "row_ids": data["row_ids"],
        "sentence_ids": data["sentence_ids"],
        "prob": data["prob"],
        "folds": int(data["folds"]),
    }
