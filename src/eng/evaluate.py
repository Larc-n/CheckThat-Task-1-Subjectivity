"""Prediction export, metric computation and official scorer bridge."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import ID2LABEL
from .metrics import bootstrap_ci, compute_metrics


def write_predictions(
    sentence_ids: list[str],
    probs: np.ndarray,
    threshold: float,
    path: str | Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [ID2LABEL[int(value)] for value in (probs >= threshold).astype(int)]
    frame = pd.DataFrame({"sentence_id": sentence_ids, "label": labels})
    frame.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_NONE)
    return path


def run_official_scorer(
    gold_path: str | Path,
    pred_path: str | Path,
) -> dict[str, float]:
    command = [
        sys.executable,
        "scorer/evaluate.py",
        "-g",
        str(gold_path),
        "-p",
        str(pred_path),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False
    )
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    metrics: dict[str, float] = {}
    for line in output.splitlines():
        line = line.strip()
        for key in (
            "macro-F1",
            "macro-P",
            "macro-R",
            "SUBJ-F1",
            "SUBJ-P",
            "SUBJ-R",
            "accuracy",
        ):
            if line.startswith(f"{key}:"):
                metrics[key] = float(line.split(":", 1)[1].strip())
    if not metrics:
        raise RuntimeError(f"Official scorer produced no metrics:\n{output}")
    return metrics


def evaluate_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    cfg: dict[str, Any],
    split_name: str,
    run_dir: str | Path,
    gold_path: str | Path,
    write_official: bool = True,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions = (probs >= threshold).astype(int)
    labels = df["y"].to_numpy()
    metrics = compute_metrics(
        labels,
        predictions,
        probs=probs,
        ece_bins=int(cfg["eval"]["ece_bins"]),
    )
    metrics["split"] = split_name
    metrics["threshold"] = float(threshold)
    metrics["bootstrap"] = bootstrap_ci(
        labels,
        predictions,
        n_samples=int(cfg["eval"]["bootstrap_samples"]),
        seed=int(cfg["eval"]["bootstrap_seed"]),
    )

    pred_path = write_predictions(
        df["sentence_id"].astype(str).tolist(),
        probs,
        threshold,
        run_dir / f"pred_{split_name}.tsv",
    )
    metrics["prediction_path"] = str(pred_path)

    if write_official:
        metrics["official_scorer"] = run_official_scorer(gold_path, pred_path)

    (run_dir / f"metrics_{split_name}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
