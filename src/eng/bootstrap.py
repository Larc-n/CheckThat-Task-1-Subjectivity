"""Paired bootstrap comparison between two prediction files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from .data import LABEL2ID
from .metrics import paired_bootstrap


def _read_tsv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def compare_prediction_files(
    gold_path: str | Path,
    pred_a_path: str | Path,
    pred_b_path: str | Path,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    gold = _read_tsv(gold_path)[["sentence_id", "label"]].rename(
        columns={"label": "gold"}
    )
    pred_a = _read_tsv(pred_a_path)[["sentence_id", "label"]].rename(
        columns={"label": "pred_a"}
    )
    pred_b = _read_tsv(pred_b_path)[["sentence_id", "label"]].rename(
        columns={"label": "pred_b"}
    )
    merged = gold.merge(pred_a, on="sentence_id").merge(pred_b, on="sentence_id")
    if len(merged) != len(gold):
        raise ValueError("Prediction files do not cover the gold sentence ids")
    y_true = merged["gold"].map(LABEL2ID).to_numpy()
    y_a = merged["pred_a"].map(LABEL2ID).to_numpy()
    y_b = merged["pred_b"].map(LABEL2ID).to_numpy()
    result = paired_bootstrap(
        y_true, y_a, y_b, n_samples=n_samples, seed=seed
    )
    result["n"] = int(len(merged))
    result["pred_a"] = str(pred_a_path)
    result["pred_b"] = str(pred_b_path)
    return result
