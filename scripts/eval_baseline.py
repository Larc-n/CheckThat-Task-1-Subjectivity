"""Evaluate the official SBERT + Logistic Regression baseline on English splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eng.data import LABEL2ID  # noqa: E402
from src.eng.evaluate import run_official_scorer  # noqa: E402
from src.eng.metrics import bootstrap_ci, compute_metrics  # noqa: E402

BASELINE_DIR = ROOT / "artifacts" / "eng" / "baseline"
SPLITS = {
    "dev": (
        ROOT / "data" / "english" / "dev_en.tsv",
        BASELINE_DIR / "pred_dev.tsv",
    ),
    "dev_test": (
        ROOT / "data" / "english" / "dev_test_en.tsv",
        BASELINE_DIR / "pred_dev_test.tsv",
    ),
    "test": (
        ROOT / "data" / "english" / "test_en_labeled.tsv",
        BASELINE_DIR / "pred_test.tsv",
    ),
}


def main() -> None:
    for split, (gold_path, pred_path) in SPLITS.items():
        gold = pd.read_csv(gold_path, sep="\t", quoting=3)
        pred = pd.read_csv(pred_path, sep="\t", quoting=3)
        gold = gold[["sentence_id", "label"]].rename(columns={"label": "gold"})
        pred = pred[["sentence_id", "label"]].rename(columns={"label": "pred"})
        merged = gold.merge(pred, on="sentence_id")
        if len(merged) != len(gold):
            raise ValueError(f"Missing predictions for {split}")
        y_true = merged["gold"].map(LABEL2ID).to_numpy()
        y_pred = merged["pred"].map(LABEL2ID).to_numpy()

        metrics = compute_metrics(y_true, y_pred)
        metrics["bootstrap"] = bootstrap_ci(y_true, y_pred, n_samples=1000, seed=42)
        metrics["official_scorer"] = run_official_scorer(gold_path, pred_path)
        metrics["split"] = split
        metrics["threshold"] = None
        metrics["model"] = "SBERT + LogisticRegression (official baseline)"
        output = BASELINE_DIR / f"metrics_{split}.json"
        output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(
            f"{split}: macro-F1={metrics['macro_f1']:.4f} "
            f"SUBJ-F1={metrics['subj_f1']:.4f} "
            f"acc={metrics['accuracy']:.4f} "
            f"CI=[{metrics['bootstrap']['ci_low']:.4f}, {metrics['bootstrap']['ci_high']:.4f}]"
        )


if __name__ == "__main__":
    main()
