"""Average probability outputs from several runs and evaluate the ensemble."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eng.config import load_config  # noqa: E402
from src.eng.data import LABEL2ID  # noqa: E402
from src.eng.evaluate import evaluate_predictions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Probability-average ensemble")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", required=True, choices=["dev", "dev_test", "test"])
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/eng/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config, [])
    gold_path = cfg["data"][args.split]
    frame = pd.read_csv(gold_path, sep="\t", quoting=3)
    frame["y"] = frame["label"].map(LABEL2ID)

    members = []
    matrices = []
    for run in args.runs:
        run_dir = Path(run)
        path = run_dir / f"{args.split}_probs.npy"
        probs = np.load(path)
        if len(probs) != len(frame):
            raise ValueError(f"{path}: {len(probs)} rows, expected {len(frame)}")
        matrices.append(probs)
        members.append(str(run_dir))
    stacked = np.stack(matrices, axis=0)
    mean_probs = stacked.mean(axis=0)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / f"{args.split}_probs.npy", mean_probs)
    np.save(output / f"{args.split}_member_probs.npy", stacked)
    (output / "members.json").write_text(
        json.dumps(members, indent=2), encoding="utf-8"
    )

    metrics = evaluate_predictions(
        frame,
        mean_probs,
        args.threshold,
        cfg,
        args.split,
        output,
        gold_path,
    )
    summary = {
        "members": members,
        "n_members": len(members),
        "split": args.split,
        "threshold": args.threshold,
        "metrics": {
            key: metrics[key]
            for key in (
                "macro_f1",
                "subj_f1",
                "accuracy",
                "ece",
                "brier",
                "confusion_matrix",
                "official_scorer",
            )
        },
    }
    (output / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
