"""Reliability table (calibration bins) for a probability file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Reliability table")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--probs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    gold = pd.read_csv(args.gold, sep="\t", quoting=3)
    probs = np.load(args.probs)
    y = gold["label"].map({"OBJ": 0, "SUBJ": 1}).to_numpy()
    if len(y) != len(probs):
        raise ValueError(f"Gold {len(y)} != probs {len(probs)}")

    confidence = np.maximum(probs, 1.0 - probs)
    prediction = (probs >= 0.5).astype(int)
    correct = (prediction == y).astype(float)
    boundaries = np.linspace(0.0, 1.0, args.bins + 1)

    rows = []
    ece = 0.0
    for index in range(args.bins):
        low, high = boundaries[index], boundaries[index + 1]
        if index == 0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence > low) & (confidence <= high)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": f"{low:.1f}-{high:.1f}",
                    "n": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        mean_conf = float(confidence[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - mean_conf)
        ece += (count / len(y)) * gap
        rows.append(
            {
                "bin": f"{low:.1f}-{high:.1f}",
                "n": count,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "gap": gap,
            }
        )

    brier = float(np.mean((probs - y) ** 2))
    lines = [
        "# Reliability table",
        "",
        f"Gold: `{args.gold}`",
        f"Probabilities: `{args.probs}`",
        "",
        f"ECE = {ece:.4f}, Brier = {brier:.4f}, n = {len(y)}",
        "",
        "| Confidence bin | n | Mean confidence | Accuracy | Gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["n"] == 0:
            lines.append(f"| {row['bin']} | 0 | — | — | — |")
        else:
            lines.append(
                f"| {row['bin']} | {row['n']} | {row['mean_confidence']:.4f} | "
                f"{row['accuracy']:.4f} | {row['gap']:.4f} |"
            )
    lines.append("")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    payload = {"ece": float(ece), "brier": brier, "n": int(len(y)), "bins": rows}
    (output.with_suffix(".json")).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"ece": ece, "brier": brier, "n": len(y)}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
