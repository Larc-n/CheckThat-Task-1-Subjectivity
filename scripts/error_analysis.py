"""Qualitative error analysis for a prediction file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--probs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    gold = pd.read_csv(args.gold, sep="\t", quoting=3)
    pred = pd.read_csv(args.pred, sep="\t", quoting=3)
    probs = np.load(args.probs)
    if len(gold) != len(probs):
        raise ValueError(f"Gold rows {len(gold)} != probs {len(probs)}")

    frame = gold[["sentence_id", "sentence", "label"]].copy()
    frame["prob_subj"] = probs
    frame["pred"] = pred.set_index("sentence_id").loc[frame["sentence_id"], "label"].to_numpy()
    frame["correct"] = frame["label"] == frame["pred"]
    frame["confidence"] = np.where(
        frame["pred"] == "SUBJ", frame["prob_subj"], 1.0 - frame["prob_subj"]
    )
    frame["error_type"] = np.select(
        [
            (frame["label"] == "OBJ") & (frame["pred"] == "SUBJ"),
            (frame["label"] == "SUBJ") & (frame["pred"] == "OBJ"),
        ],
        ["false_positive_SUBJ", "false_negative_SUBJ"],
        default="correct",
    )

    errors = frame[~frame["correct"]].sort_values("confidence", ascending=False)
    top = errors.head(args.top_k)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Error analysis",
        "",
        f"Gold: `{args.gold}`",
        f"Predictions: `{args.pred}`",
        "",
        f"Total errors: {len(errors)} / {len(frame)} ({len(errors) / len(frame):.1%})",
        "",
        "| Type | Count |",
        "|---|---:|",
    ]
    for name, count in frame["error_type"].value_counts().items():
        lines.append(f"| {name} | {count} |")
    lines.extend(
        [
            "",
            f"## {len(top)} most confident errors",
            "",
            "| # | Gold | Pred | p(SUBJ) | Sentence |",
            "|---:|---|---|---:|---|",
        ]
    )
    for index, row in enumerate(top.itertuples(index=False), start=1):
        sentence = str(row.sentence).replace("|", "\\|")
        lines.append(
            f"| {index} | {row.label} | {row.pred} | {row.prob_subj:.4f} | {sentence} |"
        )
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "n": int(len(frame)),
        "errors": int(len(errors)),
        "error_rate": float(len(errors) / len(frame)),
        "by_type": {k: int(v) for k, v in frame["error_type"].value_counts().items()},
        "top_k": int(len(top)),
        "output": str(output),
    }
    (output.with_suffix(".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
