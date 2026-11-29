"""Quantify recurring error patterns on the test split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

FIRST_PERSON = re.compile(
    r"\b(?:I|I'm|I've|I'd|I'll|my|me|we|we're|we've|our|us)\b", re.IGNORECASE
)
QUOTE = re.compile(r"[\"\u201c\u201d']")
HEDGE = re.compile(
    r"\b(?:but|however|though|although|despite|yet|not|never|only|rather|"
    r"seems?|appears?|could|might|may)\b",
    re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Error pattern counts")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    gold = pd.read_csv(args.gold, sep="\t", quoting=3)
    pred = pd.read_csv(args.pred, sep="\t", quoting=3)
    frame = gold.merge(pred, on="sentence_id", suffixes=("_gold", "_pred"))
    frame["fp"] = (frame["label_gold"] == "OBJ") & (frame["label_pred"] == "SUBJ")
    frame["fn"] = (frame["label_gold"] == "SUBJ") & (frame["label_pred"] == "OBJ")
    frame["words"] = frame["sentence"].str.split().str.len()

    fp = frame[frame["fp"]]
    fn = frame[frame["fn"]]
    payload = {
        "n": int(len(frame)),
        "errors": int((frame["fp"] | frame["fn"]).sum()),
        "fp": int(len(fp)),
        "fn": int(len(fn)),
        "fp_first_person": int(fp["sentence"].str.contains(FIRST_PERSON).sum()),
        "fp_quote": int(fp["sentence"].str.contains(QUOTE).sum()),
        "fn_quote": int(fn["sentence"].str.contains(QUOTE).sum()),
        "fn_hedge": int(fn["sentence"].str.contains(HEDGE).sum()),
        "mean_words_all": float(frame["words"].mean()),
        "mean_words_fp": float(fp["words"].mean()),
        "mean_words_fn": float(fn["words"].mean()),
    }
    rows = [
        ("errors", payload["errors"], payload["n"]),
        ("false positives (OBJ -> SUBJ)", payload["fp"], payload["n"]),
        ("false negatives (SUBJ -> OBJ)", payload["fn"], payload["n"]),
        (
            "FP containing first-person pronoun",
            payload["fp_first_person"],
            payload["fp"],
        ),
        ("FP containing a quote mark", payload["fp_quote"], payload["fp"]),
        ("FN containing a quote mark", payload["fn_quote"], payload["fn"]),
        ("FN containing a contrast/hedge cue", payload["fn_hedge"], payload["fn"]),
    ]

    lines = [
        "# Error pattern counts",
        "",
        "| Pattern | Count | Denominator |",
        "|---|---:|---:|",
    ]
    for name, count, denom in rows:
        lines.append(f"| {name} | {count} | {denom} |")
    lines.append("")
    lines.append(
        f"Mean sentence length (words): all = {payload['mean_words_all']:.1f}, "
        f"FP = {payload['mean_words_fp']:.1f}, FN = {payload['mean_words_fn']:.1f}."
    )
    lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.with_suffix(".json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
