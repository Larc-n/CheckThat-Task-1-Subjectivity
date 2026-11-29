"""Aggregate multi-seed run summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed summary")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        run_dir = Path(run)
        summary = _load(run_dir / "summary.json")
        if summary is None:
            continue
        dev_metrics = _load(run_dir / "metrics_dev.json")
        dev_test_metrics = _load(run_dir / "metrics_dev_test.json")
        dev_block = summary.get("dev", {})
        dev_test_block = summary.get("dev_test", {})
        row = {
            "run": run_dir.name,
            "seed": summary.get("seed"),
            "best_epoch": summary.get("best_epoch"),
            "epochs": summary.get("epochs"),
            "train_seconds": summary.get("train_seconds"),
            "dev_macro_f1": (
                dev_metrics.get("macro_f1")
                if dev_metrics
                else dev_block.get("macro_f1_at_tau", dev_block.get("macro_f1"))
            ),
            "dev_subj_f1": (
                dev_metrics.get("subj_f1")
                if dev_metrics
                else dev_block.get("subj_f1_at_tau", dev_block.get("subj_f1"))
            ),
            "dev_test_macro_f1": (
                dev_test_metrics.get("macro_f1")
                if dev_test_metrics
                else dev_test_block.get(
                    "macro_f1_at_tau", dev_test_block.get("macro_f1")
                )
            ),
            "dev_test_subj_f1": (
                dev_test_metrics.get("subj_f1")
                if dev_test_metrics
                else dev_test_block.get(
                    "subj_f1_at_tau", dev_test_block.get("subj_f1")
                )
            ),
            "dev_test_macro_f1_at_0.5": dev_test_block.get("macro_f1_at_0.5"),
        }
        rows.append(row)

    if not rows:
        raise SystemExit("No run summaries found")

    keys = [
        "dev_macro_f1",
        "dev_subj_f1",
        "dev_test_macro_f1",
        "dev_test_subj_f1",
        "dev_test_macro_f1_at_0.5",
    ]
    aggregate = {}
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            continue
        array = np.asarray(values, dtype=float)
        aggregate[key] = {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "min": float(array.min()),
            "max": float(array.max()),
            "n": int(len(array)),
        }

    payload = {"runs": rows, "aggregate": aggregate}
    print(json.dumps(payload, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
