#!/usr/bin/env python
"""Score the Arabic E3/E4/E5 runs and write the published E tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ara.calibration import nested_threshold  # noqa: E402
from src.ara.data import LABEL2ID, load_tsv  # noqa: E402
from src.ara.metrics import (  # noqa: E402
    bootstrap_ci,
    compute_metrics,
    paired_bootstrap,
    threshold_predictions,
)

RUNS = {
    "e3_sent": "E3 MARBERTv2 + 3D sentiment concat",
    "e4_wce": "E4 MARBERTv2 + class-weighted CE (no smoothing)",
    "e5_focal": "E5 MARBERTv2 + focal loss (gamma=2)",
}
HEADER = [
    "Kode",
    "Model",
    "T*",
    "OOF Macro-F1",
    "Nested OOF Macro-F1",
    "Dev Macro-F1",
    "Dev-Test Macro-F1",
    "Test Macro-F1",
    "Test SUBJ-F1",
    "Test SUBJ-P",
    "Test SUBJ-R",
    "Test Accuracy",
]


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def _load_run(source: Path, name: str) -> dict:
    run_dir = source / "runs" / name
    oof = np.load(run_dir / "oof.npz", allow_pickle=True)
    out = {
        "run_dir": run_dir,
        "y": oof["y"],
        "prob": oof["prob"],
        "folds": oof["folds"],
    }
    nested = nested_threshold(out["y"], out["prob"], out["folds"])
    thresholds = [row["threshold"] for row in nested["chosen"]]
    out["threshold"] = float(np.median(thresholds))
    out["nested"] = nested
    out["oof_t05"] = compute_metrics(
        out["y"], threshold_predictions(out["prob"], 0.5)
    )
    out["oof_nested"] = nested["metrics"]
    return out


def _split_rows(data_dir: Path, split: str) -> list[dict]:
    name = "dev_test_ar.tsv" if split == "dev_test" else "test_ar_labeled.tsv"
    return load_tsv(data_dir / name, split)


def _split_prob(run: dict, split: str) -> np.ndarray:
    data = np.load(run["run_dir"] / f"pred_{split}.npz", allow_pickle=True)
    rows = _split_rows(DATA_DIR, split)
    expected = [row["sentence_id"] for row in rows]
    actual = [str(value) for value in data["sentence_ids"]]
    if actual != expected:
        raise ValueError(f"{split}: prediction rows are not aligned")
    return data["prob"]


def _split_metrics(run: dict, split: str) -> dict:
    rows = _split_rows(DATA_DIR, split)
    y = np.array([LABEL2ID[row["label"]] for row in rows])
    prob = _split_prob(run, split)
    return {
        "y": y,
        "prob": prob,
        "t05": compute_metrics(y, threshold_predictions(prob, 0.5)),
        "frozen": compute_metrics(y, threshold_predictions(prob, run["threshold"])),
        "ci": bootstrap_ci(y, threshold_predictions(prob, 0.5)),
    }


def _comparison(
    label: str,
    a: dict,
    b: dict,
    split: str,
    threshold: float | None = None,
) -> dict:
    if split == "oof":
        y = a["y"]
        threshold = None
        pred_a = a["nested"]["predictions"]
        pred_b = b["nested"]["predictions"]
    else:
        y = a[split]["y"]
        pred_a = threshold_predictions(a[split]["prob"], 0.5 if threshold is None else threshold)
        pred_b = threshold_predictions(b[split]["prob"], 0.5 if threshold is None else threshold)
    stats = paired_bootstrap(y, pred_a, pred_b)
    return {
        "Comparison": label,
        "Split": split,
        "Threshold": "nested" if split == "oof" else ("0.50" if threshold is None else f"{threshold:.2f}"),
        "Delta": stats["mean_delta"],
        "CI low": stats["low"],
        "CI high": stats["high"],
        "p": stats["p_value"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "artifacts" / "ara"))
    parser.add_argument("--out", default=str(ROOT / "outputs_arabic"))
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "arabic"))
    args = parser.parse_args()

    global DATA_DIR
    DATA_DIR = Path(args.data_dir)
    source = Path(args.source)
    out = Path(args.out)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    runs = {name: _load_run(source, name) for name in RUNS}
    for run in runs.values():
        run["dev_test"] = _split_metrics(run, "dev_test")
        run["test"] = _split_metrics(run, "test")

    rows = []
    for name, label in RUNS.items():
        run = runs[name]
        test = run["test"]["t05"]
        rows.append(
            [
                name.split("_")[0].upper(),
                label,
                f"{run['threshold']:.2f}",
                _fmt(run["oof_t05"]["macro_f1"]),
                _fmt(run["oof_nested"]["macro_f1"]),
                "",
                _fmt(run["dev_test"]["t05"]["macro_f1"]),
                _fmt(test["macro_f1"]),
                _fmt(test["f1_subj"]),
                _fmt(test["precision_subj"]),
                _fmt(test["recall_subj"]),
                _fmt(test["accuracy"]),
            ]
        )
    with (out / "e_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)

    comparisons = [
        _comparison("E3 sentiment vs E4 weighted CE", runs["e3_sent"], runs["e4_wce"], "oof"),
        _comparison("E3 sentiment vs E4 weighted CE", runs["e3_sent"], runs["e4_wce"], "dev_test"),
        _comparison("E3 sentiment vs E4 weighted CE", runs["e3_sent"], runs["e4_wce"], "test"),
        _comparison("E5 focal vs E4 weighted CE", runs["e5_focal"], runs["e4_wce"], "oof"),
        _comparison("E5 focal vs E4 weighted CE", runs["e5_focal"], runs["e4_wce"], "dev_test"),
        _comparison("E5 focal vs E4 weighted CE", runs["e5_focal"], runs["e4_wce"], "test"),
    ]

    def _ensemble_prob_path(split: str) -> Path | None:
        published = out / "probs" / f"ensemble_{split}_probs.npy"
        if published.exists():
            return published
        internal = source / "ensemble" / f"pred_{split}_probs.npz"
        return internal if internal.exists() else None

    baseline_test = source / "baselines" / "a1_sbert_test.npz"
    baseline_dev_test = source / "baselines" / "a1_sbert_dev_test.npz"
    ensemble_test = _ensemble_prob_path("test")
    ensemble_dev_test = _ensemble_prob_path("dev_test")
    frozen = 0.5
    ensemble_json = source / "ensemble" / "ensemble.json"
    test_metrics_path = out / "metrics" / "test.json"
    if ensemble_json.exists():
        frozen = float(
            json.loads(ensemble_json.read_text(encoding="utf-8"))["oof_metrics"]["threshold"]
        )
    elif test_metrics_path.exists():
        frozen = float(json.loads(test_metrics_path.read_text(encoding="utf-8"))["threshold"])
    for split, gold_name, baseline_path, ensemble_path in (
        ("dev_test", "dev_test_ar.tsv", baseline_dev_test, ensemble_dev_test),
        ("test", "test_ar_labeled.tsv", baseline_test, ensemble_test),
    ):
        if not (
            baseline_path.exists()
            and ensemble_path is not None
            and ensemble_path.exists()
        ):
            continue
        gold = load_tsv(DATA_DIR / gold_name, split)
        y = np.array([LABEL2ID[row["label"]] for row in gold])
        baseline = np.load(baseline_path, allow_pickle=True)
        if [str(v) for v in baseline["sentence_ids"]] != [row["sentence_id"] for row in gold]:
            raise ValueError(f"{split}: baseline rows are not aligned")
        if ensemble_path.suffix == ".npz":
            ensemble_prob = np.load(ensemble_path, allow_pickle=True)["prob"]
        else:
            ensemble_prob = np.load(ensemble_path)
        for label, ensemble_threshold in (
            ("E6 t=0.50 / E0 t=0.50", 0.5),
            (f"E6 t={frozen:.2f} / E0 t=0.50", frozen),
        ):
            stats = paired_bootstrap(
                y,
                threshold_predictions(ensemble_prob, ensemble_threshold),
                threshold_predictions(baseline["prob"], 0.5),
            )
            comparisons.append(
                {
                    "Comparison": "E6 ensemble vs E0 baseline",
                    "Split": split,
                    "Threshold": label,
                    "Delta": stats["mean_delta"],
                    "CI low": stats["low"],
                    "CI high": stats["high"],
                    "p": stats["p_value"],
                }
            )
    with (out / "e_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    for name, run in runs.items():
        payload = {
            "name": name,
            "description": RUNS[name],
            "threshold": run["threshold"],
            "oof": {"t05": run["oof_t05"], "nested": run["oof_nested"]},
            "dev_test": {"t05": run["dev_test"]["t05"], "frozen": run["dev_test"]["frozen"]},
            "test": {"t05": run["test"]["t05"], "frozen": run["test"]["frozen"], "ci": run["test"]["ci"]},
        }
        (out / "metrics" / f"{name}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    for row in rows:
        print(row)
    for row in comparisons:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
