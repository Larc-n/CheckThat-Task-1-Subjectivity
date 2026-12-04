#!/usr/bin/env python
"""Publish the small Arabic result subset from artifacts/ara to outputs_arabic."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ara.data import LABEL2ID, load_tsv  # noqa: E402
from src.ara.ensemble import evaluate_predictions, load_oof, weighted_probability  # noqa: E402
from src.ara.metrics import bootstrap_ci, compute_metrics, threshold_predictions  # noqa: E402

SUMMARY_HEADER = [
    "Kode",
    "Model",
    "T*",
    "OOF Macro-F1",
    "Dev Macro-F1",
    "Dev-Test Macro-F1",
    "Test Macro-F1",
    "Test SUBJ-F1",
    "Test SUBJ-P",
    "Test SUBJ-R",
    "Test Accuracy",
]
RUN_LABELS = {
    "e2_marbert_local": ("E1a", "MARBERTv2"),
    "e2_arabert_local": ("E1b", "AraBERTv2"),
    "e2_araelectra_local": ("E1c", "AraELECTRA"),
    "e4_gated": ("E2", "MARBERTv2 + gated TF-IDF/POS/cue branch"),
}
EXTRA_RUNS = {
    "e3_sent": "MARBERTv2 + 3D sentiment concat",
    "e4_wce": "MARBERTv2 + class-weighted CE (no smoothing)",
    "e5_focal": "MARBERTv2 + focal loss (gamma=2)",
}


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def _dev_test_metrics(run_dir: Path, data_dir: Path) -> dict | None:
    pred_path = run_dir / "pred_dev_test.npz"
    if not pred_path.exists():
        return None
    rows = load_tsv(data_dir / "dev_test_ar.tsv", "dev_test")
    y = np.array([LABEL2ID[row["label"]] for row in rows])
    prob = np.load(pred_path)["prob"]
    if len(prob) != len(y):
        return None
    return compute_metrics(y, threshold_predictions(prob, 0.5))


def _write_header_predictions(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as reader, target.open(
        "w", encoding="utf-8", newline=""
    ) as writer:
        writer.write("sentence_id\tlabel\n")
        for line in reader:
            if line.strip():
                writer.write(line)


def _ensemble_table(ensemble: dict) -> str:
    oof = ensemble["oof_metrics"]
    rows = [
        ("Runs", ", ".join(ensemble["runs"])),
        ("Weights", json.dumps(ensemble["weights"])),
        ("Frozen threshold", f"{oof['threshold']:.2f}"),
        ("OOF t=0.5", _fmt(oof["t05"]["macro_f1"])),
        ("OOF calibrated", _fmt(oof["calibrated"]["macro_f1"])),
        ("OOF 95% CI", f"[{oof['ci']['low']:.4f}, {oof['ci']['high']:.4f}]"),
    ]
    if "dev_test" in ensemble:
        rows.append(("Dev-test calibrated", _fmt(ensemble["dev_test"]["calibrated"]["macro_f1"])))
    if "test" in ensemble:
        rows.append(("Test calibrated", _fmt(ensemble["test"]["calibrated"]["macro_f1"])))
        rows.append(("Test t=0.5", _fmt(ensemble["test"]["t05"]["macro_f1"])))
    lines = ["# Ensemble and calibration", "", "| Item | Value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in rows]
    lines += ["", "The test labels are read only when `--score-test` is passed.", ""]
    return "\n".join(lines)


def _ensemble_probability(
    source: Path, runs: list[str], weights: dict, split: str
) -> np.ndarray | None:
    path = source / "ensemble" / f"pred_{split}_probs.npz"
    if path.exists():
        return np.load(path)["prob"]
    parts = [np.load(source / "runs" / name / f"pred_{split}.npz")["prob"] for name in runs]
    if not parts:
        return None
    combined = np.zeros_like(parts[0])
    for name, part in zip(runs, parts):
        combined += float(weights[name]) * part
    return combined


def _split_metrics(prob: np.ndarray, gold_path: Path, threshold: float, split: str) -> dict:
    rows = load_tsv(gold_path, split)
    y = np.array([LABEL2ID[row["label"]] for row in rows])
    calibrated = threshold_predictions(prob, threshold)
    return {
        "split": split,
        "n": int(len(y)),
        "t05": compute_metrics(y, threshold_predictions(prob, 0.5)),
        "calibrated": compute_metrics(y, calibrated),
        "threshold": float(threshold),
        "ci": bootstrap_ci(y, calibrated),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "artifacts" / "ara"))
    parser.add_argument("--out", default=str(ROOT / "outputs_arabic"))
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "arabic"))
    parser.add_argument("--reports", default=str(ROOT / "artifacts" / "ara" / "reports"))
    parser.add_argument("--report-md", default=str(ROOT / "REPORT.md"))
    args = parser.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    data_dir = Path(args.data_dir)
    reports = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    (out / "dev_test").mkdir(exist_ok=True)
    (out / "probs").mkdir(exist_ok=True)

    ensemble_path = source / "ensemble" / "ensemble.json"
    if not ensemble_path.exists():
        raise SystemExit(f"missing {ensemble_path}")
    ensemble = json.loads(ensemble_path.read_text(encoding="utf-8"))

    threshold = float(ensemble["oof_metrics"]["threshold"])
    weights = ensemble["weights"]
    runs = ensemble["runs"]

    metrics_common = {"runs": runs, "weights": weights, "threshold": threshold}
    oof = {name: load_oof(source / "runs" / name) for name in runs}
    oof_probability = weighted_probability(
        np.vstack([oof[name]["prob"] for name in runs]),
        tuple(float(weights[name]) for name in runs),
    )
    oof_metrics = evaluate_predictions(
        oof[runs[0]]["y"], oof_probability, oof[runs[0]]["folds"], threshold
    )
    (out / "metrics" / "oof.json").write_text(
        json.dumps({**metrics_common, **oof_metrics}, indent=2), encoding="utf-8"
    )
    split_metrics = {}
    for split, gold_name in (("dev_test", "dev_test_ar.tsv"), ("test", "test_ar_labeled.tsv")):
        prob = _ensemble_probability(source, runs, weights, split)
        if prob is None:
            continue
        split_metrics[split] = _split_metrics(prob, data_dir / gold_name, threshold, split)
        (out / "metrics" / f"{split}.json").write_text(
            json.dumps({**metrics_common, **split_metrics[split]}, indent=2), encoding="utf-8"
        )

    baseline_summary = {}
    baseline_path = source / "baselines" / "summary.json"
    if baseline_path.exists():
        baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))

    rows = []
    baseline = baseline_summary.get("a1_sbert")
    if baseline:
        baseline_splits = baseline.get("splits", {})
        dev = baseline_splits.get("dev", {})
        dev_test = baseline_splits.get("dev_test", {})
        test = baseline_splits.get("test", {})
        rows.append(
            [
                "E0",
                "SBERT + Logistic Regression",
                "-",
                "",
                _fmt(dev.get("macro_f1")),
                _fmt(dev_test.get("macro_f1")),
                _fmt(test.get("macro_f1")),
                _fmt(test.get("f1_subj")),
                _fmt(test.get("precision_subj")),
                _fmt(test.get("recall_subj")),
                _fmt(test.get("accuracy")),
            ]
        )
        (out / "metrics" / "baseline.json").write_text(
            json.dumps(
                {
                    "name": "a1_sbert",
                    "description": baseline.get("description"),
                    "threshold": baseline.get("threshold", 0.5),
                    "splits": baseline_splits,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    dev_test_rows = {}
    for name in RUN_LABELS:
        run_dir = source / "runs" / name
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        dev_test = _dev_test_metrics(run_dir, data_dir)
        dev_test_rows[name] = dev_test
        code, label = RUN_LABELS[name]
        rows.append(
            [
                code,
                label,
                "-",
                _fmt(summary["metrics_t05"]["macro_f1"]),
                "",
                _fmt(dev_test["macro_f1"]) if dev_test else "",
                "",
                "",
                "",
                "",
                "",
            ]
        )

    e_results = out / "e_results.csv"
    if e_results.exists():
        with e_results.open(newline="", encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                rows.append(
                    [
                        record["Kode"],
                        record["Model"],
                        record["T*"],
                        record["OOF Macro-F1"],
                        "",
                        record["Dev-Test Macro-F1"],
                        record["Test Macro-F1"],
                        record["Test SUBJ-F1"],
                        record["Test SUBJ-P"],
                        record["Test SUBJ-R"],
                        record["Test Accuracy"],
                    ]
                )

    final = split_metrics.get("test", {}).get("calibrated", {})
    dev_final = split_metrics.get("dev_test", {}).get("calibrated", {})
    rows.append(
        [
            "E6",
            "MARBERTv2 0.8 + AraELECTRA 0.2 soft vote",
            f"{threshold:.2f}",
            _fmt(oof_metrics["t05"]["macro_f1"]),
            "",
            _fmt(dev_final.get("macro_f1")),
            _fmt(final.get("macro_f1")),
            _fmt(final.get("f1_subj")),
            _fmt(final.get("precision_subj")),
            _fmt(final.get("recall_subj")),
            _fmt(final.get("accuracy")),
        ]
    )
    if any(len(row) != len(SUMMARY_HEADER) for row in rows):
        raise ValueError("summary row width does not match the header")
    with (out / "summary_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(rows)

    ablation = reports / "cv_results.csv"
    if ablation.exists():
        (out / "ablation_results.csv").write_text(
            ablation.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8"
        )
    for name in ("ablation.md",):
        if (reports / name).exists():
            shutil.copyfile(reports / name, out / name)

    official = source / "ensemble" / "task1_mono_arabic.tsv"
    if official.exists():
        _write_header_predictions(official, out / "preds" / "task1_mono_arabic.tsv")
    for name in (*RUN_LABELS, *EXTRA_RUNS):
        pred = source / "runs" / name / "pred_dev_test.tsv"
        if pred.exists():
            shutil.copyfile(pred, out / "dev_test" / f"{name}.tsv")
        for split in ("dev_test", "test"):
            prob_path = source / "runs" / name / f"pred_{split}.npz"
            if prob_path.exists():
                np.save(
                    out / "probs" / f"{name}_{split}_probs.npy",
                    np.load(prob_path)["prob"],
                )

    for split, target in (("dev_test", "ensemble_dev_test_probs.npy"), ("test", "ensemble_test_probs.npy")):
        prob_path = source / "ensemble" / f"pred_{split}_probs.npz"
        if prob_path.exists():
            np.save(out / "probs" / target, np.load(prob_path)["prob"])
            continue
        parts = [
            np.load(source / "runs" / name / f"pred_{split}.npz")["prob"] for name in runs
        ]
        if parts:
            combined = np.zeros_like(parts[0])
            for name, part in zip(runs, parts):
                combined += float(weights[name]) * part
            np.save(out / "probs" / target, combined)

    (out / "ensemble.md").write_text(_ensemble_table(ensemble), encoding="utf-8")

    if (reports / "error_analysis.md").exists():
        text = (reports / "error_analysis.md").read_text(encoding="utf-8")
        text = text.replace("outputs/ensemble/", "artifacts/ara/ensemble/")
        (out / "error_analysis.md").write_text(text, encoding="utf-8")
    if (reports / "error_analysis.tsv").exists():
        (out / "error_analysis.tsv").write_text(
            (reports / "error_analysis.tsv").read_text(encoding="utf-8").replace("\r\n", "\n"),
            encoding="utf-8",
        )

    report_md = Path(args.report_md)
    if report_md.exists():
        text = report_md.read_text(encoding="utf-8")
        text = text.replace(
            "`/Users/user/orca/projects/diplernin`",
            "<https://github.com/Larc-n/CheckThat-Task-1-Subjectivity>",
        )
        text = text.replace("`splits/folds.csv`", "`data/arabic/folds.csv`")
        text = text.replace("`data/features/pos_ar.tsv`", "`data/arabic/features/pos_ar.tsv`")
        text = text.replace("`outputs/runs/", "`artifacts/ara/runs/")
        text = text.replace("`outputs/", "`artifacts/ara/")
        text = text.replace("`reports/", "`artifacts/ara/reports/")
        (out / "report.md").write_text(text, encoding="utf-8")

    print(f"wrote {out / 'summary_results.csv'} ({len(rows)} rows)")
    print(f"wrote {out / 'preds' / 'task1_mono_arabic.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
