"""Aggregate OOF predictions into the CV report and ablation table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .calibration import best_threshold, nested_threshold
from .metrics import (
    bootstrap_ci,
    compute_metrics,
    fold_metrics,
    paired_bootstrap,
    threshold_predictions,
)

DESCRIPTIONS = {
    "a1_sbert": "E0 baseline SBERT + logistic regression (grouped OOF)",
    "e2_marbert": "E1a MARBERTv2, class-weighted CE",
    "e2_arabert": "E1b AraBERTv2, class-weighted CE",
    "e2_araelectra": "E1c AraELECTRA, class-weighted CE",
    "e2_marbert_local": "E1a MARBERTv2, local MPS",
    "e2_arabert_local": "E1b AraBERTv2, local MPS",
    "e2_araelectra_local": "E1c AraELECTRA, local MPS",
    "e4_gated": "E2 MARBERTv2 + gated TF-IDF/POS/cue branch",
    "e3_sent": "E3 MARBERTv2 + 3D sentiment concat",
    "e4_wce": "E4 MARBERTv2 + class-weighted CE (no smoothing)",
    "e5_focal": "E5 MARBERTv2 + focal loss (gamma=2)",
    "a1_no_gate": "E2 with gate forced to zero at inference",
    "a2_concat": "MARBERTv2 + plain concatenation, no gate",
    "a3_tfidf": "MARBERTv2 + char TF-IDF only",
}


def _evaluate(y: np.ndarray, prob: np.ndarray, folds: np.ndarray) -> dict:
    predictions_05 = threshold_predictions(prob, 0.5)
    metrics_05 = compute_metrics(y, predictions_05)
    nested = nested_threshold(y, prob, folds)
    full = best_threshold(y, prob)
    ci = bootstrap_ci(y, nested["predictions"])
    fold_report = fold_metrics(y, nested["predictions"], folds)
    return {
        "metrics_t05": metrics_05,
        "nested": {
            "thresholds": nested["chosen"],
            "metrics": nested["metrics"],
            "predictions": nested["predictions"],
        },
        "full_oof_threshold": full["threshold"],
        "full_oof_metrics": full,
        "ci": ci,
        "folds": fold_report,
    }


def load_experiments(output_dir: str | Path) -> dict[str, dict]:
    output_dir = Path(output_dir)
    experiments = {}

    baseline_dir = output_dir / "baselines"
    if baseline_dir.exists():
        for path in sorted(baseline_dir.glob("*.npz")):
            data = np.load(path, allow_pickle=True)
            if not {"y", "prob", "folds"}.issubset(data.files):
                continue
            experiments[path.stem] = {
                "y": data["y"],
                "prob": data["prob"],
                "folds": data["folds"],
            }

    runs_dir = output_dir / "runs"
    if runs_dir.exists():
        for path in sorted(runs_dir.glob("*/oof.npz")):
            data = np.load(path, allow_pickle=True)
            experiments[path.parent.name] = {
                "y": data["y"],
                "prob": data["prob"],
                "folds": data["folds"],
            }
    return experiments


def build_report(output_dir: str | Path, report_dir: str | Path, reference: str = "a2_unweighted") -> dict:
    output_dir = Path(output_dir)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    experiments = load_experiments(output_dir)
    if not experiments:
        raise RuntimeError(f"no OOF predictions found under {output_dir}")

    evaluated = {}
    for name, data in experiments.items():
        result = _evaluate(data["y"], data["prob"], data["folds"])
        result["description"] = DESCRIPTIONS.get(name, name)
        result["n"] = int(len(data["y"]))
        evaluated[name] = result

    if reference not in evaluated:
        reference = next(iter(evaluated))

    rows = []
    for name, result in evaluated.items():
        compared = None
        if name != reference:
            compared = paired_bootstrap(
                experiments[name]["y"],
                result["nested"]["predictions"],
                evaluated[reference]["nested"]["predictions"],
            )
        rows.append(
            {
                "experiment": name,
                "description": result["description"],
                "n": result["n"],
                "macro_f1_t05": result["metrics_t05"]["macro_f1"],
                "f1_obj_t05": result["metrics_t05"]["f1_obj"],
                "f1_subj_t05": result["metrics_t05"]["f1_subj"],
                "nested_threshold": float(np.mean([x["threshold"] for x in result["nested"]["thresholds"]])),
                "macro_f1_nested": result["nested"]["metrics"]["macro_f1"],
                "f1_obj_nested": result["nested"]["metrics"]["f1_obj"],
                "f1_subj_nested": result["nested"]["metrics"]["f1_subj"],
                "precision_subj_nested": result["nested"]["metrics"]["precision_subj"],
                "recall_subj_nested": result["nested"]["metrics"]["recall_subj"],
                "ci_low": result["ci"]["low"],
                "ci_high": result["ci"]["high"],
                "fold_mean": result["folds"]["macro_f1_mean"],
                "fold_sd": result["folds"]["macro_f1_sd"],
                "full_oof_threshold": result["full_oof_threshold"],
                "delta_vs_reference": compared["mean_delta"] if compared else 0.0,
                "p_vs_reference": compared["p_value"] if compared else 1.0,
            }
        )

    csv_path = report_dir / "cv_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    details = {
        "reference": reference,
        "experiments": {
            name: {
                "description": result["description"],
                "metrics_t05": result["metrics_t05"],
                "nested_metrics": result["nested"]["metrics"],
                "nested_thresholds": result["nested"]["thresholds"],
                "full_oof_threshold": result["full_oof_threshold"],
                "full_oof_metrics": result["full_oof_metrics"],
                "ci": result["ci"],
                "folds": result["folds"],
            }
            for name, result in evaluated.items()
        },
        "rows": rows,
    }
    (report_dir / "cv_results.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Cross-validation ablation",
        "",
        "Primary estimate: 5-fold article-grouped CV on train + dev (2,913 rows).",
        "The nested column selects the threshold on the other four folds and applies it to the held-out fold.",
        "The full-OOF threshold is for deployment only and is not the headline CV estimate.",
        "",
        "| Experiment | Description | macro-F1 t=0.5 | Nested macro-F1 | 95% CI | Fold mean ± SD | Delta vs reference | p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} | {row['description']} | {row['macro_f1_t05']:.4f} | "
            f"{row['macro_f1_nested']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
            f"{row['fold_mean']:.4f} ± {row['fold_sd']:.4f} | "
            f"{row['delta_vs_reference']:+.4f} | {row['p_vs_reference']:.4f} |"
        )
    lines += [
        "",
        f"Reference for paired comparisons: `{reference}`.",
        "",
        "A difference smaller than one fold standard deviation is not treated as evidence.",
        "The official test set is not touched by this report.",
    ]
    (report_dir / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return details
