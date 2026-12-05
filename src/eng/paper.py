"""Artifact-driven RM1-RM4 tables for the English CheckThat! 2025 submission.

This module never trains a model and never evaluates the test split. It reads
the frozen artifacts under ``artifacts/eng`` and produces the tables used in
the final paper. Missing artifacts raise immediately with the run name and the
expected path so the caller can reproduce them manually.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "eng"
RUNS = ART / "runs"
FINAL = ART / "final"
BASELINE = ART / "baseline"
OUTPUTS = ROOT / "outputs_english"

FINAL_DEV_TEST = FINAL / "final_modernbert_best_dev_test"
FINAL_TEST = FINAL / "final_modernbert_best_test"
ARCHIVE_TEST = FINAL / "archive_3epoch_test"
CV_DIR = RUNS / "cv_modernbert_best_s42"

DEFAULT_EXPORT = ROOT / "outputs_english_rm_aligned"
DASH = "\u2014"

TABLE_COLUMNS = [
    "Kode",
    "Model",
    "Dev Macro-F1",
    "Dev-Test Macro-F1",
    "Test Macro-F1",
    "Dev-Test SUBJ-F1",
    "Test SUBJ-F1",
    "Delta vs B0 (Dev-Test)",
]

RUN_SPECS: dict[str, dict[str, str]] = {
    "I1": {"run": "i1_modernbert_s42", "model": "ModernBERT-base + gated FinBERT", "rm": "RM1"},
    "I2": {"run": "i2_mdeberta_s42", "model": "mDeBERTa-v3-base + gated FinBERT", "rm": "RM1"},
    "I3": {"run": "i3_deberta_s42", "model": "DeBERTa-v3-base + gated FinBERT", "rm": "RM1"},
    "I4": {"run": "i4_xlmr_base_s42", "model": "XLM-RoBERTa-base + gated FinBERT", "rm": "RM1"},
    "I5": {"run": "i5_xlmr_large_s42", "model": "XLM-RoBERTa-large + gated FinBERT", "rm": "RM1"},
    "I6": {"run": "i6_neobert_s42", "model": "NeoBERT + gated FinBERT", "rm": "RM1"},
    "A": {"run": "a_ce_nosent_s42", "model": "CE, no sentiment", "rm": "RM3"},
    "B": {
        "run": "b_weighted_ce_nosent_s42",
        "model": "Class-weighted CE, no sentiment",
        "rm": "RM3",
    },
    "C": {
        "run": "c_focal_nosent_s42",
        "model": "Focal loss (gamma=2), no sentiment",
        "rm": "RM3",
    },
    "E": {"run": "e_sent1_concat_s42", "model": "Sentiment 1D + concat", "rm": "RM2"},
    "F": {"run": "f_sent3_concat_s42", "model": "Sentiment 3D + concat", "rm": "RM2"},
    "G2": {
        "run": "g2_sent3_gated_bg2_s42",
        "model": "Sentiment 3D + gated (proj 16, bias -2)",
        "rm": "RM2",
    },
    "J": {
        "run": "j_weighted_ce_sent3_gated_s42",
        "model": "CW-CE + sentiment 3D gated",
        "rm": "RM2",
    },
}

OPTIONAL_RUN_SPECS: dict[str, dict[str, str]] = {
    "I2*": {
        "run": "rm1_i2_nosent_s42",
        "config": "configs/eng/rm1/i2_nosent.yaml",
        "model": "mDeBERTa-v3-base (no sentiment)",
        "rm": "RM1",
    },
    "I3*": {
        "run": "rm1_i3_nosent_s42",
        "config": "configs/eng/rm1/i3_nosent.yaml",
        "model": "DeBERTa-v3-base (no sentiment)",
        "rm": "RM1",
    },
    "I4*": {
        "run": "rm1_i4_nosent_s42",
        "config": "configs/eng/rm1/i4_nosent.yaml",
        "model": "XLM-RoBERTa-base (no sentiment)",
        "rm": "RM1",
    },
    "I5*": {
        "run": "rm1_i5_nosent_s42",
        "config": "configs/eng/rm1/i5_nosent.yaml",
        "model": "XLM-RoBERTa-large (no sentiment)",
        "rm": "RM1",
    },
    "I6*": {
        "run": "rm1_i6_nosent_s42",
        "config": "configs/eng/rm1/i6_nosent.yaml",
        "model": "NeoBERT (no sentiment)",
        "rm": "RM1",
    },
    "JCONCAT": {
        "run": "rm2_cwce_sent3_concat_s42",
        "config": "configs/eng/rm2/cwce_sent3_concat.yaml",
        "model": "CW-CE + sentiment 3D concat",
        "rm": "RM2",
    },
}


class ArtifactError(RuntimeError):
    """Raised when an artifact required by the paper tables is missing."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ArtifactError(
            f"Missing artifact: {path}\n"
            "Reproduce it with the matching src.eng.cli command before running "
            "the paper notebook."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_block(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    return {
        "n": data.get("n"),
        "macro_f1": data.get("macro_f1"),
        "subj_f1": data.get("subj_f1"),
        "accuracy": data.get("accuracy"),
        "ece": data.get("ece"),
        "brier": data.get("brier"),
        "threshold": data.get("threshold"),
        "confusion_matrix": data.get("confusion_matrix"),
        "official_scorer": data.get("official_scorer"),
        "bootstrap": data.get("bootstrap"),
    }


@dataclass(frozen=True)
class RunRecord:
    code: str
    model: str
    rm: str
    run_dir: Path
    dev: dict[str, Any]
    dev_test: dict[str, Any]
    dev_test_at_05: dict[str, Any]
    summary: dict[str, Any]
    thresholds: dict[str, Any]


def _load_run_from(
    code: str,
    spec: dict[str, str],
    required: bool = True,
) -> RunRecord | None:
    run_dir = RUNS / spec["run"]
    needed = [
        run_dir / "metrics_dev.json",
        run_dir / "metrics_dev_test.json",
        run_dir / "metrics_dev_test_at_0.5.json",
        run_dir / "summary.json",
        run_dir / "thresholds.json",
    ]
    if not all(path.exists() for path in needed):
        if required:
            missing = next(path for path in needed if not path.exists())
            raise ArtifactError(f"Missing artifact: {missing}")
        return None
    return RunRecord(
        code=code,
        model=spec["model"],
        rm=spec["rm"],
        run_dir=run_dir,
        dev=_metric_block(run_dir / "metrics_dev.json"),
        dev_test=_metric_block(run_dir / "metrics_dev_test.json"),
        dev_test_at_05=_metric_block(run_dir / "metrics_dev_test_at_0.5.json"),
        summary=_load_json(run_dir / "summary.json"),
        thresholds=_load_json(run_dir / "thresholds.json"),
    )


def load_run(code: str) -> RunRecord:
    if code not in RUN_SPECS:
        raise KeyError(f"Unknown run code: {code}")
    record = _load_run_from(code, RUN_SPECS[code], required=True)
    assert record is not None
    return record


def try_load_optional(code: str) -> RunRecord | None:
    spec = OPTIONAL_RUN_SPECS.get(code)
    if spec is None:
        raise KeyError(f"Unknown optional run code: {code}")
    return _load_run_from(code, spec, required=False)


def load_baseline() -> dict[str, dict[str, Any]]:
    return {
        split: _metric_block(BASELINE / f"metrics_{split}.json")
        for split in ("dev", "dev_test", "test")
    }


def load_final_bundle() -> dict[str, Any]:
    seed_summary = _load_json(FINAL / "seed_summary_final.json")
    seed_csv_path = OUTPUTS / "seed_results.csv"
    seed_results = (
        pd.read_csv(seed_csv_path) if seed_csv_path.exists() else pd.DataFrame()
    )
    return {
        "dev_test": _metric_block(FINAL_DEV_TEST / "metrics_dev_test.json"),
        "test": _metric_block(FINAL_TEST / "metrics_test.json"),
        "archive": _metric_block(ARCHIVE_TEST / "metrics_test.json"),
        "seed_summary": seed_summary,
        "seed_results": seed_results,
        "cv": _load_json(CV_DIR / "cv_results.json"),
        "bootstrap": _load_json(OUTPUTS / "metrics" / "bootstrap_test_vs_baseline.json"),
    }


def _row(
    code: str,
    model: str,
    dev: dict[str, Any] | None,
    dev_test: dict[str, Any] | None,
    test: dict[str, Any] | None,
    baseline_dev_test: float,
) -> dict[str, Any]:
    dt = dev_test.get("macro_f1") if dev_test else None
    return {
        "Kode": code,
        "Model": model,
        "Dev Macro-F1": dev.get("macro_f1") if dev else None,
        "Dev-Test Macro-F1": dt,
        "Test Macro-F1": test.get("macro_f1") if test else None,
        "Dev-Test SUBJ-F1": dev_test.get("subj_f1") if dev_test else None,
        "Test SUBJ-F1": test.get("subj_f1") if test else None,
        "Delta vs B0 (Dev-Test)": (dt - baseline_dev_test) if dt is not None else None,
    }


def build_rm1() -> pd.DataFrame:
    baseline = load_baseline()
    b0 = _row(
        "B0",
        "SBERT + Logistic Regression (official baseline)",
        baseline["dev"],
        baseline["dev_test"],
        baseline["test"],
        baseline["dev_test"]["macro_f1"],
    )
    b0["Delta vs B0 (Dev-Test)"] = None
    rows = [b0]
    for code in ("I1", "I2", "I3", "I4", "I5", "I6"):
        run = load_run(code)
        rows.append(
            _row(
                code,
                run.model,
                run.dev,
                run.dev_test,
                None,
                baseline["dev_test"]["macro_f1"],
            )
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def build_rm1_clean() -> pd.DataFrame | None:
    """RM1 with the sentiment branch removed.

    Includes every clean rerun that is available. Missing runs are listed by
    ``gap_report`` instead of hiding the runs that did finish.
    """
    optional_codes = ("I2*", "I3*", "I4*", "I5*", "I6*")
    runs = {code: try_load_optional(code) for code in optional_codes}
    if all(run is None for run in runs.values()):
        return None

    baseline = load_baseline()
    base_dt = baseline["dev_test"]["macro_f1"]
    b0 = _row(
        "B0",
        "SBERT + Logistic Regression (official baseline)",
        baseline["dev"],
        baseline["dev_test"],
        baseline["test"],
        base_dt,
    )
    b0["Delta vs B0 (Dev-Test)"] = None
    modernbert = load_run("C")
    rows = [
        b0,
        _row(
            "C",
            "ModernBERT-base (no sentiment)",
            modernbert.dev,
            modernbert.dev_test,
            None,
            base_dt,
        ),
    ]
    for code in optional_codes:
        run = runs[code]
        if run is None:
            continue
        rows.append(
            _row(code, run.model, run.dev, run.dev_test, None, base_dt)
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def build_rm3() -> pd.DataFrame:
    baseline = load_baseline()
    rows = []
    for code in ("A", "B", "C"):
        run = load_run(code)
        rows.append(
            _row(
                code,
                run.model,
                run.dev,
                run.dev_test,
                None,
                baseline["dev_test"]["macro_f1"],
            )
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def build_rm3_thresholds() -> pd.DataFrame:
    runs = {code: load_run(code) for code in ("A", "B", "C")}
    control = runs["B"]
    rows = []
    for code, label in (
        ("A", "CE"),
        ("B", "Class-weighted CE"),
        ("C", "Focal (gamma=2)"),
    ):
        run = runs[code]
        rows.append(
            {
                "Kode": code,
                "Loss": label,
                "Dev-Test @0.5": run.dev_test_at_05["macro_f1"],
                "Dev-Test @t*": run.dev_test["macro_f1"],
                "Delta vs CW-CE @0.5": (
                    run.dev_test_at_05["macro_f1"] - control.dev_test_at_05["macro_f1"]
                ),
                "Delta vs CW-CE @t*": (
                    run.dev_test["macro_f1"] - control.dev_test["macro_f1"]
                ),
            }
        )
    return pd.DataFrame(rows)


def build_rm2() -> pd.DataFrame:
    baseline = load_baseline()
    base_dt = baseline["dev_test"]["macro_f1"]
    rows = []
    for control_code, codes in (("C", ("C", "E", "F", "G2")), ("B", ("B", "J"))):
        control = load_run(control_code)
        control_score = control.dev_test["macro_f1"]
        for code in codes:
            run = load_run(code)
            row = _row(code, run.model, run.dev, run.dev_test, None, base_dt)
            row["Kontrol"] = control_code
            row["Delta vs Kontrol (Dev-Test)"] = (
                run.dev_test["macro_f1"] - control_score
            )
            rows.append(row)
    columns = [
        "Kontrol",
        "Kode",
        "Model",
        "Dev Macro-F1",
        "Dev-Test Macro-F1",
        "Test Macro-F1",
        "Dev-Test SUBJ-F1",
        "Test SUBJ-F1",
        "Delta vs Kontrol (Dev-Test)",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_rm2_full() -> pd.DataFrame | None:
    """RM2 with the missing CW-CE + concat control, when available."""
    run = try_load_optional("JCONCAT")
    if run is None:
        return None
    table = build_rm2()
    baseline = load_baseline()
    base_dt = baseline["dev_test"]["macro_f1"]
    control = load_run("B")
    row = _row(
        "J+",
        run.model,
        run.dev,
        run.dev_test,
        None,
        base_dt,
    )
    row["Kontrol"] = "B"
    row["Delta vs Kontrol (Dev-Test)"] = (
        run.dev_test["macro_f1"] - control.dev_test["macro_f1"]
    )
    extra = pd.DataFrame([row]).reindex(columns=table.columns)
    return pd.concat([table, extra], ignore_index=True)


def build_rm2_thresholds() -> pd.DataFrame:
    rows = []
    for control_code, codes in (("C", ("C", "E", "F", "G2")), ("B", ("B", "J"))):
        control = load_run(control_code)
        control_05 = control.dev_test_at_05["macro_f1"]
        for code in codes:
            run = load_run(code)
            rows.append(
                {
                    "Kontrol": control_code,
                    "Kode": code,
                    "Dev-Test @0.5": run.dev_test_at_05["macro_f1"],
                    "Dev-Test @t*": run.dev_test["macro_f1"],
                    "Delta @0.5 vs Kontrol": run.dev_test_at_05["macro_f1"] - control_05,
                    "Delta @t* vs Kontrol": run.dev_test["macro_f1"]
                    - control.dev_test["macro_f1"],
                }
            )
    return pd.DataFrame(rows)


def build_rm4_devtest() -> pd.DataFrame:
    baseline = load_baseline()
    b0 = _row(
        "B0",
        "SBERT + Logistic Regression (official baseline)",
        baseline["dev"],
        baseline["dev_test"],
        None,
        baseline["dev_test"]["macro_f1"],
    )
    b0["Delta vs B0 (Dev-Test)"] = 0.0
    rows = [b0]
    for code in ("I1", "I2", "I3", "I4", "I5", "I6", "C"):
        run = load_run(code)
        rows.append(
            _row(
                code,
                run.model,
                run.dev,
                run.dev_test,
                None,
                baseline["dev_test"]["macro_f1"],
            )
        )
    final = load_final_bundle()["dev_test"]
    rows.append(
        {
            "Kode": "FINAL",
            "Model": "5-seed ModernBERT ensemble (train+dev, 6 epochs)",
            "Dev Macro-F1": None,
            "Dev-Test Macro-F1": final["macro_f1"],
            "Test Macro-F1": None,
            "Dev-Test SUBJ-F1": final["subj_f1"],
            "Test SUBJ-F1": None,
            "Delta vs B0 (Dev-Test)": final["macro_f1"]
            - baseline["dev_test"]["macro_f1"],
        }
    )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def build_rm4_test() -> pd.DataFrame:
    baseline = load_baseline()
    bundle = load_final_bundle()
    b0_test = baseline["test"]
    rows = [
        {
            "Kode": "B0",
            "Sistem": "SBERT + Logistic Regression",
            "Test Macro-F1": b0_test["macro_f1"],
            "Test SUBJ-F1": b0_test["subj_f1"],
            "Test Accuracy": b0_test["accuracy"],
            "Delta vs B0 (Test)": 0.0,
        }
    ]
    seed_results = bundle["seed_results"]
    if not seed_results.empty:
        for _, seed_row in seed_results.iterrows():
            rows.append(
                {
                    "Kode": f"S{int(seed_row['Seed'])}",
                    "Sistem": f"Final seed {int(seed_row['Seed'])}",
                    "Test Macro-F1": float(seed_row["Test Macro-F1"]),
                    "Test SUBJ-F1": float(seed_row["Test SUBJ-F1"]),
                    "Test Accuracy": None,
                    "Delta vs B0 (Test)": float(seed_row["Test Macro-F1"])
                    - b0_test["macro_f1"],
                }
            )
        rows.append(
            {
                "Kode": "MEAN",
                "Sistem": "Mean of 5 final seeds",
                "Test Macro-F1": float(seed_results["Test Macro-F1"].mean()),
                "Test SUBJ-F1": float(seed_results["Test SUBJ-F1"].mean()),
                "Test Accuracy": None,
                "Delta vs B0 (Test)": float(seed_results["Test Macro-F1"].mean())
                - b0_test["macro_f1"],
            }
        )
    for code, label, metrics in (
        ("FINAL", "5-seed ensemble", bundle["test"]),
        ("ARCHIVE", "Archived 3-epoch ensemble", bundle["archive"]),
    ):
        rows.append(
            {
                "Kode": code,
                "Sistem": label,
                "Test Macro-F1": metrics["macro_f1"],
                "Test SUBJ-F1": metrics["subj_f1"],
                "Test Accuracy": metrics["accuracy"],
                "Delta vs B0 (Test)": metrics["macro_f1"] - b0_test["macro_f1"],
            }
        )
    return pd.DataFrame(rows)


def build_rm4_seed_stability() -> pd.DataFrame:
    seed_results = load_final_bundle()["seed_results"]
    if seed_results.empty:
        return pd.DataFrame()
    return seed_results.rename(
        columns={
            "Seed": "Seed",
            "Dev-Test Macro-F1": "Dev-Test Macro-F1",
            "Dev-Test SUBJ-F1": "Dev-Test SUBJ-F1",
            "Test Macro-F1": "Test Macro-F1",
            "Test SUBJ-F1": "Test SUBJ-F1",
        }
    )


def build_test_panel() -> pd.DataFrame:
    baseline = load_baseline()
    bundle = load_final_bundle()
    b0 = baseline["test"]
    final = bundle["test"]
    archive = bundle["archive"]
    boot = bundle["bootstrap"]
    rows = [
        {
            "Sistem": "B0 SBERT + LR",
            "Macro-F1": b0["macro_f1"],
            "SUBJ-F1": b0["subj_f1"],
            "Accuracy": b0["accuracy"],
            "ECE": b0.get("ece"),
            "Brier": b0.get("brier"),
        },
        {
            "Sistem": "Final 5-seed ensemble",
            "Macro-F1": final["macro_f1"],
            "SUBJ-F1": final["subj_f1"],
            "Accuracy": final["accuracy"],
            "ECE": final["ece"],
            "Brier": final["brier"],
        },
        {
            "Sistem": "Archived 3-epoch ensemble",
            "Macro-F1": archive["macro_f1"],
            "SUBJ-F1": archive["subj_f1"],
            "Accuracy": archive["accuracy"],
            "ECE": archive["ece"],
            "Brier": archive["brier"],
        },
    ]
    df = pd.DataFrame(rows)
    df.attrs["delta"] = boot["delta"]
    df.attrs["ci"] = (boot["ci_low"], boot["ci_high"])
    df.attrs["p_value"] = boot["p_value"]
    return df


def gap_report() -> pd.DataFrame:
    rows = []
    for code, spec in OPTIONAL_RUN_SPECS.items():
        run_dir = RUNS / spec["run"]
        ready = (run_dir / "metrics_dev_test.json").exists()
        command = (
            "python -m src.eng.cli train "
            f"--config {spec['config']} --name {spec['run']} "
            "--seed 42 --eval-dev-test"
        )
        rows.append(
            {
                "Kode": code,
                "Run": spec["run"],
                "RM": spec["rm"],
                "Status": "ready" if ready else "missing",
                "Config": spec["config"],
                "Command": command,
            }
        )
    return pd.DataFrame(rows)


def check_numbers() -> pd.DataFrame:
    """Assert the paper's key numbers against the frozen artifacts."""
    baseline = load_baseline()
    bundle = load_final_bundle()
    runs = {code: load_run(code) for code in RUN_SPECS}
    boot = bundle["bootstrap"]
    cv = bundle["cv"]
    seed_agg = bundle["seed_summary"]["aggregate"]

    checks: list[tuple[str, float, float, str, str]] = [
        (
            "Baseline dev-test Macro-F1",
            baseline["dev_test"]["macro_f1"],
            0.6329,
            "artifacts/eng/baseline/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Baseline test Macro-F1",
            baseline["test"]["macro_f1"],
            0.5370,
            "artifacts/eng/baseline/metrics_test.json",
            "macro_f1",
        ),
        (
            "ModernBERT dev-test Macro-F1",
            runs["I1"].dev_test["macro_f1"],
            0.7094,
            "artifacts/eng/runs/i1_modernbert_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "mDeBERTa dev-test Macro-F1",
            runs["I2"].dev_test["macro_f1"],
            0.7294,
            "artifacts/eng/runs/i2_mdeberta_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "CE dev-test Macro-F1",
            runs["A"].dev_test["macro_f1"],
            0.6852,
            "artifacts/eng/runs/a_ce_nosent_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "CW-CE dev-test Macro-F1",
            runs["B"].dev_test["macro_f1"],
            0.7078,
            "artifacts/eng/runs/b_weighted_ce_nosent_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Focal dev-test Macro-F1",
            runs["C"].dev_test["macro_f1"],
            0.7428,
            "artifacts/eng/runs/c_focal_nosent_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Sentiment 1D concat dev-test Macro-F1",
            runs["E"].dev_test["macro_f1"],
            0.7350,
            "artifacts/eng/runs/e_sent1_concat_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Sentiment 3D concat dev-test Macro-F1",
            runs["F"].dev_test["macro_f1"],
            0.6939,
            "artifacts/eng/runs/f_sent3_concat_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Sentiment 3D gated dev-test Macro-F1",
            runs["G2"].dev_test["macro_f1"],
            0.7083,
            "artifacts/eng/runs/g2_sent3_gated_bg2_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "CW-CE + sentiment gated dev-test Macro-F1",
            runs["J"].dev_test["macro_f1"],
            0.6941,
            "artifacts/eng/runs/j_weighted_ce_sent3_gated_s42/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Final ensemble dev-test Macro-F1",
            bundle["dev_test"]["macro_f1"],
            0.7454,
            "artifacts/eng/final/final_modernbert_best_dev_test/metrics_dev_test.json",
            "macro_f1",
        ),
        (
            "Final ensemble test Macro-F1",
            bundle["test"]["macro_f1"],
            0.7396,
            "artifacts/eng/final/final_modernbert_best_test/metrics_test.json",
            "macro_f1",
        ),
        (
            "Final test SUBJ-F1",
            bundle["test"]["subj_f1"],
            0.6458,
            "artifacts/eng/final/final_modernbert_best_test/metrics_test.json",
            "subj_f1",
        ),
        (
            "Final test accuracy",
            bundle["test"]["accuracy"],
            0.7733,
            "artifacts/eng/final/final_modernbert_best_test/metrics_test.json",
            "accuracy",
        ),
        (
            "Final test ECE",
            bundle["test"]["ece"],
            0.1055,
            "artifacts/eng/final/final_modernbert_best_test/metrics_test.json",
            "ece",
        ),
        (
            "Final test Brier",
            bundle["test"]["brier"],
            0.1780,
            "artifacts/eng/final/final_modernbert_best_test/metrics_test.json",
            "brier",
        ),
        (
            "Delta vs baseline (test)",
            boot["delta"],
            0.2025,
            "outputs_english/metrics/bootstrap_test_vs_baseline.json",
            "delta",
        ),
        (
            "Bootstrap CI low",
            boot["ci_low"],
            0.1332,
            "outputs_english/metrics/bootstrap_test_vs_baseline.json",
            "ci_low",
        ),
        (
            "Bootstrap CI high",
            boot["ci_high"],
            0.2699,
            "outputs_english/metrics/bootstrap_test_vs_baseline.json",
            "ci_high",
        ),
        (
            "Bootstrap p-value",
            boot["p_value"],
            0.0010,
            "outputs_english/metrics/bootstrap_test_vs_baseline.json",
            "p_value",
        ),
        (
            "CV median threshold",
            cv["tau_median"],
            0.59,
            "artifacts/eng/runs/cv_modernbert_best_s42/cv_results.json",
            "tau_median",
        ),
        (
            "OOF Macro-F1 at median threshold",
            cv["oof_metrics_at_median_tau"]["macro_f1"],
            0.7724,
            "artifacts/eng/runs/cv_modernbert_best_s42/cv_results.json",
            "oof_metrics_at_median_tau.macro_f1",
        ),
        (
            "Seed mean dev-test Macro-F1",
            seed_agg["dev_test_macro_f1"]["mean"],
            0.7178,
            "artifacts/eng/final/seed_summary_final.json",
            "aggregate.dev_test_macro_f1.mean",
        ),
        (
            "Seed std dev-test Macro-F1",
            seed_agg["dev_test_macro_f1"]["std"],
            0.0225,
            "artifacts/eng/final/seed_summary_final.json",
            "aggregate.dev_test_macro_f1.std",
        ),
        (
            "Archived 3-epoch test Macro-F1",
            bundle["archive"]["macro_f1"],
            0.7602,
            "artifacts/eng/final/archive_3epoch_test/metrics_test.json",
            "macro_f1",
        ),
        (
            "Ensemble gain vs best single (dev-test)",
            bundle["dev_test"]["macro_f1"] - runs["C"].dev_test["macro_f1"],
            0.0025,
            "artifacts/eng/final/final_modernbert_best_dev_test/metrics_dev_test.json",
            "macro_f1 - c_focal_nosent_s42.macro_f1",
        ),
        (
            "Ensemble gain vs seed mean (dev-test)",
            bundle["dev_test"]["macro_f1"]
            - seed_agg["dev_test_macro_f1"]["mean"],
            0.0276,
            "artifacts/eng/final/seed_summary_final.json",
            "aggregate.dev_test_macro_f1.mean",
        ),
        (
            "Archive advantage over final (test)",
            bundle["archive"]["macro_f1"] - bundle["test"]["macro_f1"],
            0.0206,
            "artifacts/eng/final/archive_3epoch_test/metrics_test.json",
            "macro_f1 - final.macro_f1",
        ),
    ]

    optional_checks = [
        ("I2*", "I2* clean dev-test Macro-F1", 0.7451, "rm1_i2_nosent_s42"),
        ("I3*", "I3* clean dev-test Macro-F1", 0.7364, "rm1_i3_nosent_s42"),
        ("I4*", "I4* clean dev-test Macro-F1", 0.6844, "rm1_i4_nosent_s42"),
        ("I5*", "I5* clean dev-test Macro-F1", 0.7197, "rm1_i5_nosent_s42"),
        ("I6*", "I6* clean dev-test Macro-F1", 0.6171, "rm1_i6_nosent_s42"),
        (
            "JCONCAT",
            "CW-CE + concat dev-test Macro-F1",
            0.6858,
            "rm2_cwce_sent3_concat_s42",
        ),
    ]
    for code, label, expected, run_name in optional_checks:
        optional = try_load_optional(code)
        if optional is not None:
            checks.append(
                (
                    label,
                    optional.dev_test["macro_f1"],
                    expected,
                    f"artifacts/eng/runs/{run_name}/metrics_dev_test.json",
                    "macro_f1",
                )
            )

    rows = []
    for name, actual, expected, path, field in checks:
        passed = round(float(actual), 4) == expected
        rows.append(
            {
                "Check": name,
                "Expected": expected,
                "Actual": round(float(actual), 4),
                "Passed": passed,
                "Artifact": path,
                "Field": field,
            }
        )
    return pd.DataFrame(rows)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean = {
            key: (None if isinstance(value, float) and math.isnan(value) else value)
            for key, value in row.items()
        }
        records.append(clean)
    return records


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return DASH
    try:
        if pd.isna(value):
            return DASH
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_markdown(df: pd.DataFrame, path: Path, title: str, notes: Iterable[str] = ()) -> None:
    columns = list(df.columns)
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(["---"] * len(columns)) + "|")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in columns) + " |")
    if notes:
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_claim_audit(path: Path) -> None:
    checks = check_numbers()
    lines = [
        "# Claim audit - English RM1-RM4",
        "",
        "Every number used by the paper tables is checked against a frozen artifact.",
        "",
        "| Claim | Expected | Actual | Status | Artifact | Field |",
        "|---|---:|---:|---|---|---|",
    ]
    for _, row in checks.iterrows():
        status = "verified" if row["Passed"] else "MISMATCH"
        lines.append(
            f"| {row['Check']} | {row['Expected']:.4f} | {row['Actual']:.4f} | "
            f"{status} | `{row['Artifact']}` | `{row['Field']}` |"
        )
    lines += [
        "",
        "## Protocol notes",
        "",
        "- Test is evaluated once for the frozen final system. RM1-RM3 rows without a",
        "  test value were never scored on test and are reported as '-'; they are not",
        "  hidden results.",
        "- The final seed runs report dev Macro-F1 = 1.0 because they are trained on",
        "  train+dev and evaluated on dev in-sample. That value is excluded from the",
        "  paper tables.",
        "- mDeBERTa-v3 (0.7294) outperforms ModernBERT (0.7094) on dev-test; the paper",
        "  must not claim ModernBERT is the best backbone.",
        "- I1-I6 were trained with the proposal config (focal + gated FinBERT sentiment).",
        "  RM1 is therefore a backbone comparison inside the full pipeline, not an",
        "  encoder-only ablation; only ModernBERT has a clean no-sentiment control (C).",
        "- The hybrid I2*-I6* reruns remove the sentiment branch. They use focal loss and",
        "  smaller batches with gradient checkpointing on the 6 GB GPU; see the YAML",
        "  configs under configs/eng/rm1/ for the exact per-backbone batch sizes.",
        "- Sentiment features did not improve Macro-F1 in any matched comparison.",
        "- The archived 3-epoch ensemble scores 0.7602 on test, above the final",
        "  6-epoch system (0.7396); the 6-epoch model remains final by protocol.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_figures(out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    rm1 = build_rm1_clean()
    if rm1 is None:
        rm1 = build_rm1()
    rm1 = rm1.dropna(subset=["Dev-Test Macro-F1"])
    rm1 = rm1.sort_values("Dev-Test Macro-F1")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = ["#94a3b8" if code == "B0" else "#2563eb" for code in rm1["Kode"]]
    ax.barh(rm1["Model"], rm1["Dev-Test Macro-F1"], color=colors)
    for i, value in enumerate(rm1["Dev-Test Macro-F1"]):
        ax.text(value + 0.003, i, f"{value:.4f}", va="center", fontsize=8)
    ax.axvline(0.6329, color="#dc2626", linestyle="--", linewidth=1.1, label="B0 = 0.6329")
    ax.set_xlim(0.55, 0.78)
    ax.set_xlabel("Dev-test Macro-F1")
    ax.set_title("RM1 - backbone screening vs official baseline")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = out_dir / "fig_rm1_backbones_en.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    rm3 = build_rm3()
    thresholds = build_rm3_thresholds()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(rm3))
    width = 0.36
    ax.bar([i - width / 2 for i in x], thresholds["Dev-Test @0.5"], width, label="@0.5", color="#93c5fd")
    ax.bar([i + width / 2 for i in x], thresholds["Dev-Test @t*"], width, label="@t*", color="#1d4ed8")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["CE", "CW-CE", "Focal"])
    ax.set_ylim(0.62, 0.78)
    ax.set_ylabel("Dev-test Macro-F1")
    ax.set_title("RM3 - focal vs class-weighted CE")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "fig_rm3_loss_en.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    rm2 = build_rm2()
    focal = rm2[rm2["Kontrol"] == "C"].dropna(subset=["Delta vs Kontrol (Dev-Test)"])
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in focal["Delta vs Kontrol (Dev-Test)"]]
    ax.barh(focal["Model"], focal["Delta vs Kontrol (Dev-Test)"], color=colors)
    ax.axvline(0.0, color="#111827", linewidth=1.0)
    minimum = float(focal["Delta vs Kontrol (Dev-Test)"].min())
    ax.set_xlim(minimum - 0.012, 0.006)
    for i, value in enumerate(focal["Delta vs Kontrol (Dev-Test)"]):
        offset = 0.001 if value >= 0 else -0.001
        ax.text(
            value + offset,
            i,
            f"{value:+.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    ax.set_xlabel("Delta Macro-F1 vs focal control (dev-test)")
    ax.set_title("RM2 - sentiment fusion does not help")
    fig.tight_layout()
    path = out_dir / "fig_rm2_sentiment_en.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    rm4 = build_rm4_test()
    keep = rm4[rm4["Kode"].isin(["B0", "MEAN", "FINAL", "ARCHIVE"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = ["#94a3b8", "#60a5fa", "#1d4ed8", "#f59e0b"]
    ax.bar(keep["Sistem"], keep["Test Macro-F1"], color=colors)
    for i, value in enumerate(keep["Test Macro-F1"]):
        ax.text(i, value + 0.008, f"{value:.4f}", ha="center", fontsize=8)
    ax.set_ylim(0.45, 0.82)
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("RM4 - final system, seed mean, and archive")
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    path = out_dir / "fig_rm4_test_en.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    reliability_path = ROOT / "reports" / "eng" / "reliability_test.json"
    if reliability_path.exists():
        reliability = json.loads(reliability_path.read_text(encoding="utf-8"))
        bins = [b for b in reliability.get("bins", []) if b.get("n")]
        if bins:
            fig, ax = plt.subplots(figsize=(5.4, 5.0))
            ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", linewidth=1.0)
            ax.plot(
                [b["mean_confidence"] for b in bins],
                [b["accuracy"] for b in bins],
                marker="o",
                color="#1d4ed8",
            )
            ax.set_xlabel("Mean confidence")
            ax.set_ylabel("Accuracy")
            ax.set_title(f"Reliability - test (ECE={reliability.get('ece', float('nan')):.4f})")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            fig.tight_layout()
            path = out_dir / "fig_reliability_test_en.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            paths.append(path)

    return paths


def export_all(out_dir: Path = DEFAULT_EXPORT) -> dict[str, Any]:
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    metrics_dir = out_dir / "metrics"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "rm1": build_rm1(),
        "rm1_clean": build_rm1_clean(),
        "rm2": build_rm2(),
        "rm2_full": build_rm2_full(),
        "rm3": build_rm3(),
        "rm3_thresholds": build_rm3_thresholds(),
        "rm2_thresholds": build_rm2_thresholds(),
        "rm4_devtest": build_rm4_devtest(),
        "rm4_test": build_rm4_test(),
        "rm4_seed_stability": build_rm4_seed_stability(),
        "test_panel": build_test_panel(),
        "gaps": gap_report(),
    }
    tables = {name: df for name, df in tables.items() if df is not None}

    for name, df in tables.items():
        df.to_csv(tables_dir / f"{name}.csv", index=False, encoding="utf-8")
        _write_markdown(df, tables_dir / f"{name}.md", name.replace("_", " ").upper())

    summary = {name: _records(df) for name, df in tables.items()}
    summary_json = json.dumps(summary, indent=2)
    (tables_dir / "rm_summary.json").write_text(summary_json, encoding="utf-8")
    (metrics_dir / "rm_summary.json").write_text(summary_json, encoding="utf-8")

    _export_claim_audit(out_dir / "claim_audit.md")
    figures = export_figures(figures_dir)
    return {
        "tables_dir": tables_dir,
        "figures": figures,
        "claim_audit": out_dir / "claim_audit.md",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify key numbers against artifacts and exit",
    )
    parser.add_argument(
        "--export",
        nargs="?",
        const=str(DEFAULT_EXPORT),
        default=None,
        help="write RM tables, figures, and claim audit",
    )
    args = parser.parse_args(argv)

    checks = check_numbers()
    failures = checks[~checks["Passed"]]
    print(checks.to_string(index=False))
    if not failures.empty:
        print(f"\n{len(failures)} check(s) failed.", file=sys.stderr)
        return 1
    print(f"\nAll {len(checks)} checks passed.")

    if args.export:
        result = export_all(Path(args.export))
        print(f"Tables : {result['tables_dir']}")
        print(f"Audit  : {result['claim_audit']}")
        for figure in result["figures"]:
            print(f"Figure : {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
