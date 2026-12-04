"""Command line entry point for the Arabic pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .baselines import (
    EVAL_SPLITS,
    encode_sbert,
    evaluate_and_save,
    run_sbert_official,
    run_sbert_oof,
)
from .data import (
    ID2LABEL,
    LABEL2ID,
    article_id,
    assign_folds,
    audit as audit_splits,
    fold_summary,
    load_splits,
    load_tsv,
    read_fold_csv,
    write_fold_csv,
)
from .ensemble import (
    choose_weights,
    disagreement,
    evaluate_predictions,
    load_oof,
    load_split_predictions,
    nested_weight_predictions,
    prior_variant,
    weighted_probability,
)
from .metrics import bootstrap_ci, compute_metrics, threshold_predictions
from .report import build_report
from .train import run_cv

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "arabic"
FOLDS = DATA_DIR / "folds.csv"
ARTIFACTS = ROOT / "artifacts" / "ara"


def _split_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def cmd_audit(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path = Path(args.folds)

    report = audit_splits(data_dir)
    (output_dir / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["checks"], indent=2, ensure_ascii=False))
    print("article overlap:", json.dumps(report["article_overlap"], indent=2, ensure_ascii=False))

    if folds_path.exists() and not args.force:
        rows, folds = read_fold_csv(folds_path, data_dir)
        source = "frozen"
    else:
        splits = load_splits(data_dir)
        rows = splits["train"] + splits["dev"]
        folds = assign_folds(rows, n_splits=5, seed=42)
        folds_path.parent.mkdir(parents=True, exist_ok=True)
        write_fold_csv(rows, folds, folds_path)
        source = "regenerated"

    groups: dict[str, set[int]] = {}
    for row, fold in zip(rows, folds):
        groups.setdefault(article_id(row["sentence_id"]), set()).add(int(fold))
    leaking = sorted(group for group, values in groups.items() if len(values) > 1)

    summary = fold_summary(rows, folds)
    (output_dir / "folds.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"folds: {source} ({folds_path}), {len(rows)} rows, {len(groups)} articles")
    print("fold summary:", json.dumps(summary, indent=2))

    checks = report["checks"]
    failed = not checks["ok"]
    failed = failed or bool(leaking)
    failed = failed or any(
        item["rows"] == 0 or item["OBJ"] == 0 or item["SUBJ"] == 0 for item in summary
    )
    if failed:
        if leaking:
            print(f"article groups span multiple folds: {leaking[:5]}", file=sys.stderr)
        print("audit failed", file=sys.stderr)
        return 1
    print(f"wrote {output_dir / 'audit.json'} and {output_dir / 'folds.json'}")
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    rows, folds = read_fold_csv(args.folds, args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.data_dir)
    labeled = {split: splits[split] for split in ("train", *EVAL_SPLITS)}

    embeddings = encode_sbert(
        labeled,
        cache_path=Path(args.cache_file),
        device=args.device,
    )
    oof_embeddings = np.vstack(
        [embeddings[row["split"]][row["position"]] for row in rows]
    )
    probability = run_sbert_oof(rows, folds, oof_embeddings)
    result = evaluate_and_save(
        "a1_sbert",
        "Baseline SBERT + logistic regression (grouped OOF)",
        rows,
        probability,
        folds,
        output_dir,
    )
    _save_npz(output_dir / "a1_sbert.npz", rows, probability, folds)

    probabilities = run_sbert_official(labeled, embeddings)
    split_metrics = {}
    for split in EVAL_SPLITS:
        rows_split = labeled[split]
        labels = np.array(
            [LABEL2ID[row["label"]] for row in rows_split]
        )
        split_metrics[split] = compute_metrics(
            labels, threshold_predictions(probabilities[split], 0.5)
        )
        np.savez_compressed(
            output_dir / f"a1_sbert_{split}.npz",
            row_ids=np.array([row["row_id"] for row in rows_split]),
            sentence_ids=np.array([row["sentence_id"] for row in rows_split]),
            y=labels,
            prob=probabilities[split],
        )

    summary = {
        "a1_sbert": {
            **result,
            "description": "Baseline SBERT + Logistic Regression",
            "splits": split_metrics,
        }
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"a1_sbert grouped OOF: macro-F1={result['metrics']['macro_f1']:.4f} "
        f"f1_subj={result['metrics']['f1_subj']:.4f} "
        f"fold mean={result['folds']['macro_f1_mean']:.4f} "
        f"sd={result['folds']['macro_f1_sd']:.4f}"
    )
    for split, metrics in split_metrics.items():
        print(
            f"a1_sbert {split}: macro-F1={metrics['macro_f1']:.4f} "
            f"f1_subj={metrics['f1_subj']:.4f} n={metrics['n']}"
        )
    return 0


def _save_npz(path: Path, rows, probabilities, folds) -> None:
    labels = np.array([1 if row["label"] == "SUBJ" else 0 for row in rows])
    np.savez_compressed(
        path,
        row_ids=np.array([row["row_id"] for row in rows]),
        y=labels,
        prob=probabilities,
        folds=folds,
    )


def cmd_train(args: argparse.Namespace) -> int:
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": args.device,
    }
    if args.no_class_weights:
        overrides["class_weights"] = False
    folds_to_run = None
    if args.folds_to_run:
        folds_to_run = [int(item) for item in args.folds_to_run.split(",") if item.strip()]

    summary = run_cv(
        config_path=args.config,
        experiment=args.name,
        folds_path=args.folds,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        folds_to_run=folds_to_run,
        force=args.force,
        overrides=overrides,
        require_all=folds_to_run is None,
        predict_splits=_split_list(args.predict_splits),
    )
    print(json.dumps(summary["metrics_t05"], indent=2))
    return 0


def _score_split(y_true: np.ndarray, probability: np.ndarray, threshold: float, name: str) -> dict:
    return {
        "split": name,
        "n": int(len(y_true)),
        "t05": compute_metrics(y_true, threshold_predictions(probability, 0.5)),
        "calibrated": compute_metrics(y_true, threshold_predictions(probability, threshold)),
        "threshold": float(threshold),
        "ci": bootstrap_ci(y_true, threshold_predictions(probability, threshold)),
    }


def _write_predictions(path: Path, sentence_ids, probability: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sentence_id, value in zip(sentence_ids, probability):
            label = ID2LABEL[int(value >= threshold)]
            handle.write(f"{sentence_id}\t{label}\n")


def cmd_final(args: argparse.Namespace) -> int:
    run_names = _split_list(args.runs) or []
    if not run_names:
        raise SystemExit("--runs is empty")
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ensemble_dir = output_dir / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    oof = {}
    for name in run_names:
        oof[name] = load_oof(output_dir / "runs" / name)
        print(f"{name}: OOF rows {len(oof[name]['y'])}")
    selection = choose_weights(oof)
    names = selection["names"]
    weights = selection["weights"]
    threshold = float(np.median([row["threshold"] for row in selection["thresholds"]]))
    equal = selection["equal_weights"]

    oof_probability = weighted_probability(
        selection["oof_matrix"], tuple(weights[name] for name in names)
    )
    y_oof = oof[names[0]]["y"]
    folds = oof[names[0]]["folds"]
    oof_report = evaluate_predictions(y_oof, oof_probability, folds, threshold)
    nested_weights = nested_weight_predictions(oof)
    source_prior = float(np.mean(y_oof))

    report = {
        "runs": names,
        "weights": weights,
        "equal_weights_reference": {
            "weights": equal["weights"],
            "nested_macro_f1": equal["nested_macro_f1"],
        },
        "oof_selection": {
            "nested_macro_f1": selection["nested_macro_f1"],
            "thresholds": selection["thresholds"],
            "frozen_threshold": threshold,
            "nested_weights_macro_f1": nested_weights["macro_f1"],
            "nested_weights_folds": nested_weights["chosen"],
        },
        "oof_metrics": oof_report,
        "model_oof_t05": {
            name: compute_metrics(
                oof[name]["y"], threshold_predictions(oof[name]["prob"], 0.5)
            )
            for name in names
        },
        "disagreement_oof": disagreement([oof[name]["prob"] for name in names]),
        "target_prior": source_prior,
    }

    splits = {}
    for split in ("dev_test", "test"):
        predictions = [
            load_split_predictions(output_dir / "runs" / name, split) for name in names
        ]
        sentence_ids = predictions[0]["sentence_ids"]
        for prediction in predictions[1:]:
            if not np.array_equal(prediction["sentence_ids"], sentence_ids):
                raise ValueError(f"{split}: run predictions are not row-aligned")
        matrix = np.vstack([prediction["prob"] for prediction in predictions])
        probability = weighted_probability(matrix, tuple(weights[name] for name in names))
        splits[split] = {"sentence_ids": sentence_ids, "probability": probability}
        np.savez_compressed(
            ensemble_dir / f"pred_{split}_probs.npz",
            sentence_ids=sentence_ids,
            prob=probability,
        )

    dev_rows = load_tsv(Path(args.data_dir) / "dev_test_ar.tsv", "dev_test")
    dev_ids = np.array([row["sentence_id"] for row in dev_rows])
    if not np.array_equal(dev_ids, splits["dev_test"]["sentence_ids"]):
        raise ValueError("dev_test predictions are not row-aligned with dev_test_ar.tsv")
    _write_predictions(
        ensemble_dir / "pred_dev_test.tsv",
        splits["dev_test"]["sentence_ids"],
        splits["dev_test"]["probability"],
        threshold,
    )
    if args.score_dev_test:
        dev_y = np.array([LABEL2ID[row["label"]] for row in dev_rows])
        report["dev_test"] = _score_split(
            dev_y, splits["dev_test"]["probability"], threshold, "dev_test"
        )

    test_rows = load_tsv(Path(args.data_dir) / "test_ar_labeled.tsv", "test")
    test_ids = np.array([row["sentence_id"] for row in test_rows])
    if not np.array_equal(test_ids, splits["test"]["sentence_ids"]):
        raise ValueError("test predictions are not row-aligned with test_ar_labeled.tsv")
    _write_predictions(
        ensemble_dir / "task1_mono_arabic.tsv",
        splits["test"]["sentence_ids"],
        splits["test"]["probability"],
        threshold,
    )
    _write_predictions(
        output_dir / "pred_test.tsv",
        splits["test"]["sentence_ids"],
        splits["test"]["probability"],
        threshold,
    )

    prior = prior_variant(
        y_oof,
        oof_probability,
        splits["test"]["probability"],
        source_prior=source_prior,
    )
    report["prior_variant"] = {
        "target_prior": prior["target_prior"],
        "threshold": prior["threshold"],
        "metrics": prior["metrics"],
    }

    if args.score_test:
        test_y = np.array([LABEL2ID[row["label"]] for row in test_rows])
        report["test"] = _score_split(
            test_y, splits["test"]["probability"], threshold, "test"
        )
        _write_predictions(
            ensemble_dir / "pred_test_calibrated.tsv",
            splits["test"]["sentence_ids"],
            splits["test"]["probability"],
            threshold,
        )

    (ensemble_dir / "ensemble.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Ensemble and calibration",
        "",
        f"Runs: {', '.join(names)}",
        f"Frozen weights: {weights}",
        f"Frozen threshold (median of nested folds): {threshold:.2f}",
        f"Equal-weight reference nested macro-F1: {equal['nested_macro_f1']:.4f}",
        "",
        "| System | t=0.5 macro-F1 | Nested macro-F1 | Calibrated macro-F1 | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        model = report["model_oof_t05"][name]
        lines.append(f"| {name} | {model['macro_f1']:.4f} | - | - | - |")
    lines.append(
        f"| ensemble (equal) | - | {equal['nested_macro_f1']:.4f} | - | - |"
    )
    lines.append(
        f"| ensemble (nested weights) | - | {nested_weights['macro_f1']:.4f} | - | - |"
    )
    lines.append(
        f"| ensemble (selected) | {oof_report['t05']['macro_f1']:.4f} | "
        f"{oof_report['nested']['macro_f1']:.4f} | {oof_report['calibrated']['macro_f1']:.4f} | "
        f"[{oof_report['ci']['low']:.4f}, {oof_report['ci']['high']:.4f}] |"
    )
    lines += ["", "The test labels are read only when `--score-test` is passed."]
    if args.score_dev_test:
        lines.insert(
            -2,
            f"Dev-test calibrated macro-F1: {report['dev_test']['calibrated']['macro_f1']:.4f}",
        )
    lines.insert(-2, f"Test prediction file: `{ensemble_dir / 'task1_mono_arabic.tsv'}`")
    (report_dir / "ensemble.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"weights: {weights}")
    print(f"threshold: {threshold:.2f}")
    print(
        f"ensemble OOF: t=0.5 {oof_report['t05']['macro_f1']:.4f}, "
        f"calibrated {oof_report['calibrated']['macro_f1']:.4f}"
    )
    print(f"ensemble OOF nested weights: {nested_weights['macro_f1']:.4f}")
    if args.score_dev_test:
        print(
            f"dev-test: t=0.5 {report['dev_test']['t05']['macro_f1']:.4f}, "
            f"calibrated {report['dev_test']['calibrated']['macro_f1']:.4f}"
        )
    if args.score_test:
        print(
            f"test: t=0.5 {report['test']['t05']['macro_f1']:.4f}, "
            f"calibrated {report['test']['calibrated']['macro_f1']:.4f}"
        )
    print(f"wrote {ensemble_dir / 'ensemble.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    details = build_report(args.output_dir, args.report_dir, reference=args.reference)
    for row in details["rows"]:
        print(
            f"{row['experiment']}: t=0.5 {row['macro_f1_t05']:.4f}, "
            f"nested {row['macro_f1_nested']:.4f}, "
            f"fold {row['fold_mean']:.4f} ± {row['fold_sd']:.4f}"
        )
    print(f"wrote {Path(args.report_dir) / 'cv_results.csv'}")
    print(f"wrote {Path(args.report_dir) / 'ablation.md'}")
    return 0


def cmd_error_analysis(args: argparse.Namespace) -> int:
    import csv as csv_module

    threshold = args.threshold
    if threshold is None:
        ensemble_path = Path(args.pred).parent / "ensemble.json"
        if ensemble_path.exists():
            threshold = float(
                json.loads(ensemble_path.read_text(encoding="utf-8"))["oof_metrics"]["threshold"]
            )
        else:
            threshold = 0.5

    gold = load_tsv(args.gold)
    if Path(args.pred).suffix == ".npz":
        data = np.load(args.pred)
        pred = [
            {
                "sentence_id": str(sentence_id),
                "prob_subj": float(probability),
                "pred": ID2LABEL[int(probability >= threshold)],
            }
            for sentence_id, probability in zip(data["sentence_ids"], data["prob"])
        ]
    else:
        with Path(args.pred).open(newline="", encoding="utf-8") as handle:
            pred = list(csv_module.DictReader(handle, delimiter="\t"))
    if len(gold) != len(pred):
        raise SystemExit(f"row mismatch: {len(gold)} gold vs {len(pred)} predictions")

    errors = []
    for row, prediction in zip(gold, pred):
        if row["sentence_id"] != prediction["sentence_id"]:
            raise SystemExit(
                f"row mismatch at {row['sentence_id']} vs {prediction['sentence_id']}"
            )
        if prediction["pred"] != row["label"]:
            probability = float(prediction["prob_subj"])
            errors.append(
                {
                    "sentence_id": row["sentence_id"],
                    "gold": row["label"],
                    "pred": prediction["pred"],
                    "prob_subj": probability,
                    "confidence": abs(probability - 0.5),
                    "sentence": row["sentence"],
                    "category": "",
                }
            )
    errors.sort(key=lambda row: row["confidence"], reverse=True)
    selected = errors[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv_module.DictWriter(
            handle,
            fieldnames=list(selected[0].keys()),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(selected)

    lines = [
        "# Error analysis",
        "",
        f"Source: `{args.pred}`",
        f"Rows: {len(gold)}; errors: {len(errors)}; listed: {len(selected)}",
        "",
        "Tag each row in the TSV: quoted opinion, reported speech, rhetorical question,",
        "negation, emotive adjective, sarcasm, dialect, annotation ambiguity, truncation.",
        "",
        "| sentence_id | gold | pred | p(SUBJ) | sentence |",
        "|---|---|---|---:|---|",
    ]
    for row in selected:
        sentence = row["sentence"].replace("|", "\\|")
        lines.append(
            f"| {row['sentence_id']} | {row['gold']} | {row['pred']} | "
            f"{row['prob_subj']:.3f} | {sentence} |"
        )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(errors)} errors; wrote {out.with_suffix('.md')} and {out.with_suffix('.tsv')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="verify splits and the frozen grouped folds")
    audit.add_argument("--data-dir", default=str(DATA_DIR))
    audit.add_argument("--folds", default=str(FOLDS))
    audit.add_argument("--output-dir", default=str(ARTIFACTS / "audit"))
    audit.add_argument("--force", action="store_true", help="regenerate folds even if they exist")
    audit.set_defaults(func=cmd_audit)

    baselines = sub.add_parser(
        "baselines",
        help="run the official SBERT + LR baseline and grouped-OOF reference",
    )
    baselines.add_argument("--data-dir", default=str(DATA_DIR))
    baselines.add_argument("--folds", default=str(FOLDS))
    baselines.add_argument("--output-dir", default=str(ARTIFACTS / "baselines"))
    baselines.add_argument("--cache-file", default=str(ARTIFACTS / "cache" / "sbert_embeddings.npz"))
    baselines.add_argument("--device", default=None)
    baselines.set_defaults(func=cmd_baselines)

    train = sub.add_parser("train", help="fine-tune one backbone on the grouped folds")
    train.add_argument("--config", required=True)
    train.add_argument("--name", "--exp", dest="name", required=True)
    train.add_argument("--data-dir", default=str(DATA_DIR))
    train.add_argument("--folds", default=str(FOLDS))
    train.add_argument("--output-dir", default=str(ARTIFACTS))
    train.add_argument("--folds-to-run", default=None, help="comma-separated fold ids")
    train.add_argument("--predict-splits", default=None, help="comma-separated split ids")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--device", default=None)
    train.add_argument("--no-class-weights", action="store_true")
    train.add_argument("--force", action="store_true")
    train.set_defaults(func=cmd_train)

    final = sub.add_parser("final", help="freeze the ensemble and score the held-out splits")
    final.add_argument("--runs", required=True, help="comma-separated run names")
    final.add_argument("--output-dir", default=str(ARTIFACTS))
    final.add_argument("--report-dir", default=str(ARTIFACTS / "reports"))
    final.add_argument("--data-dir", default=str(DATA_DIR))
    final.add_argument("--score-dev-test", action="store_true")
    final.add_argument("--score-test", action="store_true")
    final.set_defaults(func=cmd_final)

    report = sub.add_parser("report", help="build the CV and ablation tables from OOF predictions")
    report.add_argument("--output-dir", default=str(ARTIFACTS))
    report.add_argument("--report-dir", default=str(ARTIFACTS / "reports"))
    report.add_argument("--reference", default="a1_sbert")
    report.set_defaults(func=cmd_report)

    errors = sub.add_parser("error-analysis", help="list the most confident dev-test errors")
    errors.add_argument("--pred", default=str(ARTIFACTS / "ensemble" / "pred_dev_test_probs.npz"))
    errors.add_argument("--gold", default=str(DATA_DIR / "dev_test_ar.tsv"))
    errors.add_argument("--out", default=str(ARTIFACTS / "reports" / "error_analysis"))
    errors.add_argument("--limit", type=int, default=100)
    errors.add_argument("--threshold", type=float, default=None)
    errors.set_defaults(func=cmd_error_analysis)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
