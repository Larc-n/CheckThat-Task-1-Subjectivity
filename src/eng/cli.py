"""Command line entry point for the English pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from .bootstrap import compare_prediction_files
from .calibrate import calibrate_threshold
from .config import config_hash, load_config, resolve_device, seed_everything
from .cv import run_cv
from .data import assert_no_id_overlap, load_splits, split_stats
from .evaluate import evaluate_predictions
from .metrics import compute_metrics
from .modeling import SubjectivityClassifier
from .preprocess import add_clean_text
from .report import collect_metrics, write_markdown_report
from .sentiment import (
    SentimentExtractor,
    apply_scaler,
    fit_scaler,
    load_or_extract,
    save_scaler,
    select_k,
)
from .train import predict_probs, train_model


def _load_tokenizer(cfg: dict[str, Any]) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["encoder"]["name"],
        trust_remote_code=bool(cfg["encoder"]["trust_remote_code"]),
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
    return tokenizer


def _prepare_splits(cfg: dict[str, Any], include_test: bool = False) -> dict[str, pd.DataFrame]:
    splits = load_splits(cfg, include_test=include_test)
    splits = {name: add_clean_text(frame) for name, frame in splits.items()}
    assert_no_id_overlap(splits)
    return splits


def _sentiment_for_splits(
    cfg: dict[str, Any],
    splits: dict[str, pd.DataFrame],
    device: str,
) -> tuple[dict[str, np.ndarray | None], dict[str, np.ndarray] | None]:
    k = int(cfg["sentiment"]["k"]) if cfg["sentiment"]["enabled"] else 0
    if k == 0:
        return {name: None for name in splits}, None
    extractor = SentimentExtractor(cfg["sentiment"]["model"], device)
    raw = {
        name: load_or_extract(
            frame,
            name,
            extractor,
            cfg["sentiment"]["cache_dir"],
            batch_size=int(cfg["sentiment"]["batch_size"]),
            max_len=int(cfg["sentiment"]["max_len"]),
        )
        for name, frame in splits.items()
    }
    mean, std = fit_scaler(raw["train"])
    scaled = {
        name: select_k(apply_scaler(features, mean, std), k)
        for name, features in raw.items()
    }
    return scaled, {"mean": mean, "std": std}


def _save_run_config(cfg: dict[str, Any], run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, default=str), encoding="utf-8"
    )
    (run_dir / "config_hash.txt").write_text(config_hash(cfg), encoding="utf-8")


def cmd_audit(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.override)
    splits = _prepare_splits(cfg, include_test=True)
    tokenizer = _load_tokenizer(cfg)
    max_len = int(cfg["data"]["max_len"])
    stats: dict[str, Any] = {}
    for name, frame in splits.items():
        entry = split_stats(frame)
        token_lengths = [
            len(tokenizer(text, add_special_tokens=True)["input_ids"])
            for text in frame["text_clean"].tolist()
        ]
        entry["token_p50"] = float(np.quantile(token_lengths, 0.50))
        entry["token_p95"] = float(np.quantile(token_lengths, 0.95))
        entry["token_p99"] = float(np.quantile(token_lengths, 0.99))
        entry["token_max"] = int(max(token_lengths))
        entry["truncation_rate"] = float(np.mean(np.asarray(token_lengths) > max_len))
        stats[name] = entry

    output_dir = Path("artifacts/eng/audit")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    lines = ["# English data audit", "", f"Tokenizer: `{cfg['encoder']['name']}`", ""]
    lines.append(
        "| Split | n | SUBJ | OBJ:SUBJ | words p95 | tokens p95 | tokens max | >256 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, entry in stats.items():
        subj = entry["label_counts"].get("SUBJ", 0)
        ratio = entry.get("obj_to_subj")
        lines.append(
            "| {name} | {n} | {subj} | {ratio} | {wp95} | {tp95} | {tmax} | {trunc:.1%} |".format(
                name=name,
                n=entry["n"],
                subj=subj,
                ratio="—" if ratio is None else f"{ratio:.2f}",
                wp95=entry["word_p95"],
                tp95=entry["token_p95"],
                tmax=entry["token_max"],
                trunc=entry["truncation_rate"],
            )
        )
    lines.append("")
    lines.append("Duplicate sentences inside each split are reported in `split_stats.json`.")
    report_path = Path("reports/eng/audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {output_dir / 'split_stats.json'} and {report_path}")


def cmd_features(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.override)
    device = resolve_device(cfg["run"]["device"])
    splits = _prepare_splits(cfg, include_test=True)
    scaled, scaler = _sentiment_for_splits(cfg, splits, device)
    if scaler is None:
        print("Sentiment disabled (k=0); nothing to cache.")
        return
    save_scaler(
        Path(cfg["sentiment"]["cache_dir"]) / "scaler.json",
        scaler["mean"],
        scaler["std"],
        {
            "model": cfg["sentiment"]["model"],
            "k": int(cfg["sentiment"]["k"]),
            "fit_split": "train",
        },
    )
    for name, features in scaled.items():
        print(f"{name}: features={None if features is None else features.shape}")
    print(f"Scaler: {Path(cfg['sentiment']['cache_dir']) / 'scaler.json'}")


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.override)
    cfg["run"]["seed"] = int(args.seed)
    device = resolve_device(cfg["run"]["device"])
    seed_everything(int(args.seed), bool(cfg["run"]["deterministic"]))
    splits = _prepare_splits(cfg, include_test=bool(args.eval_test))
    tokenizer = _load_tokenizer(cfg)
    sentiment, scaler = _sentiment_for_splits(cfg, splits, device)

    run_dir = Path(cfg["run"]["output_dir"]) / args.name
    _save_run_config(cfg, run_dir)
    if scaler is not None:
        save_scaler(
            run_dir / "sentiment_scaler.json",
            scaler["mean"],
            scaler["std"],
            {
                "model": cfg["sentiment"]["model"],
                "k": int(cfg["sentiment"]["k"]),
                "fit_split": "train",
            },
        )

    result = train_model(
        cfg=cfg,
        train_df=splits["train"],
        dev_df=splits["dev"],
        tokenizer=tokenizer,
        sentiment_train=sentiment["train"],
        sentiment_dev=sentiment["dev"],
        device=device,
        seed=int(args.seed),
        run_dir=run_dir,
    )
    model = result["model"]

    calibration = calibrate_threshold(
        result["dev_probs"], splits["dev"]["y"].to_numpy(), cfg
    )
    tau_dev = float(calibration["threshold"])
    (run_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "tau_dev": tau_dev,
                "tau_oof": None,
                "tau_0.5": 0.5,
                "grid": calibration["grid"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dev_metrics = evaluate_predictions(
        splits["dev"],
        result["dev_probs"],
        tau_dev,
        cfg,
        "dev",
        run_dir,
        cfg["data"]["dev"],
    )
    dev_metrics_05 = compute_metrics(
        splits["dev"]["y"].to_numpy(),
        (result["dev_probs"] >= 0.5).astype(int),
        probs=result["dev_probs"],
        ece_bins=int(cfg["eval"]["ece_bins"]),
    )
    (run_dir / "metrics_dev_at_0.5.json").write_text(
        json.dumps(dev_metrics_05, indent=2), encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "name": args.name,
        "config_hash": config_hash(cfg),
        "seed": int(args.seed),
        "best_epoch": result["best_epoch"],
        "train_seconds": result["train_seconds"],
        "parameters": result["parameters"],
        "class_weights": result["class_weights"],
        "checkpoint_average_used": result["checkpoint_average_used"],
        "dev": {
            "macro_f1_at_tau": dev_metrics["macro_f1"],
            "subj_f1_at_tau": dev_metrics["subj_f1"],
            "macro_f1_at_0.5": dev_metrics_05["macro_f1"],
            "subj_f1_at_0.5": dev_metrics_05["subj_f1"],
            "tau": tau_dev,
        },
    }

    dev_test_metrics = None
    if args.eval_dev_test or args.eval_test:
        dev_test_probs = predict_probs(
            model,
            splits["dev_test"],
            tokenizer,
            cfg,
            sentiment["dev_test"],
            device,
        )
        dev_test_metrics = evaluate_predictions(
            splits["dev_test"],
            dev_test_probs,
            tau_dev,
            cfg,
            "dev_test",
            run_dir,
            cfg["data"]["dev_test"],
        )
        np.save(run_dir / "dev_test_probs.npy", dev_test_probs)
        dev_test_metrics_05 = compute_metrics(
            splits["dev_test"]["y"].to_numpy(),
            (dev_test_probs >= 0.5).astype(int),
            probs=dev_test_probs,
            ece_bins=int(cfg["eval"]["ece_bins"]),
        )
        (run_dir / "metrics_dev_test_at_0.5.json").write_text(
            json.dumps(dev_test_metrics_05, indent=2), encoding="utf-8"
        )
        summary["dev_test"] = {
            "macro_f1_at_tau": dev_test_metrics["macro_f1"],
            "subj_f1_at_tau": dev_test_metrics["subj_f1"],
            "macro_f1_at_0.5": dev_test_metrics_05["macro_f1"],
            "subj_f1_at_0.5": dev_test_metrics_05["subj_f1"],
            "tau": tau_dev,
        }

    if args.eval_test:
        if not args.allow_test:
            raise SystemExit("Refusing to evaluate test without --allow-test")
        test_probs = predict_probs(
            model,
            splits["test"],
            tokenizer,
            cfg,
            sentiment["test"],
            device,
        )
        np.save(run_dir / "test_probs.npy", test_probs)
        test_metrics = evaluate_predictions(
            splits["test"],
            test_probs,
            tau_dev,
            cfg,
            "test",
            run_dir,
            cfg["data"]["test"],
        )
        summary["test"] = {
            "macro_f1_at_tau": test_metrics["macro_f1"],
            "subj_f1_at_tau": test_metrics["subj_f1"],
            "tau": tau_dev,
        }

    if args.save_model:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save(
            {
                "state_dict": state,
                "config": cfg,
                "encoder_name": cfg["encoder"]["name"],
            },
            run_dir / "model.pt",
        )

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    device = resolve_device(cfg["run"]["device"])
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to evaluate test without --allow-test")
    splits = _prepare_splits(cfg, include_test=args.split == "test")
    df = splits[args.split]
    tokenizer = _load_tokenizer(cfg)
    k = int(cfg["sentiment"]["k"]) if cfg["sentiment"]["enabled"] else 0
    if k > 0:
        scaler = json.loads(
            (run_dir / "sentiment_scaler.json").read_text(encoding="utf-8")
        )
        extractor = SentimentExtractor(cfg["sentiment"]["model"], device)
        raw = load_or_extract(
            df,
            args.split,
            extractor,
            cfg["sentiment"]["cache_dir"],
            batch_size=int(cfg["sentiment"]["batch_size"]),
            max_len=int(cfg["sentiment"]["max_len"]),
        )
        features = select_k(
            apply_scaler(raw, np.asarray(scaler["mean"]), np.asarray(scaler["std"])),
            k,
        )
    else:
        features = None

    model = SubjectivityClassifier(
        encoder_name=cfg["encoder"]["name"],
        sentiment_dim=0 if features is None else features.shape[1],
        fusion=cfg["sentiment"]["fusion"],
        proj_dim=int(cfg["sentiment"]["proj_dim"]),
        dropout=float(cfg["train"]["dropout"]),
        pooling=cfg["encoder"]["pooling"],
        trust_remote_code=bool(cfg["encoder"]["trust_remote_code"]),
        gate_bias_init=cfg["sentiment"].get("gate_bias_init"),
    )
    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    if args.threshold is not None:
        threshold = float(args.threshold)
    else:
        thresholds = json.loads(
            (run_dir / "thresholds.json").read_text(encoding="utf-8")
        )
        if "tau_final" in thresholds:
            threshold = float(thresholds["tau_final"])
        elif thresholds.get("tau_oof") is not None:
            threshold = float(thresholds["tau_oof"])
        else:
            threshold = float(thresholds["tau_dev"])

    probs = predict_probs(model, df, tokenizer, cfg, features, device)
    np.save(run_dir / f"{args.split}_probs.npy", probs)
    metrics = evaluate_predictions(
        df,
        probs,
        threshold,
        cfg,
        args.split,
        run_dir,
        cfg["data"][args.split],
    )
    print(json.dumps(metrics, indent=2))


def cmd_cv(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.override)
    cfg["run"]["seed"] = int(args.seed)
    device = resolve_device(cfg["run"]["device"])
    splits = _prepare_splits(cfg, include_test=False)
    combined = pd.concat([splits["train"], splits["dev"]], ignore_index=True)
    tokenizer = _load_tokenizer(cfg)
    k = int(cfg["sentiment"]["k"]) if cfg["sentiment"]["enabled"] else 0
    sentiment_raw = None
    if k > 0:
        extractor = SentimentExtractor(cfg["sentiment"]["model"], device)
        sentiment_raw = np.concatenate(
            [
                load_or_extract(
                    frame,
                    name,
                    extractor,
                    cfg["sentiment"]["cache_dir"],
                    batch_size=int(cfg["sentiment"]["batch_size"]),
                    max_len=int(cfg["sentiment"]["max_len"]),
                )
                for name, frame in (("train", splits["train"]), ("dev", splits["dev"]))
            ],
            axis=0,
        )
    run_dir = Path(cfg["run"]["output_dir"]) / args.name
    _save_run_config(cfg, run_dir)
    summary = run_cv(
        cfg=cfg,
        combined_df=combined,
        sentiment_raw=sentiment_raw,
        tokenizer=tokenizer,
        device=device,
        seed=int(args.seed),
        run_dir=run_dir,
    )
    print(json.dumps(summary, indent=2))


def cmd_final(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.override)
    cfg["run"]["seed"] = int(args.seed)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    device = resolve_device(cfg["run"]["device"])
    seed_everything(int(args.seed), bool(cfg["run"]["deterministic"]))
    splits = _prepare_splits(cfg, include_test=bool(args.eval_test))
    tokenizer = _load_tokenizer(cfg)
    sentiment, scaler = _sentiment_for_splits(cfg, splits, device)

    combined = pd.concat([splits["train"], splits["dev"]], ignore_index=True)
    if sentiment["train"] is not None:
        sentiment_combined = np.concatenate(
            [sentiment["train"], sentiment["dev"]], axis=0
        )
    else:
        sentiment_combined = None

    run_dir = Path(cfg["run"]["output_dir"]) / args.name
    _save_run_config(cfg, run_dir)
    if scaler is not None:
        save_scaler(
            run_dir / "sentiment_scaler.json",
            scaler["mean"],
            scaler["std"],
            {
                "model": cfg["sentiment"]["model"],
                "k": int(cfg["sentiment"]["k"]),
                "fit_split": "train",
            },
        )

    result = train_model(
        cfg=cfg,
        train_df=combined,
        dev_df=splits["dev"],
        tokenizer=tokenizer,
        sentiment_train=sentiment_combined,
        sentiment_dev=sentiment["dev"],
        device=device,
        seed=int(args.seed),
        run_dir=run_dir,
        fixed_epochs=True,
    )
    model = result["model"]

    if args.cv_run:
        cv_results = json.loads(
            (Path(args.cv_run) / "cv_results.json").read_text(encoding="utf-8")
        )
        threshold = float(cv_results["tau_median"])
        threshold_source = f"cv_median:{args.cv_run}"
    elif args.threshold is not None:
        threshold = float(args.threshold)
        threshold_source = "explicit"
    else:
        threshold = 0.5
        threshold_source = "default_0.5"

    (run_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "tau_final": threshold,
                "source": threshold_source,
                "tau_0.5": 0.5,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dev_metrics = evaluate_predictions(
        splits["dev"],
        result["dev_probs"],
        threshold,
        cfg,
        "dev",
        run_dir,
        cfg["data"]["dev"],
    )
    dev_test_probs = predict_probs(
        model, splits["dev_test"], tokenizer, cfg, sentiment["dev_test"], device
    )
    dev_test_metrics = evaluate_predictions(
        splits["dev_test"],
        dev_test_probs,
        threshold,
        cfg,
        "dev_test",
        run_dir,
        cfg["data"]["dev_test"],
    )
    np.save(run_dir / "dev_test_probs.npy", dev_test_probs)
    dev_test_metrics_05 = compute_metrics(
        splits["dev_test"]["y"].to_numpy(),
        (dev_test_probs >= 0.5).astype(int),
        probs=dev_test_probs,
        ece_bins=int(cfg["eval"]["ece_bins"]),
    )
    (run_dir / "metrics_dev_test_at_0.5.json").write_text(
        json.dumps(dev_test_metrics_05, indent=2), encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "name": args.name,
        "config_hash": config_hash(cfg),
        "seed": int(args.seed),
        "epochs": int(cfg["train"]["epochs"]),
        "fixed_epochs": True,
        "train_seconds": result["train_seconds"],
        "parameters": result["parameters"],
        "threshold": threshold,
        "threshold_source": threshold_source,
        "dev": {
            "macro_f1": dev_metrics["macro_f1"],
            "subj_f1": dev_metrics["subj_f1"],
        },
        "dev_test": {
            "macro_f1": dev_test_metrics["macro_f1"],
            "subj_f1": dev_test_metrics["subj_f1"],
            "macro_f1_at_0.5": dev_test_metrics_05["macro_f1"],
            "subj_f1_at_0.5": dev_test_metrics_05["subj_f1"],
        },
    }

    if args.eval_test:
        if not args.allow_test:
            raise SystemExit("Refusing to evaluate test without --allow-test")
        test_probs = predict_probs(
            model, splits["test"], tokenizer, cfg, sentiment["test"], device
        )
        np.save(run_dir / "test_probs.npy", test_probs)
        test_metrics = evaluate_predictions(
            splits["test"],
            test_probs,
            threshold,
            cfg,
            "test",
            run_dir,
            cfg["data"]["test"],
        )
        summary["test"] = {
            "macro_f1": test_metrics["macro_f1"],
            "subj_f1": test_metrics["subj_f1"],
            "threshold": threshold,
        }

    if args.save_model:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save(
            {
                "state_dict": state,
                "config": cfg,
                "encoder_name": cfg["encoder"]["name"],
            },
            run_dir / "model.pt",
        )

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def cmd_bootstrap(args: argparse.Namespace) -> None:
    result = compare_prediction_files(
        args.gold,
        args.pred_a,
        args.pred_b,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


def cmd_report(args: argparse.Namespace) -> None:
    rows = collect_metrics("artifacts/eng/runs")
    rows += collect_metrics("artifacts/eng/baseline")
    output = Path("reports/eng/results.md")
    write_markdown_report(rows, output)
    print(f"Wrote {output} ({len(rows)} rows)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="English subjectivity pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--config", default="configs/eng/base.yaml")
    audit.add_argument("--override", nargs="*", default=[])
    audit.set_defaults(func=cmd_audit)

    features = subparsers.add_parser("features")
    features.add_argument("--config", default="configs/eng/base.yaml")
    features.add_argument("--override", nargs="*", default=[])
    features.set_defaults(func=cmd_features)

    train = subparsers.add_parser("train")
    train.add_argument("--config", default="configs/eng/base.yaml")
    train.add_argument("--name", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--override", nargs="*", default=[])
    train.add_argument("--eval-dev-test", action="store_true")
    train.add_argument("--eval-test", action="store_true")
    train.add_argument("--allow-test", action="store_true")
    train.add_argument("--save-model", action="store_true")
    train.set_defaults(func=cmd_train)

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--run", required=True)
    eval_parser.add_argument("--split", required=True, choices=["dev", "dev_test", "test"])
    eval_parser.add_argument("--threshold", type=float, default=None)
    eval_parser.add_argument("--allow-test", action="store_true")
    eval_parser.set_defaults(func=cmd_eval)

    cv = subparsers.add_parser("cv")
    cv.add_argument("--config", default="configs/eng/base.yaml")
    cv.add_argument("--name", required=True)
    cv.add_argument("--seed", type=int, default=42)
    cv.add_argument("--override", nargs="*", default=[])
    cv.set_defaults(func=cmd_cv)

    final = subparsers.add_parser("final")
    final.add_argument("--config", default="configs/eng/base.yaml")
    final.add_argument("--name", required=True)
    final.add_argument("--seed", type=int, default=42)
    final.add_argument("--epochs", type=int, default=None)
    final.add_argument("--threshold", type=float, default=None)
    final.add_argument("--cv-run", default=None)
    final.add_argument("--override", nargs="*", default=[])
    final.add_argument("--eval-test", action="store_true")
    final.add_argument("--allow-test", action="store_true")
    final.add_argument("--save-model", action="store_true")
    final.set_defaults(func=cmd_final)

    bootstrap = subparsers.add_parser("bootstrap")
    bootstrap.add_argument("--gold", required=True)
    bootstrap.add_argument("--pred-a", required=True)
    bootstrap.add_argument("--pred-b", required=True)
    bootstrap.add_argument("--n-samples", type=int, default=1000)
    bootstrap.add_argument("--seed", type=int, default=42)
    bootstrap.set_defaults(func=cmd_bootstrap)

    report = subparsers.add_parser("report")
    report.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
