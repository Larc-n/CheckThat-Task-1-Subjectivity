"""5-fold stratified cross-validation with inner early-stopping split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .calibrate import calibrate_threshold
from .metrics import compute_metrics, sweep_threshold
from .sentiment import apply_scaler, fit_scaler, select_k
from .train import predict_probs, train_model


def _aggregate(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def run_cv(
    cfg: dict[str, Any],
    combined_df: pd.DataFrame,
    sentiment_raw: np.ndarray | None,
    tokenizer: Any,
    device: str,
    seed: int,
    run_dir: str | Path,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    labels = combined_df["y"].to_numpy()
    n_splits = 5
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(combined_df), dtype=np.float32)
    fold_results: list[dict[str, Any]] = []
    k = int(cfg["sentiment"]["k"]) if cfg["sentiment"]["enabled"] else 0

    for fold, (train_indices, val_indices) in enumerate(
        splitter.split(combined_df, labels), start=1
    ):
        fold_train = combined_df.iloc[train_indices].reset_index(drop=True)
        fold_val = combined_df.iloc[val_indices].reset_index(drop=True)

        inner_train_indices, inner_val_indices = train_test_split(
            np.arange(len(fold_train)),
            test_size=0.1,
            stratify=fold_train["y"].to_numpy(),
            random_state=seed + fold,
        )
        inner_train = fold_train.iloc[inner_train_indices].reset_index(drop=True)
        inner_val = fold_train.iloc[inner_val_indices].reset_index(drop=True)

        if sentiment_raw is not None and k > 0:
            raw_train = sentiment_raw[train_indices]
            mean, std = fit_scaler(raw_train)
            sentiment_inner_train = select_k(
                apply_scaler(raw_train[inner_train_indices], mean, std), k
            )
            sentiment_inner_val = select_k(
                apply_scaler(raw_train[inner_val_indices], mean, std), k
            )
            sentiment_val = select_k(
                apply_scaler(sentiment_raw[val_indices], mean, std), k
            )
        else:
            sentiment_inner_train = None
            sentiment_inner_val = None
            sentiment_val = None

        result = train_model(
            cfg=cfg,
            train_df=inner_train,
            dev_df=inner_val,
            tokenizer=tokenizer,
            sentiment_train=sentiment_inner_train,
            sentiment_dev=sentiment_inner_val,
            device=device,
            seed=seed + fold,
            run_dir=run_dir / f"fold_{fold}",
        )
        val_probs = predict_probs(
            result["model"],
            fold_val,
            tokenizer,
            cfg,
            sentiment_val,
            device,
        )
        oof_probs[val_indices] = val_probs
        calibration = calibrate_threshold(val_probs, fold_val["y"].to_numpy(), cfg)
        tau = float(calibration["threshold"])
        metrics_tau = compute_metrics(
            fold_val["y"].to_numpy(),
            (val_probs >= tau).astype(int),
            probs=val_probs,
            ece_bins=int(cfg["eval"]["ece_bins"]),
        )
        metrics_05 = compute_metrics(
            fold_val["y"].to_numpy(),
            (val_probs >= 0.5).astype(int),
            probs=val_probs,
            ece_bins=int(cfg["eval"]["ece_bins"]),
        )
        fold_results.append(
            {
                "fold": fold,
                "n_train": int(len(inner_train)),
                "n_inner_val": int(len(inner_val)),
                "n_outer_val": int(len(fold_val)),
                "tau": tau,
                "best_epoch": result["best_epoch"],
                "train_seconds": result["train_seconds"],
                "metrics_at_tau": metrics_tau,
                "metrics_at_0.5": metrics_05,
            }
        )
        print(
            f"fold {fold}: tau={tau:.2f} macroF1={metrics_tau['macro_f1']:.4f} "
            f"subjF1={metrics_tau['subj_f1']:.4f} "
            f"(at 0.5: {metrics_05['macro_f1']:.4f})",
            flush=True,
        )

    taus = [row["tau"] for row in fold_results]
    median_tau = float(np.median(taus))
    global_calibration = sweep_threshold(
        oof_probs,
        labels,
        start=float(cfg["calibrate"]["grid_start"]),
        end=float(cfg["calibrate"]["grid_end"]),
        step=float(cfg["calibrate"]["grid_step"]),
    )

    summary = {
        "n_splits": n_splits,
        "seed": seed,
        "tau_folds": taus,
        "tau_median": median_tau,
        "tau_mean": float(np.mean(taus)),
        "tau_global_oof": float(global_calibration["threshold"]),
        "oof_metrics_at_median_tau": compute_metrics(
            labels,
            (oof_probs >= median_tau).astype(int),
            probs=oof_probs,
            ece_bins=int(cfg["eval"]["ece_bins"]),
        ),
        "oof_metrics_at_global_tau": compute_metrics(
            labels,
            (oof_probs >= global_calibration["threshold"]).astype(int),
            probs=oof_probs,
            ece_bins=int(cfg["eval"]["ece_bins"]),
        ),
        "fold_macro_f1_at_tau": _aggregate(
            [row["metrics_at_tau"]["macro_f1"] for row in fold_results]
        ),
        "fold_subj_f1_at_tau": _aggregate(
            [row["metrics_at_tau"]["subj_f1"] for row in fold_results]
        ),
        "fold_macro_f1_at_0.5": _aggregate(
            [row["metrics_at_0.5"]["macro_f1"] for row in fold_results]
        ),
        "folds": fold_results,
    }

    np.save(run_dir / "oof_probs.npy", oof_probs)
    np.save(run_dir / "oof_labels.npy", labels)
    (run_dir / "oof_ids.json").write_text(
        json.dumps(combined_df["sentence_id"].astype(str).tolist(), indent=2),
        encoding="utf-8",
    )
    (run_dir / "cv_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
