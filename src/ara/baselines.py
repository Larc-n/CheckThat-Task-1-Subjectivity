"""Official SentenceBERT + LR baseline and grouped-OOF reference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import ID2LABEL, LABEL2ID, preprocess
from .metrics import compute_metrics, fold_metrics, threshold_predictions

SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EVAL_SPLITS = ("dev", "dev_test", "test")


def _fit_logistic(x_train, y_train, seed: int) -> LogisticRegression:
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        C=1.0,
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model


def encode_sbert(
    rows_by_split: dict[str, list[dict]],
    cache_path: str | Path,
    model_name: str = SBERT_MODEL,
    batch_size: int = 32,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Encode each labeled split once and cache the embeddings by split."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sentence_ids = {
        split: [row["sentence_id"] for row in rows]
        for split, rows in rows_by_split.items()
    }
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        embeddings = {}
        for split in rows_by_split:
            if split not in data:
                raise ValueError(f"embedding cache is missing split {split}: {cache_path}")
            if list(data[f"ids_{split}"]) != sentence_ids[split]:
                raise ValueError(f"embedding cache row mismatch for {split}: {cache_path}")
            embeddings[split] = data[split]
        return embeddings

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    embeddings = {}
    for split, rows in rows_by_split.items():
        texts = [preprocess(row["sentence"]) for row in rows]
        embeddings[split] = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
    np.savez_compressed(
        cache_path,
        **embeddings,
        **{f"ids_{split}": np.array(ids) for split, ids in sentence_ids.items()},
    )
    return embeddings


def run_sbert_oof(
    rows: list[dict],
    folds: np.ndarray,
    embeddings: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Grouped 5-fold OOF probabilities, kept as the CV reference."""
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    probabilities = np.zeros(len(rows), dtype=float)
    for fold in sorted(set(folds.tolist())):
        train_mask = folds != fold
        valid_mask = folds == fold
        model = _fit_logistic(embeddings[train_mask], labels[train_mask], seed)
        probabilities[valid_mask] = model.predict_proba(embeddings[valid_mask])[:, 1]
    return probabilities


def run_sbert_official(
    rows_by_split: dict[str, list[dict]],
    embeddings_by_split: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit on train only and predict the held-out evaluation splits."""
    train_labels = np.array(
        [LABEL2ID[row["label"]] for row in rows_by_split["train"]]
    )
    model = _fit_logistic(embeddings_by_split["train"], train_labels, seed)
    return {
        split: model.predict_proba(embeddings_by_split[split])[:, 1]
        for split in rows_by_split
        if split != "train"
    }


def evaluate_and_save(
    name: str,
    description: str,
    rows: list[dict],
    probabilities: np.ndarray,
    folds: np.ndarray,
    output_dir: str | Path,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    predictions = threshold_predictions(probabilities, 0.5)
    metrics = compute_metrics(labels, predictions)
    folds_report = fold_metrics(labels, predictions, folds)
    result = {
        "name": name,
        "description": description,
        "threshold": 0.5,
        "metrics": metrics,
        "folds": folds_report,
    }
    (output_dir / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / f"{name}.tsv").open("w", encoding="utf-8") as handle:
        handle.write("row_id\tsplit\tlabel\tprob_subj\tpred\n")
        for row, probability, prediction in zip(rows, probabilities, predictions):
            handle.write(
                f"{row['row_id']}\t{row['split']}\t{row['label']}\t"
                f"{probability:.6f}\t{ID2LABEL[int(prediction)]}\n"
            )
    return result
