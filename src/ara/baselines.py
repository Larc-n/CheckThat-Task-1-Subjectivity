"""Stage 0 baselines: majority, SentenceBERT + LR, char TF-IDF + LR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import ID2LABEL, LABEL2ID, preprocess
from .metrics import compute_metrics, fold_metrics, threshold_predictions

SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def run_majority(rows: list[dict], folds: np.ndarray) -> np.ndarray:
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    probabilities = np.zeros(len(rows), dtype=float)
    for fold in sorted(set(folds.tolist())):
        train_mask = folds != fold
        valid_mask = folds == fold
        majority = int(np.bincount(labels[train_mask], minlength=2).argmax())
        probabilities[valid_mask] = float(majority)
    return probabilities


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


def run_sbert(
    rows: list[dict],
    folds: np.ndarray,
    cache_path: str | Path,
    model_name: str = SBERT_MODEL,
    batch_size: int = 32,
    device: str | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    from sentence_transformers import SentenceTransformer

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    texts = [preprocess(row["sentence"]) for row in rows]
    if cache_path.exists():
        embeddings = np.load(cache_path)
        if embeddings.shape[0] != len(texts):
            raise ValueError(f"embedding cache shape mismatch: {cache_path}")
    else:
        model = SentenceTransformer(model_name, device=device)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(cache_path, embeddings)

    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    probabilities = np.zeros(len(rows), dtype=float)
    for fold in sorted(set(folds.tolist())):
        train_mask = folds != fold
        valid_mask = folds == fold
        model = _fit_logistic(embeddings[train_mask], labels[train_mask], seed)
        probabilities[valid_mask] = model.predict_proba(embeddings[valid_mask])[:, 1]
    return probabilities, embeddings


def run_tfidf(
    rows: list[dict],
    folds: np.ndarray,
    seed: int = 42,
    max_features: int = 3000,
) -> np.ndarray:
    texts = [preprocess(row["sentence"]) for row in rows]
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    probabilities = np.zeros(len(rows), dtype=float)
    for fold in sorted(set(folds.tolist())):
        train_mask = folds != fold
        valid_mask = folds == fold
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 7),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x_train = vectorizer.fit_transform([texts[i] for i in np.where(train_mask)[0]])
        x_valid = vectorizer.transform([texts[i] for i in np.where(valid_mask)[0]])
        model = _fit_logistic(x_train, labels[train_mask], seed)
        probabilities[valid_mask] = model.predict_proba(x_valid)[:, 1]
    return probabilities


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
