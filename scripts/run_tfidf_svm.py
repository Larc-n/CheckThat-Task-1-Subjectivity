"""Non-deep-learning comparator: TF-IDF + Linear SVM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eng.data import ID2LABEL, LABEL2ID  # noqa: E402
from src.eng.evaluate import run_official_scorer  # noqa: E402
from src.eng.metrics import bootstrap_ci, compute_metrics  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "eng" / "baseline_tfidf_svm"
SPLITS = {
    "dev": ROOT / "data" / "english" / "dev_en.tsv",
    "dev_test": ROOT / "data" / "english" / "dev_test_en.tsv",
    "test": ROOT / "data" / "english" / "test_en_labeled.tsv",
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(
        ROOT / "data" / "english" / "train_en.tsv", sep="\t", quoting=3
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=50_000,
    )
    train_matrix = vectorizer.fit_transform(train["sentence"].astype(str))
    classifier = LinearSVC(class_weight="balanced", C=1.0, max_iter=5000)
    classifier.fit(train_matrix, train["label"].map(LABEL2ID).to_numpy())

    for split, path in SPLITS.items():
        frame = pd.read_csv(path, sep="\t", quoting=3)
        matrix = vectorizer.transform(frame["sentence"].astype(str))
        predictions = classifier.predict(matrix)
        y_true = frame["label"].map(LABEL2ID).to_numpy()
        metrics = compute_metrics(y_true, predictions)
        metrics["bootstrap"] = bootstrap_ci(y_true, predictions, n_samples=1000, seed=42)
        metrics["split"] = split
        metrics["threshold"] = None
        metrics["model"] = "TF-IDF (1-2 gram) + LinearSVC"
        prediction_path = OUT_DIR / f"pred_{split}.tsv"
        pd.DataFrame(
            {
                "sentence_id": frame["sentence_id"].astype(str),
                "label": [ID2LABEL[int(value)] for value in predictions],
            }
        ).to_csv(prediction_path, sep="\t", index=False, quoting=3)
        metrics["prediction_path"] = str(prediction_path)
        metrics["official_scorer"] = run_official_scorer(path, prediction_path)
        (OUT_DIR / f"metrics_{split}.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(
            f"{split}: macro-F1={metrics['macro_f1']:.4f} "
            f"SUBJ-F1={metrics['subj_f1']:.4f} acc={metrics['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
