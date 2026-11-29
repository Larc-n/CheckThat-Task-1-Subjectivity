"""Data loading and integrity checks for the English monolingual split."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LABEL2ID = {"OBJ": 0, "SUBJ": 1}
ID2LABEL = {0: "OBJ", 1: "SUBJ"}


def load_split(path: str | Path, require_label: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE)
    df.columns = [str(column).strip() for column in df.columns]
    required = {"sentence_id", "sentence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    df["sentence_id"] = df["sentence_id"].astype(str).str.strip()
    df["sentence"] = df["sentence"].fillna("").astype(str)

    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip()
        unknown = set(df["label"]) - set(LABEL2ID)
        if unknown:
            raise ValueError(f"{path} has unknown labels: {sorted(unknown)}")
        df["y"] = df["label"].map(LABEL2ID).astype(int)
    elif require_label:
        raise ValueError(f"{path} has no label column")

    return df.reset_index(drop=True)


def load_splits(cfg: dict[str, Any], include_test: bool = False) -> dict[str, pd.DataFrame]:
    data_cfg = cfg["data"]
    splits = {
        "train": load_split(data_cfg["train"]),
        "dev": load_split(data_cfg["dev"]),
        "dev_test": load_split(data_cfg["dev_test"]),
    }
    if include_test:
        splits["test"] = load_split(data_cfg["test"])
    return splits


def assert_no_id_overlap(splits: dict[str, pd.DataFrame]) -> None:
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = set(splits[left]["sentence_id"]) & set(splits[right]["sentence_id"])
            if overlap:
                raise AssertionError(
                    f"sentence_id overlap between {left} and {right}: {len(overlap)}"
                )


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2).astype(np.float64)
    weights = len(y) / (2.0 * np.maximum(counts, 1.0))
    return weights


def split_stats(df: pd.DataFrame) -> dict[str, Any]:
    counts = df["y"].value_counts().sort_index().to_dict() if "y" in df else {}
    word_counts = df["sentence"].astype(str).str.split().str.len()
    stats: dict[str, Any] = {
        "n": int(len(df)),
        "label_counts": {ID2LABEL[int(k)]: int(v) for k, v in counts.items()},
        "word_p50": float(word_counts.quantile(0.50)),
        "word_p90": float(word_counts.quantile(0.90)),
        "word_p95": float(word_counts.quantile(0.95)),
        "word_p99": float(word_counts.quantile(0.99)),
        "word_max": int(word_counts.max()),
    }
    if "y" in df:
        subj = int((df["y"] == 1).sum())
        obj = int((df["y"] == 0).sum())
        stats["subj_ratio"] = subj / len(df) if len(df) else 0.0
        stats["obj_to_subj"] = (obj / subj) if subj else None
    stats["duplicate_sentences"] = int(df["sentence"].str.strip().duplicated().sum())
    return stats
