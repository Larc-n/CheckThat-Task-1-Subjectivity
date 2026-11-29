"""Frozen sentiment feature extraction with deterministic caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _slug(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_")


class SentimentExtractor:
    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_name)
            .to(self.device)
            .eval()
        )
        labels = {
            int(index): str(label).lower()
            for index, label in self.model.config.id2label.items()
        }
        self.positive = self._find(labels, "positive")
        self.negative = self._find(labels, "negative")
        self.neutral = self._find(labels, "neutral")

    @staticmethod
    def _find(labels: dict[int, str], prefix: str) -> int:
        for index, label in labels.items():
            if label.startswith(prefix):
                return index
        raise ValueError(f"Sentiment model has no '{prefix}' label: {labels}")

    @torch.no_grad()
    def predict(
        self,
        texts: list[str],
        batch_size: int = 64,
        max_len: int = 256,
    ) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            features = np.stack(
                [
                    probs[:, self.positive] - probs[:, self.negative],
                    probs[:, self.neutral],
                    probs.max(axis=1),
                ],
                axis=1,
            )
            chunks.append(features)
        if not chunks:
            return np.zeros((0, 3), dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32)


def _cache_path(cache_dir: Path, model_name: str, split: str, texts: list[str]) -> Path:
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    return Path(cache_dir) / f"sentiment__{_slug(model_name)}__{split}__{digest}.npz"


def load_or_extract(
    df: pd.DataFrame,
    split: str,
    extractor: SentimentExtractor,
    cache_dir: str | Path,
    batch_size: int = 64,
    max_len: int = 256,
    text_column: str = "text_clean",
) -> np.ndarray:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = df[text_column].astype(str).tolist()
    path = _cache_path(cache_dir, extractor.model_name, split, texts)
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        cached_ids = [str(value) for value in cached["sentence_id"]]
        if cached_ids == df["sentence_id"].astype(str).tolist():
            return cached["features"]
    features = extractor.predict(texts, batch_size=batch_size, max_len=max_len)
    np.savez_compressed(
        path,
        sentence_id=np.asarray(df["sentence_id"].astype(str).tolist(), dtype=np.str_),
        features=features,
    )
    return features


def fit_scaler(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)


def save_scaler(path: str | Path, mean: np.ndarray, std: np.ndarray, meta: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        **meta,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_k(features: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return np.zeros((len(features), 0), dtype=np.float32)
    if k == 1:
        return features[:, :1]
    if k == 3:
        return features[:, :3]
    raise ValueError(f"Unsupported sentiment k: {k}")
