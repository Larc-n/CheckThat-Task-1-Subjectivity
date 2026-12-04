"""Frozen Arabic sentiment features for the E3 feature ablation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import preprocess

DEFAULT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment"


def _slug(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_")


class SentimentExtractor:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cuda") -> None:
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
        raise ValueError(f"sentiment model has no '{prefix}' label: {labels}")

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
            chunks.append(
                np.stack(
                    [
                        probs[:, self.positive] - probs[:, self.negative],
                        probs[:, self.neutral],
                        probs.max(axis=1),
                    ],
                    axis=1,
                )
            )
        if not chunks:
            return np.zeros((0, 3), dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32)


def _cache_path(cache_dir: Path, model_name: str, split: str, texts: list[str]) -> Path:
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    return Path(cache_dir) / f"sentiment__{_slug(model_name)}__{split}__{digest}.npz"


def load_or_extract(
    rows: list[dict],
    split: str,
    extractor: SentimentExtractor,
    cache_dir: str | Path,
    batch_size: int = 64,
    max_len: int = 256,
) -> np.ndarray:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = [preprocess(row["sentence"]) for row in rows]
    path = _cache_path(cache_dir, extractor.model_name, split, texts)
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if [str(value) for value in cached["row_id"]] == [row["row_id"] for row in rows]:
            return cached["features"]
    features = extractor.predict(texts, batch_size=batch_size, max_len=max_len)
    np.savez_compressed(
        path,
        row_id=np.asarray([row["row_id"] for row in rows], dtype=np.str_),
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
