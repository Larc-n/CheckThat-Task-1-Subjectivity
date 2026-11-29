"""Configuration loading, merging and hashing for the English pipeline."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "run": {
        "name": "base",
        "seed": 42,
        "device": "cuda",
        "fp16": True,
        "deterministic": True,
        "output_dir": "artifacts/eng/runs",
    },
    "data": {
        "lang": "english",
        "train": "data/english/train_en.tsv",
        "dev": "data/english/dev_en.tsv",
        "dev_test": "data/english/dev_test_en.tsv",
        "test": "data/english/test_en_labeled.tsv",
        "max_len": 256,
        "truncation": "head",
        "head_tokens": 192,
        "tail_tokens": 64,
    },
    "encoder": {
        "name": "answerdotai/ModernBERT-base",
        "trust_remote_code": False,
        "pooling": "cls",
        "gradient_checkpointing": False,
        "llrd_decay": None,
    },
    "sentiment": {
        "enabled": True,
        "model": "ProsusAI/finbert",
        "batch_size": 64,
        "max_len": 256,
        "k": 3,
        "fusion": "gated",
        "proj_dim": 128,
        "gate_bias_init": None,
        "standardize": True,
        "cache_dir": "artifacts/eng/features",
    },
    "train": {
        "loss": "focal",
        "focal_gamma": 2.0,
        "class_weight": "from_train",
        "lr": 2.0e-5,
        "head_lr_mult": 5.0,
        "weight_decay": 0.01,
        "batch_size": 16,
        "grad_accum": 2,
        "epochs": 8,
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "early_stop_patience": 2,
        "monitor_threshold": 0.5,
        "checkpoint_average": False,
        "checkpoint_average_top_k": 3,
        "dropout": 0.1,
        "num_workers": 0,
    },
    "calibrate": {
        "grid_start": 0.10,
        "grid_end": 0.90,
        "grid_step": 0.01,
    },
    "eval": {
        "ece_bins": 15,
        "bootstrap_samples": 1000,
        "bootstrap_seed": 42,
    },
}


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def load_config(
    path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config must be a mapping: {path}")
        deep_update(cfg, loaded)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> str:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested
