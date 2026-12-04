"""Encoder fine-tuning and grouped cross-validation."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from .data import (
    ID2LABEL,
    LABEL2ID,
    SPLIT_FILES,
    article_id,
    load_tsv,
    preprocess,
    read_fold_csv,
)
from .features import (
    build_extra_matrix,
    cue_matrix,
    lexical_normalise,
    load_pos_cache,
)
from .losses import build_loss
from .metrics import compute_metrics, fold_metrics, threshold_predictions
from .sentiment import (
    SentimentExtractor,
    apply_scaler,
    fit_scaler,
    load_or_extract,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = ROOT / "configs" / "ara" / "base.yaml"


def load_config(path: str | Path, base_path: str | Path | None = None) -> dict:
    config = {}
    base = Path(base_path) if base_path is not None else DEFAULT_BASE_CONFIG
    if base.exists():
        config.update(yaml.safe_load(base.read_text(encoding="utf-8")) or {})
    config.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TextDataset(Dataset):
    def __init__(
        self,
        encodings: dict,
        labels: np.ndarray,
        indices: np.ndarray,
        extra: np.ndarray | None = None,
    ):
        self.encodings = encodings
        self.labels = labels
        self.indices = np.asarray(indices, dtype=int)
        self.extra = extra

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        index = int(self.indices[item])
        row = {key: torch.tensor(values[index]) for key, values in self.encodings.items()}
        row["labels"] = torch.tensor(int(self.labels[index]), dtype=torch.long)
        if self.extra is not None:
            row["extra"] = torch.tensor(self.extra[index], dtype=torch.float32)
        return row


class LabelCollator:
    """Pad token features and keep labels out of tokenizer.pad."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict:
        labels = torch.tensor(
            [int(feature["labels"]) for feature in features], dtype=torch.long
        )
        extra = (
            torch.stack([feature["extra"] for feature in features])
            if "extra" in features[0]
            else None
        )
        batch = self.tokenizer.pad(
            [
                {
                    key: value
                    for key, value in feature.items()
                    if key not in ("labels", "extra")
                }
                for feature in features
            ],
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = labels
        if extra is not None:
            batch["extra"] = extra
        return batch


class GatedEncoderClassifier(nn.Module):
    """Encoder [CLS] plus a gated lexical residual, per PLAN.md 4.3."""

    def __init__(
        self,
        backbone: str,
        extra_dim: int,
        lex_dim: int = 64,
        dropout: float = 0.2,
        gate_bias: float = -2.0,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone)
        self.config = self.backbone.config
        hidden = int(self.backbone.config.hidden_size)
        self.lex_proj = nn.Sequential(nn.Linear(extra_dim, lex_dim), nn.ReLU())
        self.gate = nn.Linear(hidden + lex_dim, 1)
        nn.init.constant_(self.gate.bias, gate_bias)
        self.fuse = nn.Linear(lex_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)
        self.last_gate: torch.Tensor | None = None

    def forward(
        self,
        input_ids,
        attention_mask,
        extra=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0]
        if extra is None:
            raise ValueError("gated model requires the lexical feature block")
        lexical = self.lex_proj(extra)
        gate = torch.sigmoid(self.gate(torch.cat([hidden, lexical], dim=-1)))
        self.last_gate = gate.detach()
        fused = hidden + gate * torch.tanh(self.fuse(lexical))
        logits = self.classifier(self.dropout(fused))
        return SequenceClassifierOutput(logits=logits)


class ConcatEncoderClassifier(nn.Module):
    """Encoder [CLS] concatenated with a small dense feature block."""

    def __init__(self, backbone: str, extra_dim: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone)
        self.config = self.backbone.config
        hidden = int(self.backbone.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + extra_dim, 2)

    def forward(
        self,
        input_ids,
        attention_mask,
        extra=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0]
        if extra is None:
            raise ValueError("concat model requires the extra feature block")
        logits = self.classifier(self.dropout(torch.cat([hidden, extra], dim=-1)))
        return SequenceClassifierOutput(logits=logits)


def build_model(config: dict, extra_dim: int | None = None):
    feature_mode = config.get("features", "none")
    if feature_mode == "none":
        model = AutoModelForSequenceClassification.from_pretrained(
            config["backbone"],
            num_labels=2,
            ignore_mismatched_sizes=True,
        )
    elif feature_mode == "sentiment":
        if extra_dim is None:
            raise ValueError("sentiment branch needs the feature dimension")
        model = ConcatEncoderClassifier(
            config["backbone"],
            extra_dim=extra_dim,
            dropout=float(config.get("dropout", 0.2)),
        )
    else:
        if extra_dim is None:
            raise ValueError("feature branch needs the lexical feature dimension")
        model = GatedEncoderClassifier(
            config["backbone"],
            extra_dim=extra_dim,
            lex_dim=int(config.get("lex_dim", 64)),
            dropout=float(config.get("dropout", 0.2)),
            gate_bias=float(config.get("gate_bias", -2.0)),
        )
    model.config.id2label = {0: "OBJ", 1: "SUBJ"}
    model.config.label2id = {"OBJ": 0, "SUBJ": 1}
    return model


def tokenize_all(tokenizer, texts: list[str], max_len: int) -> dict:
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_len,
        padding=False,
        return_attention_mask=True,
    )
    return {key: value for key, value in encoded.items()}


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(float)
    weights = len(labels) / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def _optimizer_groups(model, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    decay = []
    no_decay_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(marker in name for marker in no_decay):
            no_decay_params.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, np.ndarray, np.ndarray, float | None]:
    model.eval()
    losses = []
    probabilities = []
    labels = []
    gates = []
    for batch in loader:
        labels_batch = batch.pop("labels")
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        loss = criterion(logits, labels_batch.to(device))
        losses.append(float(loss.detach().cpu()))
        probabilities.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
        labels.append(labels_batch.numpy())
        gate = getattr(model, "last_gate", None)
        if gate is not None:
            gates.append(float(gate.mean().detach().cpu()))
    gate_mean = float(np.mean(gates)) if gates else None
    return float(np.mean(losses)), np.concatenate(probabilities), np.concatenate(labels), gate_mean


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, float | None]:
    model.eval()
    probabilities = []
    gates = []
    for batch in loader:
        batch.pop("labels", None)
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        probabilities.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
        if hasattr(model, "last_gate") and model.last_gate is not None:
            gates.append(float(model.last_gate.mean().detach().cpu()))
    return np.concatenate(probabilities), (float(np.mean(gates)) if gates else None)


def train_fold(
    config: dict,
    tokenizer,
    encodings: dict,
    labels: np.ndarray,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    fold: int,
    checkpoint_path: Path,
    device: torch.device,
    extra: np.ndarray | None = None,
) -> dict:
    set_seed(int(config["seed"]) + fold)
    train_dataset = TextDataset(encodings, labels, train_indices, extra=extra)
    valid_dataset = TextDataset(encodings, labels, valid_indices, extra=extra)
    collator = LabelCollator(tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=int(config.get("eval_batch_size", config["batch_size"] * 2)),
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    model = build_model(config, extra_dim=None if extra is None else int(extra.shape[1]))
    model.to(device)

    weights = (
        class_weights(labels[train_indices]).to(device)
        if bool(config.get("class_weights", True))
        else None
    )
    criterion = build_loss(
        str(config.get("loss", "weighted_ce")),
        weight=weights,
        label_smoothing=float(config.get("label_smoothing", 0.0)),
        gamma=float(config.get("focal_gamma", 2.0)),
    )
    optimizer = AdamW(
        _optimizer_groups(model, float(config.get("weight_decay", 0.0))),
        lr=float(config["lr"]),
    )
    accumulation = int(config.get("grad_accum", 1))
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = max(1, steps_per_epoch * int(config["epochs"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(config.get("warmup_ratio", 0.1))),
        num_training_steps=total_steps,
    )

    history = []
    best_score = -1.0
    best_epoch = -1
    best_probabilities = None
    best_gate = None
    patience = int(config.get("patience", 2))
    stale = 0
    started = time.time()

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels_batch = batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            loss = criterion(logits, labels_batch.to(device))
            (loss / accumulation).backward()
            running_loss += float(loss.detach().cpu())
            if step % accumulation == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config.get("max_grad_norm", 1.0))
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        val_loss, probabilities, val_labels, gate_mean = evaluate(
            model, valid_loader, criterion, device
        )
        predictions = threshold_predictions(probabilities, 0.5)
        metrics = compute_metrics(val_labels, predictions)
        epoch_row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "val_loss": val_loss,
            "val_macro_f1": metrics["macro_f1"],
            "gate_mean": gate_mean,
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        history.append(epoch_row)
        print(
            f"fold {fold} epoch {epoch}: train_loss={epoch_row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={metrics['macro_f1']:.4f}"
            + (f" gate={gate_mean:.3f}" if gate_mean is not None else ""),
            flush=True,
        )
        if metrics["macro_f1"] > best_score + 1e-9:
            best_score = metrics["macro_f1"]
            best_epoch = epoch
            best_probabilities = probabilities.copy()
            best_gate = gate_mean
            stale = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "config": config,
                    "fold": fold,
                    "epoch": epoch,
                    "val_macro_f1": best_score,
                    "extra_dim": None if extra is None else int(extra.shape[1]),
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"fold {fold}: early stop at epoch {epoch}", flush=True)
                break

    return {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_macro_f1_t05": best_score,
        "probabilities": best_probabilities,
        "labels": labels[valid_indices],
        "valid_indices": valid_indices,
        "gate_mean": best_gate,
        "history": history,
        "seconds": time.time() - started,
    }


PREDICT_FILES = {"dev_test": "dev_test_ar.tsv", "test": "test_ar_unlabeled.tsv"}


def _feature_setup(
    config: dict,
    rows: list[dict],
    data_dir: str | Path,
    sentiment_extractor: SentimentExtractor | None = None,
) -> dict | None:
    feature_mode = config.get("features", "none")
    if feature_mode == "none":
        return None
    if feature_mode == "sentiment":
        if sentiment_extractor is None:
            raise ValueError("sentiment features require a sentiment extractor")
        cache_dir = Path(
            str(
                config.get(
                    "sentiment_cache",
                    Path(data_dir) / "features" / "sentiment",
                )
            )
        )
        return {
            "kind": "sentiment",
            "values": load_or_extract(
                rows,
                str(rows[0]["split"]),
                sentiment_extractor,
                cache_dir,
                batch_size=int(config.get("sentiment_batch_size", 64)),
                max_len=int(config.get("sentiment_max_len", 256)),
            ),
        }
    pos_path = Path(
        str(config.get("pos_cache", Path(data_dir) / "features" / "pos_ar.tsv"))
    )
    return {
        "kind": "lexical",
        "pos": load_pos_cache(pos_path, [row["row_id"] for row in rows]),
        "cues": cue_matrix(rows),
        "lex_texts": [lexical_normalise(row["sentence"]) for row in rows],
    }


def _fit_vectorizer(config: dict, features: dict, train_indices: np.ndarray):
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=int(config.get("tfidf_max_features", 5000)),
        min_df=int(config.get("tfidf_min_df", 2)),
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit([features["lex_texts"][index] for index in train_indices])
    return vectorizer


def _load_checkpoint(path: Path, config: dict, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(config, extra_dim=checkpoint.get("extra_dim"))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def _target_extra(target: dict, feature_state: dict | None) -> np.ndarray | None:
    if feature_state is None:
        return None
    features = target["features"]
    if feature_state["kind"] == "sentiment":
        return apply_scaler(
            features["values"], feature_state["mean"], feature_state["std"]
        )
    return build_extra_matrix(
        feature_state["vectorizer"],
        features["lex_texts"],
        features["pos"],
        features["cues"],
    )


def _predict_targets(model, targets, feature_state, config, tokenizer, device) -> None:
    for split, target in targets.items():
        split_extra = _target_extra(target, feature_state)
        split_rows = target["rows"]
        dataset = TextDataset(
            target["encodings"],
            np.zeros(len(split_rows), dtype=int),
            np.arange(len(split_rows)),
            extra=split_extra,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(config.get("eval_batch_size", config["batch_size"] * 2)),
            shuffle=False,
            num_workers=0,
            collate_fn=LabelCollator(tokenizer),
        )
        probabilities, _ = predict_probs(model, loader, device)
        target["prob"] += probabilities
        target["count"] += 1


def run_cv(
    config_path: str | Path,
    experiment: str,
    folds_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    folds_to_run: list[int] | None = None,
    force: bool = False,
    overrides: dict | None = None,
    require_all: bool = True,
    predict_splits: list[str] | None = None,
) -> dict:
    config = load_config(config_path)
    if overrides:
        config.update({key: value for key, value in overrides.items() if value is not None})
    device = resolve_device(str(config.get("device", "auto")))
    print(f"device={device} backbone={config['backbone']} experiment={experiment}", flush=True)
    rows, folds = read_fold_csv(folds_path, data_dir)
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    texts = [preprocess(row["sentence"]) for row in rows]

    tokenizer = AutoTokenizer.from_pretrained(config["backbone"], use_fast=True)
    max_len = int(config["max_len"])
    encodings = tokenize_all(tokenizer, texts, max_len)
    sentiment_extractor = None
    if config.get("features", "none") == "sentiment":
        sentiment_extractor = SentimentExtractor(
            str(config.get("sentiment_model", "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment")),
            device=str(device),
        )
    features = _feature_setup(config, rows, data_dir, sentiment_extractor)

    targets = {}
    for split in predict_splits or []:
        split_rows = load_tsv(Path(data_dir) / PREDICT_FILES[split], split)
        targets[split] = {
            "rows": split_rows,
            "encodings": tokenize_all(
                tokenizer, [preprocess(row["sentence"]) for row in split_rows], max_len
            ),
            "features": _feature_setup(config, split_rows, data_dir, sentiment_extractor),
            "prob": np.zeros(len(split_rows), dtype=float),
            "count": 0,
        }

    run_dir = Path(output_dir) / "runs" / experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    requested = sorted(set(folds.tolist())) if folds_to_run is None else folds_to_run
    fold_results = []
    for fold in requested:
        fold_path = run_dir / f"fold{fold}.npz"
        train_indices = np.where(folds != fold)[0]
        valid_indices = np.where(folds == fold)[0]
        extra = feature_state = None
        if features is not None:
            if features["kind"] == "sentiment":
                mean, std = fit_scaler(features["values"][train_indices])
                extra = apply_scaler(features["values"], mean, std)
                feature_state = {"kind": "sentiment", "mean": mean, "std": std}
            else:
                vectorizer = _fit_vectorizer(config, features, train_indices)
                extra = build_extra_matrix(
                    vectorizer, features["lex_texts"], features["pos"], features["cues"]
                )
                feature_state = {"kind": "lexical", "vectorizer": vectorizer}
        checkpoint_path = run_dir / "checkpoints" / f"fold{fold}.pt"
        if fold_path.exists() and not force:
            print(f"fold {fold}: existing {fold_path}, skipping", flush=True)
            data = np.load(fold_path, allow_pickle=True)
            fold_results.append(
                {
                    "fold": fold,
                    "probabilities": data["prob"],
                    "labels": data["y"],
                    "valid_indices": data["valid_idx"],
                }
            )
            if targets and checkpoint_path.exists():
                model = _load_checkpoint(checkpoint_path, config, device)
                _predict_targets(model, targets, feature_state, config, tokenizer, device)
                del model
            elif targets:
                print(f"fold {fold}: checkpoint missing, no target predictions", flush=True)
            continue
        result = train_fold(
            config=config,
            tokenizer=tokenizer,
            encodings=encodings,
            labels=labels,
            train_indices=train_indices,
            valid_indices=valid_indices,
            fold=fold,
            checkpoint_path=checkpoint_path,
            device=device,
            extra=extra,
        )
        np.savez_compressed(
            fold_path,
            prob=result["probabilities"],
            y=result["labels"],
            valid_idx=result["valid_indices"],
            row_ids=np.array([rows[i]["row_id"] for i in result["valid_indices"]]),
        )
        (run_dir / f"fold{fold}_history.json").write_text(
            json.dumps(result["history"], indent=2), encoding="utf-8"
        )
        fold_results.append(result)

        if targets and checkpoint_path.exists():
            model = _load_checkpoint(checkpoint_path, config, device)
            _predict_targets(model, targets, feature_state, config, tokenizer, device)
            del model
        elif targets:
            print(f"fold {fold}: checkpoint missing, no target predictions", flush=True)

        if device.type == "mps":
            torch.mps.empty_cache()

    for split, target in targets.items():
        if target["count"] == 0:
            print(f"{split}: no predictions produced", flush=True)
            continue
        probability = target["prob"] / target["count"]
        np.savez_compressed(
            run_dir / f"pred_{split}.npz",
            row_ids=np.array([row["row_id"] for row in target["rows"]]),
            sentence_ids=np.array([row["sentence_id"] for row in target["rows"]]),
            prob=probability,
            folds=target["count"],
        )
        with (run_dir / f"pred_{split}.tsv").open("w", encoding="utf-8") as handle:
            handle.write("sentence_id\tprob_subj\tpred\n")
            for row, value in zip(target["rows"], probability):
                handle.write(
                    f"{row['sentence_id']}\t{value:.6f}\t"
                    f"{ID2LABEL[int(value >= 0.5)]}\n"
                )
        print(f"{split}: predictions from {target['count']} folds", flush=True)

    probabilities = np.zeros(len(rows), dtype=float)
    covered = np.zeros(len(rows), dtype=bool)
    for result in fold_results:
        valid_indices = np.asarray(result["valid_indices"], dtype=int)
        probabilities[valid_indices] = result["probabilities"]
        covered[valid_indices] = True
    if not covered.all():
        missing = int((~covered).sum())
        if require_all:
            raise RuntimeError(f"{missing} rows have no out-of-fold prediction")
        print(f"{experiment}: partial run, {missing} rows without OOF prediction", flush=True)

    predictions = threshold_predictions(probabilities[covered], 0.5)
    metrics = compute_metrics(labels[covered], predictions)
    folds_report = fold_metrics(labels[covered], predictions, folds[covered])
    if require_all:
        np.savez_compressed(
            run_dir / "oof.npz",
            row_ids=np.array([row["row_id"] for row in rows]),
            splits=np.array([row["split"] for row in rows]),
            y=labels,
            prob=probabilities,
            folds=folds,
        )
    summary = {
        "experiment": experiment,
        "config": config,
        "partial": bool(not covered.all()),
        "metrics_t05": metrics,
        "folds_t05": folds_report,
        "fold_results": [
            {
                "fold": result["fold"],
                "best_epoch": result.get("best_epoch"),
                "best_macro_f1_t05": result.get("best_macro_f1_t05"),
                "gate_mean": result.get("gate_mean"),
                "seconds": result.get("seconds"),
            }
            for result in fold_results
        ],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"{experiment}: OOF macro-F1={metrics['macro_f1']:.4f} "
        f"fold mean={folds_report['macro_f1_mean']:.4f} "
        f"sd={folds_report['macro_f1_sd']:.4f}",
        flush=True,
    )
    return summary
