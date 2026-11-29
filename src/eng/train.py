"""Training loop, dataset and evaluation helpers."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .config import seed_everything
from .data import class_weights
from .losses import build_loss
from .metrics import macro_f1, subj_f1
from .modeling import SubjectivityClassifier, average_state_dicts


def encode_text(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_len: int,
    truncation: str = "head",
    head_tokens: int = 192,
    tail_tokens: int = 64,
) -> dict[str, list[int]]:
    if truncation == "head":
        encoded = tokenizer(
            text,
            max_length=max_len,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        return {
            "input_ids": list(encoded["input_ids"]),
            "attention_mask": list(encoded["attention_mask"]),
        }
    if truncation != "head_tail":
        raise ValueError(f"Unknown truncation: {truncation}")

    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        encoded = tokenizer(
            text,
            max_length=max_len,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        return {
            "input_ids": list(encoded["input_ids"]),
            "attention_mask": list(encoded["attention_mask"]),
        }

    budget = max_len - 2
    if len(token_ids) > budget:
        head = token_ids[:head_tokens]
        tail_budget = max(0, budget - len(head))
        tail = token_ids[-min(tail_tokens, tail_budget) :] if tail_budget else []
        token_ids = head + tail
    token_ids = [cls_id] + token_ids + [sep_id]
    token_ids = token_ids[:max_len]
    return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}


class SubjectivityDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        truncation: str,
        head_tokens: int,
        tail_tokens: int,
        sentiment_features: np.ndarray | None = None,
    ) -> None:
        self.texts = df["text_clean"].astype(str).tolist()
        self.labels = df["y"].astype(int).tolist() if "y" in df else None
        self.sentence_ids = df["sentence_id"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.truncation = truncation
        self.head_tokens = head_tokens
        self.tail_tokens = tail_tokens
        self.sentiment_features = sentiment_features

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = encode_text(
            self.tokenizer,
            self.texts[index],
            self.max_len,
            self.truncation,
            self.head_tokens,
            self.tail_tokens,
        )
        item: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        if self.sentiment_features is not None:
            item["sentiment"] = torch.tensor(
                self.sentiment_features[index], dtype=torch.float32
            )
        return item


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_length = max(int(item["input_ids"].shape[0]) for item in batch)
    input_ids = torch.full(
        (len(batch), max_length), int(pad_token_id), dtype=torch.long
    )
    attention_mask = torch.zeros((len(batch), max_length), dtype=torch.long)
    for index, item in enumerate(batch):
        length = int(item["input_ids"].shape[0])
        input_ids[index, :length] = item["input_ids"]
        attention_mask[index, :length] = item["attention_mask"]
    output: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "labels" in batch[0]:
        output["labels"] = torch.stack([item["labels"] for item in batch])
    if "sentiment" in batch[0]:
        output["sentiment"] = torch.stack([item["sentiment"] for item in batch])
    return output


def build_loader(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
    sentiment_features: np.ndarray | None = None,
    shuffle: bool = False,
    batch_size: int | None = None,
) -> DataLoader:
    dataset = SubjectivityDataset(
        df=df,
        tokenizer=tokenizer,
        max_len=int(cfg["data"]["max_len"]),
        truncation=cfg["data"]["truncation"],
        head_tokens=int(cfg["data"]["head_tokens"]),
        tail_tokens=int(cfg["data"]["tail_tokens"]),
        sentiment_features=sentiment_features,
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0
    return DataLoader(
        dataset,
        batch_size=batch_size or int(cfg["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(cfg["train"]["num_workers"]),
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
        pin_memory=True,
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    fp16: bool = True,
) -> tuple[np.ndarray, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    all_probs: list[np.ndarray] = []
    losses: list[float] = []
    use_fp16 = fp16 and device.startswith("cuda")
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            sentiment = batch.get("sentiment")
            if sentiment is not None:
                sentiment = sentiment.to(device)
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_fp16
            ):
                logits = model(input_ids, attention_mask, sentiment)
            logits = logits.float()
            loss = criterion(logits, labels)
            losses.append(float(loss.item()))
            all_probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    if not all_probs:
        return np.zeros(0, dtype=np.float32), float("nan")
    return np.concatenate(all_probs).astype(np.float32), float(np.mean(losses))


def _state_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_model(
    cfg: dict[str, Any],
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    sentiment_train: np.ndarray | None,
    sentiment_dev: np.ndarray | None,
    device: str,
    seed: int,
    run_dir: str | Path | None = None,
    fixed_epochs: bool = False,
) -> dict[str, Any]:
    seed_everything(seed, bool(cfg["run"]["deterministic"]))
    train_cfg = cfg["train"]
    encoder_cfg = cfg["encoder"]
    use_fp16 = bool(cfg["run"]["fp16"]) and device.startswith("cuda")

    model = SubjectivityClassifier(
        encoder_name=encoder_cfg["name"],
        sentiment_dim=0 if sentiment_train is None else int(sentiment_train.shape[1]),
        fusion=cfg["sentiment"]["fusion"],
        proj_dim=int(cfg["sentiment"]["proj_dim"]),
        dropout=float(train_cfg["dropout"]),
        pooling=encoder_cfg["pooling"],
        trust_remote_code=bool(encoder_cfg["trust_remote_code"]),
        gate_bias_init=cfg["sentiment"].get("gate_bias_init"),
    )
    model.float()
    if bool(encoder_cfg["gradient_checkpointing"]):
        model.enable_gradient_checkpointing()
    model.to(device)

    train_loader = build_loader(
        train_df, tokenizer, cfg, sentiment_train, shuffle=True
    )
    dev_loader = build_loader(dev_df, tokenizer, cfg, sentiment_dev, shuffle=False)
    print(
        f"training {encoder_cfg['name']} on {len(train_df)} rows "
        f"({len(train_loader)} batches, device={device})",
        flush=True,
    )

    weights = None
    if train_cfg["class_weight"] == "from_train":
        weights = class_weights(train_df["y"].to_numpy())
    criterion = build_loss(
        train_cfg["loss"],
        class_weights=weights,
        gamma=float(train_cfg["focal_gamma"]),
        device=device,
    )

    encoder_parameters = list(model.encoder.parameters())
    head_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("encoder.")
    ]
    parameter_groups = [
        {"params": encoder_parameters, "lr": float(train_cfg["lr"])},
        {
            "params": head_parameters,
            "lr": float(train_cfg["lr"]) * float(train_cfg["head_lr_mult"]),
        },
    ]
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name == "adafactor":
        from transformers.optimization import Adafactor

        optimizer = Adafactor(
            parameter_groups,
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
            clip_threshold=1.0,
        )
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            parameter_groups,
            weight_decay=float(train_cfg["weight_decay"]),
            eps=float(train_cfg.get("optimizer_eps", 1e-8)),
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    grad_accum = max(1, int(train_cfg["grad_accum"]))
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(1, steps_per_epoch * int(train_cfg["epochs"]))
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        remaining = total_steps - step
        decay_steps = max(1, total_steps - warmup_steps)
        return max(0.0, float(remaining) / float(decay_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    top_states: list[tuple[float, dict[str, torch.Tensor]]] = []
    history: list[dict[str, Any]] = []
    patience_counter = 0
    started = time.time()

    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen_batches = 0
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            sentiment = batch.get("sentiment")
            if sentiment is not None:
                sentiment = sentiment.to(device)

            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_fp16
            ):
                logits = model(input_ids, attention_mask, sentiment)
                loss = criterion(logits, labels)
            scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            seen_batches += 1

            is_last = step + 1 == len(train_loader)
            if (step + 1) % grad_accum == 0 or is_last:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(train_cfg["max_grad_norm"])
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        dev_probs, dev_loss = evaluate_model(model, dev_loader, device, use_fp16)
        dev_predictions = (dev_probs >= float(train_cfg["monitor_threshold"])).astype(int)
        dev_macro = macro_f1(dev_df["y"].to_numpy(), dev_predictions)
        dev_subj = subj_f1(dev_df["y"].to_numpy(), dev_predictions)
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, seen_batches),
            "dev_loss": dev_loss,
            "dev_macro_f1_at_0.5": dev_macro,
            "dev_subj_f1_at_0.5": dev_subj,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(epoch_record)
        print(
            f"epoch {epoch + 1}: train_loss={epoch_record['train_loss']:.4f} "
            f"dev_loss={dev_loss:.4f} dev_macro_f1@0.5={dev_macro:.4f} "
            f"dev_subj_f1@0.5={dev_subj:.4f}",
            flush=True,
        )

        if fixed_epochs:
            best_score = dev_macro
            best_state = _state_to_cpu(model)
            best_epoch = epoch + 1
        else:
            if dev_macro > best_score:
                best_score = dev_macro
                best_state = _state_to_cpu(model)
                best_epoch = epoch + 1
                patience_counter = 0
            else:
                patience_counter += 1

            if bool(train_cfg["checkpoint_average"]):
                top_states.append((dev_macro, _state_to_cpu(model)))
                top_states = sorted(
                    top_states, key=lambda item: item[0], reverse=True
                )[: int(train_cfg["checkpoint_average_top_k"])]

            if patience_counter >= int(train_cfg["early_stop_patience"]):
                break

    if best_state is None:
        best_state = _state_to_cpu(model)
        best_epoch = len(history)

    model.load_state_dict(best_state)
    dev_probs, dev_loss = evaluate_model(model, dev_loader, device, use_fp16)
    dev_predictions = (dev_probs >= float(train_cfg["monitor_threshold"])).astype(int)
    final_dev_macro = macro_f1(dev_df["y"].to_numpy(), dev_predictions)
    final_dev_subj = subj_f1(dev_df["y"].to_numpy(), dev_predictions)

    averaged_used = False
    averaged_score = None
    if (
        (not fixed_epochs)
        and bool(train_cfg["checkpoint_average"])
        and len(top_states) > 1
    ):
        averaged = average_state_dicts([state for _, state in top_states])
        model.load_state_dict(averaged)
        averaged_probs, _ = evaluate_model(model, dev_loader, device, use_fp16)
        averaged_predictions = (
            averaged_probs >= float(train_cfg["monitor_threshold"])
        ).astype(int)
        averaged_score = macro_f1(dev_df["y"].to_numpy(), averaged_predictions)
        if averaged_score >= final_dev_macro:
            dev_probs = averaged_probs
            final_dev_macro = averaged_score
            final_dev_subj = subj_f1(dev_df["y"].to_numpy(), averaged_predictions)
            averaged_used = True
        else:
            model.load_state_dict(best_state)

    result = {
        "model": model,
        "dev_probs": dev_probs,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_dev_macro_f1_at_0.5": float(best_score),
        "final_dev_macro_f1_at_0.5": float(final_dev_macro),
        "final_dev_subj_f1_at_0.5": float(final_dev_subj),
        "dev_loss": float(dev_loss),
        "checkpoint_average_used": averaged_used,
        "checkpoint_average_score": averaged_score,
        "fixed_epochs": bool(fixed_epochs),
        "train_seconds": float(time.time() - started),
        "class_weights": None if weights is None else weights.tolist(),
        "parameters": model.count_parameters(),
    }

    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        np.save(run_dir / "dev_probs.npy", dev_probs)

    return result


def predict_probs(
    model: nn.Module,
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
    sentiment_features: np.ndarray | None,
    device: str,
) -> np.ndarray:
    loader = build_loader(df, tokenizer, cfg, sentiment_features, shuffle=False)
    probs, _ = evaluate_model(model, loader, device, bool(cfg["run"]["fp16"]))
    return probs
