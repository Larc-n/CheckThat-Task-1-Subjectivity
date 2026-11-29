"""Class-weighted cross entropy and focal loss."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        target_log_prob = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_prob = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - target_prob) ** self.gamma) * target_log_prob
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def build_loss(
    name: str,
    class_weights: np.ndarray | None = None,
    gamma: float = 2.0,
    device: str = "cuda",
) -> nn.Module:
    weight = None
    if class_weights is not None:
        weight = torch.tensor(class_weights, dtype=torch.float32, device=device)
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight)
    if name == "focal":
        return FocalLoss(weight=weight, gamma=gamma)
    raise ValueError(f"Unknown loss: {name}")
