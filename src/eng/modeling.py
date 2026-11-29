"""Encoder + sentiment fusion classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class SubjectivityClassifier(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        sentiment_dim: int = 0,
        fusion: str = "none",
        proj_dim: int = 128,
        dropout: float = 0.1,
        pooling: str = "cls",
        trust_remote_code: bool = False,
        gate_bias_init: float | None = None,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            encoder_name, trust_remote_code=trust_remote_code
        )
        hidden = int(self.encoder.config.hidden_size)
        self.pooling = pooling
        self.fusion = fusion if sentiment_dim > 0 else "none"

        if self.fusion in {"concat", "gated"}:
            self.sentiment_projection = nn.Sequential(
                nn.Linear(sentiment_dim, proj_dim),
                nn.Tanh(),
            )
            if self.fusion == "gated":
                self.gate = nn.Linear(hidden + proj_dim, proj_dim)
                if gate_bias_init is not None:
                    nn.init.zeros_(self.gate.weight)
                    nn.init.constant_(self.gate.bias, float(gate_bias_init))
            fused_dim = hidden + proj_dim
        else:
            self.sentiment_projection = None
            self.gate = None
            fused_dim = hidden

        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentiment: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden_states[:, 0]

        if self.fusion in {"concat", "gated"} and sentiment is not None:
            projected = self.sentiment_projection(sentiment)
            if self.fusion == "gated":
                alpha = torch.sigmoid(
                    self.gate(torch.cat([pooled, projected], dim=-1))
                )
                fused = torch.cat([pooled, alpha * projected], dim=-1)
            else:
                fused = torch.cat([pooled, projected], dim=-1)
        else:
            fused = pooled

        return self.head(fused)

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def count_parameters(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {"total": int(total), "trainable": int(trainable)}


def average_state_dicts(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("No state dicts to average")
    averaged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        tensors = [state_dict[key] for state_dict in state_dicts]
        if tensors[0].is_floating_point():
            averaged[key] = (
                torch.stack([tensor.float() for tensor in tensors], dim=0)
                .mean(dim=0)
                .to(tensors[0].dtype)
            )
        else:
            averaged[key] = tensors[0]
    return averaged
