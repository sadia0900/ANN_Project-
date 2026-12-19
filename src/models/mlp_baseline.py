"""Baseline B1: Multilayer Perceptron (MLP) on handcrafted ECG features (Proposal §7.2)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Two-hidden-layer feedforward network (64 -> 32, ReLU, Dropout) on tabular features."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dims: tuple[int, int] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

