"""Baseline B2: Plain 3-Block 1D CNN (Common Suggested Baseline from CS320 Project PDF).

Architecture:
- Block 1: Conv1d(in_ch, 32, k=3, pad=1) -> ReLU -> MaxPool1d(2)
- Block 2: Conv1d(32, 64, k=3, pad=1) -> ReLU -> MaxPool1d(2)
- Block 3: Conv1d(64, 128, k=3, pad=1) -> ReLU -> MaxPool1d(2)
- Classifier: Global Average Pooling -> Linear(128, num_classes)

Kept strictly simple and randomly initialized (no skip connections, no BatchNorm,
no pretrained weights, and no proposed architectural enhancements).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Plain1DCNN(nn.Module):
    """Simple 3-block 1D CNN baseline trained from random initialization."""

    def __init__(self, num_classes: int, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

