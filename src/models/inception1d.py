"""1D Inception (GoogLeNet-style) CNN for Multi-Scale ECG Rhythm Classification.

Implements the Inception module from CS320 Week 13 (Szegedy et al., 2015):
parallel multi-scale branches (k=1, k=1->3, k=1->5, MaxPool->1) with 1x1 bottleneck
convolutions to reduce computation while capturing sharp QRS spikes and broader P/T waves.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn


class ConvBNReLU1d(nn.Module):
    """Standard 1D Conv -> BatchNorm -> ReLU building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class InceptionBlock1D(nn.Module):
    """1D Inception block with 1x1 bottlenecks and channel-axis concatenation."""

    def __init__(
        self,
        in_channels: int,
        b1_out: int,
        b3_reduce: int,
        b3_out: int,
        b5_reduce: int,
        b5_out: int,
        pool_proj: int,
    ) -> None:
        super().__init__()
        self.branch1 = ConvBNReLU1d(in_channels, b1_out, kernel_size=1)
        self.branch3 = nn.Sequential(
            ConvBNReLU1d(in_channels, b3_reduce, kernel_size=1),
            ConvBNReLU1d(b3_reduce, b3_out, kernel_size=3, padding=1),
        )
        self.branch5 = nn.Sequential(
            ConvBNReLU1d(in_channels, b5_reduce, kernel_size=1),
            ConvBNReLU1d(b5_reduce, b5_out, kernel_size=5, padding=2),
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            ConvBNReLU1d(in_channels, pool_proj, kernel_size=1),
        )
        self.out_channels = b1_out + b3_out + b5_out + pool_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process parallel temporal scales and concatenate along channel dimension."""
        out1 = self.branch1(x)
        out3 = self.branch3(x)
        out5 = self.branch5(x)
        out_pool = self.branch_pool(x)
        return torch.cat([out1, out3, out5, out_pool], dim=1)


class Inception1DCNN(nn.Module):
    """1D GoogLeNet/Inception network tailored for 5,000-sample single-lead ECG windows."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        stem_channels: int = 32,
        block_specs: Sequence[Tuple[int, int, int, int, int, int]] = (
            # (b1_out, b3_reduce, b3_out, b5_reduce, b5_out, pool_proj)
            (16, 16, 32, 8, 16, 16),   # -> 80 channels
            (24, 24, 48, 12, 24, 24),  # -> 120 channels
            (32, 32, 64, 16, 32, 32),  # -> 160 channels
        ),
        pool_kernel: int = 2,
        dropout: float = 0.3,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU1d(in_channels, stem_channels, kernel_size=3, padding=1),
            nn.MaxPool1d(kernel_size=pool_kernel, stride=pool_kernel),
        )

        stages = []
        curr_ch = stem_channels
        for spec in block_specs:
            b1, b3_r, b3, b5_r, b5, pp = spec
            block = InceptionBlock1D(curr_ch, b1, b3_r, b3, b5_r, b5, pp)
            stages.append(block)
            stages.append(nn.MaxPool1d(kernel_size=pool_kernel, stride=pool_kernel))
            curr_ch = block.out_channels

        self.stages = nn.Sequential(*stages)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(curr_ch, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Random Kaiming initialization (no pretrained weights)."""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for input ECG tensor of shape (B, C, L)."""
        x = self.stem(x)
        x = self.stages(x)
        x = self.gap(x)
        return self.classifier(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compare_bottleneck_ops(
    in_channels: int,
    seq_len: int,
    bottleneck_channels: int,
    out_channels: int,
    kernel_size: int = 5,
) -> Dict[str, float]:
    """Quantify weight and MAC savings of a 1x1 bottleneck before a k-conv in 1D."""
    weights_no_bn = kernel_size * in_channels * out_channels
    macs_no_bn = seq_len * weights_no_bn

    weights_with_bn = (1 * in_channels * bottleneck_channels) + (kernel_size * bottleneck_channels * out_channels)
    macs_with_bn = seq_len * weights_with_bn

    reduction_pct = 100.0 * (1.0 - weights_with_bn / weights_no_bn)
    return {
        "weights_without_bottleneck": float(weights_no_bn),
        "weights_with_bottleneck": float(weights_with_bn),
        "macs_without_bottleneck": float(macs_no_bn),
        "macs_with_bottleneck": float(macs_with_bn),
        "reduction_percent": float(reduction_pct),
    }
