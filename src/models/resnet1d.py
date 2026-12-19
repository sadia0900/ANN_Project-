"""1D ResNet models for ECG rhythm classification (my architectures M3 and M4).

M3 = plain 1D ResNet: every block has dilation 1.
M4 = mixed dilated 1D ResNet: the dilation grows stage by stage (1 -> 2 -> 3).
    A larger dilation widens the receptive field so the network sees several beats of context
    without adding weights. The dilations are kept small, so the convolution does not skip
    samples and produce gridding artifacts.

Input : (B, 1, 5000)  one 10 s window at 500 Hz
Output: (B, 6)        logits for the 6 main rhythm classes
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    """Two convolutions plus a shortcut.

    Identity shortcut when the shape is unchanged. A 1x1 convolution (a projection) when the
    stride or the channel count changes, so the two branches can be added.
    """

    def __init__(self, in_ch, out_ch, stride=1, kernel_size=5, dilation=1, dropout=0.0):
        super().__init__()
        # Padding chosen so that a stride-1 convolution keeps the length unchanged.
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad,
                               dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)   # dropout only inside the block, between the two convs
        self.act = nn.ReLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            # Projection shortcut: 1x1 conv matches the length (stride) and channels of the main branch.
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))   # residual addition, then ReLU


class ResNet1D(nn.Module):
    """Stem, then stages of residual blocks, then global average pooling and a linear classifier.

    dilations=None gives M3 (all 1). dilations=(1, 2, 3) gives M4.
    The first block of every stage after the first downsamples by stride 2.
    """

    def __init__(self, num_classes=6, in_ch=1, widths=(32, 64, 128), blocks_per_stage=2,
                 dilations=None, dropout=0.0, kernel_size=5):
        super().__init__()
        if dilations is None:
            dilations = (1,) * len(widths)
        if len(dilations) != len(widths):
            raise ValueError('need one dilation per stage')

        # Stem: a wide first kernel (7) to read the QRS morphology at full 500 Hz resolution.
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, widths[0], 7, padding=3, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )

        layers, ch = [], widths[0]
        for i, (w, d) in enumerate(zip(widths, dilations)):
            for b in range(blocks_per_stage):
                stride = 2 if (b == 0 and i > 0) else 1
                layers.append(ResBlock1D(ch, w, stride=stride, kernel_size=kernel_size,
                                         dilation=d, dropout=dropout))
                ch = w
        self.body = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),   # averages over time, so the head does not depend on window length
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x):
        return self.head(self.body(self.stem(x)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def resnet1d_m3(num_classes=6, **kw):
    """M3: plain 1D ResNet (dilation 1 everywhere)."""
    return ResNet1D(num_classes=num_classes, dilations=None, **kw)


def resnet1d_m4(num_classes=6, **kw):
    """M4: mixed dilated 1D ResNet (dilation 1 -> 2 -> 3 across the three stages)."""
    return ResNet1D(num_classes=num_classes, dilations=(1, 2, 3), **kw)


def build_model(name: str, dropout: float = 0.0, num_classes: int = 6) -> ResNet1D:
    name = name.lower()
    if name == 'm3':
        return resnet1d_m3(num_classes=num_classes, dropout=dropout)
    if name == 'm4':
        return resnet1d_m4(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"model must be 'm3' or 'm4', got {name!r}")
