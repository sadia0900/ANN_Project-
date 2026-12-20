"""Generate architecture comparison diagram for Section 3 of the CS320 Technical Report."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor="#1e293b", fontsize=7.6, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#0f172a",
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4,head_width=2.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.2,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(14.0, 6.5))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(
        7.0, 6.22,
        "Controlled 1D CNN Architectural Progression (CS320 Week 13 Adapted to 5,000-Sample ECG)",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a",
    )

    cols = [
        ("B2: Plain 1D CNN\n(73,350 params)", 0.35, "#e2e8f0", [
            "Input: (1, 5000) ECG",
            "Block 1: Conv1d(32, k=7)\nBN + ReLU + MaxPool(4)",
            "Block 2: Conv1d(64, k=7)\nBN + ReLU + MaxPool(4)",
            "Block 3: Conv1d(128, k=7)\nBN + ReLU + MaxPool(4)",
            "GlobalAvgPool ->\nLinear(128 -> 6)",
        ]),
        ("M1: 1D VGG-Style\n(408,998 params)", 3.05, "#dbeafe", [
            "Input: (1, 5000) ECG",
            "Stage 1: 2x Conv1d(32, k=3)\nBN + ReLU + MaxPool(2)",
            "Stage 2-3: 2x Conv(64->128)\nk=3, BN + ReLU + Pool(2)",
            "Stage 4: 2x Conv1d(256, k=3)\nBN + ReLU + MaxPool(2)",
            "GAP -> Drop(0.3) ->\nFC(256 -> 64 -> 6)",
        ]),
        ("M2: 1D Inception\n(49,518 params)", 5.75, "#ccfbf1", [
            "Input: (1, 5000) ECG",
            "Stem: Conv1d(32, k=3)\nBN + ReLU + MaxPool(2)",
            "3x Inception1D Blocks:\n[1x1 | 1->3 | 1->5 | Pool->1]",
            "Channel Concat + Pool(2)\n(80 -> 120 -> 160 ch)",
            "GAP -> Drop(0.3) ->\nFC(160 -> 64 -> 6)",
        ]),
        ("M3: 1D ResNet\n(392,358 params)", 8.45, "#e0e7ff", [
            "Input: (1, 5000) ECG",
            "Stem: Conv1d(32, k=7, s=1)\nBN + ReLU (full 500 Hz)",
            "3 Stages x 2 ResBlock1D\n(32->64->128, k=5, d=1)",
            "Skip: y = F(x) + Ws*x\n(1x1 Projection on /2)",
            "GAP -> Drop(p) ->\nLinear(128 -> 6)",
        ]),
        ("M4: Dilated ResNet\n(392,358 params)", 11.15, "#f3e8ff", [
            "Input: (1, 5000) ECG",
            "Stem: Conv1d(32, k=7, s=1)\nBN + ReLU (full 500 Hz)",
            "3 Stages x 2 ResBlock1D\n(32->64->128, d = 1->2->3)",
            "Skip: y = F_dil(x) + Ws*x\n(No Gridding, Same Weights)",
            "GAP -> Drop(p) ->\nLinear(128 -> 6)",
        ]),
    ]

    w = 2.35
    h = 0.75
    ys = [4.75, 3.76, 2.77, 1.78, 0.79]

    for title, x, color, boxes in cols:
        ax.text(x + w / 2, 5.75, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1e3a8a")
        for idx, (y, txt) in enumerate(zip(ys, boxes)):
            fc = "#f8fafc" if idx == 0 else ("#fef3c7" if idx == 4 else color)
            draw_box(ax, x, y, w, h, txt, facecolor=fc, fontsize=7.5, bold=(idx in (0, 4)))
            if idx < len(boxes) - 1:
                draw_arrow(ax, x + w / 2, y, x + w / 2, ys[idx + 1] + h)

        if title.startswith(("M3", "M4")):
            draw_arrow(ax, x + w + 0.03, ys[2] + h * 0.75, x + w + 0.03, ys[3] + h * 0.25, color="#dc2626", rad=-0.42)
            ax.text(x + w + 0.17, (ys[2] + ys[3] + h) / 2, "+x", fontsize=8.5, fontweight="bold", color="#dc2626", va="center")

    ax.text(
        7.0, 0.24,
        "B1 Baseline (Tabular): 24 Handcrafted HR / RR / HRV / QRS / Spectral Features -> Linear(64) -> ReLU -> Drop -> Linear(32) -> ReLU -> Linear(6)  [3,878 params]",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#94a3b8"),
    )

    out_path = Path("results/comparison/architecture_diagram.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
