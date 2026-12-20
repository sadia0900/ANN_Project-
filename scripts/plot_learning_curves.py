"""Generate publication-ready learning curves and model progression figures for the report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_curves(series_list, out_path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for label, hist, style in series_list:
        epochs = [h["epoch"] for h in hist]
        loss = [h["train_loss"] for h in hist]
        vf1 = [h["val_macro_f1"] for h in hist]
        ax1.plot(epochs, loss, marker="o", markersize=3, linewidth=1.8, linestyle=style, label=label)
        ax2.plot(epochs, vf1, marker="o", markersize=3, linewidth=1.8, linestyle=style, label=label)

    ax1.set_title("Training Loss vs. Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_title("Validation Macro-F1 vs. Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Macro-F1")
    ax2.set_ylim(0.0, 0.62)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.92)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res_dir = Path("results")
    out_dir = res_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    ahmad = json.loads((res_dir / "results_sadia_ahmad_p0" / "results_summary.json").read_text(encoding="utf-8"))["runs"]
    saliha = {
        k: json.loads((res_dir / "results_saliha_waqas" / f"{k}_p0" / "metrics.json").read_text(encoding="utf-8"))
        for k in ("ref", "m4_ref", "dropout_0.5", "all_reg_aug")
    }
    halima_b1 = json.loads((res_dir / "b1_patient_p0.json").read_text(encoding="utf-8"))
    halima_b2 = json.loads((res_dir / "b2_patient_p0.json").read_text(encoding="utf-8"))

    # 1. Learning curves across Week 13 architectures (E1 + H4 best)
    plot_curves(
        [
            ("M1: VGG1D (CE)", ahmad["e1_vgg1d_ce"]["history"], "-"),
            ("M2: Inception1D (CE)", ahmad["e1_inception1d_ce"]["history"], "--"),
            ("M3: ResNet1D (ref)", saliha["ref"]["history"], "-"),
            ("M4: DilatedResNet1D", saliha["m4_ref"]["history"], "-."),
            ("M3 + All Reg & Aug", saliha["all_reg_aug"]["history"], "-"),
        ],
        out_dir / "learning_curves_architectures.png",
        "Learning Curves Across Week-13 1D Architectures (Partition 0)",
    )

    # 2. Learning curves for E3 class-imbalance ablation
    plot_curves(
        [
            ("M1: VGG1D (Unweighted CE)", ahmad["e1_vgg1d_ce"]["history"], "-"),
            ("M1: VGG1D (Weighted CE)", ahmad["e3_vgg1d_weighted_ce"]["history"], "--"),
            ("M1: VGG1D (Focal Loss)", ahmad["e3_vgg1d_focal"]["history"], "-."),
        ],
        out_dir / "learning_curves_e3_imbalance.png",
        "Experiment E3: Class-Imbalance Loss Learning Curves (Partition 0)",
    )

    # 3. Overall Partition 0 Progression Bar Chart
    entries = [
        ("B1: MLP\n(Features)", halima_b1["test"]["macro_f1"], None, None, "#718096"),
        ("B2: Plain\n1D CNN", halima_b2["test"]["macro_f1"], None, None, "#4a5568"),
        ("M1: 1D\nVGG", ahmad["e1_vgg1d_ce"]["test_metrics"]["macro_f1"],
         ahmad["e1_vgg1d_ce"]["test_bootstrap_ci"]["macro_f1"]["ci_low"],
         ahmad["e1_vgg1d_ce"]["test_bootstrap_ci"]["macro_f1"]["ci_high"], "#3182ce"),
        ("M2: 1D\nInception", ahmad["e1_inception1d_ce"]["test_metrics"]["macro_f1"],
         ahmad["e1_inception1d_ce"]["test_bootstrap_ci"]["macro_f1"]["ci_low"],
         ahmad["e1_inception1d_ce"]["test_bootstrap_ci"]["macro_f1"]["ci_high"], "#319795"),
        ("M3: 1D\nResNet", saliha["ref"]["test_metrics"]["macro_f1"],
         saliha["ref"]["test_bootstrap_ci"]["macro_f1"]["ci_low"],
         saliha["ref"]["test_bootstrap_ci"]["macro_f1"]["ci_high"], "#2b6cb0"),
        ("M4: Dilated\nResNet", saliha["m4_ref"]["test_metrics"]["macro_f1"],
         saliha["m4_ref"]["test_bootstrap_ci"]["macro_f1"]["ci_low"],
         saliha["m4_ref"]["test_bootstrap_ci"]["macro_f1"]["ci_high"], "#805ad5"),
        ("M3 + All\nReg & Aug", saliha["all_reg_aug"]["test_metrics"]["macro_f1"],
         saliha["all_reg_aug"]["test_bootstrap_ci"]["macro_f1"]["ci_low"],
         saliha["all_reg_aug"]["test_bootstrap_ci"]["macro_f1"]["ci_high"], "#2f855a"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(entries))
    vals = [e[1] for e in entries]
    colors = [e[4] for e in entries]
    bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="#1a202c", alpha=0.9)

    for i, (_, v, lo, hi, _) in enumerate(entries):
        if lo is not None and hi is not None:
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="black", elinewidth=1.3, capsize=4)
        ax.text(i, (hi if hi is not None else v) + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=9)
    ax.set_ylabel("Test Macro-F1 (Patient-Disjoint p0)")
    ax.set_ylim(0.0, 0.68)
    ax.set_title("Controlled Model Progression on VitalDB 6-Class Arrhythmia (Partition 0)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "model_progression_p0.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Generated all 3 comparison figures in", out_dir)


if __name__ == "__main__":
    main()
