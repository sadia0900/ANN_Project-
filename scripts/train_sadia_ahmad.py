"""Training & evaluation runner for Sadia Ahmad's CS320 tasks.

Covers:
- E1: 1D VGG-Style CNN (M1) and 1D Inception CNN (M2) on patient-disjoint splits
- E3: Class-imbalance loss ablation (Unweighted CE, Class-Weighted CE, Focal Loss)
- E7: Expected Calibration Error (10-bin ECE), reliability diagrams, and
      post-hoc temperature scaling fitted strictly on validation patients.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ECGWindowDataset,
    MemmapECGDataset,
    generate_synthetic_ecg_dataset,
    load_halima_dataset,
    load_npz_dataset,
)
from src.evaluation import (
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    patient_bootstrap_ci,
    save_confusion_matrix_plot,
    save_reliability_diagram,
)
from src.losses import build_loss
from src.models import (
    Inception1DCNN,
    VGG1DCNN,
    compare_bottleneck_ops,
    compare_stacked_3x3_vs_large_kernel,
)


def set_seed(seed: int) -> None:
    """Fix all RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """Instantiate Sadia Ahmad's Week 13 class models from random initialization."""
    name = model_name.lower()
    if name == "vgg1d":
        return VGG1DCNN(num_classes=num_classes)
    if name == "inception1d":
        return Inception1DCNN(num_classes=num_classes)
    raise ValueError(f"Unsupported model '{model_name}'. Expected 'vgg1d' or 'inception1d'.")


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Any]]:
    """Run inference and return (logits, probs, labels, case_ids)."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_cases: List[Any] = []

    for x, y, cids in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy())
        if isinstance(cids, torch.Tensor):
            all_cases.extend(cids.tolist())
        else:
            all_cases.extend(list(cids))

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs_np = F.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    return logits_np, probs_np, labels_np, all_cases


def train_and_evaluate_run(
    run_name: str,
    model_name: str,
    loss_name: str,
    dataset_bundle: Dict[str, Any],
    output_dir: Path,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    patience: int = 7,
    n_bootstrap: int = 1000,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Train one controlled configuration, select best checkpoint on val Macro-F1, and evaluate once on test."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = dataset_bundle["labels"]
    case_ids = dataset_bundle["case_ids"]
    class_names = dataset_bundle["class_names"]
    splits = dataset_bundle["splits"]
    num_classes = len(class_names)

    if dataset_bundle.get("protocol") == "halima":
        X_mem = dataset_bundle["X_memmap"]
        mu, sd = dataset_bundle["mu"], dataset_bundle["sd"]
        train_ds = MemmapECGDataset(X_mem, splits["train"], labels, case_ids, mu=mu, sd=sd)
        val_ds = MemmapECGDataset(X_mem, splits["val"], labels, case_ids, mu=mu, sd=sd)
        test_ds = MemmapECGDataset(X_mem, splits["test"], labels, case_ids, mu=mu, sd=sd)
    else:
        signals = dataset_bundle["signals"]
        train_ds = ECGWindowDataset(signals[splits["train"]], labels[splits["train"]], case_ids[splits["train"]])
        val_ds = ECGWindowDataset(signals[splits["val"]], labels[splits["val"]], case_ids[splits["val"]])
        test_ds = ECGWindowDataset(signals[splits["test"]], labels[splits["test"]], case_ids[splits["test"]])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_name, num_classes=num_classes).to(device)
    criterion = build_loss(
        loss_name=loss_name,
        train_labels=labels[splits["train"]],
        num_classes=num_classes,
        gamma=2.0,
        weight_mode="inverse",
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        train_loss = running_loss / max(n_seen, 1)
        _, val_probs, val_y, _ = collect_predictions(model, val_loader, device)
        val_metrics = compute_classification_metrics(val_y, val_probs, class_names=class_names)
        val_f1 = val_metrics["macro_f1"]
        scheduler.step(val_f1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_f1,
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        print(
            f"[{run_name}] ep {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} (best={best_val_f1:.4f} @ ep {best_epoch})",
            flush=True,
        )
        if epochs_without_improve >= patience:
            print(f"[{run_name}] Early stopping at epoch {epoch}", flush=True)
            break

    # Restore best validation checkpoint and run ONE-TIME test evaluation
    model.load_state_dict(best_state)
    val_logits, val_probs, val_y, _ = collect_predictions(model, val_loader, device)
    test_logits, test_probs, test_y, test_cases = collect_predictions(model, test_loader, device)

    test_metrics = compute_classification_metrics(test_y, test_probs, class_names=class_names)
    bootstrap_cis = patient_bootstrap_ci(test_y, test_probs, test_cases, n_bootstrap=n_bootstrap, seed=seed)

    # E7 Calibration: fit temperature strictly on validation patients, evaluate once on test patients
    ece_before = compute_ece(test_y, test_probs, n_bins=10)
    scaler = TemperatureScaler(init_temperature=1.0)
    cal_fit = scaler.fit(val_logits, val_y)
    test_probs_cal = scaler.predict_probs(test_logits)
    ece_after = compute_ece(test_y, test_probs_cal, n_bins=10)

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "best_model.pt")

    cm_path = save_confusion_matrix_plot(
        test_metrics["confusion_matrix_counts"],
        test_metrics["confusion_matrix_normalized"],
        class_names=class_names,
        output_path=run_dir / "confusion_matrix.png",
        title=f"{run_name} — Test Confusion Matrix",
    )
    rel_path = save_reliability_diagram(
        ece_before=ece_before,
        ece_after=ece_after,
        temperature=cal_fit["temperature"],
        output_path=run_dir / "reliability_diagram.png",
        title=f"{run_name} — Calibration (E7)",
    )

    return {
        "run_name": run_name,
        "model": model_name,
        "loss": loss_name,
        "trainable_params": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "test_bootstrap_ci": bootstrap_cis,
        "calibration_e7": {
            "fit_summary": cal_fit,
            "test_ece_before": ece_before["ece"],
            "test_ece_after": ece_after["ece"],
            "test_mce_before": ece_before["mce"],
            "test_mce_after": ece_after["mce"],
        },
        "artifacts": {
            "checkpoint": str(run_dir / "best_model.pt"),
            "confusion_matrix": str(cm_path),
            "reliability_diagram": str(rel_path),
        },
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sadia Ahmad's CS320 ECG experiments (E1, E3, E7).")
    parser.add_argument("--protocol", choices=["halima", "npz"], default="halima", help="Team data protocol.")
    parser.add_argument("--partition", type=int, default=0, help="Locked partition index (0, 1, or 2) for halima protocol.")
    parser.add_argument("--split-kind", choices=["patient", "random"], default="patient")
    parser.add_argument("--experiment", choices=["e1", "e3", "e7", "all"], default="all")
    parser.add_argument("--model", choices=["vgg1d", "inception1d", "both"], default="both")
    parser.add_argument("--data-npz", type=str, default=None, help="Path to preprocessed VitalDB .npz dataset (if protocol=npz).")
    parser.add_argument("--splits-json", type=str, default=None, help="Optional patient-disjoint splits JSON (if protocol=npz).")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast offline verification on synthetic ECG data.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default="results/sadia_ahmad")
    args = parser.parse_args()

    if args.smoke_test:
        dataset_bundle = generate_synthetic_ecg_dataset(
            n_cases=30,
            windows_per_case=4,
            seq_len=1000,
            fs=100,
            seed=args.seed,
        )
    elif args.data_npz:
        dataset_bundle = load_npz_dataset(args.data_npz, splits_json=args.splits_json, seed=args.seed)
    elif args.protocol == "halima":
        dataset_bundle = load_halima_dataset(
            partition=args.partition,
            split_kind=args.split_kind,
            seed=args.seed,
        )
    else:
        raise SystemExit("Provide --protocol halima (with w10_s10_X.npy), --data-npz <path>, or --smoke-test.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = min(args.epochs, 3) if args.smoke_test else args.epochs
    n_boot = min(args.n_bootstrap, 50) if args.smoke_test else args.n_bootstrap

    models_to_run = ["vgg1d", "inception1d"] if args.model == "both" else [args.model]
    results: Dict[str, Any] = {
        "architecture_theory_checks": {
            "vgg_three_k3_vs_k7_c64": compare_stacked_3x3_vs_large_kernel(channels=64, large_kernel_size=7),
            "inception_1x1_bottleneck_c128": compare_bottleneck_ops(
                in_channels=128, seq_len=1250, bottleneck_channels=16, out_channels=32, kernel_size=5
            ),
        },
        "runs": {},
    }

    # E1 & E7: Architecture comparison (VGG-1D and Inception-1D) with unweighted CE + Calibration
    best_e1_model = models_to_run[0]
    best_e1_val_f1 = -1.0
    if args.experiment in ("e1", "e7", "all"):
        for m in models_to_run:
            run_id = f"e1_{m}_ce"
            res = train_and_evaluate_run(
                run_name=run_id,
                model_name=m,
                loss_name="ce",
                dataset_bundle=dataset_bundle,
                output_dir=out_dir,
                epochs=epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                n_bootstrap=n_boot,
                seed=args.seed,
            )
            results["runs"][run_id] = res
            if res["best_val_macro_f1"] > best_e1_val_f1:
                best_e1_val_f1 = res["best_val_macro_f1"]
                best_e1_model = m

    # E3: Class-imbalance ablation on the selected model (Unweighted CE vs Weighted CE vs Focal Loss)
    if args.experiment in ("e3", "all"):
        for loss_name in ("weighted_ce", "focal"):
            run_id = f"e3_{best_e1_model}_{loss_name}"
            res = train_and_evaluate_run(
                run_name=run_id,
                model_name=best_e1_model,
                loss_name=loss_name,
                dataset_bundle=dataset_bundle,
                output_dir=out_dir,
                epochs=epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                n_bootstrap=n_boot,
                seed=args.seed,
            )
            results["runs"][run_id] = res

    summary_path = out_dir / "results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Completed experiments. Summary saved to: {summary_path}")
    for run_id, r in results["runs"].items():
        tm = r["test_metrics"]
        cal = r["calibration_e7"]
        print(
            f"[{run_id}] params={r['trainable_params']:,} | "
            f"Macro-F1={tm['macro_f1']:.4f} | BalAcc={tm['balanced_accuracy']:.4f} | "
            f"ECE={cal['test_ece_before']:.4f}->{cal['test_ece_after']:.4f} (T={cal['fit_summary']['temperature']:.3f})"
        )


if __name__ == "__main__":
    main()
