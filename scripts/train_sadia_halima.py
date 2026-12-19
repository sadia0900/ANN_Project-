"""Training & evaluation runner for Sadia Halima's CS320 tasks.

Covers:
- B1: MLPBaseline on 20 handcrafted ECG/HRV/spectral features (patient-disjoint)
- B2: Plain 3-Block 1D CNN (Common Suggested Baseline, randomly initialized, Adam 1e-3, <=20 epochs)
- E2 / H1: Random window-level split vs. Patient-disjoint split leakage quantification
- E8: Controlled SNR noise stress test (20, 10, 5, 0 dB) and degradation curve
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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
    compute_classification_metrics,
    patient_bootstrap_ci,
    save_confusion_matrix_plot,
)
from src.evaluation.noise_stress import evaluate_snr_stress_test, save_snr_degradation_plot
from src.features import FEATURE_NAMES, extract_window_ecg_features
from src.models.mlp_baseline import MLPBaseline
from src.models.plain_cnn1d import Plain1DCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_features_for_indices(raw_signals: np.ndarray, indices: np.ndarray, fs: int) -> np.ndarray:
    feats = np.empty((len(indices), len(FEATURE_NAMES)), dtype=np.float32)
    for j, idx in enumerate(indices):
        sig = np.asarray(raw_signals[int(idx)], dtype=np.float32)
        if sig.ndim == 2:
            sig = sig[0]
        feats[j] = extract_window_ecg_features(sig, fs=fs)
    return feats


def _make_datasets(bundle: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    labels = bundle["labels"]
    case_ids = bundle["case_ids"]
    splits = bundle["splits"]
    if bundle.get("protocol") == "halima":
        X_mem = bundle["X_memmap"]
        mu, sd = bundle["mu"], bundle["sd"]
        return (
            MemmapECGDataset(X_mem, splits["train"], labels, case_ids, mu=mu, sd=sd),
            MemmapECGDataset(X_mem, splits["val"], labels, case_ids, mu=mu, sd=sd),
            MemmapECGDataset(X_mem, splits["test"], labels, case_ids, mu=mu, sd=sd),
        )
    sigs = bundle["signals"]
    return (
        ECGWindowDataset(sigs[splits["train"]], labels[splits["train"]], case_ids[splits["train"]]),
        ECGWindowDataset(sigs[splits["val"]], labels[splits["val"]], case_ids[splits["val"]]),
        ECGWindowDataset(sigs[splits["test"]], labels[splits["test"]], case_ids[splits["test"]]),
    )


@torch.no_grad()
def _predict_cnn(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    model.eval()
    probs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    cases_list: List[Any] = []
    for x, y, cids in loader:
        logits = model(x.to(device))
        probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
        labels_list.append(y.numpy())
        cases_list.extend(cids.tolist() if isinstance(cids, torch.Tensor) else list(cids))
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0), cases_list


def run_mlp_baseline(
    bundle: Dict[str, Any],
    output_dir: Path,
    fs: int = 500,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_bootstrap: int = 1000,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Train and evaluate B1: MLPBaseline on handcrafted ECG features."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_sig = bundle["X_memmap"] if bundle.get("protocol") == "halima" else bundle["signals"]
    labels = bundle["labels"]
    case_ids = bundle["case_ids"]
    class_names = bundle["class_names"]
    splits = bundle["splits"]
    num_classes = len(class_names)

    f_tr = _extract_features_for_indices(raw_sig, splits["train"], fs=fs)
    f_va = _extract_features_for_indices(raw_sig, splits["val"], fs=fs)
    f_te = _extract_features_for_indices(raw_sig, splits["test"], fs=fs)

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(f_tr).astype(np.float32)
    x_va = scaler.transform(f_va).astype(np.float32)
    x_te = scaler.transform(f_te).astype(np.float32)

    y_tr, y_va, y_te = labels[splits["train"]], labels[splits["val"]], labels[splits["test"]]
    c_te = case_ids[splits["test"]]

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    model = MLPBaseline(in_features=len(FEATURE_NAMES), num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = F.softmax(model(torch.from_numpy(x_va).to(device)), dim=1).cpu().numpy()
        val_f1 = compute_classification_metrics(y_va, va_probs, class_names=class_names)["macro_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(
            f"[{run_name}] ep {epoch:02d}/{epochs} | val_macro_f1={val_f1:.4f} (best={best_val_f1:.4f})",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_probs = F.softmax(model(torch.from_numpy(x_te).to(device)), dim=1).cpu().numpy()

    test_metrics = compute_classification_metrics(y_te, te_probs, class_names=class_names)
    bootstrap_ci = patient_bootstrap_ci(y_te, te_probs, c_te, n_bootstrap=n_bootstrap, seed=seed)

    run_dir = output_dir / "b1_mlp_handcrafted"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "best_model.pt")
    cm_path = save_confusion_matrix_plot(
        test_metrics["confusion_matrix_counts"],
        test_metrics["confusion_matrix_normalized"],
        class_names=class_names,
        output_path=run_dir / "confusion_matrix.png",
        title="B1 MLP (Handcrafted Features) — Test Confusion Matrix",
    )
    return {
        "run_name": "b1_mlp_handcrafted",
        "model": "mlp_baseline",
        "feature_names": FEATURE_NAMES,
        "trainable_params": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "test_bootstrap_ci": bootstrap_ci,
        "artifacts": {"checkpoint": str(run_dir / "best_model.pt"), "confusion_matrix": str(cm_path)},
    }


def run_plain_cnn(
    run_name: str,
    bundle: Dict[str, Any],
    output_dir: Path,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_bootstrap: int = 1000,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[Dict[str, Any], Plain1DCNN]:
    """Train and evaluate B2: Plain 3-Block 1D CNN baseline."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = bundle["class_names"]
    num_classes = len(class_names)

    train_ds, val_ds, test_ds = _make_datasets(bundle)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = Plain1DCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, _ in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()

        va_probs, va_y, _ = _predict_cnn(model, val_loader, device)
        val_f1 = compute_classification_metrics(va_y, va_probs, class_names=class_names)["macro_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(
            f"[{run_name}] ep {epoch:02d}/{epochs} | val_macro_f1={val_f1:.4f} (best={best_val_f1:.4f})",
            flush=True,
        )

    model.load_state_dict(best_state)
    te_probs, te_y, te_cases = _predict_cnn(model, test_loader, device)
    test_metrics = compute_classification_metrics(te_y, te_probs, class_names=class_names)
    bootstrap_ci = patient_bootstrap_ci(te_y, te_probs, te_cases, n_bootstrap=n_bootstrap, seed=seed)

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
    summary = {
        "run_name": run_name,
        "model": "plain_cnn1d",
        "trainable_params": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "test_bootstrap_ci": bootstrap_ci,
        "artifacts": {"checkpoint": str(run_dir / "best_model.pt"), "confusion_matrix": str(cm_path)},
    }
    return summary, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sadia Halima's CS320 baselines (B1, B2) & E2/E8 experiments.")
    parser.add_argument("--protocol", choices=["halima", "npz"], default="halima")
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--data-npz", type=str, default=None)
    parser.add_argument("--splits-json", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default="results/sadia_halima")
    args = parser.parse_args()

    if args.smoke_test:
        pd_bundle = generate_synthetic_ecg_dataset(n_cases=30, windows_per_case=4, seq_len=1000, fs=100, seed=args.seed)
        # Synthetic random-split reference for smoke test
        from sklearn.model_selection import ShuffleSplit
        ss1 = ShuffleSplit(n_splits=1, test_size=0.30, random_state=args.seed)
        tr_i, tmp_i = next(ss1.split(np.arange(len(pd_bundle["labels"]))))
        ss2 = ShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed + 1)
        va_s, te_s = next(ss2.split(tmp_i))
        rand_bundle = {
            **pd_bundle,
            "splits": {"train": tr_i, "val": tmp_i[va_s], "test": tmp_i[te_s]},
        }
        fs = 100
    elif args.data_npz:
        pd_bundle = load_npz_dataset(args.data_npz, splits_json=args.splits_json, seed=args.seed)
        rand_bundle = pd_bundle
        fs = args.sample_rate
    else:
        pd_bundle = load_halima_dataset(partition=args.partition, split_kind="patient", seed=args.seed)
        rand_bundle = load_halima_dataset(partition=args.partition, split_kind="random", seed=args.seed)
        fs = args.sample_rate

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = min(args.epochs, 3) if args.smoke_test else args.epochs
    n_boot = min(args.n_bootstrap, 50) if args.smoke_test else args.n_bootstrap

    # B1: MLP Baseline (patient-disjoint)
    b1_res = run_mlp_baseline(
        pd_bundle, out_dir, fs=fs, epochs=epochs, batch_size=args.batch_size, lr=args.lr, n_bootstrap=n_boot, seed=args.seed
    )

    # B2: Plain 3-Block 1D CNN (patient-disjoint)
    b2_res, b2_model = run_plain_cnn(
        "b2_plain_cnn1d_patient_disjoint",
        pd_bundle, out_dir, epochs=epochs, batch_size=args.batch_size, lr=args.lr, n_bootstrap=n_boot, seed=args.seed,
    )

    # E2 / H1: Random window-level split vs. Patient-disjoint split
    e2_rand_res, _ = run_plain_cnn(
        "e2_plain_cnn1d_random_split",
        rand_bundle, out_dir, epochs=epochs, batch_size=args.batch_size, lr=args.lr, n_bootstrap=n_boot, seed=args.seed,
    )
    leakage_gap = {
        "macro_f1_random_minus_disjoint": e2_rand_res["test_metrics"]["macro_f1"] - b2_res["test_metrics"]["macro_f1"],
        "balanced_accuracy_random_minus_disjoint": e2_rand_res["test_metrics"]["balanced_accuracy"] - b2_res["test_metrics"]["balanced_accuracy"],
    }

    # E8: Noise stress test on B2 Plain 1D CNN
    test_ids = pd_bundle["splits"]["test"]
    if pd_bundle.get("protocol") == "halima":
        test_sig = np.asarray(pd_bundle["X_memmap"][test_ids], dtype=np.float32)
        mu, sd = pd_bundle["mu"], pd_bundle["sd"]
    else:
        test_sig = pd_bundle["signals"][test_ids]
        mu, sd = None, None

    e8_b2 = evaluate_snr_stress_test(
        b2_model,
        test_signals=test_sig,
        test_labels=pd_bundle["labels"][test_ids],
        class_names=pd_bundle["class_names"],
        mu=mu,
        sd=sd,
        snr_levels_db=(20.0, 10.0, 5.0, 0.0),
        batch_size=args.batch_size,
        seed=args.seed,
    )
    snr_plot = save_snr_degradation_plot(
        {"B2 Plain 1D CNN": e8_b2["snr_curve"]},
        output_path=out_dir / "e8_snr_degradation.png",
    )

    summary = {
        "runs": {
            "b1_mlp_handcrafted": b1_res,
            "b2_plain_cnn1d_patient_disjoint": b2_res,
            "e2_plain_cnn1d_random_split": e2_rand_res,
        },
        "e2_leakage_gap_h1": leakage_gap,
        "e8_noise_stress": {"b2_plain_cnn1d": e8_b2, "plot": str(snr_plot)},
    }
    summary_path = out_dir / "results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved Sadia Halima summary to {summary_path}")
    print(f"[B1 MLP] Macro-F1={b1_res['test_metrics']['macro_f1']:.4f} | BalAcc={b1_res['test_metrics']['balanced_accuracy']:.4f}")
    print(f"[B2 Plain CNN (Disjoint)] Macro-F1={b2_res['test_metrics']['macro_f1']:.4f} | BalAcc={b2_res['test_metrics']['balanced_accuracy']:.4f}")
    print(f"[E2 Random Split] Macro-F1={e2_rand_res['test_metrics']['macro_f1']:.4f} | Leakage Gap={leakage_gap['macro_f1_random_minus_disjoint']:+.4f}")
    print(f"[E8 Noise Stress] Clean={e8_b2['clean_macro_f1']:.4f} | DegArea={e8_b2['degradation_area_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
