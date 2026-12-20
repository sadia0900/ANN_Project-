"""
Config-driven training loop.

Protocol (matches the proposal): Adam lr 1e-3, ReduceLROnPlateau, early stopping on
VALIDATION macro-F1. The test set is NOT touched here; evaluate it once at the end with
evaluate(model, test_loader, device) from the final checkpoint.

Data format expected (adapt load_split() when Sadia Halima's files are ready):
    X        float array (N, 5000)   raw windows
    y        int array   (N,)        class index 0..K-1
    case_id  array       (N,)        patient id (only needed for analysis, not for training)
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ------------------------------- data -------------------------------
class ECGWindowDataset(Dataset):
    def __init__(self, X, y, transform=None, normalise=True):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.transform = transform
        self.normalise = normalise

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].unsqueeze(0)                                   # (1, L)
        if self.normalise:                                           # per-window z-score
            x = (x - x.mean()) / (x.std() + 1e-8)
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[i]


def class_weights_from_labels(y, num_classes):
    """Inverse-frequency weights (normalised to mean 1) for class-weighted cross-entropy."""
    counts = np.bincount(y, minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


# ------------------------------ metrics ------------------------------
def macro_f1(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:          # class absent from both -> skip
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate(model, loader, device, num_classes=None):
    """Returns dict with loss, macro_f1, probs, preds, labels."""
    model.eval()
    probs, labels, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(F.cross_entropy(logits, y, reduction="sum").item())
        probs.append(F.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    preds = probs.argmax(1)
    k = num_classes or probs.shape[1]
    return {"loss": sum(losses) / len(labels), "macro_f1": macro_f1(labels, preds, k),
            "probs": probs, "preds": preds, "labels": labels}


# ------------------------------ training ------------------------------
DEFAULT_CFG = dict(
    lr=1e-3, weight_decay=0.0,      # weight_decay > 0 -> L2 (ablation runs C and D)
    epochs=60, patience=10, batch_size=64,
    loss="ce",                      # "ce" | "weighted_ce" | "focal"
    focal_gamma=2.0, seed=42, out_dir="runs/exp", num_workers=0,
)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(model, train_ds, val_ds, num_classes, cfg=None, y_train=None):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(train_ds, cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], drop_last=len(train_ds) > cfg["batch_size"])
    val_loader = DataLoader(val_ds, cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    if cfg["loss"] == "focal":
        criterion = FocalLoss(cfg["focal_gamma"])
    elif cfg["loss"] == "weighted_ce":
        labels = y_train if y_train is not None else train_ds.y.numpy()
        criterion = nn.CrossEntropyLoss(weight=class_weights_from_labels(labels, num_classes).to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    best_f1, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        tr_preds, tr_labels = [], []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y); n += len(y)
            tr_preds.append(logits.argmax(1).cpu()); tr_labels.append(y.cpu())

        train_f1 = macro_f1(torch.cat(tr_labels).numpy(), torch.cat(tr_preds).numpy(), num_classes)
        val = evaluate(model, val_loader, device, num_classes)
        sched.step(val["macro_f1"])

        rec = dict(epoch=epoch, train_loss=run_loss / n, train_f1=train_f1, val_loss=val["loss"],
                   val_f1=val["macro_f1"], gap=train_f1 - val["macro_f1"],     # generalisation gap (H4)
                   lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        history.append(rec)
        print(f"ep {epoch:03d} | train_loss {rec['train_loss']:.4f} | train_F1 {train_f1:.3f} | "
              f"val_F1 {val['macro_f1']:.3f} | gap {rec['gap']:+.3f} | lr {rec['lr']:.1e}")

        if val["macro_f1"] > best_f1:
            best_f1, bad = val["macro_f1"], 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, out / "best.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    json.dump({"cfg": cfg, "best_val_f1": best_f1, "history": history}, open(out / "history.json", "w"), indent=2)
    return model, history


def load_split(path):
    """Placeholder: adapt to Sadia Halima's split files. Example for an .npz with X, y, case_id."""
    d = np.load(path, allow_pickle=True)
    return d["X"], d["y"], d["case_id"]
