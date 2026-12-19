"""Train M3 or M4 on the locked patient-disjoint splits, and run the H4 regularization and augmentation ablation (E4).

Each run is a named entry in configs/h4_ablation.json. Every run is trained with
  * unweighted cross-entropy (the team baseline, so my numbers are comparable with B2/M1/M2)
  * Adam, learning rate 1e-3 (the team setting)
  * early stopping on validation Macro-F1, patience 7
  * the test set evaluated ONCE, with the best validation checkpoint

Usage (from the repo root):
  python -m src.train_resnet --run ref --partition 0
  python -m src.train_resnet --run all --partition 0          # every run in the config file
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import MAIN_CLASSES, SEED, ROOT
from src.windows_loader import (load_windows, labels_for, split_indices,
                                global_norm_stats, WindowDataset)
from src.augment import random_augment
from src.models import build_model
from src.evaluation import compute_classification_metrics, patient_bootstrap_ci

CONFIG_PATH = ROOT / 'configs' / 'h4_ablation.json'
RESULTS_ROOT = ROOT / 'results' / 'saliha_waqas'

# Defaults. A run in the config file overrides only the keys it names.
DEFAULTS = dict(model='m3', dropout=0.0, weight_decay=0.0, shift=False, scale=False, noise=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_run_config(name: str) -> dict:
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        runs = json.load(f)['runs']
    if name not in runs:
        raise KeyError(f'run {name!r} not in {CONFIG_PATH.name}. Available: {sorted(runs)}')
    cfg = {**DEFAULTS, **runs[name]}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise KeyError(f'unknown keys in run {name!r}: {sorted(unknown)}')
    return cfg


@torch.no_grad()
def predict(model, loader, device):
    """Return softmax probabilities, labels, case_ids and window_ids for every window in the loader."""
    model.eval()
    P, Y, C, W = [], [], [], []
    for x, y, c, w in loader:
        P.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        Y.append(y.numpy())
        C.append(c.numpy())
        W.append(w.numpy())
    return (np.concatenate(P), np.concatenate(Y), np.concatenate(C), np.concatenate(W))


def train_run(name: str, partition: int, split_kind: str = 'patient', epochs: int = 30,
              batch_size: int = 32, lr: float = 1e-3, patience: int = 7, n_bootstrap: int = 1000,
              seed: int = SEED, device=None, out_root: Path = RESULTS_ROOT) -> dict:
    cfg = load_run_config(name)
    set_seed(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    W = load_windows()
    meta = W.meta
    y_all = labels_for(meta)
    cases_all = meta.case_id.to_numpy()
    splits = split_indices(split_kind, partition, meta)

    # Normalization statistics come from the training windows only.
    mu, sd = global_norm_stats(W.X, splits['train'])

    # Augmentation applies to training windows only.
    use_aug = cfg['shift'] or cfg['scale'] or cfg['noise']
    aug = (partial(random_augment, shift=cfg['shift'], scale=cfg['scale'], noise=cfg['noise'])
           if use_aug else None)

    def loader(split, shuffle, augment):
        ids = splits[split]
        ds = WindowDataset(W.X, ids, y_all[ids], cases_all[ids], mu, sd, augment=augment)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    train_loader = loader('train', True, aug)
    val_loader = loader('val', False, None)
    test_loader = loader('test', False, None)

    model = build_model(cfg['model'], dropout=cfg['dropout'], num_classes=len(MAIN_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()   # unweighted, team baseline (imbalance is studied separately in E3)
    # weight_decay in Adam is the usual L2 penalty added to the gradient.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y, _, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(y)
            n += len(y)

        vp, vy, _, _ = predict(model, val_loader, device)
        vm = compute_classification_metrics(vy, vp, class_names=MAIN_CLASSES)
        f1 = vm['macro_f1']
        history.append({'epoch': ep, 'train_loss': total / max(n, 1), 'val_macro_f1': f1,
                        'val_balanced_accuracy': vm['balanced_accuracy']})
        print(f'[{name} p{partition}] epoch {ep:2d} loss {total / max(n, 1):.4f} val Macro-F1 {f1:.4f}')

        if f1 > best_f1:
            best_f1, best_epoch, bad = f1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    tp, ty, tc, tw = predict(model, test_loader, device)           # the one-time test evaluation
    tm = compute_classification_metrics(ty, tp, class_names=MAIN_CLASSES)
    ci = patient_bootstrap_ci(ty, tp, tc, n_bootstrap=n_bootstrap, seed=seed)

    out = out_root / f'{name}_p{partition}'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / 'best_model.pt')                   # .pt is gitignored: stays local
    np.savez(out / 'test_predictions.npz', probs=tp, y=ty, case_ids=tc, window_ids=tw)

    result = {
        'run': name, 'partition': partition, 'split_kind': split_kind, 'config': cfg,
        'trainable_params': model.count_parameters(), 'best_epoch': best_epoch,
        'best_val_macro_f1': best_f1, 'test_metrics': tm, 'test_bootstrap_ci': ci,
        'norm': {'mu': mu, 'sd': sd}, 'seed': seed, 'history': history,
        'n_windows': {s: int(len(splits[s])) for s in splits},
        'seconds': round(time.time() - t0, 1),
    }
    with open(out / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'[{name} p{partition}] test Macro-F1 {tm["macro_f1"]:.4f} | '
          f'balanced acc {tm["balanced_accuracy"]:.4f} | saved to {out}')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train M3/M4 and run the H4 ablation (E4).')
    ap.add_argument('--run', required=True, help="run name in configs/h4_ablation.json, or 'all'")
    ap.add_argument('--partition', type=int, default=0)
    ap.add_argument('--split-kind', choices=['patient', 'random'], default='patient')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=7)
    ap.add_argument('--n-bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args(argv)

    if a.run == 'all':
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            names = list(json.load(f)['runs'])
    else:
        names = [a.run]
    for n in names:
        train_run(n, a.partition, split_kind=a.split_kind, epochs=a.epochs, batch_size=a.batch_size,
                  lr=a.lr, patience=a.patience, n_bootstrap=a.n_bootstrap, seed=a.seed)


if __name__ == '__main__':
    main()
