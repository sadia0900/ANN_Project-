"""Steps 25-28: baseline B2 = plain 3-block 1D CNN on the RAW ECG window (per-window z-score).
  python -m src.train_cnn --split patient --partition 0 --max_epochs 2     (timing test)
  python -m src.train_cnn --split patient --partition all                  (main protocol)
  python -m src.train_cnn --split random  --partition all                  (leaky reference for H1)

Architecture (kernel 7, filters 32/64/128 as in the proposal, but NO skip connections / dropout / tricks):
  [Conv1d k=7 -> BatchNorm -> ReLU -> MaxPool(4)] x 3 -> global average pool -> Linear(128, 6)
Training: random init, Adam 1e-3, UNWEIGHTED cross-entropy, early stopping on validation macro-F1.
The test set is evaluated once, after training, with the weights of the best validation epoch.
"""
import argparse
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.config import PROC_DIR, SPLIT_DIR, MAIN_CLASSES, SEED
from src.make_splits import TAG
from src.train_mlp import metrics, show, LABELS, RESULTS


def load_windows(split_kind, k):
    """Main-task windows of each split as (N,1,5000) float32, z-scored per window."""
    meta = pd.read_csv(PROC_DIR / f'{TAG}_meta.csv')
    df = meta[meta.main_task]
    if split_kind == 'patient':
        df = df.merge(pd.read_csv(SPLIT_DIR / f'patient_p{k}.csv'), on='case_id')
    else:
        df = df.merge(pd.read_csv(SPLIT_DIR / f'random_window_p{k}.csv'), on='window_id')
    df['y'] = df.label.map({c: i for i, c in enumerate(MAIN_CLASSES)})
    X = np.load(PROC_DIR / f'{TAG}_X.npy', mmap_mode='r')      # row i of X == window_id i
    out = {}
    for s in ['train', 'val', 'test']:
        d = df[df.split == s].sort_values('window_id')
        ids = d.window_id.to_numpy()
        x = np.asarray(X[ids], dtype=np.float32)
        x -= x.mean(1, keepdims=True)                           # per-window normalisation
        x /= (x.std(1, keepdims=True) + 1e-6)
        out[s] = (x[:, None, :], d.y.to_numpy(np.int64), ids)
    return out


class PlainCNN(nn.Module):
    def __init__(self, n_out=len(MAIN_CLASSES), channels=(32, 64, 128), k=7, pool=4):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c),
                       nn.ReLU(), nn.MaxPool1d(pool)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, n_out)

    def forward(self, x):
        return self.head(self.features(x).mean(-1))             # global average pooling over time


def predict_proba(model, X, device, batch=512):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            outs.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(outs)


def run(split_kind, k, seed, device, max_epochs, patience, batch, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_windows(split_kind, k)
    Xtr, ytr, _ = data['train']
    Xva, yva, _ = data['val']
    model = PlainCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()                             # unweighted on purpose (H3 tests weighting)
    gen = torch.Generator().manual_seed(seed)

    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(max_epochs):
        te = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).numpy()
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = np.sort(perm[i:i + batch])
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        f1 = f1_score(yva, predict_proba(model, Xva, device).argmax(1), average='macro',
                      labels=LABELS, zero_division=0)
        print(f'  epoch {epoch:3d} | train loss {total / len(Xtr):.4f} | val macro-F1 {f1:.3f} '
              f'| {time.time() - te:.0f}s', flush=True)
        if f1 > best_f1:
            best_f1, best_state, best_epoch, wait = f1, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                print('  early stopping')
                break
    model.load_state_dict(best_state)

    res = dict(model='B2_PlainCNN', split=split_kind, partition=k, seed=seed, best_epoch=best_epoch,
               n_params=n_params, n_train=len(Xtr), n_val=len(Xva), n_test=len(data['test'][1]),
               epochs_run=epoch + 1, train_seconds=round(time.time() - t0), device=str(device))
    (RESULTS / 'preds').mkdir(parents=True, exist_ok=True)
    (RESULTS / 'checkpoints').mkdir(parents=True, exist_ok=True)
    for s in ['val', 'test']:                                   # test touched once, after training is done
        X, y, wid = data[s]
        proba = predict_proba(model, X, device)
        res[s] = metrics(y, proba.argmax(1))
        pred_df = pd.DataFrame(proba, columns=[f'p_{i}' for i in LABELS])
        pred_df.insert(0, 'y_pred', proba.argmax(1))
        pred_df.insert(0, 'y_true', y)
        pred_df.insert(0, 'window_id', wid)
        pred_df.to_csv(RESULTS / 'preds' / f'b2_{split_kind}_p{k}_{s}.csv', index=False)
    (RESULTS / f'b2_{split_kind}_p{k}.json').write_text(json.dumps(res, indent=2))
    torch.save(model.state_dict(), RESULTS / 'checkpoints' / f'b2_{split_kind}_p{k}.pt')
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['patient', 'random'], default='patient')
    ap.add_argument('--partition', default='all')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--max_epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    device = torch.device('cuda' if (a.device == 'auto' and torch.cuda.is_available())
                          else ('cpu' if a.device == 'auto' else a.device))
    print('device:', device)
    parts = range(3) if a.partition == 'all' else [int(a.partition)]
    all_res = []
    for k in parts:
        r = run(a.split, k, a.seed, device, a.max_epochs, a.patience, a.batch)
        show(r)
        print(f"  trained {r['epochs_run']} epochs in {r['train_seconds']}s")
        all_res.append(r)
    if len(all_res) > 1:
        for s in ['val', 'test']:
            f1 = [r[s]['macro_f1'] for r in all_res]
            ba = [r[s]['balanced_acc'] for r in all_res]
            print(f"\n{a.split} {s}: macro-F1 {np.mean(f1):.3f} +- {np.std(f1):.3f} | "
                  f"balanced acc {np.mean(ba):.3f} +- {np.std(ba):.3f}")
