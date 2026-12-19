"""Steps 22-24: baseline B1 = MLP on handcrafted features.
  python -m src.train_mlp --split patient --partition all     (main protocol, 3 partitions)
  python -m src.train_mlp --split random  --partition all     (leaky reference for H1)
  python -m src.train_mlp --split patient --partition 0       (single partition)

Setup (from the proposal): 64-32 hidden units, ReLU, dropout, Adam lr 1e-3, UNWEIGHTED cross-entropy,
early stopping on validation macro-F1. The test set is evaluated once, after training has finished,
with the weights of the best validation epoch.
"""
import argparse
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)

from src.config import PROC_DIR, SPLIT_DIR, ROOT, MAIN_CLASSES, SEED
from src.handcrafted_features import FEATURES
from src.make_splits import TAG

RESULTS = ROOT / 'results'
LABELS = list(range(len(MAIN_CLASSES)))


def load_data(split_kind, k):
    """Main-task windows + features + the locked split assignment."""
    meta = pd.read_csv(PROC_DIR / f'{TAG}_meta.csv')
    feats = pd.read_csv(PROC_DIR / f'{TAG}_features.csv')
    df = meta[meta.main_task].merge(feats, on='window_id')
    if split_kind == 'patient':
        df = df.merge(pd.read_csv(SPLIT_DIR / f'patient_p{k}.csv'), on='case_id')
    else:
        df = df.merge(pd.read_csv(SPLIT_DIR / f'random_window_p{k}.csv'), on='window_id')
    df['y'] = df.label.map({c: i for i, c in enumerate(MAIN_CLASSES)})
    return df


def prepare(df):
    """Impute + standardise using TRAIN statistics only (no information flows from val/test)."""
    Xtr = df[df.split == 'train'][FEATURES].to_numpy(float)
    Xtr[~np.isfinite(Xtr)] = np.nan
    med = np.nanmedian(Xtr, axis=0)

    def impute(X):
        X = X.copy()
        X[~np.isfinite(X)] = np.nan
        r, c = np.where(np.isnan(X))
        X[r, c] = med[c]
        return X

    Xtr_i = impute(Xtr)
    mu, sd = Xtr_i.mean(0), Xtr_i.std(0) + 1e-8

    def tf(X):                                       # clip: a few extreme outliers would dominate otherwise
        return np.clip((impute(X) - mu) / sd, -8, 8).astype(np.float32)

    out = {}
    for s in ['train', 'val', 'test']:
        d = df[df.split == s]
        out[s] = (tf(d[FEATURES].to_numpy(float)), d.y.to_numpy(np.int64), d.window_id.to_numpy())
    return out, dict(med=med, mu=mu, sd=sd)


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    return dict(
        macro_f1=float(f1_score(y, pred, average='macro', labels=LABELS, zero_division=0)),
        balanced_acc=float(balanced_accuracy_score(y, pred)),
        per_class={c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]))
                   for i, c in enumerate(MAIN_CLASSES)},
        confusion=confusion_matrix(y, pred, labels=LABELS).tolist())


class MLP(nn.Module):
    def __init__(self, d_in, n_out=len(MAIN_CLASSES), p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(32, n_out))

    def forward(self, x):
        return self.net(x)


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1).numpy()


def run(split_kind, k, seed, max_epochs=100, patience=10, lr=1e-3, batch=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data, scaler = prepare(load_data(split_kind, k))
    Xtr, ytr, _ = data['train']
    Xva, yva, _ = data['val']
    model = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()                  # unweighted on purpose (class weighting is experiment H3)
    gen = torch.Generator().manual_seed(seed)

    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).numpy()
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx]))
            loss.backward()
            opt.step()
        f1 = f1_score(yva, predict_proba(model, Xva).argmax(1), average='macro',
                      labels=LABELS, zero_division=0)
        if f1 > best_f1:
            best_f1, best_state, best_epoch, wait = f1, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)

    res = dict(model='B1_MLP', split=split_kind, partition=k, seed=seed, best_epoch=best_epoch,
               n_params=sum(p.numel() for p in model.parameters()),
               n_train=len(Xtr), n_val=len(Xva), n_test=len(data['test'][1]))
    (RESULTS / 'preds').mkdir(parents=True, exist_ok=True)
    (RESULTS / 'checkpoints').mkdir(parents=True, exist_ok=True)
    for s in ['val', 'test']:                        # test touched once, after training is finished
        X, y, wid = data[s]
        proba = predict_proba(model, X)
        res[s] = metrics(y, proba.argmax(1))
        pred_df = pd.DataFrame(proba, columns=[f'p_{i}' for i in LABELS])
        pred_df.insert(0, 'y_pred', proba.argmax(1))
        pred_df.insert(0, 'y_true', y)
        pred_df.insert(0, 'window_id', wid)
        pred_df.to_csv(RESULTS / 'preds' / f'b1_{split_kind}_p{k}_{s}.csv', index=False)
    (RESULTS / f'b1_{split_kind}_p{k}.json').write_text(json.dumps(res, indent=2))
    torch.save(dict(state=model.state_dict(), **scaler),
               RESULTS / 'checkpoints' / f'b1_{split_kind}_p{k}.pt')
    return res


def show(res):
    print(f"\n[{res['split']} p{res['partition']}] epoch {res['best_epoch']} | params {res['n_params']} "
          f"| train/val/test windows {res['n_train']}/{res['n_val']}/{res['n_test']}")
    for s in ['val', 'test']:
        print(f"  {s}: macro-F1 {res[s]['macro_f1']:.3f} | balanced acc {res[s]['balanced_acc']:.3f}")
    print('  test recall per class:',
          {c[:12]: round(v['recall'], 2) for c, v in res['test']['per_class'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['patient', 'random'], default='patient')
    ap.add_argument('--partition', default='all')
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    parts = range(3) if a.partition == 'all' else [int(a.partition)]
    all_res = []
    for k in parts:
        r = run(a.split, k, a.seed)
        show(r)
        all_res.append(r)
    if len(all_res) > 1:
        for s in ['val', 'test']:
            f1 = [r[s]['macro_f1'] for r in all_res]
            ba = [r[s]['balanced_acc'] for r in all_res]
            print(f"\n{a.split} {s}: macro-F1 {np.mean(f1):.3f} +- {np.std(f1):.3f} | "
                  f"balanced acc {np.mean(ba):.3f} +- {np.std(ba):.3f}")
