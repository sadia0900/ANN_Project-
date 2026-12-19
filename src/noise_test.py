"""Steps 33-36: E8 noise stress test. Evaluates TRAINED models (patient-disjoint, 3 partitions) on the
TEST patients' windows after adding Gaussian noise at fixed SNRs, and on the dataset's real
low-quality windows. Noise is added to test windows only; no model is retrained.

  python -m src.noise_test                    (B1 and B2)
  python -m src.noise_test --models b2 --partitions 0

Outputs: results/e8_results.csv (every number), results/e8_summary.csv, results/e8_curve.png

To add a teammate's model: write a predictor factory like b2_predictor (takes a partition k, returns a
function that maps RAW windows (N,5000) -> predicted class ids) and register it in PREDICTORS.
"""
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, balanced_accuracy_score

from src.config import PROC_DIR, SPLIT_DIR, ROOT, MAIN_CLASSES, SEED
from src.make_splits import TAG
from src.handcrafted_features import FEATURES, window_features
from src.train_mlp import MLP
from src.train_cnn import PlainCNN

RES = ROOT / 'results'
SNRS = [20, 10, 5, 0]                    # dB, as in the proposal
NAMES = {'b1': 'B1 MLP (features)', 'b2': 'B2 plain CNN (raw)'}


def add_noise(X, snr_db, rng):
    """White Gaussian noise so that signal_power / noise_power = 10^(snr/10) in every window."""
    Xc = X - X.mean(1, keepdims=True)
    p_signal = (Xc ** 2).mean(1, keepdims=True)
    return X + rng.normal(size=X.shape) * np.sqrt(p_signal / 10 ** (snr_db / 10))


def _feat_chunk(X):
    import warnings
    warnings.filterwarnings('ignore')
    return [window_features(np.asarray(x, dtype=np.float64)) for x in X]


def b1_predictor(k):
    """MLP on handcrafted features: features are recomputed on the noisy window, then scaled with the
    TRAIN statistics stored in the checkpoint."""
    ck = torch.load(RES / 'checkpoints' / f'b1_patient_p{k}.pt', map_location='cpu', weights_only=False)
    model = MLP(len(FEATURES))
    model.load_state_dict(ck['state'])
    model.eval()
    med, mu, sd = ck['med'], ck['mu'], ck['sd']

    def predict(X):
        chunks = np.array_split(np.arange(len(X)), max(1, len(X) // 200))
        res = Parallel(n_jobs=-1)(delayed(_feat_chunk)(X[c]) for c in chunks)
        F = pd.DataFrame([r for ch in res for r in ch], columns=FEATURES).to_numpy(float)
        F[~np.isfinite(F)] = np.nan
        r, c = np.where(np.isnan(F))
        F[r, c] = med[c]
        Z = np.clip((F - mu) / sd, -8, 8).astype(np.float32)
        with torch.no_grad():
            return model(torch.from_numpy(Z)).argmax(1).numpy()
    return predict


def b2_predictor(k):
    """Plain CNN: the noisy raw window is z-scored per window, exactly as in training."""
    model = PlainCNN()
    model.load_state_dict(torch.load(RES / 'checkpoints' / f'b2_patient_p{k}.pt', map_location='cpu'))
    model.eval()

    def predict(X):
        Z = X - X.mean(1, keepdims=True)
        Z = Z / (Z.std(1, keepdims=True) + 1e-6)
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 512):
                xb = torch.from_numpy(Z[i:i + 512, None, :].astype(np.float32))
                out.append(model(xb).argmax(1).numpy())
        return np.concatenate(out)
    return predict


PREDICTORS = {'b1': b1_predictor, 'b2': b2_predictor}


def score(y, pred):
    labs = np.unique(y)                  # classes that actually occur in this evaluation set
    return (float(f1_score(y, pred, labels=labs, average='macro', zero_division=0)),
            float(balanced_accuracy_score(y, pred)))


def robustness(snrs, f1s):
    """Area under the macro-F1 vs SNR curve over 0-20 dB, divided by 20 (= mean macro-F1 over that range)."""
    order = np.argsort(snrs)
    x, y = np.asarray(snrs)[order], np.asarray(f1s)[order]
    return float(np.sum((y[:-1] + y[1:]) / 2 * np.diff(x)) / (x[-1] - x[0]))


def main(models, partitions):
    meta = pd.read_csv(PROC_DIR / f'{TAG}_meta.csv')
    Xall = np.load(PROC_DIR / f'{TAG}_X.npy', mmap_mode='r')
    cls = {c: i for i, c in enumerate(MAIN_CLASSES)}
    rows = []
    for k in partitions:
        sp = pd.read_csv(SPLIT_DIR / f'patient_p{k}.csv')
        d = meta[meta.case_id.isin(set(sp[sp.split == 'test'].case_id))]
        clean = d[d.main_task].sort_values('window_id')
        real = d[(d.quality == 'bad_quality') & d.label.isin(MAIN_CLASSES)].sort_values('window_id')
        Xc = np.asarray(Xall[clean.window_id.to_numpy()], dtype=np.float32)
        yc = clean.label.map(cls).to_numpy()
        Xr = np.asarray(Xall[real.window_id.to_numpy()], dtype=np.float32)
        yr = real.label.map(cls).to_numpy()
        preds = {m: PREDICTORS[m](k) for m in models}
        print(f'\npartition {k}: {len(clean)} clean test windows, {len(real)} real low-quality windows')

        conditions = [('clean', None)] + [(f'snr_{s}', s) for s in SNRS]
        for name, snr in conditions:
            rng = np.random.default_rng(SEED + 1000 * k + (0 if snr is None else snr))
            X = Xc if snr is None else add_noise(Xc, snr, rng).astype(np.float32)
            for m in models:
                f1, ba = score(yc, preds[m](X))
                rows.append(dict(model=NAMES.get(m, m), partition=k, condition=name,
                                 snr_db=np.nan if snr is None else snr, macro_f1=f1, balanced_acc=ba, n=len(yc)))
                print(f'  {NAMES.get(m, m):22s} {name:8s} macro-F1 {f1:.3f}')
        if len(real):
            for m in models:
                f1, ba = score(yr, preds[m](Xr))
                rows.append(dict(model=NAMES.get(m, m), partition=k, condition='real_low_quality',
                                 snr_db=np.nan, macro_f1=f1, balanced_acc=ba, n=len(yr)))
                print(f'  {NAMES.get(m, m):22s} real low-quality windows macro-F1 {f1:.3f}')

    df = pd.DataFrame(rows)
    df.to_csv(RES / 'e8_results.csv', index=False)

    summ = []
    for model, g in df.groupby('model'):
        rob = []
        for k, gk in g.groupby('partition'):
            s = gk[gk.snr_db.notna()].sort_values('snr_db')
            rob.append(robustness(s.snr_db.to_numpy(), s.macro_f1.to_numpy()))
        row = dict(model=model, robustness_mean=np.mean(rob),
                   robustness_sd=np.std(rob, ddof=1) if len(rob) > 1 else np.nan)
        for cond in ['clean'] + [f'snr_{s}' for s in SNRS] + ['real_low_quality']:
            v = g[g.condition == cond].macro_f1
            row[cond] = v.mean() if len(v) else np.nan
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / 'e8_summary.csv', index=False)
    pd.set_option('display.width', 200)
    print('\n=== E8 summary: mean macro-F1 over partitions (robustness = mean macro-F1 across 0-20 dB) ===')
    print(summ.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs = [0, 5, 10, 20, 30]
    for model, g in df.groupby('model'):
        means, sds = [], []
        for s in [0, 5, 10, 20, None]:
            v = g[g.snr_db == s].macro_f1 if s is not None else g[g.condition == 'clean'].macro_f1
            means.append(v.mean())
            sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        ax.errorbar(xs, means, yerr=sds, marker='o', capsize=3, label=model)
    ax.set_xticks(xs)
    ax.set_xticklabels(['0', '5', '10', '20', 'clean'])
    ax.set_xlabel('signal-to-noise ratio (dB)')
    ax.set_ylabel('test macro-F1 (mean +- sd over partitions)')
    ax.set_title('E8: degradation under added Gaussian noise')
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / 'e8_curve.png', dpi=150)
    print('\nsaved results/e8_results.csv, e8_summary.csv, e8_curve.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['b1', 'b2'])
    ap.add_argument('--partitions', nargs='+', type=int, default=[0, 1, 2])
    a = ap.parse_args()
    main(a.models, a.partitions)
