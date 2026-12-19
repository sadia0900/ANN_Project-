"""E5 error and signal-quality analysis, and the saliency check against QRS complexes.

Input : results/saliha_waqas/<run>_p<k>/   (written by src.train_resnet)
Output: e5_confusion.csv, e5_error_by_nbeats.csv, e5_error_by_case.csv, e5_quality_groups.csv,
        (unless --skip-saliency) saliency_windows.csv, saliency_summary.csv, saliency_examples.png

Usage:
  python -m src.analysis.run_analysis --run-dir results/saliha_waqas/ref_p0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import MAIN_CLASSES, FS
from src.windows_loader import load_windows, WindowDataset
from src.models import build_model
from src.train_resnet import predict
from src.analysis.error_analysis import (load_beat_times, beat_sample_indices, beat_mask,
                                         confusion_table, error_rate_by)
from src.explain.saliency import integrated_gradients, occlusion_map, qrs_enrichment
from torch.utils.data import DataLoader

L = 5000


def load_trained(run_dir: Path):
    m = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
    model = build_model(m['config']['model'], dropout=m['config']['dropout'], num_classes=len(MAIN_CLASSES))
    model.load_state_dict(torch.load(run_dir / 'best_model.pt', map_location='cpu'))
    model.eval()
    return model, m


def quality_group_report(W, model, mu, sd, test_df, batch=64) -> pd.DataFrame:
    """Confidence and predicted-class mix for each signal-quality group.

    Windows from bad_quality, noise and unclassifiable groups are never trained on, and they are not
    main-task windows, so there is no true label. Confidence (max softmax) is the useful signal:
    a model that is less sure on bad signal is behaving sensibly.
    """
    meta = W.meta
    rows = []

    def run_group(name, ids):
        if len(ids) == 0:
            return
        ds = WindowDataset(W.X, ids, np.full(len(ids), -1), meta.case_id.to_numpy()[ids], mu, sd)
        P, _, _, _ = predict(model, DataLoader(ds, batch_size=batch), torch.device('cpu'))
        pred = P.argmax(1)
        counts = np.bincount(pred, minlength=len(MAIN_CLASSES))
        rows.append({'group': name, 'n_windows': int(len(ids)),
                     'mean_max_prob': float(P.max(1).mean()),
                     'most_common_predicted': MAIN_CLASSES[int(counts.argmax())],
                     'share_most_common': float(counts.max() / len(ids))})

    # Clean main-task windows: TEST set only, so the number is honest.
    rows.append({'group': 'clean_main_test', 'n_windows': int(len(test_df)),
                 'mean_max_prob': float(test_df.maxp.mean()),
                 'most_common_predicted': test_df.pred.map(lambda i: MAIN_CLASSES[i]).mode().iloc[0],
                 'share_most_common': float(test_df.pred.value_counts(normalize=True).iloc[0])})
    run_group('clean_excluded_class', meta.index[(meta.quality == 'clean') & (~meta.main_task)].to_numpy())
    for q in ['bad_quality', 'noise', 'unclassifiable']:
        run_group(q, meta.index[meta.quality == q].to_numpy())
    return pd.DataFrame(rows)


def saliency_report(W, model, mu, sd, df, n_per_class, steps):
    """For each class, explain the most confident correct windows and measure how much of the saliency sits near the beats."""
    meta = W.meta.set_index('window_id')
    rows, examples = [], {}
    for c, cname in enumerate(MAIN_CLASSES):
        sub = df[(df.y == c) & (df.pred == c)].sort_values('maxp', ascending=False).head(n_per_class)
        for _, r in sub.iterrows():
            wid = int(r.window_id)
            m = meta.loc[wid]
            beats = beat_sample_indices(load_beat_times(int(m.case_id)), float(m.start_sec))
            if len(beats) == 0:
                continue                       # no annotated beat in this window, so no QRS reference
            mask = beat_mask(beats, L)
            x_raw = np.asarray(W.X[wid], dtype=np.float32)
            x = torch.from_numpy((x_raw - mu) / sd).reshape(1, 1, L)
            ig = integrated_gradients(model, x, c, steps=steps).abs().reshape(-1).numpy()
            occ = np.abs(occlusion_map(model, x, c))
            e_ig = qrs_enrichment(ig, mask)
            e_oc = qrs_enrichment(occ, mask)
            rows.append({'class': cname, 'window_id': wid, 'case_id': int(m.case_id),
                         'prob': float(r.maxp), 'n_beats': int(len(beats)),
                         'ig_enrichment': e_ig['enrichment'], 'ig_top_in_qrs': e_ig['top_frac_in_qrs'],
                         'occ_enrichment': e_oc['enrichment'], 'occ_top_in_qrs': e_oc['top_frac_in_qrs'],
                         'qrs_fraction_of_window': e_ig['signal_frac_in_qrs']})
            if c not in examples:
                examples[c] = (x_raw, ig, mask, beats)
    return pd.DataFrame(rows), examples


def plot_examples(examples, out_path: Path):
    """One row per class: the normalized window, IG magnitude as a red fill, and the annotated R-peaks as green lines."""
    k = len(MAIN_CLASSES)
    fig, axes = plt.subplots(k, 1, figsize=(12, 1.9 * k), sharex=True)
    t = np.arange(L) / FS
    for c, ax in enumerate(np.atleast_1d(axes)):
        if c not in examples:
            ax.set_title(f'{MAIN_CLASSES[c]}: no example'); continue
        x_raw, ig, _, beats = examples[c]
        x = (x_raw - x_raw.mean()) / (x_raw.std() + 1e-6)
        ax.plot(t, x, color='black', lw=0.6)
        ax.fill_between(t, 0, ig / (ig.max() + 1e-12) * np.abs(x).max(), color='red', alpha=0.35)
        for b in beats:
            ax.axvline(b / FS, color='green', lw=0.8, alpha=0.6)
        ax.set_ylabel(MAIN_CLASSES[c][:14], fontsize=8)
    axes[-1].set_xlabel('time in window (s)')
    fig.suptitle('Saliency (red = |Integrated Gradients|) with annotated R-peaks (green)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description='E5 error analysis and saliency check.')
    ap.add_argument('--run-dir', required=True, type=Path)
    ap.add_argument('--n-per-class', type=int, default=20)
    ap.add_argument('--steps', type=int, default=50, help='Integrated Gradients steps')
    ap.add_argument('--skip-saliency', action='store_true')
    a = ap.parse_args(argv)
    out = a.run_dir
    W = load_windows()
    model, m = load_trained(out)
    mu, sd = m['norm']['mu'], m['norm']['sd']

    pred = np.load(out / 'test_predictions.npz')
    probs, y, cases, wids = pred['probs'], pred['y'], pred['case_ids'], pred['window_ids']
    df = pd.DataFrame({'window_id': wids, 'case_id': cases, 'y': y,
                       'pred': probs.argmax(1), 'maxp': probs.max(1)})
    df['correct'] = df.y == df.pred
    df = df.merge(W.meta[['window_id', 'n_beats']], on='window_id', how='left')

    # E5a: confusion matrix and error rates by beat count and by patient.
    confusion_table(df.y, df.pred, MAIN_CLASSES).to_csv(out / 'e5_confusion.csv')
    bins = pd.cut(df.n_beats, [3, 6, 9, 12, 1e9], labels=['4-6', '7-9', '10-12', '13+'])
    error_rate_by(df.assign(nbeats_bin=bins), 'nbeats_bin').to_csv(out / 'e5_error_by_nbeats.csv')
    error_rate_by(df, 'case_id', min_n=20).to_csv(out / 'e5_error_by_case.csv')

    # E5b: signal quality. Confidence on bad signal should be lower than on clean signal.
    quality_group_report(W, model, mu, sd, df).to_csv(out / 'e5_quality_groups.csv', index=False)
    print('E5 tables saved to', out)

    if a.skip_saliency:
        return
    wins, examples = saliency_report(W, model, mu, sd, df, a.n_per_class, a.steps)
    wins.to_csv(out / 'saliency_windows.csv', index=False)
    summary = wins.groupby('class').agg(
        n=('window_id', 'size'),
        ig_enrichment_mean=('ig_enrichment', 'mean'),
        occ_enrichment_mean=('occ_enrichment', 'mean'),
        ig_top_in_qrs=('ig_top_in_qrs', 'mean'),
        qrs_fraction_of_window=('qrs_fraction_of_window', 'mean'),
    ).reindex(MAIN_CLASSES)
    summary.to_csv(out / 'saliency_summary.csv')
    plot_examples(examples, out / 'saliency_examples.png')
    print(summary.round(3).to_string())
    print('saliency saved to', out)


if __name__ == '__main__':
    main()
