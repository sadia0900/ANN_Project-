"""Steps 29-32: H1 analysis. Compares random window split (leaky) with patient-disjoint split.
Reads results/b1_*.json and results/b2_*.json (3 partitions each). Writes:
  results/h1_table.csv        mean +- sd, gap and relative drop per model and metric
  results/h1_per_class.csv    mean test recall per class, model and split
  results/h1_gap.png          figure for the report
Usage: python -m src.h1_analysis
Note: sd is the SAMPLE sd (ddof=1) over 3 partitions, so it is slightly larger than the
population sd printed by the training scripts.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import ROOT, MAIN_CLASSES

RES = ROOT / 'results'
MODELS = {'b1': 'B1: MLP (handcrafted features)', 'b2': 'B2: plain 1D CNN (raw ECG)'}
METRICS = {'macro_f1': 'Macro-F1', 'balanced_acc': 'Balanced accuracy'}


def load(model, split):
    runs = []
    for k in range(3):
        p = RES / f'{model}_{split}_p{k}.json'
        if p.exists():
            runs.append(json.loads(p.read_text()))
    return runs


def sd(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else float('nan')


def main():
    rows, cls_rows = [], []
    avail = {}
    for m, name in MODELS.items():
        pat, rnd = load(m, 'patient'), load(m, 'random')
        if not pat or not rnd:
            print(f'skipping {name}: missing results ({len(pat)} patient, {len(rnd)} random runs found)')
            continue
        avail[m] = (pat, rnd)
        for key, label in METRICS.items():
            a = np.array([r['test'][key] for r in pat])
            b = np.array([r['test'][key] for r in rnd])
            rows.append(dict(model=name, metric=label,
                             patient_mean=a.mean(), patient_sd=sd(a),
                             random_mean=b.mean(), random_sd=sd(b),
                             gap=b.mean() - a.mean(), relative_drop=(b.mean() - a.mean()) / b.mean(),
                             n_patient_runs=len(a), n_random_runs=len(b)))
        for split, runs in (('patient-disjoint', pat), ('random', rnd)):
            for c in MAIN_CLASSES:
                cls_rows.append(dict(model=name, split=split, label=c,
                                     recall=np.mean([r['test']['per_class'][c]['recall'] for r in runs])))
    if not rows:
        raise SystemExit('no results found in results/')
    table = pd.DataFrame(rows)
    table.to_csv(RES / 'h1_table.csv', index=False)
    per_class = pd.DataFrame(cls_rows).pivot_table(index='label', columns=['model', 'split'], values='recall')
    per_class = per_class.reindex(MAIN_CLASSES)
    per_class.to_csv(RES / 'h1_per_class.csv')

    pd.set_option('display.width', 200)
    print('\n=== H1: test performance, mean +- sd over partitions ===')
    for _, r in table.iterrows():
        print(f"{r.model:34s} {r.metric:17s} random {r.random_mean:.3f}+-{r.random_sd:.3f} | "
              f"patient-disjoint {r.patient_mean:.3f}+-{r.patient_sd:.3f} | "
              f"gap {r.gap:.3f} ({r.relative_drop:.0%} drop)")
    print('\n=== mean test recall per class ===')
    print(per_class.round(2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (key, label) in zip(axes, METRICS.items()):
        t = table[table.metric == label].reset_index(drop=True)
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.random_mean, 0.4, yerr=t.random_sd, capsize=4, label='random window split (leaky)', color='#c0504d')
        ax.bar(x + 0.2, t.patient_mean, 0.4, yerr=t.patient_sd, capsize=4, label='patient-disjoint split', color='#4f81bd')
        for i, r in t.iterrows():
            ax.text(i, max(r.random_mean, r.patient_mean) + 0.06, f'gap {r.gap:.2f}', ha='center', fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([m.split(':')[0] for m in t.model])
        ax.set_title(label)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('test score (mean +- sd over 3 partitions)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RES / 'h1_gap.png', dpi=150)
    print('\nsaved results/h1_table.csv, h1_per_class.csv, h1_gap.png')


if __name__ == '__main__':
    main()
