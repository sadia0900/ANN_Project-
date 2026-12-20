# Saliha Waqas (`514254`): Module Guide

Branch `saliha-waqas`. Scope: **M3** 1D ResNet, **M4** mixed dilated 1D ResNet, **E4 / H4** regularization and augmentation
ablation, **E5** error and signal-quality analysis, and saliency checks against the QRS complexes.

Everything here uses the shared data protocol from Sadia Halima (`src/preprocess.py`, `src/make_splits.py`) and the shared
metrics from Sadia Ahmad (`src/evaluation/`). I do not create my own splits or metrics.

## Files I own

| File | What it does |
| :--- | :--- |
| `src/windows_loader.py` | Reads Halima's `w10_s10_X.npy` / `_meta.csv` and the locked `splits/patient_p{k}.csv`. Checks that window `i` is row `i`, that splits are patient-disjoint, and that only main-task windows are used. |
| `src/models/resnet1d.py` | `ResBlock1D` (identity shortcut, or 1×1 projection when shape changes), `ResNet1D`, `resnet1d_m3` (dilation 1), `resnet1d_m4` (dilation 1→2→3). |
| `src/augment/waveform_aug.py` | Time shift (zero-padded), amplitude scaling, SNR-calibrated noise injection, and `random_augment`. |
| `src/train_resnet.py` | Trains one named run from `configs/h4_ablation.json`. Unweighted CE, Adam 1e-3, early stopping on val Macro-F1, one test evaluation. Writes `metrics.json`, `best_model.pt`, `test_predictions.npz`. |
| `configs/h4_ablation.json` | The 10 H4 runs. Each changes one factor against `ref` (M3, no regularization). |
| `src/explain/saliency.py` | `integrated_gradients` (trapezoid rule, chunked), `occlusion_map`, `qrs_enrichment`. |
| `src/analysis/error_analysis.py` | Beat times from annotation files, conversion to window samples, the ±100 ms QRS mask, confusion tables, error rates. |
| `src/analysis/run_analysis.py` | E5 driver: confusion, errors by beat count and by patient, quality-group confidence, and the saliency check. |
| `tests/test_saliha_waqas.py` | 16 tests, including an end-to-end run on fake data in Halima's file format. |

## Decisions I made (say these in the viva)

1. **Global normalization, not per-window z-score.** Per-window z-scoring removes amplitude, so the amplitude-scaling
   augmentation in H4 would have no effect. I divide by a mean and std estimated from 2,000 *training* windows. Ahmad's
   `ECGWindowDataset` uses per-window z-scoring. **This must be agreed with the team**, because if M1/M2 use z-scoring,
   the E4 numbers are not directly comparable with them.
2. **Augmentation before normalization.** Shift, scale and noise act on raw amplitude. Training windows only.
3. **Zero-padded time shift, not `torch.roll`.** A circular roll joins the end of the window to its start and creates a
   fake discontinuity.
4. **Dilation 1→2→3 per stage, with kernel 5.** Small dilations give multi-beat context without skipping samples
   (no gridding artifacts). Padding is set so the length is unchanged at stride 1.
5. **R-peak reference from annotations.** Beat times in the annotation files are R-peak times (Halima's `check_alignment.py`
   confirmed this). I use them for the QRS check, so no detector is needed. **P waves are not annotated**, so the
   P-wave part of the clinical check cannot be done from these files. I say this as a limitation.
6. **Confidence on bad signal, not accuracy.** Windows with bad quality, noise or unclassifiable labels are never trained
   on and have no true class. For them I report the max-softmax confidence and the predicted-class mix.
7. **Integrated Gradients completeness is tested.** The attributions must sum to approximately `logit(x) − logit(0)`.
   This checks that the implementation is correct.
8. **`QRS enrichment`:** the share of the top 5% most salient samples that fall within ±100 ms of a beat, divided by the
   share of all samples that fall there. Above 1 means the model attends to the QRS. About 1 means no preference.

## How to run (after data is on disk)

```bash
# 1. Make sure the team's preprocessing and splits exist (Halima's steps)
python -m src.preprocess --win 10 --stride 10
python -m src.make_splits          # only once; splits are locked

# 2. My ablation. Start with the reference model, then the rest.
python -m src.train_resnet --run ref --partition 0
python -m src.train_resnet --run m4_ref --partition 0
python -m src.train_resnet --run all --partition 0    # all 10 H4 runs

# 3. E5 and saliency, on the reference run (choose the best model by val Macro-F1)
python -m src.analysis.run_analysis --run-dir results/saliha_waqas/ref_p0

# 4. Tests
python -m pytest -q tests/test_saliha_waqas.py
```

Use `--partition 1` and `--partition 2` for the other two case partitions, so results can be reported over three splits.
Use `--split-kind random` only for the H1 leakage reference, and never for the main results.

## What goes into git and what stays local

- Commit: `src/`, `configs/`, `tests/`, `docs/`, and the CSV/JSON/PNG outputs in `results/saliha_waqas/`.
- Do not commit: `best_model.pt` (already in `.gitignore` via `*.pt`) and the raw `data/`.
- `test_predictions.npz` is small, but it is not in `.gitignore`. Commit it only if the team wants the predictions in git.

## Dependencies on teammates

- **Halima:** `w10_s10_X.npy`, `w10_s10_meta.csv`, `splits/patient_p{k}.csv`, `data/raw/Annotation_Files/`.
- **Ahmad:** `src/evaluation/` (`compute_classification_metrics`, `patient_bootstrap_ci`). This must be on `main` before my
  branch can run. Until then my tests will fail with an ImportError.
- **Ahmad's `src/data/dataset.py`** expects a single `.npz` file and JSON splits, which does not match Halima's output.
  I do not use it. Ahmad's default class names (`Normal_Sinus`, `AV_Block`, ...) also do not match the six classes in
  `src/config.py`. This should be raised with the team.

## Known gaps

- Results are only as good as the data run. I tested with fake data in Halima's format, not the real VitalDB windows.
- Saliency uses 20 windows per class by default, which is small. Increase `--n-per-class` for the final report.
- The optional ResNet + BiLSTM tier is not included.
- AI assistance was used to write this code. Disclose this in the report, as `PROJECT_CONTEXT.md` requires.
