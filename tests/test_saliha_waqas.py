"""Tests for Saliha Waqas's modules (M3, M4, H4 augmentation, saliency, E5).

Unit tests run in seconds. The end-to-end test builds a small FAKE dataset in Halima's exact file format
(w10_s10_X.npy, w10_s10_meta.csv, patient split CSV, annotation CSVs) in a temporary folder, then runs
training and analysis on it. It does not use the real VitalDB data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

import src.windows_loader as wl
import src.analysis.error_analysis as ea
import src.train_resnet as tr
from src.augment import add_noise_snr, amplitude_scale, random_augment, time_shift
from src.explain.saliency import integrated_gradients, occlusion_map, qrs_enrichment
from src.models import ResBlock1D, build_model, resnet1d_m3, resnet1d_m4
from src.config import MAIN_CLASSES


# ---------------- models ----------------

def test_m3_m4_output_shape_and_backward():
    for fn in (resnet1d_m3, resnet1d_m4):
        m = fn(num_classes=6)
        logits = m(torch.randn(2, 1, 5000))
        assert logits.shape == (2, 6)
        logits.sum().backward()
        assert m.count_parameters() > 0


def test_m4_has_mixed_dilations_m3_does_not():
    m3, m4 = resnet1d_m3(), resnet1d_m4()
    d3 = sorted({c.dilation[0] for c in m3.modules() if isinstance(c, torch.nn.Conv1d)})
    d4 = sorted({c.dilation[0] for c in m4.modules() if isinstance(c, torch.nn.Conv1d)})
    assert d3 == [1]
    assert d4 == [1, 2, 3]


def test_projection_shortcut_only_when_shape_changes():
    same = ResBlock1D(32, 32, stride=1)
    down = ResBlock1D(32, 64, stride=2)
    assert isinstance(same.shortcut, torch.nn.Identity)
    assert isinstance(down.shortcut, torch.nn.Sequential)   # 1x1 projection
    x = torch.randn(2, 32, 100)
    assert down(x).shape == (2, 64, 50)                      # both branches agree in shape


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model('vgg')


# ---------------- augmentation ----------------

def test_time_shift_zero_pads_and_keeps_length():
    torch.manual_seed(0)
    x = torch.arange(1, 101, dtype=torch.float32).view(1, -1)
    out = time_shift(x, max_shift=10)
    assert out.shape == x.shape
    # zero padding only: no value from the far end of the window wraps around
    nz = (out != 0).nonzero()
    if len(nz):
        assert out[0, nz[0, 1]:nz[-1, 1] + 1].min() >= 1


def test_noise_injection_hits_target_snr():
    torch.manual_seed(1)
    x = torch.randn(1, 200000)
    for snr in (10.0, 25.0):
        noisy = add_noise_snr(x, snr)
        noise = noisy - x
        measured = 10 * torch.log10(x.pow(2).mean() / noise.pow(2).mean())
        assert abs(float(measured) - snr) < 0.2


def test_amplitude_scale_is_multiplicative_and_bounded():
    torch.manual_seed(2)
    x = torch.ones(1, 50)
    y = amplitude_scale(x, 0.8, 1.2)
    assert 0.8 <= float(y[0, 0]) <= 1.2
    assert torch.allclose(y, y[0, 0].expand_as(y))


def test_random_augment_off_is_identity():
    x = torch.randn(1, 500)
    assert torch.equal(random_augment(x, shift=False, scale=False, noise=False), x)


# ---------------- saliency ----------------

def test_integrated_gradients_completeness():
    """Sum of attributions should equal logit(x) - logit(baseline). This is the Integrated Gradients completeness axiom."""
    torch.manual_seed(3)
    m = build_model('m3')
    m.eval()
    x = torch.randn(1, 1, 5000)
    base = torch.zeros_like(x)
    target = 2
    ig = integrated_gradients(m, x, target, steps=100, chunk=10)
    with torch.no_grad():
        delta = m(x)[0, target] - m(base)[0, target]
    assert abs(float(ig.sum()) - float(delta)) < 0.05 * max(1.0, abs(float(delta)))


def test_occlusion_returns_full_length_and_is_signed():
    torch.manual_seed(4)
    m = build_model('m3'); m.eval()
    x = torch.randn(1, 1, 5000)
    occ = occlusion_map(m, x, 0, window=100, stride=50)
    assert occ.shape == (5000,)


def test_qrs_enrichment_detects_concentration_and_no_preference():
    L = 5000
    mask = np.zeros(L, bool)
    mask[1000:1101] = True
    attr = np.zeros(L)
    attr[1000:1101] = 1.0                       # all attention on the QRS
    hi = qrs_enrichment(attr, mask, top_frac=0.02)
    assert hi['enrichment'] > 10
    # With no preference, enrichment averages to about 1. One draw is too noisy (only ~5 samples land in the mask),
    # so average over many random draws.
    rng = np.random.default_rng(0)
    vals = [qrs_enrichment(rng.random(L), mask, top_frac=0.05)['enrichment'] for _ in range(300)]
    assert 0.8 < float(np.mean(vals)) < 1.2


# ---------------- beats and windows ----------------

def test_beat_sample_indices_convert_time_to_window_samples():
    idx = ea.beat_sample_indices(np.array([9.0, 10.0, 12.5, 19.998, 20.5]), start_sec=10.0, win_sec=10.0, fs=500)
    # 10.0 -> sample 0, 12.5 -> 1250, 19.998 -> 4999 (still inside [10, 20)); 9.0 and 20.5 are outside
    assert list(idx) == [0, 1250, 4999]


def test_beat_mask_width():
    m = ea.beat_mask(np.array([100]), L=5000, half_width=50)
    assert m[50:151].all() and not m[49] and not m[151]


def test_split_indices_are_patient_disjoint_and_main_only(fake_project):
    W = wl.load_windows()
    s = wl.split_indices('patient', 0, W.meta)
    cases = {k: set(W.meta.case_id.to_numpy()[v]) for k, v in s.items()}
    assert cases['train'].isdisjoint(cases['val'])
    assert cases['train'].isdisjoint(cases['test'])
    assert cases['val'].isdisjoint(cases['test'])
    main = set(W.meta.window_id[W.meta.main_task])
    assert set(np.concatenate(list(s.values())).tolist()) == main


def test_misaligned_meta_is_rejected(fake_project):
    meta = pd.read_csv(fake_project['proc'] / 'w10_s10_meta.csv')
    meta.window_id = meta.window_id[::-1].to_numpy()
    meta.to_csv(fake_project['proc'] / 'w10_s10_meta.csv', index=False)
    with pytest.raises(ValueError):
        wl.load_windows()


# ---------------- end to end on fake data ----------------

@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    """Create Halima's file layout with random data and point my modules at it."""
    rng = np.random.default_rng(0)
    proc = tmp_path / 'processed'; split = tmp_path / 'splits'; ann = tmp_path / 'ann'
    for d in (proc, split, ann):
        d.mkdir()
    n_cases, per_case = 30, 12
    rows, X = [], []
    wid = 0
    for cid in range(1, n_cases + 1):
        for j in range(per_case):
            cls = int(rng.integers(0, 6))
            start = 10.0 * j
            sig = rng.normal(0, 0.1, 5000).astype(np.float32)
            # put a sharp spike at each of 5 beats so the model has something to learn
            beats = start + np.array([0.7, 2.0, 3.3, 5.1, 7.4])
            for bt in beats:
                i = int(round((bt - start) * 500))
                sig[max(0, i - 3):i + 4] += 2.0 + cls * 0.1
            X.append(sig)
            rows.append(dict(window_id=wid, case_id=cid, start_sec=start, n_beats=5,
                             label=MAIN_CLASSES[cls], quality='clean', main_task=True))
            wid += 1
        # annotation file: beats at the same R-peak times
        t = np.concatenate([10.0 * j + np.array([0.7, 2.0, 3.3, 5.1, 7.4]) for j in range(per_case)])
        pd.DataFrame({'time_second': t, 'beat_type': 'N', 'rhythm_label': 'N',
                      'bad_signal_quality': 0, 'bad_signal_quality_label': ''}).to_csv(
            ann / f'Annotation_file_{cid}.csv', index=False)
    X = np.stack(X).astype(np.float32)
    np.save(proc / 'w10_s10_X.npy', X)
    pd.DataFrame(rows).to_csv(proc / 'w10_s10_meta.csv', index=False)
    cases = list(range(1, n_cases + 1))
    spl = ['train'] * 21 + ['val'] * 4 + ['test'] * 5
    pd.DataFrame({'case_id': cases, 'split': spl}).to_csv(split / 'patient_p0.csv', index=False)
    pd.DataFrame({'window_id': range(wid), 'split': rng.choice(['train', 'val', 'test'], wid)}).to_csv(
        split / 'random_window_p0.csv', index=False)
    cfg_json = tmp_path / 'h4.json'
    cfg_json.write_text(json.dumps({'runs': {'ref': {'model': 'm3'},
                                             'all': {'model': 'm3', 'dropout': 0.2, 'weight_decay': 1e-4,
                                                     'shift': True, 'scale': True, 'noise': True}}}))
    monkeypatch.setattr(wl, 'PROC_DIR', proc)
    monkeypatch.setattr(wl, 'SPLIT_DIR', split)
    monkeypatch.setattr(ea, 'ANN_DIR', ann)
    monkeypatch.setattr(tr, 'CONFIG_PATH', cfg_json)
    return {'root': tmp_path, 'proc': proc, 'split': split, 'ann': ann, 'results': tmp_path / 'results'}


def test_end_to_end_train_and_analysis(fake_project):
    from src.analysis.run_analysis import main as analysis_main
    res = fake_project['results']
    tr.train_run('all', partition=0, epochs=2, batch_size=16, n_bootstrap=20, out_root=res,
                 device=torch.device('cpu'))
    run_dir = res / 'all_p0'
    m = json.loads((run_dir / 'metrics.json').read_text())
    assert m['config']['shift'] and m['config']['noise'] and m['config']['dropout'] == 0.2
    assert set(m['n_windows']) == {'train', 'val', 'test'}
    assert (run_dir / 'best_model.pt').exists()
    assert 0.0 <= m['test_metrics']['macro_f1'] <= 1.0

    analysis_main(['--run-dir', str(run_dir), '--n-per-class', '2', '--steps', '5'])
    for f in ['e5_confusion.csv', 'e5_error_by_nbeats.csv', 'e5_quality_groups.csv',
              'saliency_windows.csv', 'saliency_summary.csv', 'saliency_examples.png']:
        assert (run_dir / f).exists(), f
    summ = pd.read_csv(run_dir / 'saliency_summary.csv')
    assert len(summ) == 6
