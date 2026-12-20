"""Saliency: which samples of a window the model relies on.

integrated_gradients : gradient-based attribution, from a zero baseline to the input
occlusion_map        : perturbation-based, the drop in class probability when a segment is zeroed
qrs_enrichment       : checks whether the strongest attributions sit on the QRS complexes
"""
from __future__ import annotations

import numpy as np
import torch


def integrated_gradients(model, x: torch.Tensor, target: int, steps: int = 50, baseline=None,
                         chunk: int = 10) -> torch.Tensor:
    """Integrated Gradients for one window.

    x: (1, 1, L). target: class index. Returns attributions with the same shape as x.
    Sum of attributions approximately equals logit(x) - logit(baseline) (completeness).
    The interpolation steps are processed in chunks of `chunk` so memory stays bounded at L = 5000.
    The integral uses the trapezoid rule.
    """
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(x)
    alphas = torch.linspace(0.0, 1.0, steps)
    w = torch.ones(steps)
    w[0] = w[-1] = 0.5                                  # trapezoid weights: endpoints count half
    total = torch.zeros_like(x)
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk].view(-1, 1, 1)
        xs = (baseline + a * (x - baseline)).detach().requires_grad_(True)   # (chunk, 1, L)
        logits = model(xs)[:, target]
        grads, = torch.autograd.grad(logits.sum(), xs)
        total += (grads * w[i:i + chunk].view(-1, 1, 1)).sum(0, keepdim=True)
    avg_grad = total / (steps - 1)
    return ((x - baseline) * avg_grad).detach()


@torch.no_grad()
def occlusion_map(model, x: torch.Tensor, target: int, window: int = 100, stride: int = 50,
                  chunk: int = 64) -> np.ndarray:
    """Occlusion saliency: for each segment, base probability minus probability after zeroing it.

    Positive values mean that segment supports the target class. Overlapping segments are averaged.
    Returns an array of length L.
    """
    model.eval()
    L = x.shape[-1]
    starts = list(range(0, L - window + 1, stride))
    base = torch.softmax(model(x), dim=1)[0, target].item()

    occluded = []
    for s in starts:
        xo = x.clone()
        xo[..., s:s + window] = 0.0
        occluded.append(xo)
    xs = torch.cat(occluded, dim=0)
    probs = []
    for i in range(0, len(xs), chunk):
        probs.append(torch.softmax(model(xs[i:i + chunk]), dim=1)[:, target])
    p = torch.cat(probs).cpu().numpy()

    scores = np.zeros(L)
    counts = np.zeros(L)
    for s, pi in zip(starts, p):
        scores[s:s + window] += base - pi
        counts[s:s + window] += 1
    return scores / np.maximum(counts, 1)


def qrs_enrichment(attr, beat_mask, top_frac: float = 0.05) -> dict:
    """How much the most salient samples fall within the QRS neighbourhoods of annotated beats.

    beat_mask: boolean array of length L, True within +-50 samples (100 ms) of a beat.
    enrichment = (fraction of the top `top_frac` samples inside the mask) / (fraction of all samples inside the mask).
    enrichment > 1 means the model's attention is concentrated near the beats. A value near 1 means no preference.
    """
    a = np.abs(np.asarray(attr, dtype=np.float64)).reshape(-1)
    mask = np.asarray(beat_mask, dtype=bool).reshape(-1)
    if a.shape != mask.shape:
        raise ValueError('attribution and mask must have the same length')
    k = max(1, int(round(top_frac * len(a))))
    top = np.argpartition(a, -k)[-k:]
    frac_top = float(mask[top].mean())
    frac_all = float(mask.mean())
    return {
        'top_frac_in_qrs': frac_top,
        'signal_frac_in_qrs': frac_all,
        'enrichment': frac_top / max(frac_all, 1e-9),
    }
