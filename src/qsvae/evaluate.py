"""Shared HEP anomaly scoring and metric primitives."""

from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import RunConfig
from .data import SplitArrays, make_loader
from .models.fsvae import FSVAEBase

HEADLINE_SCORE = "elbo"  # a-priori choice: the training objective (An & Cho 2015 style)


# ------------------------------------------------------------------ fast metrics
def _ranks(s: np.ndarray) -> np.ndarray:
    """1-based average ranks (tie-aware), O(n log n)."""
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    starts = np.r_[True, sorted_s[1:] != sorted_s[:-1]]
    idx = np.flatnonzero(starts)
    counts = np.diff(np.r_[idx, len(s)])
    avg = idx + (counts + 1) / 2.0  # average 1-based rank per tie group
    ranks = np.empty(len(s))
    ranks[order] = np.repeat(avg, counts)
    return ranks


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC (identical to sklearn.roc_auc_score, tie-aware)."""
    r = _ranks(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y) + 1)
    n1 = int(tp[-1])
    if n1 == 0:
        return float("nan")
    return float(precision[y_sorted == 1].sum() / n1)


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    neg = s[y == 0]
    if len(neg) == 0:
        return float("nan")
    thr = np.quantile(neg, 1.0 - fpr)
    return float((s[y == 1] > thr).mean())


def inv_bkg_eff_at_sig_eff(y: np.ndarray, s: np.ndarray, sig_eff: float) -> float:
    """Inverse background efficiency 1/eps_b at fixed signal efficiency eps_s (HEP convention).

    The inverse of ``tpr_at_fpr``: instead of fixing the false-positive rate and reading the
    true-positive rate, we fix the *signal* efficiency eps_s = eps_s (the fraction of signal,
    y==1, that passes) and read the *background rejection* 1/eps_b, where eps_b is the fraction
    of background (y==0) that passes the same threshold. This is the standard new-physics-search
    metric (Belis/Wozniak et al., Comm. Phys. 2024, use eps_s in {0.6, 0.8}); larger = better.

    The threshold is the (1 - sig_eff) quantile of the positive scores. eps_b is floored at half
    an event (0.5 / n_bkg) so the result is finite and bootstrap-safe even when no background
    survives — i.e. the measurable rejection is capped at 2 * n_bkg.
    """
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(pos, 1.0 - sig_eff)
    n_pass = float((neg > thr).sum())
    eps_b = max(n_pass, 0.5) / len(neg)  # zero-count guard -> finite, bootstrap-safe
    return 1.0 / eps_b


def sic_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    """Significance Improvement Characteristic at fixed background efficiency eps_b = ``fpr``.

    SIC = eps_s / sqrt(eps_b) -- the multiplicative gain in discovery significance S/sqrt(B)
    over a no-selection analysis, read at a fixed low background efficiency eps_b (= FPR). This
    is the HEP-standard low-FPR figure of merit (LHC Olympics / Dark Machines), reported because
    AUROC alone is dominated by the high-background-efficiency regime. Larger = better.
    """
    eps_s = tpr_at_fpr(y, s, fpr)
    if not np.isfinite(eps_s) or fpr <= 0:
        return float("nan")
    return float(eps_s / np.sqrt(fpr))


def bootstrap_ci(
    y: np.ndarray,
    s: np.ndarray,
    metric,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    n = len(y)
    vals = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        vals[b] = metric(y[idx], s[idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ model scoring
@torch.no_grad()
def score_split(
    model: FSVAEBase,
    arrays: SplitArrays,
    cfg: RunConfig,
    device: torch.device,
    desc: str,
) -> dict[str, np.ndarray]:
    """Per-sample anomaly scores, averaged over cfg.eval.mc_samples passes."""
    model.eval()
    loader = make_loader(arrays, cfg.eval.batch_size, shuffle=False)
    n = len(arrays)
    sums = {k: np.zeros(n, dtype=np.float64) for k in ("recon_all", "recon_obs", "mmd", "elbo")}

    for mc in range(cfg.eval.mc_samples):
        offset = 0
        bar = tqdm(loader, desc=f"{desc} [MC {mc + 1}/{cfg.eval.mc_samples}]", unit="batch")
        for X, mask, _y in bar:
            X = X.to(device, non_blocking=True)
            if not model.uses_mask:
                score_mask = None
            else:
                score_mask = mask.to(device, non_blocking=True)
            spike_input = model.direct_encode(X)
            x_recon, q_z, p_z, _ = model(spike_input, scheduled=False)
            scores = model.per_sample_scores(
                model.make_target(X), x_recon, q_z, p_z, score_mask, cfg.train.distance_weight
            )
            b = X.shape[0]
            for key, val in scores.items():
                sums[key][offset : offset + b] += val.detach().cpu().numpy()
            offset += b
    return {k: v / cfg.eval.mc_samples for k, v in sums.items()}
