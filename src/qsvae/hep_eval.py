"""LHC new-physics (HEP) AE-latent evaluation.

Per-signal anomaly detection on the di-jet AE latents: the spiking VAE (FSVAE/QSVAE)
is trained one-class on QCD-multijet *background* and each BSM signal (narrow/broad RS
graviton, A->HZ) is scored separately against the background, reproducing the protocol
of Belis/Wozniak et al. (Comm. Phys. 2024). Reuses ``score_split`` and the metric core;
reports AUROC + AUPRC + TPR@FPR + the HEP-standard inverse background efficiency
``1/eps_b`` at fixed signal efficiency ``eps_s`` in {0.6, 0.8}, with bootstrap CIs.

Baselines on the SAME latent features: an in-house IsolationForest, the PyOD strong-AD
suite (``write_ad_suite``), a Mahalanobis-to-background distance, and three model-free
"one-line" latent statistics (energy / L2 / max|z|) — the simple baselines that, for the
precondition the learned methods must beat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest

from . import plotting
from .config import CLASSES_HEP, CLASS_LABELS_HEP, EvalConfig, RunConfig
from .data import SplitArrays, load_or_build_cache
from .evaluate import (
    HEADLINE_SCORE,
    auroc,
    average_precision,
    bootstrap_ci,
    inv_bkg_eff_at_sig_eff,
    score_split,
    sic_at_fpr,
    tpr_at_fpr,
)
from .models import build_model
from .utils import resolve_device, seed_everything

EVAL_SCORES = [
    "elbo", "recon_obs", "mmd", "combined_z",
    "iforest", "mahalanobis", "chi2", "chi2_smooth", "vonneumann",
]
SCORE_LABELS = {
    "elbo": "Spiking-VAE ELBO", "recon_obs": "Spiking-VAE recon",
    "recon_all": "Spiking-VAE recon (all)", "mmd": "Spiking-VAE MMD",
    "combined_z": "Spiking-VAE recon+MMD",
    "iforest": "Isolation Forest", "mahalanobis": "Mahalanobis (bkg)",
    "chi2": "Latent energy (no model)", "chi2_smooth": "Latent L2 (no model)",
    "vonneumann": "Max |z| (no model)",
}
SIG_EFFS = (0.6, 0.8)  # eps_s working points for 1/eps_b (Belis/Wozniak convention)


def _unique_out(run_dir: Path, out_name: str) -> Path:
    d = run_dir / out_name
    i = 2
    while d.exists():
        d = run_dir / f"{out_name}_{i}"
        i += 1
    return d


def _mahalanobis(Xtr: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Distance to the background mean under the background covariance (larger = more anomalous)."""
    mu = Xtr.mean(axis=0)
    cov = np.cov(Xtr, rowvar=False) + 1e-6 * np.eye(Xtr.shape[1])
    cinv = np.linalg.pinv(cov)
    d = X - mu
    d2 = np.einsum("ij,jk,ik->i", d, cinv, d)
    return np.sqrt(np.maximum(d2, 0.0)).astype(np.float64)


def _metric_rows(y, scores, rng, n_bootstrap):
    """One row per score: AUROC (+CI), AUPRC, TPR@FPR, 1/eps_b@eps_s (+CI)."""
    rows = []
    for s in EVAL_SCORES:
        sc = scores[s]
        lo, hi = bootstrap_ci(y, sc, auroc, n_bootstrap, rng)
        row = {
            "score": s, "auroc": auroc(y, sc), "auroc_lo": lo, "auroc_hi": hi,
            "auprc": average_precision(y, sc),
            **{f"tpr{int(f * 100)}": tpr_at_fpr(y, sc, f) for f in (0.01, 0.05, 0.10)},
            "tpr_1em3": tpr_at_fpr(y, sc, 1e-3),  # signal eff at eps_b = 1e-3 (Dark Machines pt)
            "sic_1em2": sic_at_fpr(y, sc, 1e-2),  # SIC at eps_b = 1e-2
            "sic_1em3": sic_at_fpr(y, sc, 1e-3),  # SIC at eps_b = 1e-3
        }
        for es in SIG_EFFS:
            ibe = inv_bkg_eff_at_sig_eff(y, sc, es)
            ilo, ihi = bootstrap_ci(
                y, sc, lambda yy, ss, _es=es: inv_bkg_eff_at_sig_eff(yy, ss, _es), n_bootstrap, rng)
            tag = int(es * 100)
            row[f"ibe{tag}"] = ibe
            row[f"ibe{tag}_lo"] = ilo
            row[f"ibe{tag}_hi"] = ihi
        rows.append(row)
    return rows


def evaluate_hep_run(run_dir, eval_cfg: EvalConfig, out_name: str = "results") -> Path:
    run_dir = Path(run_dir)
    cfg = RunConfig.load(run_dir / "config.json")
    cfg.eval = eval_cfg
    seed_everything(eval_cfg.seed)
    rng = np.random.default_rng(eval_cfg.seed)
    device = resolve_device(eval_cfg.device)
    out_dir = _unique_out(run_dir, out_name)
    (out_dir / "plots").mkdir(parents=True)

    cache = load_or_build_cache(cfg.data, splits=("train", "val", "test"))
    train_norm = SplitArrays(cache["train"]).constant_only()
    val_norm = SplitArrays(cache["val"]).constant_only()
    test = SplitArrays(cache["test"])
    if eval_cfg.limit_eval:
        test = test.stratified_subsample(eval_cfg.limit_eval, eval_cfg.seed)
    sig_classes = [int(c) for c in np.unique(test.y) if c != 0]
    print(f"HEP eval (l={cfg.data.hep_latent_dim}): {len(train_norm)} bkg train, "
          f"{len(test)} test ({int((test.y == 0).sum())} bkg + "
          f"{[CLASSES_HEP[c] for c in sig_classes]})")

    model = build_model(cfg.model).to(device)
    ckpt = run_dir / "checkpoint_best.pth"
    if not ckpt.exists():
        ckpt = run_dir / "checkpoint_last.pth"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    vs = score_split(model, val_norm, cfg, device, "val")
    ts = score_split(model, test, cfg, device, "test")
    cal = {k: (float(vs[k].mean()), float(vs[k].std() + 1e-12)) for k in ("recon_obs", "mmd")}
    for s in (vs, ts):
        s["combined_z"] = sum((s[k] - cal[k][0]) / cal[k][1] for k in ("recon_obs", "mmd"))
    for k in ("chi2", "chi2_smooth", "vonneumann"):
        vs[k] = getattr(val_norm, k).astype(np.float64)
        ts[k] = getattr(test, k).astype(np.float64)

    # classical baselines on the SAME latent features (no separate feature table needed)
    Xtr = np.asarray(train_norm.X, dtype=np.float64)
    Xte = np.asarray(test.X, dtype=np.float64)
    ifm = IsolationForest(n_estimators=400, random_state=eval_cfg.seed, n_jobs=-1).fit(Xtr)
    ts["iforest"] = -ifm.decision_function(Xte).astype(np.float64)
    ts["mahalanobis"] = _mahalanobis(Xtr, Xte)

    if eval_cfg.ad_suite:
        from .baselines import write_ad_suite
        write_ad_suite(Xtr.astype(np.float32), Xte.astype(np.float32), test.y, eval_cfg.seed, out_dir)

    # scores table
    pd.DataFrame({
        "row_idx": test.row_idx,
        "class": [CLASSES_HEP[i] for i in test.y],
        "is_anomaly": (test.y != 0).astype(np.int8),
        **{s: ts[s] for s in EVAL_SCORES},
    }).to_csv(out_dir / "scores_test.csv", index=False)

    # per-signal metrics (background vs each signal) + overall (background vs any signal)
    bkg = test.y == 0
    all_rows = []
    targets = [("Overall", (test.y != 0))] + [
        (CLASSES_HEP[c], (test.y == c)) for c in sig_classes]
    for name, is_sig in targets:
        sel = bkg | is_sig
        y = is_sig[sel].astype(np.int8)
        sub = {s: ts[s][sel] for s in EVAL_SCORES}
        for r in _metric_rows(y, sub, rng, eval_cfg.n_bootstrap):
            all_rows.append({"signal": name, **r})
    overall = pd.DataFrame(all_rows)
    overall.to_csv(out_dir / "metrics_overall.csv", index=False)

    _write_md(out_dir, cfg, test, sig_classes, overall)
    _plots(out_dir / "plots", ts, test.y, sig_classes, overall)
    head = overall[(overall.signal == "Overall") & (overall.score == HEADLINE_SCORE)]
    best = overall[overall.signal == "Overall"].sort_values("auroc", ascending=False).iloc[0]
    print(f"HEP eval -> {out_dir}  (overall {HEADLINE_SCORE} AUROC "
          f"{float(head['auroc'].iloc[0]):.4f}; best {best['score']} {best['auroc']:.4f})")
    return out_dir


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _write_md(out_dir, cfg, test, sig_classes, overall):
    neuron = cfg.model.neuron.upper()
    lines = [
        f"# LHC new-physics AD (AE latents, l={cfg.data.hep_latent_dim}) — {neuron} spiking VAE",
        "",
        "One-class on QCD-multijet background; each BSM signal scored separately. "
        "Headline metric = inverse background efficiency 1/eps_b at signal efficiency "
        "eps_s in {0.6, 0.8} (larger = better; Belis/Wozniak 2024 convention). "
        "Learned methods are expected to beat the model-free latent statistics (the benchmark precondition).",
        "",
    ]
    for name in ["Overall"] + [CLASSES_HEP[c] for c in sig_classes]:
        sub = overall[overall.signal == name].sort_values("auroc", ascending=False)
        t = pd.DataFrame({
            "Score": sub["score"].map(SCORE_LABELS),
            "AUROC": [f"{r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}]" for r in sub.itertuples()],
            "AUPRC": sub["auprc"].map("{:.3f}".format),
            "1/eps_b @0.6": [f"{r.ibe60:.1f} [{r.ibe60_lo:.1f}, {r.ibe60_hi:.1f}]" for r in sub.itertuples()],
            "1/eps_b @0.8": [f"{r.ibe80:.1f} [{r.ibe80_lo:.1f}, {r.ibe80_hi:.1f}]" for r in sub.itertuples()],
            "SIC@1e-2": sub["sic_1em2"].map("{:.2f}".format),
            "eps_s@1e-3": sub["tpr_1em3"].map("{:.3f}".format),
        })
        lines += [f"## {name}", "", _md_table(t), ""]
    (out_dir / "results_tables.md").write_text("\n".join(lines), encoding="utf-8")


def _plots(plots_dir, ts, classes_arr, sig_classes, overall):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    plotting.set_pub_style()
    y_any = (classes_arr != 0).astype(np.int8)

    # headline score distribution (background vs each signal)
    sc = ts[HEADLINE_SCORE]
    lo, hi = np.quantile(sc, [0.005, 0.995])
    bins = np.linspace(lo, hi, 60)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(sc[classes_arr == 0], bins=bins, density=True, alpha=0.55, label="QCD background")
    for c in sig_classes:
        ax.hist(sc[classes_arr == c], bins=bins, density=True, alpha=0.55, label=CLASSES_HEP[c])
    ax.set_xlabel(f"{SCORE_LABELS[HEADLINE_SCORE]} (anomaly score)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(plots_dir / f"score_distribution.{ext}", dpi=300)
    plt.close(fig)

    # ROC per method (overall background vs any signal)
    fig, ax = plt.subplots(figsize=(6, 6))
    for sk in ["elbo", "recon_obs", "iforest", "mahalanobis", "chi2_smooth"]:
        fpr, tpr, _ = roc_curve(y_any, ts[sk])
        ax.plot(fpr, tpr, lw=2, label=f"{SCORE_LABELS[sk]} ({auroc(y_any, ts[sk]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Background efficiency (FPR)")
    ax.set_ylabel("Signal efficiency (TPR)")
    ax.legend(fontsize=11, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(plots_dir / f"roc_overall.{ext}", dpi=300)
    plt.close(fig)

    # AUROC bar (overall)
    o = overall[overall.signal == "Overall"].sort_values("auroc")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([SCORE_LABELS[s] for s in o["score"]], o["auroc"], color=plotting.OKABE_ITO["blue"])
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("AUROC (background vs any signal)")
    ax.set_xlim(0.4, 1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(plots_dir / f"auroc_by_method.{ext}", dpi=300)
    plt.close(fig)
