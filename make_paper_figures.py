r"""Manuscript figures 3, 4, 5 and 9 (the remaining five live in make_reframe_figures.py).

Style: seaborn-v0_8 + LaTeX (Computer Modern Roman) + 20 pt fonts. All data is read from
the shipped run CSVs (no recompute); see paper_figures/FIGURES.md for the figure-to-input
provenance map. Run:  uv run python make_paper_figures.py
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "paper_figures"
DIMS = [4, 8, 16, 32]
S2N = {"fit-free": 0, "600": 600, "~13k": 13000, "~25k": 25000}

# consistent key-method colours sampled from plasma (used wherever FSVAE vs QSVAE appear)
C_FSVAE = cm.plasma(0.12)
C_QSVAE = cm.plasma(0.62)
FAMILIES = ["model-free", "classical shallow", "classical deep", "classical (q-ref)", "quantum", "spiking"]
FAM_COLOR = {f: cm.plasma(x) for f, x in zip(FAMILIES, np.linspace(0.05, 0.92, len(FAMILIES)))}

# internal method name -> LaTeX-safe display label
LABEL = {
    "kNN": r"$k$NN", "Mahalanobis-to-bkg": "Mahalanobis", "Mahalanobis": "Mahalanobis",
    "AutoEncoder (deep)": "AutoEncoder", "AutoEncoder (~seed-paper AE)": "AutoEncoder",
    "Max|z| (one-liner)": r"max$\,|z|$", "Latent L2 (one-liner)": r"latent $L_2$",
    "Latent energy (simple)": r"latent energy", "Max|z| (simple)": r"max$\,|z|$", "Latent L2 (simple)": r"latent $L_2$",
    "FSVAE (spiking)": "FSVAE", "FSVAE": "FSVAE", "QSVAE (spiking, QLIF)": "QSVAE", "QSVAE": "QSVAE",
    "QK-medians": "QK-medians", "QK-means": "QK-means", "QK-medians (sim)": "QK-medians", "QK-means (sim)": "QK-means",
    "Q-kernel (entangled)": "Q-kernel (Ent.)", "Q-kernel (linear ent)": "Q-kernel (Ent.)",
    "Q-kernel (no ent)": "Q-kernel", "Q-kernel (no entangle)": "Q-kernel",
    "IsolationForest": "Isolation Forest", "DeepSVDD (deep)": "Deep SVDD", "DeepSVDD": "Deep SVDD",
    "Classical RBF-OCSVM (ref)": "RBF-OCSVM", "Classical RBF-OCSVM": "RBF-OCSVM", "Classical RBF OCSVM": "RBF-OCSVM",
    "PQAE (persistent)": "PQAE", "BQAE (bottleneck)": "BQAE",
    "Hybrid QAE (entangled)": "Hybrid (Ent.)", "Hybrid QAE (non-ent)": "Hybrid",
}
# QAE family colours (plasma high end, distinct from FSVAE=0.12 / QSVAE=0.62)
C_PQAE = cm.plasma(0.80)
C_BQAE = cm.plasma(0.93)
C_QAE_FAM = "#CC79A7"  # Okabe-Ito reddish-purple: the quantum-AE family in the Fig 5 tradeoff (diamonds)


def lab(m):
    return LABEL.get(m, m)


def set_style():
    plt.style.use("seaborn-v0_8")
    from qsvae.plotting import _latex_available
    plt.rc("text", usetex=_latex_available())  # LaTeX fonts when available, mathtext otherwise
    plt.rc("font", family="serif")
    plt.rc("font", serif="Computer Modern Roman")
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20,
                         "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
                         "figure.titlesize": 20,
                         # unified white-ground house style (matches the reframe figures)
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.edgecolor": "0.4", "axes.linewidth": 1.0,
                         "axes.grid": True, "grid.color": "0.90", "grid.linewidth": 0.8,
                         "legend.frameon": True, "legend.facecolor": "white",
                         "legend.edgecolor": "0.8"})


def _csv(p):
    return list(csv.DictReader(p.open(newline=""))) if p.exists() else []


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- data loaders
def _comparison_path(dim):
    if dim in (4, 8):
        path = RUNS / f"hep_comparison_v2_l{dim}" / "comparison.csv"
        if not path.exists():
            raise FileNotFoundError(f"corrected comparison is missing for l={dim}: {path}")
        return path
    return RUNS / f"hep_comparison_l{dim}" / "comparison.csv"


def comparison_matrix():
    """{method: {dim: auroc}} using the best (max-N_train) row per method; plus family."""
    best, fam = {}, {}
    for d in DIMS:
        for r in _csv(_comparison_path(d)):
            if r["signal"] != "Overall":
                continue
            k = (r["method"], d)
            if k not in best or S2N.get(r["scale"], 0) > best[k][1]:
                best[k] = (float(r["auroc"]), S2N.get(r["scale"], 0))
            fam[r["method"]] = r["family"]
    methods = sorted(fam, key=lambda m: -np.mean([best[(m, d)][0] for d in DIMS if (m, d) in best]))
    mat = {m: {d: best[(m, d)][0] for d in DIMS if (m, d) in best} for m in methods}
    return methods, mat, fam


def robustness():
    path = RUNS / "hep_robustness_qae_v2" / "robustness_all.csv"
    if not path.exists():
        raise FileNotFoundError(f"corrected QAE robustness results are missing: {path}")
    rows = _csv(path)
    by = collections.defaultdict(dict)
    for r in rows:
        by[(int(r["dim"]), r["method"])][float(r["sigma"])] = float(r["auroc"])
    sigmas = sorted({float(r["sigma"]) for r in rows})
    return by, sigmas


def qae_persignal():
    """Return corrected clean QAE AUROCs keyed by ``(dimension, method)`` and signal."""
    out = collections.defaultdict(dict)
    for dim in (4, 8):
        path = RUNS / f"hep_qae_v2_l{dim}" / "qae_baselines.csv"
        if not path.exists():
            raise FileNotFoundError(f"corrected QAE results are missing for l={dim}: {path}")
        for row in _csv(path):
            out[(dim, row["method"])][row["signal"]] = float(row["auroc"])
    return out


def hybrid_overall():
    """{(dim, variant): (auroc, std)} Overall, for the hybrid QAE (all four dims)."""
    out = {}
    for d in DIMS:
        for r in _csv(RUNS / f"hep_hybridqae_l{d}" / "hybrid_qae_baselines.csv"):
            if r["signal"] == "Overall":
                out[(d, r["method"])] = (float(r["auroc"]), float(r.get("auroc_std") or 0))
    return out


def comparison_overall(method):
    """{dim: auroc} Overall for one method, from the aggregated comparison.csv (best-N_train row)."""
    out = {}
    for d in DIMS:
        best = None
        for r in _csv(_comparison_path(d)):
            if r["signal"] == "Overall" and r["method"] == method:
                n = S2N.get(r["scale"], 0)
                if best is None or n > best[1]:
                    best = (float(r["auroc"]), n)
        if best is not None:
            out[d] = best[0]
    return out


# ----------------------------------------------------------------- figures
def fig3_dimension():
    # the learned + distance leaders vs latent dimension (the SVAEs against kNN and the hybrid QAE),
    # with the model-free max|z| as the simple-baseline floor. Colours follow the manuscript-wide model
    # identities (QSVAE orange, FSVAE wine, kNN blue, max|z| grey; quantum-AE reddish-purple).
    series = [("Max|z| (one-liner)", r"max$\,|z|$", "#555555", "^", ":", 1.8),
              ("kNN", r"$k$NN", "#0072B2", "P", "--", 1.8),
              ("FSVAE (spiking)", "FSVAE", "#882255", "o", "-", 2.5),
              ("QSVAE (spiking, QLIF)", "QSVAE", "#E69F00", "o", "-", 3.0),
              ("Hybrid QAE (entangled)", "Hybrid (Ent.)", C_QAE_FAM, "D", "-", 2.3),
              ("Hybrid QAE (non-ent)", "Hybrid", C_QAE_FAM, "X", "--", 2.0)]
    fig, ax = plt.subplots(figsize=(8.4, 6))
    for method, name, c, mk, ls, lw in series:
        ov = comparison_overall(method)
        xs = [d for d in DIMS if d in ov]
        ys = [ov[d] for d in xs]
        ax.plot(xs, ys, ls=ls, marker=mk, ms=9, lw=lw, color=c, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS)
    ax.set_xticklabels([rf"${d}$" for d in DIMS])
    ax.set_xlabel(r"Latent dimension $\ell$")
    ax.set_ylabel("Overall AUROC")
    ax.legend(loc="lower center", ncol=3, fontsize=14)
    _save(fig, "fig3_dimension_dependence")


def fig6_quantum_reps():
    def qov(run, score):
        for r in _csv(RUNS / run / "quantum_baselines.csv"):
            if r["signal"] == "Overall" and r["method"] == score:
                return float(r["auroc"])
        return None
    Ls = [1, 2, 3, 4, 6, 8]
    qe = [qov(f"hep_quantum_l8_reps{L}", "Q-kernel (linear ent)") for L in Ls]
    qn = [qov(f"hep_quantum_l8_reps{L}", "Q-kernel (no ent)") for L in Ls]
    if not any(v is not None for v in qe):
        print("  [skip] fig6: reps sweep missing")
        return
    cols = sns.color_palette("plasma", 3)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(Ls, qe, "-o", ms=10, lw=2.6, color=cols[0], label="Entangled")
    ax.plot(Ls, qn, "--s", ms=9, lw=2.2, color=cols[1], label="No entanglement")
    ax.set_xlabel(r"Circuit depth $L$ (data re-uploading)")
    ax.set_ylabel("Overall AUROC")
    ax.legend()
    _save(fig, "fig6_quantum_reps")


def figS_recon():
    def floor(run):
        rows = _csv(RUNS / run / "training_log.csv")
        return float(rows[-1]["val_recon"]) if rows else None
    fig, ax = plt.subplots(figsize=(7.6, 6))
    x = np.arange(len(DIMS))
    w = 0.36
    fv = [floor(f"hep_fsvae_l{d}_s0") or floor("hep_fsvae_s0") for d in DIMS]
    qv = [floor(f"hep_qsvae_l{d}_s0") or floor("hep_qsvae_s0") for d in DIMS]
    ax.bar(x - w / 2, fv, w, color="#882255", label="FSVAE")  # house wine (matches the reframe figures)
    ax.bar(x + w / 2, qv, w, color="#E69F00", label="QSVAE")  # house orange
    ax.set_xticks(x, [rf"${d}$" for d in DIMS])
    ax.set_xlabel(r"Latent dimension $\ell$")
    ax.set_ylabel(r"Validation reconstruction loss")
    ax.set_ylim(0, max(v for v in (fv + qv) if v) * 1.15)  # headroom; tallest bar not pinned to the frame
    ax.legend()
    _save(fig, "figS_recon_floor")


def fig10_hybrid_dimension():
    """Hybrid QAE entangled vs non-entangled, clean Overall AUROC across latent dimension. Entanglement
    HELPS at low dim (l<=8) but HURTS at high dim (l>=16) — a crossover near l=12, the opposite of the
    monotone depth advantage in the quantum kernel (Fig 6)."""
    ov = hybrid_overall()
    dims = [d for d in DIMS if (d, "Hybrid QAE (entangled)") in ov]
    if not dims:
        print("  [skip] fig10: hybrid data missing")
        return
    cols = sns.color_palette("plasma", 3)
    fig, ax = plt.subplots(figsize=(8, 6))
    for var, name, c, mk, ls in [("Hybrid QAE (entangled)", "Entangled", cols[0], "o", "-"),
                                 ("Hybrid QAE (non-ent)", "No entanglement", cols[1], "s", "--")]:
        ys = [ov[(d, var)][0] for d in dims]
        es = [ov[(d, var)][1] for d in dims]
        ax.errorbar(dims, ys, yerr=es, marker=mk, ms=11, lw=2.4, ls=ls, color=c, capsize=4, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([rf"${d}$" for d in dims])
    ax.set_xlabel(r"Latent dimension $\ell$")
    ax.set_ylabel("Overall AUROC")
    ax.legend()
    _save(fig, "fig10_hybrid_dimension")


def fig7_persignal():
    """Clean per-signal QAE comparison at the statevector-feasible widths."""
    values = qae_persignal()
    signals = ["Overall", "NarrowG", "BroadG", "AtoHZ"]
    labels = {"Overall": "Overall", "NarrowG": r"Narrow $G$", "BroadG": r"Broad $G$",
              "AtoHZ": r"$A\to HZ$"}
    series = [((4, "PQAE (persistent)"), r"PQAE ($\ell=4$)", C_PQAE),
              ((4, "BQAE (bottleneck)"), r"BQAE ($\ell=4$)", C_BQAE),
              ((8, "PQAE (persistent)"), r"PQAE ($\ell=8$)", cm.plasma(0.62))]
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(signals))
    width = 0.26
    for index, (key, name, color) in enumerate(series):
        ax.bar(x + (index - 1) * width, [values[key].get(s, np.nan) for s in signals], width,
               color=color, label=name)
    ax.axhline(0.5, color="grey", ls=":", lw=1.2)
    ax.set_xticks(x, [labels[s] for s in signals])
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=14, loc="lower left", frameon=True)
    _save(fig, "fig7_persignal")


def fig7_robustness():
    """Single-seed l=4 QAE input-noise check with QSVAE and kNN references."""
    values, sigmas = robustness()
    qae = [("PQAE (persistent)", C_PQAE), ("BQAE (bottleneck)", C_BQAE)]
    refs = [("QSVAE", C_QSVAE), ("kNN", cm.plasma(0.05))]
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, color in qae:
        xs = [s for s in sigmas if s in values[(4, method)]]
        ax.plot(xs, [values[(4, method)][s] for s in xs], marker="o", ms=8, lw=3,
                color=color, label=lab(method))
    for method, color in refs:
        xs = [s for s in sigmas if s in values[(4, method)]]
        ax.plot(xs, [values[(4, method)][s] for s in xs], lw=1.8, ls="--", color=color,
                alpha=0.85, label=lab(method))
    ax.set_xlabel(r"Input-noise $\sigma$")
    ax.set_ylabel("Overall AUROC")
    ax.legend(fontsize=14, loc="lower left")
    _save(fig, "fig7_robustness")


def main():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for f in (fig3_dimension, fig6_quantum_reps, fig7_persignal, fig7_robustness,
              fig10_hybrid_dimension, figS_recon):
        try:
            f()
            print(f"  ok: {f.__name__}")
        except Exception as e:
            print(f"  [FAIL] {f.__name__}: {e}")
            failed.append(f.__name__)
    if failed:
        raise SystemExit(f"figure generation FAILED: {', '.join(failed)}")
    print(f"\nWrote figures to {OUT}")


if __name__ == "__main__":
    main()
