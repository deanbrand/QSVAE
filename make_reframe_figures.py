#!/usr/bin/env python
"""The manuscript's reframe figures (E1 fair-noise, E4 capstone, E2 sensitivity).

Reads the revision run CSVs and writes three publication figures to paper_figures/:
  fig_e1_fairnoise   isotropic vs geometry-respecting noise (the inversion is an artefact)   [E1]
  fig_e4_capstone    clean accuracy vs noise retention; QLIF off the frontier               [E4]
  fig_e2_sensitivity AUROC vs signal attenuation (QLIF tracks the signal)                    [E2]

Colourblind-safe (Okabe-Ito / Tol) + distinct markers. Run:  python make_reframe_figures.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "paper_figures"
DIM = 16

# method -> (colour, marker, LaTeX label)
STYLE = {
    "kNN":                ("#0072B2", "P", r"$k$NN"),
    "Mahalanobis":        ("#D55E00", "s", r"Mahalanobis"),
    "Max|z| (one-liner)": ("#555555", "^", r"max$\,|z|$"),
    "IsolationForest":    ("#56B4E9", "X", r"Isolation Forest"),
    "QK-medians":         ("#117733", "*", r"QK-medians"),
    "FSVAE":              ("#882255", "o", r"FSVAE"),
    "QSVAE":              ("#E69F00", "o", r"QSVAE"),
    "Clamped":            ("#44AA99", "v", r"Clamped"),
    "Clamped (matched)":  ("#CC79A7", "D", r"Clamped (matched)"),
}


def set_style():
    plt.style.use("seaborn-v0_8")
    from qsvae.plotting import _latex_available
    plt.rc("text", usetex=_latex_available())  # LaTeX fonts when available, mathtext otherwise
    plt.rc("font", family="serif", serif="Computer Modern Roman")
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 13,
                         # unified white-ground house style (matches fig_e4 / fig1_composite)
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.edgecolor": "0.4", "axes.linewidth": 1.0,
                         "axes.grid": True, "grid.color": "0.90", "grid.linewidth": 0.8,
                         "legend.frameon": True, "legend.facecolor": "white",
                         "legend.edgecolor": "0.8"})


def load_rob(path):
    """(method, sigma) -> auroc at DIM."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["dim"]) == DIM:
                out[(r["method"], float(r["sigma"]))] = float(r["auroc"])
    return out


def load_sens(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["dim"]) == DIM:
                out[(r["method"], float(r["alpha"]))] = float(r["auroc"])
    return out


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_e1():
    """Two panels: isotropic (apparent inversion) vs geometry-respecting (no inversion)."""
    iso = load_rob(RUNS / "hep_robustness" / "robustness_all.csv")
    whi = load_rob(RUNS / "hep_robustness_whiten" / "robustness_all.csv")
    methods = ["kNN", "Mahalanobis", "Max|z| (one-liner)", "IsolationForest", "QK-medians", "FSVAE", "QSVAE"]
    sig = sorted({s for (_m, s) in iso})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    for ax, data, title in ((axes[0], iso, r"Isotropic noise"),
                            (axes[1], whi, r"Geometry-respecting noise")):
        for m in methods:
            c, mk, lab = STYLE[m]
            xs = [s for s in sig if (m, s) in data]
            ys = [data[(m, s)] for s in xs]
            spk = m in ("FSVAE", "QSVAE")
            ax.plot(xs, ys, marker=mk, ms=9 if mk == "*" else 7, lw=3 if spk else 1.8,
                    ls="-" if spk else "--", color=c, label=lab)
        ax.axhline(0.5, color="0.6", ls=":", lw=1)
        ax.set_xlabel(r"Input-noise $\sigma$")
        ax.set_title(title)
    axes[0].set_ylabel(r"Overall AUROC")
    axes[1].legend(loc="lower left", ncol=2, fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_e1_fairnoise")


def fig_e4():
    """Capstone: panel (a) retention, panel (b) absolute AUROC, both restricted to the
    spiking-family window on white grounds. All TWELVE classical-spiking controls drawn in both panels:
    LIF (FSVAE) + 3 weight decays (E6), the clamp at five firing rates (E7, with direction cues and the
    firing-matched setting ringed), the logistic at g4 / g2 slope-matched / firing-matched (E5+E8).
    In-window references (iForest, QK-medians, kNN) small and grey; QSVAE the ringed hero."""
    e5 = load_rob(RUNS / "hep_robustness_whiten_e5" / "robustness_all.csv")
    e6 = load_rob(RUNS / "hep_robustness_whiten_e6" / "robustness_all.csv")
    e7 = load_rob(RUNS / "hep_robustness_whiten_e7" / "robustness_all.csv")
    e8 = load_rob(RUNS / "hep_robustness_whiten_e8" / "robustness_all.csv")
    ret = lambda d, m: d[(m, 0.3)] / d[(m, 0.0)]
    clx = lambda d, m: d[(m, 0.0)]
    absy = lambda d, m: d[(m, 0.3)]
    e9 = load_rob(RUNS / "hep_robustness_whiten_e9" / "robustness_all.csv")  # periodic control (leak outside rotation)
    WINE, TEAL, ORANGE = "#882255", "#117755", "#E69F00"
    fsvaes = [("FSVAE", e5), ("fsvaeR1", e6), ("fsvaeR2", e6), ("fsvaeR3", e6)]
    clamps = ["clampbn30", "Clamped (matched)", "clampbn60", "clampbn80", "Clamped"]  # sparse -> dense
    smooths = [("SmoothSat", e5), ("smoothsat2", e8), ("smoothsatm", e8)]
    classical = fsvaes + [(m, e7) for m in clamps] + smooths
    band_lo = min(ret(d, m) for m, d in classical)
    band_hi = max(ret(d, m) for m, d in classical)
    refs_in = ["IsolationForest", "QK-medians", "kNN"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4))

    def panel(ax, yf, ylabel):
        ax.set_facecolor("white")
        ax.grid(color="0.90", lw=0.8)
        for sp in ax.spines.values():
            sp.set_color("0.4")
        # references (context), small uniform grey
        for m in refs_in:
            _c, mk, lab = STYLE[m]
            ax.scatter(clx(e5, m), yf(e5, m), s=90, color="0.55", marker=mk, edgecolor="white",
                       lw=0.7, zorder=2)
            ax.annotate(lab, (clx(e5, m), yf(e5, m)), fontsize=9, color="0.45", xytext=(5, 4),
                        textcoords="offset points")
        # clamp firing sweep: teal line, sparse -> dense direction cues, matched point ringed
        cp = [(clx(e7, m), yf(e7, m)) for m in clamps]
        ax.plot([p[0] for p in cp], [p[1] for p in cp], "-", color=TEAL, lw=1.7, zorder=3)
        for (x, yv), m in zip(cp, clamps):
            matched = m == "Clamped (matched)"
            ax.scatter(x, yv, s=170 if matched else 90, color=TEAL, marker="v",
                       edgecolor="black" if matched else "white", lw=1.5 if matched else 0.8, zorder=4)
        ax.annotate("sparsest", cp[0], fontsize=9, color=TEAL, xytext=(-6, -14),
                    textcoords="offset points", ha="right")
        ax.annotate("dense (rate 0.37)", cp[-1], fontsize=9, color=TEAL, xytext=(6, 6),
                    textcoords="offset points")
        # FSVAE + weight decays: wine circles (default marked)
        for m, d in fsvaes:
            default = m == "FSVAE"
            ax.scatter(clx(d, m), yf(d, m), s=120 if default else 80, color=WINE, marker="o",
                       edgecolor="black" if default else "white", lw=1.2 if default else 0.8,
                       alpha=0.85, zorder=4)
        # logistic family: black plusses
        for m, d in smooths:
            ax.scatter(clx(d, m), yf(d, m), s=150, color="black", marker="P", edgecolor="white",
                       lw=0.8, zorder=5)
        # the hero
        ax.scatter(clx(e5, "QSVAE"), yf(e5, "QSVAE"), s=430, color=ORANGE, marker="o",
                   edgecolor="black", lw=1.8, zorder=6)
        ax.annotate("QSVAE", (clx(e5, "QSVAE"), yf(e5, "QSVAE")), fontsize=14, xytext=(-13, 8),
                    textcoords="offset points", ha="right")
        # periodic control: a second sin^2 membrane with the leak OUTSIDE the rotation; also escapes the band
        ax.scatter(clx(e9, "Periodic"), yf(e9, "Periodic"), s=250, color=ORANGE, marker="D",
                   edgecolor="black", lw=1.4, alpha=0.9, zorder=6)
        ax.annotate("Periodic\n(leak outside)", (clx(e9, "Periodic"), yf(e9, "Periodic")), fontsize=10,
                    color="#7a4a00", xytext=(14, -16), textcoords="offset points")
        ax.set_xlabel(r"Clean AUROC")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.815, 0.90)

    # ---------- panel (a): retention with the classical band ----------
    ax = axes[0]
    ax.axhspan(band_lo, band_hi, color="0.88", zorder=0)
    ax.axhline(band_lo, color="0.55", ls="--", lw=0.9, zorder=1)
    ax.axhline(band_hi, color="0.55", ls="--", lw=0.9, zorder=1)
    panel(ax, ret, r"Retention at $\sigma=0.3$")
    # band label on the empty left flank: right-aligned at the axis edge collided with the clamp line
    ax.annotate("classical spiking band (12 controls)", (0.8175, band_lo + 0.007), fontsize=9.5,
                color="0.30", ha="left")
    ax.annotate(r"FSVAE $\pm$ weight decay", (clx(e6, "fsvaeR3"), ret(e6, "fsvaeR3")), fontsize=9,
                color=WINE, xytext=(7, 2), textcoords="offset points")
    ax.annotate("logistic (g4, g2)", (clx(e8, "smoothsat2"), ret(e8, "smoothsat2")), fontsize=9,
                color="black", xytext=(-8, 8), textcoords="offset points", ha="right")
    ax.annotate("logistic (matched)", (clx(e8, "smoothsatm"), ret(e8, "smoothsatm")), fontsize=9,
                color="black", xytext=(12, -4), textcoords="offset points")
    # left of the marker: a rightward offset ran the label off the right spine
    ax.annotate("matched clamp (rate 0.19)", (clx(e7, "Clamped (matched)"), ret(e7, "Clamped (matched)")),
                fontsize=9, color=TEAL, xytext=(-13, -6), textcoords="offset points", ha="right")
    ax.set_ylim(0.70, 0.985)
    ax.set_title(r"(a) Retention: both $\sin^2$ membranes escape the band", fontsize=12)

    # ---------- panel (b): absolute AUROC (honesty panel, same encoding) ----------
    ax2 = axes[1]
    panel(ax2, absy, r"Absolute AUROC at $\sigma=0.3$")
    # left of the marker: a rightward offset crowded the logistic (matched) label and its plus
    ax2.annotate("FSVAE", (clx(e5, "FSVAE"), absy(e5, "FSVAE")), fontsize=9, color=WINE,
                 xytext=(-15, -4), textcoords="offset points", ha="right")
    ax2.annotate("logistic (matched)", (clx(e8, "smoothsatm"), absy(e8, "smoothsatm")), fontsize=9,
                 color="black", xytext=(12, -4), textcoords="offset points")
    ax2.annotate("matched clamp", (clx(e7, "Clamped (matched)"), absy(e7, "Clamped (matched)")),
                 fontsize=9, color=TEAL, xytext=(12, -14), textcoords="offset points")
    ax2.set_ylim(0.63, 0.83)
    ax2.set_title(r"(b) Absolute AUROC: references still lead", fontsize=12)

    fig.tight_layout()
    _save(fig, "fig_e4_capstone")


def fig_e2():
    """AUROC vs signal attenuation alpha (alpha=1 -> signal becomes background)."""
    s = load_sens(RUNS / "hep_sensitivity" / "sensitivity.csv")
    methods = ["kNN", "Mahalanobis", "Max|z| (one-liner)", "IsolationForest", "FSVAE", "QSVAE"]
    al = sorted({a for (_m, a) in s})
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    for m in methods:
        if not any((m, a) in s for a in al):
            continue
        c, mk, lab = STYLE[m]
        xs = [a for a in al if (m, a) in s]
        ys = [s[(m, a)] for a in xs]
        spk = m in ("FSVAE", "QSVAE")
        ax.plot(xs, ys, marker=mk, ms=10 if mk == "*" else 8, lw=3 if spk else 1.9,
                ls="-" if spk else "--", color=c, label=lab)
    ax.axhline(0.5, color="0.6", ls=":", lw=1)
    ax.set_xlabel(r"Signal attenuation $\alpha$")
    ax.set_ylabel(r"Overall AUROC")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    _save(fig, "fig_e2_sensitivity")


def fig_membranes():
    """Model-section schematic (S3): the QLIF sin^2 update map vs the classical control membranes, with
    their local gains. Pre-loads the ablation logic: all four are bounded, three saturate smoothly, but
    only the sin^2 map is periodic (folds back) and globally gain-contractive."""
    import numpy as np
    th = np.linspace(-2 * np.pi, 2 * np.pi, 1201)
    qlif = np.sin(th / 2.0) ** 2
    clamp = np.clip(th, 0.0, 1.0)
    sig4 = 1 / (1 + np.exp(-4.0 * (th - 0.5)))
    sig2 = 1 / (1 + np.exp(-2.0 * (th - 0.5)))
    g_qlif = 0.5 * np.abs(np.sin(th))
    g_clamp = ((th > 0) & (th < 1)).astype(float)
    g_sig4 = 4.0 * sig4 * (1 - sig4)
    g_sig2 = 2.0 * sig2 * (1 - sig2)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    specs = [("QLIF $\\sin^2$", qlif, g_qlif, "#E69F00", "-", 3.0),
             ("clamp", clamp, g_clamp, "#117755", "--", 1.9),
             ("logistic $g{=}4$", sig4, g_sig4, "black", "-.", 1.9),
             ("logistic $g{=}2$", sig2, g_sig2, "0.45", ":", 2.2)]
    for ax, ys, ylabel, title in ((axes[0], 1, r"Membrane $\alpha'$", "(a) Update maps"),
                                  (axes[1], 2, r"Local gain $|\partial\alpha'/\partial\theta|$",
                                   "(b) Local gains")):
        ax.set_facecolor("white")
        ax.grid(color="0.90", lw=0.8)
        for sp in ax.spines.values():
            sp.set_color("0.4")
        for lab, m, g, c, ls, lw in specs:
            ax.plot(th, m if ys == 1 else g, ls, color=c, lw=lw, label=lab)
        ax.set_xlabel(r"Drive $\theta + \mu$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=13)
        ax.set_xticks([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi])
        ax.set_xticklabels([r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$"])
    axes[1].axhline(0.5, color="#E69F00", ls=":", lw=1.2)
    axes[1].annotate(r"QLIF bound $1/2$", (-2 * np.pi + 0.3, 0.52), fontsize=10, color="#B07800")
    axes[0].legend(loc="upper left", fontsize=10, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig_membranes")


def fig1_composite():
    """Figure 1 (S1): setup + payoff. Panel (a) the clean-data landscape heatmap (the setup: simple methods
    lead, QSVAE mid-pack); panel (b) the central result previewed (the payoff: twelve non-periodic
    classical-spiking controls in one retention band, the two sin^2 membranes outside), detailed in the
    capstone figure."""
    import numpy as np
    import seaborn as sns
    from make_paper_figures import DIMS as CDIMS
    from make_paper_figures import comparison_matrix, lab

    methods, mat, _ = comparison_matrix()
    M = np.array([[mat[m].get(d, np.nan) for d in CDIMS] for m in methods])

    e5 = load_rob(RUNS / "hep_robustness_whiten_e5" / "robustness_all.csv")
    e6 = load_rob(RUNS / "hep_robustness_whiten_e6" / "robustness_all.csv")
    e7 = load_rob(RUNS / "hep_robustness_whiten_e7" / "robustness_all.csv")
    e8 = load_rob(RUNS / "hep_robustness_whiten_e8" / "robustness_all.csv")
    e9 = load_rob(RUNS / "hep_robustness_whiten_e9" / "robustness_all.csv")  # periodic control (leak outside rotation)
    ret = lambda d, m: d[(m, 0.3)] / d[(m, 0.0)]
    clx = lambda d, m: d[(m, 0.0)]
    WINE, TEAL, ORANGE = "#882255", "#117755", "#E69F00"
    clamps = ["clampbn30", "Clamped (matched)", "clampbn60", "clampbn80", "Clamped"]
    controls = ([("FSVAE", e5, WINE, "o"), ("fsvaeR1", e6, WINE, "o"), ("fsvaeR2", e6, WINE, "o"),
                 ("fsvaeR3", e6, WINE, "o"), ("SmoothSat", e5, "black", "P"),
                 ("smoothsat2", e8, "black", "P"), ("smoothsatm", e8, "black", "P")]
                + [(m, e7, TEAL, "v") for m in clamps])
    band_lo = min(ret(d, m) for m, d, _c, _k in controls)
    band_hi = max(ret(d, m) for m, d, _c, _k in controls)

    fig = plt.figure(figsize=(14.8, 8.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.94, 1.06], wspace=0.24)

    # ---- (a) the clean-data landscape ----
    ax = fig.add_subplot(gs[0])
    sns.heatmap(M, annot=True, fmt=".3f", cmap="plasma", vmin=0.5, vmax=0.92,
                xticklabels=[rf"$\ell={d}$" for d in CDIMS], yticklabels=[lab(m) for m in methods],
                cbar_kws={"label": "Overall AUROC", "shrink": 0.85}, annot_kws={"size": 10},
                linewidths=0.4, ax=ax)
    ax.tick_params(axis="y", rotation=0, labelsize=12)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_title("(a) Clean data: simple methods lead", fontsize=14)

    # ---- (b) the payoff preview ----
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("white")
    ax2.grid(color="0.90", lw=0.8)
    for sp in ax2.spines.values():
        sp.set_color("0.4")
    ax2.axhspan(band_lo, band_hi, color="0.88", zorder=0)
    ax2.axhline(band_lo, color="0.55", ls="--", lw=0.9, zorder=1)
    ax2.axhline(band_hi, color="0.55", ls="--", lw=0.9, zorder=1)
    for m in ("IsolationForest", "QK-medians", "kNN"):
        _c, mk, labl = STYLE[m]
        ax2.scatter(clx(e5, m), ret(e5, m), s=90, color="0.55", marker=mk, edgecolor="white",
                    lw=0.7, zorder=2)
        ax2.annotate(labl, (clx(e5, m), ret(e5, m)), fontsize=10, color="0.45", xytext=(5, 4),
                     textcoords="offset points")
    cp = [(clx(e7, m), ret(e7, m)) for m in clamps]
    ax2.plot([p[0] for p in cp], [p[1] for p in cp], "-", color=TEAL, lw=1.6, zorder=3)
    for m, d, c, mk in controls:
        ax2.scatter(clx(d, m), ret(d, m), s=95, color=c, marker=mk, edgecolor="white", lw=0.8,
                    alpha=0.9, zorder=4)
    ax2.annotate("twelve classical-spiking\ncontrols, one band", (0.833, (band_lo + band_hi) / 2),
                 fontsize=11.5, color="0.25", ha="center", va="center")
    ax2.scatter(clx(e5, "QSVAE"), ret(e5, "QSVAE"), s=460, color=ORANGE, marker="o",
                edgecolor="black", lw=1.8, zorder=6)
    ax2.annotate("QSVAE", (clx(e5, "QSVAE"), ret(e5, "QSVAE")), fontsize=15, xytext=(-14, 8),
                 textcoords="offset points", ha="right")
    # periodic control: the second sin^2 membrane (leak outside the rotation) also escapes the band
    ax2.scatter(clx(e9, "Periodic"), ret(e9, "Periodic"), s=260, color=ORANGE, marker="D",
                edgecolor="black", lw=1.4, alpha=0.9, zorder=6)
    ax2.annotate("Periodic\n(leak outside)", (clx(e9, "Periodic"), ret(e9, "Periodic")), fontsize=11,
                 color="#7a4a00", xytext=(10, -30), textcoords="offset points")
    ax2.set_xlabel(r"Clean AUROC")
    ax2.set_ylabel(r"Retention at $\sigma=0.3$ (fair noise)")
    ax2.set_xlim(0.815, 0.90)
    ax2.set_ylim(0.70, 0.985)
    ax2.set_title(r"(b) Under fair noise: both $\sin^2$ membranes leave the control band", fontsize=14)

    fig.tight_layout()
    _save(fig, "fig1_composite")


if __name__ == "__main__":
    set_style()
    fig_e1()
    fig_e4()
    fig_e2()
    fig_membranes()
    fig1_composite()
    print("done")
