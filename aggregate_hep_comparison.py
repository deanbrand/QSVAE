"""Assemble the unified cross-method comparison table (+ figure) for one latent dim.

Pulls per-signal AUROC / 1-eps_b@0.8 from every method family produced by the pipeline and merges
them into one grouped table — the paper's main result:
  - model-free latent one-liners + classical shallow/deep AD ........ runs/hep_gate/precondition_l<d>.csv
  - spiking VAEs (FSVAE/QSVAE), full data (5-seed mean±std) ......... runs/hep_multiseed[_l<d>]/hep_multiseed.csv
  - spiking VAEs at the quantum kernel's scale (N_train≈600) ........ runs/hep_{fsvae,qsvae}_n600_s0/...
  - true-quantum methods + their classical RBF reference (N=600) .... runs/hep_quantum_l<d>/quantum_baselines.csv
Each row is tagged by family + training scale (the N_train asymmetry is disclosed, not hidden). Missing
sources are skipped with a note, so this runs on partial data and is re-run as more lands.

Usage:  uv run python aggregate_hep_comparison.py --latent-dim 16
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SIGNALS = ["Overall", "NarrowG", "BroadG", "AtoHZ"]

# (display label, family, scale, source, source-key). Order = display order within the table.
ROSTER = [
    ("Latent L2 (one-liner)",      "model-free",       "fit-free", "gate",       "L2 norm"),
    ("Max|z| (one-liner)",         "model-free",       "fit-free", "gate",       "max|z|"),
    ("Mahalanobis-to-bkg",         "classical shallow", "~25k",    "gate",       "Mahalanobis (bkg)"),
    ("IsolationForest",            "classical shallow", "~25k",    "gate",       "IsolationForest"),
    ("kNN",                        "classical shallow", "~25k",    "gate",       "kNN"),
    ("AutoEncoder (deep)",         "classical deep",   "~25k",     "gate",       "AutoEncoder (~seed-paper AE)"),
    ("DeepSVDD (deep)",            "classical deep",   "~25k",     "gate",       "DeepSVDD"),
    ("FSVAE (spiking)",            "spiking",          "~13k",     "spiking15k", "FSVAE"),
    ("QSVAE (spiking, QLIF)",      "spiking",          "~13k",     "spiking15k", "QSVAE"),
    ("FSVAE (spiking)",            "spiking",          "600",      "spiking600", "fsvae"),
    ("QSVAE (spiking, QLIF)",      "spiking",          "600",      "spiking600", "qsvae"),
    ("Q-kernel (entangled)",       "quantum",          "600",      "quantum",    "Q-kernel (linear ent)"),
    ("Q-kernel (no entangle)",     "quantum",          "600",      "quantum",    "Q-kernel (no ent)"),
    ("QK-medians",                 "quantum",          "600",      "quantum",    "QK-medians (sim)"),
    ("QK-means",                   "quantum",          "600",      "quantum",    "QK-means (sim)"),
    ("Classical RBF-OCSVM (ref)",  "classical (q-ref)", "600",     "quantum",    "Classical RBF OCSVM"),
    ("PQAE (persistent)",          "quantum-AE",       "400",      "qae",        "PQAE (persistent)"),
    ("BQAE (bottleneck)",          "quantum-AE",       "400",      "qae",        "BQAE (bottleneck)"),
    ("Hybrid QAE (entangled)",     "quantum-AE",       "400",      "hybridqae",  "Hybrid QAE (entangled)"),
    ("Hybrid QAE (non-ent)",       "quantum-AE",       "400",      "hybridqae",  "Hybrid QAE (non-ent)"),
]
FAMILY_COLOR = {
    "model-free": "grey", "classical shallow": "blue", "classical deep": "sky",
    "spiking": "vermillion", "quantum": "bluish_green", "classical (q-ref)": "orange",
    "quantum-AE": "reddish_purple",
}


def _csv(path: Path):
    return list(csv.DictReader(path.open(newline=""))) if path.exists() else None


def _gate(dim):
    rows = _csv(RUNS / "hep_gate" / f"precondition_l{dim}.csv")
    if not rows:
        return None
    return {(r["signal"], r["method"]): (float(r["auroc"]), float(r.get("ibe80", "nan")), None) for r in rows}


def _quantum(dim):
    rows = _csv(RUNS / f"hep_quantum_l{dim}" / "quantum_baselines.csv")
    if not rows:
        return None
    out = {}
    for r in rows:
        sd = r.get("auroc_std", "")
        out[(r["signal"], r["method"])] = (float(r["auroc"]), float(r.get("ibe80", "nan")),
                                           float(sd) if sd not in ("", None) else None)
    return out


def _qae(dim):
    rows = _csv(RUNS / f"hep_qae_v2_l{dim}" / "qae_baselines.csv")
    if dim in (4, 8) and not rows:
        raise FileNotFoundError(f"corrected QAE results are required for l={dim}; run run_hep_qae.ps1")
    if not rows:
        return None
    out = {}
    for r in rows:
        sd = r.get("auroc_std", "")
        out[(r["signal"], r["method"])] = (float(r["auroc"]), float(r.get("ibe80", "nan")),
                                           float(sd) if sd not in ("", None) else None)
    return out


def _hybridqae(dim):
    rows = _csv(RUNS / f"hep_hybridqae_l{dim}" / "hybrid_qae_baselines.csv")
    if not rows:
        return None
    out = {}
    for r in rows:
        sd = r.get("auroc_std", "")
        out[(r["signal"], r["method"])] = (float(r["auroc"]), float(r.get("ibe80", "nan")),
                                           float(sd) if sd not in ("", None) else None)
    return out


def _spiking15k(dim):
    # the multi-seed aggregate (mean/std). l=16 lives in hep_multiseed/, others in hep_multiseed_l<d>/.
    for name in (f"hep_multiseed_l{dim}", "hep_multiseed"):
        rows = _csv(RUNS / name / "hep_multiseed.csv")
        if rows:
            break
    else:
        return None
    out = {}
    for r in rows:
        if r["score"] != "elbo":
            continue
        for lab in ("FSVAE", "QSVAE"):
            m, s = r.get(f"{lab}_auroc_mean", ""), r.get(f"{lab}_auroc_std", "")
            if m:
                out[(r["signal"], lab)] = (float(m), float(r.get(f"{lab}_ibe80_mean", "nan") or "nan"),
                                           float(s) if s else None)
    return out


def _spiking600(dim):
    # prefer the multi-seed aggregate (mean±std) from run_hep_n600.ps1; else the single-seed s0 run
    agg = _csv(RUNS / f"hep_n600_multiseed_l{dim}" / "hep_multiseed.csv")
    out = {}
    if agg:
        for r in agg:
            if r["score"] != "elbo":
                continue
            for lab, key in (("FSVAE", "fsvae"), ("QSVAE", "qsvae")):
                m, s = r.get(f"{lab}_auroc_mean", ""), r.get(f"{lab}_auroc_std", "")
                if m:
                    out[(r["signal"], key)] = (float(m), float(r.get(f"{lab}_ibe80_mean", "nan") or "nan"),
                                               float(s) if s else None)
        if out:
            return out
    for key in ("fsvae", "qsvae"):  # fallback: single-seed (dim-tagged, or untagged legacy l=16)
        cands = [f"hep_{key}_l{dim}_n600_s0"] + ([f"hep_{key}_n600_s0"] if dim == 16 else [])
        rows = None
        for c in cands:
            rows = _csv(RUNS / c / "results" / "metrics_overall.csv")
            if rows:
                break
        if not rows:
            continue
        for r in rows:
            if r["score"] == "elbo":
                out[(r["signal"], key)] = (float(r["auroc"]), float(r.get("ibe80", "nan")), None)
    return out or None


def main():
    try:  # Windows console is cp1252; our tables carry ℓ / ± / — -> force UTF-8 so prints don't crash
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--out", default=None, help="versioned output directory")
    args = ap.parse_args()
    d = args.latent_dim
    sources = {"gate": _gate(d), "quantum": _quantum(d), "spiking15k": _spiking15k(d),
               "spiking600": _spiking600(d), "qae": _qae(d), "hybridqae": _hybridqae(d)}
    for name, s in sources.items():
        print(f"  source {name}: {'OK' if s else 'MISSING'}")

    # build table rows present for THIS dim
    table = []  # (label, family, scale, {signal: (auroc, ibe, std)})
    for label, family, scale, src, key in ROSTER:
        s = sources.get(src)
        if not s:
            continue
        per_sig = {sig: s[(sig, key)] for sig in SIGNALS if (sig, key) in s}
        if per_sig:
            table.append((label, family, scale, per_sig))

    out_dir = Path(args.out) if args.out else RUNS / f"hep_comparison_l{d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- CSV (long form) ---
    with (out_dir / "comparison.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", "method", "family", "scale", "auroc", "auroc_std", "ibe80"])
        for label, family, scale, per_sig in table:
            for sig, (a, ibe, std) in per_sig.items():
                w.writerow([sig, label, family, scale, f"{a:.4f}", "" if std is None else f"{std:.4f}", f"{ibe:.3f}"])

    # --- Markdown: one block per signal, sorted by AUROC desc ---
    lines = [f"# Unified method comparison — LHC AE latents, ℓ={d}", "",
             "Per-signal AUROC. Uncertainty is the across-seed standard deviation where repeated fits "
             "exist: five seeds for the spiking rows; one or five for the quantum methods, depending on "
             "dimension; and three for the hybrid, PQAE, and BQAE rows. Rows without ± are single fits. "
             "`scale` = approximate N_train (the quantum kernel is N²-limited → 600). One-class on QCD "
             "background; each BSM signal is scored separately.", ""]
    for sig in SIGNALS:
        rowdat = [(lbl, fam, sc, ps[sig]) for (lbl, fam, sc, ps) in table if sig in ps]
        rowdat.sort(key=lambda r: -r[3][0])
        lines += [f"## {sig}", "", "| Method | Family | N_train | AUROC | 1/ε_b@0.8 |", "|---|---|---|---|---|"]
        for lbl, fam, sc, (a, ibe, std) in rowdat:
            astr = f"{a:.3f} ± {std:.3f}" if std is not None else f"{a:.3f}"
            lines.append(f"| {lbl} | {fam} | {sc} | {astr} | {ibe:.1f} |")
        lines.append("")
    (out_dir / "comparison.md").write_text("\n".join(lines), encoding="utf-8")

    # --- headline figure: Overall AUROC by method, coloured by family ---
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        from qsvae import plotting
        plotting.set_pub_style()
        mpl.rcParams["text.usetex"] = False  # labels carry |z|, ±, ℓ -> avoid the LaTeX engine here
        ov = [(lbl, fam, sc, ps["Overall"][0]) for (lbl, fam, sc, ps) in table if "Overall" in ps]
        ov.sort(key=lambda r: r[3])
        labels = [f"{l}  [{s}]" for l, _f, s, _a in ov]
        vals = [a for *_x, a in ov]
        cols = [plotting.OKABE_ITO.get(FAMILY_COLOR.get(f, "grey"), "#888888") for _l, f, _s, _a in ov]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.42 * len(ov))))
        ax.barh(labels, vals, color=cols)
        ax.axvline(0.5, color="grey", ls=":", lw=1)
        best_simple = max((a for _l, f, _s, a in ov if f == "model-free"), default=None)
        if best_simple:
            ax.axvline(best_simple, color="black", ls="--", lw=1, label=f"best one-liner ({best_simple:.3f})")
            ax.legend(loc="lower right", fontsize=10)
        ax.set_xlabel("AUROC (QCD background vs any BSM signal)")
        ax.set_xlim(0.6, 1.0)
        ax.set_title(f"LHC new-physics AD — unified comparison (ℓ={d})")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"comparison_overall.{ext}", dpi=300)
        plt.close(fig)
        print(f"  figure -> {out_dir / 'comparison_overall.pdf'}")
    except Exception as e:
        print(f"  [warn] figure skipped: {e}")

    print(f"\nWrote {out_dir / 'comparison.md'}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
