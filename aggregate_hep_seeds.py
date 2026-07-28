"""Aggregate multi-seed HEP (LHC AE-latent) runs into per-signal mean +/- std tables.

Reads ``runs/<variant>_s<seed>/results/metrics_overall.csv`` (which carries one row per
(signal, score): Overall + each BSM signal x each anomaly score) and collects AUROC,
1/eps_b@0.8 and SIC@1e-2 across seeds. Writes, under ``runs/hep_multiseed/``:
  - per-signal FSVAE-vs-QSVAE AUROC (mean +/- std) tables, and
  - a STABILITY summary (across-seed std of the headline ELBO score per signal) -- the
    central QSVAE claim is competitive accuracy at *lower* across-seed variance.
The model-free latent stats + iForest + Mahalanobis are seed-invariant (std ~ 0), a built-in
self-check; only the net-derived scores (recon/elbo/mmd/combined_z) carry training-seed variance.

Usage:
  uv run python aggregate_hep_seeds.py --variants hep_fsvae:FSVAE hep_qsvae:QSVAE --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"

SIGNAL_ORDER = ["Overall", "NarrowG", "BroadG", "AtoHZ"]
# Net-derived scores carry the seed variance; baselines are seed-invariant context.
NET_SCORES = ["elbo", "recon_obs", "combined_z", "mmd"]
BASE_SCORES = ["iforest", "mahalanobis", "chi2_smooth", "chi2", "vonneumann"]
SCORE_LABELS = {
    "elbo": "Spiking-VAE ELBO", "recon_obs": "Spiking-VAE recon",
    "combined_z": "Spiking-VAE recon+MMD", "mmd": "Spiking-VAE MMD",
    "iforest": "IsolationForest", "mahalanobis": "Mahalanobis (bkg)",
    "chi2_smooth": "Latent L2 (simple)", "chi2": "Latent energy (simple)",
    "vonneumann": "Max|z| (simple)",
}
HEADLINE = "elbo"


def _read(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """(signal, score) -> {auroc, ibe80, sic_1em2}."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["signal"], r["score"])] = {
                "auroc": float(r["auroc"]),
                "ibe80": float(r.get("ibe80", "nan")),
                "sic_1em2": float(r.get("sic_1em2", "nan")),
            }
    return out


def _ms(vals: list[float]) -> tuple[float, float]:
    a = [v for v in vals if v == v]
    return (float(np.mean(a)), float(np.std(a, ddof=0))) if a else (float("nan"), float("nan"))


def aggregate(variants: list[tuple[str, str]], seeds: list[int], out_name: str = "hep_multiseed") -> None:
    # prefix -> {(signal, score) -> {metric -> [per seed]}}
    coll: dict[str, dict[tuple[str, str], dict[str, list[float]]]] = {}
    found: dict[str, list[int]] = {}
    for prefix, _label in variants:
        d: dict[tuple[str, str], dict[str, list[float]]] = {}
        present: list[int] = []
        for s in seeds:
            mpath = RUNS / f"{prefix}_s{s}" / "results" / "metrics_overall.csv"
            if not mpath.exists():
                print(f"  [skip] missing {mpath}")
                continue
            present.append(s)
            for key, metrics in _read(mpath).items():
                slot = d.setdefault(key, {"auroc": [], "ibe80": [], "sic_1em2": []})
                for mk, mv in metrics.items():
                    slot[mk].append(mv)
        coll[prefix] = d
        found[prefix] = present
        print(f"{prefix}: {len(present)} seeds {present}")

    out_dir = RUNS / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE", "",
             "One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std "
             "across seeds (net-derived scores carry the training-seed variance; baselines are "
             "seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 "
             "(larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.", ""]
    csv_rows = [["signal", "score"]
                + [f"{lab}_auroc_mean" for _, lab in variants] + [f"{lab}_auroc_std" for _, lab in variants]
                + [f"{lab}_ibe80_mean" for _, lab in variants]]

    present_signals = [sg for sg in SIGNAL_ORDER
                       if any((sg, HEADLINE) in coll[p] for p, _ in variants)]
    for sg in present_signals:
        lines += [f"## {sg}", "",
                  "| Score | " + " | ".join(f"{lab} AUROC" for _, lab in variants)
                  + " | " + " | ".join(f"{lab} 1/eps_b@0.8" for _, lab in variants) + " |",
                  "|" + "---|" * (1 + 2 * len(variants))]
        scores_here = [sc for sc in NET_SCORES + BASE_SCORES
                       if any((sg, sc) in coll[p] for p, _ in variants)]
        for sc in scores_here:
            auroc_cells, ibe_cells = [], []
            row_means, row_stds, row_ibe = [], [], []
            for p, _ in variants:
                slot = coll[p].get((sg, sc))
                if slot:
                    am, asd = _ms(slot["auroc"])
                    im, _isd = _ms(slot["ibe80"])
                    auroc_cells.append(f"{am:.3f} ± {asd:.3f}")
                    ibe_cells.append(f"{im:.1f}")
                    row_means.append(f"{am:.6f}"); row_stds.append(f"{asd:.6f}"); row_ibe.append(f"{im:.4f}")
                else:
                    auroc_cells.append("--"); ibe_cells.append("--")
                    row_means.append(""); row_stds.append(""); row_ibe.append("")
            lines.append(f"| {SCORE_LABELS.get(sc, sc)} | " + " | ".join(auroc_cells)
                         + " | " + " | ".join(ibe_cells) + " |")
            csv_rows.append([sg, sc] + row_means + row_stds + row_ibe)
        lines.append("")

    # --- STABILITY summary: across-seed std of the headline ELBO, per signal ---
    lines += ["## Stability summary -- across-seed std of the headline ELBO AUROC", "",
              "| Signal | " + " | ".join(f"{lab} mean" for _, lab in variants)
              + " | " + " | ".join(f"{lab} STD" for _, lab in variants) + " | steadier |",
              "|" + "---|" * (1 + 2 * len(variants) + 1)]
    for sg in present_signals:
        means, stds = [], []
        for p, _ in variants:
            slot = coll[p].get((sg, HEADLINE))
            m, sd = _ms(slot["auroc"]) if slot else (float("nan"), float("nan"))
            means.append(m); stds.append(sd)
        steadier = variants[int(np.nanargmin(stds))][1] if any(s == s for s in stds) else "--"
        lines.append(f"| {sg} | " + " | ".join(f"{m:.3f}" for m in means)
                     + " | " + " | ".join(f"{s:.4f}" for s in stds) + f" | {steadier} |")

    (out_dir / "hep_multiseed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out_dir / "hep_multiseed.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows(csv_rows)
    print(f"\nWrote {out_dir / 'hep_multiseed.md'}")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["hep_fsvae:FSVAE", "hep_qsvae:QSVAE"],
                    help="prefix:Label pairs; run dirs are <prefix>_s<seed>")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-name", default="hep_multiseed", help="output dir under runs/ (e.g. hep_multiseed_l8)")
    args = ap.parse_args()
    variants = [(v.split(":")[0], v.split(":")[1] if ":" in v else v.split(":")[0])
                for v in args.variants]
    aggregate(variants, args.seeds, args.out_name)


if __name__ == "__main__":
    main()
