#!/usr/bin/env python
"""Bootstrap CIs and search-relevant low-FPR metrics from the saved per-event test scores.

Reads runs/hep_<variant>_s<seed>/results/scores_test.csv (per-event score columns + is_anomaly + class) and
computes, per method, Overall and per-signal:
  - AUROC with a bootstrap 95% CI (test-set resampling),
  - 1/eps_b at fixed signal efficiency eps_s in {0.6, 0.8}   (inverse background efficiency; Belis),
  - SIC = eps_s / sqrt(eps_b) at fixed background efficiency eps_b in {1e-2, 1e-3}  (Dark Machines),
plus a paired bootstrap test for the load-bearing tie/lead claims. Spiking variants are pooled over 5 seeds
(mean +/- across-seed std, and a bootstrap CI on the seed-averaged score); classical/model-free methods are
single fits (bootstrap CI only). No model, no GPU. Run:  uv run python hep_score_stats.py
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = RUNS / "hep_score_stats"
SEEDS = [0, 1, 2, 3, 4]
SIGNALS = ["NarrowG", "BroadG", "AtoHZ"]
N_BOOT = 1000
RNG = np.random.default_rng(0)

# spiking variants: the `elbo` column of each run is that model's anomaly score
SPIKING = {"FSVAE": "hep_fsvae", "QSVAE": "hep_qsvae", "Clamped": "hep_clamped", "ClampedM": "hep_clampedm"}
# single-fit columns present in every scores_test.csv (same test set / deterministic fit).
# Column names are historical: `chi2` IS the model-free L2/energy statistic (AUROC identical to the
# comparison pipeline's "Latent L2/energy"), `vonneumann` IS max|z| (per-signal AUROCs identical to 4 dp).
# `combined_z` is a model-derived combination, NOT a model-free baseline -- excluded.
SINGLE = {"IsolationForest": "iforest", "Mahalanobis": "mahalanobis",
          "L2 energy": "chi2", "Max|z| (one-liner)": "vonneumann"}


def _auroc(y, s):
    return roc_auc_score(y, s)


def _boot_ci(y, s, n=N_BOOT):
    y = np.asarray(y); s = np.asarray(s)
    idx = np.arange(len(y))
    stats = []
    for _ in range(n):
        b = RNG.choice(idx, size=len(idx), replace=True)
        if y[b].min() == y[b].max():
            continue
        stats.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _inv_bkg_eff(y, s, eps_s):
    """1/eps_b at fixed signal efficiency eps_s (higher score = more anomalous)."""
    sig = s[y == 1]; bkg = s[y == 0]
    thr = np.quantile(sig, 1.0 - eps_s)          # threshold admitting eps_s of signal
    eps_b = float(np.mean(bkg >= thr))
    return (1.0 / eps_b) if eps_b > 0 else np.inf


def _sic(y, s, eps_b):
    """Significance improvement eps_s / sqrt(eps_b) at fixed background efficiency eps_b."""
    sig = s[y == 1]; bkg = s[y == 0]
    thr = np.quantile(bkg, 1.0 - eps_b)          # threshold admitting eps_b of background
    eps_s = float(np.mean(sig >= thr))
    return eps_s / np.sqrt(eps_b)


def _splits(df):
    """yield (label, y, mask_df) for Overall and each signal-vs-background."""
    yield "Overall", df["is_anomaly"].to_numpy(), df
    for sig in SIGNALS:
        sub = df[df["class"].isin(["Background", sig])]
        yield sig, sub["is_anomaly"].to_numpy(), sub


def _search(y, s):
    return (_inv_bkg_eff(y, s, 0.6), _inv_bkg_eff(y, s, 0.8), _sic(y, s, 1e-2), _sic(y, s, 1e-3))


def _row_single(label, split, y, s):
    """Single-fit method: AUROC with a bootstrap CI over the test set + search metrics."""
    lo, hi = _boot_ci(y, s)
    ibe6, ibe8, s2, s3 = _search(y, s)
    return {"method": label, "split": split, "auroc": round(_auroc(y, s), 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "seed_std": "",
            "ibe_0.6": round(ibe6, 3), "ibe_0.8": round(ibe8, 3),
            "sic_1e-2": round(s2, 3), "sic_1e-3": round(s3, 3)}


def _row_spiking(label, split, per_seed):
    """Spiking variant: mean +/- across-seed std of each per-seed metric (consistent with Table 1)."""
    a = np.array([m[0] for m in per_seed]); ibe6 = np.array([m[1] for m in per_seed])
    ibe8 = np.array([m[2] for m in per_seed]); s2 = np.array([m[3] for m in per_seed])
    s3 = np.array([m[4] for m in per_seed])
    return {"method": label, "split": split, "auroc": round(float(a.mean()), 4),
            "ci_lo": "", "ci_hi": "", "seed_std": round(float(a.std()), 4),
            "ibe_0.6": round(float(ibe6.mean()), 3), "ibe_0.8": round(float(ibe8.mean()), 3),
            "sic_1e-2": round(float(s2.mean()), 3), "sic_1e-3": round(float(s3.mean()), 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(RUNS / "hep_qsvae_s0" / "results" / "scores_test.csv")  # for single-fit columns + labels
    rows = []

    split_names = [sp for sp, _, _ in _splits(ref)]

    # spiking variants: per-seed metrics -> mean +/- across-seed std (consistent with Table 1)
    for label, prefix in SPIKING.items():
        per_seed = {sp: [] for sp in split_names}
        n = 0
        for s in SEEDS:
            f = RUNS / f"{prefix}_s{s}" / "results" / "scores_test.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f); n += 1
            for sp, y, sub in _splits(d):
                col = d.loc[sub.index, "elbo"].to_numpy()
                per_seed[sp].append((_auroc(y, col), *_search(y, col)))
        if n == 0:
            print(f"skip {label}: no runs found")
            continue
        for sp in split_names:
            rows.append(_row_spiking(label, sp, per_seed[sp]))

    # single-fit methods (model-free + classical): AUROC with a bootstrap CI over the shared test set
    for label, col in SINGLE.items():
        if col not in ref.columns:
            continue
        for sp, y, sub in _splits(ref):
            rows.append(_row_single(label, sp, sub["is_anomaly"].to_numpy(), sub[col].to_numpy()))

    # paired bootstrap tests for the load-bearing tie/lead claims (Overall)
    def paired(colA, dfA, colB, dfB, nameA, nameB):
        y = dfA["is_anomaly"].to_numpy(); a = dfA[colA].to_numpy(); b = dfB[colB].to_numpy()
        idx = np.arange(len(y)); diffs = []
        for _ in range(N_BOOT):
            bi = RNG.choice(idx, size=len(idx), replace=True)
            if y[bi].min() == y[bi].max():
                continue
            diffs.append(roc_auc_score(y[bi], a[bi]) - roc_auc_score(y[bi], b[bi]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return {"comparison": f"{nameA} - {nameB}", "delta_auroc": round(float(np.mean(diffs)), 4),
                "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                "significant": "yes" if (lo > 0 or hi < 0) else "no (tie)"}

    fsvae0 = pd.read_csv(RUNS / "hep_fsvae_s0" / "results" / "scores_test.csv")
    qsvae0 = pd.read_csv(RUNS / "hep_qsvae_s0" / "results" / "scores_test.csv")
    paired_rows = [
        paired("elbo", fsvae0, "elbo", qsvae0, "FSVAE", "QSVAE"),
        paired("iforest", qsvae0, "elbo", qsvae0, "IsolationForest", "QSVAE"),
    ]

    with open(OUT / "score_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / "score_stats.md", "w") as f:
        f.write("# Per-event score statistics (bootstrap CIs + search metrics), l=16\n\n")
        f.write(f"AUROC with bootstrap 95% CI ({N_BOOT} resamples, single-fit methods); `seed_std` = "
                "across-seed std (spiking, 5 seeds);\n")
        f.write("`ibe_x` = 1/eps_b at signal efficiency x; `sic_y` = eps_s/sqrt(eps_b) at background efficiency y.\n\n")
        cols = ["method", "split", "auroc", "ci_lo", "ci_hi", "seed_std", "ibe_0.6", "ibe_0.8", "sic_1e-2", "sic_1e-3"]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
        f.write("\n## Paired bootstrap tests (Overall)\n\n")
        f.write("| comparison | delta_auroc | ci_lo | ci_hi | significant |\n|---|---|---|---|---|\n")
        for r in paired_rows:
            f.write("| " + " | ".join(str(r[c]) for c in ["comparison", "delta_auroc", "ci_lo", "ci_hi", "significant"]) + " |\n")
    print(f"wrote {OUT}/score_stats.csv and .md  ({len(rows)} rows)")
    for r in paired_rows:
        print(" paired:", r)


if __name__ == "__main__":
    main()
