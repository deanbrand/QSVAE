"""Signal-attenuation sensitivity control (experiment E2).

The robustness result (hep_robustness_all) shows the QSVAE retains AUROC under input noise. The natural objection is
whether that is because the QSVAE TRACKS the signal through noise, or because its bounded sin^2 membrane is
insensitive to ANY input -- in which case a degenerate detector that ignores its input would also score
perfect noise-retention. This control morphs each signal event toward the background (attenuation factor
alpha in [0,1]; alpha=0 = full signal, alpha=1 = signal replaced by a background-distributed event) and
tracks AUROC(alpha). A detector that genuinely tracks the signal must lose discriminating power toward
AUROC=0.5 as the signal is removed; a degenerate / input-insensitive detector stays flat. We also report
the spread of the (min-max-normalised) anomaly score at alpha=0 -- a constant detector has ~0 score std.

Eval-only on the clean-trained models (no retraining). Run (GPU; a few minutes):
  uv run python -m qsvae.hep_sensitivity --dims 16 8
Output: runs/hep_sensitivity/sensitivity.{csv,md,png}.  Versioned; does not touch hep_robustness/.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .data import SplitArrays, load_or_build_cache
from .evaluate import auroc, score_split
from .hep import _simple_baselines
from .hep_eval import _mahalanobis
from .hep_robustness import _load_model, _run_dir
from .utils import resolve_device, seed_everything

RUNS = Path(__file__).resolve().parents[2] / "runs"
METHODS = ["Max|z| (one-liner)", "Mahalanobis", "kNN", "IsolationForest"]


def _attenuate(Xtest, sig_mask, Xbkg, alpha, rng):
    """Morph each signal event toward a random background-train event; background events unchanged.
    alpha=0 -> full signal; alpha=1 -> the signal event becomes a background-distributed event."""
    X = Xtest.copy()
    si = np.where(sig_mask)[0]
    pair = rng.choice(len(Xbkg), len(si))
    X[si] = (1.0 - alpha) * Xtest[si] + alpha * Xbkg[pair].astype(Xtest.dtype)
    return np.clip(X, -1.0, 1.0)


def _norm_std(sc):
    sc = np.asarray(sc, dtype=np.float64)
    rng = float(sc.max() - sc.min())
    return float(np.std((sc - sc.min()) / (rng + 1e-12)))


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="E2 signal-attenuation sensitivity control")
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--ntrain", type=int, default=3000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    seed_everything(0)
    out = RUNS / "hep_sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    rows, sstd = [], []  # (dim, method, alpha, auroc) ; (dim, method, clean score std)
    for dim in args.dims:
        cfg0, _ = _load_model(_run_dir("fsvae", dim, args.seeds[0]), device, args.seeds[0])
        cache = load_or_build_cache(cfg0.data)
        td = cache["test"]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(td["y"]), min(args.n_test, len(td["y"])), replace=False))
        sub = {k: v[idx] for k, v in td.items()}
        y = (sub["y"] != 0).astype(int)
        sig_mask = sub["y"] != 0
        Xtr = cache["train"]["X"].astype(np.float64)
        Xtr = Xtr[np.sort(rng.choice(len(Xtr), min(args.ntrain, len(Xtr)), replace=False))]

        scaler = StandardScaler().fit(Xtr)
        ifm = IsolationForest(n_estimators=400, random_state=0, n_jobs=-1).fit(Xtr)
        knn = None
        try:
            from pyod.models.knn import KNN
            knn = KNN(n_neighbors=int(max(5, min(50, len(Xtr) // 20))))
            knn.fit(np.nan_to_num(scaler.transform(Xtr)))
        except Exception as e:
            print(f"  [warn] kNN skipped: {str(e)[:80]}")
        spk = {v: [_load_model(_run_dir(v, dim, s), device, s) for s in args.seeds] for v in ("fsvae", "qsvae")}

        def score(method, X):
            if method == "Max|z| (one-liner)":
                return _simple_baselines(X)["vonneumann"]
            if method == "Mahalanobis":
                return _mahalanobis(Xtr, X)
            if method == "IsolationForest":
                return -ifm.decision_function(X)
            if method == "kNN":
                return knn.decision_function(np.nan_to_num(scaler.transform(X)))
            raise ValueError(method)

        print(f"l={dim}: detectors ready; sweeping {len(args.alphas)} attenuations x {len(y)} test ...")
        for a in args.alphas:
            Xa = _attenuate(sub["X"], sig_mask, Xtr, a, np.random.default_rng(100 + int(a * 1000)))
            for m in METHODS:
                if m == "kNN" and knn is None:
                    continue
                rows.append((dim, m, a, float(auroc(y, score(m, Xa)))))
            for v, lab in (("fsvae", "FSVAE"), ("qsvae", "QSVAE")):
                au = [auroc(y, score_split(mm, SplitArrays({**sub, "X": Xa}), c, device, "n")["elbo"])
                      for c, mm in spk[v]]
                rows.append((dim, lab, a, float(np.mean(au))))
            print(f"  alpha={a}: done")

        # degeneracy readout: spread of the anomaly score at alpha=0 (a constant detector ~ 0)
        for m in METHODS:
            if m == "kNN" and knn is None:
                continue
            sstd.append((dim, m, _norm_std(score(m, sub["X"]))))
        for v, lab in (("fsvae", "FSVAE"), ("qsvae", "QSVAE")):
            c, mm = spk[v][0]
            sstd.append((dim, lab, _norm_std(score_split(mm, SplitArrays(sub), c, device, "n")["elbo"])))

    _write(out, rows, sstd, args.alphas)
    print(f"\nWrote {out / 'sensitivity.csv'}")


def _write(out, rows, sstd, alphas):
    dims = sorted({d for d, *_ in rows})
    with (out / "sensitivity.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dim", "method", "alpha", "auroc"])
        for d, m, a, au in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
            w.writerow([d, m, a, f"{au:.4f}"])

    by = {}
    for d, m, a, au in rows:
        by.setdefault((d, m), {})[a] = au
    methods = list(dict.fromkeys(m for _d, m, _a, _au in rows))
    std_by = {(d, m): s for d, m, s in sstd}
    md = ["# E2 -- signal-attenuation sensitivity (AUROC vs alpha)", "",
          "alpha=0 = full signal; alpha=1 = each signal event morphed to a background-distributed event. A detector",
          "that TRACKS the signal must lose AUROC toward 0.5 as alpha->1; a degenerate / input-insensitive detector",
          "stays flat. `score std` = spread of the min-max-normalised anomaly score at alpha=0 (a constant detector ~0).", ""]
    for d in dims:
        md += [f"## l={d}", "",
               "| Method | " + " | ".join(f"a={a}" for a in alphas) + " | score std |",
               "|---|" + "---|" * (len(alphas) + 1)]
        present = [m for m in methods if (d, m) in by]
        present.sort(key=lambda m: -by[(d, m)].get(alphas[0], 0))
        for m in present:
            cells = " | ".join(f"{by[(d, m)].get(a, float('nan')):.3f}" for a in alphas)
            md.append(f"| {m} | {cells} | {std_by.get((d, m), float('nan')):.3f} |")
        md.append("")
    (out / "sensitivity.md").write_text("\n".join(md), encoding="utf-8")

    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        from qsvae import plotting
        plotting.set_pub_style()
        mpl.rcParams["text.usetex"] = False
        mpl.rcParams["font.serif"] = ["DejaVu Serif", "Times"]
        ds = dims
        fig, axes = plt.subplots(1, len(ds), figsize=(5.6 * len(ds), 4.8), squeeze=False)
        for j, d in enumerate(ds):
            ax = axes[0][j]
            for m in methods:
                if (d, m) not in by:
                    continue
                xs = [a for a in alphas if a in by[(d, m)]]
                ys = [by[(d, m)][a] for a in xs]
                spk = m in ("FSVAE", "QSVAE")
                ax.plot(xs, ys, marker="o", lw=2.6 if spk else 1.6, ls="-" if spk else "--", label=m,
                        alpha=0.95 if spk else 0.8)
            ax.axhline(0.5, color="grey", ls=":", lw=1)
            ax.set_xlabel("signal attenuation alpha")
            if j == 0:
                ax.set_ylabel("Overall AUROC")
            ax.set_title(f"l={d}", fontsize=13)
            if j == len(ds) - 1:
                ax.legend(fontsize=8, loc="upper right")
        fig.suptitle("E2 signal-attenuation sensitivity (AUROC -> 0.5 means the detector tracks the signal)", fontsize=13)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"sensitivity.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [warn] figure skipped: {str(e)[:100]}")


if __name__ == "__main__":
    main()
