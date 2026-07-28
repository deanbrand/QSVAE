"""Precondition gate: do LEARNED anomaly detectors genuinely beat the model-free
*latent* statistics on the real Belis/Wozniak AE latents?

The benchmark is only informative if learned models matter on this LHC new-physics
task. This gate confirms (or refutes) that on the real data BEFORE the multi-seed
FSVAE/QSVAE + quantum runs.

It builds the real HEP cache (capped for speed -> exercises ``hep.py``/config/cache end-to-end
on the shipped HDF5 latents), then scores, per BSM signal and overall:
  - SIMPLE (model-free, fit-free):  latent energy mean(z^2), L2 norm, max|z|
  - DISTANCE (closed-form):         Mahalanobis-to-background
  - LEARNED:                        IsolationForest + the PyOD suite (ECOD/COPOD/HBOS/LOF/kNN/
                                    DeepSVDD/AutoEncoder); the AutoEncoder is the analogue of the
                                    Belis et al. classical AE-recon baseline (their AUC ~0.75).
Metrics: AUROC, inverse background efficiency 1/eps_b at eps_s=0.8, and SIC at eps_b=1e-2.

Run yourself (a few minutes; trains two small NNs):
  uv run python -m qsvae.hep_gate
  uv run python -m qsvae.hep_gate --latent-dim 16 --max-normal 30000 --max-test 15000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES_HEP, PROJECT_ROOT, DataConfig
from .evaluate import auroc, inv_bkg_eff_at_sig_eff, sic_at_fpr
from .hep import load_or_build_hep_cache

SIMPLE = {"energy mean z^2", "L2 norm", "max|z|"}  # the "one-liner" latent statistics


def _mahalanobis(Xtr: np.ndarray, X: np.ndarray) -> np.ndarray:
    mu = Xtr.mean(axis=0)
    cov = np.cov(Xtr, rowvar=False) + 1e-6 * np.eye(Xtr.shape[1])
    cinv = np.linalg.pinv(cov)
    d = X - mu
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, cinv, d), 0.0))


def _learned_scores(Xtr: np.ndarray, Xte: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """IsolationForest + the PyOD strong-AD suite, fit on background-train, scored on test."""
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    out: dict[str, np.ndarray] = {}
    ifm = IsolationForest(n_estimators=400, random_state=seed, n_jobs=-1).fit(Xtr)
    out["IsolationForest"] = -ifm.decision_function(Xte).astype(np.float64)

    scaler = StandardScaler().fit(Xtr)
    Ztr = np.nan_to_num(scaler.transform(Xtr))
    Zte = np.nan_to_num(scaler.transform(Xte))
    nf = Ztr.shape[1]
    k = int(max(5, min(50, len(Ztr) // 20)))

    from pyod.models.auto_encoder import AutoEncoder
    from pyod.models.copod import COPOD
    from pyod.models.deep_svdd import DeepSVDD
    from pyod.models.ecod import ECOD
    from pyod.models.hbos import HBOS
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF

    detectors = {
        "ECOD": lambda: ECOD(),
        "COPOD": lambda: COPOD(),
        "HBOS": lambda: HBOS(),
        "LOF": lambda: LOF(n_neighbors=k),
        "kNN": lambda: KNN(n_neighbors=k),
        "DeepSVDD": lambda: DeepSVDD(n_features=nf, epochs=50, batch_size=64, verbose=0,
                                     preprocessing=False, random_state=seed),
        "AutoEncoder (~seed-paper AE)": lambda: AutoEncoder(epoch_num=40, batch_size=64, verbose=0,
                                                            preprocessing=False, random_state=seed),
    }
    for name, make in detectors.items():
        try:
            m = make()
            m.fit(Ztr)
            out[name] = np.asarray(m.decision_function(Zte), np.float64)
        except Exception as e:  # a flaky detector must not sink the gate
            print(f"  [warn] {name} skipped: {str(e)[:120]}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Precondition gate (learned vs simple, HEP latents)")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--max-normal", type=int, default=30000, help="cap background-train pool")
    ap.add_argument("--max-test", type=int, default=15000, help="cap per-class test size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "hep_gate"))
    args = ap.parse_args(argv)

    cfg = DataConfig(dataset="hep", input_mode="features", hep_latent_dim=args.latent_dim,
                     hep_signal="all", hep_max_normal=args.max_normal, hep_max_test=args.max_test)
    cache = load_or_build_hep_cache(cfg)
    tr, te = cache["train"], cache["test"]
    Xtr = tr["X"].astype(np.float64)
    Xte = te["X"].astype(np.float64)
    y = te["y"]
    bkg = y == 0
    print(f"\nHEP precondition gate (l={args.latent_dim}, width={Xtr.shape[1]}): "
          f"{len(Xtr)} bkg-train; test {int(bkg.sum())} bkg + "
          f"{[CLASSES_HEP[c] for c in np.unique(y) if c != 0]}")

    scores: dict[str, np.ndarray] = {
        "energy mean z^2": te["chi2"].astype(np.float64),
        "L2 norm": te["chi2_smooth"].astype(np.float64),
        "max|z|": te["vonneumann"].astype(np.float64),
        "Mahalanobis (bkg)": _mahalanobis(Xtr, Xte),
    }
    scores.update(_learned_scores(Xtr, Xte, args.seed))

    sig_classes = [int(c) for c in np.unique(y) if c != 0]
    targets = [("Overall", (y != 0))] + [(CLASSES_HEP[c], (y == c)) for c in sig_classes]

    rows = []
    verdict_lines = []
    for name, is_sig in targets:
        sel = bkg | is_sig
        yy = is_sig[sel].astype(int)
        per = []
        for meth, s in scores.items():
            ss = s[sel]
            kind = "simple" if meth in SIMPLE else ("dist" if meth.startswith("Mahalanobis") else "learned")
            a = auroc(yy, ss)
            per.append({"signal": name, "method": meth, "kind": kind, "auroc": a,
                        "ibe80": inv_bkg_eff_at_sig_eff(yy, ss, 0.8), "sic_1em2": sic_at_fpr(yy, ss, 1e-2)})
        per.sort(key=lambda r: -r["auroc"])
        rows.extend(per)
        best_simple = max((r["auroc"] for r in per if r["kind"] == "simple"), default=float("nan"))
        best_learned = max((r["auroc"] for r in per if r["kind"] == "learned"), default=float("nan"))
        top = per[0]
        gap = best_learned - best_simple
        verdict_lines.append((name, best_learned, best_simple, gap, top["method"], top["kind"]))
        print(f"\n=== {name}  (n_sig={int(is_sig.sum())}) ===")
        for r in per:
            print(f"  [{r['kind']:7s}] {r['method']:30s} AUROC {r['auroc']:.3f}"
                  f"   1/eps_b@0.8 {r['ibe80']:8.1f}   SIC@1e-2 {r['sic_1em2']:5.2f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"l{args.latent_dim}"
    pd.DataFrame(rows).to_csv(out_dir / f"precondition_{tag}.csv", index=False)

    print("\n================ PRECONDITION VERDICT ================")
    md = ["# Precondition gate — learned vs simple (HEP AE latents)", "",
          f"Latent l={args.latent_dim} (width {Xtr.shape[1]}); background-train {len(Xtr)}; "
          f"per-class test cap {args.max_test}. Best-AUROC method per signal; "
          "gate passes when LEARNED > SIMPLE.", "",
          "| Signal | best LEARNED | best SIMPLE | gap | top method (kind) | gate |",
          "|---|---|---|---|---|---|"]
    n_pass = 0
    for name, bl, bs, gap, topm, topk in verdict_lines:
        ok = bl > bs
        n_pass += int(ok and name != "Overall")
        flag = "PASS" if ok else "FAIL"
        print(f"  {name:10s}: learned {bl:.3f} vs simple {bs:.3f}  (gap {gap:+.3f})  "
              f"top={topm} [{topk}]  -> {flag}")
        md.append(f"| {name} | {bl:.3f} | {bs:.3f} | {gap:+.3f} | {topm} ({topk}) | {flag} |")
    n_sig = len(sig_classes)
    overall_pass = all(bl > bs for nm, bl, bs, *_ in verdict_lines)
    md += ["", f"**Per-signal passes:** {n_pass}/{n_sig}. "
           f"**Overall:** {'PASS — learned beats simple, the precondition holds' if overall_pass else 'MIXED — see per-signal'}."]
    (out_dir / f"precondition_{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nPer-signal PASS: {n_pass}/{n_sig}.  Wrote {out_dir / f'precondition_{tag}.md'}")


if __name__ == "__main__":
    main()
