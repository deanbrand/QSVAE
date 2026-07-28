"""QLIF strength probe: ROBUSTNESS to input perturbation (no new training).

Hypothesis (from QLIF's one established mechanism — it is a stronger REGULARISER): the QSVAE should
degrade more GRACEFULLY than the FSVAE when the test latents are perturbed by noise. We add Gaussian
noise of increasing sigma to the (clean-trained) models' test inputs and track Overall AUROC. The SAME
noised inputs are scored by every model (FSVAE/QSVAE x seeds) for a fair comparison. We report both the
absolute AUROC(sigma) and the RETENTION AUROC(sigma)/AUROC(0) — the latter isolates graceful-degradation
from baseline level (be honest: QLIF's higher recon floor could trivially flatten its curve, so retention
is the fair lens, and we state that caveat).

Run:  uv run python -m qsvae.hep_robustness --dims 16 8 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import EvalConfig, PROJECT_ROOT, RunConfig
from .data import SplitArrays, load_or_build_cache
from .evaluate import auroc, score_split
from .models import build_model
from .utils import resolve_device, seed_everything

RUNS = PROJECT_ROOT / "runs"


def _run_dir(var: str, dim: int, seed: int) -> Path:
    base = f"hep_{var}" if dim == 16 else f"hep_{var}_l{dim}"  # l=16 runs are untagged
    return RUNS / f"{base}_s{seed}"


def _load_model(run_dir: Path, device, seed: int):
    cfg = RunConfig.load(run_dir / "config.json")
    cfg.eval = EvalConfig(mc_samples=1, batch_size=512, seed=seed, device=str(device))
    model = build_model(cfg.model).to(device)
    ckpt = run_dir / "checkpoint_best.pth"
    if not ckpt.exists():
        ckpt = run_dir / "checkpoint_last.pth"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return cfg, model


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="QLIF robustness-to-input-noise probe")
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--n-test", type=int, default=8000, help="random test subsample (fixed) for speed")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    seed_everything(0)
    out_dir = RUNS / "hep_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []  # (dim, var, seed, sigma, auroc)

    for dim in args.dims:
        # the test set is identical across seeds/variants (cfg.data has no model seed) -> build noised
        # inputs ONCE and score every model with the SAME perturbed data.
        cfg0, _ = _load_model(_run_dir("fsvae", dim, args.seeds[0]), device, args.seeds[0])
        td = load_or_build_cache(cfg0.data)["test"]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(td["y"]), min(args.n_test, len(td["y"])), replace=False))
        sub = {k: v[idx] for k, v in td.items()}
        y = (sub["y"] != 0).astype(int)
        noised = {}
        for sg in args.sigmas:
            noised[sg] = sub["X"] if sg == 0 else np.clip(
                sub["X"] + np.random.default_rng(int(sg * 1000) + 7).normal(0, sg, sub["X"].shape).astype(np.float32),
                -1.0, 1.0)
        print(f"\nl={dim}: test {len(y)} ({int((y==0).sum())} bkg / {int(y.sum())} sig); "
              f"sigmas={args.sigmas}")
        for var in ("fsvae", "qsvae"):
            for s in args.seeds:
                cfg, model = _load_model(_run_dir(var, dim, s), device, s)
                for sg in args.sigmas:
                    sa = SplitArrays({**sub, "X": noised[sg]})
                    sc = score_split(model, sa, cfg, device, "noise")
                    rows.append((dim, var.upper(), s, sg, auroc(y, sc["elbo"])))

    # aggregate mean±std over seeds, print + csv
    import csv
    with (out_dir / "robustness.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dim", "variant", "seed", "sigma", "auroc"])
        w.writerows(rows)
    agg = defaultdict(list)
    for dim, var, _s, sg, a in rows:
        agg[(dim, var, sg)].append(a)
    summary = {}
    for (dim, var, sg), aa in agg.items():
        summary[(dim, var, sg)] = (float(np.mean(aa)), float(np.std(aa, ddof=0)))

    md = ["# QLIF robustness-to-input-noise probe (Overall AUROC, mean±std over seeds)", "",
          "Same noised test inputs scored by FSVAE and QSVAE. `retention` = AUROC(σ)/AUROC(0). "
          "A more robust (regularised) model retains more. Caveat: QLIF's higher recon floor can flatten "
          "its curve trivially, so retention is the fair lens — read both columns.", ""]
    for dim in args.dims:
        md += [f"## ℓ={dim}", "", "| σ | FSVAE AUROC | FSVAE ret. | QSVAE AUROC | QSVAE ret. |",
               "|---|---|---|---|---|"]
        base = {v: summary[(dim, v, args.sigmas[0])][0] for v in ("FSVAE", "QSVAE")}
        print(f"\n=== l={dim} robustness (Overall AUROC mean±std; retention vs sigma=0) ===")
        print(f"  {'sigma':>6} | {'FSVAE':>14} {'ret':>5} | {'QSVAE':>14} {'ret':>5}")
        for sg in args.sigmas:
            fm, fs = summary[(dim, "FSVAE", sg)]
            qm, qs = summary[(dim, "QSVAE", sg)]
            fr, qr = fm / base["FSVAE"], qm / base["QSVAE"]
            print(f"  {sg:6.2f} | {fm:.3f}±{fs:.3f} {fr:5.2f} | {qm:.3f}±{qs:.3f} {qr:5.2f}")
            md.append(f"| {sg:.2f} | {fm:.3f} ± {fs:.3f} | {fr:.2f} | {qm:.3f} ± {qs:.3f} | {qr:.2f} |")
        # verdict: which retains more at the largest sigma
        sg_max = args.sigmas[-1]
        fr = summary[(dim, "FSVAE", sg_max)][0] / base["FSVAE"]
        qr = summary[(dim, "QSVAE", sg_max)][0] / base["QSVAE"]
        verdict = "QSVAE more robust" if qr > fr else "FSVAE more robust"
        md += ["", f"**At σ={sg_max}: FSVAE retains {fr:.2f}, QSVAE retains {qr:.2f} → {verdict}.**", ""]
        print(f"  -> at sigma={sg_max}: FSVAE retains {fr:.2f}, QSVAE retains {qr:.2f}  => {verdict}")
    (out_dir / "robustness.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {out_dir / 'robustness.md'}")


if __name__ == "__main__":
    main()
