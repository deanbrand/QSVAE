"""Mechanism + firing probe, eval-only from saved checkpoints.

For each spiking variant (5 seeds, l=16) it measures, on a fixed test subsample:
  - Firing: mean spiking-layer firing rate (mean +/- across-seed std) -- the trained firing rates the manuscript
         reports; needed to state the firing-matched control is genuinely matched.
  - Sensitivity: the normalised input->score sensitivity, i.e. how much the anomaly score moves per unit
         geometry-respecting input perturbation, RELATIVE to the model's own clean score scale:
             S = mean_events |score(x+delta) - score(x)|  /  std(score(x)),   delta = sigma * scale * N(0,1),
         with the same per-coordinate `scale` as the fair-noise sweep and a small sigma (local slope). A
         LOWER S means the scores are more decoupled from input perturbation -- the conjectured mechanism,
         now measured. Compared across QSVAE vs the bounded-classical clamps this isolates the sin^2 effect.

Run:  uv run python mechanism_probe.py   (writes runs/hep_mechanism/mechanism.csv + .md)
"""
import csv
from pathlib import Path

import numpy as np
import torch

from qsvae.data import SplitArrays, load_or_build_cache
from qsvae.evaluate import score_split
from qsvae.hep_robustness import _load_model, _run_dir
from qsvae.models.layers import (ClampedLIFSpike, LIFSpike, QLIFSpike, SmoothSatLIFSpike)
from qsvae.utils import resolve_device, seed_everything

VARIANTS = {"FSVAE": "fsvae", "QSVAE": "qsvae", "Clamped": "clamped",
            "ClampedM": "clampedm", "SmoothSat": "smoothsat"}
DIM = 16
SEEDS = [0, 1, 2]
N_TEST = 2500
SIGMA = 0.05      # small local perturbation (same shape as the fair-noise sweep)
N_DRAWS = 5
SPIKE_TYPES = (LIFSpike, QLIFSpike, ClampedLIFSpike, SmoothSatLIFSpike)


def _score(model, cfg, device, sub, X):
    """Score the test subsample `sub` (full dict, incl. mask) with its X replaced by `X`."""
    return score_split(model, SplitArrays({**sub, "X": X}), cfg, device, "n")["elbo"]


def main():
    device = torch.device("cpu")   # run on CPU to avoid contending with the user's GPU trainings
    out = Path(__file__).resolve().parent / "runs" / "hep_mechanism"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []

    # Load the shared test data + geometry scale ONCE (the data config is identical across every HEP l=16
    # run), and pre-draw the perturbations so every variant is probed with the same inputs.
    cfg0, _ = _load_model(_run_dir("qsvae", DIM, 0), device, 0)
    cache = load_or_build_cache(cfg0.data)
    std = cache["train"]["X"].astype(np.float64).std(axis=0)
    scale = (std / np.sqrt(np.mean(std ** 2) + 1e-12)).astype(np.float32)
    td = cache["test"]
    idx = np.arange(min(N_TEST, len(td["y"])))
    sub = {k: v[idx] for k, v in td.items()}
    X0 = sub["X"].astype(np.float32)
    deltas = [(SIGMA * scale[None, :] * rng.standard_normal(X0.shape)).astype(np.float32)
              for _ in range(N_DRAWS)]

    for label, var in VARIANTS.items():
        fires, sens = [], []
        for s in SEEDS:
            rd = _run_dir(var, DIM, s)
            if not (rd / "checkpoint_best.pth").exists() and not (rd / "checkpoint_last.pth").exists():
                continue
            seed_everything(0)
            cfg, model = _load_model(rd, device, s)

            # mean firing over all spiking layers
            rates = []
            hooks = [m.register_forward_hook(lambda mo, i, o, _r=rates: _r.append(float((o > 0).float().mean())))
                     for m in model.modules() if isinstance(m, SPIKE_TYPES)]
            s0 = np.asarray(_score(model, cfg, device, sub, X0), dtype=np.float64)
            for h in hooks:
                h.remove()
            fires.append(float(np.mean(rates)) if rates else np.nan)

            # normalised input->score sensitivity at small sigma (shared pre-drawn perturbations)
            sc = s0.std() + 1e-12
            dscore = [np.mean(np.abs(np.asarray(_score(model, cfg, device, sub, X0 + d), dtype=np.float64) - s0))
                      for d in deltas]
            sens.append(float(np.mean(dscore)) / sc)

        if not fires:
            print(f"skip {label}: no checkpoints")
            continue
        rows.append({
            "method": label,
            "firing_mean": round(float(np.nanmean(fires)), 4),
            "firing_std": round(float(np.nanstd(fires)), 4),
            "sensitivity_mean": round(float(np.mean(sens)), 4),
            "sensitivity_std": round(float(np.std(sens)), 4),
            "n_seeds": len(fires),
        })
        print(f"{label:9s} firing={rows[-1]['firing_mean']:.3f}+/-{rows[-1]['firing_std']:.3f}  "
              f"sensitivity={rows[-1]['sensitivity_mean']:.3f}+/-{rows[-1]['sensitivity_std']:.3f} "
              f"(n={len(fires)})")

    with open(out / "mechanism.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out / "mechanism.md", "w") as f:
        f.write("# Mechanism + firing probe (l=16)\n\n")
        f.write(f"`firing` = mean spiking-layer rate ({len(SEEDS)} seeds); `sensitivity` = mean |dscore| per "
                f"geometry-respecting input perturbation at sigma={SIGMA}, normalised by the clean score std "
                "(lower = scores more decoupled from input).\n\n")
        cols = ["method", "firing_mean", "firing_std", "sensitivity_mean", "sensitivity_std", "n_seeds"]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print("wrote", out / "mechanism.csv")


if __name__ == "__main__":
    main()
