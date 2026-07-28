#!/usr/bin/env python
"""Stress-test eval probes -- eval-only, from saved checkpoints.

Four parts, all at l=16, seeds {0,1,2}, geometry-respecting (energy-matched) fair noise:
  A) persignal.csv    per-signal + Overall AUROC at sigma in {0, 0.3} for the QSVAE and all ten
                       classical-spiking controls, plus IsolationForest  -> per-signal retention
                       and search metrics (1/eps_b, SIC) on the noised scores.
  B) sensitivity.csv  the input-to-score sensitivity probe: ALL eleven variants,
                       probe sigma in {0.05, 0.1, 0.2}, reporting the normalised S, the RAW |dS|,
                       std(S), Kendall tau and the mean |rank displacement| fraction of the score
                       ordering (rank stability is what AUROC depends on).
  C) gain.csv         the operating-regime probe: distribution of the QLIF drive angle
                       u = theta + mu (fraction beyond pi/2 and pi; local gain |sin u|/2) vs the
                       logistic control's gain g*m'(1-m') and the clamp's interior fraction.
Incremental (skips finished variantxseed work units). Run:  uv run python hep_stress_probes.py
"""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from qsvae.data import SplitArrays, load_or_build_cache
from qsvae.evaluate import score_split
from qsvae.hep_robustness import _load_model, _run_dir
from qsvae.models.layers import (ClampedLIFSpike, LIFSpike, PeriodicLIFSpike, QLIFSpike,
                                 SmoothSatLIFSpike)
from qsvae.utils import resolve_device, seed_everything

DIM = 16
SEEDS = [0, 1, 2]
SIG_NOISE = [0.0, 0.3]
SIG_PROBE = [0.05, 0.1, 0.2]
N_PROBE = 2500
N_DRAWS = 3
VARIANTS = ["fsvae", "qsvae", "clamped", "clampedm", "smoothsat",
            "clampbn30", "clampbn60", "clampbn80", "fsvaeR1", "fsvaeR2", "fsvaeR3",
            "smoothsat2", "smoothsatm",  # E8: slope-matched (g=2) and firing-matched logistic controls
            "periodic"]                  # E9: sin^2 rotation, leak OUTSIDE the rotation
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "hep_stress_probes"
CLASSES = {1: "NarrowG", 2: "BroadG", 3: "AtoHZ"}  # cache y: 0 = background


def _append(path, header, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def _done(path, key):
    if not path.exists():
        return False
    with open(path, newline="") as f:
        return any(r and r[0] == key[0] and r[1] == key[1] for r in list(csv.reader(f))[1:])


def _search(y01, s):
    sig, bkg = s[y01 == 1], s[y01 == 0]
    out = {}
    for es in (0.6, 0.8):
        thr = np.quantile(sig, 1 - es)
        eb = float(np.mean(bkg >= thr))
        out[f"ibe{int(es*100)}"] = (1 / eb) if eb > 0 else np.inf
    for eb in (1e-2, 1e-3):
        thr = np.quantile(bkg, 1 - eb)
        out[f"sic{eb:.0e}"] = float(np.mean(sig >= thr)) / np.sqrt(eb)
    return out


def main():
    device = resolve_device(None)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    cfg0, _ = _load_model(_run_dir("qsvae", DIM, 0), device, 0)
    cache = load_or_build_cache(cfg0.data)
    tr, td = cache["train"], cache["test"]
    std = tr["X"].astype(np.float64).std(axis=0)
    scale = (std / np.sqrt(np.mean(std ** 2) + 1e-12)).astype(np.float32)
    y = td["y"]
    y01 = (y != 0).astype(int)

    # shared noised test sets (full test, per noise sigma; one fixed draw, same for every model)
    noised = {sg: td["X"].astype(np.float32) if sg == 0 else
              (td["X"] + sg * scale[None, :] * rng.standard_normal(td["X"].shape)).astype(np.float32)
              for sg in SIG_NOISE}
    # probe subsample + pre-drawn probe perturbations (shared across models)
    pidx = np.arange(min(N_PROBE, len(y)))
    psub = {k: v[pidx] for k, v in td.items()}
    pX0 = psub["X"].astype(np.float32)
    pdeltas = {sp: [(sp * scale[None, :] * rng.standard_normal(pX0.shape)).astype(np.float32)
                    for _ in range(N_DRAWS)] for sp in SIG_PROBE}

    per_path, sen_path, gain_path = OUT / "persignal.csv", OUT / "sensitivity.csv", OUT / "gain.csv"
    per_hdr = ["variant", "seed", "sigma", "split", "auroc", "ibe60", "ibe80", "sic1e-02", "sic1e-03"]
    sen_hdr = ["variant", "seed", "sigma_probe", "S_norm", "dS_raw", "score_std", "kendall_tau", "rank_disp"]
    gain_hdr = ["variant", "seed", "frac_u_gt_pi2", "frac_u_gt_pi", "gain_mean", "gain_q90", "interior_frac"]

    # -- IsolationForest rows for part A (single fit; seed field '0')
    if not _done(per_path, ("IsolationForest", "0")):
        ifm = IsolationForest(n_estimators=400, random_state=0, n_jobs=-1).fit(tr["X"])
        rows = []
        for sg in SIG_NOISE:
            s = -ifm.decision_function(noised[sg])
            met = _search(y01, s)
            rows.append(["IsolationForest", 0, sg, "Overall", roc_auc_score(y01, s),
                         met["ibe60"], met["ibe80"], met["sic1e-02"], met["sic1e-03"]])
            for c, name in CLASSES.items():
                m = (y == 0) | (y == c)
                rows.append(["IsolationForest", 0, sg, name, roc_auc_score(y01[m], s[m]), "", "", "", ""])
        _append(per_path, per_hdr, rows)
        print("IsolationForest done")

    for var in VARIANTS:
        for sd in SEEDS:
            key = (var, str(sd))
            rd = _run_dir(var, DIM, sd)
            if not (rd / "checkpoint_best.pth").exists() and not (rd / "checkpoint_last.pth").exists():
                print(f"skip {var} s{sd}: no checkpoint")
                continue
            need_per, need_sen = not _done(per_path, key), not _done(sen_path, key)
            need_gain = (var in ("qsvae", "smoothsat", "clamped", "smoothsat2", "smoothsatm", "periodic")
                         and not _done(gain_path, key))
            if not (need_per or need_sen or need_gain):
                continue
            seed_everything(0)
            cfg, model = _load_model(rd, device, sd)

            if need_per:  # part A: per-signal + search metrics on the full test, sigma {0, 0.3}
                rows = []
                for sg in SIG_NOISE:
                    s = np.asarray(score_split(model, SplitArrays({**td, "X": noised[sg]}),
                                               cfg, device, "n")["elbo"])
                    met = _search(y01, s)
                    rows.append([var, sd, sg, "Overall", roc_auc_score(y01, s),
                                 met["ibe60"], met["ibe80"], met["sic1e-02"], met["sic1e-03"]])
                    for c, name in CLASSES.items():
                        m = (y == 0) | (y == c)
                        rows.append([var, sd, sg, name, roc_auc_score(y01[m], s[m]), "", "", "", ""])
                _append(per_path, per_hdr, rows)

            if need_sen:  # part B: hardened sensitivity (multi-sigma, raw, rank stability)
                s0 = np.asarray(score_split(model, SplitArrays({**psub, "X": pX0}),
                                            cfg, device, "n")["elbo"])
                sstd = float(s0.std())
                r0 = np.argsort(np.argsort(s0))
                rows = []
                for sp in SIG_PROBE:
                    dS, taus, disps = [], [], []
                    for d in pdeltas[sp]:
                        sk = np.asarray(score_split(model, SplitArrays({**psub, "X": pX0 + d}),
                                                    cfg, device, "n")["elbo"])
                        dS.append(np.mean(np.abs(sk - s0)))
                        taus.append(kendalltau(s0, sk).statistic)
                        rk = np.argsort(np.argsort(sk))
                        disps.append(np.mean(np.abs(rk - r0)) / len(s0))
                    rows.append([var, sd, sp, float(np.mean(dS)) / (sstd + 1e-12), float(np.mean(dS)),
                                 sstd, float(np.mean(taus)), float(np.mean(disps))])
                _append(sen_path, sen_hdr, rows)

            if need_gain:  # part C: operating-regime probe on the captured spike-layer inputs
                captured = []
                spike_types = (LIFSpike, QLIFSpike, ClampedLIFSpike, SmoothSatLIFSpike, PeriodicLIFSpike)
                hooks = [m.register_forward_hook(lambda mo, i, o, _c=captured: _c.append(i[0].detach()))
                         for m in model.modules() if isinstance(m, spike_types)]
                _ = score_split(model, SplitArrays({**psub, "X": pX0}), cfg, device, "n")
                for h in hooks:
                    h.remove()
                lam = math.exp(-1.0 / 60.0)
                thr = 0.75
                ssgain = float(getattr(cfg.model, "smoothsat_gain", 4.0))
                fr2 = frpi = gsum = n = 0.0
                gains = []
                interior = 0.0
                with torch.no_grad():
                    for xin in captured:
                        mem = torch.zeros(xin.shape[:-1], device=xin.device, dtype=xin.dtype)
                        for t in range(xin.shape[-1]):
                            mem = torch.where(mem >= thr, torch.zeros_like(mem), mem)
                            th = xin[..., t]
                            if var == "qsvae":
                                mu = 2.0 * torch.arcsin(torch.sqrt((lam * mem).clamp(0, 1)))
                                u = th + mu
                                g = 0.5 * torch.sin(u).abs()
                                fr2 += float((u.abs() > math.pi / 2).float().sum())
                                frpi += float((u.abs() > math.pi).float().sum())
                                mem = torch.sin(u / 2.0).pow(2)
                            elif var == "periodic":  # sin^2 rotation, leak-free angle, leak OUTSIDE (x lam)
                                phi = 2.0 * torch.arcsin(torch.sqrt(mem.clamp(0, 1)))
                                u = th + phi
                                g = 0.5 * lam * torch.sin(u).abs()
                                fr2 += float((u.abs() > math.pi / 2).float().sum())
                                frpi += float((u.abs() > math.pi).float().sum())
                                mem = lam * torch.sin(u / 2.0).pow(2)
                            elif var.startswith("smoothsat"):
                                u = lam * mem + th
                                mem = torch.sigmoid(ssgain * (u - 0.5))
                                g = ssgain * mem * (1 - mem)
                            else:  # clamped
                                u = lam * mem + th
                                interior += float(((u > 0) & (u < 1)).float().sum())
                                mem = u.clamp(0.0, 1.0)
                                g = ((u > 0) & (u < 1)).float()
                            gsum += float(g.sum())
                            gains.append(g.flatten().cpu())
                            n += g.numel()
                    allg = torch.cat(gains)
                    q90 = float(torch.quantile(allg[torch.randperm(len(allg))[:200000]], 0.9))
                _periodic_family = var in ("qsvae", "periodic")  # both carry the sin^2 fold-back angle
                _append(gain_path, gain_hdr,
                        [[var, sd, fr2 / n if _periodic_family else "", frpi / n if _periodic_family else "",
                          gsum / n, q90, interior / n if var == "clamped" else ""]])
            print(f"{var} s{sd} done")

    print("ALL PROBES COMPLETE ->", OUT)


if __name__ == "__main__":
    main()
