r"""Quantum-autoencoder AD baselines — PQAE (persistent) + BQAE (bottleneck).

Two colleague-provided variational quantum autoencoders, corrected from notebook fragments and
GENERALISED to arbitrary input width, then applied to our HEP AE latents through the same evaluation
machinery as every other method. Anomaly score = per-event reconstruction MSE (trained one-class on
QCD background), fed to the project's AUROC / 1-eps_b / SIC metrics.

The paper's settings are those of run_hep_qae.ps1 (ntrain 400, 20 epochs, seeds 0-2);
the module's bare defaults differ — use the driver to reproduce the paper.

PQAE (persistent): a QCNN that funnels through a 1-qubit topological bottleneck but reconstructs over
ALL n qubits (no trash discarded). latent=1 -> log2(n) hierarchical halving layers. total qubits = n.
BQAE (bottleneck): compress n inputs -> 1 latent, then a decoder EXPANDS 1 -> 2 -> ... -> n using
ancillas. reconstruction measured on the expanded output wires. total qubits = 2n - 1.

What we changed from the originals (report to the colleague): (1) added the missing imports + a runnable
train/score harness; (2) generalised the hardcoded 8-qubit topology to any n via log2(n) layers (PQAE)
and an n-1-ancilla binary expansion (BQAE); (3) NO PCA — we feed the RAW di-jet AE latents (every other
method does) with one qubit per feature, so n = the feature width = 2*latent_dim; (4) inputs scaled to
[-pi, pi] (latents * pi) to match the original ``x_hat = <Z>*pi`` reconstruction target; (5) batched
(broadcast) circuits + Adam; (6) multi-seed, our metric/operating-point machinery (= "a few thresholds").
Feasibility: statevector sim caps it — PQAE (n qubits) runs at l=4 (8q) and l=8 (16q); BQAE (2n-1 qubits)
runs at l=4 (15q); larger needs >~2^18 amplitudes and is skipped.

Run:  uv run python -m qsvae.qae_baselines --latent-dim 4 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from .config import CLASSES_HEP, PROJECT_ROOT, DataConfig
from .evaluate import auroc, inv_bkg_eff_at_sig_eff, sic_at_fpr
from .hep import load_or_build_hep_cache

MAX_QAE_QUBITS = 16  # statevector training cap (memory ~2^q * batch); above this we skip


def _halving_levels(n):
    """[(lower, upper)] hierarchical halving; final kept qubit (n-1) is the latent."""
    levels, active = [], list(range(n))
    while len(active) > 1:
        h = len(active) // 2
        levels.append((active[:h], active[h:]))
        active = active[h:]
    return levels


def make_pqae(n):
    """Persistent QAE on n qubits, latent 1: encode -> 1-qubit bottleneck -> decode, measure all n."""
    levels = _halving_levels(n)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(features, theta):
        k = 0
        qml.AngleEmbedding(features, wires=range(n))
        for i in range(n):
            qml.RX(theta[k + i], wires=i)
        k += n
        for lower, upper in levels:                      # encoder: halve, keep upper
            for a, b in zip(lower, upper):
                qml.CNOT(wires=[a, b])
            for w in upper:
                qml.RX(theta[k], wires=w); k += 1
        qml.RY(theta[k], wires=n - 1); k += 1            # encoder latent
        qml.RY(theta[k], wires=n - 1); k += 1            # decoder latent
        for lower, upper in reversed(levels):            # decoder: expand back
            for a, b in zip(lower, upper):
                qml.CNOT(wires=[b, a])
            for w in lower + upper:
                qml.RX(theta[k], wires=w); k += 1
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    return circ, 4 * n - 1, n, n  # circ, n_params, n_wires_total, n_out


def make_bqae(n_input):
    """Bottleneck QAE: compress n_input -> 1 latent, decode-expand to n_input outputs via ancillas."""
    enc_levels = _halving_levels(n_input)
    latent = n_input - 1
    total = 2 * n_input - 1
    dev = qml.device("default.qubit", wires=total)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(features, theta):
        k = 0
        qml.AngleEmbedding(features, wires=range(n_input))
        for i in range(n_input):
            qml.RX(theta[k + i], wires=i)
        k += n_input
        for lower, upper in enc_levels:
            for a, b in zip(lower, upper):
                qml.CNOT(wires=[a, b])
            for w in upper:
                qml.RX(theta[k], wires=w); k += 1
        qml.RY(theta[k], wires=latent); k += 1           # encoder latent
        qml.RY(theta[k], wires=latent); k += 1           # decoder latent
        output, nxt = [latent], n_input
        while len(output) < n_input:                     # binary expansion 1->2->...->n via ancillas
            new = []
            for w in output:
                qml.CNOT(wires=[w, nxt]); new.append(nxt); nxt += 1
            output = output + new
            for w in output:
                qml.RX(theta[k], wires=w); k += 1
        return [qml.expval(qml.PauliZ(w)) for w in output]

    return circ, 4 * n_input - 1, total, n_input


def _train(circ, n_params, Xtr, epochs, batch, lr, seed):
    # default.qubit + backprop, batched (broadcast over the data dimension) for speed.
    torch.manual_seed(seed)
    theta = torch.nn.Parameter(torch.rand(n_params) * (np.pi / 4))
    opt = torch.optim.Adam([theta], lr=lr)
    X = torch.tensor(Xtr, dtype=torch.float32)
    for ep in range(epochs):
        for i in torch.randperm(len(X)).split(batch):
            xb = X[i]
            opt.zero_grad()
            xhat = torch.stack(circ(xb, theta), dim=1) * np.pi
            loss = torch.mean((xhat - xb[:, :xhat.shape[1]]) ** 2)
            loss.backward()
            opt.step()
    return theta.detach()


def _score(circ, theta, Xte, batch=256):
    X = torch.tensor(Xte, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            xhat = torch.stack(circ(xb, theta), dim=1) * np.pi
            out.append(torch.mean((xhat - xb[:, :xhat.shape[1]]) ** 2, dim=1).numpy())
    return np.concatenate(out)  # per-event recon MSE; larger = more anomalous


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="PQAE + BQAE quantum-autoencoder AD baselines")
    ap.add_argument("--latent-dim", type=int, default=4, help="per-jet l; QAE input width = 2*l qubits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ntrain", type=int, default=600)
    ap.add_argument("--ntest", type=int, default=720, help="per-class test")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--max-normal", type=int, default=10000)
    ap.add_argument("--max-test", type=int, default=5000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    nq = 2 * int(args.latent_dim)  # one qubit per latent feature (no PCA)
    cfg = DataConfig(dataset="hep", input_mode="features", hep_latent_dim=args.latent_dim,
                     hep_signal="all", hep_max_normal=args.max_normal, hep_max_test=args.max_test)
    cache = load_or_build_hep_cache(cfg)
    rng = np.random.default_rng(0)
    Xtr_all = cache["train"]["X"].astype(np.float64) * np.pi  # scale latents (-1,1) -> (-pi,pi)
    assert Xtr_all.shape[1] == nq, f"width {Xtr_all.shape[1]} != 2*l {nq}"
    yte = cache["test"]["y"]
    Xte_all = cache["test"]["X"].astype(np.float64) * np.pi
    sig_classes = [int(c) for c in np.unique(yte) if c != 0]
    sel = [rng.choice(np.where(yte == 0)[0], min(args.ntest, int((yte == 0).sum())), replace=False)]
    for c in sig_classes:
        sel.append(rng.choice(np.where(yte == c)[0], min(args.ntest, int((yte == c).sum())), replace=False))
    test_idx = np.concatenate(sel)
    Xte, yte = Xte_all[test_idx], yte[test_idx]
    bkg = yte == 0
    targets = [("Overall", yte != 0)] + [(CLASSES_HEP[c], yte == c) for c in sig_classes]

    models = [("PQAE (persistent)", make_pqae, nq), ("BQAE (bottleneck)", make_bqae, 2 * nq - 1)]
    print(f"QAE baselines (l={args.latent_dim}, input width={nq} qubits): "
          f"{len(targets)-1} signals, ntrain={args.ntrain}, {len(args.seeds)} seeds")

    per_seed = []
    for label, maker, total_q in models:
        if total_q > MAX_QAE_QUBITS:
            print(f"  [skip] {label}: {total_q} qubits > {MAX_QAE_QUBITS} (statevector-infeasible at l={args.latent_dim})")
            continue
        circ, n_params, _w, _o = maker(nq)
        for s in args.seeds:
            r = np.random.default_rng(s)
            Xtr = Xtr_all[np.sort(r.choice(len(Xtr_all), min(args.ntrain, len(Xtr_all)), replace=False))]
            print(f"  training {label} ({total_q}q, {n_params} params) seed {s} ...")
            theta = _train(circ, n_params, Xtr, args.epochs, args.batch, args.lr, s)
            sc = _score(circ, theta, Xte)
            for name, is_sig in targets:
                m = bkg | is_sig
                y = is_sig[m].astype(int)
                per_seed.append((s, name, label, float(auroc(y, sc[m])),
                                 float(inv_bkg_eff_at_sig_eff(y, sc[m], 0.8)), float(sic_at_fpr(y, sc[m], 1e-2))))

    agg = defaultdict(lambda: ([], [], []))
    for _s, sig, meth, a, ibe, sic in per_seed:
        agg[(sig, meth)][0].append(a); agg[(sig, meth)][1].append(ibe); agg[(sig, meth)][2].append(sic)
    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "runs" / f"hep_qae_l{args.latent_dim}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "qae_baselines.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", "method", "auroc", "auroc_std", "ibe80", "sic_1em2", "n_seeds", "qubits"])
        order = [m for m, *_ in models]
        for name, _is in targets:
            for meth in order:
                if (name, meth) in agg:
                    a, ibe, sic = agg[(name, meth)]
                    tq = dict((m, q) for m, _mk, q in models)[meth]
                    w.writerow([name, meth, f"{np.mean(a):.4f}", f"{np.std(a):.4f}", f"{np.mean(ibe):.3f}",
                                f"{np.mean(sic):.3f}", len(args.seeds), tq])
    # console summary
    for name, _is in targets:
        rows = [(m, np.mean(agg[(name, m)][0]), np.std(agg[(name, m)][0])) for m, *_ in models if (name, m) in agg]
        if rows:
            print(f"  {name}: " + "  ".join(f"{m} {a:.3f}±{sd:.3f}" for m, a, sd in rows))
    print(f"\nWrote {out_dir / 'qae_baselines.csv'}")


if __name__ == "__main__":
    main()
