"""Quantum anomaly-detection baselines on the AE latents, multi-seed.

Reproduces the three quantum AD methods of Belis/Woźniak et al. (Comm. Phys. 7:334, 2024;
github.com/vbelis/latent-ad-qml) on the SAME di-jet AE latents our spiking VAEs use, exposed
through the project's ``(Xtr, Xte) -> anomaly_scores`` convention so they slot into the
comparison table next to FSVAE/QSVAE/iForest/the model-free stats.

Their stack pins Qiskit 0.36 / qiskit-ignis / Qibo 0.1.10 (2022, incompatible with this Py3.12
env). We DON'T need it: the only quantum object is the kernel Gram matrix
``k(x_i,x_j) = |<0|U†(x_i)U(x_j)|0>|^2``; the rest is a classical ``sklearn.OneClassSVM`` on a
precomputed kernel. We reimplement their feature map (``u_dense_encoding``) in PennyLane and get the
Gram from statevector overlaps (N state sims + one matmul — NOT N^2 fidelity circuits).

Feature map (verbatim from their ``feature_map_circuits.u_dense_encoding``, linear entanglement),
per repetition (reps = L = 3 in the paper); n_qubits = per-jet latent dim ℓ, 2 features/qubit,
features = the raw latents in (-1,1) used directly as angles (NO scaling, as in their pipeline):
    for each qubit i:  U(pi/2, x[2i], x[2i+1])         # U == qiskit U == qml.U3(theta,phi,lambda)
    nearest-neighbour CNOT chain  (i -> i+1)
    for each qubit i:  U(x[2i], x[2i+1], 0)
The 'no entanglement' (NE) variant drops the CNOTs — the paper's key ablation. nu = 0.01.

MULTI-SEED: statevectors are computed ONCE for a fixed background pool + a fixed test pool; each
seed subsamples ``ntrain`` from the pool (and re-inits the clustering), so 5 seeds cost barely more
than one. Reports AUROC mean±std across seeds. Run:
  uv run python -m qsvae.quantum_baselines --latent-dim 16 --seeds 0 1 2 3 4
  uv run python -m qsvae.quantum_baselines --latent-dim 8 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pennylane as qml
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.svm import OneClassSVM

from .config import CLASSES_HEP, PROJECT_ROOT, DataConfig
from .evaluate import auroc, inv_bkg_eff_at_sig_eff
from .hep import load_or_build_hep_cache


# ----------------------------------------------------------------- quantum kernel
def _device(nqubits: int):
    try:
        return qml.device("lightning.qubit", wires=nqubits)
    except Exception:
        return qml.device("default.qubit", wires=nqubits)


def _statevector_fn(nqubits: int, reps: int, entanglement: str):
    """A qnode mapping a 2*nqubits feature vector -> the encoded statevector |psi(x)>."""
    dev = _device(nqubits)

    @qml.qnode(dev)
    def circuit(x):
        for _ in range(reps):
            for i in range(nqubits):
                qml.U3(np.pi / 2, x[2 * i], x[2 * i + 1], wires=i)  # U(pi/2, x_a, x_b)
            if entanglement == "linear":
                for i in range(nqubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            elif entanglement == "all":
                for i in range(nqubits):
                    for j in range(i + 1, nqubits):
                        qml.CNOT(wires=[i, j])
            for i in range(nqubits):
                qml.U3(x[2 * i], x[2 * i + 1], 0.0, wires=i)  # U(x_a, x_b, 0)
        return qml.state()

    return circuit


def _states(circ, X: np.ndarray) -> np.ndarray:
    """(N, 2^nqubits) complex64 stack of encoded statevectors."""
    return np.stack([np.asarray(circ(np.asarray(x, dtype=float)), dtype=np.complex64) for x in X])


def _gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """|<a_i|b_j>|^2 for state stacks A (Na,D), B (Nb,D)."""
    return (np.abs(A.conj() @ B.T) ** 2).astype(np.float64)


# ------------------------------------------------------------- quantum clustering (sim == classical)
def _l2norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0.0, 1.0, n)


def qkmeans_scores(Xtr, Xte, k=2, seed=0):
    """QK-means on a simulator == k-means on L2-normalised (amplitude-encoded) latents; anomaly score
    = distance to the nearest cluster centre."""
    km = KMeans(k, random_state=seed, n_init=10).fit(_l2norm(Xtr))
    return cdist(_l2norm(Xte), km.cluster_centers_).min(axis=1)


def _kmedians(X, k, seed, iters=50):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = cdist(X, C).argmin(axis=1)
        newC = np.array([np.median(X[a == j], axis=0) if (a == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C


def qkmedians_scores(Xtr, Xte, k=2, seed=0):
    """QK-medians on a simulator == k-medians on L2-normalised latents; score = min distance to centre."""
    C = _kmedians(_l2norm(Xtr), k, seed)
    return cdist(_l2norm(Xte), C).min(axis=1)


# ----------------------------------------------------------------------------- driver
METHOD_ORDER = ["Q-kernel (linear ent)", "Q-kernel (no ent)", "Classical RBF OCSVM",
                "QK-means (sim)", "QK-medians (sim)"]
MAX_KERNEL_NQUBITS = 20  # statevector overlap needs 2^n amplitudes/sample; beyond this the kernel is
#                          infeasible to simulate -> run clustering + RBF only (a real quantum-sim limit)


def _agg(per_seed):
    """[(seed, signal, method, auroc, ibe80)] -> {(signal,method): (auroc_mean, auroc_std, ibe_mean)}."""
    acc = defaultdict(lambda: ([], []))
    for _s, sig, meth, a, ibe in per_seed:
        acc[(sig, meth)][0].append(a)
        acc[(sig, meth)][1].append(ibe)
    return {k: (float(np.mean(a)), float(np.std(a, ddof=0)), float(np.mean(i))) for k, (a, i) in acc.items()}


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Stage-4 quantum AD baselines (Belis/Woźniak reproduction)")
    ap.add_argument("--latent-dim", type=int, default=16, help="per-jet latent l = n_qubits (8/16)")
    ap.add_argument("--reps", type=int, default=3, help="feature-map repetitions L (paper: 3)")
    ap.add_argument("--nu", type=float, default=0.01, help="OneClassSVM nu (paper: 0.01)")
    ap.add_argument("--ntrain", type=int, default=600, help="background-train samples / seed (paper: 600)")
    ap.add_argument("--ntest", type=int, default=720, help="per-class test samples (paper: 720 total)")
    ap.add_argument("--train-pool", type=int, default=1500, help="fixed bkg pool to subsample ntrain per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-normal", type=int, default=20000)
    ap.add_argument("--max-test", type=int, default=20000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    nq = int(args.latent_dim)  # n_qubits = per-jet latent dim (2 features/qubit -> width = 2*nq)
    cfg = DataConfig(dataset="hep", input_mode="features", hep_latent_dim=nq, hep_signal="all",
                     hep_max_normal=args.max_normal, hep_max_test=args.max_test)
    cache = load_or_build_hep_cache(cfg)
    Xtr_all = cache["train"]["X"].astype(np.float64)
    assert Xtr_all.shape[1] == 2 * nq, f"width {Xtr_all.shape[1]} != 2*nqubits {2*nq}"
    yte_all = cache["test"]["y"]
    Xte_all = cache["test"]["X"].astype(np.float64)
    sig_classes = [int(c) for c in np.unique(yte_all) if c != 0]

    r0 = np.random.default_rng(987654321)  # fixed pools (seed-independent); seeds vary only the ntrain subsample
    sel = [r0.choice(np.where(yte_all == 0)[0], min(args.ntest, int((yte_all == 0).sum())), replace=False)]
    for c in sig_classes:
        sel.append(r0.choice(np.where(yte_all == c)[0], min(args.ntest, int((yte_all == c).sum())), replace=False))
    test_idx = np.concatenate(sel)
    Xte, yte = Xte_all[test_idx], yte_all[test_idx]
    Xpool = Xtr_all[r0.choice(len(Xtr_all), min(args.train_pool, len(Xtr_all)), replace=False)]
    ntr = min(args.ntrain, len(Xpool))
    subs = {s: np.random.default_rng(s).choice(len(Xpool), ntr, replace=False) for s in args.seeds}
    bkg = yte == 0
    targets = [("Overall", yte != 0)] + [(CLASSES_HEP[c], yte == c) for c in sig_classes]
    print(f"Quantum baselines (l={nq}, n_qubits={nq}, reps={args.reps}, nu={args.nu}): pool {len(Xpool)} "
          f"-> ntrain {ntr} x {len(args.seeds)} seeds; test {int(bkg.sum())} bkg + "
          f"{[CLASSES_HEP[c] for c in sig_classes]} ({args.ntest}/class)")

    per_seed = []  # (seed, signal, method, auroc, ibe80)

    def _record(seed, meth, score):
        for name, is_sig in targets:
            m = bkg | is_sig
            y = is_sig[m].astype(int)
            per_seed.append((seed, name, meth, auroc(y, score[m]), inv_bkg_eff_at_sig_eff(y, score[m], 0.8)))

    # quantum kernels: states ONCE per entanglement variant (skipped when n_qubits exceeds the sim limit)
    if nq <= MAX_KERNEL_NQUBITS:
        for label, ent in (("Q-kernel (linear ent)", "linear"), ("Q-kernel (no ent)", "none")):
            print(f"  states for {label} ...")
            circ = _statevector_fn(nq, args.reps, ent)
            Psi_pool, Psi_test = _states(circ, Xpool), _states(circ, Xte)
            for s in args.seeds:
                Ptr = Psi_pool[subs[s]]
                ocsvm = OneClassSVM(kernel="precomputed", nu=args.nu).fit(_gram(Ptr, Ptr))
                _record(s, label, -ocsvm.decision_function(_gram(Psi_test, Ptr)))
            del Psi_pool, Psi_test
    else:
        print(f"  [skip] quantum kernel: n_qubits={nq} > {MAX_KERNEL_NQUBITS} (2^{nq} statevector infeasible); "
              f"running QK-means/medians + RBF only at l={nq}.")

    print("  classical RBF + QK-means/medians per seed ...")
    for s in args.seeds:
        Xtr = Xpool[subs[s]]
        _record(s, "Classical RBF OCSVM", -OneClassSVM(kernel="rbf", gamma="scale", nu=args.nu).fit(Xtr).decision_function(Xte))
        _record(s, "QK-means (sim)", qkmeans_scores(Xtr, Xte, 2, s))
        _record(s, "QK-medians (sim)", qkmedians_scores(Xtr, Xte, 2, s))

    agg = _agg(per_seed)
    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "runs" / f"hep_quantum_l{nq}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "quantum_baselines_perseed.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "signal", "method", "auroc", "ibe80"])
        w.writerows(per_seed)
    with (out_dir / "quantum_baselines.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", "method", "auroc", "auroc_std", "ibe80", "n_seeds"])
        for name, _is in targets:
            for meth in METHOD_ORDER:
                if (name, meth) in agg:
                    m, sd, ibe = agg[(name, meth)]
                    w.writerow([name, meth, f"{m:.4f}", f"{sd:.4f}", f"{ibe:.3f}", len(args.seeds)])

    def gm(sig, meth):
        return agg[(sig, meth)][0] if (sig, meth) in agg else float("nan")

    lines = [f"# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ={nq}", "",
             f"reps={args.reps}, nu={args.nu}, ntrain={ntr}, ntest={args.ntest}/class, seeds={args.seeds}. "
             "AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.", ""]
    for name, _is in targets:
        rows = sorted([(meth, *agg[(name, meth)]) for meth in METHOD_ORDER if (name, meth) in agg], key=lambda r: -r[1])
        print(f"\n=== {name} ===")
        for meth, m, sd, ibe in rows:
            print(f"  {meth:24s} AUROC {m:.3f} ± {sd:.3f}   1/eps_b@0.8 {ibe:6.1f}")
        lines += [f"## {name}", "", "| Method | AUROC | 1/ε_b@0.8 |", "|---|---|---|"]
        lines += [f"| {meth} | {m:.3f} ± {sd:.3f} | {ibe:.1f} |" for meth, m, sd, ibe in rows]
        lines.append("")
    qk, ne, rbf = gm("Overall", "Q-kernel (linear ent)"), gm("Overall", "Q-kernel (no ent)"), gm("Overall", "Classical RBF OCSVM")
    print(f"\n  Q-kernel(ent) {qk:.3f} vs RBF {rbf:.3f}; entanglement {qk:.3f} vs no-ent {ne:.3f}  (n_seeds={len(args.seeds)})")
    lines += ["## Reproduction checks (Overall)", "",
              f"- Q-kernel(ent) **{qk:.3f}** vs classical RBF **{rbf:.3f}** -> quantum {'beats' if qk > rbf else 'does not beat'} classical.",
              f"- Entanglement: linear **{qk:.3f}** vs no-ent **{ne:.3f}**."]
    (out_dir / "quantum_baselines.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out_dir / 'quantum_baselines.md'}")


if __name__ == "__main__":
    main()
