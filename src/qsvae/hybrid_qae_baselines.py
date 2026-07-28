r"""Hybrid quantum-classical autoencoder AD baselines — entangled + non-entangled.

A co-author-provided *hybrid* QAE (vendored verbatim as ``qsvae.hybrid_qae``): a fixed-qubit
data-reuploading PQC encoder (PauliZ + PauliX measurements) feeding a classical one-hidden-layer MLP
decoder, in two matched variants — with a nearest-neighbour CNOT ring (entangled) and without (non-ent).
We refer to it ONLY as the hybrid QAE (never by the author's name).

Because ``n_qubits`` (=4) is decoupled from the input width — the latent vector is chunked into
``ceil(width / n_qubits)`` re-uploading blocks — it is statevector-cheap at EVERY latent dim (4/8/16/32),
unlike the fully-quantum PQAE/BQAE (capped at l=8). One-class on QCD background; per-event reconstruction
MSE is the anomaly score, fed to the project's AUROC / 1-eps_b / SIC metrics.

What we changed from the colleague's original (report): (1) the MODEL is vendored verbatim — it was already
general, runnable, and well-tested (no corrections needed, unlike the QAE notebook fragments); (2) this
driver feeds our HEP cache (background ``train``/``val``, mixed ``test``) at all four dims through our
metric machinery; (3) raw di-jet latents in (-1, 1) with the model's own ``angle_scale=pi`` (no PCA, no
pre-scaling — the model embeds ``pi * features`` internally); (4) N_train = 400 to match the PQAE/BQAE QAE
family; multi-seed with early stopping (the colleague's built-in restore-best).

Run:  uv run python -m qsvae.hybrid_qae_baselines --latent-dim 4 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import CLASSES_HEP, PROJECT_ROOT, DataConfig
from .evaluate import auroc, inv_bkg_eff_at_sig_eff, sic_at_fpr
from .hep import load_or_build_hep_cache
from .hybrid_qae import build_model, score_samples, train_model

# display label -> the colleague's variant key
VARIANTS = [("Hybrid QAE (entangled)", "entangled"), ("Hybrid QAE (non-ent)", "non_entangled")]


def train_and_score(variant, input_dim, Xtr, Xval, Xte, *, n_qubits, n_layers, hidden_dim,
                    epochs, batch, lr, patience, device, seed):
    """Build + train one hybrid-QAE variant on background, return per-event recon-MSE scores on Xte.

    Inputs are RAW latents in (-1, 1); the model applies its own angle_scale=pi internally (do NOT pre-scale).
    """
    model = build_model(variant, input_dim=input_dim, n_qubits=n_qubits, n_layers=n_layers,
                        hidden_dim=hidden_dim, angle_scale=math.pi, quantum_device=device, seed=seed)
    train_model(model, Xtr, Xval, learning_rate=lr, batch_size=batch, n_epochs=epochs,
                seed=seed, patience=patience, print_every=999)
    return score_samples(model, Xte, batch_size=256)


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Hybrid QAE (entangled + non-entangled) AD baselines")
    ap.add_argument("--latent-dim", type=int, default=4, help="per-jet l; input width = 2*l features")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ntrain", type=int, default=400, help="background train (match the PQAE/BQAE family)")
    ap.add_argument("--nval", type=int, default=400, help="background val for early stopping")
    ap.add_argument("--ntest", type=int, default=720, help="per-class test")
    ap.add_argument("--n-qubits", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="lightning.qubit")
    ap.add_argument("--max-normal", type=int, default=10000)
    ap.add_argument("--max-test", type=int, default=5000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    width = 2 * int(args.latent_dim)
    cfg = DataConfig(dataset="hep", input_mode="features", hep_latent_dim=args.latent_dim,
                     hep_signal="all", hep_max_normal=args.max_normal, hep_max_test=args.max_test)
    cache = load_or_build_hep_cache(cfg)
    Xtr_all = cache["train"]["X"].astype(np.float32)   # background only, raw (-1,1)
    Xval_all = cache["val"]["X"].astype(np.float32)    # background only
    assert Xtr_all.shape[1] == width, f"width {Xtr_all.shape[1]} != 2*l {width}"
    Xval = Xval_all[:min(args.nval, len(Xval_all))]

    yte = cache["test"]["y"]
    Xte_all = cache["test"]["X"].astype(np.float32)
    rng = np.random.default_rng(0)
    sig_classes = [int(c) for c in np.unique(yte) if c != 0]
    sel = [rng.choice(np.where(yte == 0)[0], min(args.ntest, int((yte == 0).sum())), replace=False)]
    for c in sig_classes:
        sel.append(rng.choice(np.where(yte == c)[0], min(args.ntest, int((yte == c).sum())), replace=False))
    test_idx = np.concatenate(sel)
    Xte, yte = Xte_all[test_idx], yte[test_idx]
    bkg = yte == 0
    targets = [("Overall", yte != 0)] + [(CLASSES_HEP[c], yte == c) for c in sig_classes]

    print(f"Hybrid QAE (l={args.latent_dim}, width={width}, {args.n_qubits} qubits, "
          f"{math.ceil(width / args.n_qubits)} reuploading blocks): {len(targets)-1} signals, "
          f"ntrain={args.ntrain}, {len(args.seeds)} seeds")

    per_seed = []
    for label, variant in VARIANTS:
        for s in args.seeds:
            r = np.random.default_rng(s)
            Xtr = Xtr_all[np.sort(r.choice(len(Xtr_all), min(args.ntrain, len(Xtr_all)), replace=False))]
            print(f"  training {label} seed {s} ...")
            sc = train_and_score(variant, width, Xtr, Xval, Xte, n_qubits=args.n_qubits,
                                 n_layers=args.n_layers, hidden_dim=args.hidden_dim, epochs=args.epochs,
                                 batch=args.batch, lr=args.lr, patience=args.patience, device=args.device, seed=s)
            for name, is_sig in targets:
                m = bkg | is_sig
                y = is_sig[m].astype(int)
                per_seed.append((s, name, label, float(auroc(y, sc[m])),
                                 float(inv_bkg_eff_at_sig_eff(y, sc[m], 0.8)), float(sic_at_fpr(y, sc[m], 1e-2))))

    agg = defaultdict(lambda: ([], [], []))
    for _s, sig, meth, a, ibe, sic in per_seed:
        agg[(sig, meth)][0].append(a); agg[(sig, meth)][1].append(ibe); agg[(sig, meth)][2].append(sic)
    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "runs" / f"hep_hybridqae_l{args.latent_dim}")
    out_dir.mkdir(parents=True, exist_ok=True)
    order = [lab for lab, _v in VARIANTS]
    with (out_dir / "hybrid_qae_baselines.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", "method", "auroc", "auroc_std", "ibe80", "sic_1em2", "n_seeds", "qubits"])
        for name, _is in targets:
            for meth in order:
                if (name, meth) in agg:
                    a, ibe, sic = agg[(name, meth)]
                    w.writerow([name, meth, f"{np.mean(a):.4f}", f"{np.std(a):.4f}", f"{np.mean(ibe):.3f}",
                                f"{np.mean(sic):.3f}", len(args.seeds), args.n_qubits])
    for name, _is in targets:
        rows = [(m, np.mean(agg[(name, m)][0]), np.std(agg[(name, m)][0])) for m in order if (name, m) in agg]
        if rows:
            print(f"  {name}: " + "  ".join(f"{m} {a:.3f}±{sd:.3f}" for m, a, sd in rows))
    print(f"\nWrote {out_dir / 'hybrid_qae_baselines.csv'}")


if __name__ == "__main__":
    main()
