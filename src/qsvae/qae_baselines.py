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
method does) with one qubit per feature, so n = the feature width = 2*latent_dim; (4) map tanh latents
from [-1, 1] to RX angles in [0, pi], then reconstruct with arccos(clamp(<Z>)); (5) batched (broadcast)
circuits + Adam; (6) multi-seed, our metric/operating-point machinery (= "a few thresholds").
Feasibility: statevector sim caps it — PQAE (n qubits) runs at l=4 (8q) and l=8 (16q); BQAE (2n-1 qubits)
runs at l=4 (15q); larger needs >~2^18 amplitudes and is skipped.

Run the versioned paper matrix with:  powershell -File run_hep_qae.ps1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from .config import CLASSES_HEP, PROJECT_ROOT, DataConfig
from .evaluate import auroc, inv_bkg_eff_at_sig_eff, sic_at_fpr
from .hep import load_or_build_hep_cache

MAX_QAE_QUBITS = 16  # statevector training cap (memory ~2^q * batch); above this we skip
QAE_METHOD_VERSION = "angle_arccos_v2"
ACOS_EPS = 1e-7  # interior margin: keeps d/d<Z> arccos finite at numerical endpoints


def latent_to_angle(x: np.ndarray) -> np.ndarray:
    """Map native tanh latents from [-1, 1] to RX angles in [0, pi]."""
    z = np.asarray(x, dtype=np.float64)
    return 0.5 * np.pi * (np.clip(z, -1.0, 1.0) + 1.0)


def expectation_to_angle(expectation: torch.Tensor) -> torch.Tensor:
    """Recover the principal RX angle from Pauli-Z expectations."""
    bounded = torch.clamp(expectation, -1.0 + ACOS_EPS, 1.0 - ACOS_EPS)
    return torch.acos(bounded)


def clipping_stats(x: np.ndarray) -> dict[str, int | float]:
    """Count values that the tanh-to-angle map must clip."""
    z = np.asarray(x)
    below = int(np.count_nonzero(z < -1.0))
    above = int(np.count_nonzero(z > 1.0))
    total = int(z.size)
    return {
        "n_values": total,
        "n_below_minus_one": below,
        "n_above_plus_one": above,
        "n_clipped": below + above,
        "clipping_rate": (below + above) / total if total else 0.0,
    }


def _source_sha256(path: Path) -> str:
    data = path.read_bytes()
    try:
        data = data.decode("utf-8").replace("\r\n", "\n").encode("utf-8")
    except UnicodeDecodeError:
        pass
    return hashlib.sha256(data).hexdigest()


def _artifact_hashes(directory: Path, names: list[str]) -> dict[str, str]:
    return {name: _source_sha256(directory / name) for name in names}


def _verify_completion(fit_dir: Path, complete_path: Path) -> None:
    completion = json.loads(complete_path.read_text(encoding="utf-8"))
    artifacts = completion.get("artifacts")
    if not artifacts:
        raise RuntimeError(f"completion marker has no artifact manifest: {fit_dir}")
    for name, expected_hash in artifacts.items():
        path = fit_dir / name
        if not path.exists() or _source_sha256(path) != expected_hash:
            raise RuntimeError(f"completed fit has missing or changed artifact: {path}")


def _atomic_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    tmp.replace(path)


def _method_slug(label: str) -> str:
    return "pqae" if label.startswith("PQAE") else "bqae"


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
        qml.AngleEmbedding(features, wires=range(n), rotation="X")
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
        qml.AngleEmbedding(features, wires=range(n_input), rotation="X")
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


def _train(circ, n_params, Xtr, epochs, batch, lr, seed, *, return_history=False):
    # default.qubit + backprop, batched (broadcast over the data dimension) for speed.
    torch.manual_seed(seed)
    theta = torch.nn.Parameter(torch.rand(n_params) * (np.pi / 4))
    opt = torch.optim.Adam([theta], lr=lr)
    X = torch.tensor(Xtr, dtype=torch.float32)
    history = []
    for ep in range(epochs):
        loss_sum = 0.0
        n_seen = 0
        for i in torch.randperm(len(X)).split(batch):
            xb = X[i]
            opt.zero_grad()
            xhat = expectation_to_angle(torch.stack(circ(xb, theta), dim=1))
            loss = torch.mean((xhat - xb[:, :xhat.shape[1]]) ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite QAE loss at epoch {ep + 1}")
            loss.backward()
            if theta.grad is None or not torch.isfinite(theta.grad).all():
                raise FloatingPointError(f"non-finite QAE gradient at epoch {ep + 1}")
            opt.step()
            loss_sum += float(loss.detach()) * len(i)
            n_seen += len(i)
        history.append({"epoch": ep + 1, "loss": loss_sum / max(n_seen, 1)})
    trained = theta.detach()
    return (trained, history) if return_history else trained


def _score(circ, theta, Xte, batch=256):
    X = torch.tensor(Xte, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            xhat = expectation_to_angle(torch.stack(circ(xb, theta), dim=1))
            out.append(torch.mean((xhat - xb[:, :xhat.shape[1]]) ** 2, dim=1).numpy())
    scores = np.concatenate(out)  # per-event angle-domain recon MSE; larger = more anomalous
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite QAE anomaly score")
    return scores


def _read_metric_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "seed": int(row["seed"]),
                "signal": row["signal"],
                "method": row["method"],
                "auroc": float(row["auroc"]),
                "ibe80": float(row["ibe80"]),
                "sic_1em2": float(row["sic_1em2"]),
                "qubits": int(row["qubits"]),
            })
    return rows


def _write_clean_aggregates(out_dir: Path, per_seed: list[dict], targets, models) -> None:
    fields = ["seed", "signal", "method", "auroc", "ibe80", "sic_1em2", "qubits"]
    ordered = sorted(per_seed, key=lambda r: (r["signal"], r["method"], r["seed"]))
    _atomic_csv(out_dir / "qae_per_seed.csv", fields, ordered)

    agg = defaultdict(lambda: ([], [], []))
    seeds_by_key = defaultdict(set)
    for row in per_seed:
        key = (row["signal"], row["method"])
        agg[key][0].append(row["auroc"])
        agg[key][1].append(row["ibe80"])
        agg[key][2].append(row["sic_1em2"])
        seeds_by_key[key].add(row["seed"])

    qubits = {label: total_q for label, _maker, total_q in models}
    rows = []
    for name, _is_signal in targets:
        for method, _maker, _total_q in models:
            key = (name, method)
            if key not in agg:
                continue
            aucs, ibe80s, sics = agg[key]
            rows.append({
                "signal": name,
                "method": method,
                "auroc": f"{np.mean(aucs):.4f}",
                "auroc_std": f"{np.std(aucs):.4f}",
                "ibe80": f"{np.mean(ibe80s):.3f}",
                "sic_1em2": f"{np.mean(sics):.3f}",
                "n_seeds": len(seeds_by_key[key]),
                "qubits": qubits[method],
            })
    _atomic_csv(
        out_dir / "qae_baselines.csv",
        ["signal", "method", "auroc", "auroc_std", "ibe80", "sic_1em2", "n_seeds", "qubits"],
        rows,
    )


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
    ap.add_argument("--out", default=None, help="versioned output directory (default: runs/hep_qae_v2_l<L>)")
    args = ap.parse_args(argv)

    nq = 2 * int(args.latent_dim)  # one qubit per latent feature (no PCA)
    cfg = DataConfig(dataset="hep", input_mode="features", hep_latent_dim=args.latent_dim,
                     hep_signal="all", hep_max_normal=args.max_normal, hep_max_test=args.max_test)
    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "runs" / f"hep_qae_v2_l{args.latent_dim}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = load_or_build_hep_cache(cfg)
    rng = np.random.default_rng(0)
    Xtr_raw = cache["train"]["X"].astype(np.float64)
    assert Xtr_raw.shape[1] == nq, f"width {Xtr_raw.shape[1]} != 2*l {nq}"
    Xtr_all = latent_to_angle(Xtr_raw)
    yte_all = cache["test"]["y"]
    Xte_raw = cache["test"]["X"].astype(np.float64)
    sig_classes = [int(c) for c in np.unique(yte_all) if c != 0]
    sel = [rng.choice(np.where(yte_all == 0)[0], min(args.ntest, int((yte_all == 0).sum())), replace=False)]
    for c in sig_classes:
        sel.append(rng.choice(np.where(yte_all == c)[0], min(args.ntest, int((yte_all == c).sum())), replace=False))
    test_idx = np.concatenate(sel)
    Xte_raw_selected = Xte_raw[test_idx]
    Xte = latent_to_angle(Xte_raw_selected)
    yte = yte_all[test_idx]
    row_ids_all = cache["test"].get("row_idx", np.arange(len(yte_all)))
    row_ids = row_ids_all[test_idx]
    bkg = yte == 0
    targets = [("Overall", yte != 0)] + [(CLASSES_HEP[c], yte == c) for c in sig_classes]

    models = [("PQAE (persistent)", make_pqae, nq), ("BQAE (bottleneck)", make_bqae, 2 * nq - 1)]
    print(f"QAE baselines (l={args.latent_dim}, input width={nq} qubits): "
          f"{len(targets)-1} signals, ntrain={args.ntrain}, {len(args.seeds)} seeds")

    test_selection = []
    for position, (cache_idx, row_id, class_id) in enumerate(zip(test_idx, row_ids, yte)):
        test_selection.append({
            "test_position": position,
            "cache_index": int(cache_idx),
            "row_id": str(row_id),
            "class_id": int(class_id),
            "class_name": CLASSES_HEP[int(class_id)],
        })
    clip_rows = []
    for split, class_name, values in [("train_pool", "QCD", Xtr_raw), ("test", "Overall", Xte_raw_selected)]:
        clip_rows.append({"split": split, "class": class_name, **clipping_stats(values)})
    for class_id in np.unique(yte):
        clip_rows.append({
            "split": "test",
            "class": CLASSES_HEP[int(class_id)],
            **clipping_stats(Xte_raw_selected[yte == class_id]),
        })
    source_path = Path(__file__).resolve()
    source_name = source_path.relative_to(PROJECT_ROOT).as_posix()
    run_spec = {
        "method_version": QAE_METHOD_VERSION,
        "latent_to_angle": "theta = (pi / 2) * (clip(z, -1, 1) + 1)",
        "angle_domain": "[0, pi]",
        "input_gate": "RX",
        "measurement": "PauliZ expectation",
        "angle_readout": "acos(clamp(expectation, -1 + eps, 1 - eps))",
        "acos_eps": ACOS_EPS,
        "loss_and_score": "mean squared reconstruction error in [0, pi] angle space",
        "training_data": "background only",
        "event_weighting": "unweighted",
        "shots": None,
        "quantum_device": "default.qubit",
        "diff_method": "backprop",
        "latent_dim": args.latent_dim,
        "input_width": nq,
        "seeds": args.seeds,
        "ntrain": args.ntrain,
        "ntest_per_class": args.ntest,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "max_normal": args.max_normal,
        "max_test_per_class": args.max_test,
        "test_selection_sha256": hashlib.sha256(np.asarray(test_idx, dtype=np.int64).tobytes()).hexdigest(),
        "source_sha256": _source_sha256(source_path),
    }
    spec_path = out_dir / "resolved_config.json"
    if spec_path.exists():
        existing = json.loads(spec_path.read_text(encoding="utf-8"))
        if existing != run_spec:
            raise RuntimeError(f"refusing to mix a different QAE configuration in {out_dir}")
    else:
        _atomic_json(spec_path, run_spec)
    _atomic_csv(
        out_dir / "test_selection.csv",
        ["test_position", "cache_index", "row_id", "class_id", "class_name"],
        test_selection,
    )
    _atomic_csv(
        out_dir / "clipping_audit.csv",
        ["split", "class", "n_values", "n_below_minus_one", "n_above_plus_one", "n_clipped", "clipping_rate"],
        clip_rows,
    )
    provenance_path = out_dir / "provenance.json"
    if not provenance_path.exists():
        _atomic_json(provenance_path, {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pennylane": qml.__version__,
            "source_file": source_name,
            "source_sha256": run_spec["source_sha256"],
        })

    per_seed: list[dict] = []
    for label, maker, total_q in models:
        if total_q > MAX_QAE_QUBITS:
            print(f"  [skip] {label}: {total_q} qubits > {MAX_QAE_QUBITS} (statevector-infeasible at l={args.latent_dim})")
            continue
        circ, n_params, _w, _o = maker(nq)
        for s in args.seeds:
            r = np.random.default_rng(s)
            train_idx = np.sort(r.choice(len(Xtr_all), min(args.ntrain, len(Xtr_all)), replace=False))
            Xtr = Xtr_all[train_idx]
            fit_dir = out_dir / "fits" / f"{_method_slug(label)}_seed{s}"
            fit_spec = {
                "method_version": QAE_METHOD_VERSION,
                "method": label,
                "seed": s,
                "qubits": total_q,
                "parameters": n_params,
                "train_clipping": clipping_stats(Xtr_raw[train_idx]),
                "train_selection_sha256": hashlib.sha256(np.asarray(train_idx, dtype=np.int64).tobytes()).hexdigest(),
                "run_config_sha256": hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest(),
            }
            fit_config_path = fit_dir / "fit_config.json"
            complete_path = fit_dir / "complete.json"
            if complete_path.exists():
                if not fit_config_path.exists() or json.loads(fit_config_path.read_text(encoding="utf-8")) != fit_spec:
                    raise RuntimeError(f"completed fit has mismatched provenance: {fit_dir}")
                _verify_completion(fit_dir, complete_path)
                metrics_path = fit_dir / "metrics.csv"
                print(f"  [resume] {label} seed {s} already complete")
                per_seed.extend(_read_metric_rows(metrics_path))
                continue

            fit_dir.mkdir(parents=True, exist_ok=True)
            _atomic_json(fit_config_path, fit_spec)
            _atomic_csv(
                fit_dir / "train_selection.csv",
                ["train_position", "cache_index"],
                [{"train_position": i, "cache_index": int(idx)} for i, idx in enumerate(train_idx)],
            )
            print(f"  training {label} ({total_q}q, {n_params} params) seed {s} ...")
            theta, history = _train(
                circ, n_params, Xtr, args.epochs, args.batch, args.lr, s, return_history=True
            )
            sc = _score(circ, theta, Xte)
            fit_rows = []
            for name, is_sig in targets:
                m = bkg | is_sig
                y = is_sig[m].astype(int)
                fit_rows.append({
                    "seed": s,
                    "signal": name,
                    "method": label,
                    "auroc": float(auroc(y, sc[m])),
                    "ibe80": float(inv_bkg_eff_at_sig_eff(y, sc[m], 0.8)),
                    "sic_1em2": float(sic_at_fpr(y, sc[m], 1e-2)),
                    "qubits": total_q,
                })
            _atomic_npy(fit_dir / "theta.npy", theta.cpu().numpy())
            _atomic_csv(fit_dir / "training_loss.csv", ["epoch", "loss"], history)
            _atomic_csv(
                fit_dir / "scores.csv",
                ["test_position", "cache_index", "row_id", "class_id", "class_name", "score", "event_weight"],
                [{
                    **selection,
                    "score": float(score),
                    "event_weight": "",
                } for selection, score in zip(test_selection, sc)],
            )
            _atomic_csv(
                fit_dir / "metrics.csv",
                ["seed", "signal", "method", "auroc", "ibe80", "sic_1em2", "qubits"],
                fit_rows,
            )
            artifact_names = ["fit_config.json", "train_selection.csv", "theta.npy", "training_loss.csv",
                              "scores.csv", "metrics.csv"]
            _atomic_json(complete_path, {
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "status": "complete",
                "n_scores": len(sc),
                "n_metrics": len(fit_rows),
                "artifacts": _artifact_hashes(fit_dir, artifact_names),
            })
            per_seed.extend(fit_rows)

    _write_clean_aggregates(out_dir, per_seed, targets, models)
    # console summary
    for name, _is in targets:
        rows = []
        for method, *_rest in models:
            aucs = [r["auroc"] for r in per_seed if r["signal"] == name and r["method"] == method]
            if aucs:
                rows.append((method, np.mean(aucs), np.std(aucs)))
        if rows:
            print(f"  {name}: " + "  ".join(f"{m} {a:.3f}±{sd:.3f}" for m, a, sd in rows))
    print(f"\nWrote {out_dir / 'qae_baselines.csv'}")


if __name__ == "__main__":
    main()
