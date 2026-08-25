"""Robustness-to-input-noise for all method families.

Extends the FSVAE/QSVAE-only probe (`hep_robustness.py`) to the full comparator set so we can say
whether QLIF's graceful degradation is a *differentiator* or whether classical/quantum methods are also
robust. For each (latent dim, noise sigma) the SAME noised test latents are scored by:
  one-liner (max|z|), Mahalanobis, IsolationForest, kNN, classical RBF-OCSVM, QK-means, QK-medians,
  the quantum kernel (where n_qubits <= statevector limit), and the spiking FSVAE / QSVAE (5 seeds).
Every learned detector is fit on CLEAN background train and scored on the NOISED test (the deployment /
sim-to-real picture). Outputs are written below `runs/hep_robustness<tag>/`.

Run the versioned pQAE/bQAE correction matrix with:  powershell -File run_hep_qae.ps1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .config import CLASSES_HEP
from .data import SplitArrays, load_or_build_cache
from .evaluate import auroc, score_split
from .hep import _simple_baselines
from .hep_eval import _mahalanobis
from .hep_robustness import _load_model, _run_dir
from .hybrid_qae import build_model as _hybrid_build
from .hybrid_qae import score_samples as _hybrid_score
from .hybrid_qae import train_model as _hybrid_train
from .qae_baselines import ACOS_EPS, MAX_QAE_QUBITS, QAE_METHOD_VERSION, make_bqae, make_pqae
from .qae_baselines import (_artifact_hashes, _atomic_csv, _atomic_json, _atomic_npy, _method_slug,
                            _source_sha256, _verify_completion, clipping_stats, latent_to_angle)
from .qae_baselines import _score as _qae_score
from .qae_baselines import _train as _qae_train
from .quantum_baselines import (MAX_KERNEL_NQUBITS, _gram, _states, _statevector_fn,
                                qkmeans_scores, qkmedians_scores)
from .utils import resolve_device, seed_everything

RUNS = Path(__file__).resolve().parents[2] / "runs"
QAE_METHODS = ("PQAE (persistent)", "BQAE (bottleneck)")
HYBRID_METHODS = ("Hybrid QAE (entangled)", "Hybrid QAE (non-ent)")
SPIKING_LABELS = {"fsvae": "FSVAE", "qsvae": "QSVAE", "clamped": "Clamped",
                  "clampedm": "Clamped (matched)",  # E4: clamped = bounded-classical; clampedm = firing-matched
                  "smoothsat": "SmoothSat",          # E5: smooth-saturating classical control
                  "periodic": "Periodic"}            # E9: sin^2 rotation, leak OUTSIDE the rotation
# Unlisted variants (e.g. the E7 bn-scale-sweep clamps) fall back to their raw name via SPIKING_LABELS.get.
# family for figure colouring (Okabe-Ito keys)
FAMILY = {"Max|z| (one-liner)": "black", "Mahalanobis": "blue", "IsolationForest": "blue",
          "kNN": "blue", "Classical RBF-OCSVM": "orange", "QK-means": "bluish_green",
          "QK-medians": "bluish_green", "Q-kernel (entangled)": "bluish_green",
          "FSVAE": "vermillion", "QSVAE": "vermillion",
          "PQAE (persistent)": "reddish_purple", "BQAE (bottleneck)": "reddish_purple",
          "Hybrid QAE (entangled)": "reddish_purple", "Hybrid QAE (non-ent)": "reddish_purple"}


def _prep_dim(dim, device, args):
    """Load the cache for one latent dim and build the shared test subset + noised variants."""
    cfg0, _ = _load_model(_run_dir("fsvae", dim, args.seeds[0]), device, args.seeds[0])
    cache = load_or_build_cache(cfg0.data)
    td = cache["test"]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(td["y"]), min(args.n_test, len(td["y"])), replace=False))
    sub = {k: v[idx] for k, v in td.items()}
    y = (sub["y"] != 0).astype(int)
    Xtr_all = cache["train"]["X"].astype(np.float64)
    train_idx = np.sort(rng.choice(len(Xtr_all), min(args.ntrain, len(Xtr_all)), replace=False))
    Xtr = Xtr_all[train_idx]
    # E1: per-coordinate whitened (geometry-respecting) noise. Isotropic noise on an anisotropic, tanh-bounded
    # latent can cause the kNN/Maha collapse; scaling the noise by each
    # coordinate's background spread tests whether the inversion survives a fair shift. The scale is
    # ENERGY-MATCHED (RMS(scale)=1) so the TOTAL noise magnitude equals the isotropic sweep at the same sigma,
    # only redistributed per-coordinate -- so the comparison cannot be dismissed as merely smaller noise.
    if getattr(args, "whiten", False):
        std = cache["train"]["X"].std(axis=0).astype(np.float64)
        scale = (std / np.sqrt(np.mean(std ** 2) + 1e-12)).astype(np.float32)
    else:
        scale = None

    def _noise(sg):
        n = np.random.default_rng(int(sg * 1000) + 7).normal(0, sg, sub["X"].shape).astype(np.float32)
        if scale is not None:
            n = n * scale[None, :]
        raw = sub["X"] + n
        return np.clip(raw, -1.0, 1.0), raw

    noised = {}
    clipping_rows = []
    for sg in args.sigmas:
        if sg == 0:
            noised[sg] = sub["X"]
            raw = sub["X"]
        else:
            noised[sg], raw = _noise(sg)
        clipping_rows.append({"dim": dim, "sigma": sg, "class_id": "", "class": "Overall",
                              **clipping_stats(raw)})
        for class_id in np.unique(sub["y"]):
            class_mask = sub["y"] == class_id
            clipping_rows.append({
                "dim": dim,
                "sigma": sg,
                "class_id": int(class_id),
                "class": CLASSES_HEP[int(class_id)],
                **clipping_stats(raw[class_mask]),
            })
    row_ids_all = td.get("row_idx", np.arange(len(td["y"])))
    context = {
        "test_indices": idx,
        "train_indices": train_idx,
        "row_ids": row_ids_all[idx],
        "class_ids": sub["y"],
        "clipping_rows": clipping_rows,
    }
    return cache, sub, y, Xtr, noised, context


def _qae_rows(dim, y, noised, Xtr, sigmas, qae_ntrain, qae_epochs, artifact_root, context):
    """Train each feasible QAE on clean background and save resumable event-level evidence."""
    rows = []
    Xqae = latent_to_angle(Xtr[:qae_ntrain])
    for lab, maker, tq in (("PQAE (persistent)", make_pqae, 2 * dim), ("BQAE (bottleneck)", make_bqae, 4 * dim - 1)):
        if tq > MAX_QAE_QUBITS:
            continue
        circ, npar, _w, _o = maker(2 * dim)
        fit_dir = artifact_root / "qae_fits" / f"l{dim}" / f"{_method_slug(lab)}_seed0"
        fit_spec = {
            "method_version": QAE_METHOD_VERSION,
            "method": lab,
            "dim": dim,
            "seed": 0,
            "qubits": tq,
            "parameters": npar,
            "ntrain": min(qae_ntrain, len(Xtr)),
            "epochs": qae_epochs,
            "batch_size": 32,
            "optimizer": "Adam",
            "learning_rate": 0.05,
            "sigmas": list(sigmas),
            "acos_eps": ACOS_EPS,
            "train_clipping": clipping_stats(Xtr[:qae_ntrain]),
            "event_weighting": "unweighted",
            "qae_source_sha256": _source_sha256(Path(__file__).with_name("qae_baselines.py")),
            "robustness_source_sha256": _source_sha256(Path(__file__).resolve()),
            "run_config_sha256": context.get("run_config_sha256"),
            "train_latent_sha256": hashlib.sha256(
                np.ascontiguousarray(Xtr[:qae_ntrain]).tobytes()
            ).hexdigest(),
            "test_latent_by_sigma_sha256": {
                str(sigma): hashlib.sha256(np.ascontiguousarray(noised[sigma]).tobytes()).hexdigest()
                for sigma in sigmas
            },
            "train_selection_sha256": hashlib.sha256(
                np.asarray(context["train_indices"][:qae_ntrain], dtype=np.int64).tobytes()
            ).hexdigest(),
            "test_selection_sha256": hashlib.sha256(
                np.asarray(context["test_indices"], dtype=np.int64).tobytes()
            ).hexdigest(),
        }
        fit_config_path = fit_dir / "fit_config.json"
        complete_path = fit_dir / "complete.json"
        metrics_path = fit_dir / "metrics.csv"
        if complete_path.exists():
            if not fit_config_path.exists() or json.loads(fit_config_path.read_text(encoding="utf-8")) != fit_spec:
                raise RuntimeError(f"completed robustness fit has mismatched provenance: {fit_dir}")
            _verify_completion(fit_dir, complete_path)
            with metrics_path.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rows.append((int(row["dim"]), row["method"], float(row["sigma"]),
                                 float(row["auroc"]), None))
            print(f"  [resume] robustness {lab} l={dim} already complete")
            continue

        fit_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(fit_config_path, fit_spec)
        _atomic_csv(
            fit_dir / "train_selection.csv",
            ["train_position", "cache_index"],
            [{"train_position": i, "cache_index": int(cache_idx)}
             for i, cache_idx in enumerate(context["train_indices"][:qae_ntrain])],
        )
        print(f"  training {lab} ({tq}q, {npar} params, {qae_epochs} ep) for robustness ...")
        theta, history = _qae_train(circ, npar, Xqae, qae_epochs, 32, 0.05, 0, return_history=True)
        score_rows = []
        metric_rows = []
        for sg in sigmas:
            sc = _qae_score(circ, theta, latent_to_angle(noised[sg]))
            auc = float(auroc(y, sc))
            rows.append((dim, lab, sg, auc, None))
            metric_rows.append({"dim": dim, "method": lab, "sigma": sg, "auroc": auc, "auroc_std": ""})
            for position, score in enumerate(sc):
                class_id = int(context["class_ids"][position])
                score_rows.append({
                    "sigma": sg,
                    "test_position": position,
                    "cache_index": int(context["test_indices"][position]),
                    "row_id": str(context["row_ids"][position]),
                    "class_id": class_id,
                    "is_signal": int(class_id != 0),
                    "score": float(score),
                    "event_weight": "",
                })
        _atomic_npy(fit_dir / "theta.npy", theta.cpu().numpy())
        _atomic_csv(fit_dir / "training_loss.csv", ["epoch", "loss"], history)
        _atomic_csv(
            fit_dir / "scores.csv",
            ["sigma", "test_position", "cache_index", "row_id", "class_id", "is_signal", "score", "event_weight"],
            score_rows,
        )
        _atomic_csv(metrics_path, ["dim", "method", "sigma", "auroc", "auroc_std"], metric_rows)
        artifact_names = ["fit_config.json", "train_selection.csv", "theta.npy", "training_loss.csv",
                          "scores.csv", "metrics.csv"]
        _atomic_json(complete_path, {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "n_scores": len(score_rows),
            "n_metrics": len(metric_rows),
            "artifacts": _artifact_hashes(fit_dir, artifact_names),
        })
    return rows


def _hybrid_rows(dim, y, noised, Xtr, Xval, sigmas, n_qubits, epochs, ntrain=400):
    """Train each hybrid-QAE variant once on CLEAN bkg (RAW latents — the model scales by pi internally,
    so unlike the QAEs do NOT pre-scale), score every noised test. n_qubits is fixed -> feasible at ALL dims."""
    import math
    rows = []
    width = 2 * dim
    Xtr_h = Xtr[:ntrain].astype(np.float32)
    Xval_h = Xval[:ntrain].astype(np.float32)
    for lab, variant in (("Hybrid QAE (entangled)", "entangled"), ("Hybrid QAE (non-ent)", "non_entangled")):
        model = _hybrid_build(variant, input_dim=width, n_qubits=n_qubits, n_layers=1, hidden_dim=32,
                              angle_scale=math.pi, quantum_device="lightning.qubit", seed=0)
        print(f"  training {lab} ({n_qubits}q, {math.ceil(width / n_qubits)} blocks, {epochs} ep) for robustness ...")
        _hybrid_train(model, Xtr_h, Xval_h, learning_rate=0.01, batch_size=32, n_epochs=epochs,
                      seed=0, patience=8, print_every=999)
        for sg in sigmas:
            sc = _hybrid_score(model, noised[sg].astype(np.float32), batch_size=256)
            rows.append((dim, lab, sg, float(auroc(y, sc)), None))
    return rows


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="robustness-to-input-noise for all method families")
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 16, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--ntrain", type=int, default=3000, help="clean bkg-train for iForest/kNN/Maha")
    ap.add_argument("--nq-train", type=int, default=600, help="clean bkg-train for quantum/RBF (paper: 600)")
    ap.add_argument("--qae-ntrain", type=int, default=400, help="clean bkg-train for the QAEs (match comparison)")
    ap.add_argument("--qae-epochs", type=int, default=20, help="QAE training epochs (match comparison)")
    ap.add_argument("--qae-only", action="store_true",
                    help="recompute ONLY the QAE rows, preserving existing non-QAE rows in robustness_all.csv")
    ap.add_argument("--base-csv", default=None,
                    help="existing robustness CSV supplying non-QAE rows for a new versioned --qae-only output")
    ap.add_argument("--hybrid-qubits", type=int, default=4, help="fixed qubits for the hybrid QAE (re-uploading)")
    ap.add_argument("--hybrid-epochs", type=int, default=30, help="hybrid-QAE training epochs (match comparison)")
    ap.add_argument("--hybrid-only", action="store_true",
                    help="recompute ONLY the hybrid-QAE rows, preserving the rest of robustness_all.csv")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="",
                    help="output dir suffix: runs/hep_robustness<tag> (versioned results; e.g. _whiten for E1)")
    ap.add_argument("--whiten", action="store_true",
                    help="E1: scale per-coordinate noise by the background std (geometry-respecting fair shift)")
    ap.add_argument("--skip-qae-hybrid", action="store_true",
                    help="skip the slow QAE+hybrid training; score only the eval-only detectors (fast)")
    ap.add_argument("--spiking", nargs="+", default=["fsvae", "qsvae"],
                    help="spiking variants to load+score (fsvae/qsvae/clamped/clampedm/smoothsat/periodic); "
                         "requires the trained runs")
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    seed_everything(0)
    out = RUNS / f"hep_robustness{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    if args.qae_only:  # fast incremental path: keep every non-QAE row, retrain+rescore only the QAEs
        rows = []
        csv_path = out / "robustness_all.csv"
        source_csv = csv_path if csv_path.exists() else (Path(args.base_csv) if args.base_csv else None)
        if source_csv is None or not source_csv.exists():
            raise FileNotFoundError(
                "--qae-only needs an existing destination or --base-csv so non-QAE rows are preserved"
            )
        with source_csv.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["method"] not in QAE_METHODS:
                    rows.append((int(r["dim"]), r["method"], float(r["sigma"]), float(r["auroc"]),
                                 float(r["auroc_std"]) if r["auroc_std"] else None))
        base_identity = Path(args.base_csv) if args.base_csv else source_csv
        try:
            base_name = base_identity.resolve().relative_to(RUNS.parent.resolve()).as_posix()
        except ValueError:
            base_name = base_identity.name
        qae_run_spec = {
            "method_version": QAE_METHOD_VERSION,
            "dims": args.dims,
            "sigmas": args.sigmas,
            "n_test": args.n_test,
            "background_pool": args.ntrain,
            "qae_ntrain": args.qae_ntrain,
            "qae_epochs": args.qae_epochs,
            "whiten": args.whiten,
            "base_csv": base_name,
            "base_csv_sha256": _source_sha256(base_identity),
            "event_weighting": "unweighted",
            "input_map": "theta = (pi / 2) * (clip(z, -1, 1) + 1)",
            "readout": "acos(clamp(<Z>, -1 + eps, 1 - eps))",
            "acos_eps": ACOS_EPS,
            "qae_source_sha256": _source_sha256(Path(__file__).with_name("qae_baselines.py")),
            "robustness_source_sha256": _source_sha256(Path(__file__).resolve()),
        }
        qae_spec_path = out / "qae_resolved_config.json"
        if qae_spec_path.exists():
            if json.loads(qae_spec_path.read_text(encoding="utf-8")) != qae_run_spec:
                raise RuntimeError(f"refusing to mix a different QAE robustness configuration in {out}")
        else:
            _atomic_json(qae_spec_path, qae_run_spec)
        run_config_sha256 = hashlib.sha256(json.dumps(qae_run_spec, sort_keys=True).encode()).hexdigest()
        clipping_rows = []
        for dim in args.dims:
            _c, _sub, y, Xtr, noised, context = _prep_dim(dim, device, args)
            context["run_config_sha256"] = run_config_sha256
            clipping_rows.extend(context["clipping_rows"])
            qr = _qae_rows(
                dim, y, noised, Xtr, args.sigmas, args.qae_ntrain, args.qae_epochs, out, context
            )
            if not qr:
                print(f"l={dim}: no feasible QAE ({2*dim}q PQAE / {4*dim-1}q BQAE > {MAX_QAE_QUBITS}); skipped")
            rows += qr
        _atomic_csv(
            out / "qae_clipping_audit.csv",
            ["dim", "sigma", "class_id", "class", "n_values", "n_below_minus_one",
             "n_above_plus_one", "n_clipped", "clipping_rate"],
            clipping_rows,
        )
        _write_outputs(out, rows, args.sigmas)
        print(f"\nWrote {out / 'robustness_all.csv'} (QAE-only incremental update)")
        return

    if args.hybrid_only:  # fast incremental path: keep every other row, retrain+rescore only the hybrid QAEs
        rows = []
        csv_path = out / "robustness_all.csv"
        if csv_path.exists():
            for r in csv.DictReader(csv_path.open(newline="")):
                if r["method"] not in HYBRID_METHODS:
                    rows.append((int(r["dim"]), r["method"], float(r["sigma"]), float(r["auroc"]),
                                 float(r["auroc_std"]) if r["auroc_std"] else None))
        for dim in args.dims:
            cache, _sub, y, Xtr, noised, _context = _prep_dim(dim, device, args)
            Xval = cache["val"]["X"].astype(np.float64)
            rows += _hybrid_rows(dim, y, noised, Xtr, Xval, args.sigmas, args.hybrid_qubits, args.hybrid_epochs)
        _write_outputs(out, rows, args.sigmas)
        print(f"\nWrote {out / 'robustness_all.csv'} (hybrid-only incremental update)")
        return

    rows = []  # (dim, method, sigma, auroc, auroc_std)
    for dim in args.dims:
        cache, sub, y, Xtr, noised, context = _prep_dim(dim, device, args)
        Xq = Xtr[:args.nq_train]

        # fit-once detectors on CLEAN train
        scaler = StandardScaler().fit(Xtr)
        ifm = IsolationForest(n_estimators=400, random_state=0, n_jobs=-1).fit(Xtr)
        rbf = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(Xq)
        knn = None
        try:
            from pyod.models.knn import KNN
            knn = KNN(n_neighbors=int(max(5, min(50, len(Xtr) // 20))))
            knn.fit(np.nan_to_num(scaler.transform(Xtr)))
        except Exception as e:
            print(f"  [warn] kNN skipped: {str(e)[:80]}")
        qk = None
        if dim <= MAX_KERNEL_NQUBITS:
            circ = _statevector_fn(dim, 3, "linear")
            Psi_tr = _states(circ, Xq)
            qo = OneClassSVM(kernel="precomputed", nu=0.01).fit(_gram(Psi_tr, Psi_tr))
            qk = (circ, Psi_tr, qo)
        spk = {v: [_load_model(_run_dir(v, dim, s), device, s) for s in args.seeds] for v in args.spiking}
        print(f"l={dim}: detectors fit; scoring {len(args.sigmas)} sigmas x {len(y)} test ...")

        for sg in args.sigmas:
            Xn = noised[sg]
            Zn = np.nan_to_num(scaler.transform(Xn))
            rows.append((dim, "Max|z| (one-liner)", sg, float(auroc(y, _simple_baselines(Xn)["vonneumann"])), None))
            rows.append((dim, "Mahalanobis", sg, float(auroc(y, _mahalanobis(Xtr, Xn))), None))
            rows.append((dim, "IsolationForest", sg, float(auroc(y, -ifm.decision_function(Xn))), None))
            if knn is not None:
                rows.append((dim, "kNN", sg, float(auroc(y, knn.decision_function(Zn))), None))
            rows.append((dim, "Classical RBF-OCSVM", sg, float(auroc(y, -rbf.decision_function(Xn))), None))
            rows.append((dim, "QK-means", sg, float(auroc(y, qkmeans_scores(Xq, Xn, 2, 0))), None))
            rows.append((dim, "QK-medians", sg, float(auroc(y, qkmedians_scores(Xq, Xn, 2, 0))), None))
            if qk is not None:
                circ, Psi_tr, qo = qk
                s = -qo.decision_function(_gram(_states(circ, Xn), Psi_tr))
                rows.append((dim, "Q-kernel (entangled)", sg, float(auroc(y, s)), None))
            for v in args.spiking:
                au = [auroc(y, score_split(m, SplitArrays({**sub, "X": Xn}), c, device, "n")["elbo"])
                      for c, m in spk[v]]
                rows.append((dim, SPIKING_LABELS.get(v, v), sg, float(np.mean(au)), float(np.std(au))))
            print(f"  sigma={sg}: done")

        # QAE family (train-once on clean bkg, score the same noised test) — same protocol as the spiking models
        if not args.skip_qae_hybrid:
            rows += _qae_rows(
                dim, y, noised, Xtr, args.sigmas, args.qae_ntrain, args.qae_epochs, out, context
            )
            rows += _hybrid_rows(dim, y, noised, Xtr, cache["val"]["X"].astype(np.float64), args.sigmas,
                                 args.hybrid_qubits, args.hybrid_epochs)

    _write_outputs(out, rows, args.sigmas)
    print(f"\nWrote {out / 'robustness_all.csv'}")


def _write_outputs(out, rows, sigmas):
    dims = sorted({d for d, *_ in rows})
    csv_rows = [{"dim": d, "method": method, "sigma": sigma, "auroc": f"{auc:.4f}",
                 "auroc_std": "" if std is None else f"{std:.4f}"}
                for d, method, sigma, auc, std in sorted(rows, key=lambda r: (r[0], r[1], r[2]))]
    _atomic_csv(out / "robustness_all.csv", ["dim", "method", "sigma", "auroc", "auroc_std"], csv_rows)
    _figure_and_md(out, rows, dims, sigmas)


def _figure_and_md(out, rows, dims, sigmas):
    # retention table + a per-dim AUROC-vs-sigma figure (family-coloured)
    by = {}
    for d, mth, sg, a, _sd in rows:
        by.setdefault((d, mth), {})[sg] = a
    methods = list(dict.fromkeys(m for _d, m, _s, _a, _sd in rows))
    md = ["# Robustness to input noise — ALL methods (Overall AUROC; retention = AUROC(sigma)/AUROC(0))", ""]
    for d in dims:
        md += [f"## l={d}", "", "| Method | AUROC(0) | AUROC(0.3) | retention |", "|---|---|---|---|"]
        present = [m for m in methods if (d, m) in by and sigmas[0] in by[(d, m)]]
        present.sort(key=lambda m: -(by[(d, m)].get(sigmas[-1], 0)))
        for m in present:
            a0 = by[(d, m)].get(sigmas[0], float("nan"))
            a1 = by[(d, m)].get(sigmas[-1], float("nan"))
            md.append(f"| {m} | {a0:.3f} | {a1:.3f} | {a1/a0 if a0 else float('nan'):.2f} |")
        md.append("")
    (out / "robustness_all.md").write_text("\n".join(md), encoding="utf-8")
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        from . import plotting
        plotting.set_pub_style()
        mpl.rcParams["text.usetex"] = False
        mpl.rcParams["font.serif"] = ["DejaVu Serif", "Times"]
        C = plotting.OKABE_ITO
        ds = [d for d in dims if any((d, m) in by for m in methods)]
        fig, axes = plt.subplots(1, len(ds), figsize=(5.6 * len(ds), 4.8), squeeze=False)
        for j, d in enumerate(ds):
            ax = axes[0][j]
            for m in methods:
                if (d, m) not in by:
                    continue
                xs = [s for s in sigmas if s in by[(d, m)]]
                ys = [by[(d, m)][s] for s in xs]
                style = "-" if m in ("FSVAE", "QSVAE") else "--"
                lw = 2.4 if m in ("FSVAE", "QSVAE") else 1.3
                ax.plot(xs, ys, style, lw=lw, color=C.get(FAMILY.get(m, "grey"), "#888"),
                        label=m, alpha=0.9 if m in ("FSVAE", "QSVAE") else 0.7)
            ax.set_xlabel("input-noise sigma")
            if j == 0:
                ax.set_ylabel("Overall AUROC")
            ax.set_title(f"l={d}", fontsize=13)
            if j == len(ds) - 1:
                ax.legend(fontsize=7, ncol=1, loc="lower left")
        fig.suptitle("Robustness to input noise — all method families", fontsize=14)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"robustness_all.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [warn] figure skipped: {str(e)[:100]}")


if __name__ == "__main__":
    main()
