"""Command-line interface: ``qsvae {prepare,train,eval}``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    DataConfig,
    EvalConfig,
    MLP_HIDDEN_DIMS,
    ModelConfig,
    RunConfig,
    TrainConfig,
)


def _add_data_args(p: argparse.ArgumentParser) -> None:
    d = DataConfig()
    p.add_argument("--dataset", choices=["hep"], default="hep",
                   help="LHC AE-latent new-physics dataset")
    p.add_argument("--cache-dir", default=d.cache_dir)
    p.add_argument("--hep-dir", default=d.hep_dir,
                   help="dir with the extracted HDF5 AE-latent files + hep_manifest.json (from hep_fetch)")
    p.add_argument("--hep-tag", default=d.hep_tag,
                   help="names the HEP subset -> distinct cache namespace")
    p.add_argument("--hep-latent-dim", type=int, default=d.hep_latent_dim,
                   help="per-jet AE latent dimension l (4/8/16/32); di-jet feature width = 2*l")
    p.add_argument("--hep-signal", choices=["all", "narrow_g", "broad_g", "ato_hz"],
                   default=d.hep_signal, help="which BSM signal(s) to score against the background")
    p.add_argument("--hep-max-normal", type=int, default=d.hep_max_normal,
                   help="cap the background-train pool (0 = all)")
    p.add_argument("--hep-max-test", type=int, default=d.hep_max_test,
                   help="cap per-class test size (background + each signal; 0 = all)")
    p.add_argument(
        "--input-mode",
        choices=["features"],
        default="features",
        help="flattened di-jet AE latent features",
    )


def _data_cfg(args: argparse.Namespace) -> DataConfig:
    return DataConfig(
        dataset=args.dataset,
        cache_dir=args.cache_dir,
        hep_dir=args.hep_dir,
        hep_tag=args.hep_tag,
        hep_latent_dim=args.hep_latent_dim,
        hep_signal=args.hep_signal,
        hep_max_normal=args.hep_max_normal,
        hep_max_test=args.hep_max_test,
        input_mode=args.input_mode,
    )


def _dispatch_eval(run_dir, eval_cfg, dataset, out_name="results"):
    """Route evaluation to the HEP evaluator."""
    from .hep_eval import evaluate_hep_run

    evaluate_hep_run(run_dir, eval_cfg, out_name=out_name)


def _add_eval_args(p: argparse.ArgumentParser) -> None:
    e = EvalConfig()
    p.add_argument("--mc-samples", type=int, default=e.mc_samples)
    p.add_argument("--eval-batch-size", type=int, default=e.batch_size)
    p.add_argument("--limit-eval", type=int, default=e.limit_eval,
                   help="stratified subsample size for the test split (0 = all)")
    p.add_argument("--bootstrap", type=int, default=e.n_bootstrap,
                   help="bootstrap resamples for CIs")
    p.add_argument("--no-ad-suite", action="store_true",
                   help="skip the PyOD strong-AD suite (faster seed-independent multi-seed runs)")


def _eval_cfg(args: argparse.Namespace) -> EvalConfig:
    return EvalConfig(
        mc_samples=args.mc_samples,
        batch_size=args.eval_batch_size,
        limit_eval=args.limit_eval,
        n_bootstrap=args.bootstrap,
        ad_suite=not args.no_ad_suite,
        seed=args.seed,
        device=args.device,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="qsvae",
        description="Spiking VAE anomaly detection on LHC AE-latent events",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- prepare
    p_prep = sub.add_parser("prepare", help="preprocess + cache all splits")
    _add_data_args(p_prep)

    # ---- train
    t = TrainConfig()
    m = ModelConfig()
    p_train = sub.add_parser("train", help="one-class training on background events")
    _add_data_args(p_train)
    p_train.add_argument("--name", default=t.name, help="run name (under runs/)")
    p_train.add_argument("--epochs", type=int, default=t.epochs)
    p_train.add_argument("--batch-size", type=int, default=t.batch_size)
    p_train.add_argument("--lr", type=float, default=t.lr)
    p_train.add_argument("--weight-decay", type=float, default=t.weight_decay)
    p_train.add_argument("--distance-weight", type=float, default=t.distance_weight)
    p_train.add_argument("--no-scheduled", action="store_true",
                         help="disable scheduled sampling of the prior")
    p_train.add_argument("--limit-train", type=int, default=t.limit_train)
    p_train.add_argument(
        "--neuron", choices=["lif", "qlif", "clamped", "smoothsat", "periodic"], default=m.neuron,
        help="spiking neuron: lif (FSVAE), qlif (quantum-inspired Alpha -> QSVAE), clamped "
             "(bounded-classical ablation: QLIF's bounded membrane WITHOUT the sin^2 rotation), "
             "smoothsat (bounded logistic-saturating classical control: isolates sin^2 from generic "
             "saturation), or periodic (keeps the sin^2 rotation but applies the leak OUTSIDE it: "
             "isolates the rotation-embedded leak from periodicity)",
    )
    p_train.add_argument("--qlif-bn-scale", type=float, default=m.qlif_bn_scale)
    p_train.add_argument("--smoothsat-gain", type=float, default=4.0,
                         help="logistic gain of the smoothsat neuron (E5); ignored for other neurons")
    p_train.add_argument("--qlif-threshold", type=float, default=m.qlif_threshold)
    p_train.add_argument("--qlif-t1", type=float, default=m.qlif_t1)
    p_train.add_argument("--qlif-grad-clamp", type=float, default=m.qlif_grad_clamp,
                         help="bound the recurrent dmu/dmem term for stable BPTT")
    p_train.add_argument("--qlif-graded", action="store_true",
                         help="QLIF emits graded membrane instead of binary spikes")
    p_train.add_argument(
        "--grad-clip", type=float, default=None,
        help="per-element gradient value clip (default: 1.0 for qlif, off for lif)",
    )
    p_train.add_argument("--latent-dim", type=int, default=m.latent_dim)
    p_train.add_argument("--k", type=int, default=m.k)
    p_train.add_argument("--n-steps", type=int, default=m.n_steps)
    p_train.add_argument(
        "--hidden-dims",
        default=None,
        help="comma list of encoder widths (default: 256,128)",
    )
    p_train.add_argument("--runs-dir", default=t.runs_dir)
    p_train.add_argument("--seed", type=int, default=t.seed)
    p_train.add_argument("--device", default=None, help="cuda, cuda:N or cpu (default: auto)")
    p_train.add_argument("--no-eval-after", action="store_true",
                         help="skip automatic evaluation after training")
    _add_eval_args(p_train)

    # ---- eval
    p_eval = sub.add_parser("eval", help="evaluate a trained run on the test split")
    p_eval.add_argument("--run-dir", required=True)
    p_eval.add_argument(
        "--out-name",
        default="results",
        help="results folder name inside the run dir; existing results are never "
        "overwritten (auto-suffixed instead)",
    )
    p_eval.add_argument("--seed", type=int, default=EvalConfig().seed)
    p_eval.add_argument("--device", default=None)
    _add_eval_args(p_eval)

    args = parser.parse_args(argv)

    if args.command == "prepare":
        from .data import load_or_build_cache

        load_or_build_cache(_data_cfg(args))
        print("Cache ready.")

    elif args.command == "train":
        if args.hidden_dims is not None:
            hidden_dims = tuple(int(h) for h in args.hidden_dims.split(","))
        else:
            hidden_dims = MLP_HIDDEN_DIMS
        grad_clip = args.grad_clip
        if grad_clip is None:
            # qlif and periodic both have the stiff recurrent sqrt gradient -> same per-element clip
            grad_clip = 1.0 if args.neuron in ("qlif", "periodic") else 0.0
        cfg = RunConfig(
            data=_data_cfg(args),
            model=ModelConfig(
                neuron=args.neuron,
                qlif_threshold=args.qlif_threshold,
                qlif_t1=args.qlif_t1,
                qlif_bn_scale=args.qlif_bn_scale,
                qlif_grad_clamp=args.qlif_grad_clamp,
                qlif_graded=args.qlif_graded,
                smoothsat_gain=args.smoothsat_gain,
                latent_dim=args.latent_dim,
                k=args.k,
                n_steps=args.n_steps,
                hidden_dims=hidden_dims,
            ),
            train=TrainConfig(
                name=args.name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                distance_weight=args.distance_weight,
                scheduled=not args.no_scheduled,
                grad_clip=grad_clip,
                limit_train=args.limit_train,
                seed=args.seed,
                device=args.device,
                runs_dir=args.runs_dir,
                eval_after=not args.no_eval_after,
            ),
            eval=_eval_cfg(args),
        )
        from .train import run_training

        run_dir = run_training(cfg)
        if cfg.train.eval_after:
            _dispatch_eval(run_dir, cfg.eval, cfg.data.dataset)

    elif args.command == "eval":
        run_dir = Path(args.run_dir)
        dataset = RunConfig.load(run_dir / "config.json").data.dataset
        _dispatch_eval(run_dir, _eval_cfg(args), dataset, out_name=args.out_name)


if __name__ == "__main__":
    main()
