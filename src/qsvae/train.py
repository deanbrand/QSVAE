"""One-class training of the spiking VAE on background (QCD) events.

Trains on the background class of the ``train`` split, monitors loss on
background ``val``, logs every
epoch to ``training_log.csv``, and keeps both the last and the best-validation
checkpoints.
"""

from __future__ import annotations

import csv
import os
import shutil
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .config import RunConfig
from .data import SplitArrays, load_or_build_cache, make_loader
from .models import build_model
from .models.fsvae import FSVAEBase
from .utils import AverageMeter, resolve_device, seed_everything

def _atomic_save(state_dict: dict, path: Path, retries: int = 1) -> bool:
    """Write checkpoint to a temp file then rename. A failed save (disk full,
    AV file lock) must never kill a multi-hour run, so failures only warn."""
    tmp = path.with_suffix(".pth.tmp")
    for attempt in range(retries + 1):
        try:
            torch.save(state_dict, tmp)
            os.replace(tmp, path)
            return True
        except (RuntimeError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0)
            else:
                tqdm.write(
                    f"WARNING: failed to save {path.name} ({exc}); training continues"
                )
    return False


LOG_FIELDS = [
    "epoch",
    "train_loss",
    "train_recon",
    "train_mmd",
    "val_loss",
    "val_recon",
    "val_mmd",
    "scheduled_p",
    "lr",
    "seconds",
]


def _epoch_pass(
    model: FSVAEBase,
    loader,
    cfg: RunConfig,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    meters = {k: AverageMeter() for k in ("loss", "recon", "mmd")}

    bar = tqdm(loader, desc=desc, unit="batch", leave=False)
    with torch.set_grad_enabled(training):
        for X, _mask, _y in bar:
            X = X.to(device, non_blocking=True)
            spike_input = model.direct_encode(X)
            target = model.make_target(X)
            # Multi-band: per-band observed masks are X[:, out_channels:2*out_channels]; pass them so
            # the recon loss skips zero-filled absent-band channels. Single-band (out=1) -> None ->
            # the unchanged unmasked MSE.
            oc = getattr(model, "out_channels", 1)
            band_mask = X[:, oc:2 * oc, :] if (getattr(model, "uses_mask", False) and oc > 1) else None

            x_recon, q_z, p_z, _ = model(spike_input, scheduled=cfg.train.scheduled)
            losses = model.loss_function_mmd(
                target, x_recon, q_z, p_z, cfg.train.distance_weight, band_mask=band_mask
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                if cfg.train.grad_clip > 0:
                    # Per-element value clip: tames the QLIF recurrent gradient
                    # (dmu/dmem ~ 1/sqrt(mem) is stiff near a reset) without
                    # rescaling the whole gradient the way norm-clipping would.
                    torch.nn.utils.clip_grad_value_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()

            n = X.shape[0]
            meters["loss"].update(losses["loss"].item(), n)
            meters["recon"].update(losses["reconstruction_loss"].item(), n)
            meters["mmd"].update(losses["distance_loss"].item(), n)
            bar.set_postfix(
                loss=f"{meters['loss'].avg:.4e}",
                recon=f"{meters['recon'].avg:.4e}",
                mmd=f"{meters['mmd'].avg:.4e}",
            )
    return {k: m.avg for k, m in meters.items()}


def run_training(cfg: RunConfig) -> Path:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)

    run_dir = Path(cfg.train.runs_dir) / cfg.train.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    free_gb = shutil.disk_usage(run_dir).free / 1e9
    if free_gb < 1.0:
        print(
            f"WARNING: only {free_gb:.2f} GB free on this drive - "
            f"checkpoint/results writes may fail; free up space before long runs"
        )

    cache = load_or_build_cache(cfg.data, splits=("train", "val"))
    train_arrays = SplitArrays(cache["train"]).constant_only()
    val_arrays = SplitArrays(cache["val"]).constant_only()
    if cfg.train.limit_train:
        train_arrays = train_arrays.stratified_subsample(
            cfg.train.limit_train, cfg.train.seed
        )
    print(
        f"Training on {len(train_arrays)} background/train events, "
        f"validating on {len(val_arrays)} background/val (device: {device})"
    )

    train_loader = make_loader(
        train_arrays, cfg.train.batch_size, shuffle=True, seed=cfg.train.seed
    )
    val_loader = make_loader(val_arrays, cfg.train.batch_size, shuffle=False)

    model = build_model(cfg.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{type(model).__name__} parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=(0.9, 0.999),
        weight_decay=cfg.train.weight_decay,
    )

    log_path = run_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()

    best_val = float("inf")
    epoch_bar = tqdm(range(cfg.train.epochs), desc="Epochs", unit="epoch")
    for epoch in epoch_bar:
        t0 = time.time()
        if cfg.train.scheduled:
            model.update_p(epoch, cfg.train.epochs)

        train_stats = _epoch_pass(
            model, train_loader, cfg, device, optimizer, f"train {epoch + 1}"
        )
        val_stats = _epoch_pass(model, val_loader, cfg, device, None, f"val {epoch + 1}")

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_recon": train_stats["recon"],
            "train_mmd": train_stats["mmd"],
            "val_loss": val_stats["loss"],
            "val_recon": val_stats["recon"],
            "val_mmd": val_stats["mmd"],
            "scheduled_p": model.p,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 2),
        }
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)

        _atomic_save(model.state_dict(), run_dir / "checkpoint_last.pth")
        if val_stats["loss"] < best_val and _atomic_save(
            model.state_dict(), run_dir / "checkpoint_best.pth"
        ):
            best_val = val_stats["loss"]

        epoch_bar.set_postfix(
            train=f"{train_stats['loss']:.4e}",
            val=f"{val_stats['loss']:.4e}",
            best=f"{best_val:.4e}",
        )

    print(f"Training complete. Best val loss: {best_val:.6e}. Run dir: {run_dir}")
    return run_dir
