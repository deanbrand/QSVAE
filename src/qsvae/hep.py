"""LHC new-physics (HEP) AE-latent data adapter.

Builds a ``SplitArrays``-compatible cache from the publicly released latent
representations of the Belis/Wozniak et al. study (Comm. Phys. 7:334, 2024;
data: Zenodo 10.5281/zenodo.7673769, code: github.com/vbelis/latent-ad-qml).

A classical convolutional autoencoder compresses each LHC di-jet event
(2 jets x 100 particles x 3 features) into a per-jet latent of dimension ``l``;
the di-jet event is the concatenation of its two jet latents (width ``2*l``).
The released HDF5 files store this under the key ``latent_space`` with shape
``(n, 2, l)`` (n events, 2 jets, l per jet). We flatten to ``(n, 2*l)`` and feed
it straight into ``FSVAEMLP`` (``input_mode="features"``) — the SAME latent input
the quantum kernel machine / QK-means / QK-medians consume, so the spiking-VAE
comparison is apples-to-apples with the quantum baselines.

One-class protocol (mirrors Belis et al.): train/val on QCD-multijet *background*
only; the test split mixes background with the BSM *signals* (narrow/broad RS
graviton -> WW, scalar A -> HZ -> ZZZ), each scored separately against the
background. The three ``chi2``/``chi2_smooth``/``vonneumann`` baseline slots are
repurposed for model-free **latent-space** one-line statistics (energy, L2 norm,
max |z|) — the "simple baseline that must not win" for this task.

File resolution: a ``hep_manifest.json`` in ``hep_dir`` maps roles to filenames
(written by ``hep_fetch.py`` after extraction; user-editable). If absent we try a
best-effort auto-discovery by filename keywords.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import CLASSES_HEP, HEP_SIGNAL_CLASSES, DataConfig

SPLIT_SEED = 0  # dataset-construction seed (train/val split of background, independent of model seed)
VAL_FRAC = 0.15  # fraction of the *background-train* pool held out for one-class validation
LATENT_KEY = "latent_space"  # HDF5 dataset key (Belis et al. convention)


def _base_dir(cfg: DataConfig) -> Path:
    """Directory holding this latent dim's HDF5 files: prefer the per-dim subdir ``hep_dir/l<dim>``
    (written by the multi-dim fetch) and fall back to a flat ``hep_dir`` (the original single-dim layout)."""
    d = Path(cfg.hep_dir) / f"l{int(cfg.hep_latent_dim)}"
    return d if d.exists() else Path(cfg.hep_dir)


def _manifest_path(cfg: DataConfig) -> Path:
    return _base_dir(cfg) / "hep_manifest.json"


def _auto_discover(hep_dir: Path, latent_dim: int) -> dict:
    """Best-effort manifest from *.h5 filenames when no hep_manifest.json exists.

    Heuristics over the Belis et al. ``latentrep_*`` naming: a file is background if
    its name contains 'qcd' or 'background'; signals are matched by graviton/narrow,
    graviton/broad, and 'atohz'/'ato_hz'. A 'test'/'clustering' background file (if
    present) is the dedicated background-test set, else the single background file is
    split. Only used as a fallback — write/check hep_manifest.json for reproducibility.
    """
    files = sorted(p.name for p in hep_dir.glob("*.h5"))
    if not files:
        return {}
    lo = {f: f.lower() for f in files}

    def _match(pred):
        return [f for f in files if pred(lo[f])]

    # prefer files whose name encodes the requested latent dim (e.g. '..._8.h5'), else any
    def _prefer_dim(cands):
        tagged = [f for f in cands if f"_{latent_dim}" in lo[f] or f"l{latent_dim}" in lo[f]]
        return tagged or cands

    bkg = _prefer_dim(_match(lambda s: "qcd" in s or "background" in s))
    bkg_test = [f for f in bkg if "test" in lo[f] or "cluster" in lo[f]]
    bkg_train = [f for f in bkg if f not in bkg_test]
    narrow = _prefer_dim(_match(lambda s: "graviton" in s and ("na" in s or "narrow" in s)))
    broad = _prefer_dim(_match(lambda s: "graviton" in s and ("br" in s or "broad" in s)))
    atohz = _prefer_dim(_match(lambda s: "atohz" in s or "ato_hz" in s or "a_to_hz" in s))

    signals = {}
    if narrow:
        signals["narrow_g"] = narrow[0]
    if broad:
        signals["broad_g"] = broad[0]
    if atohz:
        signals["ato_hz"] = atohz[0]
    man = {"latent_dim": latent_dim, "signals": signals}
    if bkg_train:
        man["background_train"] = bkg_train[0]
    if bkg_test:
        man["background_test"] = bkg_test[0]
    elif bkg_train:
        man["background_test"] = None  # single background file -> split it (handled in _build)
    return man


def _resolve_manifest(cfg: DataConfig) -> dict:
    mp = _manifest_path(cfg)
    if mp.exists():
        man = json.loads(mp.read_text())
    else:
        man = _auto_discover(_base_dir(cfg), cfg.hep_latent_dim)
        if man.get("background_train") or man.get("signals"):
            print(f"  hep: no hep_manifest.json; auto-discovered {mp.parent} -> {man}")
    if not man.get("background_train"):
        raise FileNotFoundError(
            f"no HEP background file resolved in {cfg.hep_dir}. Run "
            f"`uv run python -m qsvae.hep_fetch` to download+extract the Zenodo dataset "
            f"(10.5281/zenodo.7673769) and write hep_manifest.json, or create the manifest by hand."
        )
    return man


def _load_latents(path: Path, expect_2l: int) -> np.ndarray:
    """Read one HDF5 file's ``latent_space`` -> (n, 2*l) float32; verify width == expect_2l."""
    import h5py

    with h5py.File(path, "r") as f:
        if LATENT_KEY not in f:
            keys = list(f.keys())
            raise KeyError(
                f"{path.name}: no '{LATENT_KEY}' dataset (found {keys}). Set the correct key in "
                f"hep.py:LATENT_KEY or check the file."
            )
        arr = np.asarray(f[LATENT_KEY])
    arr = arr.reshape(len(arr), -1).astype(np.float32)  # (n, 2, l) -> (n, 2*l)
    if arr.shape[1] != expect_2l:
        raise ValueError(
            f"{path.name}: flattened latent width {arr.shape[1]} != expected 2*l={expect_2l}. "
            f"Set --hep-latent-dim to {arr.shape[1] // 2} (per-jet l) to match this file."
        )
    return arr


def _simple_baselines(X: np.ndarray) -> dict[str, np.ndarray]:
    """Model-free per-event latent statistics (the 'one-line' baselines that must not win).

    The three baseline slots carry the model-free latent statistics:
      chi2        -> latent energy   mean(z^2)
      chi2_smooth -> latent L2 norm  sqrt(sum z^2)
      vonneumann  -> extreme coord   max(|z|)
    All are per-event, fit-free, larger = more anomalous (background latents cluster near 0
    thanks to the AE's tanh bottleneck z in (-1, 1)).
    """
    z = X.astype(np.float64)
    return {
        "chi2": np.mean(z**2, axis=1).astype(np.float32),
        "chi2_smooth": np.sqrt(np.sum(z**2, axis=1)).astype(np.float32),
        "vonneumann": np.max(np.abs(z), axis=1).astype(np.float32),
    }


def _pack(X: np.ndarray, y: np.ndarray, row0: int) -> dict[str, np.ndarray]:
    n = len(X)
    base = _simple_baselines(X)
    return {
        "X": X.astype(np.float32),
        "mask": np.ones((n, 1), np.float32),  # no observation mask in latent-feature space
        "y": y.astype(np.int8),
        "iforest": np.zeros(n, np.float32),  # no shipped baseline; computed in hep_eval
        "med_mag": np.zeros(n, np.float32),  # no brightness analogue in latent space
        "chi2": base["chi2"],
        "chi2_smooth": base["chi2_smooth"],
        "vonneumann": base["vonneumann"],
        "n_obs": np.full(n, X.shape[1], np.int32),  # constant (flattened latent width)
        "row_idx": np.arange(row0, row0 + n, dtype=np.int64),
    }


def _concat(dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([d[k] for d in dicts]) for k in dicts[0]}


def _cap(arr: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Randomly subsample ``arr`` to ``n`` rows (sorted index) when ``n`` set and len>n; else identity."""
    if n and len(arr) > n:
        sel = np.random.default_rng(seed).choice(len(arr), size=int(n), replace=False)
        return arr[np.sort(sel)]
    return arr


def _build(cfg: DataConfig, cache_root: Path) -> None:
    man = _resolve_manifest(cfg)
    hep_dir = _base_dir(cfg)
    two_l = 2 * int(cfg.hep_latent_dim)

    bkg_train = _load_latents(hep_dir / man["background_train"], two_l)
    if cfg.hep_max_normal and len(bkg_train) > cfg.hep_max_normal:
        sel = np.random.default_rng(SPLIT_SEED).choice(
            len(bkg_train), size=int(cfg.hep_max_normal), replace=False)
        bkg_train = bkg_train[np.sort(sel)]

    # dedicated background-test file if present, else carve the test background out of the pool
    bkg_test_name = man.get("background_test")
    if bkg_test_name:
        bkg_test = _load_latents(hep_dir / bkg_test_name, two_l)
    else:
        rng = np.random.default_rng(SPLIT_SEED + 1)
        idx = rng.permutation(len(bkg_train))
        cut = int(0.75 * len(bkg_train))
        bkg_test = bkg_train[idx[cut:]]
        bkg_train = bkg_train[idx[:cut]]
    bkg_test = _cap(bkg_test, cfg.hep_max_test, SPLIT_SEED + 2)

    # one-class train/val split of the background-train pool
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(bkg_train))
    n_val = max(1, int(VAL_FRAC * len(bkg_train)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train = _pack(bkg_train[train_idx], np.zeros(len(train_idx), np.int8), 0)
    val = _pack(bkg_train[val_idx], np.zeros(len(val_idx), np.int8), len(train["y"]))

    # test = background_test (y=0) + the requested signal(s) (y = canonical CLASSES_HEP index)
    test_parts = [_pack(bkg_test, np.zeros(len(bkg_test), np.int8), 0)]
    want = HEP_SIGNAL_CLASSES if cfg.hep_signal == "all" else {
        cfg.hep_signal: HEP_SIGNAL_CLASSES[cfg.hep_signal]}
    sig_counts = {}
    for key, cls_name in want.items():
        fname = man.get("signals", {}).get(key)
        if not fname:
            print(f"  hep: signal '{key}' not in manifest -> skipped")
            continue
        sig = _cap(_load_latents(hep_dir / fname, two_l), cfg.hep_max_test, SPLIT_SEED + 3)
        y_idx = CLASSES_HEP.index(cls_name)
        test_parts.append(_pack(sig, np.full(len(sig), y_idx, np.int8), 0))
        sig_counts[cls_name] = int(len(sig))
    if len(test_parts) == 1:
        raise RuntimeError(
            f"no HEP signal files resolved for hep_signal={cfg.hep_signal!r}; check hep_manifest.json")
    test = _concat(test_parts)
    test["row_idx"] = np.arange(len(test["y"]), dtype=np.int64)

    cache_root.mkdir(parents=True, exist_ok=True)
    for sp, arrays in (("train", train), ("val", val), ("test", test)):
        np.savez(cache_root / f"{sp}.npz", **arrays)
    meta_out = {
        "classes": CLASSES_HEP, "dataset": "hep", "latent_dim": int(cfg.hep_latent_dim),
        "feature_width": two_l, "hep_signal": cfg.hep_signal,
        "n_train": int(len(train["y"])), "n_val": int(len(val["y"])),
        "n_test_bkg": int((test["y"] == 0).sum()), "signal_counts": sig_counts,
        "manifest": man,
    }
    (cache_root / "meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"HEP cache built (l={cfg.hep_latent_dim}, width={two_l}): "
          f"{len(train['y'])} train + {len(val['y'])} val background; "
          f"test {int((test['y'] == 0).sum())} background + {sig_counts}")


def load_or_build_hep_cache(
    cfg: DataConfig, splits: tuple[str, ...] = ("train", "val", "test")
) -> dict[str, dict[str, np.ndarray]]:
    cache_root = Path(cfg.cache_dir) / cfg.cache_key()
    missing = [s for s in splits if not (cache_root / f"{s}.npz").exists()]
    if missing:
        print(f"Building HEP cache for {missing} -> {cache_root}")
        _build(cfg, cache_root)
    out = {}
    for s in splits:
        with np.load(cache_root / f"{s}.npz", allow_pickle=False) as npz:
            out[s] = {k: npz[k] for k in npz.files}
    return out
