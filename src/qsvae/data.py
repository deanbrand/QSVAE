"""HEP latent-vector cache loading and tensor data utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .config import DataConfig


def load_or_build_cache(
    cfg: DataConfig, splits: tuple[str, ...] = ("train", "val", "test")
) -> dict[str, dict[str, np.ndarray]]:
    from .hep import load_or_build_hep_cache

    return load_or_build_hep_cache(cfg, splits)


class SplitArrays:
    """Thin typed view over one cached split, with subsetting helpers."""

    FIELDS = (
        "X", "mask", "y", "iforest", "med_mag",
        "chi2", "chi2_smooth", "vonneumann", "n_obs", "row_idx",
    )

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        for field in self.FIELDS:
            setattr(self, field, arrays[field])

    def subset(self, sel: np.ndarray) -> "SplitArrays":
        return SplitArrays({k: getattr(self, k)[sel] for k in self.FIELDS})

    def constant_only(self) -> "SplitArrays":
        return self.subset(self.y == 0)

    def stratified_subsample(self, n_total: int, seed: int) -> "SplitArrays":
        """~n_total rows, proportionally per class (each class >= 1 row)."""
        rng = np.random.default_rng(seed)
        frac = min(1.0, n_total / len(self.y))
        keep = []
        for c in np.unique(self.y):
            idx = np.flatnonzero(self.y == c)
            n_c = max(1, int(round(len(idx) * frac)))
            keep.append(rng.choice(idx, size=min(n_c, len(idx)), replace=False))
        sel = np.sort(np.concatenate(keep))
        return self.subset(sel)

    def __len__(self) -> int:
        return len(self.y)

    def dataset(self) -> Dataset:
        return TensorDataset(
            torch.from_numpy(self.X),
            torch.from_numpy(self.mask),
            torch.from_numpy(self.y.astype(np.int64)),
        )


def make_loader(
    split: SplitArrays, batch_size: int, shuffle: bool, seed: int = 42
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        split.dataset(),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # tensors are in RAM; workers only add Windows spawn overhead
        generator=generator if shuffle else None,
        drop_last=False,
    )
