"""Configuration dataclasses for the QSVAE LHC anomaly-detection pipeline.

Every experimental knob lives here; the resolved configuration is serialised to
``config.json`` inside each run directory so results are reproducible.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

# Project root for the src-layout package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- LHC new-physics classes ---------------------------------------------------
# One-class task on the Belis/Wozniak (Comm. Phys. 2024) AE-latent dataset: normal
# (y=0) = QCD multijet background; anomalies (y>=1) = the three BSM signals. Each
# signal is scored separately against the background (per-signal AUROC / 1/eps_b).
CLASSES_HEP = ["Background", "NarrowG", "BroadG", "AtoHZ"]
CLASS_LABELS_HEP = {
    "Background": "QCD background",
    "NarrowG": r"Narrow $G\to WW$",
    "BroadG": r"Broad $G\to WW$",
    "AtoHZ": r"$A\to HZ\to ZZZ$",
}
# canonical signal-key -> class name (used by the hep adapter to assign y indices)
HEP_SIGNAL_CLASSES = {"narrow_g": "NarrowG", "broad_g": "BroadG", "ato_hz": "AtoHZ"}
MLP_HIDDEN_DIMS = (256, 128)  # default spiking-MLP widths for input_mode="features"


@dataclass
class DataConfig:
    cache_dir: str = str(PROJECT_ROOT / "data_cache")
    dataset: str = "hep"
    hep_dir: str = str(PROJECT_ROOT / "data")  # extracted HDF5 latents + hep_manifest.json
    hep_tag: str = "qml"  # names the dataset subset -> distinct cache namespace
    hep_latent_dim: int = 16  # per-jet latent l (released 4/8/16/32; shipped tarball = 16); width = 2*l
    hep_signal: str = "all"  # "all" or one of narrow_g/broad_g/ato_hz (which signals to score)
    hep_max_normal: int = 0  # cap the background-train pool (0 = all)
    hep_max_test: int = 0  # cap per-class test size (background + EACH signal; 0 = all) for tractable eval
    input_mode: str = "features"

    def cache_key(self) -> str:
        # Historical keys change here; these caches are regenerable.
        payload = {
            "version": 2,
            "input_mode": self.input_mode,
            "dataset": self.dataset,
            "hep_dir": self.hep_dir,
            "hep_tag": self.hep_tag,
            "hep_latent_dim": self.hep_latent_dim,
            "hep_signal": self.hep_signal,
            "hep_max_normal": self.hep_max_normal,
            "hep_max_test": self.hep_max_test,
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return digest[:12]


@dataclass
class ModelConfig:
    arch: str = "mlp"
    neuron: str = "lif"  # "lif" (FSVAE) or "qlif" (quantum-inspired Alpha neuron -> QSVAE)
    qlif_threshold: float = 0.75
    qlif_t1: float = 60.0
    qlif_tau: float = 1.0
    qlif_bn_scale: float = 1.0  # tdBN angle scale for QLIF (~12% firing at init)
    qlif_graded: bool = False  # binary spikes (keeps the fully-spiking latent)
    qlif_grad_clamp: float = 1.0  # bound recurrent dmu/dmem for stable BPTT
    smoothsat_gain: float = 4.0  # logistic gain of the "smoothsat" bounded-classical control (E5)
    latent_dim: int = 64
    k: int = 20
    n_steps: int = 16
    hidden_dims: tuple[int, ...] = MLP_HIDDEN_DIMS
    # mlp: in_channels = out_channels = the flattened di-jet latent width.
    in_channels: int = 3   # overwritten in RunConfig.__post_init__ (= 2 * hep_latent_dim)
    out_channels: int = 1  # overwritten in RunConfig.__post_init__


@dataclass
class TrainConfig:
    name: str = "baseline"
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-3
    distance_weight: float = 1.0
    scheduled: bool = True
    grad_clip: float = 0.0  # per-element gradient value clip (0 = off; ~1.0 for QLIF)
    limit_train: int = 0  # 0 = use all background training events
    seed: int = 42
    device: str | None = None
    runs_dir: str = str(PROJECT_ROOT / "runs")
    eval_after: bool = True


@dataclass
class EvalConfig:
    mc_samples: int = 3
    batch_size: int = 512
    limit_eval: int = 0  # 0 = full test split; otherwise stratified subsample
    n_bootstrap: int = 200
    ad_suite: bool = True  # run the PyOD strong-AD suite (HEP: skip in multi-seed runs, it is seed-independent)
    seed: int = 42
    device: str | None = None


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        if self.data.input_mode == "features":
            self.model.arch = "mlp"
            n_feat = 2 * int(self.data.hep_latent_dim)
            self.model.in_channels = n_feat
            self.model.out_channels = n_feat

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> "RunConfig":
        raw = json.loads(text)
        # Shipped run configs retain fields from the pre-publication research tree.
        def known(config_type, values):
            names = {f.name for f in dataclasses.fields(config_type)}
            return {k: v for k, v in values.items() if k in names}

        data = known(DataConfig, raw["data"])
        model = known(ModelConfig, raw["model"])
        train = known(TrainConfig, raw["train"])
        eval_ = known(EvalConfig, raw["eval"])
        if "hidden_dims" in model:
            model["hidden_dims"] = tuple(model["hidden_dims"])
        cfg = cls(
            data=DataConfig(**data),
            model=ModelConfig(**model),
            train=TrainConfig(**train),
            eval=EvalConfig(**eval_),
        )
        return cfg

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        return cls.from_json(path.read_text(encoding="utf-8"))
