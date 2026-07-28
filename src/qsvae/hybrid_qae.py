"""Hybrid quantum-classical autoencoder baseline.

Vendored verbatim from a co-author's original implementation (C.M.M.; see the
paper's author-contribution statement); model code unchanged.

This module contains only the model, training, checkpoint, reconstruction,
and anomaly-score interfaces. It does not perform data loading, splitting,
standardisation, PCA, plotting, threshold selection, or metric calculation.

Two matched variants are provided:

- EntangledHybridQAE: includes nearest-neighbour CNOT gates.
- NonEntangledHybridQAE: contains no two-qubit gates.

Both variants use angle encoding with data re-uploading. A fixed number of
qubits can therefore process latent vectors of dimensions 4, 6, 8, 16, 32,
or other positive dimensions.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


Variant = Literal["entangled", "non_entangled"]


def set_random_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _as_float_tensor(data: Any) -> torch.Tensor:
    """Convert a matrix-like object to a finite CPU float tensor."""

    if isinstance(data, torch.Tensor):
        tensor = data.detach().to(dtype=torch.float32, device="cpu")
    else:
        tensor = torch.as_tensor(
            np.asarray(data),
            dtype=torch.float32,
            device="cpu",
        )

    if tensor.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional matrix, received {tuple(tensor.shape)}."
        )

    if not torch.isfinite(tensor).all():
        raise ValueError("Input data contain NaN or infinite values.")

    return tensor


class MLPDecoder(nn.Module):
    """One-hidden-layer classical decoder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()

        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def _apply_ring_entanglement(wires: tuple[int, ...]) -> None:
    """Apply one nearest-neighbour CNOT ring."""

    if len(wires) < 2:
        return

    for control, target in zip(wires[:-1], wires[1:]):
        qml.CNOT(wires=[control, target])

    if len(wires) > 2:
        qml.CNOT(wires=[wires[-1], wires[0]])


def _build_quantum_layer(
    *,
    input_dim: int,
    n_qubits: int,
    n_layers: int,
    entangled: bool,
    angle_scale: float,
    quantum_device: str,
) -> tuple[qml.qnn.TorchLayer, int, int]:
    """Construct the data-reuploading quantum encoder."""

    if input_dim < 1:
        raise ValueError("input_dim must be positive.")
    if n_qubits < 1:
        raise ValueError("n_qubits must be positive.")
    if n_layers < 1:
        raise ValueError("n_layers must be positive.")
    if angle_scale <= 0:
        raise ValueError("angle_scale must be positive.")

    n_feature_blocks = math.ceil(input_dim / n_qubits)
    padded_dim = n_feature_blocks * n_qubits
    wires = tuple(range(n_qubits))

    device = qml.device(quantum_device, wires=n_qubits)

    @qml.qnode(device, interface="torch", diff_method="best")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor):
        # One layer means one complete pass through all feature blocks.
        for layer in range(n_layers):
            for block in range(n_feature_blocks):
                start = block * n_qubits
                stop = start + n_qubits
                feature_block = inputs[..., start:stop]

                qml.AngleEmbedding(
                    features=angle_scale * feature_block,
                    wires=wires,
                    rotation="Y",
                )

                for qubit in wires:
                    qml.Rot(
                        weights[layer, block, qubit, 0],
                        weights[layer, block, qubit, 1],
                        weights[layer, block, qubit, 2],
                        wires=qubit,
                    )

                if entangled:
                    _apply_ring_entanglement(wires)

        return (
            [qml.expval(qml.PauliZ(qubit)) for qubit in wires]
            + [qml.expval(qml.PauliX(qubit)) for qubit in wires]
        )

    weight_shapes = {
        "weights": (
            n_layers,
            n_feature_blocks,
            n_qubits,
            3,
        )
    }

    quantum_layer = qml.qnn.TorchLayer(
        circuit,
        weight_shapes,
    )

    return quantum_layer, padded_dim, n_feature_blocks


class HybridQuantumAutoencoder(nn.Module):
    """Base hybrid QAE using angle encoding and data re-uploading.

    Prepared input vectors are divided into blocks of ``n_qubits`` features.
    Every circuit layer re-uploads all blocks, allowing a fixed number of
    qubits to process latent dimensions such as 4, 6, 8, 16, and 32.

    The model expects already prepared floating-point vectors. When inputs
    lie approximately in [-1, 1], the default ``angle_scale=pi`` maps them
    to rotation angles in approximately [-pi, pi]. If inputs are already
    angles, set ``angle_scale=1.0``.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        hidden_dim: int = 32,
        entangled: bool,
        angle_scale: float = math.pi,
        quantum_device: str = "lightning.qubit",
        seed: int = 42,
    ) -> None:
        super().__init__()

        set_random_seed(seed)

        self.input_dim = int(input_dim)
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.entangled = bool(entangled)
        self.angle_scale = float(angle_scale)
        self.quantum_device = str(quantum_device)
        self.seed = int(seed)

        (
            self.quantum_encoder,
            self.padded_dim,
            self.n_feature_blocks,
        ) = _build_quantum_layer(
            input_dim=self.input_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            entangled=self.entangled,
            angle_scale=self.angle_scale,
            quantum_device=self.quantum_device,
        )

        self.decoder = MLPDecoder(
            input_dim=2 * self.n_qubits,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
        )

    @property
    def variant(self) -> Variant:
        return "entangled" if self.entangled else "non_entangled"

    def configuration(self) -> dict[str, Any]:
        """Return the model configuration needed for checkpoint loading."""

        return {
            "variant": self.variant,
            "input_dim": self.input_dim,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "hidden_dim": self.hidden_dim,
            "angle_scale": self.angle_scale,
            "quantum_device": self.quantum_device,
            "seed": self.seed,
        }

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        single_sample = inputs.ndim == 1

        if single_sample:
            inputs = inputs.unsqueeze(0)

        if inputs.ndim != 2:
            raise ValueError(
                f"Expected a two-dimensional batch, received {tuple(inputs.shape)}."
            )

        if inputs.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, received {inputs.shape[1]}."
            )

        inputs = inputs.to(dtype=torch.float32)

        if self.padded_dim > self.input_dim:
            circuit_inputs = F.pad(
                inputs,
                pad=(0, self.padded_dim - self.input_dim),
                mode="constant",
                value=0.0,
            )
        else:
            circuit_inputs = inputs

        quantum_features = self.quantum_encoder(circuit_inputs)
        quantum_features = quantum_features.to(dtype=inputs.dtype)
        reconstruction = self.decoder(quantum_features)

        return reconstruction.squeeze(0) if single_sample else reconstruction


class EntangledHybridQAE(HybridQuantumAutoencoder):
    """Hybrid QAE with nearest-neighbour CNOT entanglement."""

    def __init__(
        self,
        input_dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        hidden_dim: int = 32,
        angle_scale: float = math.pi,
        quantum_device: str = "lightning.qubit",
        seed: int = 42,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            entangled=True,
            angle_scale=angle_scale,
            quantum_device=quantum_device,
            seed=seed,
        )


class NonEntangledHybridQAE(HybridQuantumAutoencoder):
    """Matched hybrid QAE with all two-qubit gates removed."""

    def __init__(
        self,
        input_dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        hidden_dim: int = 32,
        angle_scale: float = math.pi,
        quantum_device: str = "lightning.qubit",
        seed: int = 42,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            entangled=False,
            angle_scale=angle_scale,
            quantum_device=quantum_device,
            seed=seed,
        )


def build_model(
    variant: Variant,
    input_dim: int,
    *,
    n_qubits: int = 4,
    n_layers: int = 1,
    hidden_dim: int = 32,
    angle_scale: float = math.pi,
    quantum_device: str = "lightning.qubit",
    seed: int = 42,
) -> HybridQuantumAutoencoder:
    """Build the entangled or non-entangled model."""

    common_arguments = {
        "input_dim": input_dim,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "angle_scale": angle_scale,
        "quantum_device": quantum_device,
        "seed": seed,
    }

    if variant == "entangled":
        return EntangledHybridQAE(**common_arguments)

    if variant == "non_entangled":
        return NonEntangledHybridQAE(**common_arguments)

    raise ValueError(
        "variant must be 'entangled' or 'non_entangled'."
    )


@dataclass(frozen=True)
class TrainingHistory:
    """Training results returned by ``train_model``."""

    train_loss: list[float]
    val_loss: list[float]
    training_time_sec: float
    best_epoch: int
    best_val_loss: float


def _mean_reconstruction_loss(
    model: nn.Module,
    data: torch.Tensor,
    *,
    batch_size: int,
) -> float:
    loader = DataLoader(
        TensorDataset(data),
        batch_size=batch_size,
        shuffle=False,
    )

    losses: list[float] = []
    model.eval()

    with torch.no_grad():
        for (batch,) in loader:
            reconstruction = model(batch)
            losses.append(
                float(
                    F.mse_loss(
                        reconstruction,
                        batch,
                        reduction="mean",
                    ).item()
                )
            )

    return float(np.mean(losses))


def train_model(
    model: HybridQuantumAutoencoder,
    X_train: Any,
    X_val: Any,
    *,
    learning_rate: float = 0.01,
    batch_size: int = 128,
    n_epochs: int = 100,
    seed: int = 42,
    print_every: int = 10,
    patience: int | None = None,
    restore_best: bool = True,
) -> TrainingHistory:
    """Train on already prepared background samples.

    ``X_train`` and ``X_val`` must contain normal/background samples only.
    """

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if n_epochs < 1:
        raise ValueError("n_epochs must be positive.")
    if patience is not None and patience < 1:
        raise ValueError("patience must be positive or None.")

    set_random_seed(seed)

    train_tensor = _as_float_tensor(X_train)
    val_tensor = _as_float_tensor(X_val)

    if train_tensor.shape[1] != model.input_dim:
        raise ValueError(
            f"Training data have {train_tensor.shape[1]} features, "
            f"but the model expects {model.input_dim}."
        )

    if val_tensor.shape[1] != model.input_dim:
        raise ValueError(
            f"Validation data have {val_tensor.shape[1]} features, "
            f"but the model expects {model.input_dim}."
        )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        batch_losses: list[float] = []

        for (batch,) in train_loader:
            optimizer.zero_grad(set_to_none=True)

            reconstruction = model(batch)
            loss = F.mse_loss(
                reconstruction,
                batch,
                reduction="mean",
            )

            loss.backward()
            optimizer.step()

            batch_losses.append(float(loss.item()))

        train_loss = float(np.mean(batch_losses))
        val_loss = _mean_reconstruction_loss(
            model,
            val_tensor,
            batch_size=batch_size,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            epoch == 1
            or epoch == n_epochs
            or epoch % print_every == 0
        ):
            print(
                f"Epoch {epoch:03d}/{n_epochs:03d} | "
                f"train MSE={train_loss:.6f} | "
                f"val MSE={val_loss:.6f}"
            )

        if (
            patience is not None
            and epochs_without_improvement >= patience
        ):
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch was {best_epoch}."
            )
            break

    training_time = time.perf_counter() - start_time

    if restore_best:
        model.load_state_dict(best_state)

    return TrainingHistory(
        train_loss=train_losses,
        val_loss=val_losses,
        training_time_sec=float(training_time),
        best_epoch=int(best_epoch),
        best_val_loss=float(best_val_loss),
    )


def reconstruct(
    model: HybridQuantumAutoencoder,
    X: Any,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Return reconstructed vectors."""

    tensor = _as_float_tensor(X)

    if tensor.shape[1] != model.input_dim:
        raise ValueError(
            f"Data have {tensor.shape[1]} features, "
            f"but the model expects {model.input_dim}."
        )

    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=batch_size,
        shuffle=False,
    )

    outputs: list[torch.Tensor] = []
    model.eval()

    with torch.no_grad():
        for (batch,) in loader:
            outputs.append(model(batch).cpu())

    return torch.cat(outputs, dim=0).numpy()


def score_samples(
    model: HybridQuantumAutoencoder,
    X: Any,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Return per-sample reconstruction MSE anomaly scores.

    Larger values indicate more anomalous samples.
    """

    tensor = _as_float_tensor(X)
    reconstruction = torch.as_tensor(
        reconstruct(
            model,
            tensor,
            batch_size=batch_size,
        ),
        dtype=torch.float32,
    )

    scores = torch.mean(
        (reconstruction - tensor) ** 2,
        dim=1,
    )

    return scores.numpy()


def save_checkpoint(
    model: HybridQuantumAutoencoder,
    output_path: str | Path,
) -> None:
    """Save model configuration and parameters."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "configuration": model.configuration(),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    quantum_device: str | None = None,
) -> HybridQuantumAutoencoder:
    """Load a saved model checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    configuration = dict(checkpoint["configuration"])

    if quantum_device is not None:
        configuration["quantum_device"] = quantum_device

    model = build_model(**configuration)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model
