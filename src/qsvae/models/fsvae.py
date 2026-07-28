"""Spiking MLP variational autoencoder for LHC anomaly detection.

The model retains the FSVAE latent machinery, losses (reconstruction MSE plus
MMD of posterior/prior Bernoulli probabilities in PSP space), and per-sample
anomaly scores for flattened di-jet latent-vector inputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import (
    MembraneOutputLayer,
    NeuronSpec,
    PSP,
    tdLinear,
)
from .posterior import PosteriorBernoulliSTBP
from .prior import PriorBernoulliSTBP


class FSVAEBase(nn.Module):
    """Latent machinery, losses and scores shared by both architectures."""

    uses_mask = False  # overridden where an observation mask applies

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.latent_dim = cfg.latent_dim
        self.n_steps = cfg.n_steps
        self.k = cfg.k
        self.spec = NeuronSpec.from_model_config(cfg)
        self.prior = PriorBernoulliSTBP(cfg.latent_dim, cfg.k, cfg.n_steps, self.spec)
        self.posterior = PosteriorBernoulliSTBP(cfg.latent_dim, cfg.k, cfg.n_steps, self.spec)
        self.psp = PSP()
        self.p = 0.0  # scheduled-sampling probability, set by update_p()

    # ------------------------------------------------------------------ helpers
    def direct_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Direct input encoding: repeat the analog input over SNN timesteps."""
        x = x.unsqueeze(-1)
        return x.repeat(*([1] * (x.dim() - 1)), self.n_steps)

    def make_target(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, x: torch.Tensor, scheduled: bool = False):
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _latent(self, latent_x: torch.Tensor, scheduled: bool):
        sampled_z, q_z = self.posterior(latent_x)
        p_z = self.prior(sampled_z, scheduled, self.p)
        return sampled_z, q_z, p_z

    def forward(self, x: torch.Tensor, scheduled: bool = False):
        sampled_z, q_z, p_z = self.encode(x, scheduled)
        x_recon = self.decode(sampled_z)
        return x_recon, q_z, p_z, sampled_z

    @torch.no_grad()
    def sample(self, batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        sampled_z = self.prior.sample(batch_size)
        return self.decode(sampled_z), sampled_z

    # ------------------------------------------------------------------- losses
    def loss_function_mmd(
        self,
        x_target: torch.Tensor,
        x_recon: torch.Tensor,
        q_z: torch.Tensor,
        p_z: torch.Tensor,
        distance_weight: float = 1.0,
        band_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        recons_loss = F.mse_loss(x_recon, x_target)
        q_z_ber = torch.mean(q_z, dim=2)  # Bernoulli probs (N, C_lat, T)
        p_z_ber = torch.mean(p_z, dim=2)
        mmd_loss = torch.mean((self.psp(q_z_ber) - self.psp(p_z_ber)) ** 2)
        loss = recons_loss + distance_weight * mmd_loss
        return {
            "loss": loss,
            "reconstruction_loss": recons_loss,
            "distance_loss": mmd_loss,
        }

    # ----------------------------------------------------------- anomaly scores
    @torch.no_grad()
    def per_sample_scores(
        self,
        x_target: torch.Tensor,
        x_recon: torch.Tensor,
        q_z: torch.Tensor,
        p_z: torch.Tensor,
        mask: torch.Tensor | None = None,
        distance_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Per-sample anomaly statistics (all (N,), larger = more anomalous).

        mask: optional observation mask; None for feature inputs (then recon_obs == recon_all).
        """
        err2 = (x_recon - x_target) ** 2
        reduce_dims = tuple(range(1, err2.dim()))
        recon_all = err2.mean(dim=reduce_dims)
        if mask is not None and self.uses_mask:
            m = mask if mask.dim() == 3 else mask.unsqueeze(1)  # (N, 1, L)
            recon_obs = (err2 * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)
        else:
            recon_obs = recon_all
        q_z_ber = torch.mean(q_z, dim=2)
        p_z_ber = torch.mean(p_z, dim=2)
        mmd = ((self.psp(q_z_ber) - self.psp(p_z_ber)) ** 2).mean(dim=(1, 2))
        elbo = recon_obs + distance_weight * mmd
        return {
            "recon_all": recon_all,
            "recon_obs": recon_obs,
            "mmd": mmd,
            "elbo": elbo,
        }

    # ------------------------------------------------------- scheduled sampling
    def update_p(self, epoch: int, max_epoch: int) -> None:
        init_p, last_p = 0.1, 0.3
        self.p = (last_p - init_p) * epoch / max_epoch + init_p


class FSVAEMLP(FSVAEBase):
    """Feature variant: spiking MLP encoder/decoder over (N, C, T)."""

    uses_mask = False

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        hidden_dims = list(cfg.hidden_dims)
        self.hidden_dims = hidden_dims.copy()

        dims = [cfg.in_channels] + hidden_dims
        self.encoder = nn.Sequential(
            *[
                tdLinear(
                    dims[i],
                    dims[i + 1],
                    bias=True,
                    bn=self.spec.bn(dims[i + 1]),
                    spike=self.spec.spike(),
                )
                for i in range(len(dims) - 1)
            ]
        )
        self.before_latent_layer = tdLinear(
            hidden_dims[-1],
            cfg.latent_dim,
            bias=True,
            bn=self.spec.bn(cfg.latent_dim),
            spike=self.spec.spike(),
        )

        rev = hidden_dims[::-1]
        self.decoder_input = tdLinear(
            cfg.latent_dim,
            rev[0],
            bias=True,
            bn=self.spec.bn(rev[0]),
            spike=self.spec.spike(),
        )
        self.decoder = nn.Sequential(
            *[
                tdLinear(
                    rev[i],
                    rev[i + 1],
                    bias=True,
                    bn=self.spec.bn(rev[i + 1]),
                    spike=self.spec.spike(),
                )
                for i in range(len(rev) - 1)
            ]
        )
        # Final analog layer (no BN, no spike) feeding the membrane readout.
        self.final_layer = tdLinear(rev[-1], cfg.out_channels, bias=True)
        self.membrane_output_layer = MembraneOutputLayer(cfg.n_steps)

    def make_target(self, x: torch.Tensor) -> torch.Tensor:
        return x  # reconstruct the full feature vector

    def encode(self, x: torch.Tensor, scheduled: bool = False):
        x = self.encoder(x)  # (N, C_h, T)
        latent_x = self.before_latent_layer(x)  # (N, C_lat, T)
        return self._latent(latent_x, scheduled)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        result = self.decoder_input(z)
        result = self.decoder(result)
        result = self.final_layer(result)  # (N, C_out, T)
        return torch.tanh(self.membrane_output_layer(result))  # (N, C_out)


def build_model(cfg: ModelConfig) -> FSVAEBase:
    if cfg.arch == "mlp":
        return FSVAEMLP(cfg)
    raise ValueError(f"unknown arch '{cfg.arch}'")
