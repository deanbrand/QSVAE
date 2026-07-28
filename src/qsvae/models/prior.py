"""Autoregressive Bernoulli prior p(z_t | z_<t).

Faithful port of ``fsvae_prior.PriorBernoulliSTBP``. During training the prior
is teacher-forced with the posterior's sampled z (shifted by one step); with
scheduled sampling it consumes its own samples with probability ``p`` for
t >= 5 (linear 0.1 -> 0.3 over training, set by the model). ``sample()`` is the
ancestral generator used for unconditional generation.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn

from .layers import NeuronSpec, tdLinear


class PriorBernoulliSTBP(nn.Module):
    def __init__(
        self, latent_dim: int, k: int, n_steps: int, spec: NeuronSpec | None = None
    ) -> None:
        super().__init__()
        self.channels = latent_dim
        self.k = k
        self.n_steps = n_steps
        spec = spec or NeuronSpec()

        c = latent_dim
        self.layers = nn.Sequential(
            tdLinear(c, c * 2, bias=True, bn=spec.bn(c * 2, alpha=2), spike=spec.spike()),
            tdLinear(c * 2, c * 4, bias=True, bn=spec.bn(c * 4, alpha=2), spike=spec.spike()),
            tdLinear(c * 4, c * k, bias=True, bn=spec.bn(c * k, alpha=2), spike=spec.spike()),
        )
        self.register_buffer("initial_input", torch.zeros(1, c, 1))  # z_0

    def forward(
        self, z: torch.Tensor, scheduled: bool = False, p: float = 0.0
    ) -> torch.Tensor:
        if scheduled:
            return self._forward_scheduled_sampling(z, p)
        return self._forward(z)

    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        """Teacher-forced: condition on the posterior's z shifted right by one."""
        batch = z.shape[0]
        z = z.detach()
        z0 = self.initial_input.repeat(batch, 1, 1)
        inputs = torch.cat([z0, z[..., :-1]], dim=-1)  # (B, C, T)
        p_z = self.layers(inputs)  # (B, C*k, T)
        return p_z.view(batch, self.channels, self.k, self.n_steps)

    def _forward_scheduled_sampling(self, z: torch.Tensor, p: float) -> torch.Tensor:
        """With probability p (t >= 5, training only) feed the prior its own samples."""
        batch = z.shape[0]
        z = z.detach()

        z_t_minus = self.initial_input.repeat(batch, 1, 1)  # (B, C, 1)
        if self.training:
            with torch.no_grad():
                for t in range(self.n_steps - 1):
                    if t >= 5 and random.random() < p:
                        outputs = self.layers(z_t_minus)  # (B, C*k, t+1)
                        p_z_t = outputs[..., -1]  # (B, C*k)
                        prob1 = p_z_t.view(batch, self.channels, self.k).mean(-1)
                        prob1 = prob1 + 1e-3 * torch.randn_like(prob1)
                        z_t = (prob1 > 0.5).float().view(batch, self.channels, 1)
                        z_t_minus = torch.cat([z_t_minus, z_t], dim=-1)
                    else:
                        z_t_minus = torch.cat(
                            [z_t_minus, z[..., t].unsqueeze(-1)], dim=-1
                        )
        else:
            z_t_minus = torch.cat([z_t_minus, z[..., :-1]], dim=-1)  # (B, C, T)

        z_t_minus = z_t_minus.detach()
        p_z = self.layers(z_t_minus)  # (B, C*k, T)
        return p_z.view(batch, self.channels, self.k, self.n_steps)

    @torch.no_grad()
    def sample(self, batch_size: int = 64) -> torch.Tensor:
        """Ancestral sampling from p(z): returns binary (B, C, T)."""
        z_t_minus = self.initial_input.repeat(batch_size, 1, 1)
        for _ in range(self.n_steps):
            outputs = self.layers(z_t_minus)
            p_z_t = outputs[..., -1].view(batch_size, self.channels, self.k)
            idx = torch.randint(
                0, self.k, (batch_size, self.channels, 1), device=z_t_minus.device
            )
            z_t = p_z_t.gather(2, idx)  # (B, C, 1)
            z_t_minus = torch.cat([z_t_minus, z_t], dim=-1)
        return z_t_minus[..., 1:]  # drop z_0
