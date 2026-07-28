"""Autoregressive Bernoulli posterior q(z_t | x_<=t, z_<t).

Faithful port of ``fsvae_posterior.PosteriorBernoulliSTBP``. The posterior SNN
emits ``k`` binary outputs per latent channel per timestep; the channel's
Bernoulli probability is the mean of those ``k`` spikes, and sampling draws one
of the ``k`` uniformly (an unbiased Bernoulli draw). Runs in two phases:

1. a no-grad sequential rollout over t to pre-sample the conditioning history
   ``z_<t`` (caching the random pick-one-of-k indices), then
2. a single grad-enabled full-sequence pass re-using the cached indices, so
   that tdBN statistics see complete sequences and gradients flow through one
   batched forward.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import NeuronSpec, tdLinear


class PosteriorBernoulliSTBP(nn.Module):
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
            tdLinear(c * 2, c * 2, bias=True, bn=spec.bn(c * 2, alpha=2), spike=spec.spike()),
            tdLinear(c * 2, c * 4, bias=True, bn=spec.bn(c * 4, alpha=2), spike=spec.spike()),
            tdLinear(c * 4, c * k, bias=True, bn=spec.bn(c * k, alpha=2), spike=spec.spike()),
        )
        self.register_buffer("initial_input", torch.zeros(1, c, 1))  # z_0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, C, T) encoder output spikes.
        Returns sampled_z (B, C, T) binary and q_z (B, C, k, T).
        """
        batch, c, n_steps = x.shape
        assert c == self.channels and n_steps == self.n_steps

        # Phase 1: sequential pre-sampling of z_<t without gradient.
        random_indices = []
        with torch.no_grad():
            z_t_minus = self.initial_input.repeat(batch, 1, 1)  # (B, C, 1)
            for t in range(self.n_steps - 1):
                inputs = torch.cat([x[..., : t + 1], z_t_minus], dim=1)  # (B, 2C, t+1)
                outputs = self.layers(inputs)  # (B, C*k, t+1)
                q_z_t = outputs[..., -1].view(batch, c, self.k)
                idx = torch.randint(0, self.k, (batch, c, 1), device=x.device)
                random_indices.append(idx)
                z_t = q_z_t.gather(2, idx)  # (B, C, 1)
                z_t_minus = torch.cat([z_t_minus, z_t], dim=-1)

        z_t_minus = z_t_minus.detach()  # (B, C, T): z_0 .. z_{T-1}

        # Phase 2: one grad-enabled pass over the full sequence.
        q_z = self.layers(torch.cat([x, z_t_minus], dim=1))  # (B, C*k, T)
        q_z = q_z.view(batch, c, self.k, self.n_steps)

        # Re-sample with the cached indices (fresh index for the final step).
        random_indices.append(torch.randint(0, self.k, (batch, c, 1), device=x.device))
        idx_all = torch.cat(random_indices, dim=-1)  # (B, C, T)
        sampled_z = q_z.gather(2, idx_all.unsqueeze(2)).squeeze(2)  # (B, C, T)

        return sampled_z, q_z
