"""Spiking layers for the QSVAE/FSVAE models.

Faithful port of FullySpikingVAE/fsvae_models/snn_layers.py (Kamata et al., AAAI 2022).
Fully-connected and latent stacks carry ``(N, C, T)`` tensors, with the SNN
time axis ``T`` always last. All published constants are kept:

- LIF: ``u_t = tau*u_{t-1}*(1 - o_{t-1}) + x_t``, ``o_t = H(u_t - V_th)`` with
  hard reset; ``V_th = 0.2``, ``tau = 0.25``.
- Surrogate gradient: rectangular boxcar of width ``2*0.5`` centred on 0.
- tdBN scaled by ``alpha * V_th`` (Zheng et al. 2021), normalising over batch,
  sample and SNN-time axes.
- PSP first-order synaptic filter with ``tau_s = 2``; membrane readout with
  ``tau_out = 0.8``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..alpha import AlphaSurrogate

V_TH = 0.2
TAU_MEM = 0.25
SURROGATE_WIDTH = 0.5  # "aa" in the original implementation
TAU_SYN = 2.0
TAU_OUT = 0.8

# Quantum-inspired LIF (QLIF / Alpha) defaults. The membrane is a qubit
# excited-state population in [0,1]; the input drive is a rotation angle, so the
# tdBN scale that suits it differs from the LIF current scale V_TH (a scale of
# ~1.0 gives ~12 % firing at init, matching the LIF regime).
QLIF_THRESHOLD = 0.75
QLIF_T1 = 60.0
QLIF_TAU = 1.0
QLIF_BN_SCALE = 1.0
QLIF_GRAD_CLAMP = 1.0  # bound the recurrent dmu/dmem term for stable BPTT
SMOOTHSAT_GAIN = 4.0   # logistic gain of the smooth-saturating ablation neuron (E5); gain 4 fires near
                       # the same drive as the hard clamp (threshold 0.75) -- see SmoothSatLIFSpike


class SpikeAct(torch.autograd.Function):
    """Heaviside spike with rectangular surrogate gradient."""

    @staticmethod
    def forward(ctx, membrane):
        ctx.save_for_backward(membrane)
        return torch.gt(membrane, V_TH).float()

    @staticmethod
    def backward(ctx, grad_output):
        (membrane,) = ctx.saved_tensors
        # Boxcar: nonzero gradient 1/(2*aa) where |u| < aa (as in the original code,
        # the window is centred on 0 rather than V_th).
        hu = (membrane.abs() < SURROGATE_WIDTH).float() / (2 * SURROGATE_WIDTH)
        return grad_output * hu


class LIFSpike(nn.Module):
    """Iterative LIF over the trailing SNN-time axis; input is synaptic current."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        u = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        o_prev = torch.zeros_like(u)
        outputs = []
        for t in range(n_steps):
            u = TAU_MEM * u * (1 - o_prev) + x[..., t]
            o_prev = SpikeAct.apply(u)
            outputs.append(o_prev)
        return torch.stack(outputs, dim=-1)


class QLIFSpike(nn.Module):
    """Quantum-inspired LIF over the trailing SNN-time axis.

    Drop-in replacement for :class:`LIFSpike`: the per-timestep input ``x[...,t]``
    is the rotation drive ``theta`` (the weighted, tdBN-normalised input), and the
    recurrent membrane is a qubit excited-state population evolved by the
    :class:`~qsvae.alpha.AlphaSurrogate` single-rotation update
    ``mem' = sin^2((theta + mu)/2)``, ``mu = 2 arcsin(sqrt(lambda*mem))``. Emits
    binary spikes (``graded=False``) so the fully-spiking / Bernoulli-latent
    structure of the FSVAE is preserved, or the graded membrane (``graded=True``).
    """

    def __init__(
        self,
        threshold: float = QLIF_THRESHOLD,
        t1: float = QLIF_T1,
        tau: float = QLIF_TAU,
        graded: bool = False,
        grad_clamp: float | None = QLIF_GRAD_CLAMP,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.lam = math.exp(-tau / t1)
        self.graded = graded
        self.grad_clamp = grad_clamp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        mem = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(n_steps):
            out, mem = AlphaSurrogate.apply(
                x[..., t], mem, self.threshold, self.lam, self.graded, self.grad_clamp
            )
            outputs.append(out)
        return torch.stack(outputs, dim=-1)


class ClampSpikeAct(torch.autograd.Function):
    """Heaviside spike at an arbitrary threshold with a fast-sigmoid surrogate gradient (the same
    surrogate as :class:`~qsvae.alpha.AlphaSurrogate`), for the bounded-classical ablation neuron."""

    @staticmethod
    def forward(ctx, mem, threshold):
        ctx.save_for_backward(mem)
        ctx.threshold = threshold
        return (mem >= threshold).to(mem.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (mem,) = ctx.saved_tensors
        sg = 1.0 / (1.0 + (math.pi * (mem - ctx.threshold)).pow(2))
        return grad_output * sg, None


class ClampedLIFSpike(nn.Module):
    """Bounded-classical ablation control for :class:`QLIFSpike` (the E4 experiment).

    A standard LIF whose membrane is SATURATED to ``[0, 1]`` (a plain clamped/bounded neuron), with
    ordinary linear leaky integration ``mem' = clamp(lambda*mem + theta, 0, 1)`` -- the SAME bounded
    dynamic range, firing threshold and leak as QLIF, but WITHOUT the quantum-inspired ``sin^2`` rotation
    that couples the integrate and leak steps. Building the spiking VAE from this neuron and comparing it
    against the QSVAE isolates whether the QSVAE's training stability and noise robustness come from
    membrane boundedness per se, or specifically from the QLIF dynamics. Spikes use the same fast-sigmoid
    surrogate as QLIF; no recurrent gradient clamp is needed (the linear+clamp update has no divergence).
    """

    def __init__(self, threshold: float = QLIF_THRESHOLD, t1: float = QLIF_T1,
                 tau: float = QLIF_TAU, graded: bool = False) -> None:
        super().__init__()
        self.threshold = threshold
        self.lam = math.exp(-tau / t1)
        self.graded = graded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        mem = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(n_steps):
            mem = torch.where(mem >= self.threshold, torch.zeros_like(mem), mem)  # hard reset after a spike
            mem = (self.lam * mem + x[..., t]).clamp(0.0, 1.0)                     # bounded leaky integration
            out = mem if self.graded else ClampSpikeAct.apply(mem, self.threshold)
            outputs.append(out)
        return torch.stack(outputs, dim=-1)


class SmoothSatLIFSpike(nn.Module):
    """Smooth-saturating classical ablation control for :class:`QLIFSpike` (the E5 experiment).

    Like :class:`ClampedLIFSpike` this is a bounded ``[0, 1]`` classical neuron with QLIF's threshold and
    leak, but the hard clamp is replaced by a smooth logistic saturation
    ``mem' = sigmoid(gain * (lambda*mem + theta - 1/2))``. Its derivative ``gain * mem'(1 - mem')`` vanishes
    towards both bounds -- the exact saturation property the paper conjectures underlies QLIF's robustness --
    yet the map is monotone and non-periodic, unlike ``sin^2``. Building the spiking VAE from this neuron and
    comparing it against the QSVAE isolates whether the robustness is specific to the ``sin^2`` dynamics or is
    generic to any smooth saturating nonlinearity. Spikes use the same fast-sigmoid surrogate as the clamp;
    the smooth membrane is differentiable everywhere, so no recurrent gradient clamp is needed.
    """

    def __init__(self, threshold: float = QLIF_THRESHOLD, t1: float = QLIF_T1,
                 tau: float = QLIF_TAU, graded: bool = False, gain: float = SMOOTHSAT_GAIN) -> None:
        super().__init__()
        self.threshold = threshold
        self.lam = math.exp(-tau / t1)
        self.graded = graded
        self.gain = gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        mem = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(n_steps):
            mem = torch.where(mem >= self.threshold, torch.zeros_like(mem), mem)   # hard reset after a spike
            u = self.lam * mem + x[..., t]                                         # leaky integration
            mem = torch.sigmoid(self.gain * (u - 0.5))                             # smooth bounded saturation
            out = mem if self.graded else ClampSpikeAct.apply(mem, self.threshold)
            outputs.append(out)
        return torch.stack(outputs, dim=-1)


class PeriodicSurrogate(torch.autograd.Function):
    """Periodic classical neuron: QLIF's ``sin^2`` rotation with the leak applied OUTSIDE the rotation.

    Membrane update (excited-state population in ``[0, 1]``):
        phi[t]   = 2 * arcsin( sqrt(mem[t]) )                  # LEAK-FREE memory angle
        mem[t+1] = lambda * sin^2( (theta[t] + phi[t]) / 2 )   # rotate, THEN damp externally by lambda

    Contrast with QLIF (:class:`~qsvae.alpha.AlphaSurrogate`), whose rotation angle CARRIES the leak
    (``mu = 2 arcsin(sqrt(lambda*mem))``, ``mem' = sin^2((theta+mu)/2)``). Both maps are periodic — the
    ``sin^2`` fold-back sends a strong drive back past ``pi`` — but this control moves the leak OUT of the
    angle and applies it as an external multiplicative damping, isolating the rotation-embedded-leak
    ingredient from periodicity per se. Uses the SAME fast-sigmoid spike surrogate and the SAME optional
    recurrent-gradient clamp as QLIF (the leak-free ``d phi / d mem`` diverges as ``mem -> 0`` exactly like
    QLIF's ``d mu / d mem``).
    """

    EPS = 1e-7  # numerical floor for the recurrent square-root term

    @staticmethod
    def forward(ctx, theta, mem, threshold, lam, graded, grad_clamp=None):
        # Reset the membrane after a spike from the previous step
        mem = torch.where(mem >= threshold, torch.zeros_like(mem), mem)

        # leak-free memory angle: phi = 2 arcsin( sqrt(mem) )   (NO lambda inside, unlike QLIF's mu)
        phi = 2.0 * torch.arcsin(torch.sqrt(mem.clamp(0.0, 1.0)))

        # rotate by the drive, THEN damp externally: alpha[t+1] = lambda * sin^2( (theta + phi) / 2 )
        mem_new = lam * torch.sin((theta + phi) / 2.0).pow(2)

        if graded:
            out = mem_new                                   # rate-coded output
        else:
            out = (mem_new >= threshold).to(mem_new.dtype)  # binary spike (same threshold as QLIF)

        ctx.save_for_backward(theta, mem, phi, mem_new)
        ctx.lam = lam
        ctx.threshold = threshold
        ctx.graded = graded
        ctx.grad_clamp = grad_clamp
        return out, mem_new

    @staticmethod
    def backward(ctx, grad_out, grad_mem_out):
        theta, mem, phi, mem_new = ctx.saved_tensors
        lam = ctx.lam
        threshold = ctx.threshold
        eps = PeriodicSurrogate.EPS

        # combine the gradient arriving from the output and the recurrent membrane path (as in QLIF)
        if ctx.graded:
            grad_alpha = grad_mem_out + grad_out            # output is the membrane itself
        else:
            # fast-sigmoid surrogate of the spike step, centred on threshold (same as QLIF)
            sg = 1.0 / (1.0 + (math.pi * (mem_new - threshold)).pow(2))
            grad_alpha = grad_mem_out + grad_out * sg

        # local derivative  d mem_new / d(theta) = 0.5 * lambda * sin(theta + phi)
        # (the leak lambda is now an EXTERNAL factor, not folded into the angle)
        d_memnew_d_angle = 0.5 * lam * torch.sin(theta + phi)

        # gradient w.r.t. theta (the trainable weighted input)
        grad_theta = grad_alpha * d_memnew_d_angle

        # recurrent gradient w.r.t. previous membrane (BPTT memory path):
        #   d phi / d mem = 1 / sqrt( mem (1 - mem) )     (leak-free angle; diverges as mem -> 0)
        denom = (mem * (1.0 - mem)).clamp_min(eps)
        d_phi_d_mem = torch.sqrt(1.0 / denom)
        # Optional BPTT stabilisation, identical to QLIF: clamp the divergent recurrent term so the
        # per-step temporal amplification stays bounded. grad_clamp=None reproduces the raw gradient.
        if ctx.grad_clamp is not None:
            d_phi_d_mem = d_phi_d_mem.clamp(max=ctx.grad_clamp)
        grad_mem = grad_alpha * d_memnew_d_angle * d_phi_d_mem

        # theta, mem, threshold, lam, graded, grad_clamp
        return grad_theta, grad_mem, None, None, None, None


class PeriodicLIFSpike(nn.Module):
    """Periodic classical ablation control for :class:`QLIFSpike` (the E9 experiment; the decisive
    positive control for the surviving-mechanism hypothesis).

    Keeps QLIF's ``sin^2`` memory rotation and membrane recurrence, but moves the T1 leak OUT of the
    rotation angle: the memory angle is reconstructed LEAK-FREE (``phi = 2 arcsin(sqrt(mem))``), rotated by
    the drive, and the leak is then applied as an EXTERNAL multiplicative damping
    ``mem' = lambda * sin^2((theta + phi)/2)`` — versus QLIF's ``mem' = sin^2((theta + mu)/2)`` with
    ``mu = 2 arcsin(sqrt(lambda*mem))`` folding the leak INTO the angle. This preserves the periodic
    fold-back of ``sin^2`` while removing the rotation-embedded leak, so building the spiking VAE from this
    neuron and comparing it against the QSVAE isolates whether the QSVAE's noise robustness comes from
    periodicity ALONE or specifically from placing the leak inside the rotation. Same threshold, leak,
    tdBN drive, fast-sigmoid spike surrogate and recurrent gradient clamp as QLIF.
    """

    def __init__(
        self,
        threshold: float = QLIF_THRESHOLD,
        t1: float = QLIF_T1,
        tau: float = QLIF_TAU,
        graded: bool = False,
        grad_clamp: float | None = QLIF_GRAD_CLAMP,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.lam = math.exp(-tau / t1)
        self.graded = graded
        self.grad_clamp = grad_clamp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        mem = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(n_steps):
            out, mem = PeriodicSurrogate.apply(
                x[..., t], mem, self.threshold, self.lam, self.graded, self.grad_clamp
            )
            outputs.append(out)
        return torch.stack(outputs, dim=-1)


class tdBatchNorm(nn.BatchNorm1d):
    """Threshold-dependent batch norm (Zheng et al. 2021).

    Normalises over every axis except channels (i.e. batch + sample + SNN time)
    and scales by ``alpha * V_th``. Works on any ``(N, C, ..., T)`` tensor, which
    covers both the ``(N, C, T)`` linear stacks and the ``(N, C, L, T)`` conv
    stacks without reshaping.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        alpha: float = 1.0,
        v_th: float = V_TH,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        self.alpha = alpha
        self.v_th = v_th  # threshold-scale; V_TH for LIF, larger for QLIF angles

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduce_dims = [0] + list(range(2, x.dim()))
        shape = [1, -1] + [1] * (x.dim() - 2)

        exponential_average_factor = 0.0
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        if self.training:
            mean = x.mean(reduce_dims)
            var = x.var(reduce_dims, unbiased=False)
            n = x.numel() / x.size(1)
            with torch.no_grad():
                self.running_mean = (
                    exponential_average_factor * mean
                    + (1 - exponential_average_factor) * self.running_mean
                )
                self.running_var = (
                    exponential_average_factor * var * n / (n - 1)
                    + (1 - exponential_average_factor) * self.running_var
                )
        else:
            mean = self.running_mean
            var = self.running_var

        x = (
            self.alpha
            * self.v_th
            * (x - mean.view(shape))
            / torch.sqrt(var.view(shape) + self.eps)
        )
        if self.affine:
            x = x * self.weight.view(shape) + self.bias.view(shape)
        return x


class tdLinear(nn.Linear):
    """Linear layer applied independently at every SNN timestep. Input (N, C, T)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bn: tdBatchNorm | None = None,
        spike: LIFSpike | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.bn = bn
        self.spike = spike

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x.transpose(1, 2), self.weight, self.bias).transpose(1, 2)
        if self.bn is not None:
            y = self.bn(y)
        if self.spike is not None:
            y = self.spike(y)
        return y


class PSP(nn.Module):
    """First-order postsynaptic-potential filter along the SNN time axis."""

    def __init__(self, tau_s: float = TAU_SYN) -> None:
        super().__init__()
        self.tau_s = tau_s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        syn = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        syns = []
        for t in range(x.shape[-1]):
            syn = syn + (x[..., t] - syn) / self.tau_s
            syns.append(syn)
        return torch.stack(syns, dim=-1)


class MembraneOutputLayer(nn.Module):
    """Non-firing readout: exponentially weighted sum over SNN time (tau_out=0.8)."""

    def __init__(self, n_steps: int, tau_out: float = TAU_OUT) -> None:
        super().__init__()
        arr = torch.arange(n_steps - 1, -1, -1)
        self.register_buffer("coef", torch.pow(tau_out, arr))  # (T,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coef = self.coef.view([1] * (x.dim() - 1) + [-1])
        return torch.sum(x * coef, dim=-1)


@dataclass
class NeuronSpec:
    """Selects the spiking nonlinearity and its matching tdBN scale.

    ``lif`` reproduces the published FSVAE; ``qlif`` swaps in the quantum-inspired
    Alpha neuron (a one-for-one replacement of the spike module) with a tdBN scale
    suited to its rotation-angle input. The whole model uses a single spec.
    """

    kind: str = "lif"
    threshold: float = QLIF_THRESHOLD
    t1: float = QLIF_T1
    tau: float = QLIF_TAU
    bn_scale: float = V_TH
    graded: bool = False
    grad_clamp: float = QLIF_GRAD_CLAMP
    gain: float = SMOOTHSAT_GAIN

    def spike(self) -> nn.Module:
        if self.kind == "lif":
            return LIFSpike()
        if self.kind == "qlif":
            return QLIFSpike(self.threshold, self.t1, self.tau, self.graded, self.grad_clamp)
        if self.kind == "clamped":
            return ClampedLIFSpike(self.threshold, self.t1, self.tau, self.graded)
        if self.kind == "smoothsat":
            return SmoothSatLIFSpike(self.threshold, self.t1, self.tau, self.graded, self.gain)
        if self.kind == "periodic":
            return PeriodicLIFSpike(self.threshold, self.t1, self.tau, self.graded, self.grad_clamp)
        raise ValueError(f"unknown neuron '{self.kind}'")

    def bn(self, num_features: int, alpha: float = 1.0) -> tdBatchNorm:
        return tdBatchNorm(num_features, alpha=alpha, v_th=self.bn_scale)

    @classmethod
    def from_model_config(cls, cfg) -> "NeuronSpec":
        if getattr(cfg, "neuron", "lif") == "qlif":
            return cls(
                kind="qlif",
                threshold=cfg.qlif_threshold,
                t1=cfg.qlif_t1,
                tau=cfg.qlif_tau,
                bn_scale=cfg.qlif_bn_scale,
                graded=cfg.qlif_graded,
                grad_clamp=cfg.qlif_grad_clamp,
            )
        if getattr(cfg, "neuron", "lif") == "clamped":
            # bounded-classical ablation: QLIF's bounded-neuron hyperparameters, classical clamped update
            return cls(
                kind="clamped",
                threshold=cfg.qlif_threshold,
                t1=cfg.qlif_t1,
                tau=cfg.qlif_tau,
                bn_scale=cfg.qlif_bn_scale,
                graded=cfg.qlif_graded,
            )
        if getattr(cfg, "neuron", "lif") == "smoothsat":
            # smooth-saturating classical control: bounded [0,1] logistic membrane, non-periodic (isolates
            # sin^2 from generic saturation)
            return cls(
                kind="smoothsat",
                threshold=cfg.qlif_threshold,
                t1=cfg.qlif_t1,
                tau=cfg.qlif_tau,
                bn_scale=cfg.qlif_bn_scale,
                graded=cfg.qlif_graded,
                gain=getattr(cfg, "smoothsat_gain", SMOOTHSAT_GAIN),
            )
        if getattr(cfg, "neuron", "lif") == "periodic":
            # periodic classical control: sin^2 rotation kept, but the leak is applied OUTSIDE the
            # rotation (isolates the rotation-embedded leak from periodicity). Same hyperparameters and
            # recurrent-gradient clamp as QLIF.
            return cls(
                kind="periodic",
                threshold=cfg.qlif_threshold,
                t1=cfg.qlif_t1,
                tau=cfg.qlif_tau,
                bn_scale=cfg.qlif_bn_scale,
                graded=cfg.qlif_graded,
                grad_clamp=cfg.qlif_grad_clamp,
            )
        return cls(kind="lif", bn_scale=V_TH)
