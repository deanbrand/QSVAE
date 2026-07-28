"""Autograd surrogate for the quantum-inspired Alpha membrane update."""

import math
import torch


class AlphaSurrogate(torch.autograd.Function):
    EPS = 1e-7  # numerical floor for the recurrent square-root term

    @staticmethod
    def forward(ctx, theta, mem, threshold, lam, graded, grad_clamp=None):
        # Reset the membrane after a spike from the previous step
        mem = torch.where(mem >= threshold, torch.zeros_like(mem), mem)

        # decayed-memory rotation angle: mu = 2 arcsin( sqrt(lambda * mem) )
        decayed = (lam * mem).clamp(0.0, 1.0)
        mu = 2.0 * torch.arcsin(torch.sqrt(decayed))

        # single-rotation update: alpha[t+1] = sin^2( (theta + mu) / 2 )
        mem_new = torch.sin((theta + mu) / 2.0).pow(2)

        if graded:
            out = mem_new                                   # rate-coded output
        else:
            out = (mem_new >= threshold).to(mem_new.dtype)  # binary spike

        ctx.save_for_backward(theta, mem, mu, mem_new)
        ctx.lam = lam
        ctx.threshold = threshold
        ctx.graded = graded
        ctx.grad_clamp = grad_clamp
        return out, mem_new

    @staticmethod
    def backward(ctx, grad_out, grad_mem_out):
        theta, mem, mu, mem_new = ctx.saved_tensors
        lam = ctx.lam
        threshold = ctx.threshold
        eps = AlphaSurrogate.EPS

        # combine the gradient arriving from the output and the recurrent membrane path
        if ctx.graded:
            grad_alpha = grad_mem_out + grad_out            # output is the membrane itself
        else:
            # fast-sigmoid surrogate of the spike step, centred on threshold
            sg = 1.0 / (1.0 + (math.pi * (mem_new - threshold)).pow(2))
            grad_alpha = grad_mem_out + grad_out * sg

        # local derivative  d alpha[t+1] / d(theta) = 0.5 sin(theta + mu)
        d_alpha_d_angle = 0.5 * torch.sin(theta + mu)

        # gradient w.r.t. theta (the trainable weighted input)
        grad_theta = grad_alpha * d_alpha_d_angle

        # recurrent gradient w.r.t. previous membrane (BPTT memory path):
        #   d mu / d mem = sqrt( lambda / ( mem (1 - lambda mem) ) )
        denom = (mem * (1.0 - lam * mem)).clamp_min(eps)
        d_mu_d_mem = torch.sqrt(lam / denom)
        # Optional BPTT stabilisation: this term diverges as mem -> 0 (~1/sqrt(mem)),
        # which makes the recurrent gradient explode through a deep/unrolled network.
        # Clamping it bounds the per-step temporal amplification (<=1 keeps it
        # contractive, like a leaky-integrator) without touching the forward
        # dynamics. grad_clamp=None reproduces the original (unbounded) gradient.
        if ctx.grad_clamp is not None:
            d_mu_d_mem = d_mu_d_mem.clamp(max=ctx.grad_clamp)
        grad_mem = grad_alpha * d_alpha_d_angle * d_mu_d_mem

        # theta, mem, threshold, lam, graded, grad_clamp
        return grad_theta, grad_mem, None, None, None, None
