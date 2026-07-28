# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.824 ± 0.005 | 0.821 ± 0.002 | 2.7 | 2.6 |
| Spiking-VAE recon | 0.819 ± 0.006 | 0.821 ± 0.002 | 2.6 | 2.6 |
| Spiking-VAE recon+MMD | 0.826 ± 0.007 | 0.809 ± 0.005 | 2.7 | 2.4 |
| Spiking-VAE MMD | 0.720 ± 0.021 | 0.645 ± 0.015 | 1.9 | 1.4 |
| IsolationForest | 0.829 ± 0.000 | 0.829 ± 0.000 | 2.9 | 2.9 |
| Mahalanobis (bkg) | 0.832 ± 0.000 | 0.832 ± 0.000 | 3.2 | 3.2 |
| Latent L2 (simple) | 0.516 ± 0.000 | 0.516 ± 0.000 | 1.3 | 1.3 |
| Latent energy (simple) | 0.516 ± 0.000 | 0.516 ± 0.000 | 1.3 | 1.3 |
| Max|z| (simple) | 0.468 ± 0.000 | 0.468 ± 0.000 | 1.2 | 1.2 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.988 ± 0.002 | 0.991 ± 0.000 | 151.3 | 123.8 |
| Spiking-VAE recon | 0.986 ± 0.003 | 0.991 ± 0.000 | 145.9 | 124.2 |
| Spiking-VAE recon+MMD | 0.987 ± 0.002 | 0.983 ± 0.001 | 165.6 | 101.7 |
| Spiking-VAE MMD | 0.825 ± 0.048 | 0.761 ± 0.027 | 3.6 | 1.8 |
| IsolationForest | 0.989 ± 0.000 | 0.989 ± 0.000 | 92.6 | 92.6 |
| Mahalanobis (bkg) | 0.985 ± 0.000 | 0.985 ± 0.000 | 55.8 | 55.8 |
| Latent L2 (simple) | 0.712 ± 0.000 | 0.712 ± 0.000 | 1.9 | 1.9 |
| Latent energy (simple) | 0.712 ± 0.000 | 0.712 ± 0.000 | 1.9 | 1.9 |
| Max|z| (simple) | 0.597 ± 0.000 | 0.597 ± 0.000 | 1.6 | 1.6 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.568 ± 0.012 | 0.535 ± 0.005 | 1.4 | 1.3 |
| Spiking-VAE recon | 0.562 ± 0.011 | 0.535 ± 0.005 | 1.3 | 1.3 |
| Spiking-VAE recon+MMD | 0.572 ± 0.014 | 0.535 ± 0.005 | 1.4 | 1.3 |
| Spiking-VAE MMD | 0.550 ± 0.014 | 0.510 ± 0.003 | 1.3 | 1.3 |
| IsolationForest | 0.562 ± 0.000 | 0.562 ± 0.000 | 1.3 | 1.3 |
| Mahalanobis (bkg) | 0.581 ± 0.000 | 0.581 ± 0.000 | 1.4 | 1.4 |
| Latent L2 (simple) | 0.355 ± 0.000 | 0.355 ± 0.000 | 1.1 | 1.1 |
| Latent energy (simple) | 0.355 ± 0.000 | 0.355 ± 0.000 | 1.1 | 1.1 |
| Max|z| (simple) | 0.353 ± 0.000 | 0.353 ± 0.000 | 1.1 | 1.1 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.918 ± 0.010 | 0.938 ± 0.002 | 9.3 | 13.4 |
| Spiking-VAE recon | 0.909 ± 0.013 | 0.938 ± 0.002 | 8.3 | 13.4 |
| Spiking-VAE recon+MMD | 0.919 ± 0.008 | 0.908 ± 0.008 | 9.3 | 7.9 |
| Spiking-VAE MMD | 0.785 ± 0.020 | 0.665 ± 0.021 | 2.5 | 1.5 |
| IsolationForest | 0.936 ± 0.000 | 0.936 ± 0.000 | 11.4 | 11.4 |
| Mahalanobis (bkg) | 0.930 ± 0.000 | 0.930 ± 0.000 | 10.2 | 10.2 |
| Latent L2 (simple) | 0.481 ± 0.000 | 0.481 ± 0.000 | 1.3 | 1.3 |
| Latent energy (simple) | 0.481 ± 0.000 | 0.481 ± 0.000 | 1.3 | 1.3 |
| Max|z| (simple) | 0.455 ± 0.000 | 0.455 ± 0.000 | 1.3 | 1.3 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | FSVAE STD | QSVAE STD | steadier |
|---|---|---|---|---|---|
| Overall | 0.824 | 0.821 | 0.0054 | 0.0023 | QSVAE |
| NarrowG | 0.988 | 0.991 | 0.0019 | 0.0002 | QSVAE |
| BroadG | 0.568 | 0.535 | 0.0120 | 0.0049 | QSVAE |
| AtoHZ | 0.918 | 0.938 | 0.0103 | 0.0019 | QSVAE |
