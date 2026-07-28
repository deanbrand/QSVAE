# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.841 ± 0.009 | 0.837 ± 0.003 | 3.1 | 3.0 |
| Spiking-VAE recon | 0.834 ± 0.010 | 0.837 ± 0.003 | 2.9 | 3.0 |
| Spiking-VAE recon+MMD | 0.861 ± 0.005 | 0.817 ± 0.003 | 3.7 | 2.6 |
| Spiking-VAE MMD | 0.799 ± 0.011 | 0.513 ± 0.050 | 2.8 | 1.3 |
| IsolationForest | 0.845 ± 0.000 | 0.845 ± 0.000 | 3.2 | 3.2 |
| Mahalanobis (bkg) | 0.864 ± 0.000 | 0.864 ± 0.000 | 4.0 | 4.0 |
| Latent L2 (simple) | 0.721 ± 0.000 | 0.721 ± 0.000 | 1.7 | 1.7 |
| Latent energy (simple) | 0.721 ± 0.000 | 0.721 ± 0.000 | 1.7 | 1.7 |
| Max|z| (simple) | 0.868 ± 0.000 | 0.868 ± 0.000 | 4.1 | 4.1 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.990 ± 0.002 | 0.995 ± 0.000 | 247.2 | 219.7 |
| Spiking-VAE recon | 0.989 ± 0.003 | 0.995 ± 0.000 | 228.4 | 219.7 |
| Spiking-VAE recon+MMD | 0.992 ± 0.001 | 0.986 ± 0.003 | 328.1 | 106.6 |
| Spiking-VAE MMD | 0.904 ± 0.020 | 0.523 ± 0.092 | 7.0 | 1.3 |
| IsolationForest | 0.995 ± 0.000 | 0.995 ± 0.000 | 250.0 | 250.0 |
| Mahalanobis (bkg) | 0.996 ± 0.000 | 0.996 ± 0.000 | 277.8 | 277.8 |
| Latent L2 (simple) | 0.934 ± 0.000 | 0.934 ± 0.000 | 9.9 | 9.9 |
| Latent energy (simple) | 0.934 ± 0.000 | 0.934 ± 0.000 | 9.9 | 9.9 |
| Max|z| (simple) | 0.985 ± 0.000 | 0.985 ± 0.000 | 64.9 | 64.9 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.603 ± 0.013 | 0.558 ± 0.006 | 1.5 | 1.3 |
| Spiking-VAE recon | 0.593 ± 0.012 | 0.557 ± 0.006 | 1.4 | 1.3 |
| Spiking-VAE recon+MMD | 0.639 ± 0.012 | 0.550 ± 0.004 | 1.6 | 1.3 |
| Spiking-VAE MMD | 0.626 ± 0.012 | 0.502 ± 0.007 | 1.5 | 1.2 |
| IsolationForest | 0.574 ± 0.000 | 0.574 ± 0.000 | 1.3 | 1.3 |
| Mahalanobis (bkg) | 0.625 ± 0.000 | 0.625 ± 0.000 | 1.5 | 1.5 |
| Latent L2 (simple) | 0.442 ± 0.000 | 0.442 ± 0.000 | 1.2 | 1.2 |
| Latent energy (simple) | 0.442 ± 0.000 | 0.442 ± 0.000 | 1.2 | 1.2 |
| Max|z| (simple) | 0.668 ± 0.000 | 0.668 ± 0.000 | 1.7 | 1.7 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.930 ± 0.015 | 0.958 ± 0.002 | 11.8 | 19.5 |
| Spiking-VAE recon | 0.921 ± 0.018 | 0.958 ± 0.002 | 10.2 | 19.6 |
| Spiking-VAE recon+MMD | 0.952 ± 0.004 | 0.915 ± 0.009 | 17.3 | 8.9 |
| Spiking-VAE MMD | 0.868 ± 0.024 | 0.514 ± 0.054 | 5.0 | 1.3 |
| IsolationForest | 0.966 ± 0.000 | 0.966 ± 0.000 | 22.3 | 22.3 |
| Mahalanobis (bkg) | 0.972 ± 0.000 | 0.972 ± 0.000 | 28.4 | 28.4 |
| Latent L2 (simple) | 0.789 ± 0.000 | 0.789 ± 0.000 | 2.6 | 2.6 |
| Latent energy (simple) | 0.789 ± 0.000 | 0.789 ± 0.000 | 2.6 | 2.6 |
| Max|z| (simple) | 0.952 ± 0.000 | 0.952 ± 0.000 | 15.3 | 15.3 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | FSVAE STD | QSVAE STD | steadier |
|---|---|---|---|---|---|
| Overall | 0.841 | 0.837 | 0.0094 | 0.0026 | QSVAE |
| NarrowG | 0.990 | 0.995 | 0.0023 | 0.0003 | QSVAE |
| BroadG | 0.603 | 0.558 | 0.0127 | 0.0064 | QSVAE |
| AtoHZ | 0.930 | 0.958 | 0.0148 | 0.0022 | QSVAE |
