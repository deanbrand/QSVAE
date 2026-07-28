# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.877 ± 0.005 | 0.827 ± 0.001 | 4.4 | 2.8 |
| Spiking-VAE recon | 0.874 ± 0.006 | 0.827 ± 0.001 | 4.3 | 2.8 |
| Spiking-VAE recon+MMD | 0.872 ± 0.005 | 0.820 ± 0.003 | 4.2 | 2.6 |
| Spiking-VAE MMD | 0.755 ± 0.056 | 0.589 ± 0.050 | 2.2 | 1.3 |
| IsolationForest | 0.847 ± 0.000 | 0.847 ± 0.000 | 3.2 | 3.2 |
| Mahalanobis (bkg) | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.0 | 5.0 |
| Latent L2 (simple) | 0.791 ± 0.000 | 0.791 ± 0.000 | 2.2 | 2.2 |
| Latent energy (simple) | 0.791 ± 0.000 | 0.791 ± 0.000 | 2.2 | 2.2 |
| Max|z| (simple) | 0.719 ± 0.000 | 0.719 ± 0.000 | 1.9 | 1.9 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.997 ± 0.001 | 0.991 ± 0.000 | 620.3 | 99.3 |
| Spiking-VAE recon | 0.997 ± 0.001 | 0.991 ± 0.000 | 609.1 | 100.9 |
| Spiking-VAE recon+MMD | 0.996 ± 0.002 | 0.985 ± 0.002 | 554.1 | 68.4 |
| Spiking-VAE MMD | 0.855 ± 0.111 | 0.656 ± 0.092 | 6.2 | 1.5 |
| IsolationForest | 0.996 ± 0.000 | 0.996 ± 0.000 | 428.6 | 428.6 |
| Mahalanobis (bkg) | 0.996 ± 0.000 | 0.996 ± 0.000 | 214.3 | 214.3 |
| Latent L2 (simple) | 0.973 ± 0.000 | 0.973 ± 0.000 | 32.3 | 32.3 |
| Latent energy (simple) | 0.973 ± 0.000 | 0.973 ± 0.000 | 32.3 | 32.3 |
| Max|z| (simple) | 0.683 ± 0.000 | 0.683 ± 0.000 | 1.5 | 1.5 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.657 ± 0.009 | 0.544 ± 0.003 | 1.7 | 1.3 |
| Spiking-VAE recon | 0.651 ± 0.010 | 0.544 ± 0.003 | 1.6 | 1.3 |
| Spiking-VAE recon+MMD | 0.649 ± 0.010 | 0.543 ± 0.003 | 1.6 | 1.3 |
| Spiking-VAE MMD | 0.597 ± 0.018 | 0.508 ± 0.004 | 1.5 | 1.3 |
| IsolationForest | 0.576 ± 0.000 | 0.576 ± 0.000 | 1.4 | 1.4 |
| Mahalanobis (bkg) | 0.663 ± 0.000 | 0.663 ± 0.000 | 1.7 | 1.7 |
| Latent L2 (simple) | 0.521 ± 0.000 | 0.521 ± 0.000 | 1.2 | 1.2 |
| Latent energy (simple) | 0.521 ± 0.000 | 0.521 ± 0.000 | 1.2 | 1.2 |
| Max|z| (simple) | 0.667 ± 0.000 | 0.667 ± 0.000 | 1.8 | 1.8 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.977 ± 0.006 | 0.945 ± 0.001 | 46.2 | 13.0 |
| Spiking-VAE recon | 0.975 ± 0.007 | 0.945 ± 0.001 | 43.9 | 13.0 |
| Spiking-VAE recon+MMD | 0.972 ± 0.007 | 0.931 ± 0.006 | 41.0 | 11.5 |
| Spiking-VAE MMD | 0.814 ± 0.055 | 0.601 ± 0.055 | 3.3 | 1.4 |
| IsolationForest | 0.968 ± 0.000 | 0.968 ± 0.000 | 22.7 | 22.7 |
| Mahalanobis (bkg) | 0.978 ± 0.000 | 0.978 ± 0.000 | 40.7 | 40.7 |
| Latent L2 (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 |
| Latent energy (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 |
| Max|z| (simple) | 0.808 ± 0.000 | 0.808 ± 0.000 | 2.8 | 2.8 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | FSVAE STD | QSVAE STD | steadier |
|---|---|---|---|---|---|
| Overall | 0.877 | 0.827 | 0.0048 | 0.0012 | QSVAE |
| NarrowG | 0.997 | 0.991 | 0.0012 | 0.0002 | QSVAE |
| BroadG | 0.657 | 0.544 | 0.0091 | 0.0025 | QSVAE |
| AtoHZ | 0.977 | 0.945 | 0.0064 | 0.0010 | QSVAE |
