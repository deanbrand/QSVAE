# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | Clamped AUROC | ClampedM AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 | Clamped 1/eps_b@0.8 | ClampedM 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.865 ± 0.002 | 0.840 ± 0.002 | 0.871 ± 0.003 | 0.870 ± 0.002 | 3.8 | 3.1 | 4.1 | 4.1 |
| Spiking-VAE recon | 0.862 ± 0.002 | 0.840 ± 0.002 | 0.866 ± 0.004 | 0.868 ± 0.003 | 3.7 | 3.1 | 4.0 | 4.0 |
| Spiking-VAE recon+MMD | 0.860 ± 0.005 | 0.834 ± 0.003 | 0.878 ± 0.002 | 0.865 ± 0.008 | 3.6 | 3.0 | 4.4 | 4.1 |
| Spiking-VAE MMD | 0.737 ± 0.048 | 0.604 ± 0.038 | 0.777 ± 0.021 | 0.837 ± 0.024 | 2.1 | 1.4 | 2.7 | 3.4 |
| IsolationForest | 0.849 ± 0.000 | 0.849 ± 0.000 | 0.849 ± 0.000 | 0.849 ± 0.000 | 3.4 | 3.4 | 3.4 | 3.4 |
| Mahalanobis (bkg) | 0.869 ± 0.000 | 0.869 ± 0.000 | 0.869 ± 0.000 | 0.869 ± 0.000 | 4.2 | 4.2 | 4.2 | 4.2 |
| Latent L2 (simple) | 0.721 ± 0.000 | 0.721 ± 0.000 | 0.721 ± 0.000 | 0.721 ± 0.000 | 1.7 | 1.7 | 1.7 | 1.7 |
| Latent energy (simple) | 0.721 ± 0.000 | 0.721 ± 0.000 | 0.721 ± 0.000 | 0.721 ± 0.000 | 1.7 | 1.7 | 1.7 | 1.7 |
| Max|z| (simple) | 0.866 ± 0.000 | 0.866 ± 0.000 | 0.866 ± 0.000 | 0.866 ± 0.000 | 4.0 | 4.0 | 4.0 | 4.0 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | Clamped AUROC | ClampedM AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 | Clamped 1/eps_b@0.8 | ClampedM 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.997 ± 0.000 | 0.995 ± 0.000 | 0.998 ± 0.000 | 0.997 ± 0.000 | 970.1 | 215.8 | 560.8 | 725.7 |
| Spiking-VAE recon | 0.997 ± 0.001 | 0.995 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.000 | 930.0 | 224.4 | 555.1 | 713.8 |
| Spiking-VAE recon+MMD | 0.997 ± 0.001 | 0.990 ± 0.001 | 0.997 ± 0.000 | 0.997 ± 0.000 | 978.2 | 99.5 | 579.6 | 604.1 |
| Spiking-VAE MMD | 0.824 ± 0.071 | 0.679 ± 0.067 | 0.842 ± 0.030 | 0.984 ± 0.009 | 6.2 | 1.6 | 3.9 | 73.2 |
| IsolationForest | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 258.6 | 258.6 | 258.6 | 258.6 |
| Mahalanobis (bkg) | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 245.9 | 245.9 | 245.9 | 245.9 |
| Latent L2 (simple) | 0.932 ± 0.000 | 0.932 ± 0.000 | 0.932 ± 0.000 | 0.932 ± 0.000 | 9.6 | 9.6 | 9.6 | 9.6 |
| Latent energy (simple) | 0.932 ± 0.000 | 0.932 ± 0.000 | 0.932 ± 0.000 | 0.932 ± 0.000 | 9.6 | 9.6 | 9.6 | 9.6 |
| Max|z| (simple) | 0.984 ± 0.000 | 0.984 ± 0.000 | 0.984 ± 0.000 | 0.984 ± 0.000 | 63.0 | 63.0 | 63.0 | 63.0 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | Clamped AUROC | ClampedM AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 | Clamped 1/eps_b@0.8 | ClampedM 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.623 ± 0.003 | 0.560 ± 0.004 | 0.637 ± 0.007 | 0.635 ± 0.006 | 1.5 | 1.3 | 1.6 | 1.6 |
| Spiking-VAE recon | 0.618 ± 0.005 | 0.560 ± 0.004 | 0.625 ± 0.009 | 0.634 ± 0.004 | 1.5 | 1.3 | 1.5 | 1.6 |
| Spiking-VAE recon+MMD | 0.612 ± 0.012 | 0.558 ± 0.004 | 0.660 ± 0.004 | 0.621 ± 0.020 | 1.5 | 1.3 | 1.7 | 1.5 |
| Spiking-VAE MMD | 0.570 ± 0.022 | 0.512 ± 0.007 | 0.647 ± 0.008 | 0.589 ± 0.034 | 1.4 | 1.3 | 1.7 | 1.4 |
| IsolationForest | 0.580 ± 0.000 | 0.580 ± 0.000 | 0.580 ± 0.000 | 0.580 ± 0.000 | 1.4 | 1.4 | 1.4 | 1.4 |
| Mahalanobis (bkg) | 0.635 ± 0.000 | 0.635 ± 0.000 | 0.635 ± 0.000 | 0.635 ± 0.000 | 1.6 | 1.6 | 1.6 | 1.6 |
| Latent L2 (simple) | 0.440 ± 0.000 | 0.440 ± 0.000 | 0.440 ± 0.000 | 0.440 ± 0.000 | 1.2 | 1.2 | 1.2 | 1.2 |
| Latent energy (simple) | 0.440 ± 0.000 | 0.440 ± 0.000 | 0.440 ± 0.000 | 0.440 ± 0.000 | 1.2 | 1.2 | 1.2 | 1.2 |
| Max|z| (simple) | 0.662 ± 0.000 | 0.662 ± 0.000 | 0.662 ± 0.000 | 0.662 ± 0.000 | 1.7 | 1.7 | 1.7 | 1.7 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | Clamped AUROC | ClampedM AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 | Clamped 1/eps_b@0.8 | ClampedM 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.974 ± 0.003 | 0.964 ± 0.002 | 0.978 ± 0.002 | 0.977 ± 0.003 | 49.7 | 24.0 | 49.1 | 46.2 |
| Spiking-VAE recon | 0.971 ± 0.003 | 0.964 ± 0.002 | 0.977 ± 0.002 | 0.974 ± 0.004 | 46.2 | 24.0 | 48.1 | 42.6 |
| Spiking-VAE recon+MMD | 0.971 ± 0.004 | 0.953 ± 0.004 | 0.977 ± 0.002 | 0.976 ± 0.004 | 45.6 | 19.8 | 47.7 | 44.9 |
| Spiking-VAE MMD | 0.817 ± 0.055 | 0.622 ± 0.046 | 0.843 ± 0.028 | 0.939 ± 0.031 | 3.6 | 1.4 | 3.8 | 15.1 |
| IsolationForest | 0.970 ± 0.000 | 0.970 ± 0.000 | 0.970 ± 0.000 | 0.970 ± 0.000 | 26.8 | 26.8 | 26.8 | 26.8 |
| Mahalanobis (bkg) | 0.976 ± 0.000 | 0.976 ± 0.000 | 0.976 ± 0.000 | 0.976 ± 0.000 | 35.2 | 35.2 | 35.2 | 35.2 |
| Latent L2 (simple) | 0.793 ± 0.000 | 0.793 ± 0.000 | 0.793 ± 0.000 | 0.793 ± 0.000 | 2.6 | 2.6 | 2.6 | 2.6 |
| Latent energy (simple) | 0.793 ± 0.000 | 0.793 ± 0.000 | 0.793 ± 0.000 | 0.793 ± 0.000 | 2.6 | 2.6 | 2.6 | 2.6 |
| Max|z| (simple) | 0.951 ± 0.000 | 0.951 ± 0.000 | 0.951 ± 0.000 | 0.951 ± 0.000 | 15.1 | 15.1 | 15.1 | 15.1 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | Clamped mean | ClampedM mean | FSVAE STD | QSVAE STD | Clamped STD | ClampedM STD | steadier |
|---|---|---|---|---|---|---|---|---|---|
| Overall | 0.865 | 0.840 | 0.871 | 0.870 | 0.0017 | 0.0020 | 0.0031 | 0.0023 | FSVAE |
| NarrowG | 0.997 | 0.995 | 0.998 | 0.997 | 0.0005 | 0.0003 | 0.0002 | 0.0004 | Clamped |
| BroadG | 0.623 | 0.560 | 0.637 | 0.635 | 0.0032 | 0.0044 | 0.0071 | 0.0055 | FSVAE |
| AtoHZ | 0.974 | 0.964 | 0.978 | 0.977 | 0.0026 | 0.0017 | 0.0019 | 0.0028 | QSVAE |
