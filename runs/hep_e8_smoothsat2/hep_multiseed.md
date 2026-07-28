# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | QSVAE AUROC | SmoothSat g4 AUROC | SmoothSat g2 AUROC | SmoothSat g4 matched AUROC | Clamped AUROC | QSVAE 1/eps_b@0.8 | SmoothSat g4 1/eps_b@0.8 | SmoothSat g2 1/eps_b@0.8 | SmoothSat g4 matched 1/eps_b@0.8 | Clamped 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.826 ± 0.001 | 0.876 ± 0.003 | 0.872 ± 0.003 | 0.883 ± 0.002 | 0.875 ± 0.006 | 2.8 | 4.4 | 4.2 | 4.7 | 4.4 |
| Spiking-VAE recon | 0.826 ± 0.001 | 0.873 ± 0.003 | 0.872 ± 0.004 | 0.875 ± 0.001 | 0.872 ± 0.006 | 2.8 | 4.3 | 4.2 | 4.4 | 4.2 |
| Spiking-VAE recon+MMD | 0.819 ± 0.003 | 0.881 ± 0.002 | 0.861 ± 0.003 | 0.889 ± 0.003 | 0.881 ± 0.006 | 2.6 | 4.7 | 3.7 | 5.0 | 4.5 |
| Spiking-VAE MMD | 0.596 ± 0.063 | 0.813 ± 0.015 | 0.761 ± 0.031 | 0.842 ± 0.016 | 0.773 ± 0.026 | 1.3 | 3.5 | 2.4 | 3.4 | 2.7 |
| IsolationForest | 0.847 ± 0.000 | 0.847 ± 0.000 | 0.847 ± 0.000 | 0.847 ± 0.000 | 0.847 ± 0.000 | 3.2 | 3.2 | 3.2 | 3.2 | 3.2 |
| Mahalanobis (bkg) | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| Latent L2 (simple) | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 2.2 | 2.2 | 2.2 | 2.2 | 2.2 |
| Latent energy (simple) | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 0.791 ± 0.000 | 2.2 | 2.2 | 2.2 | 2.2 | 2.2 |
| Max|z| (simple) | 0.719 ± 0.000 | 0.719 ± 0.000 | 0.719 ± 0.000 | 0.719 ± 0.000 | 0.719 ± 0.000 | 1.9 | 1.9 | 1.9 | 1.9 | 1.9 |

## NarrowG

| Score | QSVAE AUROC | SmoothSat g4 AUROC | SmoothSat g2 AUROC | SmoothSat g4 matched AUROC | Clamped AUROC | QSVAE 1/eps_b@0.8 | SmoothSat g4 1/eps_b@0.8 | SmoothSat g2 1/eps_b@0.8 | SmoothSat g4 matched 1/eps_b@0.8 | Clamped 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.991 ± 0.000 | 0.998 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.000 | 0.998 ± 0.000 | 98.6 | 512.6 | 391.5 | 536.7 | 532.5 |
| Spiking-VAE recon | 0.991 ± 0.000 | 0.998 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.000 | 0.998 ± 0.000 | 99.4 | 510.2 | 388.7 | 465.2 | 536.7 |
| Spiking-VAE recon+MMD | 0.985 ± 0.003 | 0.997 ± 0.000 | 0.997 ± 0.001 | 0.997 ± 0.000 | 0.997 ± 0.001 | 67.0 | 483.5 | 348.3 | 726.3 | 472.5 |
| Spiking-VAE MMD | 0.672 ± 0.116 | 0.903 ± 0.033 | 0.877 ± 0.053 | 0.959 ± 0.015 | 0.847 ± 0.048 | 1.6 | 7.5 | 6.1 | 20.4 | 4.7 |
| IsolationForest | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 428.6 | 428.6 | 428.6 | 428.6 | 428.6 |
| Mahalanobis (bkg) | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 214.3 | 214.3 | 214.3 | 214.3 | 214.3 |
| Latent L2 (simple) | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 32.3 | 32.3 | 32.3 | 32.3 | 32.3 |
| Latent energy (simple) | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 0.973 ± 0.000 | 32.3 | 32.3 | 32.3 | 32.3 | 32.3 |
| Max|z| (simple) | 0.683 ± 0.000 | 0.683 ± 0.000 | 0.683 ± 0.000 | 0.683 ± 0.000 | 0.683 ± 0.000 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |

## BroadG

| Score | QSVAE AUROC | SmoothSat g4 AUROC | SmoothSat g2 AUROC | SmoothSat g4 matched AUROC | Clamped AUROC | QSVAE 1/eps_b@0.8 | SmoothSat g4 1/eps_b@0.8 | SmoothSat g2 1/eps_b@0.8 | SmoothSat g4 matched 1/eps_b@0.8 | Clamped 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.544 ± 0.001 | 0.649 ± 0.005 | 0.639 ± 0.009 | 0.673 ± 0.003 | 0.649 ± 0.013 | 1.3 | 1.6 | 1.6 | 1.8 | 1.6 |
| Spiking-VAE recon | 0.544 ± 0.001 | 0.641 ± 0.007 | 0.638 ± 0.009 | 0.654 ± 0.002 | 0.639 ± 0.014 | 1.3 | 1.6 | 1.6 | 1.7 | 1.6 |
| Spiking-VAE recon+MMD | 0.543 ± 0.001 | 0.667 ± 0.005 | 0.614 ± 0.007 | 0.691 ± 0.006 | 0.671 ± 0.013 | 1.3 | 1.7 | 1.5 | 1.8 | 1.8 |
| Spiking-VAE MMD | 0.509 ± 0.004 | 0.650 ± 0.007 | 0.562 ± 0.005 | 0.664 ± 0.012 | 0.652 ± 0.011 | 1.3 | 1.7 | 1.4 | 1.7 | 1.7 |
| IsolationForest | 0.576 ± 0.000 | 0.576 ± 0.000 | 0.576 ± 0.000 | 0.576 ± 0.000 | 0.576 ± 0.000 | 1.4 | 1.4 | 1.4 | 1.4 | 1.4 |
| Mahalanobis (bkg) | 0.663 ± 0.000 | 0.663 ± 0.000 | 0.663 ± 0.000 | 0.663 ± 0.000 | 0.663 ± 0.000 | 1.7 | 1.7 | 1.7 | 1.7 | 1.7 |
| Latent L2 (simple) | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 |
| Latent energy (simple) | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 0.521 ± 0.000 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 |
| Max|z| (simple) | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.667 ± 0.000 | 1.8 | 1.8 | 1.8 | 1.8 | 1.8 |

## AtoHZ

| Score | QSVAE AUROC | SmoothSat g4 AUROC | SmoothSat g2 AUROC | SmoothSat g4 matched AUROC | Clamped AUROC | QSVAE 1/eps_b@0.8 | SmoothSat g4 1/eps_b@0.8 | SmoothSat g2 1/eps_b@0.8 | SmoothSat g4 matched 1/eps_b@0.8 | Clamped 1/eps_b@0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Spiking-VAE ELBO | 0.945 ± 0.001 | 0.981 ± 0.002 | 0.980 ± 0.002 | 0.978 ± 0.002 | 0.980 ± 0.003 | 12.9 | 50.8 | 47.9 | 39.4 | 50.7 |
| Spiking-VAE recon | 0.945 ± 0.000 | 0.980 ± 0.003 | 0.979 ± 0.002 | 0.975 ± 0.003 | 0.980 ± 0.004 | 13.0 | 49.6 | 47.6 | 34.5 | 50.1 |
| Spiking-VAE recon+MMD | 0.929 ± 0.006 | 0.979 ± 0.003 | 0.974 ± 0.001 | 0.978 ± 0.003 | 0.976 ± 0.004 | 11.0 | 49.6 | 37.6 | 50.1 | 41.8 |
| Spiking-VAE MMD | 0.608 ± 0.071 | 0.884 ± 0.017 | 0.843 ± 0.038 | 0.903 ± 0.023 | 0.821 ± 0.028 | 1.4 | 5.6 | 4.3 | 6.5 | 3.5 |
| IsolationForest | 0.968 ± 0.000 | 0.968 ± 0.000 | 0.968 ± 0.000 | 0.968 ± 0.000 | 0.968 ± 0.000 | 22.7 | 22.7 | 22.7 | 22.7 | 22.7 |
| Mahalanobis (bkg) | 0.978 ± 0.000 | 0.978 ± 0.000 | 0.978 ± 0.000 | 0.978 ± 0.000 | 0.978 ± 0.000 | 40.7 | 40.7 | 40.7 | 40.7 | 40.7 |
| Latent L2 (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 | 5.8 | 5.8 | 5.8 |
| Latent energy (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 | 5.8 | 5.8 | 5.8 |
| Max|z| (simple) | 0.808 ± 0.000 | 0.808 ± 0.000 | 0.808 ± 0.000 | 0.808 ± 0.000 | 0.808 ± 0.000 | 2.8 | 2.8 | 2.8 | 2.8 | 2.8 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | QSVAE mean | SmoothSat g4 mean | SmoothSat g2 mean | SmoothSat g4 matched mean | Clamped mean | QSVAE STD | SmoothSat g4 STD | SmoothSat g2 STD | SmoothSat g4 matched STD | Clamped STD | steadier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 0.826 | 0.876 | 0.872 | 0.883 | 0.875 | 0.0006 | 0.0027 | 0.0035 | 0.0017 | 0.0055 | QSVAE |
| NarrowG | 0.991 | 0.998 | 0.997 | 0.997 | 0.998 | 0.0002 | 0.0004 | 0.0003 | 0.0004 | 0.0004 | QSVAE |
| BroadG | 0.544 | 0.649 | 0.639 | 0.673 | 0.649 | 0.0013 | 0.0055 | 0.0092 | 0.0028 | 0.0131 | QSVAE |
| AtoHZ | 0.945 | 0.981 | 0.980 | 0.978 | 0.980 | 0.0005 | 0.0025 | 0.0017 | 0.0022 | 0.0033 | QSVAE |
