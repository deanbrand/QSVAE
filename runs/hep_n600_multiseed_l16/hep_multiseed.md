# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.842 ± 0.003 | 0.821 ± 0.002 | 3.1 | 2.6 |
| Spiking-VAE recon | 0.837 ± 0.002 | 0.821 ± 0.002 | 3.0 | 2.6 |
| Spiking-VAE recon+MMD | 0.852 ± 0.007 | 0.804 ± 0.004 | 3.5 | 2.3 |
| Spiking-VAE MMD | 0.735 ± 0.058 | 0.566 ± 0.035 | 2.3 | 1.3 |
| IsolationForest | 0.841 ± 0.000 | 0.841 ± 0.000 | 3.1 | 3.1 |
| Mahalanobis (bkg) | 0.871 ± 0.000 | 0.871 ± 0.000 | 4.6 | 4.6 |
| Latent L2 (simple) | 0.794 ± 0.000 | 0.794 ± 0.000 | 2.3 | 2.3 |
| Latent energy (simple) | 0.794 ± 0.000 | 0.794 ± 0.000 | 2.3 | 2.3 |
| Max|z| (simple) | 0.717 ± 0.000 | 0.717 ± 0.000 | 1.8 | 1.8 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.991 ± 0.001 | 0.990 ± 0.000 | 262.4 | 93.8 |
| Spiking-VAE recon | 0.990 ± 0.001 | 0.990 ± 0.000 | 255.3 | 94.1 |
| Spiking-VAE recon+MMD | 0.990 ± 0.002 | 0.981 ± 0.002 | 237.5 | 64.1 |
| Spiking-VAE MMD | 0.821 ± 0.095 | 0.623 ± 0.064 | 4.4 | 1.5 |
| IsolationForest | 0.995 ± 0.000 | 0.995 ± 0.000 | 312.5 | 312.5 |
| Mahalanobis (bkg) | 0.995 ± 0.000 | 0.995 ± 0.000 | 185.2 | 185.2 |
| Latent L2 (simple) | 0.974 ± 0.000 | 0.974 ± 0.000 | 34.5 | 34.5 |
| Latent energy (simple) | 0.974 ± 0.000 | 0.974 ± 0.000 | 34.5 | 34.5 |
| Max|z| (simple) | 0.688 ± 0.000 | 0.688 ± 0.000 | 1.5 | 1.5 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.603 ± 0.011 | 0.535 ± 0.004 | 1.5 | 1.3 |
| Spiking-VAE recon | 0.596 ± 0.010 | 0.535 ± 0.004 | 1.4 | 1.3 |
| Spiking-VAE recon+MMD | 0.622 ± 0.012 | 0.535 ± 0.006 | 1.5 | 1.3 |
| Spiking-VAE MMD | 0.587 ± 0.017 | 0.507 ± 0.005 | 1.4 | 1.3 |
| IsolationForest | 0.564 ± 0.000 | 0.564 ± 0.000 | 1.3 | 1.3 |
| Mahalanobis (bkg) | 0.647 ± 0.000 | 0.647 ± 0.000 | 1.5 | 1.5 |
| Latent L2 (simple) | 0.529 ± 0.000 | 0.529 ± 0.000 | 1.2 | 1.2 |
| Latent energy (simple) | 0.529 ± 0.000 | 0.529 ± 0.000 | 1.2 | 1.2 |
| Max|z| (simple) | 0.660 ± 0.000 | 0.660 ± 0.000 | 1.7 | 1.7 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.933 ± 0.003 | 0.938 ± 0.001 | 10.5 | 11.8 |
| Spiking-VAE recon | 0.926 ± 0.004 | 0.938 ± 0.002 | 9.1 | 11.8 |
| Spiking-VAE recon+MMD | 0.942 ± 0.010 | 0.897 ± 0.005 | 12.5 | 6.6 |
| Spiking-VAE MMD | 0.798 ± 0.070 | 0.569 ± 0.040 | 3.4 | 1.3 |
| IsolationForest | 0.963 ± 0.000 | 0.963 ± 0.000 | 18.5 | 18.5 |
| Mahalanobis (bkg) | 0.972 ± 0.000 | 0.972 ± 0.000 | 28.2 | 28.2 |
| Latent L2 (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 |
| Latent energy (simple) | 0.879 ± 0.000 | 0.879 ± 0.000 | 5.8 | 5.8 |
| Max|z| (simple) | 0.803 ± 0.000 | 0.803 ± 0.000 | 2.7 | 2.7 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | FSVAE STD | QSVAE STD | steadier |
|---|---|---|---|---|---|
| Overall | 0.842 | 0.821 | 0.0031 | 0.0020 | QSVAE |
| NarrowG | 0.991 | 0.990 | 0.0009 | 0.0002 | QSVAE |
| BroadG | 0.603 | 0.535 | 0.0110 | 0.0044 | QSVAE |
| AtoHZ | 0.933 | 0.938 | 0.0028 | 0.0015 | QSVAE |
