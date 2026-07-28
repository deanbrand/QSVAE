# LHC new-physics AD (AE latents, l=16) -- multi-seed FSVAE vs QSVAE

One-class on QCD background; each BSM signal scored separately. AUROC mean +/- std across seeds (net-derived scores carry the training-seed variance; baselines are seed-invariant). 1/eps_b@0.8 = inverse background efficiency at signal eff 0.8 (larger=better). The QSVAE claim: competitive accuracy at LOWER across-seed std.

## Overall

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.864 ± 0.008 | 0.813 ± 0.003 | 3.9 | 2.4 |
| Spiking-VAE recon | 0.861 ± 0.009 | 0.813 ± 0.003 | 3.8 | 2.4 |
| Spiking-VAE recon+MMD | 0.861 ± 0.008 | 0.798 ± 0.006 | 3.7 | 2.3 |
| Spiking-VAE MMD | 0.725 ± 0.085 | 0.509 ± 0.013 | 2.0 | 1.3 |
| IsolationForest | 0.861 ± 0.000 | 0.861 ± 0.000 | 3.9 | 3.9 |
| Mahalanobis (bkg) | 0.866 ± 0.000 | 0.866 ± 0.000 | 4.2 | 4.2 |
| Latent L2 (simple) | 0.833 ± 0.000 | 0.833 ± 0.000 | 3.1 | 3.1 |
| Latent energy (simple) | 0.833 ± 0.000 | 0.833 ± 0.000 | 3.1 | 3.1 |
| Max|z| (simple) | 0.500 ± 0.000 | 0.500 ± 0.000 | 30000.0 | 30000.0 |

## NarrowG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.995 ± 0.001 | 0.990 ± 0.001 | 388.3 | 100.8 |
| Spiking-VAE recon | 0.994 ± 0.002 | 0.990 ± 0.001 | 346.9 | 100.8 |
| Spiking-VAE recon+MMD | 0.994 ± 0.003 | 0.980 ± 0.005 | 562.4 | 55.4 |
| Spiking-VAE MMD | 0.828 ± 0.138 | 0.519 ± 0.019 | 12.5 | 1.3 |
| IsolationForest | 0.997 ± 0.000 | 0.997 ± 0.000 | 500.0 | 500.0 |
| Mahalanobis (bkg) | 0.993 ± 0.000 | 0.993 ± 0.000 | 105.6 | 105.6 |
| Latent L2 (simple) | 0.950 ± 0.000 | 0.950 ± 0.000 | 14.6 | 14.6 |
| Latent energy (simple) | 0.950 ± 0.000 | 0.950 ± 0.000 | 14.6 | 14.6 |
| Max|z| (simple) | 0.500 ± 0.000 | 0.500 ± 0.000 | 30000.0 | 30000.0 |

## BroadG

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.628 ± 0.017 | 0.516 ± 0.006 | 1.5 | 1.3 |
| Spiking-VAE recon | 0.623 ± 0.017 | 0.516 ± 0.006 | 1.5 | 1.3 |
| Spiking-VAE recon+MMD | 0.625 ± 0.015 | 0.511 ± 0.004 | 1.5 | 1.3 |
| Spiking-VAE MMD | 0.572 ± 0.012 | 0.497 ± 0.004 | 1.4 | 1.2 |
| IsolationForest | 0.608 ± 0.000 | 0.608 ± 0.000 | 1.4 | 1.4 |
| Mahalanobis (bkg) | 0.636 ± 0.000 | 0.636 ± 0.000 | 1.6 | 1.6 |
| Latent L2 (simple) | 0.652 ± 0.000 | 0.652 ± 0.000 | 1.7 | 1.7 |
| Latent energy (simple) | 0.652 ± 0.000 | 0.652 ± 0.000 | 1.7 | 1.7 |
| Max|z| (simple) | 0.500 ± 0.000 | 0.500 ± 0.000 | 30000.0 | 30000.0 |

## AtoHZ

| Score | FSVAE AUROC | QSVAE AUROC | FSVAE 1/eps_b@0.8 | QSVAE 1/eps_b@0.8 |
|---|---|---|---|---|
| Spiking-VAE ELBO | 0.969 ± 0.006 | 0.934 ± 0.004 | 29.9 | 10.1 |
| Spiking-VAE recon | 0.966 ± 0.008 | 0.934 ± 0.004 | 27.3 | 10.1 |
| Spiking-VAE recon+MMD | 0.963 ± 0.012 | 0.901 ± 0.014 | 31.4 | 6.6 |
| Spiking-VAE MMD | 0.774 ± 0.113 | 0.511 ± 0.016 | 3.3 | 1.3 |
| IsolationForest | 0.979 ± 0.000 | 0.979 ± 0.000 | 36.6 | 36.6 |
| Mahalanobis (bkg) | 0.968 ± 0.000 | 0.968 ± 0.000 | 24.2 | 24.2 |
| Latent L2 (simple) | 0.898 ± 0.000 | 0.898 ± 0.000 | 5.9 | 5.9 |
| Latent energy (simple) | 0.898 ± 0.000 | 0.898 ± 0.000 | 5.9 | 5.9 |
| Max|z| (simple) | 0.500 ± 0.000 | 0.500 ± 0.000 | 30000.0 | 30000.0 |

## Stability summary -- across-seed std of the headline ELBO AUROC

| Signal | FSVAE mean | QSVAE mean | FSVAE STD | QSVAE STD | steadier |
|---|---|---|---|---|---|
| Overall | 0.864 | 0.813 | 0.0080 | 0.0034 | QSVAE |
| NarrowG | 0.995 | 0.990 | 0.0013 | 0.0007 | QSVAE |
| BroadG | 0.628 | 0.516 | 0.0167 | 0.0060 | QSVAE |
| AtoHZ | 0.969 | 0.934 | 0.0064 | 0.0036 | QSVAE |
