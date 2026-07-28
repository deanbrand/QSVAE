# Paper-2 unified method comparison — LHC AE latents, ℓ=16

Per-signal AUROC (spiking 15k = 5-seed mean±std; others single-config). `scale` = approx N_train (the quantum kernel is N²-limited → 600; disclosed, not hidden). One-class on QCD background; each BSM signal scored separately.

## Overall

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.891 | 5.6 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.879 | 4.9 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.877 ± 0.007 | 4.4 |
| FSVAE (spiking) | spiking | ~13k | 0.877 ± 0.005 | 4.4 |
| AutoEncoder (deep) | classical deep | ~25k | 0.874 | 4.7 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.866 ± 0.005 | 4.2 |
| QK-medians | quantum | 600 | 0.855 ± 0.002 | 3.7 |
| Q-kernel (entangled) | quantum | 600 | 0.855 ± 0.003 | 3.7 |
| QK-means | quantum | 600 | 0.848 ± 0.001 | 3.4 |
| IsolationForest | classical shallow | ~25k | 0.845 | 3.2 |
| FSVAE (spiking) | spiking | 600 | 0.842 ± 0.003 | 3.1 |
| Q-kernel (no entangle) | quantum | 600 | 0.829 ± 0.004 | 2.8 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.827 ± 0.001 | 2.8 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.821 ± 0.002 | 2.6 |
| Latent L2 (one-liner) | model-free | fit-free | 0.791 | 2.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.755 ± 0.034 | 1.8 |
| Max|z| (one-liner) | model-free | fit-free | 0.719 | 1.9 |
| DeepSVDD (deep) | classical deep | ~25k | 0.684 | 1.8 |

## NarrowG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| Q-kernel (entangled) | quantum | 600 | 0.999 ± 0.001 | 792.0 |
| kNN | classical shallow | ~25k | 0.998 | 333.3 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.997 ± 0.001 | 720.0 |
| FSVAE (spiking) | spiking | ~13k | 0.997 ± 0.001 | 620.3 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.996 ± 0.001 | 260.0 |
| IsolationForest | classical shallow | ~25k | 0.996 | 340.9 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.996 | 211.3 |
| AutoEncoder (deep) | classical deep | ~25k | 0.995 | 202.7 |
| QK-means | quantum | 600 | 0.994 ± 0.001 | 166.8 |
| QK-medians | quantum | 600 | 0.993 ± 0.001 | 114.5 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.991 ± 0.000 | 99.3 |
| FSVAE (spiking) | spiking | 600 | 0.991 ± 0.001 | 262.4 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.990 ± 0.000 | 93.8 |
| Q-kernel (no entangle) | quantum | 600 | 0.989 ± 0.002 | 111.6 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.978 ± 0.012 | 129.3 |
| Latent L2 (one-liner) | model-free | fit-free | 0.973 | 32.3 |
| DeepSVDD (deep) | classical deep | ~25k | 0.865 | 4.3 |
| Max|z| (one-liner) | model-free | fit-free | 0.683 | 1.5 |

## BroadG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.689 | 1.8 |
| Max|z| (one-liner) | model-free | fit-free | 0.667 | 1.8 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.663 | 1.7 |
| FSVAE (spiking) | spiking | ~13k | 0.657 ± 0.009 | 1.7 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.652 ± 0.015 | 1.6 |
| AutoEncoder (deep) | classical deep | ~25k | 0.649 | 1.6 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.630 ± 0.013 | 1.5 |
| QK-medians | quantum | 600 | 0.617 ± 0.008 | 1.5 |
| FSVAE (spiking) | spiking | 600 | 0.603 ± 0.011 | 1.5 |
| QK-means | quantum | 600 | 0.598 ± 0.001 | 1.4 |
| Q-kernel (entangled) | quantum | 600 | 0.587 ± 0.008 | 1.3 |
| IsolationForest | classical shallow | ~25k | 0.573 | 1.4 |
| Q-kernel (no entangle) | quantum | 600 | 0.549 ± 0.004 | 1.2 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.544 ± 0.003 | 1.3 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.535 ± 0.004 | 1.3 |
| Latent L2 (one-liner) | model-free | fit-free | 0.521 | 1.2 |
| DeepSVDD (deep) | classical deep | ~25k | 0.441 | 1.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.440 ± 0.035 | 1.2 |

## AtoHZ

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.987 | 67.6 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.983 ± 0.007 | 96.6 |
| Q-kernel (entangled) | quantum | 600 | 0.980 ± 0.003 | 72.5 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.978 | 38.6 |
| AutoEncoder (deep) | classical deep | ~25k | 0.977 | 35.8 |
| FSVAE (spiking) | spiking | ~13k | 0.977 ± 0.006 | 46.2 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.973 ± 0.004 | 30.4 |
| IsolationForest | classical shallow | ~25k | 0.968 | 23.3 |
| QK-medians | quantum | 600 | 0.956 ± 0.004 | 14.8 |
| QK-means | quantum | 600 | 0.953 ± 0.003 | 15.9 |
| Q-kernel (no entangle) | quantum | 600 | 0.949 ± 0.006 | 20.4 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.945 ± 0.001 | 13.0 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.938 ± 0.001 | 11.8 |
| FSVAE (spiking) | spiking | 600 | 0.933 ± 0.003 | 10.5 |
| Latent L2 (one-liner) | model-free | fit-free | 0.879 | 5.8 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.848 ± 0.054 | 4.8 |
| Max|z| (one-liner) | model-free | fit-free | 0.808 | 2.8 |
| DeepSVDD (deep) | classical deep | ~25k | 0.746 | 2.6 |
