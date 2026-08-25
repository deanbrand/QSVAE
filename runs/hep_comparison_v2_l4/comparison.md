# Unified method comparison — LHC AE latents, ℓ=4

Per-signal AUROC. Uncertainty is the across-seed standard deviation where repeated fits exist: five seeds for the spiking rows; one or five for the quantum methods, depending on dimension; and three for the hybrid, PQAE, and BQAE rows. Rows without ± are single fits. `scale` = approximate N_train (the quantum kernel is N²-limited → 600). One-class on QCD background; each BSM signal is scored separately.

## Overall

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.867 | 4.1 |
| QK-medians | quantum | 600 | 0.852 ± 0.000 | 3.8 |
| DeepSVDD (deep) | classical deep | ~25k | 0.851 | 3.8 |
| BQAE (bottleneck) | quantum-AE | 400 | 0.839 ± 0.004 | 3.0 |
| PQAE (persistent) | quantum-AE | 400 | 0.836 ± 0.005 | 3.1 |
| QK-means | quantum | 600 | 0.835 ± 0.000 | 2.9 |
| IsolationForest | classical shallow | ~25k | 0.835 | 3.1 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.833 | 3.2 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.832 ± 0.006 | 2.9 |
| AutoEncoder (deep) | classical deep | ~25k | 0.825 | 2.8 |
| FSVAE (spiking) | spiking | ~13k | 0.824 ± 0.005 | 2.7 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.821 ± 0.002 | 2.6 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.816 ± 0.006 | 2.4 |
| Q-kernel (entangled) | quantum | 600 | 0.779 ± 0.000 | 2.1 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.762 ± 0.000 | 1.7 |
| Q-kernel (no entangle) | quantum | 600 | 0.718 ± 0.000 | 1.6 |
| Latent L2 (one-liner) | model-free | fit-free | 0.516 | 1.3 |
| Max|z| (one-liner) | model-free | fit-free | 0.468 | 1.2 |

## NarrowG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.995 | 230.8 |
| QK-medians | quantum | 600 | 0.994 ± 0.000 | 150.0 |
| BQAE (bottleneck) | quantum-AE | 400 | 0.994 ± 0.000 | 144.0 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.993 ± 0.001 | 440.0 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.991 ± 0.001 | 360.0 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.991 ± 0.000 | 123.8 |
| DeepSVDD (deep) | classical deep | ~25k | 0.991 | 125.0 |
| PQAE (persistent) | quantum-AE | 400 | 0.991 ± 0.003 | 150.0 |
| IsolationForest | classical shallow | ~25k | 0.991 | 105.6 |
| QK-means | quantum | 600 | 0.990 ± 0.000 | 150.0 |
| AutoEncoder (deep) | classical deep | ~25k | 0.989 | 99.3 |
| FSVAE (spiking) | spiking | ~13k | 0.988 ± 0.002 | 151.3 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.985 | 54.7 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.980 ± 0.000 | 100.0 |
| Q-kernel (entangled) | quantum | 600 | 0.962 ± 0.000 | 30.0 |
| Q-kernel (no entangle) | quantum | 600 | 0.940 ± 0.000 | 10.3 |
| Latent L2 (one-liner) | model-free | fit-free | 0.712 | 1.9 |
| Max|z| (one-liner) | model-free | fit-free | 0.597 | 1.6 |

## BroadG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.641 | 1.6 |
| DeepSVDD (deep) | classical deep | ~25k | 0.613 | 1.4 |
| QK-medians | quantum | 600 | 0.603 ± 0.000 | 1.5 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.583 | 1.4 |
| PQAE (persistent) | quantum-AE | 400 | 0.580 ± 0.006 | 1.3 |
| QK-means | quantum | 600 | 0.576 ± 0.000 | 1.4 |
| BQAE (bottleneck) | quantum-AE | 400 | 0.573 ± 0.009 | 1.3 |
| IsolationForest | classical shallow | ~25k | 0.573 | 1.3 |
| FSVAE (spiking) | spiking | ~13k | 0.568 ± 0.012 | 1.4 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.566 ± 0.015 | 1.3 |
| AutoEncoder (deep) | classical deep | ~25k | 0.554 | 1.3 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.539 ± 0.015 | 1.3 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.535 ± 0.005 | 1.3 |
| Q-kernel (entangled) | quantum | 600 | 0.524 ± 0.000 | 1.3 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.443 ± 0.000 | 1.1 |
| Q-kernel (no entangle) | quantum | 600 | 0.430 ± 0.000 | 1.1 |
| Latent L2 (one-liner) | model-free | fit-free | 0.355 | 1.1 |
| Max|z| (one-liner) | model-free | fit-free | 0.353 | 1.1 |

## AtoHZ

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.965 | 24.4 |
| QK-medians | quantum | 600 | 0.960 ± 0.000 | 23.1 |
| BQAE (bottleneck) | quantum-AE | 400 | 0.950 ± 0.002 | 15.2 |
| DeepSVDD (deep) | classical deep | ~25k | 0.949 | 14.4 |
| IsolationForest | classical shallow | ~25k | 0.942 | 13.0 |
| QK-means | quantum | 600 | 0.940 ± 0.000 | 11.5 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.938 ± 0.002 | 13.4 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.937 ± 0.006 | 13.3 |
| PQAE (persistent) | quantum-AE | 400 | 0.937 ± 0.011 | 10.9 |
| AutoEncoder (deep) | classical deep | ~25k | 0.931 | 10.7 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.930 | 10.2 |
| FSVAE (spiking) | spiking | ~13k | 0.918 ± 0.010 | 9.3 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.917 ± 0.007 | 9.1 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.864 ± 0.000 | 4.0 |
| Q-kernel (entangled) | quantum | 600 | 0.852 ± 0.000 | 4.0 |
| Q-kernel (no entangle) | quantum | 600 | 0.784 ± 0.000 | 2.5 |
| Latent L2 (one-liner) | model-free | fit-free | 0.481 | 1.3 |
| Max|z| (one-liner) | model-free | fit-free | 0.455 | 1.3 |
