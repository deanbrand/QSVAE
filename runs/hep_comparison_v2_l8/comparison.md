# Unified method comparison — LHC AE latents, ℓ=8

Per-signal AUROC. Uncertainty is the across-seed standard deviation where repeated fits exist: five seeds for the spiking rows; one or five for the quantum methods, depending on dimension; and three for the hybrid, PQAE, and BQAE rows. Rows without ± are single fits. `scale` = approximate N_train (the quantum kernel is N²-limited → 600). One-class on QCD background; each BSM signal is scored separately.

## Overall

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.892 | 5.5 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.873 ± 0.003 | 4.7 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.869 | 4.2 |
| Max|z| (one-liner) | model-free | fit-free | 0.866 | 4.0 |
| FSVAE (spiking) | spiking | ~13k | 0.865 ± 0.002 | 3.8 |
| QK-medians | quantum | 600 | 0.863 ± 0.003 | 4.2 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.862 ± 0.008 | 3.9 |
| QK-means | quantum | 600 | 0.859 ± 0.001 | 3.9 |
| AutoEncoder (deep) | classical deep | ~25k | 0.855 | 3.8 |
| PQAE (persistent) | quantum-AE | 400 | 0.853 ± 0.005 | 3.5 |
| IsolationForest | classical shallow | ~25k | 0.849 | 3.4 |
| FSVAE (spiking) | spiking | 600 | 0.841 ± 0.009 | 3.1 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.840 ± 0.002 | 3.1 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.837 ± 0.003 | 3.0 |
| Q-kernel (entangled) | quantum | 600 | 0.835 ± 0.002 | 2.7 |
| Q-kernel (no entangle) | quantum | 600 | 0.824 ± 0.005 | 2.4 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.772 ± 0.029 | 1.9 |
| DeepSVDD (deep) | classical deep | ~25k | 0.770 | 2.1 |
| Latent L2 (one-liner) | model-free | fit-free | 0.721 | 1.7 |

## NarrowG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.998 ± 0.000 | 720.0 |
| kNN | classical shallow | ~25k | 0.998 | 535.7 |
| FSVAE (spiking) | spiking | ~13k | 0.997 ± 0.000 | 970.1 |
| Q-kernel (entangled) | quantum | 600 | 0.997 ± 0.001 | 1296.0 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.997 ± 0.000 | 720.0 |
| PQAE (persistent) | quantum-AE | 400 | 0.996 ± 0.001 | 420.0 |
| Q-kernel (no entangle) | quantum | 600 | 0.996 ± 0.001 | 864.0 |
| IsolationForest | classical shallow | ~25k | 0.996 | 277.8 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.996 | 234.4 |
| QK-means | quantum | 600 | 0.996 ± 0.001 | 146.4 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.995 ± 0.000 | 215.8 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.995 ± 0.000 | 219.7 |
| QK-medians | quantum | 600 | 0.995 ± 0.001 | 172.8 |
| AutoEncoder (deep) | classical deep | ~25k | 0.991 | 118.1 |
| FSVAE (spiking) | spiking | 600 | 0.990 ± 0.002 | 247.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.986 ± 0.008 | 618.2 |
| Max|z| (one-liner) | model-free | fit-free | 0.984 | 63.0 |
| DeepSVDD (deep) | classical deep | ~25k | 0.960 | 20.0 |
| Latent L2 (one-liner) | model-free | fit-free | 0.932 | 9.6 |

## BroadG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.690 | 1.8 |
| Max|z| (one-liner) | model-free | fit-free | 0.662 | 1.7 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.636 | 1.6 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.635 ± 0.007 | 1.5 |
| QK-medians | quantum | 600 | 0.627 ± 0.009 | 1.5 |
| FSVAE (spiking) | spiking | ~13k | 0.623 ± 0.003 | 1.5 |
| QK-means | quantum | 600 | 0.617 ± 0.004 | 1.5 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.613 ± 0.020 | 1.5 |
| AutoEncoder (deep) | classical deep | ~25k | 0.609 | 1.4 |
| FSVAE (spiking) | spiking | 600 | 0.603 ± 0.013 | 1.5 |
| PQAE (persistent) | quantum-AE | 400 | 0.584 ± 0.014 | 1.4 |
| IsolationForest | classical shallow | ~25k | 0.579 | 1.4 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.560 ± 0.004 | 1.3 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.558 ± 0.006 | 1.3 |
| Q-kernel (entangled) | quantum | 600 | 0.541 ± 0.007 | 1.2 |
| Q-kernel (no entangle) | quantum | 600 | 0.518 ± 0.008 | 1.2 |
| DeepSVDD (deep) | classical deep | ~25k | 0.493 | 1.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.441 ± 0.035 | 1.2 |
| Latent L2 (one-liner) | model-free | fit-free | 0.440 | 1.2 |

## AtoHZ

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.987 ± 0.003 | 102.3 |
| kNN | classical shallow | ~25k | 0.987 | 67.9 |
| PQAE (persistent) | quantum-AE | 400 | 0.977 ± 0.004 | 37.1 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.975 | 33.3 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.975 ± 0.004 | 51.7 |
| FSVAE (spiking) | spiking | ~13k | 0.974 ± 0.003 | 49.7 |
| IsolationForest | classical shallow | ~25k | 0.972 | 28.1 |
| Q-kernel (entangled) | quantum | 600 | 0.968 ± 0.004 | 57.4 |
| QK-medians | quantum | 600 | 0.966 ± 0.003 | 23.3 |
| QK-means | quantum | 600 | 0.965 ± 0.003 | 24.6 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.964 ± 0.002 | 24.0 |
| AutoEncoder (deep) | classical deep | ~25k | 0.964 | 21.7 |
| Q-kernel (no entangle) | quantum | 600 | 0.958 ± 0.008 | 48.6 |
| QSVAE (spiking, QLIF) | spiking | 600 | 0.958 ± 0.002 | 19.5 |
| Max|z| (one-liner) | model-free | fit-free | 0.951 | 15.1 |
| FSVAE (spiking) | spiking | 600 | 0.930 ± 0.015 | 11.8 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.889 ± 0.045 | 9.4 |
| DeepSVDD (deep) | classical deep | ~25k | 0.856 | 3.8 |
| Latent L2 (one-liner) | model-free | fit-free | 0.793 | 2.6 |
