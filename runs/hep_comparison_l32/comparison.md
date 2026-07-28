# Paper-2 unified method comparison — LHC AE latents, ℓ=32

Per-signal AUROC (spiking 15k = 5-seed mean±std; others single-config). `scale` = approx N_train (the quantum kernel is N²-limited → 600; disclosed, not hidden). One-class on QCD background; each BSM signal scored separately.

## Overall

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.881 | 5.1 |
| AutoEncoder (deep) | classical deep | ~25k | 0.867 | 4.4 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.865 | 4.1 |
| FSVAE (spiking) | spiking | ~13k | 0.864 ± 0.008 | 3.9 |
| IsolationForest | classical shallow | ~25k | 0.855 | 3.5 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.844 ± 0.009 | 3.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.838 ± 0.000 | 2.7 |
| Latent L2 (one-liner) | model-free | fit-free | 0.833 | 3.1 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.816 ± 0.001 | 2.6 |
| QK-means | quantum | 600 | 0.815 ± 0.000 | 2.5 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.813 ± 0.003 | 2.4 |
| QK-medians | quantum | 600 | 0.803 ± 0.000 | 2.2 |
| DeepSVDD (deep) | classical deep | ~25k | 0.799 | 2.3 |
| Max|z| (one-liner) | model-free | fit-free | 0.500 | 30000.0 |

## NarrowG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| IsolationForest | classical shallow | ~25k | 0.997 | 517.2 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.996 ± 0.000 | 600.0 |
| FSVAE (spiking) | spiking | ~13k | 0.995 ± 0.001 | 388.3 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.994 ± 0.002 | 360.0 |
| kNN | classical shallow | ~25k | 0.994 | 127.1 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.993 | 102.7 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.993 ± 0.001 | 420.0 |
| AutoEncoder (deep) | classical deep | ~25k | 0.993 | 93.8 |
| QK-means | quantum | 600 | 0.993 ± 0.000 | 300.0 |
| QK-medians | quantum | 600 | 0.990 ± 0.000 | 150.0 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.990 ± 0.001 | 100.8 |
| DeepSVDD (deep) | classical deep | ~25k | 0.972 | 39.9 |
| Latent L2 (one-liner) | model-free | fit-free | 0.950 | 14.6 |
| Max|z| (one-liner) | model-free | fit-free | 0.500 | 30000.0 |

## BroadG

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.671 | 1.7 |
| Latent L2 (one-liner) | model-free | fit-free | 0.652 | 1.7 |
| AutoEncoder (deep) | classical deep | ~25k | 0.640 | 1.6 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.635 | 1.6 |
| FSVAE (spiking) | spiking | ~13k | 0.628 ± 0.017 | 1.5 |
| IsolationForest | classical shallow | ~25k | 0.594 | 1.4 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.573 ± 0.017 | 1.4 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.557 ± 0.000 | 1.3 |
| DeepSVDD (deep) | classical deep | ~25k | 0.545 | 1.3 |
| QK-means | quantum | 600 | 0.520 ± 0.000 | 1.3 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.516 ± 0.003 | 1.2 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.516 ± 0.006 | 1.3 |
| QK-medians | quantum | 600 | 0.504 ± 0.000 | 1.2 |
| Max|z| (one-liner) | model-free | fit-free | 0.500 | 30000.0 |

## AtoHZ

| Method | Family | N_train | AUROC | 1/ε_b@0.8 |
|---|---|---|---|---|
| kNN | classical shallow | ~25k | 0.978 | 33.0 |
| IsolationForest | classical shallow | ~25k | 0.976 | 32.0 |
| AutoEncoder (deep) | classical deep | ~25k | 0.969 | 27.0 |
| FSVAE (spiking) | spiking | ~13k | 0.969 ± 0.006 | 29.9 |
| Mahalanobis-to-bkg | classical shallow | ~25k | 0.967 | 22.8 |
| Hybrid QAE (non-ent) | quantum-AE | 400 | 0.966 ± 0.011 | 32.8 |
| Classical RBF-OCSVM (ref) | classical (q-ref) | 600 | 0.961 ± 0.000 | 20.0 |
| Hybrid QAE (entangled) | quantum-AE | 400 | 0.938 ± 0.003 | 10.5 |
| QSVAE (spiking, QLIF) | spiking | ~13k | 0.934 ± 0.004 | 10.1 |
| QK-means | quantum | 600 | 0.931 ± 0.000 | 9.7 |
| QK-medians | quantum | 600 | 0.914 ± 0.000 | 6.8 |
| Latent L2 (one-liner) | model-free | fit-free | 0.898 | 5.9 |
| DeepSVDD (deep) | classical deep | ~25k | 0.881 | 5.0 |
| Max|z| (one-liner) | model-free | fit-free | 0.500 | 30000.0 |
