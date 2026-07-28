# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=16

reps=3, nu=0.01, ntrain=600, ntest=720/class, seeds=[0, 1, 2, 3, 4]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.855 ± 0.002 | 3.7 |
| Q-kernel (linear ent) | 0.855 ± 0.003 | 3.7 |
| QK-means (sim) | 0.848 ± 0.001 | 3.4 |
| Q-kernel (no ent) | 0.829 ± 0.004 | 2.8 |
| Classical RBF OCSVM | 0.755 ± 0.034 | 1.8 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.999 ± 0.000 | 792.0 |
| QK-means (sim) | 0.994 ± 0.001 | 166.8 |
| QK-medians (sim) | 0.993 ± 0.000 | 114.5 |
| Q-kernel (no ent) | 0.989 ± 0.002 | 111.6 |
| Classical RBF OCSVM | 0.977 ± 0.012 | 129.3 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.617 ± 0.008 | 1.5 |
| QK-means (sim) | 0.598 ± 0.001 | 1.4 |
| Q-kernel (linear ent) | 0.587 ± 0.008 | 1.3 |
| Q-kernel (no ent) | 0.549 ± 0.004 | 1.2 |
| Classical RBF OCSVM | 0.440 ± 0.035 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.980 ± 0.003 | 72.5 |
| QK-medians (sim) | 0.956 ± 0.004 | 14.8 |
| QK-means (sim) | 0.953 ± 0.003 | 15.9 |
| Q-kernel (no ent) | 0.949 ± 0.006 | 20.4 |
| Classical RBF OCSVM | 0.848 ± 0.054 | 4.8 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.855** vs classical RBF **0.755** -> quantum beats classical.
- Entanglement: linear **0.855** vs no-ent **0.829**.