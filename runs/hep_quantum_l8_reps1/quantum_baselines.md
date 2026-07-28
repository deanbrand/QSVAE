# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=8

reps=1, nu=0.01, ntrain=600, ntest=720/class, seeds=[0, 1, 2, 3, 4]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.863 ± 0.002 | 4.5 |
| QK-means (sim) | 0.858 ± 0.001 | 4.0 |
| Classical RBF OCSVM | 0.802 ± 0.014 | 2.1 |
| Q-kernel (no ent) | 0.783 ± 0.009 | 1.9 |
| Q-kernel (linear ent) | 0.780 ± 0.017 | 1.9 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-means (sim) | 0.996 ± 0.000 | 192.0 |
| QK-medians (sim) | 0.995 ± 0.001 | 204.0 |
| Classical RBF OCSVM | 0.995 ± 0.002 | 504.0 |
| Q-kernel (no ent) | 0.989 ± 0.002 | 164.6 |
| Q-kernel (linear ent) | 0.989 ± 0.004 | 360.0 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.625 ± 0.005 | 1.5 |
| QK-means (sim) | 0.609 ± 0.003 | 1.4 |
| Classical RBF OCSVM | 0.473 ± 0.022 | 1.2 |
| Q-kernel (no ent) | 0.458 ± 0.014 | 1.2 |
| Q-kernel (linear ent) | 0.449 ± 0.023 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.969 ± 0.002 | 25.9 |
| QK-means (sim) | 0.968 ± 0.001 | 26.4 |
| Classical RBF OCSVM | 0.938 ± 0.019 | 16.4 |
| Q-kernel (no ent) | 0.904 ± 0.011 | 7.2 |
| Q-kernel (linear ent) | 0.902 ± 0.024 | 7.5 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.780** vs classical RBF **0.802** -> quantum does not beat classical.
- Entanglement: linear **0.780** vs no-ent **0.783**.