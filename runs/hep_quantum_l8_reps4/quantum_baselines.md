# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=8

reps=4, nu=0.01, ntrain=600, ntest=720/class, seeds=[0, 1, 2, 3, 4]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.863 ± 0.002 | 4.5 |
| QK-means (sim) | 0.858 ± 0.001 | 4.0 |
| Q-kernel (linear ent) | 0.848 ± 0.004 | 3.3 |
| Q-kernel (no ent) | 0.824 ± 0.002 | 2.5 |
| Classical RBF OCSVM | 0.802 ± 0.014 | 2.1 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.998 ± 0.000 | 1440.0 |
| QK-means (sim) | 0.996 ± 0.000 | 192.0 |
| Q-kernel (no ent) | 0.996 ± 0.001 | 768.0 |
| QK-medians (sim) | 0.995 ± 0.001 | 204.0 |
| Classical RBF OCSVM | 0.995 ± 0.002 | 504.0 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.625 ± 0.005 | 1.5 |
| QK-means (sim) | 0.609 ± 0.003 | 1.4 |
| Q-kernel (linear ent) | 0.571 ± 0.011 | 1.3 |
| Q-kernel (no ent) | 0.510 ± 0.009 | 1.2 |
| Classical RBF OCSVM | 0.473 ± 0.022 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.976 ± 0.003 | 68.0 |
| QK-medians (sim) | 0.969 ± 0.002 | 25.9 |
| QK-means (sim) | 0.968 ± 0.001 | 26.4 |
| Q-kernel (no ent) | 0.967 ± 0.007 | 40.6 |
| Classical RBF OCSVM | 0.938 ± 0.019 | 16.4 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.848** vs classical RBF **0.802** -> quantum beats classical.
- Entanglement: linear **0.848** vs no-ent **0.824**.