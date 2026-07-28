# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=8

reps=8, nu=0.01, ntrain=600, ntest=720/class, seeds=[0, 1, 2, 3, 4]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.864 ± 0.002 | 4.2 |
| QK-medians (sim) | 0.863 ± 0.002 | 4.5 |
| QK-means (sim) | 0.858 ± 0.001 | 4.0 |
| Q-kernel (no ent) | 0.836 ± 0.002 | 3.3 |
| Classical RBF OCSVM | 0.802 ± 0.014 | 2.1 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.998 ± 0.000 | 1296.0 |
| QK-means (sim) | 0.996 ± 0.000 | 192.0 |
| QK-medians (sim) | 0.995 ± 0.001 | 204.0 |
| Classical RBF OCSVM | 0.995 ± 0.002 | 504.0 |
| Q-kernel (no ent) | 0.958 ± 0.002 | 20.2 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (no ent) | 0.628 ± 0.004 | 1.5 |
| QK-medians (sim) | 0.625 ± 0.005 | 1.5 |
| Q-kernel (linear ent) | 0.609 ± 0.007 | 1.3 |
| QK-means (sim) | 0.609 ± 0.003 | 1.4 |
| Classical RBF OCSVM | 0.473 ± 0.022 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.985 ± 0.001 | 90.4 |
| QK-medians (sim) | 0.969 ± 0.002 | 25.9 |
| QK-means (sim) | 0.968 ± 0.001 | 26.4 |
| Classical RBF OCSVM | 0.938 ± 0.019 | 16.4 |
| Q-kernel (no ent) | 0.922 ± 0.002 | 8.8 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.864** vs classical RBF **0.802** -> quantum beats classical.
- Entanglement: linear **0.864** vs no-ent **0.836**.