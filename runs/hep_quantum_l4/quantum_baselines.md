# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=4

reps=3, nu=0.01, ntrain=300, ntest=300/class, seeds=[0]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.852 ± 0.000 | 3.8 |
| QK-means (sim) | 0.835 ± 0.000 | 2.9 |
| Q-kernel (linear ent) | 0.779 ± 0.000 | 2.1 |
| Classical RBF OCSVM | 0.762 ± 0.000 | 1.7 |
| Q-kernel (no ent) | 0.718 ± 0.000 | 1.6 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.994 ± 0.000 | 150.0 |
| QK-means (sim) | 0.990 ± 0.000 | 150.0 |
| Classical RBF OCSVM | 0.979 ± 0.000 | 100.0 |
| Q-kernel (linear ent) | 0.962 ± 0.000 | 30.0 |
| Q-kernel (no ent) | 0.940 ± 0.000 | 10.3 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.603 ± 0.000 | 1.5 |
| QK-means (sim) | 0.576 ± 0.000 | 1.4 |
| Q-kernel (linear ent) | 0.524 ± 0.000 | 1.3 |
| Classical RBF OCSVM | 0.443 ± 0.000 | 1.1 |
| Q-kernel (no ent) | 0.430 ± 0.000 | 1.1 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.960 ± 0.000 | 23.1 |
| QK-means (sim) | 0.940 ± 0.000 | 11.5 |
| Classical RBF OCSVM | 0.864 ± 0.000 | 4.0 |
| Q-kernel (linear ent) | 0.852 ± 0.000 | 4.0 |
| Q-kernel (no ent) | 0.784 ± 0.000 | 2.5 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.779** vs classical RBF **0.762** -> quantum beats classical.
- Entanglement: linear **0.779** vs no-ent **0.718**.