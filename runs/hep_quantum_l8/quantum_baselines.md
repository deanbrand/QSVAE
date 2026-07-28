# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=8

reps=3, nu=0.01, ntrain=600, ntest=720/class, seeds=[0, 1, 2, 3, 4]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.862 ± 0.003 | 4.2 |
| QK-means (sim) | 0.859 ± 0.001 | 3.9 |
| Q-kernel (linear ent) | 0.835 ± 0.002 | 2.7 |
| Q-kernel (no ent) | 0.824 ± 0.005 | 2.4 |
| Classical RBF OCSVM | 0.772 ± 0.030 | 1.9 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.997 ± 0.001 | 1296.0 |
| Q-kernel (no ent) | 0.996 ± 0.001 | 864.0 |
| QK-means (sim) | 0.995 ± 0.001 | 146.4 |
| QK-medians (sim) | 0.994 ± 0.001 | 172.8 |
| Classical RBF OCSVM | 0.986 ± 0.008 | 618.2 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| QK-medians (sim) | 0.627 ± 0.009 | 1.5 |
| QK-means (sim) | 0.617 ± 0.004 | 1.5 |
| Q-kernel (linear ent) | 0.541 ± 0.007 | 1.2 |
| Q-kernel (no ent) | 0.518 ± 0.008 | 1.2 |
| Classical RBF OCSVM | 0.441 ± 0.035 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Q-kernel (linear ent) | 0.968 ± 0.004 | 57.4 |
| QK-medians (sim) | 0.966 ± 0.003 | 23.3 |
| QK-means (sim) | 0.965 ± 0.003 | 24.6 |
| Q-kernel (no ent) | 0.958 ± 0.008 | 48.6 |
| Classical RBF OCSVM | 0.889 ± 0.045 | 9.4 |

## Reproduction checks (Overall)

- Q-kernel(ent) **0.835** vs classical RBF **0.772** -> quantum beats classical.
- Entanglement: linear **0.835** vs no-ent **0.824**.