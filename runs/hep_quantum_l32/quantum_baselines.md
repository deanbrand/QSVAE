# Stage-4 quantum AD baselines — multi-seed (Belis/Woźniak reproduction), ℓ=32

reps=3, nu=0.01, ntrain=300, ntest=300/class, seeds=[0]. AUROC mean±std across seeds; quantum Gram via PennyLane statevector overlaps. Larger=anomalous.

## Overall

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Classical RBF OCSVM | 0.838 ± 0.000 | 2.7 |
| QK-means (sim) | 0.815 ± 0.000 | 2.5 |
| QK-medians (sim) | 0.803 ± 0.000 | 2.2 |

## NarrowG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Classical RBF OCSVM | 0.996 ± 0.000 | 600.0 |
| QK-means (sim) | 0.993 ± 0.000 | 300.0 |
| QK-medians (sim) | 0.990 ± 0.000 | 150.0 |

## BroadG

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Classical RBF OCSVM | 0.557 ± 0.000 | 1.3 |
| QK-means (sim) | 0.520 ± 0.000 | 1.3 |
| QK-medians (sim) | 0.504 ± 0.000 | 1.2 |

## AtoHZ

| Method | AUROC | 1/ε_b@0.8 |
|---|---|---|
| Classical RBF OCSVM | 0.961 ± 0.000 | 20.0 |
| QK-means (sim) | 0.931 ± 0.000 | 9.7 |
| QK-medians (sim) | 0.914 ± 0.000 | 6.8 |

## Reproduction checks (Overall)

- Q-kernel(ent) **nan** vs classical RBF **0.838** -> quantum does not beat classical.
- Entanglement: linear **nan** vs no-ent **nan**.