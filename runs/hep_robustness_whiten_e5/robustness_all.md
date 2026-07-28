# Robustness to input noise — ALL methods (Overall AUROC; retention = AUROC(sigma)/AUROC(0))

## l=8

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| IsolationForest | 0.846 | 0.773 | 0.91 |
| QK-medians | 0.852 | 0.771 | 0.91 |
| kNN | 0.882 | 0.767 | 0.87 |
| QSVAE | 0.839 | 0.765 | 0.91 |
| QK-means | 0.844 | 0.762 | 0.90 |
| Clamped | 0.858 | 0.728 | 0.85 |
| SmoothSat | 0.858 | 0.718 | 0.84 |
| Clamped (matched) | 0.862 | 0.702 | 0.81 |
| FSVAE | 0.853 | 0.701 | 0.82 |
| Q-kernel (entangled) | 0.827 | 0.696 | 0.84 |
| Classical RBF-OCSVM | 0.740 | 0.640 | 0.87 |
| Mahalanobis | 0.872 | 0.596 | 0.68 |
| Max|z| (one-liner) | 0.876 | 0.580 | 0.66 |

## l=16

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| IsolationForest | 0.847 | 0.809 | 0.96 |
| kNN | 0.881 | 0.800 | 0.91 |
| QK-medians | 0.847 | 0.796 | 0.94 |
| QSVAE | 0.830 | 0.789 | 0.95 |
| QK-means | 0.839 | 0.781 | 0.93 |
| SmoothSat | 0.867 | 0.735 | 0.85 |
| Clamped | 0.867 | 0.735 | 0.85 |
| FSVAE | 0.868 | 0.690 | 0.79 |
| Clamped (matched) | 0.877 | 0.665 | 0.76 |
| Q-kernel (entangled) | 0.848 | 0.665 | 0.78 |
| Classical RBF-OCSVM | 0.758 | 0.656 | 0.87 |
| Max|z| (one-liner) | 0.717 | 0.576 | 0.80 |
| Mahalanobis | 0.881 | 0.515 | 0.58 |
