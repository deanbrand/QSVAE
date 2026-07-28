# Robustness to input noise — ALL methods (Overall AUROC; retention = AUROC(sigma)/AUROC(0))

## l=16

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| IsolationForest | 0.847 | 0.809 | 0.96 |
| kNN | 0.881 | 0.800 | 0.91 |
| QK-medians | 0.847 | 0.796 | 0.94 |
| QSVAE | 0.830 | 0.788 | 0.95 |
| QK-means | 0.839 | 0.781 | 0.93 |
| Clamped | 0.871 | 0.730 | 0.84 |
| clampbn80 | 0.870 | 0.724 | 0.83 |
| clampbn60 | 0.875 | 0.689 | 0.79 |
| Clamped (matched) | 0.877 | 0.671 | 0.77 |
| Q-kernel (entangled) | 0.848 | 0.665 | 0.78 |
| Classical RBF-OCSVM | 0.758 | 0.656 | 0.87 |
| clampbn30 | 0.882 | 0.653 | 0.74 |
| Max|z| (one-liner) | 0.717 | 0.576 | 0.80 |
| Mahalanobis | 0.881 | 0.515 | 0.58 |
