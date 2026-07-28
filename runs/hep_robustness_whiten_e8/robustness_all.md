# Robustness to input noise — ALL methods (Overall AUROC; retention = AUROC(sigma)/AUROC(0))

## l=16

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| IsolationForest | 0.847 | 0.809 | 0.96 |
| kNN | 0.881 | 0.800 | 0.91 |
| QK-medians | 0.847 | 0.796 | 0.94 |
| QSVAE | 0.830 | 0.788 | 0.95 |
| QK-means | 0.839 | 0.781 | 0.93 |
| SmoothSat | 0.866 | 0.735 | 0.85 |
| smoothsat2 | 0.863 | 0.733 | 0.85 |
| Clamped | 0.868 | 0.731 | 0.84 |
| smoothsatm | 0.874 | 0.682 | 0.78 |
| Q-kernel (entangled) | 0.848 | 0.665 | 0.78 |
| Classical RBF-OCSVM | 0.758 | 0.656 | 0.87 |
| Max|z| (one-liner) | 0.717 | 0.576 | 0.80 |
| Mahalanobis | 0.881 | 0.515 | 0.58 |
