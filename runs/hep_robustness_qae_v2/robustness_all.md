# Robustness to input noise — ALL methods (Overall AUROC; retention = AUROC(sigma)/AUROC(0))

## l=4

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| QK-medians | 0.847 | 0.755 | 0.89 |
| QK-means | 0.840 | 0.744 | 0.89 |
| QSVAE | 0.820 | 0.726 | 0.88 |
| IsolationForest | 0.831 | 0.697 | 0.84 |
| PQAE (persistent) | 0.829 | 0.673 | 0.81 |
| Hybrid QAE (entangled) | 0.814 | 0.667 | 0.82 |
| kNN | 0.862 | 0.658 | 0.76 |
| Hybrid QAE (non-ent) | 0.798 | 0.654 | 0.82 |
| FSVAE | 0.817 | 0.639 | 0.78 |
| BQAE (bottleneck) | 0.825 | 0.633 | 0.77 |
| Mahalanobis | 0.832 | 0.622 | 0.75 |
| Classical RBF-OCSVM | 0.708 | 0.595 | 0.84 |
| Q-kernel (entangled) | 0.773 | 0.560 | 0.72 |
| Max|z| (one-liner) | 0.488 | 0.497 | 1.02 |

## l=8

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| QK-medians | 0.852 | 0.776 | 0.91 |
| QSVAE | 0.840 | 0.770 | 0.92 |
| IsolationForest | 0.846 | 0.767 | 0.91 |
| QK-means | 0.844 | 0.764 | 0.91 |
| Hybrid QAE (entangled) | 0.857 | 0.725 | 0.85 |
| FSVAE | 0.856 | 0.687 | 0.80 |
| Q-kernel (entangled) | 0.827 | 0.685 | 0.83 |
| PQAE (persistent) | 0.839 | 0.683 | 0.81 |
| Hybrid QAE (non-ent) | 0.860 | 0.675 | 0.78 |
| kNN | 0.882 | 0.641 | 0.73 |
| Classical RBF-OCSVM | 0.740 | 0.630 | 0.85 |
| Max|z| (one-liner) | 0.876 | 0.546 | 0.62 |
| Mahalanobis | 0.872 | 0.508 | 0.58 |

## l=16

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| QK-medians | 0.847 | 0.795 | 0.94 |
| QSVAE | 0.830 | 0.793 | 0.96 |
| IsolationForest | 0.847 | 0.781 | 0.92 |
| QK-means | 0.839 | 0.778 | 0.93 |
| Hybrid QAE (entangled) | 0.856 | 0.740 | 0.86 |
| Hybrid QAE (non-ent) | 0.870 | 0.707 | 0.81 |
| FSVAE | 0.871 | 0.692 | 0.79 |
| Classical RBF-OCSVM | 0.758 | 0.669 | 0.88 |
| Q-kernel (entangled) | 0.848 | 0.662 | 0.78 |
| Max|z| (one-liner) | 0.717 | 0.507 | 0.71 |
| kNN | 0.881 | 0.501 | 0.57 |
| Mahalanobis | 0.881 | 0.485 | 0.55 |

## l=32

| Method | AUROC(0) | AUROC(0.3) | retention |
|---|---|---|---|
| QSVAE | 0.817 | 0.804 | 0.98 |
| QK-medians | 0.817 | 0.804 | 0.98 |
| QK-means | 0.820 | 0.802 | 0.98 |
| Hybrid QAE (entangled) | 0.812 | 0.798 | 0.98 |
| Hybrid QAE (non-ent) | 0.851 | 0.760 | 0.89 |
| Classical RBF-OCSVM | 0.788 | 0.744 | 0.95 |
| IsolationForest | 0.859 | 0.736 | 0.86 |
| FSVAE | 0.860 | 0.722 | 0.84 |
| Max|z| (one-liner) | 0.500 | 0.500 | 1.00 |
| Mahalanobis | 0.869 | 0.493 | 0.57 |
| kNN | 0.873 | 0.492 | 0.56 |
