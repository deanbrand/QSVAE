# E2 -- signal-attenuation sensitivity (AUROC vs alpha)

alpha=0 = full signal; alpha=1 = each signal event morphed to a background-distributed event. A detector
that TRACKS the signal must lose AUROC toward 0.5 as alpha->1; a degenerate / input-insensitive detector
stays flat. `score std` = spread of the min-max-normalised anomaly score at alpha=0 (a constant detector ~0).

## l=8

| Method | a=0.0 | a=0.25 | a=0.5 | a=0.75 | a=1.0 | score std |
|---|---|---|---|---|---|---|
| kNN | 0.882 | 0.806 | 0.702 | 0.532 | 0.506 | 0.110 |
| Max|z| (one-liner) | 0.876 | 0.804 | 0.688 | 0.574 | 0.505 | 0.209 |
| Mahalanobis | 0.872 | 0.753 | 0.578 | 0.383 | 0.502 | 0.105 |
| FSVAE | 0.855 | 0.768 | 0.609 | 0.488 | 0.506 | 0.105 |
| IsolationForest | 0.846 | 0.736 | 0.572 | 0.405 | 0.510 | 0.258 |
| QSVAE | 0.840 | 0.736 | 0.560 | 0.395 | 0.512 | 0.150 |

## l=16

| Method | a=0.0 | a=0.25 | a=0.5 | a=0.75 | a=1.0 | score std |
|---|---|---|---|---|---|---|
| Mahalanobis | 0.881 | 0.745 | 0.557 | 0.373 | 0.501 | 0.040 |
| kNN | 0.881 | 0.805 | 0.726 | 0.587 | 0.507 | 0.041 |
| FSVAE | 0.868 | 0.778 | 0.662 | 0.532 | 0.497 | 0.158 |
| IsolationForest | 0.847 | 0.751 | 0.628 | 0.476 | 0.514 | 0.279 |
| QSVAE | 0.830 | 0.723 | 0.552 | 0.394 | 0.512 | 0.203 |
| Max|z| (one-liner) | 0.717 | 0.598 | 0.510 | 0.477 | 0.505 | 0.085 |
