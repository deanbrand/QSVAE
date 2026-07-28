# Per-event score statistics (bootstrap CIs + search metrics), l=16

AUROC with bootstrap 95% CI (1000 resamples, single-fit methods); `seed_std` = across-seed std (spiking, 5 seeds);
`ibe_x` = 1/eps_b at signal efficiency x; `sic_y` = eps_s/sqrt(eps_b) at background efficiency y.

| method | split | auroc | ci_lo | ci_hi | seed_std | ibe_0.6 | ibe_0.8 | sic_1e-2 | sic_1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| FSVAE | Overall | 0.8767 |  |  | 0.0048 | 60.065 | 4.389 | 5.517 | 9.869 |
| FSVAE | NarrowG | 0.9969 |  |  | 0.0012 | 1905.042 | 620.254 | 9.492 | 22.399 |
| FSVAE | BroadG | 0.6566 |  |  | 0.0091 | 2.626 | 1.677 | 0.465 | 0.315 |
| FSVAE | AtoHZ | 0.9766 |  |  | 0.0064 | 138.359 | 46.151 | 6.596 | 6.893 |
| QSVAE | Overall | 0.8267 |  |  | 0.0012 | 19.177 | 2.766 | 4.032 | 5.678 |
| QSVAE | NarrowG | 0.9908 |  |  | 0.0002 | 298.6 | 99.328 | 8.005 | 13.692 |
| QSVAE | BroadG | 0.5442 |  |  | 0.0025 | 1.769 | 1.28 | 0.355 | 0.198 |
| QSVAE | AtoHZ | 0.945 |  |  | 0.001 | 33.364 | 13.033 | 3.737 | 3.145 |
| Clamped | Overall | 0.8763 |  |  | 0.0051 | 63.917 | 4.424 | 5.51 | 9.537 |
| Clamped | NarrowG | 0.9976 |  |  | 0.0004 | 1725.0 | 496.391 | 9.575 | 22.234 |
| Clamped | BroadG | 0.6509 |  |  | 0.0118 | 2.565 | 1.633 | 0.467 | 0.326 |
| Clamped | AtoHZ | 0.9806 |  |  | 0.0034 | 122.88 | 50.91 | 6.488 | 6.051 |
| ClampedM | Overall | 0.8833 |  |  | 0.0028 | 54.728 | 4.902 | 5.425 | 9.736 |
| ClampedM | NarrowG | 0.9971 |  |  | 0.0004 | 1922.727 | 532.833 | 9.472 | 22.301 |
| ClampedM | BroadG | 0.6732 |  |  | 0.0083 | 2.864 | 1.747 | 0.441 | 0.304 |
| ClampedM | AtoHZ | 0.9796 |  |  | 0.0025 | 122.117 | 42.169 | 6.362 | 6.603 |
| IsolationForest | Overall | 0.8467 | 0.8437 | 0.8496 |  | 30.864 | 3.209 | 4.909 | 8.955 |
| IsolationForest | NarrowG | 0.996 | 0.9955 | 0.9965 |  | 1153.846 | 428.571 | 9.131 | 20.696 |
| IsolationForest | BroadG | 0.5762 | 0.5696 | 0.5826 |  | 1.983 | 1.377 | 0.364 | 0.192 |
| IsolationForest | AtoHZ | 0.9678 | 0.9661 | 0.9697 |  | 64.935 | 22.659 | 5.231 | 5.977 |
| Mahalanobis | Overall | 0.8791 | 0.8763 | 0.882 |  | 51.724 | 4.982 | 5.251 | 2.025 |
| Mahalanobis | NarrowG | 0.9957 | 0.9949 | 0.9964 |  | 357.143 | 214.286 | 9.35 | 4.937 |
| Mahalanobis | BroadG | 0.6633 | 0.6573 | 0.6694 |  | 2.715 | 1.668 | 0.521 | 0.175 |
| Mahalanobis | AtoHZ | 0.9783 | 0.9768 | 0.9798 |  | 95.541 | 40.65 | 5.881 | 0.961 |
| L2 energy | Overall | 0.791 | 0.7874 | 0.7947 |  | 9.747 | 2.221 | 3.083 | 3.801 |
| L2 energy | NarrowG | 0.9734 | 0.9719 | 0.975 |  | 119.048 | 32.328 | 6.338 | 9.192 |
| L2 energy | BroadG | 0.5205 | 0.5141 | 0.527 |  | 1.664 | 1.204 | 0.301 | 0.137 |
| L2 energy | AtoHZ | 0.8789 | 0.875 | 0.8832 |  | 14.808 | 5.789 | 2.609 | 2.074 |
| Max|z| (one-liner) | Overall | 0.7191 | 0.7148 | 0.7234 |  | 3.773 | 1.854 | 1.105 | 0.941 |
| Max|z| (one-liner) | NarrowG | 0.6826 | 0.6761 | 0.6884 |  | 3.33 | 1.471 | 1.399 | 1.305 |
| Max|z| (one-liner) | BroadG | 0.6673 | 0.6614 | 0.6733 |  | 2.775 | 1.756 | 0.267 | 0.143 |
| Max|z| (one-liner) | AtoHZ | 0.8075 | 0.8025 | 0.8123 |  | 7.25 | 2.843 | 1.649 | 1.375 |

## Paired bootstrap tests (Overall)

| comparison | delta_auroc | ci_lo | ci_hi | significant |
|---|---|---|---|---|
| FSVAE - QSVAE | 0.0473 | 0.0446 | 0.0502 | yes |
| IsolationForest - QSVAE | 0.0202 | 0.0192 | 0.0212 | yes |
