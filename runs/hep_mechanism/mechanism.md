# Mechanism + firing probe (l=16)

`firing` = mean spiking-layer rate (3 seeds); `sensitivity` = mean |dscore| per geometry-respecting input perturbation at sigma=0.05, normalised by the clean score std (lower = scores more decoupled from input).

| method | firing_mean | firing_std | sensitivity_mean | sensitivity_std | n_seeds |
|---|---|---|---|---|---|
| FSVAE | 0.2902 | 0.0015 | 0.6241 | 0.0016 | 3 |
| QSVAE | 0.2275 | 0.0033 | 0.1727 | 0.0032 | 3 |
| Clamped | 0.3686 | 0.0022 | 0.625 | 0.0319 | 3 |
| ClampedM | 0.1945 | 0.0014 | 0.6889 | 0.0145 | 3 |
| SmoothSat | 0.3737 | 0.0023 | 0.6274 | 0.0343 | 3 |
