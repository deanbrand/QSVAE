# QLIF robustness-to-input-noise probe (Overall AUROC, mean±std over seeds)

Same noised test inputs scored by FSVAE and QSVAE. `retention` = AUROC(σ)/AUROC(0). A more robust (regularised) model retains more. Caveat: QLIF's higher recon floor can flatten its curve trivially, so retention is the fair lens — read both columns.

## ℓ=16

| σ | FSVAE AUROC | FSVAE ret. | QSVAE AUROC | QSVAE ret. |
|---|---|---|---|---|
| 0.00 | 0.870 ± 0.007 | 1.00 | 0.831 ± 0.001 | 1.00 |
| 0.05 | 0.866 ± 0.005 | 1.00 | 0.831 ± 0.001 | 1.00 |
| 0.10 | 0.849 ± 0.007 | 0.98 | 0.829 ± 0.001 | 1.00 |
| 0.15 | 0.818 ± 0.014 | 0.94 | 0.824 ± 0.001 | 0.99 |
| 0.20 | 0.781 ± 0.017 | 0.90 | 0.817 ± 0.001 | 0.98 |
| 0.30 | 0.705 ± 0.021 | 0.81 | 0.803 ± 0.001 | 0.97 |

**At σ=0.3: FSVAE retains 0.81, QSVAE retains 0.97 → QSVAE more robust.**

## ℓ=8

| σ | FSVAE AUROC | FSVAE ret. | QSVAE AUROC | QSVAE ret. |
|---|---|---|---|---|
| 0.00 | 0.856 ± 0.003 | 1.00 | 0.842 ± 0.002 | 1.00 |
| 0.05 | 0.848 ± 0.002 | 0.99 | 0.839 ± 0.002 | 1.00 |
| 0.10 | 0.827 ± 0.003 | 0.97 | 0.837 ± 0.002 | 0.99 |
| 0.15 | 0.802 ± 0.002 | 0.94 | 0.829 ± 0.002 | 0.98 |
| 0.20 | 0.763 ± 0.005 | 0.89 | 0.813 ± 0.002 | 0.97 |
| 0.30 | 0.701 ± 0.006 | 0.82 | 0.784 ± 0.002 | 0.93 |

**At σ=0.3: FSVAE retains 0.82, QSVAE retains 0.93 → QSVAE more robust.**
