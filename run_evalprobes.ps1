# Eval-only probes over TRAINED runs (they load checkpoints and per-sample scores, so run
# the training drivers first — the shipped runs/ carries only metrics/aggregates).
# Produces: runs/hep_robustness_whiten (fair-noise sweep, Fig. 6 right panel),
#           runs/hep_sensitivity (signal-attenuation control, Fig. 8),
#           runs/hep_score_stats (bootstrap CIs + low-FPR search metrics, Table S5),
#           runs/hep_mechanism (firing + input-to-score sensitivity, Table S6),
#           runs/hep_stress_probes (per-signal retention + probes, Tables S6, S7, S9).
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

"=== fair-noise robustness (geometry-respecting), spiking variants ==="
uv run python -m qsvae.hep_robustness_all --dims 16 8 --whiten --skip-qae-hybrid

"=== signal-attenuation sensitivity control ==="
uv run python -m qsvae.hep_sensitivity --dims 16 8

"=== score statistics (bootstrap CIs + search metrics) ==="
uv run python hep_score_stats.py

"=== mechanism + firing probe ==="
uv run python mechanism_probe.py

"=== stress probes (per-signal retention, sensitivity, gain) ==="
uv run python hep_stress_probes.py
