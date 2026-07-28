# E4 -- bounded-classical-activation ablation.
#
# Trains the CLAMPED neuron (QLIF's bounded [0,1] membrane + same threshold/leak, but ordinary linear
# leaky integration with a hard clamp INSTEAD of the quantum-inspired sin^2 rotation) for 5 seeds x
# {l=16, l=8}, then aggregates a 3-way accuracy + across-seed STABILITY comparison against the existing
# FSVAE (lif) and QSVAE (qlif) runs. This is the decisive test of whether the QSVAE's training stability
# (and, with the follow-up robustness pass, its noise robustness) comes from membrane BOUNDEDNESS per se
# or specifically from the QLIF dynamics -- i.e. whether the "quantum-inspired" label is load-bearing.
#
# Long job (~3-4 h for 10 trainings); run in a terminal:
#     pwsh -File run_e4.ps1
# RESUMABLE: a run whose results/metrics_overall.csv exists is skipped. Requires the data fetched
# (data/l8/ and data/l16/ via `uv run python -m qsvae.hep_fetch`). Names match hep_robustness._run_dir so the trained
# clamped models are loadable by the follow-up robustness/sensitivity passes.
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000   # match the FSVAE/QSVAE runs for a fair comparison
$MaxTest   = 15000
$Epochs    = 60
$seeds = 0, 1, 2, 3, 4

foreach ($LatentDim in 16, 8) {
    # run-name convention matches hep_robustness._run_dir: l=16 is UNTAGGED, other dims carry _l<dim>
    $suffix = if ($LatentDim -eq 16) { "" } else { "_l$LatentDim" }
    foreach ($s in $seeds) {
        $run = "hep_clamped${suffix}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (neuron=clamped seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron clamped --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
    # 3-way aggregate: FSVAE (lif) vs QSVAE (qlif) vs Clamped (bounded-classical)
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae${suffix}:FSVAE" "hep_qsvae${suffix}:QSVAE" "hep_clamped${suffix}:Clamped" `
        --seeds 0 1 2 3 4 --out-name "hep_e4_l$LatentDim"
    "DONE E4 aggregate l=$LatentDim -> runs/hep_e4_l$LatentDim/"
}
"E4 COMPLETE -- see runs/hep_e4_l16/ and runs/hep_e4_l8/ (accuracy + across-seed stability, 3-way)."
