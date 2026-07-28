# E7 -- clamp bn_scale sweep to POPULATE the accuracy-robustness frontier.
# The capstone "frontier" is currently three x-clustered points (FSVAE + Clamped dense 1.0 + Clamped
# matched 0.45). This trains the Clamped neuron at three more bn_scales (0.30, 0.60, 0.80) -> five clamp
# firing configurations spanning the frontier, so "no clamp reaches the robust corner at any firing rate"
# is supported by a populated curve rather than an extrapolation from two points.
#   bn_scale controls firing density (E4: bn 1.0 -> firing 0.36 dense; bn 0.45 -> 0.21 sparse).
#
# Run it YOURSELF (~2-2.5 h; resumable):  pwsh -File run_e7_bnsweep.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000
$MaxTest   = 15000
$Epochs    = 60
$LatentDim = 16
$seeds = 0, 1, 2
# variant tag -> bn_scale
$variants = [ordered]@{ "clampbn30" = 0.30; "clampbn60" = 0.60; "clampbn80" = 0.80 }

foreach ($tag in $variants.Keys) {
    $bn = $variants[$tag]
    foreach ($s in $seeds) {
        $run = "hep_${tag}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (clamped bn_scale=$bn seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron clamped --qlif-bn-scale $bn --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
}

uv run python aggregate_hep_seeds.py `
    --variants "hep_clampbn30:Clamp bn0.30" "hep_clampedm:Clamp bn0.45" "hep_clampbn60:Clamp bn0.60" `
               "hep_clampbn80:Clamp bn0.80" "hep_clamped:Clamp bn1.0" "hep_qsvae:QSVAE" `
    --seeds 0 1 2 --out-name "hep_e7_bnsweep"
"DONE E7 aggregate -> runs/hep_e7_bnsweep/"

# Fair-noise robustness across the full clamp firing sweep + QSVAE (3 seeds; eval-only).
uv run python -m qsvae.hep_robustness_all --dims 16 --whiten --skip-qae-hybrid `
    --seeds 0 1 2 --tag _whiten_e7 --spiking qsvae clamped clampedm clampbn30 clampbn60 clampbn80
"E7 COMPLETE -- runs/hep_e7_bnsweep/ (accuracy) + runs/hep_robustness_whiten_e7/ (robustness)."
