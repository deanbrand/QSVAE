# E8 -- close the smooth-saturating-control flank.
# The E5 SmoothSat used gain g=4 (max slope g/4 = 1, TWICE the QLIF bound |dalpha/dtheta| <= 1/2) and fired
# dense (0.37 vs QSVAE 0.23) -- so the saturation refutation could rest on one unlucky gain and
# an uncrossed saturation x firing axis. Two new variants close it:
#   smoothsat2   g=2 (max slope 1/2, SLOPE-MATCHED to the QLIF bound), bn_scale 1.0
#   smoothsatm   g=4, bn_scale 0.45 (FIRING-matched toward the QSVAE's ~0.23, mirroring ClampedM)
# 3 seeds each at l=16, then a fair-noise robustness pass over the full extended family.
#   - If both stay in the classical band => the sin^2 attribution survives its last flank.
#   - If either approaches the QSVAE corner => the claim must be softened to smooth saturation at the
#     right slope/firing; report honestly either way.
#
# Run it YOURSELF (~2.5-3 h; resumable):  pwsh -File run_e8_smoothsat2.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000
$MaxTest   = 15000
$Epochs    = 60
$LatentDim = 16
$seeds = 0, 1, 2
# tag -> @(gain, bn_scale)
$variants = [ordered]@{ "smoothsat2" = @(2.0, 1.0); "smoothsatm" = @(4.0, 0.45) }

foreach ($tag in $variants.Keys) {
    $g  = $variants[$tag][0]
    $bn = $variants[$tag][1]
    foreach ($s in $seeds) {
        $run = "hep_${tag}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (smoothsat gain=$g bn_scale=$bn seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron smoothsat --smoothsat-gain $g --qlif-bn-scale $bn `
            --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
}

uv run python aggregate_hep_seeds.py `
    --variants "hep_qsvae:QSVAE" "hep_smoothsat:SmoothSat g4" "hep_smoothsat2:SmoothSat g2" `
               "hep_smoothsatm:SmoothSat g4 matched" "hep_clamped:Clamped" `
    --seeds 0 1 2 --out-name "hep_e8_smoothsat2"
"DONE E8 aggregate -> runs/hep_e8_smoothsat2/"

# Fair-noise robustness over the extended smooth-saturating family (3 seeds; eval-only).
uv run python -m qsvae.hep_robustness_all --dims 16 --whiten --skip-qae-hybrid `
    --seeds 0 1 2 --tag _whiten_e8 --spiking qsvae smoothsat smoothsat2 smoothsatm clamped
"E8 COMPLETE -- runs/hep_e8_smoothsat2/ (accuracy) + runs/hep_robustness_whiten_e8/ (robustness)."
