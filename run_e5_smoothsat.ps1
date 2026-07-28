# E5 -- smooth-saturating classical control.
# The Clamped control is bounded but LOCALLY LINEAR (flat only at the rails). The paper's conjectured
# mechanism (vanishing membrane derivative near saturation) would be reproduced by ANY smooth saturating
# nonlinearity, so a hard clamp does not isolate sin^2 from generic saturation. The SmoothSat neuron is a
# bounded [0,1] LOGISTIC-saturating classical neuron -- same threshold/leak as QLIF, derivative vanishing at
# both bounds, but monotone and NON-periodic (unlike sin^2). Trains it 5 seeds x {l=16, l=8}, then a
# 5-way accuracy+stability aggregate and a 5-way FAIR-noise robustness run.
#   - If the QSVAE still leads SmoothSat on robustness => the effect is specific to the sin^2 dynamics.
#   - If SmoothSat matches the QSVAE => the effect is generic smooth saturation, not sin^2 (reframe needed).
#
# Run it YOURSELF (long job, ~3-4 h; resumable -- re-run to continue):  pwsh -File run_e5_smoothsat.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000
$MaxTest   = 15000
$Epochs    = 60
$seeds = 0, 1, 2, 3, 4

foreach ($LatentDim in 16, 8) {
    $suffix = if ($LatentDim -eq 16) { "" } else { "_l$LatentDim" }
    foreach ($s in $seeds) {
        $run = "hep_smoothsat${suffix}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (smoothsat seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron smoothsat --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae${suffix}:FSVAE" "hep_qsvae${suffix}:QSVAE" "hep_clamped${suffix}:Clamped" `
                   "hep_clampedm${suffix}:ClampedM" "hep_smoothsat${suffix}:SmoothSat" `
        --seeds 0 1 2 3 4 --out-name "hep_e5_l$LatentDim"
    "DONE E5 aggregate l=$LatentDim -> runs/hep_e5_l$LatentDim/"
}

# 5-way fair-noise robustness (adds SmoothSat); eval-only.
uv run python -m qsvae.hep_robustness_all --dims 16 8 --whiten --skip-qae-hybrid `
    --tag _whiten_e5 --spiking fsvae qsvae clamped clampedm smoothsat
"E5 COMPLETE -- runs/hep_e5_l{16,8}/ (accuracy+stability) + runs/hep_robustness_whiten_e5/ (robustness)."
