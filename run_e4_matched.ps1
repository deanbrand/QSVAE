# E4 firing-matched control -- isolates the QLIF dynamics from firing density in the robustness attribution.
# Trains the Clamped neuron at --qlif-bn-scale $BN (chosen so its trained firing matches the QSVAE's ~0.22),
# 5 seeds x {l=16, l=8}; then a 4-way accuracy+stability aggregate and a 4-way FAIR-noise robustness run.
# If Clamped(matched) stays BELOW QSVAE on robustness => QSVAE robustness is genuinely QLIF-specific (not
# firing density). If it rises to ~QSVAE => the robustness was mostly boundedness + sparse firing.
#
# Run it YOURSELF (long job, ~3-4 h; resumable):  pwsh -File run_e4_matched.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$BN = 0.45   # firing-matched: bn_scale 0.45 -> trained firing 0.213 ~= QSVAE 0.225 (from the finder)
$MaxNormal = 15000
$MaxTest   = 15000
$Epochs    = 60
$seeds = 0, 1, 2, 3, 4

foreach ($LatentDim in 16, 8) {
    $suffix = if ($LatentDim -eq 16) { "" } else { "_l$LatentDim" }
    foreach ($s in $seeds) {
        $run = "hep_clampedm${suffix}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (clamped bn_scale=$BN seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron clamped --qlif-bn-scale $BN --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae${suffix}:FSVAE" "hep_qsvae${suffix}:QSVAE" "hep_clamped${suffix}:Clamped" "hep_clampedm${suffix}:ClampedM" `
        --seeds 0 1 2 3 4 --out-name "hep_e4m_l$LatentDim"
    "DONE E4-matched aggregate l=$LatentDim -> runs/hep_e4m_l$LatentDim/"
}

# 4-way fair-noise robustness (adds the firing-matched clamped); eval-only.
uv run python -m qsvae.hep_robustness_all --dims 16 8 --whiten --skip-qae-hybrid `
    --tag _whiten_e4m --spiking fsvae qsvae clamped clampedm
"E4-matched COMPLETE -- runs/hep_e4m_l{16,8}/ (accuracy+stability) + runs/hep_robustness_whiten_e4m/ (robustness)."
