# E9 -- periodic classical control (the decisive positive control).
# The paper's surviving-mechanism hypothesis is that BOTH the periodicity of sin^2 (a strong drive folds
# back past pi) AND the placement of the T1 leak INSIDE the rotation angle are the operative ingredients.
# The Periodic neuron keeps QLIF's sin^2 memory rotation but moves the leak OUT of the angle: the memory
# angle is reconstructed LEAK-FREE (phi = 2 arcsin(sqrt(mem))), rotated by the drive, then damped
# externally -- mem' = lambda * sin^2((theta + phi)/2), vs QLIF's mem' = sin^2((theta + mu)/2) with
# mu = 2 arcsin(sqrt(lambda*mem)). So it is periodic but WITHOUT the rotation-embedded leak, isolating that
# ingredient from periodicity per se.
#   - If Periodic ~ QSVAE on robustness => periodicity ALONE suffices (the leak placement is not essential).
#   - If Periodic lands in the 0.74-0.85 retention band (below the QSVAE) => the rotation-embedded leak is
#     essential, i.e. BOTH ingredients are needed.
#
# Trains Periodic 5 seeds x {l=16, l=8}, then a 6-way accuracy+stability aggregate and a 6-way FAIR-noise
# robustness run. Long job (~3-4 h for 10 trainings). RESUMABLE: a run whose results/metrics_overall.csv exists is skipped, so a re-launch
# after an interruption continues.  Launch:  pwsh -File run_periodic.ps1
# Names match hep_robustness._run_dir (l=16 UNTAGGED, other dims carry _l<dim>) so the trained periodic
# models are loadable by the follow-up robustness/sensitivity (hep_stress_probes) passes.
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000   # match the FSVAE/QSVAE/Clamped/SmoothSat runs for a fair comparison
$MaxTest   = 15000
$Epochs    = 60
$seeds = 0, 1, 2, 3, 4

foreach ($LatentDim in 16, 8) {
    # run-name convention matches hep_robustness._run_dir: l=16 is UNTAGGED, other dims carry _l<dim>
    $suffix = if ($LatentDim -eq 16) { "" } else { "_l$LatentDim" }
    foreach ($s in $seeds) {
        $run = "hep_periodic${suffix}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (neuron=periodic seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron periodic --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
    # 6-way aggregate: FSVAE (lif) vs QSVAE (qlif) vs Clamped vs ClampedM vs SmoothSat vs Periodic.
    # NEW results dir runs/hep_e9_l<dim>/ (does NOT overwrite hep_e4*/hep_e5* -- versioned results).
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae${suffix}:FSVAE" "hep_qsvae${suffix}:QSVAE" "hep_clamped${suffix}:Clamped" `
                   "hep_clampedm${suffix}:ClampedM" "hep_smoothsat${suffix}:SmoothSat" "hep_periodic${suffix}:Periodic" `
        --seeds 0 1 2 3 4 --out-name "hep_e9_l$LatentDim"
    "DONE E9 aggregate l=$LatentDim -> runs/hep_e9_l$LatentDim/"
}

# 6-way fair-noise robustness (adds Periodic); eval-only. NEW dir runs/hep_robustness_whiten_e9/.
uv run python -m qsvae.hep_robustness_all --dims 16 8 --whiten --skip-qae-hybrid `
    --tag _whiten_e9 --spiking fsvae qsvae clamped clampedm smoothsat periodic
"E9 COMPLETE -- runs/hep_e9_l{16,8}/ (accuracy+stability) + runs/hep_robustness_whiten_e9/ (robustness)."
