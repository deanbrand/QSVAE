# E6 -- FSVAE ordinary-regularisation sweep.
# The paper reads QLIF's higher reconstruction floor as a "dynamics-specific regulariser" behind its
# robustness. A skeptic asks: would ORDINARY regularisation of the classical FSVAE move it toward the same
# robust corner? All runs so far fixed weight_decay=0.001. This sweeps the FSVAE's weight decay upward
# (0.01, 0.03, 0.1) at l=16, 3 seeds each, then scores clean accuracy + FAIR-noise robustness.
#   - If no regularised FSVAE reaches the QSVAE's robust corner => the "distinctive" claim is strengthened.
#   - If one does => soften to "one route among several" and report it.
# (Weight decay is the cleanest ordinary-regularisation axis; the ELBO MMD weight --distance-weight is an
#  alternative knob if a second axis is wanted.)
#
# Run it YOURSELF (~1.5-2 h; resumable):  pwsh -File run_e6_fsvae_reg.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000
$MaxTest   = 15000
$Epochs    = 60
$LatentDim = 16
$seeds = 0, 1, 2
# variant tag -> weight_decay
$variants = [ordered]@{ "fsvaeR1" = 0.01; "fsvaeR2" = 0.03; "fsvaeR3" = 0.1 }

foreach ($tag in $variants.Keys) {
    $wd = $variants[$tag]
    foreach ($s in $seeds) {
        $run = "hep_${tag}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (FSVAE weight_decay=$wd seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron lif --weight-decay $wd --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
}

uv run python aggregate_hep_seeds.py `
    --variants "hep_fsvae:FSVAE (wd=1e-3)" "hep_fsvaeR1:FSVAE (wd=1e-2)" "hep_fsvaeR2:FSVAE (wd=3e-2)" `
               "hep_fsvaeR3:FSVAE (wd=1e-1)" "hep_qsvae:QSVAE" `
    --seeds 0 1 2 --out-name "hep_e6_fsvae_reg"
"DONE E6 aggregate -> runs/hep_e6_fsvae_reg/"

# Fair-noise robustness for the regularised FSVAEs vs the QSVAE (3 seeds; eval-only).
uv run python -m qsvae.hep_robustness_all --dims 16 --whiten --skip-qae-hybrid `
    --seeds 0 1 2 --tag _whiten_e6 --spiking fsvae fsvaeR1 fsvaeR2 fsvaeR3 qsvae
"E6 COMPLETE -- runs/hep_e6_fsvae_reg/ (accuracy) + runs/hep_robustness_whiten_e6/ (robustness)."
