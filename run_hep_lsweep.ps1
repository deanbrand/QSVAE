# Complete the latent-dim sweep: l=4 and l=32 (l=8,16 via run_hep.ps1), 5 seeds x {FSVAE,QSVAE}.
# WHY: QLIF is a stronger REGULARISER. Predictions to test across l:
#   - its STABILITY edge should GROW with l (FSVAE destabilises on the bigger problem; at l=8 there was
#     no edge, at l=16 it was ~4x -> l=32 should be larger; l=4 should show none).
#   - its ACCURACY gap vs FSVAE may SHRINK at small l (l=4: tiny problem within QLIF's capacity -> it
#     could MATCH FSVAE) and grow at large l.
# So this maps WHERE QLIF is a free drop-in (low l) vs a stability-for-accuracy trade (high l).
# RESUMABLE. Run yourself:  pwsh -File run_hep_lsweep.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"
$MaxNormal = 15000; $MaxTest = 15000; $Epochs = 60
$seeds = 0, 1, 2, 3, 4
$dims = 4, 32
$variants = @(@{ name = "hep_fsvae"; neuron = "lif" }, @{ name = "hep_qsvae"; neuron = "qlif" })
foreach ($d in $dims) {
    New-Item -ItemType Directory -Force "runs\hep_multiseed_l$d" | Out-Null
    foreach ($v in $variants) {
        foreach ($s in $seeds) {
            $run = "$($v.name)_l$($d)_s$s"
            if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run"; continue }
            "=== $run (neuron=$($v.neuron) l=$d seed=$s) ==="
            uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $d `
                --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
                --neuron $($v.neuron) --name $run --epochs $Epochs --seed $s --no-eval-after
            uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
        }
    }
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae_l$($d):FSVAE" "hep_qsvae_l$($d):QSVAE" `
        --seeds 0 1 2 3 4 --out-name "hep_multiseed_l$d"
}
"DONE hep l-sweep (l=4, l=32)"
