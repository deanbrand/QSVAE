# Matched-scale (N_train≈600) multi-seed arm: 5 seeds x {FSVAE,QSVAE} x {l8,l16}.
# Gives error bars on the spiking VAEs AT THE QUANTUM KERNEL'S OWN DATA SCALE (its Gram is N²-limited
# -> 600), so the FSVAE/QSVAE-vs-quantum comparison in the unified table is data-matched WITH CIs.
# RESUMABLE (skips runs whose metrics_overall.csv exists; seed-0 of each cell is already done).
# Each run ~2 min (600 samples, 60 ep).
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"
$seeds = 0, 1, 2, 3, 4
$dims = 8, 16
$variants = @(@{ name = "hep_fsvae"; neuron = "lif" }, @{ name = "hep_qsvae"; neuron = "qlif" })
foreach ($d in $dims) {
    foreach ($v in $variants) {
        foreach ($s in $seeds) {
            $run = "$($v.name)_l$($d)_n600_s$s"
            if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run"; continue }
            "=== $run (neuron=$($v.neuron) l=$d seed=$s) ==="
            uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $d `
                --hep-max-normal 700 --hep-max-test 5000 `
                --neuron $($v.neuron) --name $run --epochs 60 --seed $s --no-eval-after
            uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
        }
    }
    uv run python aggregate_hep_seeds.py `
        --variants "hep_fsvae_l$($d)_n600:FSVAE" "hep_qsvae_l$($d)_n600:QSVAE" `
        --seeds 0 1 2 3 4 --out-name "hep_n600_multiseed_l$d"
}
"DONE hep n600 multiseed"
