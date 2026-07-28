# LHC new-physics AD: 5 seeds x {FSVAE (lif), QSVAE (qlif)} on the
# Belis/Wozniak AE latents (l=16, di-jet width 32). One-class on QCD background; each BSM
# signal (narrow/broad G->WW, A->HZ) scored separately. Headline = per-signal AUROC + the
# HEP 1/eps_b@eps_s + SIC; aggregated mean +/- std across seeds (the QSVAE stability claim).
#
# RESUMABLE: a run whose results/metrics_overall.csv exists is skipped, so a re-launch (after
# a reap/interruption) continues. Each eval uses --no-ad-suite (the PyOD strong-AD suite is
# seed-independent -> computed once by `qsvae`'s hep_gate, not per seed). The per-seed
# tables still carry iForest + Mahalanobis + the model-free latent stats for context.
#
# Long job (~3-4 h); run in a terminal:
#     pwsh -File run_hep.ps1
# Adjust the three knobs below to trade off runtime vs scale (defaults are generous: Belis et al.
# trained their quantum models on N_train<=6000; 15000 background is already ample).
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$MaxNormal = 15000   # background-train pool cap (->~12.7k train + 2.3k val)
$MaxTest   = 15000   # per-class test cap (background + EACH signal)
$Epochs    = 60      # spiking VAE converges fast on the 32-d latents (smoke hit AUROC 0.82 in 2)
$LatentDim = 16      # per-jet AE latent l in {4, 8, 16, 32}. Naming convention: l=16 runs are
                     # UNTAGGED (hep_{fsvae,qsvae}_s* -> runs/hep_multiseed/), other dims carry
                     # _l<dim>. Requires `uv run python -m qsvae.hep_fetch` first (l<dim>/ subdirs).

$suffix  = if ($LatentDim -eq 16) { "" } else { "_l$LatentDim" }
$OutName = if ($LatentDim -eq 16) { "hep_multiseed" } else { "hep_multiseed_l$LatentDim" }
New-Item -ItemType Directory -Force "runs\$OutName" | Out-Null
$seeds = 0, 1, 2, 3, 4
$variants = @(
    @{ name = "hep_fsvae"; neuron = "lif" },
    @{ name = "hep_qsvae"; neuron = "qlif" }
)
foreach ($v in $variants) {
    foreach ($s in $seeds) {
        $run = "$($v.name)${suffix}_s$s"
        if (Test-Path "runs\$run\results\metrics_overall.csv") { "skip $run (already done)"; continue }
        "=== train+eval $run  (neuron=$($v.neuron) seed=$s l=$LatentDim) ==="
        uv run qsvae train --dataset hep --input-mode features --hep-latent-dim $LatentDim `
            --hep-max-normal $MaxNormal --hep-max-test $MaxTest `
            --neuron $($v.neuron) --name $run --epochs $Epochs --seed $s --no-eval-after
        uv run qsvae eval --run-dir "runs\$run" --out-name results --no-ad-suite
    }
}

uv run python aggregate_hep_seeds.py `
    --variants "hep_fsvae${suffix}:FSVAE" "hep_qsvae${suffix}:QSVAE" `
    --seeds 0 1 2 3 4 --out-name $OutName
"DONE hep multiseed l=$LatentDim -> runs/$OutName/"
