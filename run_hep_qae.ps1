# Quantum-autoencoder baselines (PQAE persistent + BQAE bottleneck) on the RAW HEP latents (no PCA),
# one qubit per latent feature so n = feature width = 2*l (consistent with every other method).
#   l=4 (8 input qubits): PQAE (8 qubits) + BQAE (15 qubits).
#   l=8 (16 input qubits): PQAE (16 qubits) only -- BQAE needs 31 qubits (statevector-infeasible).
# CPU statevector sim (default.qubit). 16-qubit l=8 PQAE is slow (~hr); l=4 is quicker. Reduced epochs (20)
# vs the original 100 because of simulation cost. RUN IN THE FOREGROUND. RESUMABLE (skips finished steps).
#
# Two phases:
#   (A) clean-accuracy comparison  -> runs/hep_qae_l{4,8}/qae_baselines.csv   (l=4 already done; does l=8)
#   (B) noise-robustness sweep     -> adds PQAE/BQAE rows to runs/hep_robustness/robustness_all.csv
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

# (A) clean comparison: 3 seeds, 20 epochs, ntrain=400 (l=4 skipped if its CSV exists)
foreach ($l in 4, 8) {
    if (Test-Path "runs\hep_qae_l$l\qae_baselines.csv") { "skip comparison l=$l (done)"; continue }
    "=== QAE comparison l=$l ==="
    uv run python -m qsvae.qae_baselines --latent-dim $l --seeds 0 1 2 `
        --ntrain 400 --ntest 720 --epochs 20 --batch 32 --max-normal 10000 --max-test 5000
}

# (B) noise robustness: train each QAE once (seed 0) on clean bkg, score the SAME noised test as every
# other method. --qae-only preserves all existing non-QAE rows and only (re)computes the QAE rows.
"=== QAE robustness (l=4 PQAE+BQAE, l=8 PQAE; l=16,32 have no feasible QAE) ==="
uv run python -m qsvae.hep_robustness_all --qae-only --dims 4 8

"DONE qae baselines + robustness"
