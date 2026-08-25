# Quantum-autoencoder baselines (PQAE persistent + BQAE bottleneck) on the RAW HEP latents (no PCA),
# one qubit per latent feature so n = feature width = 2*l (consistent with every other method).
#   l=4 (8 input qubits): PQAE (8 qubits) + BQAE (15 qubits).
#   l=8 (16 input qubits): PQAE (16 qubits) only -- BQAE needs 31 qubits (statevector-infeasible).
# RX inputs use theta=(pi/2)(clip(z,-1,1)+1); Z expectations reconstruct with arccos. CPU statevector
# sim (default.qubit). 16-qubit l=8 PQAE is slow (~hr); l=4 is quicker. Reduced epochs (20) vs the
# original 100 because of simulation cost. RUN IN THE FOREGROUND. RESUMABLE at the fit level.
#
# Two phases:
#   (A) clean comparison -> runs/hep_qae_v2_l{4,8}/ (legacy results remain untouched)
#   (B) robustness       -> runs/hep_robustness_qae_v2/, seeded from the legacy non-QAE rows
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

# (A) clean comparison: 3 seeds, 20 epochs, ntrain=400
foreach ($l in 4, 8) {
    $out = "runs\hep_qae_v2_l$l"
    "=== QAE comparison l=$l ==="
    uv run python -m qsvae.qae_baselines --latent-dim $l --seeds 0 1 2 `
        --ntrain 400 --ntest 720 --epochs 20 --batch 32 --max-normal 10000 --max-test 5000 --out $out
    uv run python aggregate_hep_comparison.py --latent-dim $l --out "runs\hep_comparison_v2_l$l"
}

# (B) noise robustness: train each QAE once (seed 0) on clean bkg, score the SAME noised test as every
# other method. The new output inherits every non-QAE row from the legacy comparison.
"=== QAE robustness (l=4 PQAE+BQAE, l=8 PQAE; l=16,32 have no feasible QAE) ==="
uv run python -m qsvae.hep_robustness_all --qae-only --dims 4 8 `
    --tag _qae_v2 --base-csv runs/hep_robustness/robustness_all.csv

"DONE qae baselines + robustness"
