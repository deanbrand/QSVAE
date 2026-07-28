# Hybrid quantum-classical autoencoder baselines (entangled + non-entangled) on the RAW HEP latents.
# A fixed-qubit (4) data-reuploading PQC encoder + classical MLP decoder. Because the qubit count is
# decoupled from the input width (the latent vector is chunked into re-uploading blocks), it is
# statevector-cheap at EVERY latent dim -- so this runs at l = 4, 8, 16, AND 32, both variants.
# CPU (lightning.qubit). ~4-11 s/epoch depending on l; the full sweep is ~50-70 min. RUN IN THE FOREGROUND.
# RESUMABLE (skips finished comparison dims).
#
# Two phases:
#   (A) clean-accuracy comparison -> runs/hep_hybridqae_l{4,8,16,32}/hybrid_qae_baselines.csv
#   (B) noise-robustness sweep    -> adds Hybrid-QAE rows to runs/hep_robustness/robustness_all.csv
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

# (A) clean comparison: both variants, 3 seeds, 30 epochs (early stopping), ntrain=400, 4 qubits.
foreach ($l in 4, 8, 16, 32) {
    if (Test-Path "runs\hep_hybridqae_l$l\hybrid_qae_baselines.csv") { "skip comparison l=$l (done)"; continue }
    "=== Hybrid QAE comparison l=$l ==="
    uv run python -m qsvae.hybrid_qae_baselines --latent-dim $l --seeds 0 1 2 `
        --epochs 30 --ntrain 400 --ntest 720 --max-normal 10000 --max-test 5000
}

# (B) noise robustness: train each variant once (seed 0) on clean bkg, score the SAME noised test as every
# other method. --hybrid-only preserves all existing rows and only (re)computes the Hybrid-QAE rows.
"=== Hybrid QAE robustness (all dims; 4 qubits is feasible everywhere) ==="
uv run python -m qsvae.hep_robustness_all --hybrid-only --dims 4 8 16 32

"DONE hybrid QAE baselines + robustness"
