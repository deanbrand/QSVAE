# COMPLETE THE COMPARATIVE SUITE — fill every gap to a full method x dim x noise picture.
#  (1) classical (gate: iForest/kNN/LOF/ECOD/HBOS/DeepSVDD/AE + simple) and quantum baselines at the
#      missing latent dims l=4, 32 (we only had 8, 16). At l=4 the 4-qubit kernel runs; at l=32 the
#      kernel auto-skips (2^32 statevector infeasible) and clustering+RBF run.
#  (2) rebuild the unified comparison table + the figures for ALL 4 dims.
#  (3) robustness for ALL method families x all dims x noise sigma (not just the spiking pair).
# GPU (gate PyOD deep methods + spiking robustness); RESUMABLE; ~1 h total. Run yourself.
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

foreach ($d in 4, 32) {
    if (-not (Test-Path "runs\hep_gate\precondition_l$d.csv")) {
        "=== gate (classical+PyOD) l=$d ==="; uv run python -m qsvae.hep_gate --latent-dim $d
    }
    if (-not (Test-Path "runs\hep_quantum_l$d\quantum_baselines.csv")) {
        "=== quantum l=$d ==="
        uv run python -m qsvae.quantum_baselines --latent-dim $d --seeds 0 1 2 3 4 `
            --ntrain 600 --ntest 720 --train-pool 1500 --max-normal 10000 --max-test 5000
    }
}
"=== rebuild unified comparison (all 4 dims) ==="
foreach ($d in 4, 8, 16, 32) { uv run python aggregate_hep_comparison.py --latent-dim $d }

"=== robustness: ALL methods x all dims x noise sigma ==="
uv run python -m qsvae.hep_robustness_all --dims 4 8 16 32 --seeds 0 1 2 3 4
"DONE hep complete-suite"
