# The quantum-circuit axes Belis et al. headlined but the main runs sampled at a single point.
#   - reps L in {1..8}: data-reuploading depth / entanglement capability ('advantage grows with L+qubits',
#     Belis Fig 4) — we only ran L=3.
#   - N_train in {10,100,600,6000}: the small-training-set quantum behaviour (paper used these).
# At l=8 (8 qubits, cheap statevector). CPU; RESUMABLE. Run yourself (~30 min).
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

"=== reps (circuit depth L) sweep at l=8, N_train=600 ==="
foreach ($L in 1, 2, 3, 4, 6, 8) {
    if (Test-Path "runs\hep_quantum_l8_reps$L\quantum_baselines.csv") { "skip reps=$L"; continue }
    uv run python -m qsvae.quantum_baselines --latent-dim 8 --reps $L --seeds 0 1 2 3 4 `
        --max-normal 20000 --max-test 5000 --out "runs\hep_quantum_l8_reps$L"
}
"=== N_train sweep at l=8, reps=3 ==="
foreach ($N in 10, 100, 600, 6000) {
    if (Test-Path "runs\hep_quantum_l8_ntr$N\quantum_baselines.csv") { "skip ntrain=$N"; continue }
    uv run python -m qsvae.quantum_baselines --latent-dim 8 --ntrain $N --train-pool 13000 `
        --max-normal 20000 --max-test 5000 --seeds 0 1 2 3 4 --out "runs\hep_quantum_l8_ntr$N"
}
"DONE quantum param sweeps"
