# Paper-2 precondition gate — learned vs simple (HEP AE latents)

Latent l=16 (width 32); background-train 25500; per-class test cap 15000. Best-AUROC method per signal; gate passes when LEARNED > SIMPLE.

| Signal | best LEARNED | best SIMPLE | gap | top method (kind) | gate |
|---|---|---|---|---|---|
| Overall | 0.891 | 0.791 | +0.100 | kNN (learned) | PASS |
| NarrowG | 0.998 | 0.973 | +0.024 | kNN (learned) | PASS |
| BroadG | 0.689 | 0.667 | +0.022 | kNN (learned) | PASS |
| AtoHZ | 0.987 | 0.879 | +0.108 | kNN (learned) | PASS |

**Per-signal passes:** 3/3. **Overall:** PASS — learned beats simple, Paper-2 precondition holds.