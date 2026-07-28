# Paper-2 precondition gate — learned vs simple (HEP AE latents)

Latent l=4 (width 8); background-train 25500; per-class test cap 15000. Best-AUROC method per signal; gate passes when LEARNED > SIMPLE.

| Signal | best LEARNED | best SIMPLE | gap | top method (kind) | gate |
|---|---|---|---|---|---|
| Overall | 0.867 | 0.516 | +0.351 | kNN (learned) | PASS |
| NarrowG | 0.995 | 0.712 | +0.284 | kNN (learned) | PASS |
| BroadG | 0.641 | 0.355 | +0.286 | kNN (learned) | PASS |
| AtoHZ | 0.965 | 0.481 | +0.484 | kNN (learned) | PASS |

**Per-signal passes:** 3/3. **Overall:** PASS — learned beats simple, Paper-2 precondition holds.