# Paper-2 precondition gate — learned vs simple (HEP AE latents)

Latent l=32 (width 64); background-train 25500; per-class test cap 15000. Best-AUROC method per signal; gate passes when LEARNED > SIMPLE.

| Signal | best LEARNED | best SIMPLE | gap | top method (kind) | gate |
|---|---|---|---|---|---|
| Overall | 0.881 | 0.833 | +0.048 | kNN (learned) | PASS |
| NarrowG | 0.997 | 0.950 | +0.047 | IsolationForest (learned) | PASS |
| BroadG | 0.671 | 0.652 | +0.020 | kNN (learned) | PASS |
| AtoHZ | 0.978 | 0.898 | +0.080 | LOF (learned) | PASS |

**Per-signal passes:** 3/3. **Overall:** PASS — learned beats simple, Paper-2 precondition holds.