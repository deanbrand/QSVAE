# Paper-2 precondition gate — learned vs simple (HEP AE latents)

Latent l=8 (width 16); background-train 25500; per-class test cap 15000. Best-AUROC method per signal; gate passes when LEARNED > SIMPLE.

| Signal | best LEARNED | best SIMPLE | gap | top method (kind) | gate |
|---|---|---|---|---|---|
| Overall | 0.892 | 0.866 | +0.026 | kNN (learned) | PASS |
| NarrowG | 0.998 | 0.984 | +0.014 | kNN (learned) | PASS |
| BroadG | 0.690 | 0.662 | +0.028 | kNN (learned) | PASS |
| AtoHZ | 0.987 | 0.951 | +0.036 | kNN (learned) | PASS |

**Per-signal passes:** 3/3. **Overall:** PASS — learned beats simple, Paper-2 precondition holds.