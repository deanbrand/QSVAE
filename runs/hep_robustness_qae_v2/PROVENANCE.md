# QAE correction provenance

The corrected runs were generated in the integration workspace and then copied into
this public, `qsvae`-namespaced repository without rewriting the raw artifacts.

- `runs/hep_qae_v2_l{4,8}/provenance.json` therefore records the generation path
  `src/fsvae_ad/qae_baselines.py`. After normalising line endings, that generation
  source and the released `src/qsvae/qae_baselines.py` have the same SHA-256:
  `ea2e2c6523e46d5edf4c696909b29acd5141291fc377e28f07df746a088b0a4e`.
- `qae_resolved_config.json` records the generation-time robustness-module SHA-256
  `2aa17283bab2365d5204cb51302bdffaf607d7a0482adda481da60d06244342e`.
  The released module has normalised SHA-256
  `90847903569c700d64cf91d0a76f63c31cd9025c5eda9ff46e3631e9c8ebe7c3`;
  the only changes are two prose-only comment cleanups. Executable code is identical.

All twelve per-fit completion manifests validate, and all 54 clean and robustness
AUROCs recompute exactly from the released event-level scores.
