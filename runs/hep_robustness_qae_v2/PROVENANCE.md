# QAE run provenance

These runs were generated in the integration workspace and then copied into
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

The hashes above identify earlier source snapshots. The release source at version
1.0.1 has the following SHA-256 values after CRLF-to-LF normalisation:

- `src/qsvae/qae_baselines.py`:
  `dbbb52c3525729b44d0ca65a50d9ca05953053ab033a0e9b68e11040c96cf697`.
- `src/qsvae/hep_robustness_all.py`:
  `92e16de1daf3a2e01cde86283dd7a1a8d8eac33b95b631abec271b5d16104e2a`.

The differences from the earlier snapshots are module documentation and comments;
executable code and saved run artifacts are unchanged.

All twelve per-fit completion manifests validate, and all 54 clean and robustness
AUROCs recompute exactly from the released event-level scores.
