# QSVAE — quantum-inspired spiking anomaly detection at the LHC

Code and results for:

> **A quantum-inspired spiking variational autoencoder for robust anomaly detection at the LHC**
> Dean Brand, Donovan Slabbert, Chanelle Matadah Manfouo, Francesco Petruccione (2026)

The QSVAE is a fully spiking variational autoencoder whose neuron is the
quantum-inspired leaky integrate-and-fire (QLIF) model of
[Brand & Petruccione (npj QI 10, 125, 2024)](https://doi.org/10.1038/s41534-024-00921-x),
upgraded here to a differentiable, BPTT-trainable map. The paper benchmarks it — against
classical, deep, spiking, quantum-kernel, and quantum-autoencoder detectors — on the
dijet event latents of
[Belis et al. (Commun. Phys. 7, 334, 2024)](https://doi.org/10.1038/s42005-024-01811-6),
and traces the QSVAE's distinctive noise robustness and training stability to its
sin² membrane dynamics through a ladder of classical ablation neurons.

This repository is self-contained: the model, every baseline, every experiment driver,
and the derived run artifacts (metrics, aggregates, configs, training logs) used by
the figure and table generators. The registry below distinguishes generated outputs
from manually authored figures and tables.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12. An NVIDIA GPU (CUDA 12.8
wheels) accelerates training; CPU works but is slow. Figures render with LaTeX fonts if
a LaTeX toolchain is on PATH, otherwise they fall back to matplotlib mathtext.

```bash
uv sync
```

## Data

The dataset is the public autoencoder-latent release of Belis et al.
([Zenodo 7673769](https://doi.org/10.5281/zenodo.7673769), ~1.8 GB). Fetch and unpack it
into `data/` (per-dimension subfolders `l4/ l8/ l16/ l32/`):

```bash
uv run python -m qsvae.hep_fetch
```

## Quick start

A two-epoch smoke run of the full train → evaluate pipeline:

```bash
uv run qsvae train --name smoke --input-mode features --epochs 2 --hep-max-normal 2000 --hep-max-test 4000
```

Each run writes `runs/<name>/` with `config.json`, `training_log.csv`, checkpoints, and
`results/` (per-sample scores, AUROC/AUPRC and low-FPR metrics per signal, tables,
plots).

## Reproducing the paper

The curated derived artifacts under `runs/` let the following scripts regenerate
the numerical figures and supplementary tables S3–S8 without retraining:

```bash
uv run python make_reframe_figures.py     # main-text figs 2, 6, 7, 8, 9
uv run python make_paper_figures.py       # main-text figs 3, 4, 5, 10 + QAE supplement panels
uv run python make_supplement_tables.py   # supplement tables S3–S8 → tables/
```

`paper_figures/FIGURES.md` maps each paper figure to its generator and inputs. Figure 1
is a manually authored TikZ schematic with transcribed numerical values; its source,
PDF and PNG are included as `paper_figures/fig_feature.*`. Rebuild it with
`cd paper_figures` then `pdflatex fig_feature.tex` (requires a LaTeX toolchain).
Main-text Table 1 is transcribed from `runs/hep_comparison_l16/comparison.csv`.
Supplementary tables S1, S2 and the final noise-search table are authored in the
manuscript, outside this software repository.

### Full experiment pipeline

Each PowerShell driver is a thin, resumable sequence of CLI calls (`pwsh -File <driver>`;
on Linux, run the underlying commands directly). Together they produced every run
directory in `runs/`:

| Driver | Produces |
|---|---|
| `run_hep.ps1` | FSVAE (LIF) + QSVAE (QLIF), 5 seeds, one latent dim → `runs/hep_{fsvae,qsvae}[_l<d>]_s*` + `runs/hep_multiseed*` |
| `run_hep_lsweep.ps1` | the ℓ = 4/32 ends of the dimension sweep |
| `run_hep_n600.ps1` | matched-scale arm (N_train ≈ 600) → `runs/hep_n600_multiseed_l*` |
| `run_hep_complete.ps1` | classical baselines (`qsvae.hep_gate`), quantum kernel + clustering (`qsvae.quantum_baselines`), all-methods isotropic robustness, cross-method aggregation |
| `run_hep_param_sweeps.ps1` | quantum-kernel circuit-depth sweep → `runs/hep_quantum_l8_reps*` |
| `run_hep_qae.ps1` | persistent + bottleneck quantum autoencoders with RX-angle/`arccos` readout → `runs/hep_qae_v2_l*` and `runs/hep_robustness_qae_v2` |
| `run_hep_hybridqae.ps1` | hybrid quantum–classical autoencoder → `runs/hep_hybridqae_l*` |
| `run_e4.ps1`, `run_e4_matched.ps1` | bounded-classical (`clamped`) ablation + firing-matched control |
| `run_e5_smoothsat.ps1`, `run_e8_smoothsat2.ps1` | smooth-saturating ablation (+ gain variants) |
| `run_e6_fsvae_reg.ps1` | FSVAE weight-decay regularisation controls |
| `run_e7_bnsweep.ps1` | clamped `bn_scale` sweep (the paper's `bn_scale` is the `--qlif-bn-scale` flag) |
| `run_periodic.ps1` | periodic-membrane control (sin² with external leak) |
| `run_evalprobes.ps1` | eval-only probes over trained runs: fair-noise sweep, sensitivity control, score statistics, mechanism + stress probes |

For pQAE and bQAE, native tanh latents are affinely mapped from `[-1, 1]` to
RX angles in `[0, pi]`; measured Pauli-Z expectations are reconstructed with
`arccos(clamp(<Z>))`, and anomaly scores are angle-space reconstruction MSE.
The runner saves per-seed parameters, losses, raw event scores, selections,
clipping audits, and provenance.
The export-path and generation-source hashes are reconciled in
`runs/hep_robustness_qae_v2/PROVENANCE.md`; the raw run artifacts remain unmodified.

Fair-noise robustness is re-scored from trained runs by
`python -m qsvae.hep_robustness_all --whiten`: the ablation-tagged sweeps
(`_whiten_e5` … `_whiten_e9`) run inside the E5–E9 drivers, and `run_evalprobes.ps1`
runs the untagged sweep plus the sensitivity control and the score/mechanism/stress
probes.

The neuron is selected with `--neuron {lif,qlif,clamped,smoothsat,periodic}`: `lif` is
the FSVAE of Kamata et al. (AAAI 2022), `qlif` the QSVAE, and the other three are the
classical ablation controls from the paper.

### What is (and is not) in `runs/`

Shipped: every aggregate, metric table, resolved `config.json`, and per-epoch
`training_log.csv` the analysis and figure scripts read, together with the
QAE raw event scores and completion manifests (~10 MB). Excluded for size:
model checkpoints (`*.pth`, ~1.2 GB) and per-sample score files (`scores_test.csv`,
~1.4 GB); `hep_score_stats.py`, `mechanism_probe.py` and `hep_stress_probes.py` need
those, but their outputs (`runs/hep_score_stats`, `runs/hep_mechanism`,
`runs/hep_stress_probes`) are shipped.

To retrain anything from scratch, first move or delete the corresponding shipped
`runs/<name>` directories: the drivers treat an existing `results/metrics_overall.csv`
as "run complete" and will skip it (that is what lets the shipped tree regenerate
figures without retraining).

A naming convention inherited from the run history: ℓ = 16 run directories are untagged
(`hep_fsvae_s0`), other dimensions carry a suffix (`hep_fsvae_l8_s0`).

### Saved checkpoints and event scores

The accompanying Zenodo files `QSVAE-1.0.1-saved-runs-01.zip` through
`QSVAE-1.0.1-saved-runs-47.zip` supply 248 saved spiking-model checkpoints and
124 `scores_test.csv` files from 124 released runs. Extract the software ZIP and
all saved-run ZIPs into the same parent directory: they share the top-level
`QSVAE-1.0.1/` folder, placing the supplemental files into the existing `runs/` tree.
Each saved-run ZIP contains a numbered `SAVED_RUNS_MANIFEST_*.json` recording
its files' SHA-256 values and the training logs and metrics used to match them
to the released runs. The QAE event scores, parameters
and completion manifests are already in the software ZIP. The original input dataset
remains a separate download from Belis et al. This archive contains saved scores for
the spiking and QAE runs; other baseline event scores can be regenerated with the
supplied drivers.

## Layout

```
src/qsvae/            the package: QLIF neuron (alpha.py), spiking layers + neuron zoo
                      (models/), FSVAE/QSVAE (models/fsvae.py), HEP data adapter +
                      fetcher, evaluation, robustness/sensitivity probes, quantum and
                      quantum-autoencoder baselines
run_*.ps1             experiment drivers (exact configurations used for the paper)
aggregate_*.py        multi-seed and cross-method aggregation
make_*_figures.py     paper figures        make_supplement_tables.py   supplement tables
runs/                 curated derived artifacts (see above)
tables/               supplement tables emitted by make_supplement_tables.py
paper_figures/        the main-text and supplementary figures + provenance registry
```

## Citation

See `CITATION.cff`. Please cite both the paper above and, for the dataset, Belis et al.
(2024).

Software archive (version 1.0.1): [10.5281/zenodo.24460595](https://doi.org/10.5281/zenodo.24460595).

## License

MIT — see `LICENSE`.
The spiking layers and autoregressive latent components derive from
[FullySpikingVAE](https://github.com/kamata1729/FullySpikingVAE) (Kamata et al., AAAI
2022); the upstream MIT copyright notice is retained in `LICENSE`.
