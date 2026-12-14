# paper_04 Workflow README

This directory contains the reproducible workflow for `paper_04`:

- *Comparing quantum error-correction decoders across software stacks: a replay
  protocol for surface-code and digitized GKP syndrome streams*

The decoder results in the manuscript were obtained with LiDMaS+ release 1.3.0.

Workflow root:

- `examples/paper_runs/paper_04/`

Outputs:

- `examples/paper_runs/paper_04/results/<run_name>/`

## Goal

Build decoder request streams for two code families, replay every stream through the
same LiDMaS+ decoders, and score each decoder against a hidden truth record.

- `surface`: repeated-round planar surface-code stabilizer circuits, simulated by
  PennyLane, Qiskit and Cirq, plus a classical LiDMaS+ reference
- `gkp`: repeated-round digitized GKP syndrome streams

Datasets per run:

| File | `surface` | `gkp` |
|---|---|---|
| `decoder_requests_lidmas_reference.ndjson` | classical reference sampler | nearest rounding |
| `decoder_requests_pennylane.ndjson` | PennyLane circuits | biased rounding |
| `decoder_requests_qiskit.ndjson` | Qiskit circuits | noisy readout |
| `decoder_requests_cirq.ndjson` | Cirq circuits | window threshold |

For `gkp` the four streams differ only in the rule that turns a continuous displacement
into a bit. These rules are written in Python and do not call PennyLane, Qiskit or Cirq;
the file names are kept for pipeline compatibility.

Each request file has a sidecar `truth_<dataset>.ndjson` with the hidden error of every
shot. The decoders never see it; it is used only for scoring.

Each stream is replayed through the same decoders with `lidmas --decoder_io_replay`.
The manuscript uses MWPM (exact blossom matching since release 1.3.0), union-find and
BP. `neural_mwpm` is also in the default decoder list and runs only if its model file
exists; it is not part of the manuscript.

## Repeated-Round Model

The generator implements planar surface-code geometry aligned with LiDMaS+:

- data qubits: `d*d + (d-1)*(d-1)`
- X checks: `d*(d-1)`
- Z checks: `d*(d-1)`
- one logical qubit, distance `d`

For each request line:

1. evolve a Pauli frame over multiple rounds using configurable data noise,
2. run framework-specific stabilizer extraction circuits for X and Z checks,
3. apply measurement noise,
4. emit detector-style events from round-to-round syndrome changes.

Default export is `Z` events only (`LIDMAS_P4_EMIT_X_EVENTS=0`, `LIDMAS_P4_EMIT_Z_EVENTS=1`) for robust replay across all decoders.

## Quick Start

```bash
./examples/paper_runs/paper_04/run_all.sh
```

By default, `run_all.sh` uses unified code-family analysis (`surface + gkp`) and writes the
canonical current-study outputs to:

- `examples/paper_runs/paper_04/results/03_analysis/`

Requirements: a built `build/lidmas`, Python 3 with NumPy, and Matplotlib for the
figures. Qiskit, Cirq and PennyLane are needed only for the three-stack surface streams;
without them the generator falls back to the classical sampler (see the `*_MODE`
controls). A strict three-stack run of the default configuration takes roughly half an
hour on a desktop machine.

## Manuscript tables and figures

The numbers and figures in the manuscript come from the scripts below, not from the
staged plots. All are run from the repository root.

- `scripts/score_main_matrix.py LIDMAS_BIN REPO_ROOT STREAM_DIR OUT_DIR`
  - Replays the `surface` and `gkp` streams in `STREAM_DIR` and writes the main matrix
    of logical error rates (`table_main.csv`) and paired-bootstrap differences
    (`table_deltas.csv`).
- `scripts/sweep_logical_error.py`
  - Distance and noise sweep of the logical error rate for both families.
- `scripts/make_fgcs_figures.py`
  - Draws the surface logical-error figure and the GKP digitization figure from the two
    tables above.
- `scripts/make_architecture_figure.py --out FILE`
  - Draws the study architecture figure (Fig. 1).
- `scripts/verify_three_stack.py --dir DIR`
  - Compares the PennyLane, Qiskit and Cirq surface streams with the reference line by
    line and writes `three_stack_identity.json`.

Committed results:

- `results/rerun_v1.3.0/`: main matrix, differences and sweep for release 1.3.0 and for
  the earlier engine `fd2623f`, with the exact commands in its README.
- `results/three_stack_verification/three_stack_identity.json`: 2000 of 2000 shots
  identical to the reference for each of the three stacks.

## Script Map

- `01_generate_comparison_requests.sh`
  - Generates request NDJSON from repeated-round stabilizer circuits.
  - Uses PennyLane/Qiskit/Cirq when available, with per-framework fallback.
- `02_replay_decoder_matrix.sh`
  - Replays all request datasets through selected decoders via `--decoder_io_replay`.
  - Writes NDJSON responses and replay manifest.
- `03_analyze_comparison.sh`
  - Builds replay matrix summary CSV/Markdown.
  - Computes source-vs-reference deltas for each decoder.
  - Scores each decoder against the truth sidecars (`table_logical_error_rate.csv`).
  - Exports a two-panel figure (`avg flip count`, `warning rate`) in PNG/PDF.
- `04_extended_analysis.sh`
  - Runs pre-decoder request-equivalence audit.
  - Runs bootstrap confidence-interval analysis for decoder metrics and source deltas.
  - Writes an extended-analysis summary Markdown.
  - Optionally triggers scaling sweeps.
- `05_scaling_sweep.sh` (optional)
  - Re-runs steps 01-03 over multiple shot counts.
  - Writes timing + metric stability summaries and a scaling figure.
- `06_journal_plots.sh`
  - Builds journal-facing diagnostics from existing outputs:
    - source-vs-reference delta forest (95% CI)
    - decoder rank stability (bootstrap)
    - correction-set agreement matrix (mean Jaccard)
    - runtime log-log fit (if scaling table is available)
- `07_parametric_sweeps.sh` (optional)
  - Runs reproducible parameter sweeps:
    - noise-rate x rounds grid
    - distance sweep (`d=3,5,7` by default)
  - Exports heatmap and distance-trend figures.
- `08_code_family_comparison.sh` (optional)
  - Runs two isolated sub-workflows (typically `surface` and `gkp`) under `03_analysis/runs/`.
  - Produces the canonical unified current-study analysis in `results/03_analysis/`.
  - Computes within-family decoder comparisons and normalized cross-family trends.

## Main Outputs

Everything under `results/` is ignored by git except the two committed folders named
above.

- `results/01_generate_comparison_requests/table_request_manifest.csv`
- `results/01_generate_comparison_requests/summary_generation.json`
- `results/02_replay_decoder_matrix/replay_manifest.csv`
- `results/03_analysis/runs/<family>/03_analysis/table_logical_error_rate.csv`
  (directly in `results/03_analysis/` in single-family mode)
- `results/03_analysis/table_replay_matrix.csv` (family-aware, unified)
- `results/03_analysis/table_source_vs_lidmas.csv` (family-aware, unified)
- `results/03_analysis/table_family_decoder_summary.csv`
- `results/03_analysis/table_family_delta_effects.csv`
- `results/03_analysis/table_cross_family_normalized.csv`
- `results/03_analysis/figure_source_vs_lidmas.png` (family-aware tradeoff)
- `results/03_analysis/figure_family_tradeoff.png`
- `results/03_analysis/figure_family_delta_forest.png`
- `results/03_analysis/figure_cross_family_normalized_trends.png`
- `results/03_analysis/summary_code_family_comparison.md`
- `results/04_extended_analysis/table_request_equivalence.csv`
- `results/04_extended_analysis/table_bootstrap_metrics.csv`
- `results/04_extended_analysis/table_bootstrap_source_vs_reference.csv`
- `results/04_extended_analysis/figure_request_equivalence.png`
- `results/04_extended_analysis/figure_bootstrap_ci.png`
- `results/04_extended_analysis/summary_extended_analysis.md`
- `results/05_scaling_sweep/` (only if `LIDMAS_P4_ENABLE_SCALING=1`)
  - `sweep_manifest.csv`
  - `table_scaling_sweep.csv`
  - `table_scaling_sweep_by_decoder.csv`
  - `figure_scaling_sweep.png`
- `results/06_journal_plots/`
  - `table_delta_forest.csv`
  - `table_rank_stability.csv`
  - `table_correction_agreement.csv`
  - `table_runtime_scaling_fit.csv` (if scaling summary is available)
  - `figure_delta_forest.png`
  - `figure_rank_stability.png`
  - `figure_correction_agreement.png`
  - `figure_runtime_scaling_fit.png` (if scaling summary is available)
- `results/07_parametric_sweeps/` (only if `LIDMAS_P4_ENABLE_PARAM_SWEEPS=1`)
  - `table_parametric_runs.csv`
  - `table_noise_rounds_decoder.csv`
  - `table_distance_sweep_decoder.csv`
  - `figure_noise_rounds_heatmap.png`
  - `figure_distance_sweep.png`
- `results/03_analysis/runs/` (per-family internal run artifacts used to build unified outputs)

## Controls

- `LIDMAS_P4_SHOTS` (default: `2000`)
- `LIDMAS_P4_CODE_FAMILY` (default: `surface`; choices: `surface`, `gkp`)
- `LIDMAS_P4_DISTANCE` (default: `5`)
- `LIDMAS_P4_ROUNDS` (default: `4`)
- `LIDMAS_P4_N_QUBITS` (default: `40`, compatibility field; the generator uses the derived geometry, 41 data qubits at `d=5`)
- `LIDMAS_P4_N_SYNDROME` (default: `20`, legacy field; ignored by geometry-based generator)
- `LIDMAS_P4_ERROR_RATE` (default: `0.008`)
- `LIDMAS_P4_SIGMA` (default: `0.18`)
- `LIDMAS_P4_SEED` (default: `20260409`)
- `LIDMAS_P4_EMIT_X_EVENTS` (default: `0`)
- `LIDMAS_P4_EMIT_Z_EVENTS` (default: `1`)
- `LIDMAS_P4_PENNYLANE_MODE`:
  - `auto` (default): use PennyLane if installed
  - `required`: fail if PennyLane is unavailable
  - `disabled`: fallback sampler
- `LIDMAS_P4_QISKIT_MODE`:
  - `auto` (default): use Qiskit if installed
  - `required`: fail if Qiskit is unavailable
  - `disabled`: fallback sampler
- `LIDMAS_P4_CIRQ_MODE`:
  - `auto` (default): use Cirq if installed
  - `required`: fail if Cirq is unavailable
  - `disabled`: fallback sampler
- `LIDMAS_P4_REFERENCE_DATASET` (default: `lidmas_reference`)
- `LIDMAS_P4_BOOTSTRAP` (default: `2000`)
- `LIDMAS_P4_BOOTSTRAP_SEED` (default: `20260409`)
- `LIDMAS_P4_ENABLE_SCALING` (default: `0`; set to `1` to run scaling sweeps)
- `LIDMAS_P4_SCALING_SHOTS` (default: `120,600,2400`)
- `LIDMAS_P4_RANK_BOOTSTRAP` (default: `4000`)
- `LIDMAS_P4_RANK_SEED` (default: `20260410`)
- `LIDMAS_P4_ENABLE_PARAM_SWEEPS` (default: `0`; set to `1` to run stage 07)
- `LIDMAS_P4_GRID_SHOTS` (default: `180`)
- `LIDMAS_P4_GRID_BASE_DISTANCE` (default: current `LIDMAS_P4_DISTANCE` or `5`)
- `LIDMAS_P4_GRID_NOISES` (default: `0.04,0.08,0.12`)
- `LIDMAS_P4_GRID_ROUNDS` (default: `2,4,6`)
- `LIDMAS_P4_GRID_DISTANCES` (default: `3,5,7`)
- `LIDMAS_P4_GRID_DISTANCE_ERROR_RATE` (default: current `LIDMAS_P4_ERROR_RATE` or `0.08`)
- `LIDMAS_P4_GRID_DISTANCE_ROUNDS` (default: current `LIDMAS_P4_ROUNDS` or `4`)
- `LIDMAS_P4_ENABLE_CODE_FAMILY` (default: `1`; unified current-study mode)
- `LIDMAS_P4_CODE_FAMILIES` (default: `surface,gkp`)
- `LIDMAS_P4_RESULTS_BASE` (optional root override for run outputs)
- `LIDMAS_DECODERS` (default: `mwpm,uf,bp,neural_mwpm`)
- `LIDMAS_NEURAL_MODEL` (optional path override)

## Example Commands

Strict three-framework run:

```bash
LIDMAS_P4_PENNYLANE_MODE=required \
LIDMAS_P4_QISKIT_MODE=required \
LIDMAS_P4_CIRQ_MODE=required \
./examples/paper_runs/paper_04/run_all.sh
```

Single-family GKP run:

```bash
LIDMAS_P4_CODE_FAMILY=gkp \
LIDMAS_DECODERS=mwpm,uf,bp \
./examples/paper_runs/paper_04/run_all.sh
```

Lightweight smoke run:

```bash
LIDMAS_P4_SHOTS=300 \
LIDMAS_P4_ROUNDS=3 \
LIDMAS_DECODERS=mwpm,uf,bp \
./examples/paper_runs/paper_04/run_all.sh
```

Extended run with scaling:

```bash
LIDMAS_P4_SHOTS=300 \
LIDMAS_P4_ROUNDS=3 \
LIDMAS_DECODERS=mwpm,uf,bp \
LIDMAS_P4_ENABLE_SCALING=1 \
LIDMAS_P4_SCALING_SHOTS=120,600,2400 \
./examples/paper_runs/paper_04/run_all.sh
```

Full journal plot pack (adds parameter sweeps):

```bash
LIDMAS_P4_SHOTS=300 \
LIDMAS_DECODERS=mwpm,uf,bp \
LIDMAS_P4_ENABLE_SCALING=1 \
LIDMAS_P4_ENABLE_PARAM_SWEEPS=1 \
LIDMAS_P4_SCALING_SHOTS=120,600,2400 \
LIDMAS_P4_GRID_SHOTS=180 \
./examples/paper_runs/paper_04/run_all.sh
```

Surface + GKP in-depth comparison (within-family + normalized cross-family trends):

```bash
LIDMAS_P4_SHOTS=240 \
LIDMAS_DECODERS=mwpm,uf,bp \
LIDMAS_P4_CODE_FAMILIES=surface,gkp \
./examples/paper_runs/paper_04/run_all.sh
```

Legacy single-family mode (disables unified family comparison):

```bash
LIDMAS_P4_ENABLE_CODE_FAMILY=0 \
LIDMAS_P4_CODE_FAMILY=surface \
LIDMAS_DECODERS=mwpm,uf,bp \
./examples/paper_runs/paper_04/run_all.sh
```
