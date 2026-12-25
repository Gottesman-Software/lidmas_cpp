# paper_02: decoder dependence of surface-code thresholds with native GKP digitization

Data and scripts for *Decoder Dependence in Surface-Code Threshold Estimation
with Native Gottesman-Kitaev-Preskill Digitization and Parallelized Sampling*
(D. D. K. Wayo, C. Onah, L. Goliatt, S. Groppe). The simulations use the surface
engine of LiDMaS+ 1.4.2.

## Data

Each row of `sweep.csv`, `ablation.csv` and `convergence.csv` is one independent
batch with its seed. At equal seed, distance and sweep value, all decoders see
the same noise samples, so whole batches can be resampled without losing the
pairing.

| File | Contents | Written by |
|---|---|---|
| `data/sweep.csv` | MWPM, UF and BP at d = 3–13, native GKP and Pauli noise, 20 batches per point | `scripts/campaign.py sweep` |
| `data/ablation.csv` | Gate, idle and loss strength varied one at a time, d = 5, σ = 0.40 and 0.50 | `scripts/campaign.py ablation` |
| `data/convergence.csv` | 20 runs at each of five trial budgets, d = 5, σ = 0.50 | `scripts/campaign.py convergence` |
| `data/threading.csv` | Threaded against serial sampling, speedups, time per decoder | `scripts/threading_study.py` |
| `data/reference.csv` | Independent implementation: MWPM, analog MWPM, BP, BP+OSD | `scripts/reference.py` |
| `data/ties.csv` | Bounds on the error rate of any exact matcher, and random tie-breaking | `scripts/tie_study.py` |
| `data/results.json` | All numbers used in the manuscript | `scripts/analyze.py` |

`figures/` holds the figures that `scripts/analyze.py` writes.

In GKP mode the logical error rate counts a failure in either sector; in Pauli
mode only X errors are sampled and decoded. BP uses 1000 instead of 10000 trials
per batch for d ≥ 9.

## Regenerate the analysis

Needs numpy, scipy, pandas and matplotlib; takes about ten seconds.

```bash
python examples/paper_runs/paper_02/revision_2026/scripts/analyze.py
```

## Rerun the simulations

Build the engine first. Set `LIDMAS_BIN` if the binary is not at `build/lidmas`.
The last argument of `campaign.py` is the number of parallel single-thread jobs.
These commands overwrite the files in `data/`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target lidmas -j
cd examples/paper_runs/paper_02/revision_2026
python scripts/campaign.py sweep 9
python scripts/campaign.py ablation 9
python scripts/campaign.py convergence 9
python scripts/threading_study.py
python scripts/reference.py data/reference.csv 8     # needs pymatching and ldpc
python scripts/tie_study.py                          # needs pymatching
```

Counts of a batch are reproducible for a fixed thread count, since the trial
seed includes the thread index. Timings depend on the machine; ours was an
Apple M3 Ultra shared with other jobs.
