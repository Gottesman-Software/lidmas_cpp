<p align="center">
  <img src="docs/images/lidmas-logo.png" alt="LiDMaS+ logo" width="760" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-black?logo=c%2B%2B&logoColor=white" />
  <img src="https://img.shields.io/badge/build-CMake-black?logo=cmake&logoColor=white" />
  <a href="https://pypi.org/project/lidmas/"><img src="https://img.shields.io/pypi/v/lidmas?label=PyPI&logo=pypi" /></a>
  <a href="https://github.com/Gottesman-Software/lidmas_cpp/actions/workflows/ci.yml"><img src="https://github.com/Gottesman-Software/lidmas_cpp/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://gottesman-software.github.io/lidmas_cpp/"><img src="https://img.shields.io/website?url=https%3A%2F%2Fgottesman-software.github.io%2Flidmas_cpp%2F&label=docs&logo=github" /></a>
  <img src="https://img.shields.io/github/license/Gottesman-Software/lidmas_cpp?color=black" />
  <a href="https://doi.org/10.5281/zenodo.24978249"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24978249.svg" alt="DOI" /></a>
</p>

LiDMaS+ is an open-source toolkit for reproducible quantum error-correction simulation, with a focus on Gottesman–Kitaev–Preskill (GKP) codes. It takes a QEC experiment from a single JSON description, through a physical noise model and its digitization, to a decoder and a statistically sound logical error rate, and records enough metadata to rerun every result exactly.

## What is in LiDMaS+

- **Surface-GKP simulation.** Planar and rotated surface codes whose physical qubits are GKP modes under Gaussian displacement noise, with **code-capacity**, **phenomenological** (repeated noisy rounds) and **circuit-level** noise, and **hard** or **analog** (soft-information) decoding. Two independent implementations: a compact Python **reference simulator** (`lidmas.gkp_reference`) and an optimized **C++ engine** (`lidmas_gkp`, OpenMP) that agree at matched points.
- **Multimode inner codes.** `lidmas_gkp --inner=d4|hex|tess` replaces the square GKP qubit by the two-mode D4 code, the one-mode hexagonal code or the two-mode tesseract code, with exact coset posteriors, correlated matching across the X and Z sectors (`--decoder=correlated`, symmetric with `--corr-first=both`), noisy syndrome measurements and noisy inner-code correction (`--anc-ratio`).
- **Campaign IR.** A versioned JSON format (v0.1–v0.3) for complete campaigns: code, distances, noise model, physical parameters (σ, squeezing in dB, squeezing–loss grids), decoder and execution settings. The front end validates a campaign with path-level errors, compiles it into an inspectable run plan, and identifies it by a SHA-256 content hash.
- **Logical circuits of GKP qubits** (IR v0.3). Preparation, Clifford gates (H, S, X, Z, CNOT, CZ), Steane- and Knill-type correction rounds, and measurement; the compiler derives the deterministic outcome parities from a stabilizer tableau and scores every shot against them.
- **Decoders.** Minimum-weight perfect matching (exact on every instance), union-find, belief propagation, and belief-matching, on the same sector or space-time graphs.
- **LLM4QEC.** A propose–verify loop in which a language-model agent proposes campaigns that run only after IR validation and budget checks, with classical baselines for comparison.
- **Hardware tolerance budgets.** Squeezing and loss required to reach target logical error rates, from fits checked by direct simulation up to distance 21.
- **General QEC engines and replay.** Surface, CSS (custom matrices, repetition, Shor) and LDPC engines in the `lidmas` CLI, and hardware-to-decoder replay for IBM, Rigetti and Xanadu data (see [Hardware Integrations](#hardware-integrations)).

Full documentation: [gottesman-software.github.io/lidmas_cpp](https://gottesman-software.github.io/lidmas_cpp/).

## Getting Started

### Prerequisites

- C++20 compiler and CMake ≥ 3.16
- Python 3.9+
- Optional: OpenMP (multi-threading), CUDA toolkit (GPU sampling in `lidmas`)

### Install from PyPI

```bash
python -m pip install --upgrade "lidmas[gkp]"
```

This installs the `lidmas` CLI and the Python modules (`lidmas.gkp_reference`, `lidmas.campaign`, `lidmas.gkp_circuit`, `lidmas.gkp_logical`, `lidmas.llm4qec`); the `gkp` extra adds NumPy, SciPy and PyMatching, which the GKP modules need. The C++ engine `lidmas_gkp` is built from source.

### Build from source

```bash
cmake -S . -B build-thesis -DCMAKE_BUILD_TYPE=Release -DLIDMAS_WITH_PYMATCHING=ON
cmake --build build-thesis -j
```

This builds `lidmas`, `lidmas_surface` and `lidmas_gkp`; the PyMatching option fetches PyMatching's sparse-blossom matcher for `lidmas_gkp`. Campaigns look for the engine at `build-thesis/lidmas_gkp`. For `lidmas` alone, `cmake -S . -B build && cmake --build build -j` is enough.

**MPI (optional).** With an MPI library installed (for example Open MPI), add `-DLIDMAS_WITH_MPI=ON` to build `lidmas_gkp` for distributed memory, then run it under `mpirun`:

```bash
mpirun -np 4 ./build-mpi/lidmas_gkp --d=13 --sigma=0.56 --shots=400000 --threads=5 --out=scan.csv
```

Blocks of shots are dealt to the ranks in turn and each rank uses its own OpenMP threads; the failure counts are summed with `MPI_Allreduce`. Because every block's random stream is seeded by the block's identity, the output is identical for any number of ranks and threads. Rank 0 writes the CSV and the JSON manifest (which records `mpi_ranks`).

### Check the installation

```bash
./build-thesis/lidmas --selftest        # exact matching on random instances
./build-thesis/lidmas --smoke
./build-thesis/lidmas_gkp --self-test
PYTHONPATH=python python -m pytest -q python/tests
```

## Examples

**A threshold scan on the C++ engine** (code capacity, analog decoding):

```bash
./build-thesis/lidmas_gkp --d=5,7 --sigma=0.50:0.56:0.03 --shots=20000 \
    --decoder=analog --seed=1 --out=scan.csv
```

Each row of `scan.csv` holds the distance, σ, the equivalent squeezing in dB, the failure counts and logical error rates with 95% intervals for both sectors, and the runtime. Other noise models use `--noise=phenomenological` or `--noise=circuit_level`; `--algo=uf|bp|bpm` selects another decoder.

**The same scan on the reference simulator:**

```bash
PYTHONPATH=python python -m lidmas.gkp_reference --d=5,7 --sigma=0.50:0.56:0.03 \
    --shots=20000 --decoder=analog --seed=1 --out=scan_ref.csv
```

**A campaign.** A campaign is one JSON document:

```json
{ "ir_version": "0.1",
  "name": "code-capacity-analog-db",
  "program":   { "code": "planar_surface", "distances": [5, 7, 9],
                 "noise_model": "code_capacity", "sectors": ["X", "Z"] },
  "physics":   { "parameterization": "squeezing_db", "range": [1.0, 3.0, 0.5],
                 "conventions": "vac1/2;sdb=-10log10(D2);s2=D2/2" },
  "decoder":   { "name": "mwpm", "mode": "analog", "prior": "matched" },
  "execution": { "engine": "cpp", "shots": 10000, "seed": 7,
                 "threads": 20, "tier": "T2" },
  "record":    { "out_dir": "results/thesis_campaigns" } }
```

```bash
PYTHONPATH=python python -m lidmas.campaign validate examples/thesis/campaigns/code_capacity_analog_db.json
PYTHONPATH=python python -m lidmas.campaign plan     examples/thesis/campaigns/code_capacity_analog_db.json
PYTHONPATH=python python -m lidmas.campaign run      examples/thesis/campaigns/code_capacity_analog_db.json
```

`validate` reports every error with its JSON path (for example `$.program.distances[0]: distance must be >= 3`); `plan` prints the points, the σ conversions, the engine command and the campaign hash without running anything; `run` executes the plan and writes the campaign, its hash and the IR version into the result manifest. More campaigns, including phenomenological, circuit-level and logical-circuit ones, are in [`examples/thesis/campaigns/`](examples/thesis/campaigns/).

**LLM4QEC** (needs a local model served by [Ollama](https://ollama.com)):

```bash
PYTHONPATH=python python -m lidmas.llm4qec agent    --task cc-hard --trials 3 --model qwen3:32b
PYTHONPATH=python python -m lidmas.llm4qec baseline --task cc-hard --method grid --trials 3
PYTHONPATH=python python -m lidmas.llm4qec summary
```

## Validation

Results are reported only after agreement with an independent reference:

- **Closed forms.** Single-mode GKP flip probabilities, the code-capacity threshold of the hard-decision digitization (σ ≈ 0.5435), and closed-form logical error rates of single Steane and Knill correction rounds.
- **Reference against C++.** The reference simulator and `lidmas_gkp` agree within sampling error at matched points for all three noise models.
- **Against PyMatching.** The `lidmas` surface engine agrees with PyMatching on the same code in the Pauli, hybrid and GKP modes (d = 5, 9, 13).
- **Self-tests and unit tests.** `lidmas --selftest` checks that matching is optimal on random instances; `lidmas_gkp --self-test` checks that MWPM, union-find and belief-matching correct every error of weight up to (d−1)/2 and that all decoders return valid corrections; the Python suite (111 tests) covers the IR, the simulators and the agreement tests.

Scripts for all of these are in [`examples/thesis/`](examples/thesis/); validation notes are in [`docs/thesis-validation-findings.md`](docs/thesis-validation-findings.md).

## Reproducibility

- **Seeds.** Every run takes an explicit seed. In the GKP engines each block of shots is seeded by its identity, so results do not depend on the number of threads or worker processes.
- **Campaign hash.** A campaign's hash is the SHA-256 digest of its canonical serialization (sorted keys, no whitespace): insensitive to formatting, sensitive to every value including the seed. It is stored with every result, so each result traces back to exactly one campaign.
- **Manifests.** Each output CSV has a JSON manifest with the run settings (model, decoder, shots, seed, threads, conventions) and, for campaigns, the campaign document, its hash and the IR version.
- **Archived results.** Summary tables and manifests of the thesis campaigns are under [`results/`](results/).

## Repository Layout

| Path | Contents |
|---|---|
| `src/`, `include/` | C++ sources: `lidmas` engines (`surface`, `css`, `ldpc`), decoders, `gkp_engine/` (`lidmas_gkp`) |
| `python/lidmas/` | Reference simulator, campaign IR, logical circuits, LLM4QEC |
| `python/tests/` | Python test suite |
| `examples/thesis/` | Campaigns (`campaigns/`), validation, agreement, budget and figure scripts |
| `examples/paper_runs/` | Workflows of the paper studies (`paper_01`–`paper_06`) |
| `hardware_integration/` | Hardware data converters and replay adapters |
| `results/` | Archived summaries and manifests |
| `docs/` | Documentation site sources and [release notes](docs/releases/) |

## Hardware Integrations

| Mode | Integration | Company / Provider | Quantum Software Stack |
|---|---|---|---|
| Live | IBM superconducting stream polling | IBM Quantum | Qiskit IBM Runtime |
| Live (planned) | Qibolab hardware backend integration | Qibo/Qibolab self-hosted labs | Qibo + Qibolab |
| Replay | Ankaa superconducting replay stream | Rigetti (Ankaa workflows) | LiDMaS adapter stream (fixture/HDF5 replay) |
| Replay | Xanadu Aurora/QCA/GKP dataset conversion + replay | Xanadu | Python converter + LiDMaS `decoder_io_replay` |
| Replay | Simulator framework replay | PennyLane / Qiskit / Cirq ecosystems | PennyLane, Qiskit, Cirq |

Hardware Integration examples and commands are documented [here](https://gottesman-software.github.io/lidmas_cpp/hardware-integration/)

## User Interface

LiDMaS+ Studio ([`web/studio/`](web/studio/)) is a static web page that runs the C++ engine in the browser (WebAssembly) and shows surface-GKP decoding shot by shot, with thresholds and decoder comparisons; it needs no build step. The CLI and the Python modules above are the stable interfaces.

## Contributing

Bug reports, feature requests, and pull requests are welcome.

- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Security policy: [SECURITY.md](SECURITY.md)

## Citation

If you use LiDMaS+, cite the software release you used; citation metadata is in [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository"). Every release is archived on Zenodo: the concept DOI [10.5281/zenodo.24978249](https://doi.org/10.5281/zenodo.24978249) covers all versions, and each release has its own version DOI (v1.4.0: [10.5281/zenodo.25278521](https://doi.org/10.5281/zenodo.25278521)). For the hardware-to-decoder architecture, cite:

![paper_03 graphic](docs/images/paper_03_graphic.png)

```bibtex
@misc{wayo2026unifiedhardwaretodecoderarchitecturehybrid,
  title={A Unified Hardware-to-Decoder Architecture for Hybrid Continuous-Variable and Discrete-Variable Quantum Error Correction in LiDMaS+},
  author={Dennis Delali Kwesi Wayo and Chinonso Onah and Leonardo Goliatt and Sven Groppe},
  year={2026},
  eprint={2604.15389},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2604.15389}
}
```

## License

This project is licensed under the MIT License.  
See [LICENSE](LICENSE).
