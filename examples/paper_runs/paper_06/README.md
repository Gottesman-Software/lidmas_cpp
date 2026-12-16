# paper_06: two-mode D4 GKP inner codes in the surface code

Scripts and raw data for the manuscript *Two-mode D4 Gottesman–Kitaev–Preskill
qubits in the surface code: squeezing savings at equal mode count*
(D. Wayo, S. Groppe).

The study compares surface-code memories whose data qubits are square,
hexagonal, tesseract or D4 GKP qubits at equal total mode count, under
code-capacity noise, noisy syndrome measurements and noisy inner-code
correction. All simulations use `lidmas_gkp` (LiDMaS+ ≥ 1.4.0).

## Layout

| Path | Contents |
|---|---|
| `results/engine/*.csv` | Raw failure counts from `lidmas_gkp`, one row per (d, σ); `*.json` are the engine manifests |
| `results/d4_rates.csv`, `results/inner_rates.csv` | Flip probabilities of the bare D4, square, hexagonal and tesseract qubits |
| `results/*_analysis.json`, `budget.json`, `validation.json` | Fits, required squeezing and checks produced by the scripts below |
| `d4_feasibility.py` | Bare D4 rates, decoder checks, hard-decision budget (Python, NumPy) |
| `inner_rates.py` | Bare hexagonal (Monte Carlo) and tesseract (exact) flip probabilities |
| `analyze_engine.py` | Tolerance-ansatz fits and equal-mode budgets for the D4 campaigns |
| `analyze_inner.py` | The same for the hexagonal and tesseract codes |
| `analyze_anc.py` | Noisy inner-code correction: required squeezing and break-even ancilla ratio |
| `engine_commands.py` | Prints the `lidmas_gkp` command for every CSV in `results/engine/` |
| `figures/make_figures.py` | Figures 1–5 of the manuscript |

File prefixes in `results/engine/`: `val_*` checks, `scan_*` threshold
scans, `budget_*` fit campaigns, `pair_*` and `direct_*` direct tests at
equal mode count, `ph_*`/`ph2_*`/`phscan_*` noisy syndrome measurements,
`anc_*` noisy inner-code correction, `diag_pass_order.csv` the pass-order
diagnostic of the correlated decoder.

## Reproduce

Build the engine (from the repository root):

```bash
cmake -S . -B build-thesis -DCMAKE_BUILD_TYPE=Release -DLIDMAS_WITH_PYMATCHING=ON
cmake --build build-thesis --target lidmas_gkp -j
./build-thesis/lidmas_gkp --self-test-d4
```

Regenerate the raw data. `lidmas_gkp` seeds each block of shots from the
seed, the distance, the index of σ in the `--sigma` list and the block, so
the commands printed here reproduce every failure count exactly, for any
number of threads (checked on code-capacity, phenomenological and
square-engine files). The full set is expensive (the `direct_*` and
`pair_*` files use 10^7 to 10^8 shots per point); each line can be run on
its own.

```bash
python examples/paper_runs/paper_06/engine_commands.py ./build-thesis/lidmas_gkp regenerated > regenerate.sh
sh regenerate.sh      # add --threads=N to the lines as needed
```

Analyses and figures (NumPy and Matplotlib; the square-code fits come from
the thesis campaigns in `results/thesis_tolerance/`):

```bash
cd examples/paper_runs/paper_06
FITS=../../../results/thesis_tolerance/budget/tolerance_fits.json
python d4_feasibility.py results 2e7 $FITS     # bare D4 rates (slow at 2e7 samples)
python inner_rates.py results                  # bare hexagonal and tesseract rates
python analyze_engine.py results $FITS
python analyze_inner.py results $FITS
python analyze_anc.py
(cd figures && python make_figures.py)
```

The analysis scripts reproduce the committed `results/*_analysis.json`
files exactly.

## Engine options used

```text
--inner=d4|hex|tess|sq2d          inner code (sq2d: square lattice through the multimode path)
--decoder=hard|analog|correlated  correlated: condition each sector on the other's correction
--corr-first=x|z|both             both: symmetric decoder, keeps the more likely joint correction
--corr-passes=N                   passes of the correlated decoder (default 3)
--noise=phenomenological          d noisy rounds plus one perfect round
--anc-ratio=L                     noisy inner correction, readout noise L*sigma per quadrature
```
