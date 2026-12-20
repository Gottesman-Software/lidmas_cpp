# paper_08: tolerance budgets for the surface–GKP code

Scripts and data for the manuscript *How much squeezing and how little loss?
Tolerance budgets for the surface–GKP code at 10⁻⁶ and 10⁻⁹, verified by direct
simulation* (D. Wayo, S. Groppe).

All simulations use LiDMaS+ 1.4.0. The budget campaigns, the direct tests at
10⁻⁶ and their results are part of the thesis campaigns already in this
repository; this bundle adds the deep direct tests and the analysis scripts.

## Layout

| Path | Contents |
|---|---|
| `scripts/fits.py` | Fits of the scaling ansatz to the five budget campaigns, statistical errors (Sec. IV, fit table and figure) |
| `scripts/direct.py` | Collects all 37 direct-test points, recomputes the predictions (Sec. V, its table and figure, Appendix A) |
| `scripts/budgets.py` | Budget tables and the squeezing–loss map (Sec. VI) |
| `scripts/figures_extra.py` | Circuit-level threshold crossings (Sec. II) and required squeezing against distance (Sec. VI) |
| `direct_1e9/campaigns/` | Campaigns of the deep direct tests: code capacity, hard decoding, at 10⁻⁹ for d = 13 and 21; circuit level, analog decoding, near 10⁻⁸ for d = 13; reproducibility rerun at d = 13 |
| `direct_1e9/results/` | Their CSV outputs and manifests (with campaign hashes), the predictions recorded before each run (`predictions_*.json`), summaries, logs and the timing benchmark |
| `outputs/` | What the three scripts write; identical to the tables and figures in the manuscript |

Inputs from the rest of the repository:
`examples/thesis/campaigns/{budget_*,circuit_budget_*,direct_*}.json` and
`results/thesis_tolerance/`, `results/thesis_circuit/` (including
`budget/tolerance_fits.json` and `budget/circuit_fits.json`).

## Regenerate the analysis

From the repository root, with a Python environment that has numpy, scipy and
matplotlib:

```bash
export PYTHONPATH=$PWD/python
python examples/paper_runs/paper_08/scripts/fits.py . OUT
python examples/paper_runs/paper_08/scripts/direct.py . examples/paper_runs/paper_08/direct_1e9 OUT
python examples/paper_runs/paper_08/scripts/budgets.py . OUT
python examples/paper_runs/paper_08/scripts/figures_extra.py . OUT
```

## Rerun a deep direct test

Each campaign in `direct_1e9/campaigns/` runs with the campaign runner and
reproduces the stored failure counts exactly for any number of threads (the C++
engine `lidmas_gkp` must be built first). Outputs go to the campaign's
`record.out_dir`, relative to the repository root:

```bash
PYTHONPATH=python python -m lidmas.campaign run examples/paper_runs/paper_08/direct_1e9/campaigns/direct_cc_hard_d21_1e9.json
```

On one 16-thread workstation a code-capacity point at 10⁻⁹ takes
2.7–3.2 h (d = 13) and 8.9 h (d = 21), and a circuit-level point near 10⁻⁸
takes 12.4 h.
