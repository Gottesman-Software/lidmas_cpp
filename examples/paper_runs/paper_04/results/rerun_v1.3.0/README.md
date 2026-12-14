# paper_04 rerun: engine fd2623f against release 1.3.0

The same request streams were replayed through two builds of `lidmas`:
`fd2623f` (the engine behind the first FGCS draft) and current main, whose
surface engine and decoder adapter are identical to tag v1.3.0. Only MWPM cells
differ (3 of 15 in the main matrix, 34 of 39 in the sweep), because release
1.3.0 uses an exact blossom matcher; union-find and BP are identical in every
cell. The manuscript reports the v1.3.0 values.

| File | Content |
|---|---|
| `table_main_*.csv` | main matrix, d = 5, R = 4, p = 0.008, sigma = 0.18, 2000 shots, seed 20260409 |
| `table_deltas_*.csv` | paired-bootstrap differences for the main matrix |
| `table_logical_error_sweep_*.csv` | distance and noise sweep, 4000 shots per point |

## Reproduce

Run from the repository root after building `build/lidmas`.

```bash
P4=examples/paper_runs/paper_04
for fam in surface gkp; do
  python3 $P4/scripts/generate_comparison_requests.py --out-dir /tmp/p4/$fam \
    --code-family $fam --shots 2000 --distance 5 --rounds 4 --error-rate 0.008 \
    --sigma 0.18 --seed 20260409 \
    --pennylane-mode disabled --qiskit-mode disabled --cirq-mode disabled
done
mkdir -p /tmp/p4/out
python3 $P4/scripts/score_main_matrix.py build/lidmas . /tmp/p4 /tmp/p4/out

python3 $P4/scripts/sweep_logical_error.py --lidmas-bin build/lidmas \
  --generator $P4/scripts/generate_comparison_requests.py \
  --base-config schemas/surface_decoder_adapter_config.json \
  --out-csv /tmp/p4/out/table_logical_error_sweep.csv --shots 4000

python3 $P4/scripts/make_fgcs_figures.py \
  --sweep-csv /tmp/p4/out/table_logical_error_sweep.csv \
  --main-csv /tmp/p4/out/table_main.csv --out-dir /tmp/p4/out
```

The figure script needs matplotlib; the other steps need only Python 3.
