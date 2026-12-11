# Multi-node MPI scaling (PACE ICE, Georgia Tech)

Results of `examples/thesis/bench_mpi_cluster.py` on four nodes of the ICE cluster
(2 x Intel Xeon Gold 6226 per node, 24 ranks per node; GCC 12.3.0, Open MPI 4.1.8,
Slurm 26.05.4), submitted with `examples/thesis/cluster/bench_mpi.sbatch`.

- `thesis_mpi_cluster/` (job 7675279): weak and strong scaling, code capacity, hard decoding.
- `thesis_mpi_cluster2/` (job 7677986): analog decoding, circuit-level noise, hybrid
  MPI/OpenMP layouts (`--stages analog,circuit,hybrid`).

Times are medians of three runs. Failure counts are identical for every layout within a
workload; they are specific to the platform's C++ standard library and differ from the
workstation's counts for the same seed.

In `build.log` and the `slurm-*.out` files the cluster account name is replaced by `USER`;
`SHA256SUMS` refers to the files as stored here. `examples/thesis/plot_mpi_cluster.py`
draws the figure from the CSV files.
