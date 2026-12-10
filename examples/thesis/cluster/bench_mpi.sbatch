#!/usr/bin/env bash
# Weak and strong scaling of lidmas_gkp across nodes. Submit from the repository root, after
# examples/thesis/cluster/build.sh:
#
#   sbatch examples/thesis/cluster/bench_mpi.sbatch
#
# Adjust the lines marked SITE. The job needs whole nodes of one kind, so that every rank has
# its own core and all nodes are equally fast; the run takes a few minutes.
#SBATCH --job-name=lidmas-mpi
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=24          # SITE: physical cores per node
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=results/thesis_mpi_cluster/slurm-%j.out
##SBATCH --partition=...              # SITE
##SBATCH --account=...                # SITE
##SBATCH --constraint=...             # SITE: one processor type, if the partition mixes them
set -euo pipefail

# SITE: the modules used for the build
# module load gcc openmpi cmake python

OUT="${OUT:-results/thesis_mpi_cluster}"   # for another directory, also pass sbatch --output=<dir>/slurm-%j.out
mkdir -p "$OUT"
# --launcher srun needs an MPI built with Slurm (PMIx) support; otherwise use --launcher mpirun.
# STAGES selects the experiments (default weak,strong; also analog, hybrid, circuit), for example
#   STAGES=analog,circuit,hybrid sbatch examples/thesis/cluster/bench_mpi.sbatch
# (set it in the environment; a comma-separated value cannot be passed through --export).
python3 examples/thesis/bench_mpi_cluster.py build-cluster/lidmas_gkp "$OUT" \
        --launcher "${LAUNCHER:-srun}" --stages "${STAGES:-weak,strong}"
