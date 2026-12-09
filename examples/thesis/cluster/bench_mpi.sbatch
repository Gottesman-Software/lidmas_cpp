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

mkdir -p results/thesis_mpi_cluster
# --launcher srun needs an MPI built with Slurm (PMIx) support; otherwise use --launcher mpirun.
python3 examples/thesis/bench_mpi_cluster.py build-cluster/lidmas_gkp results/thesis_mpi_cluster \
        --launcher "${LAUNCHER:-srun}"
