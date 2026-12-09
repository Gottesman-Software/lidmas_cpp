#!/usr/bin/env bash
# Build lidmas_gkp with MPI on a cluster. Run on a LOGIN node from the repository root: the first
# configure downloads Stim and PyMatching from GitHub, and compute nodes often have no network.
#
#   module load <compiler> <mpi> <cmake>      # the site's names; a C++20 compiler and CMake >= 3.16
#   bash examples/thesis/cluster/build.sh
#
# The binary is build-cluster/lidmas_gkp.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cmake -S . -B build-cluster -DCMAKE_BUILD_TYPE=Release -DLIDMAS_WITH_PYMATCHING=ON -DLIDMAS_WITH_MPI=ON \
      -DCMAKE_CXX_COMPILER="${CXX:-c++}"
cmake --build build-cluster --target lidmas_gkp -j "${BUILD_JOBS:-8}"
./build-cluster/lidmas_gkp --self-test
echo "built $(pwd)/build-cluster/lidmas_gkp"
