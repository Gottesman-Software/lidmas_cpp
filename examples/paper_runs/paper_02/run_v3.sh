#!/bin/bash
# Rerun of the arXiv:2603.25757 study on the repaired engine.
#
# v1/v2 were produced with release 1.1.0, whose surface engine had a k = 0
# lattice, a greedy matching fallback above 24 nodes and a wrong single-sector
# failure test (docs/thesis-validation-findings.md). This driver reruns
# the same workflow on the repaired engine with three changes of design:
#   * p_meas = 0: the native GKP mode decodes a single round, so a syndrome
#     measurement error leaves the corrected state outside the code space;
#     measurement errors need repeated rounds and are out of scope here;
#   * sigma in [0.05, 0.65] (v2: [0.05, 0.35], which lies below threshold and
#     contains no crossing) and a dense window around the crossing;
#   * neural_mwpm is retired; decoders are MWPM, UF and BP.
# Trial counts are raised to 2e4 per point (5e3 for the threading study, as
# stated in v2). Everything else (distances, seeds, bootstrap counts, the
# gate/idle/loss rates, the analysis scripts) is as in v2.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LIDMAS_DECODERS="mwpm,uf,bp"
export LIDMAS_GKP_GATE=0.005 LIDMAS_GKP_IDLE=0.005 LIDMAS_GKP_LOSS=0.005 LIDMAS_GKP_MEAS=0
export LIDMAS_TRIALS=20000 LIDMAS_THREADS=16 LIDMAS_DISTANCES=3,5,7
export LIDMAS_SIGMA_START=0.05 LIDMAS_SIGMA_END=0.65 LIDMAS_SIGMA_STEP=0.05
export LIDMAS_P_START=0.03 LIDMAS_P_END=0.12 LIDMAS_P_STEP=0.01 LIDMAS_SCALING_BOOTSTRAP=200

# Pareto: single-threaded so that runtimes compare decoders, LER read near threshold.
export LIDMAS_PARETO_TRIALS=20000 LIDMAS_PARETO_THREADS=1 LIDMAS_PARETO_SIGMA_REF=0.50
export LIDMAS_PARETO_SIGMA_START=0.05 LIDMAS_PARETO_SIGMA_END=0.65 LIDMAS_PARETO_SIGMA_STEP=0.05
# Ablation at sigma = 0.50 over gate, idle and loss.
export LIDMAS_ABLATION_TRIALS=20000 LIDMAS_ABLATION_THREADS=16 LIDMAS_ABLATION_SIGMA_REF=0.50
export LIDMAS_ABLATION_COMPONENTS=gate,idle,loss
# Bootstrap counts as stated in v2.
export LIDMAS_CROSS_BOOTSTRAP=2000 LIDMAS_RANK_BOOTSTRAP=2000 LIDMAS_EFFECT_BOOTSTRAP=3000
# Dense window around the crossing.
export LIDMAS_CRIT_TRIALS=20000 LIDMAS_CRIT_THREADS=16 LIDMAS_CRIT_DISTANCES=3,5,7
export LIDMAS_CRIT_SIGMA_START=0.44 LIDMAS_CRIT_SIGMA_END=0.60 LIDMAS_CRIT_SIGMA_STEP=0.01
# Serial versus 4 threads, MWPM, d = 5.
export LIDMAS_PAR_TRIALS=5000 LIDMAS_PAR_THREADS=4 LIDMAS_PAR_DECODER=mwpm LIDMAS_PAR_INCLUDE_GPU=0
export LIDMAS_PAR_SIGMA_START=0.05 LIDMAS_PAR_SIGMA_END=0.65 LIDMAS_PAR_SIGMA_STEP=0.05

export LIDMAS_RUN_ADVANCED_ANALYSIS=1
"${SCRIPT_DIR}/run_all.sh"
