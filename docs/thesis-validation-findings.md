# Validation findings: legacy surface engine (release 1.2.0)

Found on 2026-12-06 while validating the hybrid (GKP) mode against the analytical
code-capacity threshold. Both affect every surface-code threshold produced by the
legacy C++ engine (`--engine=surface --surface_threshold`, all modes, all decoders).

## 1. The surface lattice encodes no logical qubit (k = 0)

`SurfaceLattice` places X stars on all d×d vertices and Z plaquettes on all
(d−1)² faces of a vertex grid with no dangling boundary edges, giving
n = 2d(d−1) data qubits. Over GF(2):

| d | n  | rank Hx | rank Hz | k = n − rank Hx − rank Hz |
|---|----|---------|---------|---------------------------|
| 3 | 12 | 8       | 4       | 0                         |
| 5 | 40 | 24      | 16      | 0                         |
| 7 | 84 | 48      | 36      | 0                         |

With k = 0 there is no logical operator, so "logical failure" is undefined. The
vectors returned by `logicalXSupport()` / `logicalZSupport()` are not logical
operators: each has odd overlap with some X stars (lx with 2d stars, lz with 2),
so a correction that differs from the error only by a stabilizer is counted as a
failure. The hybrid and discrete paths additionally test the X residual against
*both* vectors (`SurfaceThresholdRunner.cpp` `run_single_trial_discrete`, the GPU
batch path, `hybrid_engine.hpp`, `SurfaceSimulation.cpp`,
`decoders/UnionFindDecoder.cpp::computeLogicalFailure`).

Symptom: the hybrid sweep crosses at σ ≈ 0.44–0.46 instead of the analytical
0.54, and the d = 7 logical error rate reaches 0.70 at σ = 0.64, above the 0.5
ceiling for a single logical.

## 2. "BlossomMWPM" is not a blossom algorithm; large instances fall back to greedy

`BlossomMWPM::solve` is an exact bitmask dynamic program, exponential in the
number of nodes. `MWPMDecoder::solveMatchingWithBoundary` caps it at 24 nodes
(12 defects) and above that silently calls
`solveMatchingWithBoundaryGreedy`. Near threshold at d ≥ 7 most shots exceed
the cap, so reported "MWPM" thresholds are largely greedy-matching thresholds.

## Fix in this branch

`python/lidmas/gkp_reference.py` is an independent reference path:

* planar surface code [[d² + (d−1)², 1, d]] (rough left/right, smooth top/bottom),
  verified k = 1, commuting checks, valid anticommuting logicals, brute-force
  distance at d = 3, and correction of every weight ≤ (d−1)/2 error at d = 3, 5
  (`python/tests/test_gkp_reference.py`);
* exact MWPM via PyMatching in both X and Z sectors;
* hard-decision and analog (per-mode log-likelihood) GKP decoding.

Result: the hard-decision code-capacity threshold is σ ≈ 0.54, matching the
analytical value σ_th = 0.5435 obtained from the single-mode GKP error
probability and the 10.3% MWPM surface-code threshold
(`results/thesis_gkp_validation/`).

## Still to do in the C++ engine

1. Replace `SurfaceLattice` with the planar layout above, or generate it from
   check matrices, and derive logical operators from the code.
2. Replace the matching core with an exact sparse blossom (e.g. link the
   PyMatching C++ library) or remove the greedy fallback.
3. Make decoders geometry-agnostic (build the matching graph from H).
4. Re-run and re-issue any published surface thresholds; add the reference
   path as a CI agreement test.
