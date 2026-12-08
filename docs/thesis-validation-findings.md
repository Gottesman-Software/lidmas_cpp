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

## Status after the batch-10 repair (2026-12-08)

Items 1 and 3 were done upstream before this batch (planar lattice with k = 1,
matching graph built from the check matrices). Batch 10 completes the repair:

* **Exact matching for every instance.** `BlossomMWPM::solve` is now Edmonds'
  weighted blossom algorithm (O(n³), integer arithmetic, after van Rantwijk's
  reference implementation). The 24-node cap, the greedy fallbacks in
  `check_graph::decodeMWPM` and `MWPMDecoder`, and
  `LIDMAS_MWPM_EXACT_MAX_NODES` are removed. `lidmas --selftest` (run in CI)
  checks optimality against an exhaustive dynamic program on 480 random
  instances; the solver also matches NetworkX on 93 instances of up to 200 nodes.
* **Failure criterion.** The X-only paths (`run_single_trial_discrete`, both GPU
  batch paths, `hybrid_engine.hpp`, `SurfaceSimulation.cpp`) tested the X
  residual against both test vectors; they now test it against the X-error
  vector only. `UnionFindDecoder::computeLogicalFailure`, which scored the
  correction alone and was unused, is removed.
* **Agreement with the reference** (`examples/thesis/legacy_agreement.py`,
  `results/thesis_legacy/`): pauli, hybrid and gkp modes, d = 5, 9, 13, four
  noise values each, 10⁵ shots: max |z| 3.22 (Bonferroni critical 3.64). The
  pre-repair engine deviates by up to z = 195 (up to 100× the reference rate).
  Σz² = 90.9 over 36 points is larger than chance: on identical syndromes the
  legacy matcher and PyMatching return corrections of equal weight on every
  shot (60 000 shots), but different minimum-weight corrections on about 6% of
  them, and the legacy tie-breaking fails slightly more often (0–3% near
  threshold). This is a property of MWPM tie-breaking, not a defect.
* **Corrected crossings** (d = 9/13, 2·10⁵ shots): pauli p = 0.104 (published
  0.053), hybrid σ = 0.543 (analytical 0.5435; published 0.44–0.46).

Item 4 (re-issuing the published thresholds) remains open.

Two further consequences for the legacy decoders:

* `neural_mwpm` is retired. Its correction paths are drawn with coordinates of
  the pre-repair lattice, so on the planar code it failed to reproduce the
  syndrome on 96% (d = 5) to 100% (d = 9) of shots at p = 0.08, before and after
  this batch; its coefficients were tuned on the k = 0 lattice. The CLI,
  the threshold runner and the plugin now refuse it with a message pointing to
  `--decoder=mwpm`.
* `bp` on the surface code returns a correction that does not reproduce the
  syndrome on 41% of shots at d = 5, p = 0.08 (unchanged by this batch);
  these shots are counted as failures. Plain BP has no threshold on the surface
  code (thesis Ch. 7).

## Corrections to the publications (batch 11, 2026-12-08)

`examples/thesis/erratum_runs.py` reruns every surface-code result of the two
affected publications twice: with the release that produced them, at the
published distances, grids, trials and seeds, and with the repaired engine
(2·10⁴ shots per point). Results: `results/thesis_erratum/erratum.json`.
Drafts: `docs/errata/fdp-2026-e70124-erratum.md` (Fortschr. Phys. article,
release 1.2.0) and `docs/errata/arxiv-2603.25757-revision.md` (preprint,
release 1.1.0, commit a1ec85e).

* The published numbers reproduce from those releases, most of them exactly
  (Pauli crossing median 0.0531 [0.0415, 0.0572], collapse 0.052 / ν = 1.35,
  hybrid Table 3 and 7 means, Table 1 MWPM LER 0.2273).
* Release 1.1.0 does not compile without CUDA (`runBatchTrialsCpu` is called
  before it is declared); the rerun adds a forward declaration to a scratch
  copy, nothing else.
* **The gkp-mode measurement channel is not a consistent model.** It flips
  syndrome bits once and decodes a single round, so the correction reproduces
  a syndrome the error does not have and the corrected state is outside the
  code space; the logical test of that residual is not meaningful. Its effect
  grows with the number of checks: at σ = 0.20 with the published channels,
  LER = 0.013, 0.027, 0.053 at d = 3, 5, 7, against 0.0064, 0.0010, 0.0002
  with p_meas = 0 (repaired engine, MWPM). The engine still accepts
  `--gkp_meas`; measurement errors belong in the repeated-round
  (phenomenological or circuit-level) models.
