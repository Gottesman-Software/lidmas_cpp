# DRAFT: Erratum to "Decoder dependence in surface-code threshold estimation under digitized hybrid continuous-variable and discrete noise"

D. D. K. Wayo, C. Onah, L. Goliatt, S. Groppe
Fortschr. Phys. **74**(6), e70124 (2026), doi:10.1002/prop.70124; arXiv:2603.06730

> Status: draft for the authors, not submitted. Table, section and figure
> numbers follow arXiv:2603.06730v4; check them against the journal version
> before submission. All numbers below are in
> `results/thesis_erratum/erratum.json`, produced by
> `examples/thesis/erratum_runs.py`.

## What was wrong

The surface-code results of the article were produced with the legacy surface
engine of LiDMaS+ (releases up to 1.2.x), which contained three defects:

1. **The lattice encoded no logical qubit.** The lattice had n = 2d(d−1) qubits
   with rank H_X = d² − 1 and rank H_Z = (d − 1)², so k = 0. The vectors used
   as logical operators had odd overlap with some stabilizers, so corrections
   that differed from the error only by a stabilizer were counted as logical
   failures.
2. **The single-sector failure test used the wrong vector.** In the Pauli and
   hybrid modes only X errors are decoded, but the residual was tested against
   both logical test vectors.
3. **"MWPM" was not minimum-weight on larger instances.** The matcher was an
   exact dynamic program limited to 24 nodes; above that it silently used
   greedy matching. Near threshold at d ≥ 7 most shots exceeded the limit (the
   "fallback rate" of Table 7).

Defects 1 and 2 raise the logical error rate and its growth with distance;
defect 3 raises it further at large d. Together they lower every crossing and
produce the distance-ordering reversals reported in Sections IV.2 and IV.3.

The published numbers reproduce exactly from the release used for the
article (release 1.2.0, the published seeds, trial counts and grids): for
example the Pauli crossing median 0.0531 [0.0415, 0.0572], the collapse fit
p_c = 0.052, ν = 1.35, the Table 3 means 0.1195 and 0.1657, the Table 6
crossings 0.4707 and 0.3296, and the Table 7 means 0.1833 and 0.3568.

The engine has been repaired: a planar code with k = 1, a matching graph built
from the check matrices, Edmonds' blossom algorithm (exact for every instance)
and the correct single-sector failure test. The repaired engine agrees with an
independent reference implementation (PyMatching on the same code) at 36
points in the Pauli, hybrid and GKP modes, d = 5, 9 and 13, 10⁵ shots each
(largest |z| = 3.22, Bonferroni critical value 3.64).

The neural-guided matching decoder used coordinates of the defective lattice
and was trained on it; it is retired, and its results (the neural rows of
Tables 3, 4, 6 and 7, Table 8 and Fig. 7) are withdrawn.

## Corrected results

All corrected values use the repaired engine, the published distances and
grids, and 2 × 10⁴ shots per point (the published runs used 1000–3000). The
statistical uncertainty of a rate p is about √(p(1−p)/20000), at most 0.0035.

**Section IV.1, Pauli baseline, d = 5** (published in parentheses)

| p | Matching-style | Union-Find |
|---|---|---|
| 0.03 | 0.0063 (0.056) | 0.0071 (0.130) |
| 0.05 | 0.0243 (0.141) | 0.0276 (0.260) |
| 0.08 | 0.0838 (0.274) | 0.0910 (0.436) |
| 0.12 | 0.2130 (0.479) | 0.2188 (0.602) |
| mean over p ∈ [0.03, 0.12] | 0.0873 (0.260) | 0.0924 (0.384) |
| AUC | 0.00764 (0.0233) | 0.00811 (0.0347) |

**Table 5, Pauli threshold and finite-size scaling, d = 3, 5, 7** (published in
parentheses; intervals from 100 bootstrap samples, as published)

| Decoder | Crossing median p_c | Interval | Collapse p_c | ν | Collapse cost |
|---|---|---|---|---|---|
| Matching-style | 0.0947 (0.0531) | [0.0921, 0.0974] ([0.0415, 0.0572]) | 0.092 (0.052) | 1.325 (1.35) | 5.8 × 10⁻⁶ (8.05 × 10⁻⁵) |
| Union-Find | 0.0955 (none) | [0.0932, 0.0977] | 0.092 (0.040) | 1.325 (0.50) | 5.4 × 10⁻⁶ (2.33 × 10⁻³) |

The pairwise matching-style crossings in Section IV.3 become p = 0.097 for
(d = 3, 5), 0.095 for (3, 7) and 0.091 for (5, 7) (published 0.0622 and
0.0439). At d = 9 and 13 the crossing is p = 0.104, consistent with the
matching threshold of the surface code under independent bit-flip noise
(10.3%).

**Table 3, hybrid mode, d = 5, σ ∈ [0.05, 0.60]**

| Decoder | Mean LER | AUC proxy |
|---|---|---|
| Matching-style | 0.0450 (0.1195) | 0.0203 (0.0579) |
| Union-Find | 0.0476 (0.1657) | 0.0216 (0.0838) |

**Table 4, hybrid AUC proxy by distance**

| Decoder | d = 3 | d = 5 | d = 7 |
|---|---|---|---|
| Matching-style | 0.0196 (0.0534) | 0.0203 (0.0579) | 0.0199 (0.0672) |
| Union-Find | 0.0215 (0.0527) | 0.0216 (0.0838) | 0.0214 (0.1085) |

**Section IV.1/IV.2, hybrid logical error rates, matching-style**

| σ | d = 3 | d = 5 | d = 7 |
|---|---|---|---|
| 0.30 | 0.0002 (0.006) | 0.0000 (0.0015) | 0.0000 (0.001) |
| 0.40 | 0.0132 (0.0665) | 0.0050 (0.0425) | 0.0015 (0.0495) |
| 0.50 | 0.0843 (0.2435) | 0.0748 (0.278) | 0.0625 (0.313) |
| 0.60 | 0.2159 (0.441) | 0.2707 (0.552) | 0.2974 (0.644) |

Union-Find at d = 7: 0.0016 at σ = 0.40 (published 0.2035) and 0.3076 at
σ = 0.60 (published 0.6935).

**Table 6, dense hybrid window σ ∈ [0.30, 0.50], d = 3, 5, 7.** With the
repaired engine there is no crossing in this window for either decoder: at
every σ in the window LER(d = 3) > LER(d = 5) > LER(d = 7) (apart from
σ = 0.30, where the d = 5 and d = 7 rates are both zero). The published
crossings (0.4707 and 0.3275 for matching, 0.3296 and 0.3100 for Union-Find)
are artifacts of the defects. The hybrid crossing lies at σ = 0.543 (d = 9 and
13, 2 × 10⁵ shots per point), in agreement with the analytical code-capacity
threshold of this digitization, σ_th = 0.5435.

**Table 7, d = 9, σ ∈ [0.35, 0.50]**

| Decoder | Mean LER | Max fallback rate |
|---|---|---|
| Matching-style | 0.0151 (0.1833) | 0 (0.747) |
| Union-Find | 0.0176 (0.3568) | 0 (0) |

## Conclusions that change

* **Pauli threshold.** The matching-style crossing is p_c ≈ 0.095 at
  d = 3, 5, 7 (0.104 at d = 9, 13), not 0.053. Union-Find has a crossing at the
  same location; the statement that it has none, and its collapse fit at the
  search boundary, are withdrawn.
* **Decoder dependence.** Matching-style decoding still gives a logical error
  rate no higher than Union-Find at every sampled point, but the difference is
  3–14% in the Pauli mode at d = 5 rather than a factor of 1.3–2.3, and about
  6% (mean over σ, d = 5) in the hybrid mode. The
  statements that Union-Find degrades relative to matching as distance and σ
  increase (Sections IV.2, VI) are withdrawn: its AUC proxy does not grow with
  distance.
* **Hybrid crossings.** The pairwise hybrid crossings below σ = 0.50 and the
  reversal of distance ordering between low- and high-σ regimes are artifacts.
  The repaired curves are ordered by distance below σ ≈ 0.54 and reversed above
  it, with a single crossing at the analytical threshold.
* **Matching fallback.** All matching results are now exact; the fallback
  diagnostics of Table 7 and the description of the backend as "exact subset
  DP with greedy fallback" no longer apply.
* **Neural-guided matching.** Withdrawn (see above).

The methodological recommendations of the article (reporting estimator
choice, crossing validity and decoder diagnostics alongside threshold values)
are unaffected.

## Data and code

Repaired engine and the scripts that produce every number above:
github.com/Gottesman-Software/lidmas_cpp, `examples/thesis/erratum_runs.py`
and `examples/thesis/legacy_agreement.py`; results in
`results/thesis_erratum/` and `results/thesis_legacy/`.
[Release tag and DOI to be added.]
