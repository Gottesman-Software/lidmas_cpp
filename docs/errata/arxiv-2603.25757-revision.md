# DRAFT: Correction notice and revision plan for arXiv:2603.25757

"Decoder dependence in surface-code threshold estimation with native
Gottesman–Kitaev–Preskill digitization and parallelized sampling",
D. D. K. Wayo, C. Onah, L. Goliatt, S. Groppe, arXiv:2603.25757 (v1 25 Mar 2026,
v2 31 Mar 2026). LiDMaS+ release 1.1.0, commit a1ec85e.

> Status: draft for the authors. Section, table and figure numbers follow v2.
> All numbers are in `results/thesis_erratum/erratum.json`, produced by
> `examples/thesis/erratum_runs.py`.

## Summary

The results of v2 were produced with the legacy surface engine, which had the
three defects described in the erratum to the companion article
(`docs/errata/fdp-2026-e70124-erratum.md`): a lattice with k = 0, a matcher that
fell back to greedy matching above 24 nodes, and, in the single-sector modes,
a failure test against the wrong vector. The published numbers reproduce from
release 1.1.0 at the published settings (for example Table 1, MWPM LER 0.2273 at
σ = 0.20; the mean MWPM distance gains 0.585/0.632, published 0.586/0.626;
the measurement-channel slope 20.35, published 20.5; the MWPM–UF effect size
−0.005 with an interval that includes zero, published −0.0038). The small
differences are within the sampling and bootstrap noise of the published runs.

A fourth problem is in the noise model itself and is not removed by the
engine repair. The gkp mode applies the measurement channel (p_meas = 0.01) as
a single flip of syndrome bits, followed by one round of decoding and no
further round. The correction then reproduces the flipped syndrome, so the
corrected state is not in the code space, and the logical test of the
residual is not meaningful. Because the number of checks grows with distance,
this channel alone makes the logical error rate grow with d. At σ = 0.20 with
the other channels at their published values, the repaired engine gives

| p_meas | d = 3 | d = 5 | d = 7 |
|---|---|---|---|
| 0.01 (published model) | 0.0128 | 0.0273 | 0.0532 |
| 0 | 0.0064 | 0.0010 | 0.0002 |

(MWPM, 2 × 10⁴ shots). Syndrome-measurement errors require repeated rounds
(a phenomenological or circuit-level model); a single noisy round is not a
consistent code-capacity model.

Finally, in the published window σ ∈ [0.05, 0.35] the Gaussian displacement
contributes little: one quadrature flips with probability ≤ 1.1% at σ = 0.35
and about 10⁻⁵ at σ = 0.20, far below the code-capacity threshold
σ_th = 0.5435 of this digitization. The logical error rate in the window is set
by the gate, idle, measurement and loss channels, so the curves are nearly
flat in σ and the window is not threshold-informative.

## Effect on each result

Values: published (release 1.1.0) / repaired engine with the published model /
repaired engine with p_meas = 0. Repaired values use 2 × 10⁴ shots per point.

**Table 1, Fig. 1 (d = 5, LER at σ = 0.20).**
MWPM 0.2273 / 0.0276 / 0.0008; UF 0.2303 (0.228 on rerun) / 0.0175 / 0.0010;
BP 0.6107 / 0.557 / 0.409. Neural-guided MWPM is withdrawn (retired decoder).
BP is still dominated: it returns corrections that do not reproduce the
syndrome on a large fraction of shots, which count as failures. MWPM and UF
have similar runtimes, and BP is about five times slower; that ordering
survives.

**Figs. 2 and 8 (crossings).** The published bootstrap crossings
(σ*₃,₅ = 0.10, σ*₅,₇ = 0.1375 for MWPM) are artifacts. With the repaired engine
there is no crossing in σ ∈ [0.05, 0.35] or in the dense window
[0.08, 0.24] for any decoder, under either model: with p_meas = 0.01 the
curves of every decoder are ordered with d increasing upward throughout; with
p_meas = 0 the MWPM and UF curves are ordered with d increasing downward
throughout, and the BP curves still upward.

**Fig. 3 (distance gain, mean of LER(d)/LER(d + 2)).**
MWPM 0.586, 0.626 / 0.54, 0.56 / 7.1, 9.9;
UF 0.576, 0.613 / 0.77, 0.48 / 7.1, 10.6;
BP 0.521, 0.740 / 0.38, 0.69 / 0.39, 0.63.
The "distance reversal" survives the engine repair only through the
measurement-channel artifact; without it, increasing d reduces the LER by a
factor of 7–11 per step for MWPM and UF. BP has no distance gain on the
surface code under either model.

**Fig. 4 (one-factor ablation, slope dLER/dε at d = 5, σ = 0.20).**
MWPM: gate 1.4 / 1.46, measurement 20.5 / 2.63, idle 1.3 / 1.31,
loss −1.15 / 0.51. UF: 1.4 / 1.05, 20.0 / 1.50, 1.0 / 1.06, −1.4 / 0.40.
BP: gate 18.45 / 18.9, idle 21.8 / 18.7 (the other BP slopes were not
published; repaired: measurement 15.0, loss 9.5).
The dominance of the measurement channel is mostly an artifact of the engine
defects; the remaining measurement slope is the model artifact above. The
negative loss slopes are gone.

**Figs. 5 and 6 (ranking, effect sizes).** Mean LER difference MWPM − UF over
d ∈ {3, 5, 7} and the σ grid: −0.0038 [−0.0104, 0.0033] / +0.0085
[0.0077, 0.0092] / −0.0006 [−0.0009, −0.0004] (95% binomial bootstrap). The
sign depends on the measurement-channel artifact, so the ranking of MWPM and
UF in the published model is not meaningful. MWPM is marginally better in the
consistent model. MWPM − neural is withdrawn.

**Table 2, Fig. 7 (serial versus threaded sampling, MWPM, d = 5, 4 threads,
4000 trials).** Mean |ΔLER| and correlation on the repaired engine: Pauli
0.0032 and 0.9985; GKP 0.0028 and 0.953 (published 0.0061/0.9989 and
0.0052/0.840). The serial and threaded runs use different per-trial seeds, so
ΔLER is sampling noise. Speedups depend on the machine: 1.82 (Pauli) and 1.76
(GKP) on a Mac Studio with 4 threads, against 1.34 and 1.94 published. The
claim that threading preserves the statistics survives.

## What survives and what does not

Survives: the parallelization and seeding design and its statistical
agreement; the runtime ordering of the decoders; BP being dominated; the
recommended reporting practice (Section IV.3).

Does not survive: the logical error rates; the crossing values and their
bootstrap distributions; the distance reversal; the measurement channel as the
key lever; the MWPM/UF ranking and effect size; all neural-guided results.

## Options for the authors

1. **Replace with v3 carrying a correction notice** (drafted below), the
   corrected tables, and conclusions restricted to what survives. The thesis
   (Section 6.x, `sec:cv_legacy_defects`) currently promises a revised version.
2. **Withdraw** with an arXiv withdrawal comment pointing to this notice; v1 and
   v2 remain visible.
3. **Rework** the study with a consistent noise model (the phenomenological
   or circuit-level surface-GKP models of the thesis) as a new v3 or a new
   submission. This is a new study, not a correction.

### Draft correction notice for v3 (option 1)

> **Correction.** The surface-code results of v1 and v2 were produced with the
> legacy surface engine of LiDMaS+ 1.1.0, which used a lattice that encodes no
> logical qubit, a matcher that fell back to greedy matching on instances with
> more than 24 nodes, and a single-sector failure test against the wrong
> logical vector. In addition, the measurement channel of the native GKP
> model flips syndrome bits in a single round of decoding, which leaves the
> corrected state outside the code space. The logical error rates, crossings,
> distance-gain ratios, noise-ablation slopes and decoder rankings of v1 and v2
> are therefore incorrect, and the neural-guided decoder is withdrawn. This
> version reports the results of the repaired engine
> (github.com/Gottesman-Software/lidmas_cpp, release [tag, DOI]) without the
> single-round measurement channel. The parallelization results and the
> reporting recommendations are unaffected.

## Decision and v3 (2026-12-08)

Option 1 was chosen: the preprint is unpublished, so it is corrected in place
with a v3 replacement. The v3 source is kept outside this repository
(`arxiv-2603.25757-v3/`, with the v2 source alongside). Its results come from
`examples/paper_runs/paper_02/run_v3.sh` (repaired engine, MWPM/UF/BP,
p_meas = 0, σ ∈ [0.05, 0.65], 2·10⁴ trials per point); summary tables are in
`results/thesis_erratum/paper02_v3/`.

Principal v3 results:

* Pauli calibration, d = 3, 5, 7: crossing median p_c = 0.0958 (MWPM) and
  0.0963 (UF), consistent with 0.103.
* Native GKP crossings (bootstrap medians, 2000/2000 valid): MWPM 0.513 and
  0.518, UF 0.516 and 0.515; dense window 0.511/0.524 and 0.514/0.510. The
  per-sector flip probability with the gate, idle and loss channels predicts
  σ_th ≈ 0.527 for large d.
* Pareto at d = 5, σ = 0.50: UF 2.75 s / 0.211, MWPM 3.10 s / 0.196, BP 20.3 s /
  0.985 (65% of BP corrections invalid).
* MWPM − UF = −0.0053, 5–95% interval [−0.0066, −0.0040].
* Ablation slopes at σ = 0.50: gate 4.40, idle 4.36, loss 2.78 (MWPM).
* Threading, 4 threads: Pauli 1.78×, GKP 1.60×; mean |ΔLER| 0.0032 and 0.0028,
  within sampling noise.

Workflow changes made for v3: the default decoder set no longer includes the
retired `neural_mwpm`; the ablation components are configurable
(`LIDMAS_ABLATION_COMPONENTS`); the crossing bootstrap ignores points where
both curves are saturated at 0 or 1 (BP otherwise produced a spurious
"crossing" at the edge of the window); the distance-gain heatmap uses a
diverging log scale centred on 1 and greys out cells with fewer than 10
failures; the ablation legend no longer overlaps the title.
