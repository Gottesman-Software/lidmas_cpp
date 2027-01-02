"""Reference simulator for surface-GKP codes under Gaussian displacement noise.

This module is the *serial reference path* for LiDMaS+: a small, independently
checkable implementation against which optimized C++ paths are validated
(serial-versus-optimized agreement testing).

A second model, ``run_point_phenomenological``, adds noisy syndrome rounds
(d noisy rounds + one perfect round, space-time MWPM); see its docstring.

Model (code capacity, ideal GKP syndrome extraction):
  * each data mode of a planar surface code suffers independent Gaussian shifts
    xi_q, xi_p ~ N(0, sigma^2);
  * GKP correction rounds each shift to the nearest multiple of sqrt(pi); an odd
    multiple is a logical X (from xi_q) or Z (from xi_p) flip of that mode;
  * the outer surface code is decoded with minimum-weight perfect matching
    (PyMatching), either with uniform weights ("hard") or with per-mode
    log-likelihood weights computed from the analog GKP residual ("analog").

Conventions (see thesis Ch. 2): vacuum quadrature variance 1/2;
finite squeezing s_dB = -10 log10(Delta^2) with sigma^2 = Delta^2 / 2;
pure loss followed by amplification gives sigma^2 = (1 - eta) / eta.

Requires numpy and pymatching (optional dependencies of the lidmas package).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SQRT_PI = math.sqrt(math.pi)

# ---------------------------------------------------------------------------
# Noise parameterizations
# ---------------------------------------------------------------------------


def sigma_from_db(s_db: float) -> float:
    """Shift std. dev. of a finite-energy GKP state with squeezing s_db (dB)."""
    delta2 = 10.0 ** (-s_db / 10.0)
    return math.sqrt(delta2 / 2.0)


def db_from_sigma(sigma: float) -> float:
    return -10.0 * math.log10(2.0 * sigma * sigma)


def sigma_from_loss(eta: float) -> float:
    """Pure loss eta followed by quantum-limited amplification (G = 1/eta)."""
    if not 0.0 < eta <= 1.0:
        raise ValueError("eta must be in (0, 1]")
    return math.sqrt((1.0 - eta) / eta)


def combine_sigmas(*sigmas: float) -> float:
    """Independent Gaussian displacement channels add in variance."""
    return math.sqrt(sum(s * s for s in sigmas))


def single_mode_logical_error(sigma: float, kmax: int = 50) -> float:
    """Exact single-mode GKP logical error probability (one quadrature)."""
    a = SQRT_PI / (2.0 * math.sqrt(2.0) * sigma)
    ok = 0.5 * sum(
        math.erf((4 * k + 1) * a) - math.erf((4 * k - 1) * a) for k in range(-kmax, kmax + 1)
    )
    return 1.0 - ok


# ---------------------------------------------------------------------------
# Planar surface code [[d^2 + (d-1)^2, 1, d]]
# ---------------------------------------------------------------------------


@dataclass
class PlanarSurfaceCode:
    """Planar surface code with rough left/right and smooth top/bottom boundaries.

    Vertices form a d x (d-1) grid (d rows, d-1 columns). Horizontal edges:
    d per row (including one dangling edge at each end), index y*d + j.
    Vertical edges: d-1 per gap between rows, index d*d + y*(d-1) + x.

    hx: X-type stars on vertices (detect Z errors).
    hz: Z-type plaquettes on faces (detect X errors).
    x_logical: support of logical X (a column of horizontal edges).
    z_logical: support of logical Z (a row of horizontal edges).
    A residual X error is a logical failure iff it overlaps z_logical oddly;
    a residual Z error is a logical failure iff it overlaps x_logical oddly.
    """

    d: int
    hx: np.ndarray = field(init=False, repr=False)
    hz: np.ndarray = field(init=False, repr=False)
    x_logical: np.ndarray = field(init=False, repr=False)
    z_logical: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        d = self.d
        if d < 2:
            raise ValueError("d must be >= 2")
        n = d * d + (d - 1) * (d - 1)

        def h(j: int, y: int) -> int:
            return y * d + j

        def v(x: int, y: int) -> int:
            return d * d + y * (d - 1) + x

        hx = []
        for y in range(d):
            for x in range(d - 1):
                row = np.zeros(n, dtype=np.uint8)
                row[h(x, y)] = 1
                row[h(x + 1, y)] = 1
                if y >= 1:
                    row[v(x, y - 1)] = 1
                if y <= d - 2:
                    row[v(x, y)] = 1
                hx.append(row)
        hz = []
        for y in range(d - 1):
            for j in range(d):
                row = np.zeros(n, dtype=np.uint8)
                row[h(j, y)] = 1
                row[h(j, y + 1)] = 1
                if j >= 1:
                    row[v(j - 1, y)] = 1
                if j <= d - 2:
                    row[v(j, y)] = 1
                hz.append(row)
        self.hx = np.array(hx, dtype=np.uint8)
        self.hz = np.array(hz, dtype=np.uint8)
        self.x_logical = np.zeros(n, dtype=np.uint8)
        self.z_logical = np.zeros(n, dtype=np.uint8)
        for y in range(d):
            self.x_logical[h(0, y)] = 1
        for j in range(d):
            self.z_logical[h(j, 0)] = 1

    @property
    def n(self) -> int:
        return self.hx.shape[1]


def gf2_rank(m: np.ndarray) -> int:
    a = (m.copy() % 2).astype(np.uint8)
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(a[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        if p != r:
            a[[r, p]] = a[[p, r]]
        mask = a[:, c].astype(bool)
        mask[r] = False
        a[mask] ^= a[r]
        r += 1
        if r == rows:
            break
    return r


def code_dimension(code: PlanarSurfaceCode) -> int:
    return code.n - gf2_rank(code.hx) - gf2_rank(code.hz)


# ---------------------------------------------------------------------------
# Sampling and decoding
# ---------------------------------------------------------------------------


def gkp_flip_probability(residual: np.ndarray, sigma: float, mmax: int = 6) -> np.ndarray:
    """P(odd lattice shift | analog residual r) under N(0, sigma^2) shift noise.

    The GKP correction leaves a residual shift m*sqrt(pi) with m unknown;
    P(m | r) is proportional to exp(-(r + m sqrt(pi))^2 / (2 sigma^2)).
    """
    r = residual[..., None]
    m = np.arange(-mmax, mmax + 1)
    logw = -((r + m * SQRT_PI) ** 2) / (2.0 * sigma * sigma)
    logw -= logw.max(axis=-1, keepdims=True)
    w = np.exp(logw)
    odd = (m % 2) == 1
    return w[..., odd].sum(axis=-1) / w.sum(axis=-1)


def sample_gkp(rng: np.random.Generator, shots: int, n: int, sigma: float):
    """Return (flips, residuals) for one quadrature: shape (shots, n)."""
    xi = rng.normal(0.0, sigma, size=(shots, n))
    k = np.rint(xi / SQRT_PI)
    flips = (np.abs(k).astype(np.int64) % 2).astype(np.uint8)
    residual = xi - k * SQRT_PI
    return flips, residual


@dataclass
class SectorResult:
    shots: int
    failures: int


def _decode_sector(h: np.ndarray, logical: np.ndarray, flips: np.ndarray,
                   residual: np.ndarray, sigma: float, decoder: str) -> int:
    import pymatching

    syndromes = (flips @ h.T) % 2
    if decoder == "hard":
        matching = pymatching.Matching.from_check_matrix(h)
        pred = matching.decode_batch(syndromes.astype(np.uint8))
    elif decoder == "analog":
        p = np.clip(gkp_flip_probability(residual, sigma), 1e-12, 0.5)
        weights = np.log((1.0 - p) / p)
        pred = np.empty_like(flips)
        for s in range(flips.shape[0]):
            if not syndromes[s].any():
                pred[s] = 0
                continue
            m = pymatching.Matching.from_check_matrix(h, weights=weights[s])
            pred[s] = m.decode(syndromes[s].astype(np.uint8))
    else:
        raise ValueError(f"unknown decoder {decoder!r}")
    residual_err = (flips ^ pred.astype(np.uint8))
    fails = (residual_err @ logical) % 2
    return int(fails.sum())


def run_point(d: int, sigma: float, shots: int, decoder: str, seed: int):
    code = PlanarSurfaceCode(d)
    rng = np.random.default_rng(seed)
    fx, rx = sample_gkp(rng, shots, code.n, sigma)  # q-shifts -> X flips
    fz, rz = sample_gkp(rng, shots, code.n, sigma)  # p-shifts -> Z flips
    # X errors are detected by Z checks (hz); failure if they anticommute with logical Z.
    fail_x = _decode_sector(code.hz, code.z_logical, fx, rx, sigma, decoder)
    fail_z = _decode_sector(code.hx, code.x_logical, fz, rz, sigma, decoder)
    return SectorResult(shots, fail_x), SectorResult(shots, fail_z)


# ---------------------------------------------------------------------------
# Phenomenological model: noisy syndrome rounds
# ---------------------------------------------------------------------------


def _phenom_sector(h: np.ndarray, logical: np.ndarray, p_data: float, p_meas: float,
                   rounds: int, shots: int, rng: np.random.Generator,
                   batch: int = 4096) -> int:
    """Failures of one sector under the phenomenological model.

    ``rounds`` noisy syndrome measurements are followed by one perfect round.
    Before each of the rounds + 1 measurements every data qubit flips with
    probability p_data; each noisy measurement outcome flips with probability
    p_meas. Detection events are differences of consecutive outcomes and are
    decoded on the (rounds + 1)-layer space-time graph by exact MWPM.
    Detector index = layer * n_checks + check (PyMatching's convention).
    """
    import pymatching

    m_checks, n = h.shape
    layers = rounds + 1
    matching = pymatching.Matching.from_check_matrix(
        h, error_probabilities=max(p_data, 1e-15), repetitions=layers,
        measurement_error_probabilities=max(p_meas, 1e-15))
    hT = h.T.astype(np.uint8)
    fails = 0
    done = 0
    while done < shots:
        b = min(batch, shots - done)
        flips = (rng.random((b, layers, n)) < p_data).astype(np.uint8)
        cum = np.bitwise_xor.accumulate(flips, axis=1)            # error before each measurement
        synd = (cum.reshape(b * layers, n) @ hT % 2).reshape(b, layers, m_checks).astype(np.uint8)
        if p_meas > 0:
            meas_err = (rng.random((b, rounds, m_checks)) < p_meas).astype(np.uint8)
            synd[:, :rounds] ^= meas_err                          # last layer is perfect
        det = synd.copy()
        det[:, 1:] ^= synd[:, :-1]
        pred = matching.decode_batch(det.reshape(b, layers * m_checks))
        residual = cum[:, -1] ^ pred.astype(np.uint8)
        fails += int(((residual @ logical) % 2).sum())
        done += b
    return fails


def run_point_phenomenological(d: int, p_data: float, p_meas: float, shots: int, seed: int,
                               rounds: int | None = None):
    """Both sectors of the planar code under phenomenological noise (rounds = d by default)."""
    code = PlanarSurfaceCode(d)
    rng = np.random.default_rng(seed)
    t = d if rounds is None else rounds
    fx = _phenom_sector(code.hz, code.z_logical, p_data, p_meas, t, shots, rng)
    fz = _phenom_sector(code.hx, code.x_logical, p_data, p_meas, t, shots, rng)
    return SectorResult(shots, fx), SectorResult(shots, fz)


def gkp_phenomenological_rates(sigma_data: float, sigma_meas: float) -> tuple[float, float]:
    """Map GKP shift widths to per-round data and measurement flip probabilities.

    Assumes each GKP correction round removes the sub-lattice residual (ideal
    rounding), so per-round digitized flips are independent with the
    single-mode probability of Eq. (gkp_pl); the ancilla's own shift width
    sets the syndrome-bit error rate.
    """
    return single_mode_logical_error(sigma_data), single_mode_logical_error(sigma_meas)


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - hw), min(1.0, c + hw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_range(text: str) -> list[float]:
    if ":" in text:
        a, b, s = (float(t) for t in text.split(":"))
        k = int(round((b - a) / s))
        return [round(a + i * s, 10) for i in range(k + 1)]
    return [float(t) for t in text.split(",")]


def _run_job(t):
    phenom, d, sigma, sm, shots, decoder, seed, rounds = t
    if phenom:
        p_d, p_m = gkp_phenomenological_rates(sigma, sm)
        return run_point_phenomenological(d, p_d, p_m, shots, seed, rounds)
    return run_point(d, sigma, shots, decoder, seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d", default="3,5,7", help="comma-separated distances")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sigma", help="start:stop:step or comma list")
    g.add_argument("--db", help="squeezing in dB, start:stop:step or list")
    ap.add_argument("--shots", type=int, default=10000)
    ap.add_argument("--decoder", choices=["hard", "analog"], default="hard")
    ap.add_argument("--noise", choices=["code_capacity", "phenomenological"], default="code_capacity")
    ap.add_argument("--sigma-meas", dest="sigma_meas",
                    help="phenomenological: measurement shift widths, paired element-wise with --sigma")
    ap.add_argument("--rounds", type=int, default=None, help="phenomenological: noisy rounds (default d)")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--workers", type=int, default=1,
                    help="processes over points; results do not depend on this (per-point seeds)")
    ap.add_argument("--out", required=True,
                    help="CSV output with a .json manifest alongside. Missing directories are created.")
    args = ap.parse_args(argv)

    ds = [int(t) for t in args.d.split(",")]
    if args.sigma:
        sigmas = _parse_range(args.sigma)
    else:
        sigmas = [sigma_from_db(x) for x in _parse_range(args.db)]
    phenom = args.noise == "phenomenological"
    if phenom:
        if args.decoder != "hard":
            ap.error("phenomenological noise supports --decoder hard only")
        sig_meas = _parse_range(args.sigma_meas) if args.sigma_meas else list(sigmas)
        if len(sig_meas) != len(sigmas):
            ap.error("--sigma-meas must have as many entries as --sigma")
    else:
        sig_meas = [0.0] * len(sigmas)

    out = Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        ap.error(f"--out: cannot create output directory: {exc}")

    rows = []
    t0 = time.time()
    jobs = [(d, sigma, sm, args.seed + 1000003 * di + 7919 * si)
            for di, d in enumerate(ds) for si, (sigma, sm) in enumerate(zip(sigmas, sig_meas))]
    task = [(phenom, d, sigma, sm, args.shots, args.decoder, seed, args.rounds)
            for d, sigma, sm, seed in jobs]
    if args.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(_run_job, task, chunksize=1)
    else:
        results = [_run_job(t) for t in task]
    for (d, sigma, sm, seed), (rx, rz) in zip(jobs, results):
        ler = (rx.failures + rz.failures) / (2 * args.shots)  # per-sector average
        lo, hi = wilson(rx.failures, args.shots)
        row = dict(d=d, sigma=sigma, db=db_from_sigma(sigma), decoder=args.decoder,
                   shots=args.shots, seed=seed, fail_x=rx.failures, fail_z=rz.failures,
                   ler_x=rx.failures / args.shots, ler_x_lo=lo, ler_x_hi=hi,
                   ler_z=rz.failures / args.shots, ler_mean=ler,
                   p_mode=single_mode_logical_error(sigma))
        if phenom:
            row.update(noise="phenomenological", sigma_meas=sm,
                       p_meas=single_mode_logical_error(sm),
                       rounds=d if args.rounds is None else args.rounds)
        rows.append(row)
        print(f"d={d} sigma={sigma:.4f} ({db_from_sigma(sigma):.2f} dB) "
              f"LER_X={rx.failures/args.shots:.4g} LER_Z={rz.failures/args.shots:.4g}",
              file=sys.stderr)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import pymatching
    manifest = dict(tool="lidmas.gkp_reference", argv=sys.argv if argv is None else argv,
                    python=platform.python_version(), numpy=np.__version__,
                    pymatching=pymatching.__version__, platform=platform.platform(),
                    wall_seconds=round(time.time() - t0, 2), csv=out.name, workers=args.workers,
                    model=("phenomenological surface-GKP: d noisy syndrome rounds + 1 perfect round, "
                           "per-round data/measurement flips from single-mode GKP rates")
                    if phenom else "code-capacity surface-GKP, iid Gaussian shifts, ideal GKP syndrome",
                    conventions="vacuum variance 1/2; s_dB=-10log10(Delta^2); sigma^2=Delta^2/2")
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
