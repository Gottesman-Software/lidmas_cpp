"""Circuit-level surface-GKP memory (reference path).

Reproduces the circuit and noise model of Noh and Chamberland,
Phys. Rev. A 101, 012316 (2020), arXiv:1908.03579, Appendix B:

* rotated distance-d surface code, d^2 data GKP modes;
* every round: two GKP-stabilizer steps (checkerboard S_q / S_p, Fig. 8,
  Eqs. B2-B8), then surface-code syndrome extraction in four time steps
  with SUM and inverse-SUM gates (Figs. 3, 4, 9, Eqs. B11-B20);
* noise: every fresh GKP state carries N[sigma_gkp]; SUM / inverse-SUM
  gates add correlated Gaussian shifts with covariances sigma^2 N^{+/-}
  (Eq. 19); idling modes and homodyne measurements add N[sigma];
* d noisy rounds followed by one ideal round; MWPM on the Z- and X-type
  3D space-time graphs; logical failure from the parity of the total
  lattice shift (Eq. B34).

Edge weights.  Noh and Chamberland derive the effective width of every
measured quantity by hand for their layout (Eqs. B22-B32).  Here the same
widths are obtained from a calibration pass in which the GKP rounding is
replaced by the identity: modulo the GKP lattice every quantity is then a
linear combination of the Gaussian sources, so its variance in the
linear pass is exactly the variance of its continuous part.  The hand
formulas serve as a check (see `noh_case1_widths`).  Weights are
log((1-p)/p) with p = p[sigma_eff](z) (analog) or p = p_err(sigma_eff)
(hard), z being the measured value modulo sqrt(pi).

Conventions: vacuum variance 1/2; s_dB = -10 log10(2 sigma_gkp^2).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .gkp_reference import (SQRT_PI, db_from_sigma, gkp_flip_probability,
                            single_mode_logical_error, wilson)

TWO_SQRT_PI = 2.0 * SQRT_PI

# Gate-noise covariances (units of sigma^2), Eq. (19) and Eqs. (B3), (B4), (B14), (B17).
# Pairs are (control-side mode, target-side mode) in the order used below.
_C_SUM_Q = np.array([[1.0, 0.5], [0.5, 4.0 / 3.0]])      # (D_q, A_q) for SUM D->A
_C_SUM_P = np.array([[4.0 / 3.0, -0.5], [-0.5, 1.0]])    # (D_p, A_p) for SUM D->A
_C_ISUM_Q = np.array([[4.0 / 3.0, -0.5], [-0.5, 1.0]])   # (D_q, A_q) for SUM^dag A->D
_C_ISUM_P = np.array([[1.0, 0.5], [0.5, 4.0 / 3.0]])     # (D_p, A_p) for SUM^dag A->D
_C_XSUM_Q = np.array([[4.0 / 3.0, 0.5], [0.5, 1.0]])     # (D_q, X_q) for SUM X->D
_C_XSUM_P = np.array([[1.0, -0.5], [-0.5, 4.0 / 3.0]])   # (D_p, X_p) for SUM X->D


def _r(z: np.ndarray, s: float) -> np.ndarray:
    """R_s(z) = z - s*floor(z/s + 1/2), Eq. (B8)."""
    return z - s * np.floor(z / s + 0.5)


@dataclass
class RotatedLayout:
    """Rotated surface code in the layout of Noh and Chamberland (Fig. 3).

    Data (i, j), 0 <= i, j < d, index k = i*d + j (k+1 in the paper).
    Plaquette with top-left corner (a, b): Z-type if a+b is odd, X-type if
    even.  Corners TL=(a,b), TR=(a,b+1), BL=(a+1,b), BR=(a+1,b+1).  Z-type
    boundary plaquettes lie on the left and right, X-type on top and bottom.
    X-type stabilizers carry daggers on TL and BR (Eq. 14).
    Time steps 3-6: Z-type TR, b, c, BL; X-type TR, c, b, BL, where
    order='tl_br' means b=TL, c=BR and order='br_tl' the reverse.
    """

    d: int
    order: str = "br_tl"
    z_steps: np.ndarray = field(init=False, repr=False)  # (4, mz) data index or -1
    x_steps: np.ndarray = field(init=False, repr=False)  # (4, mx)
    hz: np.ndarray = field(init=False, repr=False)       # (mz, n)
    hx: np.ndarray = field(init=False, repr=False)       # (mx, n)
    step1_q: np.ndarray = field(init=False, repr=False)  # data measuring S_q in GKP step 1

    def __post_init__(self) -> None:
        d = self.d
        if d < 3 or d % 2 == 0:
            raise ValueError("d must be odd and >= 3")
        n = d * d

        def idx(i: int, j: int) -> int:
            return i * d + j if (0 <= i < d and 0 <= j < d) else -1

        zs, xs = [], []
        for a in range(-1, d):
            for b in range(-1, d):
                corners = {"TL": idx(a, b), "TR": idx(a, b + 1),
                           "BL": idx(a + 1, b), "BR": idx(a + 1, b + 1)}
                present = [c for c in corners.values() if c >= 0]
                if len(present) < 2:
                    continue
                ztype = (a + b) % 2 != 0
                bulk = 0 <= a <= d - 2 and 0 <= b <= d - 2
                if not bulk:
                    if ztype and not (b in (-1, d - 1) and 0 <= a <= d - 2):
                        continue
                    if not ztype and not (a in (-1, d - 1) and 0 <= b <= d - 2):
                        continue
                (zs if ztype else xs).append(corners)
        bpos, cpos = ("TL", "BR") if self.order == "tl_br" else ("BR", "TL")
        zorder = ["TR", bpos, cpos, "BL"]
        xorder = ["TR", cpos, bpos, "BL"]
        self.z_steps = np.array([[p[c] for p in zs] for c in zorder], dtype=np.int64)
        self.x_steps = np.array([[p[c] for p in xs] for c in xorder], dtype=np.int64)
        self.hz = np.zeros((len(zs), n), dtype=np.uint8)
        self.hx = np.zeros((len(xs), n), dtype=np.uint8)
        for r, p in enumerate(zs):
            for c in p.values():
                if c >= 0:
                    self.hz[r, c] = 1
        for r, p in enumerate(xs):
            for c in p.values():
                if c >= 0:
                    self.hx[r, c] = 1
        for t in range(4):
            used = np.concatenate([self.z_steps[t][self.z_steps[t] >= 0],
                                   self.x_steps[t][self.x_steps[t] >= 0]])
            if len(np.unique(used)) != len(used):
                raise RuntimeError(f"data mode used twice in step {t + 3}")
        ii, jj = np.divmod(np.arange(n), d)
        # paper: S_q for odd k (1-indexed) in step 1, i.e. even 0-indexed k
        self.step1_q = (np.arange(n) % 2) == 0
        assert self.hz.shape[0] == self.hx.shape[0] == (n - 1) // 2
        del ii, jj

    @property
    def n(self) -> int:
        return self.d * self.d


@dataclass
class Record:
    """Measured quantities of all rounds, shape (shots, rounds, ...)."""

    data_q: np.ndarray   # value of the S_q measurement of every data mode (pre-rounding)
    data_p: np.ndarray
    syn_z: np.ndarray    # Z-type syndrome ancilla q before homodyne (pre-rounding)
    syn_x: np.ndarray    # X-type syndrome ancilla p
    final_q: np.ndarray  # data q after the ideal round (multiples of sqrt(pi))
    final_p: np.ndarray


def simulate(lay: RotatedLayout, sigma_gkp: float, sigma: float, shots: int,
             rng: np.random.Generator, linear: bool = False) -> Record:
    """Run d noisy rounds and one ideal round.  linear=True replaces R by identity."""
    d, n = lay.d, lay.n
    mz = lay.hz.shape[0]
    rounds = d + 1
    Dq = np.zeros((shots, n))
    Dp = np.zeros((shots, n))
    rec_dq = np.empty((shots, rounds, n))
    rec_dp = np.empty((shots, rounds, n))
    rec_z = np.empty((shots, rounds, mz))
    rec_x = np.empty((shots, rounds, mz))
    rnd = (lambda z: z) if linear else (lambda z: _r(z, SQRT_PI))

    def g(shape, s):
        return rng.normal(0.0, s, size=shape) if s > 0 else np.zeros(shape)

    def g2(cov, s, m):
        if s == 0:
            return np.zeros((shots, m)), np.zeros((shots, m))
        L = np.linalg.cholesky(cov) * s
        u = rng.normal(size=(shots, m, 2)) @ L.T
        return u[..., 0], u[..., 1]

    for r in range(rounds):
        sg, sc = (sigma_gkp, sigma) if r < d else (0.0, 0.0)
        # --- GKP-stabilizer steps 1 and 2 -------------------------------
        for step in (0, 1):
            qmask = lay.step1_q if step == 0 else ~lay.step1_q
            Dq += g((shots, n), sc)               # B2 idle during preparation
            Dp += g((shots, n), sc)
            Aq = g((shots, n), sg)
            Ap = g((shots, n), sg)
            # S_q: SUM D->A (B3); S_p: SUM^dag A->D (B4)
            Aq = np.where(qmask, Aq + Dq, Aq)
            Dq = np.where(qmask, Dq, Dq - Aq)
            Dp = np.where(qmask, Dp - Ap, Dp)
            Ap = np.where(qmask, Ap, Ap + Dp)
            nq1, nq2 = g2(_C_SUM_Q, sc, n)
            np1, np2 = g2(_C_SUM_P, sc, n)
            iq1, iq2 = g2(_C_ISUM_Q, sc, n)
            ip1, ip2 = g2(_C_ISUM_P, sc, n)
            Dq += np.where(qmask, nq1, iq1)
            Aq += np.where(qmask, nq2, iq2)
            Dp += np.where(qmask, np1, ip1)
            Ap += np.where(qmask, np2, ip2)
            for arr in (Dq, Dp, Aq, Ap):          # B5
                arr += g((shots, n), sc)
            if step == 0:
                rec_dq[:, r, qmask] = Aq[:, qmask]
                rec_dp[:, r, ~qmask] = Ap[:, ~qmask]
            else:
                rec_dq[:, r, qmask] = Aq[:, qmask]
                rec_dp[:, r, ~qmask] = Ap[:, ~qmask]
            Dq = np.where(qmask, Dq - rnd(Aq), Dq)  # B6, B7
            Dp = np.where(qmask, Dp, Dp - rnd(Ap))
        # --- surface-code syndrome extraction, steps 3-6 -----------------
        Dq += g((shots, n), sc)                   # B11
        Dp += g((shots, n), sc)
        Zq = g((shots, mz), sg)
        Zp = g((shots, mz), sg)
        Xq = g((shots, mz), sg)
        Xp = g((shots, mz), sg)
        for t in range(4):
            touched = np.zeros(n, dtype=bool)
            zi = lay.z_steps[t]
            za = zi >= 0
            k = zi[za]
            touched[k] = True
            # SUM D->Z (B12)
            Zq[:, za] += Dq[:, k]
            Dp[:, k] -= Zp[:, za]
            a1, a2 = g2(_C_SUM_Q, sc, len(k))
            b1, b2 = g2(_C_SUM_P, sc, len(k))
            Dq[:, k] += a1
            Zq[:, za] += a2
            Dp[:, k] += b1
            Zp[:, za] += b2
            Zq[:, ~za] += g((shots, int((~za).sum())), sc)   # B13
            Zp[:, ~za] += g((shots, int((~za).sum())), sc)
            xi = lay.x_steps[t]
            xa = xi >= 0
            k = xi[xa]
            touched[k] = True
            if t in (0, 3):   # SUM X->D (B14)
                Dq[:, k] += Xq[:, xa]
                Xp[:, xa] -= Dp[:, k]
                a1, a2 = g2(_C_XSUM_Q, sc, len(k))
                b1, b2 = g2(_C_XSUM_P, sc, len(k))
            else:             # SUM^dag X->D (B17)
                Dq[:, k] -= Xq[:, xa]
                Xp[:, xa] += Dp[:, k]
                a1, a2 = g2(_C_ISUM_Q, sc, len(k))
                b1, b2 = g2(_C_ISUM_P, sc, len(k))
            Dq[:, k] += a1
            Xq[:, xa] += a2
            Dp[:, k] += b1
            Xp[:, xa] += b2
            Xq[:, ~xa] += g((shots, int((~xa).sum())), sc)   # B15, B18
            Xp[:, ~xa] += g((shots, int((~xa).sum())), sc)
            idle = ~touched                                   # B16
            Dq[:, idle] += g((shots, int(idle.sum())), sc)
            Dp[:, idle] += g((shots, int(idle.sum())), sc)
        for arr in (Dq, Dp, Zq, Zp, Xq, Xp):      # B19
            arr += g(arr.shape, sc)
        rec_z[:, r] = Zq
        rec_x[:, r] = Xp
    return Record(rec_dq, rec_dp, rec_z, rec_x, Dq.copy(), Dp.copy())


def syndrome_bits(x: np.ndarray) -> np.ndarray:
    """Eq. (B20): -1 (bit 1) if |R_{2 sqrt(pi)}(x)| > sqrt(pi)/2."""
    return (np.abs(_r(x, TWO_SQRT_PI)) > SQRT_PI / 2).astype(np.uint8)


def calibrate(lay: RotatedLayout, sigma_gkp: float, sigma: float, shots: int,
              seed: int) -> dict[str, np.ndarray]:
    """Effective widths of every measured quantity from the linear pass."""
    rec = simulate(lay, sigma_gkp, sigma, shots, np.random.default_rng(seed), linear=True)
    return {"data_q": rec.data_q.std(axis=0), "data_p": rec.data_p.std(axis=0),
            "syn_z": rec.syn_z.std(axis=0), "syn_x": rec.syn_x.std(axis=0)}


def noh_case1_widths(lay: RotatedLayout, sigma_gkp: float) -> dict[str, np.ndarray]:
    """Hand-derived widths of Noh and Chamberland (Eqs. B22-B32) for sigma = 0.

    Rounds 2..d only.  Returns arrays over data modes (horizontal) and
    syndrome ancillas (vertical) in units of sigma_gkp^2 for comparison.
    """
    d, n = lay.d, lay.n
    k1 = np.arange(n) + 1
    hz = np.full(n, 5.0)
    hz[(k1 % d == 1) | (k1 % d == 0)] = 4.0
    hx = np.full(n, 5.0)
    hx[(k1 <= d) | (k1 > n - d)] = 4.0
    return {"data_q": hz, "data_p": hx}


# ---------------------------------------------------------------------------
# Space-time decoding


@dataclass
class SpaceTimeGraph:
    h: object          # scipy.sparse csc (detectors x edges)
    obs: object        # scipy.sparse csc (1 x edges)
    n_h: int           # number of horizontal edges ((d+1) * n)


def space_time_graph(hcheck: np.ndarray, rounds: int) -> SpaceTimeGraph:
    import scipy.sparse as sp

    m, n = hcheck.shape
    rows, cols = [], []
    e = 0
    for r in range(rounds):                       # horizontal: data error in round r
        for k in range(n):
            for c in np.nonzero(hcheck[:, k])[0]:
                rows.append(r * m + c)
                cols.append(e)
            e += 1
    n_h = e
    for r in range(rounds - 1):                   # vertical: measurement error in round r
        for c in range(m):
            rows += [r * m + c, (r + 1) * m + c]
            cols += [e, e]
            e += 1
    h = sp.csc_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                      shape=(rounds * m, e))
    obs = sp.csc_matrix((np.ones(n_h, dtype=np.uint8), (np.zeros(n_h, int), np.arange(n_h))),
                        shape=(1, e))
    return SpaceTimeGraph(h, obs, n_h)


def _llr(p: np.ndarray, kind: str = "llr") -> np.ndarray:
    """Edge weight from a flip probability: log((1-p)/p), or -log p as in Noh and Chamberland."""
    p = np.clip(p, 1e-15, 0.5)
    if kind == "neglog":
        return -np.log(p)
    return np.log((1.0 - p) / p)


def _perr(s: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda x: single_mode_logical_error(float(max(x, 1e-9))))(s)


def decode_sector(graph: SpaceTimeGraph, bits: np.ndarray, data_meas: np.ndarray,
                  syn_meas: np.ndarray, w_data: np.ndarray, w_syn: np.ndarray,
                  final_shift: np.ndarray, decoder: str, weights: str = "llr") -> int:
    """Count logical failures of one sector.

    bits: (shots, rounds, m) syndrome bits; data_meas (shots, rounds, n) and
    syn_meas (shots, rounds, m) measured values; w_data, w_syn effective widths.
    """
    import pymatching

    shots, rounds, m = bits.shape
    det = bits.copy()
    det[:, 1:] ^= bits[:, :-1]
    det = det.reshape(shots, -1)
    total = np.rint(final_shift / SQRT_PI).astype(np.int64).sum(axis=1) % 2
    if decoder == "hard":
        w = np.concatenate([_llr(_perr(w_data.ravel()), weights), _llr(_perr(w_syn[:-1].ravel()), weights)])
        mt = pymatching.Matching.from_check_matrix(graph.h, weights=w, faults_matrix=graph.obs)
        pred = mt.decode_batch(det)[:, 0]
        return int((pred.astype(np.int64) ^ total).sum())
    if decoder != "analog":
        raise ValueError(decoder)
    sd = np.maximum(w_data, 1e-9)
    ss = np.maximum(w_syn[:-1], 1e-9)
    zd = _r(data_meas, SQRT_PI)
    zs = _r(syn_meas[:, :-1], SQRT_PI)
    fails = 0
    for s in range(shots):
        if not det[s].any():
            fails += int(total[s])
            continue
        pd = _flip_prob(zd[s], sd)
        ps = _flip_prob(zs[s], ss)
        w = np.concatenate([_llr(pd, weights).ravel(), _llr(ps, weights).ravel()])
        mt = pymatching.Matching.from_check_matrix(graph.h, weights=w, faults_matrix=graph.obs)
        fails += int(mt.decode(det[s])[0] ^ total[s])
    return fails


def _flip_prob(z: np.ndarray, s: np.ndarray, mmax: int = 4) -> np.ndarray:
    """p[s](z) of Eq. (11) with a per-element width s."""
    mm = np.arange(-mmax, mmax + 1)
    logw = -((z[..., None] + mm * SQRT_PI) ** 2) / (2.0 * s[..., None] ** 2)
    logw -= logw.max(axis=-1, keepdims=True)
    w = np.exp(logw)
    return w[..., (mm % 2) == 1].sum(axis=-1) / w.sum(axis=-1)


@dataclass
class PointResult:
    d: int
    sigma_gkp: float
    sigma: float
    decoder: str
    shots: int
    seed: int
    fail_x: int
    fail_z: int
    seconds: float


_CAL_CACHE: dict = {}


def run_point(d: int, sigma_gkp: float, sigma: float, shots: int, decoder: str, seed: int,
              cal_shots: int = 20000, order: str = "br_tl", chunk: int = 20000,
              weights: str = "llr") -> PointResult:
    t0 = time.perf_counter()
    lay = RotatedLayout(d, order)
    key = (d, round(sigma_gkp, 12), round(sigma, 12), order, cal_shots)
    if key not in _CAL_CACHE:
        # The calibration seed depends only on the point, so the weights (and hence the
        # results) do not depend on which worker process handles which block.
        cal_seed = zlib.crc32(repr(key).encode())
        _CAL_CACHE[key] = calibrate(lay, sigma_gkp, sigma, cal_shots, cal_seed)
    cal = _CAL_CACHE[key]
    rounds = d + 1
    gz = space_time_graph(lay.hz, rounds)
    gx = space_time_graph(lay.hx, rounds)
    rng = np.random.default_rng(seed)
    fx = fz = 0
    done = 0
    while done < shots:
        b = min(chunk, shots - done)
        rec = simulate(lay, sigma_gkp, sigma, b, rng)
        # q shifts = X errors, detected by Z-type checks; p shifts = Z errors, X-type checks
        fx += decode_sector(gz, syndrome_bits(rec.syn_z), rec.data_q, rec.syn_z,
                            cal["data_q"], cal["syn_z"], rec.final_q, decoder, weights)
        fz += decode_sector(gx, syndrome_bits(rec.syn_x), rec.data_p, rec.syn_x,
                            cal["data_p"], cal["syn_x"], rec.final_p, decoder, weights)
        done += b
    return PointResult(d, sigma_gkp, sigma, decoder, shots, seed, fx, fz,
                       time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# CLI


def _parse(text: str) -> list[float]:
    if ":" in text:
        a, b, s = (float(x) for x in text.split(":"))
        k = int(round((b - a) / s))
        return [round(a + i * s, 10) for i in range(k + 1)]
    return [float(x) for x in text.split(",")]


def _job(t):
    d, sg, sc, shots, decoder, seed, order, weights = t
    return run_point(d, sg, sc, shots, decoder, seed, order=order, weights=weights)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d", required=True)
    ap.add_argument("--sigma-gkp", required=True, help="list a,b,c or range a:b:step")
    ap.add_argument("--sigma", default="0",
                    help="circuit noise width (Noh's sigma): one value, 'same' (= sigma_gkp), "
                         "or a list paired element-wise with --sigma-gkp")
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--decoder", choices=["analog", "hard"], default="analog")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--block", type=int, default=50000,
                    help="shots per independently seeded job; results do not depend on --workers")
    ap.add_argument("--order", choices=["tl_br", "br_tl"], default="br_tl")
    ap.add_argument("--weights", choices=["llr", "neglog"], default="llr")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = [int(x) for x in a.d.split(",")]
    sgs = _parse(a.sigma_gkp)
    if a.sigma == "same":
        scs = list(sgs)
    else:
        scs = _parse(a.sigma)
        if len(scs) == 1:
            scs = scs * len(sgs)
        elif len(scs) != len(sgs):
            ap.error("--sigma list must have one value or as many as --sigma-gkp")
    jobs, keys = [], []
    for d in ds:
        for i, (sg, sc) in enumerate(zip(sgs, scs)):
            nblk = -(-a.shots // a.block)
            for j in range(nblk):
                per = min(a.block, a.shots - j * a.block)
                seed = (a.seed * 1_000_003 + d * 10_007 + i * 101 + j) & 0x7FFFFFFF
                jobs.append((d, sg, sc, per, a.decoder, seed, a.order, a.weights))
                keys.append((d, sg, sc))
    t0 = time.perf_counter()
    agg: dict = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for key, res in zip(keys, ex.map(_job, jobs)):
            s = agg.setdefault(key, [0, 0, 0, 0.0])
            s[0] += res.shots
            s[1] += res.fail_x
            s[2] += res.fail_z
            s[3] += res.seconds
    wall = time.perf_counter() - t0
    fields = ["d", "sigma_gkp", "sigma", "db_gkp", "decoder", "shots", "seed", "fail_x", "fail_z",
              "ler_mean", "ler_lo", "ler_hi", "cpu_seconds"]
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for (d, sg, sc), (sh, fx, fz, sec) in agg.items():
            k = fx + fz
            lo, hi = wilson(k, 2 * sh)
            w.writerow([d, sg, sc, round(db_from_sigma(sg), 6), a.decoder, sh, a.seed, fx, fz,
                        k / (2 * sh), lo, hi, round(sec, 3)])
    manifest = {
        "tool": "lidmas.gkp_circuit", "model": "circuit-level surface-GKP (Noh & Chamberland 2020, App. B)",
        "decoder": a.decoder, "weights": ("log((1-p)/p)" if a.weights == "llr" else "-log p") + ", widths from linear calibration pass",
        "order": a.order, "shots": a.shots, "block": a.block, "seed": a.seed,
        "workers": a.workers, "wall_seconds": round(wall, 3), "argv": sys.argv[1:] if argv is None else argv,
        "conventions": "vacuum variance 1/2; s_dB=-10log10(2 sigma_gkp^2)",
    }
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {a.out} ({wall:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
