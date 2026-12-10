"""How well does Gaussian shift noise describe a finite-energy GKP state at readout?

The campaigns model the finite-energy state |0_Delta> ∝ exp(-Delta^2 n) |0_ideal> as an ideal GKP
state with Gaussian shifts of variance sigma^2 = Delta^2 / 2 per quadrature (vacuum variance 1/2,
s_dB = -10 log10 Delta^2 = -10 log10(2 sigma^2)). This script tests that model on one mode, where
the exact state is available.

For each squeezing and each codeword |mu_Delta>, mu = 0, 1, it computes the probability that
homodyne detection of q, rounded to the nearest multiple of sqrt(pi), gives the wrong logical value:

  exact, Fock    psi(q) = sum_n c_n psi_n(q), c_n ∝ exp(-Delta^2 n) sum_s psi_n(x_s), x_s = (2s + mu) sqrt(pi)
  exact, Mehler  psi(q) ∝ sum_s exp(-((q^2 + x_s^2) cosh(Delta^2) - 2 q x_s) / (2 sinh(Delta^2)))
  model          sum_m [Phi((2m + 3/2) sqrt(pi) / sigma) - Phi((2m + 1/2) sqrt(pi) / sigma)] * 2

The two exact routes share no code and must agree. The model gives the same probability for both
codewords; the exact states do not, because the envelope pulls every peak towards the origin. The
script reports both, their mean, the shift width sigma_eff at which the model reproduces the mean,
and the corresponding offset in squeezing, s_eff - s. A positive offset means the exact states read
out better than the model says. By the symmetry of the envelope under rotation in phase space, the
same numbers hold for |+_Delta> and |-_Delta> measured in p.

Also printed: the total-variation distance between the exact and the modelled distribution of the
outcome modulo 2 sqrt(pi), which is what the analog decoder sees.

Usage: python examples/thesis/fock_shift_check.py [OUT.csv]
"""
import csv
import math
import sys

import numpy as np

from fock_cutoff import hermite_functions

SQPI = math.sqrt(math.pi)
NMAX = 1500
S = np.arange(-40, 41)
PERIODS = 12                       # the grid covers |q| <= (2 PERIODS + 1) sqrt(pi)
PER_PERIOD = 4000                  # grid points per period 2 sqrt(pi); odd bins are exact index ranges
Q = (np.arange(-PERIODS * PER_PERIOD - PER_PERIOD // 2, PERIODS * PER_PERIOD + PER_PERIOD // 2) + 0.5) \
    * (2 * SQPI / PER_PERIOD)
ODD = (np.floor(Q / SQPI + 0.5).astype(int) % 2) == 1


def lattice_points(mu: int) -> np.ndarray:
    return (2 * S + mu) * SQPI


def density_fock(d2: float, lattice: np.ndarray, basis: np.ndarray) -> np.ndarray:
    c = np.exp(-d2 * np.arange(NMAX + 1)) * lattice
    psi = c @ basis
    rho = psi ** 2
    return rho / rho.sum()


def density_mehler(d2: float, mu: int) -> np.ndarray:
    XS = lattice_points(mu)
    ch, sh = math.cosh(d2), math.sinh(d2)
    # log-sum-exp over the lattice points, for small Delta^2
    e = -((Q[None, :] ** 2 + XS[:, None] ** 2) * ch - 2 * Q[None, :] * XS[:, None]) / (2 * sh)
    m = e.max()
    psi = np.exp(e - m).sum(axis=0)
    rho = psi ** 2
    return rho / rho.sum()


def density_model(sigma: float) -> np.ndarray:
    """Ideal |0> with Gaussian shifts of width sigma; lattice weights of the same envelope do not
    matter for the outcome modulo 2 sqrt(pi), so one period is replicated."""
    k = np.arange(-PERIODS - 2, PERIODS + 3)
    rho = np.exp(-(Q[None, :] - 2 * SQPI * k[:, None]) ** 2 / (2 * sigma ** 2)).sum(axis=0)
    return rho / rho.sum()


def p_model(sigma: float) -> float:
    phi = lambda x: 0.5 * (1 + math.erf(x / (sigma * math.sqrt(2))))
    return float(sum(2 * (phi((2 * m + 1.5) * SQPI) - phi((2 * m + 0.5) * SQPI)) for m in range(0, 12)))


def solve(f, lo: float, hi: float) -> float:
    """Root of an increasing function by bisection."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def fold(rho: np.ndarray) -> np.ndarray:
    return rho.reshape(-1, PER_PERIOD).sum(axis=0)


def main() -> None:
    basis = hermite_functions(Q, NMAX)
    lattice = [hermite_functions(lattice_points(mu), NMAX).sum(axis=1) for mu in (0, 1)]
    rows = []
    for db in (3, 4, 5, 6, 7, 8, 10, 12, 14):
        d2 = 10 ** (-db / 10)
        sigma = math.sqrt(d2 / 2)
        p, tv = [], []
        for mu in (0, 1):
            wrong = ODD if mu == 0 else ~ODD
            rho_f, rho_m = density_fock(d2, lattice[mu], basis), density_mehler(d2, mu)
            p_f, p_m = float(rho_f[wrong].sum()), float(rho_m[wrong].sum())
            if abs(p_f - p_m) > 1e-6 * p_m + 1e-13:
                raise SystemExit(f"{db} dB, mu={mu}: the two exact routes disagree: {p_f} vs {p_m}")
            p.append(p_m)
            model = np.roll(fold(density_model(sigma)), mu * PER_PERIOD // 2)
            tv.append(0.5 * float(np.abs(fold(rho_m) - model).sum()))
        p_g, mean = p_model(sigma), 0.5 * (p[0] + p[1])
        sigma_eff = solve(lambda s: p_model(s) - mean, 0.02, 2.0)
        s_eff = -10 * math.log10(2 * sigma_eff ** 2)
        rows.append(dict(squeezing_db=db, delta2=d2, sigma_model=sigma, p_model=p_g, p_exact_0=p[0],
                         p_exact_1=p[1], p_exact_mean=mean, ratio_0=p[0] / p_g, ratio_1=p[1] / p_g,
                         ratio_mean=mean / p_g, sigma_eff=sigma_eff, squeezing_eff_db=s_eff,
                         offset_db=s_eff - db, tv_distance_0=tv[0], tv_distance_1=tv[1]))
        r = rows[-1]
        print(f"{db:>2} dB  model={p_g:.4e}  exact |0>={p[0]:.4e} ({r['ratio_0']:.3f})  |1>={p[1]:.4e} "
              f"({r['ratio_1']:.3f})  mean ratio={r['ratio_mean']:.3f}  offset={r['offset_db']:+.3f} dB  "
              f"TV={tv[0]:.4f}, {tv[1]:.4f}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {sys.argv[1]}")


if __name__ == "__main__":
    main()
