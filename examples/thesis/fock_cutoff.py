"""Fock-space cutoff needed to represent a finite-energy GKP state.

|0_Delta> ∝ exp(-Delta^2 n) |0_ideal>, |0_ideal> = sum_s |q = 2 s sqrt(pi)>
(vacuum variance 1/2, s_dB = -10 log10 Delta^2). The Fock amplitudes are
c_n ∝ exp(-Delta^2 n) sum_s psi_n(2 s sqrt(pi)), with psi_n the Hermite
functions. For each squeezing we report the mean photon number and the
smallest N with sum_{n<=N} |c_n|^2 >= 1 - eps (truncation infidelity eps).

Usage: python examples/thesis/fock_cutoff.py
"""
import math

import numpy as np

NMAX = 1500
S = np.arange(-40, 41)
X = 2 * S * math.sqrt(math.pi)


def hermite_functions(x: np.ndarray, nmax: int) -> np.ndarray:
    psi = np.zeros((nmax + 1, x.size))
    psi[0] = math.pi ** -0.25 * np.exp(-x ** 2 / 2)
    psi[1] = math.sqrt(2) * x * psi[0]
    for n in range(2, nmax + 1):
        psi[n] = math.sqrt(2 / n) * x * psi[n - 1] - math.sqrt((n - 1) / n) * psi[n - 2]
    return psi


def main() -> None:
    psi = hermite_functions(X, NMAX).sum(axis=1)
    n = np.arange(NMAX + 1)
    print("dB, Delta^2, nbar, nbar_approx, N(1e-2), N(1e-3), N(1e-4), tail_at_NMAX")
    for db in (8, 10, 12, 14, 16):
        d2 = 10 ** (-db / 10)
        c = np.exp(-d2 * n) * psi
        p = c ** 2
        p /= p.sum()
        cum = np.cumsum(p)
        nbar = float((n * p).sum())
        cut = [int(np.searchsorted(cum, 1 - e)) for e in (1e-2, 1e-3, 1e-4)]
        print(f"{db}, {d2:.4f}, {nbar:.2f}, {1 / (2 * d2) - 0.5:.2f}, {cut[0]}, {cut[1]}, {cut[2]}, "
              f"{1 - cum[-2]:.1e}")


if __name__ == "__main__":
    main()
