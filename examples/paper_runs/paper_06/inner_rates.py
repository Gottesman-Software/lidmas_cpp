"""Per-sector flip probability of the hexagonal and tesseract GKP inner codes.

hex   one mode, logical lattice a(1,0), a(1/2, sqrt3/2), a = sqrt(2 pi / sqrt 3);
      Monte Carlo, closest point by rounding and a neighbour search. The X
      sector flips when the coefficient of the first basis vector is odd.
tess  two modes, hypercubic logical lattice of side a = 2^(1/4) sqrt(pi); the
      X flip is the parity of n0 + n1, so p = 2 q (1 - q) with q the probability
      that one rounded coordinate is odd (exact).
Usage: python inner_rates.py results
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

SEED, SHOTS, CHUNK = 20261215, 20_000_000, 2_000_000


def odd_round(sigma, a):
    c = a / (2.0 * math.sqrt(2.0) * sigma)
    return 1.0 - 0.5 * sum(math.erf((4 * k + 1) * c) - math.erf((4 * k - 1) * c) for k in range(-50, 51))


def hex_flip(sigma, rng):
    a = math.sqrt(2.0 * math.pi / math.sqrt(3.0))
    b1, b2 = np.array([a, 0.0]), np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a])
    inv = np.linalg.inv(np.array([b1, b2]).T)
    odd = 0
    for _ in range(SHOTS // CHUNK):
        u = rng.normal(0.0, sigma, size=(CHUNK, 2))
        n = np.rint(u @ inv.T).astype(np.int64)
        best = np.full(CHUNK, np.inf)
        m1 = n[:, 0].copy()
        for da in (-1, 0, 1):
            for dbb in (-1, 0, 1):
                r = u - np.outer(n[:, 0] + da, b1) - np.outer(n[:, 1] + dbb, b2)
                dd = (r * r).sum(axis=1)
                better = dd < best
                best[better] = dd[better]
                m1[better] = n[better, 0] + da
        odd += int((m1 & 1).sum())
    return odd / SHOTS


def main():
    res = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    a_t = 2.0 ** 0.25 * math.sqrt(math.pi)
    with (res / "inner_rates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "p_hex", "hex_shots", "p_tess"])
        for i in range(30, 63):
            s = i / 100.0
            q = odd_round(s, a_t)
            w.writerow([s, hex_flip(s, rng), SHOTS, 2.0 * q * (1.0 - q)])


if __name__ == "__main__":
    main()
