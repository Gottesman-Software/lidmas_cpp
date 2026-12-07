"""Serial-versus-optimized agreement test between two result CSVs (gkp_reference, gkp_circuit, or lidmas_gkp).

For every (d, sigma) point and each sector, compares failure proportions with a
two-proportion z-test. The two runs use independent random streams, so
agreement is statistical. Passes if no |z| exceeds the Bonferroni-corrected
critical value at family-wise alpha (default 0.01).

Usage: python agreement_test.py reference.csv optimized.csv [alpha]
"""
import csv
import math
import sys
from statistics import NormalDist


def load(path):
    """Points keyed by (d, sigma) or, for circuit-level CSVs, (d, sigma_gkp, sigma)."""
    out = {}
    for r in csv.DictReader(open(path)):
        if "sigma_gkp" in r:
            key = (int(r["d"]), round(float(r["sigma_gkp"]), 6), round(float(r["sigma"]), 6))
        else:
            key = (int(r["d"]), round(float(r["sigma"]), 6))
        out[key] = (int(r["shots"]), int(r["fail_x"]), int(r["fail_z"]))
    return out


def ztest(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p), 1e-300) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (k1 / n1 - k2 / n2) / se


def main():
    ref, opt = load(sys.argv[1]), load(sys.argv[2])
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    keys = sorted(set(ref) & set(opt))
    m = 2 * len(keys)
    zcrit = NormalDist().inv_cdf(1 - alpha / (2 * m))
    worst = (0.0, None)
    zs = []
    for k in keys:
        n1, x1, z1 = ref[k]
        n2, x2, z2 = opt[k]
        for sector, a, b in (("X", x1, x2), ("Z", z1, z2)):
            z = ztest(a, n1, b, n2)
            zs.append(z)
            if abs(z) > abs(worst[0]):
                worst = (z, (k, sector))
    rms = math.sqrt(sum(z * z for z in zs) / len(zs))
    ok = abs(worst[0]) <= zcrit
    print(f"comparisons: {m}  Bonferroni |z| critical (alpha={alpha}): {zcrit:.2f}")
    print(f"max |z| = {abs(worst[0]):.2f} at point {worst[1][0]} sector {worst[1][1]}")
    print(f"rms z = {rms:.2f} (expected ~1 under agreement)")
    print("AGREEMENT: PASS" if ok else "AGREEMENT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
