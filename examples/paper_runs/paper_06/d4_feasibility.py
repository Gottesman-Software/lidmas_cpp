"""Feasibility study: two-mode D4 GKP code as inner code of a surface-GKP memory.

Conventions (hbar = 1, as in the thesis):
  * noise: independent Gaussian shifts of standard deviation sigma on every quadrature;
  * square code, one mode: stabilizer lattice 2 sqrt(pi) Z^2, logical shifts sqrt(pi);
  * D4 code, two modes: stabilizer lattice sqrt(2 pi) D4, logical lattice sqrt(2 pi) D4*,
    shortest logical shift sqrt(2 pi).
Decoding is closest-point (minimum-energy) decoding of the shift in the logical lattice.
A logical error occurs when the closest point lies outside the stabilizer lattice.

Outputs (in OUT_DIR): d4_rates.csv, validation.json, budget.json
Usage: python d4_feasibility.py OUT_DIR [SHOTS]
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

SEED = 20261214
SQRT_PI = math.sqrt(math.pi)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SIGMAS = [round(0.24 + 0.01 * i, 2) for i in range(39)]  # 0.24 .. 0.62
CHUNK = 2_000_000


def q_func(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def square_flip_exact(sigma: float, kmax: int = 40) -> float:
    """Flip probability of one quadrature of the square code (thesis Eq. gkp_pl, full sum)."""
    total = 0.0
    for k in range(-kmax, kmax + 1):
        c = (2 * k + 1) * SQRT_PI
        total += q_func((c - SQRT_PI / 2) / sigma) - q_func((c + SQRT_PI / 2) / sigma)
    return total


def decode_d4_dual(u: np.ndarray):
    """Closest point of D4* = Z^4 u (Z^4 + 1/2) to each row of u (Conway-Sloane)."""
    a = np.rint(u)
    b = np.rint(u - 0.5) + 0.5
    da = ((u - a) ** 2).sum(axis=1)
    db = ((u - b) ** 2).sum(axis=1)
    use_b = db < da
    return a, b, use_b


def classify(a: np.ndarray, b: np.ndarray, use_b: np.ndarray) -> np.ndarray:
    """Coset of D4*/D4: 0 trivial, 1 = [1000], 2 = [1/2 1/2 1/2 1/2], 3 = [1/2 1/2 1/2 -1/2]."""
    sa = a.sum(axis=1).astype(np.int64) & 1          # integer point: odd sum -> coset 1
    sb = (b - 0.5).sum(axis=1).astype(np.int64) & 1  # half-integer point: parity picks 2 or 3
    return np.where(use_b, 2 + sb, sa)


def d4_counts(sigma: float, shots: int, rng: np.random.Generator) -> np.ndarray:
    counts = np.zeros(4, dtype=np.int64)
    done = 0
    while done < shots:
        n = min(CHUNK, shots - done)
        u = rng.normal(0.0, sigma / SQRT_2PI, size=(n, 4))
        counts += np.bincount(classify(*decode_d4_dual(u)), minlength=4)
        done += n
    return counts


def square_counts(sigma: float, shots: int, rng: np.random.Generator) -> int:
    fails = 0
    done = 0
    while done < shots:
        n = min(CHUNK, shots - done)
        e = rng.normal(0.0, sigma, size=n)
        fails += int((np.rint(e / SQRT_PI).astype(np.int64) & 1).sum())
        done += n
    return fails


def brute_force_agreement(sigma: float, n: int, rng: np.random.Generator) -> int:
    """Compare the fast decoder with an exhaustive search over nearby points of D4*."""
    u = rng.normal(0.0, sigma / SQRT_2PI, size=(n, 4))
    fast = classify(*decode_d4_dual(u))
    offs = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=4)))
    best_d = np.full(n, np.inf)
    best_c = np.zeros(n, dtype=np.int64)
    for half in (0.0, 0.5):
        base = np.floor(u - half) + half
        for o in offs:
            for extra in (0.0, 1.0):
                v = base + o + extra * (o == 1.0)  # covers floor-1 .. floor+2
                dist = ((u - v) ** 2).sum(axis=1)
                if half == 0.0:
                    c = v.sum(axis=1).astype(np.int64) & 1
                else:
                    c = 2 + ((v - 0.5).sum(axis=1).astype(np.int64) & 1)
                better = dist < best_d - 1e-12
                best_d = np.where(better, dist, best_d)
                best_c = np.where(better, c, best_c)
    return int((fast != best_c).sum())


def interp_sigma(sig: np.ndarray, p: np.ndarray, target: float) -> float:
    """sigma at which p(sigma) = target, by interpolation of log p against sigma."""
    lp = np.log(p)
    return float(np.interp(math.log(target), lp, sig))


def db(sigma: float) -> float:
    return -10.0 * math.log10(2.0 * sigma * sigma)


def bisect(f, lo, hi, target):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    out = Path(sys.argv[1])
    shots = int(float(sys.argv[2])) if len(sys.argv) > 2 else 20_000_000
    fits_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. validation ---------------------------------------------------------
    val = {"seed": SEED, "shots_per_point": shots}
    val["brute_force_mismatches"] = {
        str(s): brute_force_agreement(s, 200_000, rng) for s in (0.3, 0.45, 0.6)
    }
    sq = []
    for s in (0.30, 0.45, 0.55):
        k = square_counts(s, shots, rng)
        p = square_flip_exact(s)
        sq.append({"sigma": s, "mc": k / shots, "exact": p,
                   "z": (k - shots * p) / math.sqrt(shots * p * (1 - p))})
    val["square_mc_vs_exact"] = sq

    # 2. D4 rates -----------------------------------------------------------
    rows = []
    for s in SIGMAS:
        c = d4_counts(s, shots, rng)
        total = int(c[1:].sum())
        union = 24.0 * q_func(SQRT_2PI / (2.0 * s))
        rows.append({
            "sigma": s, "shots": shots,
            "n_coset1": int(c[1]), "n_coset2": int(c[2]), "n_coset3": int(c[3]),
            "p_any": total / shots,
            "p_sector": (int(c[1]) + int(c[2])) / shots,   # two of three cosets flip a sector
            "p_sector_sym": 2.0 * total / (3.0 * shots),   # same, using the coset symmetry
            "union_bound": union,
            "p_square": square_flip_exact(s),
        })
        print(f"sigma={s:.2f} p_any={total/shots:.4e} union={union:.4e} "
              f"cosets={c[1]},{c[2]},{c[3]}", flush=True)
    with (out / "d4_rates.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # coset symmetry: chi-square of the three non-trivial cosets, summed over sigma
    chi2 = 0.0
    for r in rows:
        n = [r["n_coset1"], r["n_coset2"], r["n_coset3"]]
        m = sum(n) / 3.0
        if m >= 50:
            chi2 += sum((x - m) ** 2 / m for x in n)
    val["coset_symmetry_chi2"] = chi2
    val["coset_symmetry_dof"] = 2 * sum(1 for r in rows
                                        if (r["n_coset1"] + r["n_coset2"] + r["n_coset3"]) / 3 >= 50)
    val["union_ratio"] = [{"sigma": r["sigma"], "mc_over_union": r["p_any"] / r["union_bound"]}
                          for r in rows if r["sigma"] in (0.24, 0.26, 0.28, 0.30, 0.35, 0.40, 0.50)]
    (out / "validation.json").write_text(json.dumps(val, indent=1))

    # 3. budgets ------------------------------------------------------------
    if fits_path is None:
        return
    fits = json.loads(fits_path.read_text())["fits"]["budget-cc-hard"]
    sig = np.array([r["sigma"] for r in rows])
    p_d4 = np.array([r["p_sector_sym"] for r in rows])

    def p_req(fit, d, target):
        e = fit["gamma"] * (d + 1) / 2 + fit["delta"]
        return 10 ** (fit["logp_star"] + (math.log10(target) - fit["logC"]) / e)

    def sig_square(p):
        return bisect(square_flip_exact, 0.05, 1.0, p)

    def sig_d4(p):
        return interp_sigma(sig, p_d4, p)

    def modes_square(d):
        return d * d + (d - 1) * (d - 1)

    budget = {"threshold": {}, "rows": []}
    for name, fit in (("main", fits), ("no_delta", fits["alt"])):
        ps = 10 ** fit["logp_star"]
        budget["threshold"][name] = {"p_star": ps, "sigma_star_square": sig_square(ps),
                                     "sigma_star_d4": sig_d4(ps)}
    budget["threshold"]["mwpm_10.3pct"] = {"sigma_square": sig_square(0.103),
                                           "sigma_d4": sig_d4(0.103)}
    for target in (1e-6, 1e-9):
        for d_sq, d_d4 in ((13, 9), (21, 15), (31, 21), (31, 23)):
            row = {"target": target, "d_square": d_sq, "modes_square": modes_square(d_sq),
                   "d_d4": d_d4, "modes_d4": 2 * modes_square(d_d4)}
            for name, fit in (("main", fits), ("no_delta", fits["alt"])):
                s1 = sig_square(p_req(fit, d_sq, target))
                s2 = sig_d4(p_req(fit, d_d4, target))
                s3 = sig_d4(p_req(fit, d_sq, target))
                row[name] = {"sigma_square": s1, "db_square": db(s1),
                             "sigma_d4_equal_modes": s2, "db_d4_equal_modes": db(s2),
                             "saving_db_equal_modes": db(s1) - db(s2),
                             "db_d4_equal_distance": db(s3),
                             "saving_db_equal_distance": db(s1) - db(s3)}
            budget["rows"].append(row)
    (out / "budget.json").write_text(json.dumps(budget, indent=1))


if __name__ == "__main__":
    main()
