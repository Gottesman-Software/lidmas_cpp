"""Export recorded surface-GKP shots and reference error rates for the web prototype.

    python ui/web/export_shots.py [--out ui/web/data/shots.json] [--stat-shots 10000]

For every (distance, sigma) it records a handful of single shots from the LiDMaS+ reference
engine, each decoded twice (hard and analog MWPM), and the logical error rates of both
decoders from an independent run. The first shots of a set are consecutive seeds; the last
ones are picked because the two decoders disagree and are flagged ``picked``.
"""
import argparse
import json
import os
import sys

import numpy as np
import pymatching

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
from lidmas.gkp_reference import (PlanarSurfaceCode, db_from_sigma, gkp_flip_probability,  # noqa: E402
                                  run_point, wilson)

SQRT_PI = float(np.sqrt(np.pi))
DISTANCES = [3, 5, 7]
SIGMAS = [0.30, 0.40, 0.50, 0.55, 0.60]
PLAIN, PICKED, SEARCH = 6, 4, 4000


def sector(h, logical, flips, residual, sigma):
    syn = ((flips @ h.T) % 2).astype(np.uint8)
    hard = pymatching.Matching.from_check_matrix(h).decode(syn).astype(np.uint8)
    p = np.clip(gkp_flip_probability(residual, sigma), 1e-12, 0.5)
    analog = pymatching.Matching.from_check_matrix(h, weights=np.log((1 - p) / p)).decode(syn).astype(np.uint8)
    fail = lambda c: int(((flips ^ c) @ logical) % 2)  # noqa: E731
    return dict(syn=syn, hard=hard, analog=analog, p=p, fail_hard=fail(hard), fail_analog=fail(analog))


def one_shot(code, sigma, seed):
    rng = np.random.default_rng(seed)
    out = {"seed": seed}
    secs = {}
    for name, h, logical in (("x", code.hz, code.z_logical), ("z", code.hx, code.x_logical)):
        xi = rng.normal(0.0, sigma, size=code.n)
        k = np.rint(xi / SQRT_PI).astype(int)
        res = xi - k * SQRT_PI
        flips = (np.abs(k) % 2).astype(np.uint8)
        s = sector(h, logical, flips, res, sigma)
        secs[name] = s
        out[name] = dict(k=k.tolist(), res=[round(float(v), 3) for v in res],
                         syn=s["syn"].tolist(), hard=s["hard"].tolist(), analog=s["analog"].tolist(),
                         p=[round(float(v), 4) for v in s["p"]],
                         fail_hard=s["fail_hard"], fail_analog=s["fail_analog"])
    out["differs"] = any(secs[n]["fail_hard"] != secs[n]["fail_analog"] for n in secs)
    return out


def layout(code):
    d = code.d
    data = [None] * code.n
    for y in range(d):
        for j in range(d):
            data[y * d + j] = [2 * j, 2 * y]
    for y in range(d - 1):
        for x in range(d - 1):
            data[d * d + y * (d - 1) + x] = [2 * x + 1, 2 * y + 1]
    return dict(
        data=data,
        x_checks=[dict(g=[2 * x + 1, 2 * y], support=np.nonzero(code.hx[y * (d - 1) + x])[0].tolist())
                  for y in range(d) for x in range(d - 1)],
        z_checks=[dict(g=[2 * j, 2 * y + 1], support=np.nonzero(code.hz[y * d + j])[0].tolist())
                  for y in range(d - 1) for j in range(d)],
        x_logical=np.nonzero(code.x_logical)[0].tolist(), z_logical=np.nonzero(code.z_logical)[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "shots.json"))
    ap.add_argument("--stat-shots", type=int, default=10000)
    a = ap.parse_args()
    doc = {"sqrt_pi": SQRT_PI, "engine": "lidmas.gkp_reference", "noise_model": "code_capacity",
           "stat_shots": a.stat_shots, "stat_seed": 20261208, "codes": {}, "sets": []}
    for d in DISTANCES:
        code = PlanarSurfaceCode(d)
        doc["codes"][str(d)] = layout(code)
        for sigma in SIGMAS:
            shots = [one_shot(code, sigma, s) for s in range(1, PLAIN + 1)]
            for s in shots:
                s["picked"] = False
            seed = PLAIN
            while sum(s["picked"] for s in shots) < PICKED and seed < SEARCH:
                seed += 1
                s = one_shot(code, sigma, seed)
                if s["differs"]:
                    s["picked"] = True
                    shots.append(s)
            stats = {}
            for dec in ("hard", "analog"):
                rx, rz = run_point(d, sigma, a.stat_shots, dec, doc["stat_seed"])
                k = rx.failures + rz.failures
                n = 2 * a.stat_shots
                lo, hi = wilson(k, n)
                stats[dec] = dict(failures=k, trials=n, rate=k / n, lo=lo, hi=hi)
            doc["sets"].append(dict(d=d, sigma=sigma, squeezing_db=round(db_from_sigma(sigma), 2),
                                    shots=shots, stats=stats))
            print(f"d={d} sigma={sigma}: {len(shots)} shots, hard {stats['hard']['rate']:.4g}, "
                  f"analog {stats['analog']['rate']:.4g}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    print("wrote", a.out, os.path.getsize(a.out), "bytes")


if __name__ == "__main__":
    main()
