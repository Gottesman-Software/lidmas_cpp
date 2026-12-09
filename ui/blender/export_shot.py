"""Export one surface-GKP shot from the LiDMaS+ reference engine as JSON for the 3D scene.

    python ui/blender/export_shot.py [--d 5] [--sigma 0.5] [--seed N] [--out shot.json]

Without --seed, seeds are scanned for a shot that is good to look at: a few flips in
each sector, defects in both, and a successful analog decode. Sites use a doubled
grid: data modes on (even, even) and (odd, odd) points, X checks (stars) on
(odd, even), Z checks (plaquettes) on (even, odd).
"""
import argparse
import json
import os
import sys

import numpy as np
import pymatching

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
from lidmas.gkp_reference import PlanarSurfaceCode, gkp_flip_probability, sample_gkp  # noqa: E402


def decode(h, flips, residual, sigma):
    syn = (flips @ h.T) % 2
    p = np.clip(gkp_flip_probability(residual, sigma), 1e-12, 0.5)
    m = pymatching.Matching.from_check_matrix(h, weights=np.log((1 - p) / p))
    return syn.astype(int), m.decode(syn.astype(np.uint8)).astype(int), p


def shot(d, sigma, seed):
    code = PlanarSurfaceCode(d)
    rng = np.random.default_rng(seed)
    fx, rx = sample_gkp(rng, 1, code.n, sigma)
    fz, rz = sample_gkp(rng, 1, code.n, sigma)
    fx, rx, fz, rz = fx[0], rx[0], fz[0], rz[0]
    sz, cx, px = decode(code.hz, fx, rx, sigma)   # X flips -> Z checks
    sx, cz, pz = decode(code.hx, fz, rz, sigma)   # Z flips -> X checks
    fail_x = int(((fx ^ cx) @ code.z_logical) % 2)
    fail_z = int(((fz ^ cz) @ code.x_logical) % 2)
    return code, dict(fx=fx, rx=rx, fz=fz, rz=rz, sz=sz, sx=sx, cx=cx, cz=cz, px=px, pz=pz,
                      fail_x=fail_x, fail_z=fail_z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="shot.json")
    a = ap.parse_args()
    d = a.d
    if a.seed is None:
        for seed in range(1, 100000):
            code, s = shot(d, a.sigma, seed)
            if (2 <= s["fx"].sum() <= 4 and 2 <= s["fz"].sum() <= 4 and s["sz"].sum() >= 2
                    and s["sx"].sum() >= 2 and not s["fail_x"] and not s["fail_z"]
                    and (s["fx"] != s["cx"]).any()):
                break
    else:
        seed = a.seed
        code, s = shot(d, a.sigma, seed)

    data = []
    for y in range(d):
        for j in range(d):
            data.append((y * d + j, 2 * j, 2 * y))
    for y in range(d - 1):
        for x in range(d - 1):
            data.append((d * d + y * (d - 1) + x, 2 * x + 1, 2 * y + 1))
    doc = {
        "d": d, "sigma": a.sigma, "seed": seed, "sqrt_pi": float(np.sqrt(np.pi)),
        "fail_x": s["fail_x"], "fail_z": s["fail_z"],
        "data": [dict(i=i, gx=gx, gy=gy, res_q=float(s["rx"][i]), res_p=float(s["rz"][i]),
                      flip_x=int(s["fx"][i]), flip_z=int(s["fz"][i]),
                      corr_x=int(s["cx"][i]), corr_z=int(s["cz"][i]),
                      p_x=float(s["px"][i]), p_z=float(s["pz"][i])) for i, gx, gy in data],
        "x_checks": [dict(gx=2 * x + 1, gy=2 * y, defect=int(s["sx"][y * (d - 1) + x]),
                          support=[int(k) for k in np.nonzero(code.hx[y * (d - 1) + x])[0]])
                     for y in range(d) for x in range(d - 1)],
        "z_checks": [dict(gx=2 * j, gy=2 * y + 1, defect=int(s["sz"][y * d + j]),
                          support=[int(k) for k in np.nonzero(code.hz[y * d + j])[0]])
                     for y in range(d - 1) for j in range(d)],
    }
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"seed {seed}: X flips {int(s['fx'].sum())}, Z flips {int(s['fz'].sum())}, "
          f"Z-check defects {int(s['sz'].sum())}, X-check defects {int(s['sx'].sum())}, "
          f"fail_x {s['fail_x']}, fail_z {s['fail_z']} -> {a.out}")


if __name__ == "__main__":
    main()
