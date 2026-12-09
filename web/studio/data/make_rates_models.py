#!/usr/bin/env python3
"""Build rates_models.json, the Studio's reference tables for the phenomenological and
circuit-level models, from native lidmas_gkp runs.

Each point is its own run, so that it is the first sigma point of that run and the Studio's own
trials at the same setting and seed reproduce it:

  lidmas_gkp --noise=phenomenological --d=D --sigma=S --shots=12288 --seed=20261209 --out=p_D_S.csv
  lidmas_gkp --noise=circuit_level --d=D --sigma-gkp=S --sigma=S --decoder=DEC --shots=10240 \
             --seed=20261209 --out=c_D_S_DEC.csv

Usage: make_rates_models.py <directory with those CSV files> > rates_models.json
"""
import csv, glob, json, os, sys

SEED = 20261209


def row(path):
    with open(path) as f:
        return next(csv.DictReader(f))


def main(src):
    out = {"engine": "lidmas_gkp (native build), PyMatching 2.2.2 sparse blossom", "seed": SEED}
    ph, ci = [], []
    for p in sorted(glob.glob(os.path.join(src, "p_*.csv"))):
        r = row(p)
        assert int(r["seed"]) == SEED and int(r["rounds"]) == int(r["d"]) and r["sigma"] == r["sigma_meas"], p
        ph.append({"d": int(r["d"]), "s": float(r["sigma"]), "fx": int(r["fail_x"]), "fz": int(r["fail_z"]), "shots": int(r["shots"])})
    for p in sorted(glob.glob(os.path.join(src, "c_*.csv"))):
        r = row(p)
        assert int(r["seed"]) == SEED and r["sigma"] == r["sigma_gkp"], p
        ci.append({"d": int(r["d"]), "s": float(r["sigma_gkp"]), "decoder": r["decoder"], "fx": int(r["fail_x"]), "fz": int(r["fail_z"]), "shots": int(r["shots"])})
    for name, rows in (("phenomenological", ph), ("circuit_level", ci)):
        shots = {r.pop("shots") for r in rows}
        assert len(shots) == 1, (name, shots)
        rows.sort(key=lambda r: (r.get("decoder", ""), r["d"], r["s"]))
        out[name] = {"shots": shots.pop(), "rows": rows}
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
