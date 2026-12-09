#!/usr/bin/env python3
"""Build thresholds.json: fine tables of logical error rates around each threshold crossing, from
native lidmas_gkp runs. The Studio fits these tables in the page (threshold.js).

Each point is its own run with seed 20261209:

  lidmas_gkp --d=D --sigma=S --decoder=DEC --shots=40960 --seed=20261209 --out=cc_DEC_D_S.csv
  lidmas_gkp --noise=phenomenological --d=D --sigma=S --shots=20480 --seed=20261209 --out=ph_hard_D_S.csv
  lidmas_gkp --noise=circuit_level --d=D --sigma-gkp=S --sigma=S --decoder=DEC --shots=20480 \
             --seed=20261209 --out=ci_DEC_D_S.csv

  code capacity     d = 9..21   hard: sigma 0.525..0.555 step 0.005   analog: 0.585..0.615
  phenomenological  d = 9..21   sigma 0.395..0.415 step 0.0025 (sigma_meas = sigma, d rounds)
  circuit level     d = 5..13   hard: sigma 0.066..0.076 step 0.00125   analog: 0.074..0.084

Usage: make_thresholds.py <directory with those CSV files> > thresholds.json
"""
import csv, glob, json, os, sys

SEED = 20261209
MODELS = {"cc": "code_capacity", "ph": "phenomenological", "ci": "circuit_level"}


def main(src):
    tables = {}
    for p in sorted(glob.glob(os.path.join(src, "*.csv"))):
        tag, dec = os.path.basename(p).split("_")[:2]
        with open(p) as f:
            r = next(csv.DictReader(f))
        assert int(r["seed"]) == SEED, p
        if tag == "ph":
            assert int(r["rounds"]) == int(r["d"]) and r["sigma"] == r["sigma_meas"], p
        else:
            assert r["decoder"] == dec, p
        if tag == "ci":
            assert r["sigma"] == r["sigma_gkp"], p
        s = float(r["sigma_gkp"] if tag == "ci" else r["sigma"])
        t = tables.setdefault((tag, dec), {"model": MODELS[tag], "decoder": dec, "shots": int(r["shots"]), "rows": []})
        assert t["shots"] == int(r["shots"]), p
        t["rows"].append({"d": int(r["d"]), "s": s, "fx": int(r["fail_x"]), "fz": int(r["fail_z"])})
    for t in tables.values():
        t["rows"].sort(key=lambda r: (r["d"], r["s"]))
    order = [("cc", "hard"), ("cc", "analog"), ("ph", "hard"), ("ci", "hard"), ("ci", "analog")]
    json.dump({"engine": "lidmas_gkp (native build), PyMatching 2.2.2 sparse blossom", "seed": SEED,
               "tables": [tables[k] for k in order]}, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1])
