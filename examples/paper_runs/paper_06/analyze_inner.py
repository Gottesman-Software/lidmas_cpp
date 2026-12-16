"""Fits and squeezing budgets for the hexagonal and tesseract inner codes,
next to the square code (thesis fit) and D4 (engine_analysis.json).

Usage: python analyze_inner.py results <thesis tolerance_fits.json>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

import analyze_engine as A


class Rate:
    def __init__(self, path, col):
        rows = list(csv.DictReader(path.open()))
        self.sig = np.array([float(r["sigma"]) for r in rows])
        self.lp = np.log10([float(r[col]) for r in rows])

    def logp(self, sigma):
        return float(np.interp(sigma, self.sig, self.lp))

    def sigma(self, logp):
        return float(np.interp(logp, self.lp, self.sig))


def main():
    res = Path(sys.argv[1])
    thesis = json.loads(Path(sys.argv[2]).read_text())["fits"]["budget-cc-analog"]
    eng = res / "engine"
    prev = json.loads((res / "engine_analysis.json").read_text())
    rates = {"hex": Rate(res / "inner_rates.csv", "p_hex"), "tess": Rate(res / "inner_rates.csv", "p_tess"),
             "d4": A.D4Rate(res / "d4_rates.csv")}
    runs = {"hex_analog": ("hex", 1), "hex_corrsym": ("hex", 1), "tess_analog": ("tess", 2)}
    out = {"fits": {}, "budget": []}
    for name, (code, _) in runs.items():
        data = A.load(eng / f"budget_{name}.csv")
        out["fits"][name] = A.fit(*data, rates[code].logp, True)
    fits = dict(out["fits"])
    fits["d4_corrsym"] = prev["fits"]["budget_d4_corrsym"]["main"]
    runs["d4_corrsym"] = ("d4", 2)
    for target in (1e-6, 1e-9):
        for d1, d2 in ((13, 9), (21, 15), (31, 23)):
            s = A.bisect_sigma(A.logp_req(thesis, d1, target))
            row = {"target": target, "d_one_mode": d1, "d_two_mode": d2, "square_analog": A.db(s)}
            for name, (code, nm) in runs.items():
                f = fits[name]
                dd = d1 if nm == 1 else d2
                s = rates[code].sigma(A.logp_req(f, dd, target))
                row[name] = A.db(s)
                row[name + "_extrapolated"] = bool(not (f["sigma_min"] <= s <= f["sigma_max"]) or dd > f["d_max"])
            out["budget"].append(row)
    (res / "inner_analysis.json").write_text(json.dumps(out, indent=1))
    for n, f in out["fits"].items():
        print(f"{n}: gamma={f['gamma']:.3f} delta={f['delta']:.3f} chi2/dof={f['chi2']:.1f}/{f['dof']} "
              f"sigma {f['sigma_min']}-{f['sigma_max']} points {f['points']}")
    for r in out["budget"]:
        print(f"{r['target']:.0e} {r['d_one_mode']}/{r['d_two_mode']}: sq {r['square_analog']:.2f}  " + "  ".join(
            f"{n} {r[n]:.2f}{'*' if r[n + '_extrapolated'] else ''}" for n in runs))


if __name__ == "__main__":
    main()
