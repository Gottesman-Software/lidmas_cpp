"""Fits and equal-mode budgets for the D4 inner-code campaigns of lidmas_gkp.

The below-threshold ansatz of the thesis,
    log10 pL = log10 C + (gamma (d+1)/2 + delta) log10(p(sigma)/p*),
is linear in the basis [1, x, K x, K] with x = log10 p(sigma), K = (d+1)/2,
so it is fitted by weighted linear least squares (Poisson errors plus a 3%
systematic floor; points with at least 10 failures and pL <= 1e-2).
For D4 campaigns p(sigma) is the sector flip probability of the D4 code
(results/d4_rates.csv); for square campaigns it is the single-mode flip
probability.

Usage: python analyze_engine.py RESULTS_DIR THESIS_FITS_JSON
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

MIN_FAIL, PL_MAX, SYS = 10, 1e-2, 0.03
SQRT_PI = math.sqrt(math.pi)


def p_square(sigma: float) -> float:
    a = SQRT_PI / (2.0 * math.sqrt(2.0) * sigma)
    return 1.0 - 0.5 * sum(math.erf((4 * k + 1) * a) - math.erf((4 * k - 1) * a) for k in range(-50, 51))


def db(sigma: float) -> float:
    return -10.0 * math.log10(2.0 * sigma * sigma)


class D4Rate:
    def __init__(self, path: Path):
        rows = list(csv.DictReader(path.open()))
        self.sig = np.array([float(r["sigma"]) for r in rows])
        self.lp = np.log10([float(r["p_sector_sym"]) for r in rows])

    def logp(self, sigma: float) -> float:
        return float(np.interp(sigma, self.sig, self.lp))

    def sigma(self, logp: float) -> float:
        return float(np.interp(logp, self.lp, self.sig))

    def in_range(self, sigma: float) -> bool:
        return self.sig[0] <= sigma <= self.sig[-1]


def load(path: Path):
    rows = list(csv.DictReader(path.open()))
    return (np.array([int(r["d"]) for r in rows]), np.array([float(r["sigma"]) for r in rows]),
            np.array([int(r["fail_x"]) + int(r["fail_z"]) for r in rows]),
            np.array([2 * int(r["shots"]) for r in rows]))


def fit(d, s, k, n, logp, with_delta=True):
    m = (k >= MIN_FAIL) & (k / n <= PL_MAX)
    d, s, k, n = d[m], s[m], k[m], n[m]
    y = np.log10(k / n)
    err = np.sqrt(1.0 / k / math.log(10) ** 2 + (SYS / math.log(10)) ** 2)
    x = np.array([logp(v) for v in s])
    K = (d + 1) / 2.0
    cols = [np.ones_like(x), K * x, K] + ([x] if with_delta else [])
    A = np.stack(cols, axis=1) / err[:, None]
    c, *_ = np.linalg.lstsq(A, y / err, rcond=None)
    gamma = c[1]
    delta = c[3] if with_delta else 0.0
    xstar = -c[2] / gamma
    logC = c[0] + delta * xstar
    chi2 = float((((np.stack(cols, axis=1) @ c) - y) / err) ** 2).sum() if False else float(
        ((((np.stack(cols, axis=1) @ c) - y) / err) ** 2).sum())
    return {"logC": float(logC), "logp_star": float(xstar), "gamma": float(gamma), "delta": float(delta),
            "chi2": chi2, "dof": int(len(y) - len(c)), "points": int(len(y)),
            "sigma_min": float(s.min()), "sigma_max": float(s.max()), "d_max": int(d.max())}


def logp_req(f, d, target):
    return f["logp_star"] + (math.log10(target) - f["logC"]) / (f["gamma"] * (d + 1) / 2 + f["delta"])


def bisect_sigma(logp_target):
    lo, hi = 0.05, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.log10(p_square(mid)) < logp_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def modes(d):
    return d * d + (d - 1) * (d - 1)


def main():
    res = Path(sys.argv[1])
    thesis = json.loads(Path(sys.argv[2]).read_text())["fits"]
    eng = res / "engine"
    rate = D4Rate(res / "d4_rates.csv")
    out = {"fits": {}, "budget": [], "paired": [], "direct": []}

    for name in ("budget_d4_hard", "budget_d4_analog", "budget_d4_correlated", "budget_d4_corrsym"):
        p = eng / f"{name}.csv"
        if not p.exists():
            continue
        data = load(p)
        out["fits"][name] = {"main": fit(*data, rate.logp, True), "no_delta": fit(*data, rate.logp, False)}

    # square-code reference fits of the thesis, and the D4 hard prediction from them
    sq = {"hard": thesis["budget-cc-hard"], "analog": thesis["budget-cc-analog"]}
    for target in (1e-6, 1e-9):
        for d_sq, d_d4 in ((13, 9), (21, 15), (31, 23)):
            row = {"target": target, "d_square": d_sq, "modes_square": modes(d_sq), "d_d4": d_d4,
                   "modes_d4": 2 * modes(d_d4)}
            for dec in ("hard", "analog"):
                for variant, f in (("main", sq[dec]), ("no_delta", sq[dec]["alt"])):
                    s = bisect_sigma(logp_req(f, d_sq, target))
                    row[f"square_{dec}_{variant}"] = {"sigma": s, "db": db(s),
                                                      "extrapolated": not (f["sigma_min"] <= s <= f["sigma_max"]) or d_sq > f["d_max"]}
            for name, fits in out["fits"].items():
                for variant, f in fits.items():
                    for label, dd in (("equal_modes", d_d4), ("equal_distance", d_sq)):
                        s = rate.sigma(logp_req(f, dd, target))
                        row[f"{name}_{variant}_{label}"] = {
                            "sigma": s, "db": db(s),
                            "extrapolated": not (f["sigma_min"] <= s <= f["sigma_max"]) or dd > f["d_max"]}
            out["budget"].append(row)

    # paired runs at equal sigma: square analog d=7,13 against D4 d=5,9
    pair = eng / "pair_sq_analog.csv"
    if pair.exists():
        def table(path):
            t = {}
            for r in csv.DictReader(path.open()):
                t[(int(r["d"]), round(float(r["sigma"]), 4))] = (int(r["fail_x"]) + int(r["fail_z"]), 2 * int(r["shots"]))
            return t
        tsq = table(pair)
        tabs = {n: table(eng / f"budget_d4_{n}.csv") for n in ("analog", "correlated", "corrsym")
                if (eng / f"budget_d4_{n}.csv").exists()}
        for d_sq, d_d4 in ((7, 5), (13, 9)):
            for (dd, s), (k, n) in sorted(tsq.items()):
                if dd != d_sq:
                    continue
                row = {"sigma": s, "d_square": d_sq, "d_d4": d_d4, "square_analog": [k, n]}
                for nme, t in tabs.items():
                    if (d_d4, s) in t:
                        row[f"d4_{nme}"] = list(t[(d_d4, s)])
                out["paired"].append(row)

    direct = eng / "direct_d4_analog_d15.csv"
    if direct.exists():
        for r in csv.DictReader(direct.open()):
            out["direct"].append({"d": int(r["d"]), "sigma": float(r["sigma"]), "fail_x": int(r["fail_x"]),
                                  "fail_z": int(r["fail_z"]), "shots": int(r["shots"])})

    (res / "engine_analysis.json").write_text(json.dumps(out, indent=1))

    for name, fits in out["fits"].items():
        f = fits["main"]
        print(f"{name}: gamma={f['gamma']:.3f} delta={f['delta']:.3f} sigma*={rate.sigma(f['logp_star']):.3f} "
              f"chi2/dof={f['chi2']:.1f}/{f['dof']} sigma {f['sigma_min']}-{f['sigma_max']}; "
              f"no-delta chi2/dof={fits['no_delta']['chi2']:.1f}/{fits['no_delta']['dof']}")
    for row in out["budget"]:
        line = f"pL={row['target']:.0e} d={row['d_square']}/{row['d_d4']}:"
        for key, v in row.items():
            if isinstance(v, dict) and key.endswith(("_main", "_main_equal_modes", "_main_equal_distance")):
                line += f"  {key}={v['db']:.2f}{'*' if v['extrapolated'] else ''}"
        print(line)
    for row in out["paired"]:
        print(row)
    for row in out["direct"]:
        print(row)


if __name__ == "__main__":
    main()
