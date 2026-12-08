"""Corrected values for the two publications that used the legacy surface engine.

    python examples/thesis/erratum_runs.py --lidmas build/lidmas \
        --lidmas-fdp <release 1.2.0 binary> --lidmas-gkp <release 1.1.0 binary> \
        [--trials 20000]

  fdp  Wayo et al., Fortschr. Phys. 74(6):e70124 (2026), arXiv:2603.06730,
       workflow examples/paper_runs/paper_01 (pauli and hybrid modes).
  gkp  Wayo et al., arXiv:2603.25757 v2, release 1.1.0 (commit a1ec85e),
       workflow examples/paper_runs/paper_02 (gkp mode with gate, measurement,
       idle and loss channels).

Every experiment is run twice:
  published  the release that produced the paper, at the published distances,
             grid, trials and seed, to show that the published numbers come
             from that code;
  repaired   the repaired engine (exact blossom matching, planar code with
             k = 1, correct failure criterion) at the same distances and grid,
             with --trials shots per point.

The gkp experiments are also run with the measurement channel switched off.
In gkp mode a measurement error flips a syndrome bit once, and the single
round of decoding is followed by no further round, so the corrected state is
not returned to the code space: the residual has a non-zero syndrome, and the
logical test of a non-codeword is not meaningful. Its contribution grows with
the number of checks, i.e. with distance. The no-measurement column isolates
that effect.

neural_mwpm is retired (see docs/thesis-validation-findings.md); results for
it are withdrawn, not corrected.

Writes results/thesis_erratum/erratum.json and erratum.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "thesis_erratum"

GKP_BASE = dict(gate=0.005, meas=0.01, idle=0.005, loss=0.005)
GKP_NO_MEAS = dict(GKP_BASE, meas=0.0)


def grid(a: float, b: float, step: float) -> list[float]:
    n = int(round((b - a) / step))
    return [round(a + i * step, 6) for i in range(n + 1)]


def run(binary: str, mode: str, decoder: str, distances, xs, t: int | None, default: int,
        seed: int, gkp: dict | None = None, threads: int | None = None, extra=()) -> dict:
    """Runs one sweep with t trials per point, or with the published trial count
    `default` and one thread (the published runs were single-threaded, and the
    per-trial seed depends on the thread index) when t is None. Returns
    {(d, x): (failures, trials)} and the wall time."""
    xs = list(xs)
    trials = t or default
    if threads is None:
        threads = 1 if t is None else 16
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.csv"
        args = [binary, "--surface_threshold", f"--mode={mode}", f"--decoder={decoder}",
                f"--d={','.join(map(str, distances))}", f"--trials={trials}",
                f"--seed={seed}", f"--threads={threads}", f"--out={out}"]
        step = xs[1] - xs[0] if len(xs) > 1 else 1.0
        key = "p" if mode == "pauli" else "sigma"
        args += [f"--{key}_start={xs[0]}", f"--{key}_end={xs[-1]}", f"--{key}_step={step:.6g}"]
        if gkp is not None:
            args += [f"--gkp_{k}={v}" for k, v in gkp.items()]
        args += list(extra)
        t0 = time.perf_counter()
        subprocess.run(args, check=True, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        res = {}
        for r in csv.DictReader(out.open()):
            x = float(r["pauli_p"] if mode == "pauli" else r["sigma"])
            n = int(r["trials"])
            res[(int(r["distance"]), round(x, 6))] = (round(float(r["ler"]) * n), n)
    missing = [(d, x) for d in distances for x in xs if (d, round(x, 6)) not in res]
    assert not missing, missing
    return dict(points=res, wall=wall)


def ler(sweep: dict, d: int, x: float) -> float:
    k, n = sweep["points"][(d, round(x, 6))]
    return k / n


def curve(sweep, d, xs):
    return [ler(sweep, d, x) for x in xs]


def auc(xs, ys) -> float:
    return float(sum(0.5 * (xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) for i in range(len(xs) - 1)))


def crossing(xs, lo, hi):
    """Same estimator as paper_01/scripts/summarize_hybrid_crossings.py, with the
    initial plateau where both curves are exactly zero excluded."""
    pts = [(x, a - b) for x, a, b in zip(xs, lo, hi) if not (a == 0.0 and b == 0.0)]
    for i, (x, g) in enumerate(pts):
        if g == 0.0:
            return dict(x=x, method="grid_exact")
        if i + 1 < len(pts):
            x1, g1 = pts[i + 1]
            if g * g1 < 0:
                return dict(x=x + (0.0 - g) * (x1 - x) / (g1 - g), method="linear_interp")
    if not pts:
        return dict(x=None, method="no_points")
    x, g = min(pts, key=lambda t: abs(t[1]))
    return dict(x=x, method="min_abs_delta", min_abs_delta=abs(g))


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- fdp paper
def fdp(new: str, old: str, trials: int) -> dict:
    out = {}
    both = lambda f: dict(published=f(old, None), repaired=f(new, trials))  # noqa: E731

    # Sec. IV.1 / Fig. 2a: Pauli baseline, d = 5.
    xs = grid(0.03, 0.12, 0.01)

    def pauli_base(b, t):
        r = {}
        for dec in ("mwpm", "uf"):
            s = run(b, "pauli", dec, [5], xs, t, 3000, 1337)
            y = curve(s, 5, xs)
            r[dec] = dict(at={str(x): ler(s, 5, x) for x in (0.03, 0.05, 0.08, 0.12)},
                          mean=float(np.mean(y)), auc=auc(xs, y), trials=t or 3000)
        return r
    out["pauli_baseline_d5"] = both(pauli_base)
    print("fdp pauli baseline done", flush=True)

    # Table 5 / Fig. 5: Pauli threshold and finite-size scaling, d = 3, 5, 7.
    xs5 = grid(0.04, 0.12, 0.01)

    def pauli_thr(b, t):
        r = {}
        for dec in ("mwpm", "uf"):
            with tempfile.TemporaryDirectory() as td:
                js = Path(td) / "s.json"
                s = run(b, "pauli", dec, [3, 5, 7], xs5, t, 2000, 1337,
                        extra=["--estimate_threshold", "--scaling_fit", "--scaling_bootstrap=100",
                               f"--scaling_json={js}", f"--scaling_report={Path(td) / 's.md'}"])
                summ = json.loads(js.read_text()) if js.exists() else None
            r[dec] = dict(scaling=summ, trials=t or 2000,
                          pairwise={f"{a},{c}": crossing(xs5, curve(s, a, xs5), curve(s, c, xs5))
                                    for a, c in ((3, 5), (3, 7), (5, 7))},
                          ler={str(d): curve(s, d, xs5) for d in (3, 5, 7)})
        return r
    out["pauli_threshold_d357"] = both(pauli_thr)
    out["pauli_threshold_d357"]["grid"] = xs5
    print("fdp pauli threshold done", flush=True)

    # Tables 3 and 4 / Figs. 2b and 4: hybrid curves, d = 3, 5, 7.
    xh = grid(0.05, 0.60, 0.05)

    def hybrid_curves(b, t):
        r = {}
        for dec in ("mwpm", "uf"):
            s = run(b, "hybrid", dec, [3, 5, 7], xh, t, 2000, 1337)
            r[dec] = dict(trials=t or 2000,
                          d5_mean=float(np.mean(curve(s, 5, xh))),
                          auc={str(d): auc(xh, curve(s, d, xh)) for d in (3, 5, 7)},
                          at={str(d): {str(x): ler(s, d, x) for x in (0.30, 0.40, 0.50, 0.60)}
                              for d in (3, 5, 7)})
        return r
    out["hybrid_curves_d357"] = both(hybrid_curves)
    print("fdp hybrid curves done", flush=True)

    # Table 6 / Fig. 3: dense hybrid window, d = 3, 5, 7.
    xd = grid(0.30, 0.50, 0.01)

    def hybrid_dense(b, t):
        r = {}
        for dec in ("mwpm", "uf"):
            s = run(b, "hybrid", dec, [3, 5, 7], xd, t, 3000, 1337)
            r[dec] = dict(trials=t or 3000,
                          cross_35=crossing(xd, curve(s, 3, xd), curve(s, 5, xd)),
                          cross_57=crossing(xd, curve(s, 5, xd), curve(s, 7, xd)),
                          ler={str(d): curve(s, d, xd) for d in (3, 5, 7)})
        return r
    out["hybrid_dense_d357"] = both(hybrid_dense)
    out["hybrid_dense_d357"]["grid"] = xd
    print("fdp hybrid dense done", flush=True)

    # Table 7 / Fig. 6: d = 9.
    x9 = grid(0.35, 0.50, 0.05)

    def hybrid_d9(b, t):
        r = {}
        for dec in ("mwpm", "uf"):
            s = run(b, "hybrid", dec, [9], x9, t, 1000, 1337)
            r[dec] = dict(trials=t or 1000, mean=float(np.mean(curve(s, 9, x9))),
                          ler=curve(s, 9, x9))
        return r
    out["hybrid_d9"] = both(hybrid_d9)
    print("fdp hybrid d9 done", flush=True)
    return out


# ---------------------------------------------------------------- gkp preprint
def gkp(new: str, old: str, trials: int) -> dict:
    out = {}
    xs = grid(0.05, 0.35, 0.05)
    decs = ("mwpm", "uf", "bp")

    def variants(f):
        return dict(published=f(old, None, GKP_BASE),
                    repaired=f(new, trials, GKP_BASE),
                    repaired_no_meas=f(new, trials, GKP_NO_MEAS))

    # Table 1 / Fig. 1: LER at sigma = 0.20 and sweep runtime, d = 5 (threads 1, as published).
    def pareto(b, t, ch):
        return {dec: dict(ler_020=ler(s, 5, 0.20), wall=s["wall"], trials=t or 1500,
                          ler=curve(s, 5, xs))
                for dec in decs for s in [run(b, "gkp", dec, [5], xs, t, 1500, 1337, ch, threads=1)]}
    out["pareto_d5"] = variants(pareto)
    print("gkp pareto done", flush=True)

    # Figs. 2, 3, 5, 6: multi-distance curves, distance gain, crossings, MWPM-UF effect size.
    def multi(b, t, ch):
        r = {}
        for dec in decs:
            s = run(b, "gkp", dec, [3, 5, 7], xs, t, 1500, 1337, ch)
            c = {str(d): curve(s, d, xs) for d in (3, 5, 7)}
            g35 = [a / b_ if b_ > 0 else None for a, b_ in zip(c["3"], c["5"])]
            g57 = [a / b_ if b_ > 0 else None for a, b_ in zip(c["5"], c["7"])]
            r[dec] = dict(trials=t or 1500, ler=c,
                          gain_35_mean=float(np.mean([g for g in g35 if g is not None])),
                          gain_57_mean=float(np.mean([g for g in g57 if g is not None])),
                          cross_35=crossing(xs, c["3"], c["5"]), cross_57=crossing(xs, c["5"], c["7"]),
                          counts={f"{d},{x}": s["points"][(d, x)] for d in (3, 5, 7) for x in xs})
        # Pairwise effect size MWPM - UF over all (d, sigma), binomial bootstrap.
        rng = np.random.default_rng(1337)
        km = np.array([r["mwpm"]["counts"][k] for k in r["mwpm"]["counts"]])
        ku = np.array([r["uf"]["counts"][k] for k in r["uf"]["counts"]])
        diff = (km[:, 0] / km[:, 1] - ku[:, 0] / ku[:, 1]).mean()
        boot = [(rng.binomial(km[:, 1], km[:, 0] / km[:, 1]) / km[:, 1]
                 - rng.binomial(ku[:, 1], ku[:, 0] / ku[:, 1]) / ku[:, 1]).mean() for _ in range(3000)]
        r["effect_mwpm_minus_uf"] = dict(mean=float(diff), lo=float(np.quantile(boot, 0.025)),
                                         hi=float(np.quantile(boot, 0.975)))
        for dec in decs:
            r[dec]["counts"] = {k: list(v) for k, v in r[dec]["counts"].items()}
        return r
    out["multidistance_d357"] = variants(multi)
    out["multidistance_d357"]["grid"] = xs
    print("gkp multidistance done", flush=True)

    # Fig. 4: one-factor noise ablation at d = 5, sigma = 0.20.
    levels = (0.0, 0.0025, 0.005, 0.01)

    def ablation(b, t):
        r = {}
        for dec in decs:
            r[dec] = {}
            for comp in ("gate", "meas", "idle", "loss"):
                ys = []
                for lv in levels:
                    ch = dict(GKP_BASE, **{comp: lv})
                    s = run(b, "gkp", dec, [5], [0.20], t, 2000, 2026, ch)
                    ys.append(ler(s, 5, 0.20))
                r[dec][comp] = dict(ler=ys, slope=float(np.polyfit(levels, ys, 1)[0]))
        return r
    out["ablation_d5"] = dict(levels=levels, published=ablation(old, None), repaired=ablation(new, trials))
    print("gkp ablation done", flush=True)

    # Fig. 8: dense critical window.
    xc = grid(0.08, 0.24, 0.02)

    def window(b, t, ch):
        r = {}
        for dec in decs:
            s = run(b, "gkp", dec, [3, 5, 7], xc, t, 2500, 1337, ch)
            r[dec] = dict(trials=t or 2500, cross_35=crossing(xc, curve(s, 3, xc), curve(s, 5, xc)),
                          cross_57=crossing(xc, curve(s, 5, xc), curve(s, 7, xc)),
                          ler={str(d): curve(s, d, xc) for d in (3, 5, 7)})
        return r
    out["critical_window_d357"] = variants(window)
    out["critical_window_d357"]["grid"] = xc
    print("gkp window done", flush=True)

    # Table 2 / Fig. 7: serial versus threaded sampling (MWPM, d = 5, seed 2026).
    def threading(b, t):
        r = {}
        for mode, grid_ in (("pauli", grid(0.04, 0.12, 0.01)), ("gkp", xs)):
            ch = GKP_BASE if mode == "gkp" else None
            s1 = run(b, mode, "mwpm", [5], grid_, t, 4000, 2026, ch, threads=1)
            s4 = run(b, mode, "mwpm", [5], grid_, t, 4000, 2026, ch, threads=4)
            a, c = np.array(curve(s1, 5, grid_)), np.array(curve(s4, 5, grid_))
            r[mode] = dict(mean_abs_dler=float(np.abs(a - c).mean()),
                           corr=float(np.corrcoef(a, c)[0, 1]), speedup=s1["wall"] / s4["wall"],
                           serial=a.tolist(), threaded=c.tolist(), trials=t or 4000)
        return r
    out["threading_d5"] = dict(published=threading(old, None), repaired=threading(new, 4000))
    print("gkp threading done", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lidmas", required=True, help="repaired engine")
    ap.add_argument("--lidmas-fdp", required=True, help="release used for the FdP article (1.2.0)")
    ap.add_argument("--lidmas-gkp", required=True, help="release used for arXiv:2603.25757 (1.1.0)")
    ap.add_argument("--trials", type=int, default=20_000)
    ap.add_argument("--only", choices=("fdp", "gkp"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "erratum.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res["binaries"] = dict(repaired=sha256(a.lidmas), fdp=sha256(a.lidmas_fdp), gkp=sha256(a.lidmas_gkp))
    res["trials"] = a.trials
    if a.only in (None, "fdp"):
        res["fdp"] = fdp(a.lidmas, a.lidmas_fdp, a.trials)
        path.write_text(json.dumps(res, indent=1))
    if a.only in (None, "gkp"):
        res["gkp"] = gkp(a.lidmas, a.lidmas_gkp, a.trials)
        path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
