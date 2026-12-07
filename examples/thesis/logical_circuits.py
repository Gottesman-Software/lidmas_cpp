"""Logical circuits of GKP qubits (IR v0.3): validation and squeezing requirements.

    python examples/thesis/logical_circuits.py

Reads the campaigns results/thesis_logical/logical-*.csv and
  * compares every point of the noiseless-gate correction rounds (Steane and
    Knill, Z and X basis) with the closed forms of lidmas.gkp_logical
    (z-scores; the X basis equals the Z basis by the symmetry of the model);
  * gives, for every campaign, the squeezing at which the logical error rate
    of the circuit reaches 1e-2 and 1e-3 (log-linear interpolation between
    swept points), and for the noiseless rounds also the exact value from the
    closed form.
Writes results/thesis_logical/logical-circuits.json.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from lidmas import gkp_logical as g  # noqa: E402
from lidmas.campaign import to_sigma  # noqa: E402

RES = ROOT / "results" / "thesis_logical"
EXACT = {"steane": g.exact_steane, "knill": g.exact_knill}
TARGETS = (1e-2, 1e-3)


def crossing_db(rows, target):
    pts = sorted((float(r["value"]), float(r["ler"])) for r in rows if int(r["failures"]) > 0)
    for (s0, p0), (s1, p1) in zip(pts, pts[1:]):
        if p0 >= target > p1:
            t = (math.log(target) - math.log(p0)) / (math.log(p1) - math.log(p0))
            return s0 + t * (s1 - s0)
    return None


def exact_db(fn, target, lo=4.0, hi=30.0):
    f = lambda s_db: fn(to_sigma("squeezing_db", s_db)) - target  # noqa: E731
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    out = {"campaigns": {}}
    zs = []
    for p in sorted(RES.glob("logical-*.csv")):
        name = p.stem
        rows = list(csv.DictReader(p.open()))
        man = json.loads(p.with_suffix(".json").read_text())
        entry = dict(campaign_hash=man.get("campaign_hash"), checks=man.get("checks"),
                     primitive_operations=man.get("primitive_operations"),
                     required_db={str(t): crossing_db(rows, t) for t in TARGETS}, points=[])
        gad = next((k for k in EXACT if f"-{k}-round-" in name and not name.endswith("noisy")), None)
        basis = name[-1].upper()
        fn = (lambda s, _g=gad, _b=basis: EXACT[_g](s, 0.0, _b)) if gad else None
        for r in rows:
            k, n, s = int(r["failures"]), int(r["shots"]), float(r["sigma_gkp"])
            pt = dict(db=float(r["value"]), sigma_gkp=s, failures=k, shots=n, ler=k / n)
            if gad:
                ex = fn(s)
                pt.update(exact=ex, z=(k / n - ex) / math.sqrt(ex * (1 - ex) / n))
                zs.append(pt["z"])
            entry["points"].append(pt)
        if gad:
            entry["required_db_exact"] = {str(t): exact_db(fn, t) for t in TARGETS}
            mz = max(abs(p["z"]) for p in entry["points"])
            print(f"{name}: max |z| vs closed form {mz:.2f} over {len(rows)} points")
        req = ", ".join(f"{t:g}: {v:.2f} dB" if v else f"{t:g}: n/a" for t, v in
                        ((t, entry["required_db"][str(t)]) for t in TARGETS))
        exs = entry.get("required_db_exact")
        print(f"  {name} checks {entry['checks']} -> {req}"
              + (" (exact " + ", ".join(f"{v:.2f}" for v in exs.values()) + " dB)" if exs else ""))
        out["campaigns"][name] = entry
    if zs:
        alpha = 0.01
        from statistics import NormalDist
        crit = NormalDist().inv_cdf(1 - alpha / (2 * len(zs)))
        out["agreement"] = dict(comparisons=len(zs), max_abs_z=max(map(abs, zs)), chi2=sum(z * z for z in zs),
                                critical_z=crit)
        print(f"agreement: {len(zs)} comparisons, max |z| {max(map(abs, zs)):.2f} (critical {crit:.2f}), "
              f"sum z^2 {sum(z * z for z in zs):.1f}")
    (RES / "logical-circuits.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
