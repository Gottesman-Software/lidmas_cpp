"""Agreement of the C++ phenomenological and circuit-level engines with the reference path.

    python examples/thesis/cpp_agreement.py OUT_DIR

For every pair (reference campaign, C++ campaign at the same points with a new
seed) it runs the two-proportion z-tests of agreement_test.py (each sector,
Bonferroni-corrected at family-wise alpha = 0.01), and compares the crossings
of successive distances, located by linear interpolation of
log p_L(d') - log p_L(d) in the width.  Writes cpp_agreement.json.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agreement_test import load, ztest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAIRS = [
    ("phenom-threshold", "results/thesis_tolerance/phenom-threshold.csv",
     "results/thesis_cpp_agreement/cpp-phenom-threshold.csv"),
    ("circuit-crossing-analog", "results/thesis_circuit/circuit-crossing-analog.csv",
     "results/thesis_cpp_agreement/cpp-circuit-crossing-analog.csv"),
    ("circuit-crossing-hard", "results/thesis_circuit/circuit-crossing-hard.csv",
     "results/thesis_cpp_agreement/cpp-circuit-crossing-hard.csv"),
    ("circuit-budget-analog-eta999", "results/thesis_circuit/circuit-budget-analog-eta999.csv",
     "results/thesis_cpp_agreement/cpp-circuit-budget-analog-eta999.csv"),
]
ALPHA = 0.01


def crossings(pts: dict) -> dict:
    """Crossings of successive distances: {"d,d'": width} (None if no sign change)."""
    ds = sorted({k[0] for k in pts})
    out = {}
    for a, b in zip(ds, ds[1:]):
        xs = sorted({k[1:] for k in pts if k[0] == a} & {k[1:] for k in pts if k[0] == b})
        diff = []
        for x in xs:
            na, xa, za = pts[(a, *x)]
            nb, xb, zb = pts[(b, *x)]
            la = math.log(max(xa + za, 0.5) / (2 * na))
            lb = math.log(max(xb + zb, 0.5) / (2 * nb))
            diff.append((x[0], lb - la))
        val = None
        for (s0, g0), (s1, g1) in zip(diff, diff[1:]):
            if g0 < 0 <= g1:
                val = s0 + (s1 - s0) * (-g0) / (g1 - g0)
                break
        out[f"{a},{b}"] = val
    return out


def main(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tests, summary = [], {}
    for name, ref_p, cpp_p in PAIRS:
        ref, cpp = load(ROOT / ref_p), load(ROOT / cpp_p)
        keys = sorted(set(ref) & set(cpp))
        if len(keys) != len(ref) or len(keys) != len(cpp):
            raise SystemExit(f"{name}: point sets differ")
        zs = []
        for k in keys:
            n1, x1, z1 = ref[k]
            n2, x2, z2 = cpp[k]
            for sec, a, b in (("X", x1, x2), ("Z", z1, z2)):
                z = ztest(a, n1, b, n2)
                zs.append(z)
                tests.append((name, k, sec, z))
        summary[name] = dict(points=len(keys), comparisons=len(zs),
                             max_abs_z=max(abs(z) for z in zs),
                             rms_z=math.sqrt(sum(z * z for z in zs) / len(zs)),
                             crossings_reference=crossings(ref), crossings_cpp=crossings(cpp))
    m = len(tests)
    zcrit = NormalDist().inv_cdf(1 - ALPHA / (2 * m))
    worst = max(tests, key=lambda t: abs(t[3]))
    chi2 = sum(t[3] ** 2 for t in tests)
    res = dict(alpha=ALPHA, comparisons=m, z_critical=zcrit, max_abs_z=abs(worst[3]),
               worst=dict(campaign=worst[0], point=list(worst[1]), sector=worst[2]),
               chi2=chi2, dof=m, passed=abs(worst[3]) <= zcrit, campaigns=summary)
    (out_dir / "cpp_agreement.json").write_text(json.dumps(res, indent=2))
    for name, s in summary.items():
        print(f"{name}: {s['comparisons']} comparisons, max|z|={s['max_abs_z']:.2f}, rms z={s['rms_z']:.2f}")
        for pair in s["crossings_reference"]:
            r, c = s["crossings_reference"][pair], s["crossings_cpp"][pair]
            print(f"   d={pair}: reference {r if r is None else round(r, 4)}  cpp {c if c is None else round(c, 4)}")
    print(f"all: {m} comparisons, Bonferroni |z| critical {zcrit:.2f}, max |z| {abs(worst[3]):.2f} "
          f"({worst[0]} {worst[1]} {worst[2]}), chi2 {chi2:.1f}/{m}")
    print("AGREEMENT: PASS" if res["passed"] else "AGREEMENT: FAIL")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
