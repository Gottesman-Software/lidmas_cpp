"""Noisy inner correction (ancilla noise ratio L): required squeezing and break-even L.

Reads results/engine/anc_*.csv (phenomenological model with --anc-ratio) and writes
results/anc_analysis.json.  Required sigma at a target logical rate is found by
log-linear interpolation of the mean (X,Z) failure rate between bracketing sigma points.
"""
import csv, json, math, os, glob
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "results", "engine")

def load():
    tab = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(E, "anc_*.csv"))):
        if os.path.basename(f).startswith("anc_scan"):
            continue
        for r in csv.DictReader(open(f)):
            key = (r["inner"], r["decoder"], float(r["anc_ratio"]), int(r["d"]))
            n = int(r["shots"])
            fx, fz = int(r["fail_x"]), int(r["fail_z"])
            tab[key][float(r["sigma"])] = ((fx + fz) / (2 * n), fx + fz, n)
    return tab

def sigma_at(curve, target):
    """Largest sigma with p <= target, interpolated log-linearly; None if not bracketed."""
    s = sorted(curve)
    for a, b in zip(s, s[1:]):
        pa, pb = curve[a][0], curve[b][0]
        if pa <= target < pb and pa > 0:
            t = (math.log(target) - math.log(pa)) / (math.log(pb) - math.log(pa))
            return a + t * (b - a)
    return None

def sdb(sig):
    return -10 * math.log10(2 * sig * sig)

def main():
    tab = load()
    targets = [1e-3, 1e-4]
    req = {}
    for key, curve in sorted(tab.items()):
        name = f"{key[0]}_{key[1]}_L{key[2]:g}_d{key[3]}"
        req[name] = {f"{t:g}": (None if (x := sigma_at(curve, t)) is None else
                                {"sigma": round(x, 4), "s_dB": round(sdb(x), 3)})
                     for t in targets}
    out = {"required": req}

    # Equal-mode comparison with ancillas: square d=9 (289) vs D4 d=7 (254 modes).
    sq = tab.get(("square", "analog", 1.0, 9)) or next(
        (v for k, v in tab.items() if k[0] != "d4" and k[0] != "hex" and k[2] == 1.0 and k[3] == 9), None)
    cmp = {}
    for t in targets:
        s_sq = sigma_at(sq, t) if sq else None
        row = {"square_d9_L1": s_sq}
        pts = []
        for (inner, dec, L, d), curve in tab.items():
            if inner == "d4" and d == 7:
                x = sigma_at(curve, t)
                row[f"d4_d7_L{L:g}"] = x
                if x is not None:
                    pts.append((L, x))
                if x is not None and s_sq is not None:
                    row[f"saving_dB_L{L:g}"] = round(20 * math.log10(x / s_sq), 3)
        pts.sort()
        be = None
        if s_sq is not None:
            for (L1, x1), (L2, x2) in zip(pts, pts[1:]):
                if x1 >= s_sq > x2:
                    be = L1 + (L2 - L1) * (x1 - s_sq) / (x1 - x2)
        row["break_even_L"] = None if be is None else round(be, 3)
        row["break_even_ancilla_penalty_dB"] = None if be is None else round(20 * math.log10(be), 2)
        cmp[f"{t:g}"] = row
    out["equal_modes_sq9_vs_d4d7"] = cmp
    json.dump(out, open(os.path.join(HERE, "results", "anc_analysis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
