"""Decoder comparison on the repaired surface-GKP code (C++ engine).

    python examples/thesis/decoder_comparison.py

Reads the campaigns results/thesis_decoders/decoders-<model>-<algo>.csv
(algo: mwpm, uf, bp, bpm) and reports, for every noise model and decoder,
  * the crossings of successive distances (threshold estimates) in sigma, in
    squeezing, and as the single-mode flip probability p(sigma);
  * the logical error rates at every point relative to MWPM (all decoders of a
    model decode the same sampled errors: the campaigns share their seed);
  * for BP and belief-matching, the fraction of shots in which BP did not
    converge.
Writes results/thesis_decoders/decoder-comparison.json.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "thesis"))
sys.path.insert(0, str(ROOT / "python"))
from cpp_agreement import crossings  # noqa: E402

from lidmas.gkp_reference import db_from_sigma, single_mode_logical_error, wilson  # noqa: E402

RES = ROOT / "results" / "thesis_decoders"
MODELS = {
    "cc-hard": ("code capacity, hard", ["mwpm", "uf", "bp", "bpm"]),
    "cc-analog": ("code capacity, analog", ["mwpm", "uf", "bp", "bpm"]),
    "phenom": ("phenomenological, hard", ["mwpm", "uf", "bpm"]),
    "circuit-hard": ("circuit level, hard", ["mwpm", "uf", "bpm"]),
    "circuit-analog": ("circuit level, analog", ["mwpm", "uf", "bpm"]),
    "circuit-analog-sub": ("circuit level, analog, sigma_gkp = 0.17", ["mwpm", "uf", "bpm"]),
}


def load(model: str, algo: str):
    p = RES / f"decoders-{model}-{algo}.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    if not rows:
        return None
    key = "sigma_gkp" if "sigma_gkp" in rows[0] else "sigma"
    pts = {}
    for r in rows:
        pts[(int(r["d"]), round(float(r[key]), 6))] = (int(r["shots"]), int(r["fail_x"]), int(r["fail_z"]),
                                                       int(r.get("nonconv") or 0), float(r["seconds"]))
    return pts


def main() -> int:
    out = {"models": {}}
    for model, (label, algos) in MODELS.items():
        data = {a: load(model, a) for a in algos}
        if data["mwpm"] is None:
            print(f"{model}: missing", file=sys.stderr)
            continue
        print(f"\n== {label}")
        m = {"label": label, "decoders": {}}
        for a, pts in data.items():
            if pts is None:
                continue
            cr = crossings({k: v[:3] for k, v in pts.items()})
            rows = []
            for (d, s), (n, fx, fz, nc, secs) in sorted(pts.items()):
                k = fx + fz
                lo, hi = wilson(k, 2 * n)
                ref = data["mwpm"].get((d, s))
                kr = ref[1] + ref[2] if ref else None
                rows.append(dict(d=d, sigma=s, shots=n, failures=k, ler=k / (2 * n), ler_lo=lo, ler_hi=hi,
                                 ratio_to_mwpm=(k / kr) if kr else None,
                                 nonconv_fraction=nc / (2 * n), seconds=secs))
            last = list(cr)[-1] if cr else None
            th = cr.get(last) if last else None
            man = RES / f"decoders-{model}-{a}.json"
            chash = json.loads(man.read_text()).get("campaign_hash") if man.exists() else None
            dec = dict(campaign=f"decoders-{model}-{a}", campaign_hash=chash, crossings=cr, threshold_pair=last, threshold_sigma=th,
                       threshold_db=db_from_sigma(th) if th else None,
                       threshold_p=single_mode_logical_error(th) if th else None, points=rows)
            m["decoders"][a] = dec
            crs = ", ".join(f"{p}: {v:.4f}" if v else f"{p}: none" for p, v in cr.items())
            extra = f" = {dec['threshold_db']:.2f} dB, p = {100 * dec['threshold_p']:.2f}%" if th else ""
            print(f"  {a:5s} crossings {crs}{extra}")
        # error-rate ratios to MWPM at the largest distance
        dmax = max(d for d, _ in data["mwpm"])
        for a, dec in m["decoders"].items():
            r = [(p["sigma"], p["ler"], p["ratio_to_mwpm"], p["nonconv_fraction"]) for p in dec["points"]
                 if p["d"] == dmax]
            txt = "  ".join(f"{s:.3f}:{ler:.3g}(x{rt:.2f})" + (f",nc={nc:.2f}" if nc else "")
                            for s, ler, rt, nc in r if rt is not None)
            print(f"  d={dmax} {a:5s} {txt}")
        out["models"][model] = m
    # sub-threshold suppression factors Lambda = LER(d) / LER(d + 2)
    sub = out["models"].get("circuit-analog-sub")
    if sub:
        print("\n== suppression factors at sigma_gkp = 0.17")
        for a, dec in sub["decoders"].items():
            pts = sorted(dec["points"], key=lambda p: p["d"])
            lam = {f"{p['d']},{q['d']}": p["ler"] / q["ler"] for p, q in zip(pts, pts[1:]) if q["failures"]}
            dec["suppression"] = lam
            print(f"  {a:5s} " + "  ".join(f"{k}: {v:.2f}" for k, v in lam.items()))
    (RES / "decoder-comparison.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
