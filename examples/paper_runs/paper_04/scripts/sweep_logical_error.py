#!/usr/bin/env python3
"""Logical-error sweep over distance and data-noise rate (reference generator).

For each family, distance d and error rate p this generates one request stream
with the LiDMaS+ classical reference generator, replays it through every
decoder with the lidmas binary, and scores the residual against the hidden
truth on the weight-d logical test row (valid k = 1 planar code).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path
import importlib.util
import sys


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lidmas-bin", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--families", default="surface,gkp")
    ap.add_argument("--distances", default="3,5,7")
    ap.add_argument("--error-rates", default="0.004,0.006,0.008,0.010,0.012,0.016,0.020")
    ap.add_argument("--gkp-sigmas", default="0.20,0.24,0.28,0.32,0.36,0.40",
                    help="GKP shift sigmas swept at fixed --gkp-error-rate (GKP noise is set by sigma).")
    ap.add_argument("--gkp-error-rate", type=float, default=0.008)
    ap.add_argument("--decoders", default="bp,mwpm,uf")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260409)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("gcr_sweep", args.generator)
    gen = importlib.util.module_from_spec(spec)
    sys.modules["gcr_sweep"] = gen
    spec.loader.exec_module(gen)

    rows = []
    base = json.loads(Path(args.base_config).read_text())
    with tempfile.TemporaryDirectory() as tdir:
        t = Path(tdir)
        for fam in args.families.split(","):
            for d in [int(x) for x in args.distances.split(",")]:
                if fam == "gkp":
                    points = [(args.gkp_error_rate, float(x)) for x in args.gkp_sigmas.split(",")]
                else:
                    points = [(float(x), 0.18) for x in args.error_rates.split(",")]
                for p, sigma in points:
                    gdir = t / f"{fam}_{d}_{p}_{sigma}"
                    subprocess.run(
                        ["python3", args.generator, "--out-dir", str(gdir), "--code-family", fam,
                         "--shots", str(args.shots), "--distance", str(d), "--rounds", str(args.rounds),
                         "--error-rate", str(p), "--sigma", str(sigma), "--seed", str(args.seed),
                         "--pennylane-mode", "disabled", "--qiskit-mode", "disabled", "--cirq-mode", "disabled"],
                        check=True, capture_output=True)
                    req = gdir / "decoder_requests_lidmas_reference.ndjson"
                    truth = [json.loads(l) for l in (gdir / "truth_lidmas_reference.ndjson").read_text().splitlines() if l.strip()]
                    logical = set(truth[0]["logical_indices"])
                    no_corr = sum(len(set(tr["x_error_indices"]) & logical) % 2 for tr in truth)
                    zsup = gen.build_surface_geometry(d).z_supports
                    measured = []
                    for line in req.read_text().splitlines():
                        if not line.strip():
                            continue
                        syn = [0] * len(zsup)
                        for ev in json.loads(line)["events"]:
                            if ev["type"] == "Z":
                                syn[ev["index"]] ^= 1
                        measured.append(syn)
                    for dec in args.decoders.split(","):
                        cfg = dict(base, distance=d, decoder_name=dec)
                        cfg_path = gdir / f"cfg_{dec}.json"
                        cfg_path.write_text(json.dumps(cfg))
                        resp = gdir / f"resp_{dec}.ndjson"
                        subprocess.run(
                            [args.lidmas_bin, "--decoder_io_replay", f"--decoder_io_in={req}",
                             f"--decoder_io_out={resp}", f"--decoder_io_config={cfg_path}",
                             "--decoder_io_continue_on_error"], check=True, capture_output=True)
                        fails = 0
                        flips = 0
                        consistent = 0
                        for tr, line, syn in zip(truth, resp.read_text().splitlines(), measured):
                            r = json.loads(line)
                            c = set(r["correction"].get("qubit_flips_x", []))
                            flips += len(c)
                            consistent += all((len(c & set(sup)) % 2) == syn[j] for j, sup in enumerate(zsup))
                            fails += len((set(tr["x_error_indices"]) ^ c) & logical) % 2
                        lo, hi = wilson(fails, len(truth))
                        rows.append({
                            "family": fam, "distance": d, "error_rate": p, "sigma": sigma, "decoder": dec,
                            "shots": len(truth), "logical_failures": fails,
                            "logical_error_rate": fails / len(truth), "ci95_low": lo, "ci95_high": hi,
                            "no_correction_rate": no_corr / len(truth), "avg_flip_count": flips / len(truth),
                            "syndrome_consistency": consistent / len(truth),
                        })
                        print(f"{fam} d={d} p={p} sigma={sigma} {dec}: LER={fails/len(truth):.4f}")
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
