"""Agreement of the legacy surface engine (lidmas --surface_threshold) with the
reference path after the batch-10 repair.

    python examples/thesis/legacy_agreement.py --lidmas build/lidmas \
        [--lidmas-before <binary built from the pre-repair main>]

The legacy engine has three noise modes on the planar surface code:
  pauli   X errors with probability p, Z-check sector only;
  hybrid  Gaussian shifts digitized to Pauli errors, Z-check sector only
          (HybridEngine);
  gkp     Gaussian shifts digitized to Pauli errors, both sectors, failure if
          either sector fails.
For every mode, distance and noise value this script runs the legacy binary
and an independent reference (lidmas.gkp_reference.PlanarSurfaceCode with
PyMatching) on the same model, and compares the two logical error rates with a
two-proportion z-test. With --lidmas-before it also runs the pre-repair binary
at the same points, to quantify the defects that the repair removes.

Two further parts:
  ties       decodes identical syndromes with the legacy matcher
             (examples/thesis/legacy/check_graph_decode.cpp, compiled here) and
             with PyMatching, and compares correction weights and logical
             outcomes shot by shot. Equal weights on every shot show that both
             are minimum-weight; differing outcomes are ties between
             minimum-weight corrections in different logical classes.
  crossings  finer sweeps of the repaired engine around threshold (pauli and
             hybrid modes, d = 9 and 13), the corrected values for the
             publications that used the legacy engine.

Writes results/thesis_legacy/legacy-agreement.{json,csv}.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from lidmas.gkp_reference import PlanarSurfaceCode, sample_gkp  # noqa: E402

OUT = ROOT / "results" / "thesis_legacy"
DISTANCES = (5, 9, 13)
SHOTS = 100_000
POINTS = {
    "pauli": (0.06, 0.08, 0.10, 0.12),
    "hybrid": (0.45, 0.50, 0.54, 0.58),
    "gkp": (0.45, 0.50, 0.54, 0.58),
}
SEED = 20261208


def run_legacy(binary: str, mode: str, d: int, x: float, shots: int, seed: int) -> int:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.csv"
        args = [binary, "--surface_threshold", "--decoder=mwpm", f"--d={d}", f"--mode={mode}",
                f"--trials={shots}", f"--min_trials={shots}", f"--max_trials={shots}",
                f"--seed={seed}", "--threads=16", f"--out={out}"]
        if mode == "pauli":
            args += [f"--p_start={x}", f"--p_end={x}", "--p_step=1"]
        else:
            args += [f"--sigma_start={x}", f"--sigma_end={x}", "--sigma_step=1"]
        subprocess.run(args, check=True, capture_output=True, text=True)
        rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1, rows
    r = rows[0]
    n = int(r["trials"])
    assert n == shots, (n, shots)
    return round(float(r["ler"]) * n)


def _sector_fail(h, logical, flips):
    import pymatching
    syn = (flips @ h.T) % 2
    pred = pymatching.Matching.from_check_matrix(h).decode_batch(syn.astype(np.uint8))
    return ((flips ^ pred.astype(np.uint8)) @ logical) % 2


def run_reference(mode: str, d: int, x: float, shots: int, seed: int) -> int:
    code = PlanarSurfaceCode(d)
    rng = np.random.default_rng(seed)
    if mode == "pauli":
        fx = (rng.random((shots, code.n)) < x).astype(np.uint8)
        return int(_sector_fail(code.hz, code.z_logical, fx).sum())
    fx, _ = sample_gkp(rng, shots, code.n, x)
    fail = _sector_fail(code.hz, code.z_logical, fx)
    if mode == "gkp":
        fz, _ = sample_gkp(rng, shots, code.n, x)
        fail = fail | _sector_fail(code.hx, code.x_logical, fz)
    return int(fail.sum())


TIE_POINTS = ((9, 0.10), (13, 0.10), (13, 0.12))
TIE_SHOTS = 20_000
CROSS = {"pauli": [0.095 + 0.0025 * i for i in range(7)],
         "hybrid": [0.525 + 0.005 * i for i in range(7)]}
CROSS_D = (9, 13)
CROSS_SHOTS = 200_000


def tie_check(cxx: str) -> list[dict]:
    import pymatching
    src = ROOT / "src"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "cg"
        subprocess.run([cxx, "-O2", "-std=c++20", f"-I{ROOT / 'include'}",
                        str(ROOT / "examples/thesis/legacy/check_graph_decode.cpp"),
                        str(src / "surface/CheckGraphDecoding.cpp"), str(src / "surface/BlossomMWPM.cpp"),
                        str(src / "core/BinaryMatrix.cpp"), "-o", str(exe)], check=True)
        out = []
        for d, p in TIE_POINTS:
            code = PlanarSurfaceCode(d)
            h, L = code.hz, code.z_logical
            rng = np.random.default_rng(SEED + d)
            f = (rng.random((TIE_SHOTS, code.n)) < p).astype(np.uint8)
            syn = (f @ h.T) % 2
            pm = pymatching.Matching.from_check_matrix(h).decode_batch(syn.astype(np.uint8)).astype(np.uint8)
            inp = (f"{h.shape[0]} {h.shape[1]}\n" + "\n".join(" ".join(map(str, r)) for r in h)
                   + f"\n{TIE_SHOTS}\n" + "\n".join(" ".join(map(str, r)) for r in syn) + "\n")
            res = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout
            lg = np.array(res.split(), dtype=np.uint8).reshape(TIE_SHOTS, -1)
            assert ((lg @ h.T) % 2 == syn).all()
            wl, wp = lg.sum(1), pm.sum(1)
            fl, fp = ((f ^ lg) @ L) % 2, ((f ^ pm) @ L) % 2
            row = dict(d=d, p=p, shots=TIE_SHOTS, legacy_lighter=int((wl < wp).sum()),
                       legacy_heavier=int((wl > wp).sum()), fail_legacy=int(fl.sum()), fail_pymatching=int(fp.sum()),
                       outcome_differs=int((fl != fp).sum()))
            print(f"ties d={d} p={p}: weight lighter {row['legacy_lighter']} heavier {row['legacy_heavier']}; "
                  f"failures legacy {row['fail_legacy']} pymatching {row['fail_pymatching']}; "
                  f"outcome differs on {row['outcome_differs']}", flush=True)
            out.append(row)
    return out


def crossings(binary: str) -> dict:
    res = {}
    point = 1000
    for mode, xs in CROSS.items():
        ler = {}
        for d in CROSS_D:
            for x in xs:
                point += 1
                ler[(d, x)] = run_legacy(binary, mode, d, x, CROSS_SHOTS, SEED + point) / CROSS_SHOTS
        diff = [(x, ler[(CROSS_D[1], x)] - ler[(CROSS_D[0], x)]) for x in xs]
        cross = None
        for (x0, g0), (x1, g1) in zip(diff, diff[1:]):
            if g0 < 0 <= g1:
                cross = x0 + (x1 - x0) * (-g0) / (g1 - g0)
        res[mode] = dict(values=xs, distances=list(CROSS_D), shots=CROSS_SHOTS,
                         ler={str(d): [ler[(d, x)] for x in xs] for d in CROSS_D}, crossing=cross)
        print(f"crossing {mode} d={CROSS_D[0]}/{CROSS_D[1]}: {cross}", flush=True)
    return res


def two_prop_z(k1: int, k2: int, n: int) -> float:
    p = (k1 + k2) / (2 * n)
    if p in (0.0, 1.0):
        return 0.0
    return (k1 / n - k2 / n) / math.sqrt(2 * p * (1 - p) / n)


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lidmas", required=True)
    ap.add_argument("--lidmas-before")
    ap.add_argument("--shots", type=int, default=SHOTS)
    ap.add_argument("--cxx", default="c++")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    point = 0
    for mode, xs in POINTS.items():
        for d in DISTANCES:
            for x in xs:
                point += 1
                seed = SEED + point
                ref = run_reference(mode, d, x, a.shots, seed)
                new = run_legacy(a.lidmas, mode, d, x, a.shots, seed)
                row = dict(mode=mode, d=d, x=x, shots=a.shots, reference=ref, legacy=new,
                           z=two_prop_z(new, ref, a.shots))
                if a.lidmas_before:
                    old = run_legacy(a.lidmas_before, mode, d, x, a.shots, seed)
                    row.update(before=old, z_before=two_prop_z(old, ref, a.shots))
                rows.append(row)
                print(f"{mode:6s} d={d:2d} x={x:.2f}  ref {ref / a.shots:.4f}  repaired {new / a.shots:.4f}"
                      f" (z {row['z']:+.2f})"
                      + (f"  before {row['before'] / a.shots:.4f} (z {row['z_before']:+.1f})" if a.lidmas_before else ""),
                      flush=True)
    crit = NormalDist().inv_cdf(1 - 0.01 / (2 * len(rows)))
    zs = [r["z"] for r in rows]
    summary = dict(comparisons=len(rows), max_abs_z=max(map(abs, zs)), sum_z2=sum(z * z for z in zs),
                   critical_z=crit, shots_per_point=a.shots, distances=list(DISTANCES), points=POINTS,
                   lidmas_sha256=sha256(a.lidmas))
    if a.lidmas_before:
        zb = [r["z_before"] for r in rows]
        summary.update(max_abs_z_before=max(map(abs, zb)), lidmas_before_sha256=sha256(a.lidmas_before))
    print(f"agreement: {len(rows)} comparisons, max |z| {summary['max_abs_z']:.2f} "
          f"(critical {crit:.2f}), sum z^2 {summary['sum_z2']:.1f}")
    with (OUT / "legacy-agreement.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ties = tie_check(a.cxx)
    cross = crossings(a.lidmas)
    (OUT / "legacy-agreement.json").write_text(
        json.dumps(dict(summary=summary, rows=rows, ties=ties, crossings=cross), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
