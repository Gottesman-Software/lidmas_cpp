#!/usr/bin/env python3
"""Replay the paper_04 main matrix through a lidmas binary and score it.

Usage: score_main_matrix.py LIDMAS_BIN REPO_ROOT STREAM_DIR OUT_DIR

STREAM_DIR holds two folders, surface/ and gkp/, each written by
generate_comparison_requests.py for d = 5 (see results/rerun_v1.3.0/README.md).
Writes table_main.csv (15 cells: weight, logical error rate with Wilson 95%
interval, syndrome consistency) and table_deltas.csv (paired-bootstrap
differences, 5000 resamples, seed 1) to OUT_DIR.
"""
import csv, importlib.util, json, math, random, subprocess, sys
from pathlib import Path
binp, repo, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
spec = importlib.util.spec_from_file_location("gcr", repo / "examples/paper_runs/paper_04/scripts/generate_comparison_requests.py")
gen = importlib.util.module_from_spec(spec); sys.modules["gcr"] = gen; spec.loader.exec_module(gen)
zsup = gen.build_surface_geometry(5).z_supports
base = json.loads((repo / "schemas/surface_decoder_adapter_config.json").read_text())
STREAMS = [("surface", "lidmas_reference", "Surface"), ("gkp", "lidmas_reference", "GKP, nearest rounding"),
           ("gkp", "pennylane", "GKP, biased rounding"), ("gkp", "qiskit", "GKP, noisy readout"),
           ("gkp", "cirq", "GKP, window threshold")]
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return max(0.0, c-h), min(1.0, c+h)
def jl(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
fail = {}; rows = []
for fam, ds, name in STREAMS:
    d = root / fam; req = d / f"decoder_requests_{ds}.ndjson"; truth = jl(d / f"truth_{ds}.ndjson")
    logical = set(truth[0]["logical_indices"])
    nocorr = sum(len(set(t["x_error_indices"]) & logical) % 2 for t in truth) / len(truth)
    meas = []
    for r in jl(req):
        syn = [0]*len(zsup)
        for ev in r["events"]:
            if ev["type"] == "Z": syn[ev["index"]] ^= 1
        meas.append(syn)
    for dec in ("bp", "mwpm", "uf"):
        cfg = out / f"cfg_{dec}.json"; cfg.write_text(json.dumps(dict(base, distance=5, decoder_name=dec)))
        resp = out / f"resp_{fam}_{ds}_{dec}.ndjson"
        subprocess.run([binp, "--decoder_io_replay", f"--decoder_io_in={req}", f"--decoder_io_out={resp}",
                        f"--decoder_io_config={cfg}", "--decoder_io_continue_on_error"], check=True, capture_output=True)
        rs = jl(resp); assert len(rs) == len(truth)
        f = []; w = 0; cons = 0; empty_nz = 0
        for t, r, syn in zip(truth, rs, meas):
            c = set(r["correction"].get("qubit_flips_x", []))
            w += len(c); cons += all((len(c & set(s)) % 2) == syn[j] for j, s in enumerate(zsup))
            empty_nz += (not c) and any(syn)
            f.append(len((set(t["x_error_indices"]) ^ c) & logical) % 2)
        fail[(name, dec)] = f; k = sum(f); lo, hi = wilson(k, len(f))
        rows.append(dict(stream=name, decoder=dec.upper(), shots=len(f), mean_weight=round(w/len(f), 2), failures=k,
                         ler=k/len(f), lo=round(lo, 4), hi=round(hi, 4), consistency=round(cons/len(f), 3),
                         empty_with_syndrome=round(empty_nz/len(f), 4), no_correction=nocorr,
                         no_event_frac=round(sum(1 for s in meas if not any(s))/len(meas), 3)))
def boot(a, b, n=5000, seed=1):
    rng = random.Random(seed); N = len(a); d = [x-y for x, y in zip(a, b)]; vals = []
    for _ in range(n):
        vals.append(sum(d[rng.randrange(N)] for _ in range(N))/N)
    vals.sort(); return sum(d)/N, vals[int(0.025*n)], vals[int(0.975*n)-1]
deltas = []
for a, b in (("BP", "MWPM"), ("UF", "MWPM")):
    m, lo, hi = boot(fail[("Surface", a.lower())], fail[("Surface", b.lower())])
    deltas.append(dict(what=f"Surface {a} - {b}", delta=round(m, 4), lo=round(lo, 4), hi=round(hi, 4)))
for rule in ("biased rounding", "noisy readout", "window threshold"):
    for dec in ("bp", "mwpm", "uf"):
        m, lo, hi = boot(fail[(f"GKP, {rule}", dec)], fail[("GKP, nearest rounding", dec)])
        deltas.append(dict(what=f"{rule} {dec.upper()} - nearest", delta=round(m, 4), lo=round(lo, 4), hi=round(hi, 4)))
for nm, rr in (("table_main.csv", rows), ("table_deltas.csv", deltas)):
    with (out / nm).open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); wr.writeheader(); wr.writerows(rr)
for r in rows: print(f'{r["stream"]:24s} {r["decoder"]:5s} w={r["mean_weight"]:.2f} LER={r["ler"]:.4f} [{r["lo"]:.4f},{r["hi"]:.4f}] cons={r["consistency"]:.3f} nocorr={r["no_correction"]:.4f}')
for r in deltas: print(f'{r["what"]:34s} {r["delta"]:+.4f} [{r["lo"]:+.4f},{r["hi"]:+.4f}]')
