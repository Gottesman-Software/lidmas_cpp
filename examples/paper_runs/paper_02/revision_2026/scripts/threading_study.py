"""Serial/threaded study: agreement on the d=5 sweeps, and speedup from interleaved repeated timings with a paired bootstrap."""
import csv, subprocess, tempfile, time, os, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; BIN = Path(os.environ.get("LIDMAS_BIN", ROOT.parents[3] / "build/lidmas"))
G = ["--gkp_gate=0.005", "--gkp_idle=0.005", "--gkp_loss=0.005", "--gkp_meas=0"]
def sweep(mode, d, n, thr, seed, dec="mwpm"):
    with tempfile.TemporaryDirectory() as t:
        rng = ["--p_start=0.03", "--p_end=0.12", "--p_step=0.01"] if mode == "pauli" else ["--sigma_start=0.05", "--sigma_end=0.65", "--sigma_step=0.05"] + G
        cmd = [str(BIN), "--surface_threshold", f"--mode={mode}", f"--decoder={dec}", f"--d={d}", *rng, f"--trials={n}", f"--seed={seed}", f"--threads={thr}", f"--out={t}/o.csv"]
        t0 = time.perf_counter(); subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); dt = time.perf_counter() - t0
        k = "sigma" if mode == "gkp" else "pauli_p"
        return dt, [(float(r[k]), float(r["ler"])) for r in csv.DictReader(open(f"{t}/o.csv"))]
out = csv.writer(open(ROOT / "data/threading.csv", "w")); out.writerow("kind mode d threads rep trials x ler seconds loadavg".split())
for mode in ("pauli", "gkp"):                                  # agreement: 1e5 trials per point, seeds independent
    for thr, seed in ((1, 501), (4, 502), (8, 503)):
        dt, pts = sweep(mode, 5, 100000, thr, seed)
        for x, l in pts: out.writerow(["agree", mode, 5, thr, 0, 100000, x, l, dt, os.getloadavg()[0]])
for rep in range(10):                                          # timing: thread counts interleaved within each repetition
    for mode in ("pauli", "gkp"):
        for d, n in ((5, 20000), (9, 5000)):
            for thr in np.random.default_rng(rep).permutation([1, 2, 4, 8]):
                dt, _ = sweep(mode, d, n, thr, 900 + rep); out.writerow(["time", mode, d, thr, rep, n, "", "", dt, os.getloadavg()[0]])
for rep in range(10):                                          # single-thread runtime per decoder, full sweep
    for d in (5, 9):
        for dec in ("mwpm", "uf", "bp"):
            n = 5000 if dec != "bp" else 1000
            dt, _ = sweep("gkp", d, n, 1, 700 + rep, dec); out.writerow(["decoder", dec, d, 1, rep, n, "", "", dt, os.getloadavg()[0]])
