"""paper_02 campaign: every point is 20 independent batches (seeds 1-20).

All decoders see the same noise samples for a given (seed, distance, sweep value),
because the trial seed depends only on these and on the trial and thread index.
Resampling whole batches therefore preserves the pairing between decoders.
"""
import csv, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("LIDMAS_BIN", ROOT.parents[3] / "build/lidmas"))
CH = dict(gate=0.005, idle=0.005, loss=0.005, meas=0.0)
SEEDS = range(1, 21)
F = ["block", "mode", "decoder", "d", "x", "gate", "idle", "loss", "seed", "trials", "fails", "dec_fails", "defect_mean", "weight_mean", "seconds"]

def run(job):
    block, mode, dec, d, x, ch, seed, n = job
    with tempfile.TemporaryDirectory() as t:
        out = f"{t}/o.csv"
        k = "sigma" if mode == "gkp" else "p"
        cmd = ["nice", "-n", "5", str(BIN), "--surface_threshold", f"--mode={mode}", f"--decoder={dec}", f"--d={d}",
               f"--{k}_start={x}", f"--{k}_end={x}", f"--{k}_step=0.05", f"--trials={n}", f"--seed={seed}", "--threads=1", f"--out={out}"]
        if mode == "gkp":
            cmd += [f"--gkp_{c}={v}" for c, v in ch.items()]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dt = time.perf_counter() - t0
        r = list(csv.DictReader(open(out)))
    assert len(r) == 1, job
    r = r[0]; N = int(r["trials"]); assert N == n
    return dict(block=block, mode=mode, decoder=dec, d=d, x=x, gate=ch["gate"], idle=ch["idle"], loss=ch["loss"], seed=seed, trials=N,
                fails=round(float(r["ler"]) * N), dec_fails=round(float(r["decoder_fail_rate"]) * N),
                defect_mean=r["defect_mean"], weight_mean=r["weight_mean"], seconds=round(dt, 4))

def jobs(which):
    gk = sorted({round(0.05 * i, 3) for i in range(1, 14)} | {round(0.46 + 0.01 * i, 3) for i in range(15)})
    pa = sorted({round(0.03 + 0.01 * i, 4) for i in range(10)} | {round(0.085 + 0.0025 * i, 4) for i in range(13)})
    J = []
    if which == "sweep":
        for mode, xs in (("gkp", gk), ("pauli", pa)):
            for dec in ("mwpm", "uf", "bp"):
                for d in (3, 5, 7, 9, 11, 13):
                    n = 10000 if dec != "bp" or d <= 7 else 1000
                    J += [("sweep", mode, dec, d, x, CH, s, n) for x in xs for s in SEEDS]
    elif which == "ablation":
        for sig in (0.40, 0.50):
            for dec in ("mwpm", "uf", "bp"):
                for c in ("gate", "idle", "loss"):
                    for v in (0.0, 0.0025, 0.005, 0.0075, 0.01):
                        J += [("ablation-" + c, "gkp", dec, 5, sig, {**CH, c: v}, s, 20000) for s in SEEDS]
    elif which == "convergence":
        for n in (1000, 3000, 10000, 30000, 100000):
            J += [("convergence", "gkp", dec, 5, 0.50, CH, 1000 + s, n) for dec in ("mwpm", "uf") for s in range(1, 21)]
    return J

if __name__ == "__main__":
    which, workers = sys.argv[1], int(sys.argv[2])
    J = jobs(which)
    J.sort(key=lambda j: -(j[3] ** 2) * j[7])   # longest first
    t0 = time.time()
    with open(ROOT / f"data/{which}.csv", "w", newline="") as f, ThreadPoolExecutor(workers) as ex:
        w = csv.DictWriter(f, F); w.writeheader()
        for i, r in enumerate(ex.map(run, J)):
            w.writerow(r)
            if i % 500 == 0: f.flush(); print(i, len(J), round(time.time() - t0), flush=True)
    print("done", len(J), round(time.time() - t0))
