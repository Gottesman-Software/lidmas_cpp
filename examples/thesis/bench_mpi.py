"""MPI scaling of lidmas_gkp (code capacity, d = 13, sigma = 0.56, both sectors).

    python examples/thesis/bench_mpi.py LIDMAS_GKP_MPI_BINARY OUT_DIR

The binary must be built with -DLIDMAS_WITH_MPI=ON (and PyMatching). Writes
  mpi_strong.csv  fixed work (4e5 hard / 1e5 analog shots per sector), P ranks x 1 thread
  mpi_hybrid.csv  fixed hard work on 20 cores split as ranks x threads
  mpi_weak.csv    hard decoding, 5e4 shots per sector and rank, P ranks x 1 thread
Times are the engine's own wall clock for the point (both sectors, including
the final MPI_Allreduce; excluding mpirun start-up), median of REPEATS runs.
Every row also records the X-sector failure count; within an experiment of
fixed work it must be identical for every layout, and the script stops if not.
"""
from __future__ import annotations

import csv
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

D, SIGMA, SEED = 13, 0.56, 20261206
REPEATS = 3
RANKS = [1, 2, 4, 8, 12, 16, 20, 24, 28]
STRONG_SHOTS = {"hard": 400_000, "analog": 100_000}
HYBRID = [(1, 20), (2, 10), (4, 5), (5, 4), (10, 2), (20, 1)]
WEAK_SHOTS_PER_RANK = 50_000


def run(binary: str, ranks: int, threads: int, decoder: str, shots: int) -> tuple[float, int, int]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "m.csv"
        subprocess.run(["mpirun", "--oversubscribe", "-np", str(ranks), binary, "--noise=code_capacity",
                        f"--d={D}", f"--sigma={SIGMA}", f"--shots={shots}", f"--decoder={decoder}",
                        f"--seed={SEED}", f"--threads={threads}", f"--out={out}"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        row = next(csv.DictReader(out.open()))
        return float(row["seconds"]), int(row["fail_x"]), int(row["fail_z"])


def timed(binary: str, ranks: int, threads: int, decoder: str, shots: int) -> tuple[float, float, float, int, int]:
    runs = [run(binary, ranks, threads, decoder, shots) for _ in range(REPEATS)]
    if len({(fx, fz) for _, fx, fz in runs}) != 1:
        raise SystemExit(f"repeat counts differ at ranks={ranks} threads={threads}: {runs}")
    secs = [s for s, _, _ in runs]
    return statistics.median(secs), min(secs), max(secs), runs[0][1], runs[0][2]


def check_same(rows: list[dict], key: str) -> None:
    counts = {(r["fail_x"], r["fail_z"]) for r in rows}
    if len(counts) != 1:
        raise SystemExit(f"{key}: failure counts differ between layouts: {counts}")


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    binary, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    strong = []
    for decoder, shots in STRONG_SHOTS.items():
        rows = []
        for p in RANKS:
            med, lo, hi, fx, fz = timed(binary, p, 1, decoder, shots)
            rows.append(dict(decoder=decoder, ranks=p, threads=1, shots=shots, seconds=med, seconds_min=lo,
                             seconds_max=hi, fail_x=fx, fail_z=fz))
            print(f"strong {decoder} P={p}: {med:.2f} s, fail_x={fx}", flush=True)
        check_same(rows, f"strong {decoder}")
        t1 = rows[0]["seconds"]
        for r in rows:
            r["speedup"] = t1 / r["seconds"]
            r["efficiency"] = r["speedup"] / r["ranks"]
        strong += rows
    write(out_dir / "mpi_strong.csv", strong)

    hybrid = []
    for p, t in HYBRID:
        med, lo, hi, fx, fz = timed(binary, p, t, "hard", STRONG_SHOTS["hard"])
        hybrid.append(dict(decoder="hard", ranks=p, threads=t, shots=STRONG_SHOTS["hard"], seconds=med,
                           seconds_min=lo, seconds_max=hi, fail_x=fx, fail_z=fz))
        print(f"hybrid {p}x{t}: {med:.2f} s, fail_x={fx}", flush=True)
    check_same(hybrid + [r for r in strong if r["decoder"] == "hard"], "hybrid")
    write(out_dir / "mpi_hybrid.csv", hybrid)

    weak = []
    for p in RANKS:
        shots = WEAK_SHOTS_PER_RANK * p
        med, lo, hi, fx, fz = timed(binary, p, 1, "hard", shots)
        weak.append(dict(decoder="hard", ranks=p, threads=1, shots=shots, seconds=med, seconds_min=lo,
                         seconds_max=hi, fail_x=fx, fail_z=fz))
        print(f"weak P={p}: {med:.2f} s ({shots} shots), fail_x={fx}", flush=True)
    t1 = weak[0]["seconds"]
    for r in weak:
        r["efficiency"] = t1 / r["seconds"]
    # The largest weak-scaling run must reproduce a single-rank run of the same total work.
    _, fx1, fz1 = run(binary, 1, 20, "hard", weak[-1]["shots"])
    if (fx1, fz1) != (weak[-1]["fail_x"], weak[-1]["fail_z"]):
        raise SystemExit(f"weak P={RANKS[-1]} differs from one rank: {(fx1, fz1)}")
    write(out_dir / "mpi_weak.csv", weak)


if __name__ == "__main__":
    main()
