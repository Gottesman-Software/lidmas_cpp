"""Per-shot cost of the circuit-level model: reference path versus C++ engine.

    python examples/thesis/bench_circuit.py LIDMAS_GKP_BINARY OUT_DIR

Times identical points (d = 13, GKP noise only with analog and hard decoding,
and analog decoding with 0.1% loss per time step) on
  * the reference path, one process (simulation and decoding only: the
    calibration pass is run first and cached, so it is excluded);
  * the C++ engine on 1 and on 20 threads, three repetitions each (end to
    end, including the exact width pass).
Writes bench_circuit.csv (seconds per shot and sector pair).
"""
from __future__ import annotations

import csv
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from lidmas.gkp_circuit import run_point  # noqa: E402

D = 13
POINTS = [  # (label, sigma_gkp, sigma_circuit, decoder)
    ("analog", 0.19, 0.0, "analog"),
    ("hard", 0.165, 0.0, "hard"),
    ("analog, 0.1% loss", 0.165, math.sqrt(0.001 / 0.999), "analog"),
]
REF_SHOTS = 2000
CPP_SHOTS = {1: 20000, 20: 200000}
REPEATS = 3


def cpp_seconds(binary: str, sg: float, sc: float, decoder: str, shots: int, threads: int) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "b.csv"
        t0 = time.perf_counter()
        subprocess.run([binary, "--noise=circuit_level", f"--d={D}", f"--sigma-gkp={sg!r}", f"--sigma={sc!r}",
                        f"--shots={shots}", f"--decoder={decoder}", f"--threads={threads}", "--seed=5",
                        f"--out={out}"], check=True, capture_output=True)
        return time.perf_counter() - t0


def main(binary: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, sg, sc, dec in POINTS:
        run_point(D, sg, sc, 200, dec, seed=1)          # warm-up: fills the calibration cache
        t0 = time.perf_counter()
        run_point(D, sg, sc, REF_SHOTS, dec, seed=2)
        ref = (time.perf_counter() - t0) / REF_SHOTS
        row = dict(point=label, d=D, sigma_gkp=sg, sigma=sc, decoder=dec, ref_ms_per_shot=1e3 * ref)
        for th, shots in CPP_SHOTS.items():
            ts = [cpp_seconds(binary, sg, sc, dec, shots, th) / shots for _ in range(REPEATS)]
            row[f"cpp{th}_ms_per_shot"] = 1e3 * statistics.median(ts)
            row[f"cpp{th}_min"] = 1e3 * min(ts)
            row[f"cpp{th}_max"] = 1e3 * max(ts)
        row["per_core"] = row["ref_ms_per_shot"] / row["cpp1_ms_per_shot"]
        row["parallel"] = row["cpp1_ms_per_shot"] / row["cpp20_ms_per_shot"]
        row["total"] = row["ref_ms_per_shot"] / row["cpp20_ms_per_shot"]
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    with (out_dir / "bench_circuit.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2])))
