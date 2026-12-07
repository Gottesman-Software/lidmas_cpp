"""Per-shot cost of the graph decoders of the C++ engine.

    python examples/thesis/bench_decoders.py LIDMAS_GKP_BINARY OUT_DIR

Runs identical points with every decoder on one thread, three repetitions
each, end to end (sampling, width pass and decoding of both sectors):
  * code capacity, analog, d = 21, sigma = 0.58;
  * phenomenological, d = 11, sigma = 0.38;
  * circuit level, analog, d = 13, sigma_gkp = 0.17 and 0.19.
Writes bench_decoders.csv (microseconds per shot, median and range).
"""
from __future__ import annotations

import csv
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POINTS = [  # label, engine args, shots per decoder
    ("code capacity, analog, d=21, sigma=0.58",
     ["--d=21", "--sigma=0.58", "--decoder=analog"], {"mwpm": 20000, "uf": 20000, "bp": 5000, "bpm": 5000}),
    ("phenomenological, d=11, sigma=0.38",
     ["--noise=phenomenological", "--d=11", "--sigma=0.38"], {"mwpm": 20000, "uf": 20000, "bpm": 2000}),
    ("circuit level, analog, d=13, sigma_gkp=0.17",
     ["--noise=circuit_level", "--d=13", "--sigma-gkp=0.17", "--decoder=analog"],
     {"mwpm": 20000, "uf": 20000, "bpm": 5000}),
    ("circuit level, analog, d=13, sigma_gkp=0.19",
     ["--noise=circuit_level", "--d=13", "--sigma-gkp=0.19", "--decoder=analog"],
     {"mwpm": 20000, "uf": 20000, "bpm": 2000}),
]
REPEATS = 3


def seconds(binary: str, args: list[str], algo: str, shots: int) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        subprocess.run([binary, *args, f"--algo={algo}", f"--shots={shots}", "--threads=1", "--seed=5",
                        f"--out={Path(tmp) / 'b.csv'}"], check=True, capture_output=True)
        return time.perf_counter() - t0


def main(binary: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, args, shots in POINTS:
        base = None
        for algo, n in shots.items():
            ts = [seconds(binary, args, algo, n) / n * 1e6 for _ in range(REPEATS)]
            row = dict(point=label, algo=algo, shots=n, us_per_shot=statistics.median(ts), us_min=min(ts),
                       us_max=max(ts))
            base = base or row["us_per_shot"]
            row["relative_to_mwpm"] = row["us_per_shot"] / base
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    with (out_dir / "bench_decoders.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2])))
