"""MPI scaling of lidmas_gkp across the nodes of a cluster (code capacity, d = 13, sigma = 0.56).

Run inside a Slurm allocation (see examples/thesis/cluster/bench_mpi.sbatch):

    python examples/thesis/bench_mpi_cluster.py LIDMAS_GKP_MPI_BINARY OUT_DIR
        [--launcher srun|mpirun] [--nodes N] [--tasks-per-node T] [--repeats R]

The node count and the ranks per node come from the allocation (SLURM_JOB_NUM_NODES,
SLURM_NTASKS_PER_NODE) unless given. Every rank runs one thread on its own core. Writes

  cluster_weak.csv    hard decoding, 5e4 shots per sector and rank:
                      one rank, then one node filled, then 2, 4, ... nodes filled
  cluster_strong.csv  fixed work (4e5 hard shots per sector per rank of one node) on 1, 2, 4, ... nodes
  cluster_info.json   node list, processor, launcher and MPI versions, as reported by the machine

Times are the engine's own wall clock for the point (both sectors, including the final
MPI_Allreduce; excluding launcher start-up), median of the repeats. Three checks stop the script:
the failure counts must agree between repeats, between all strong-scaling rows, and between the
largest weak-scaling run and the same number of shots on one node.

The failure counts are not comparable with those of another platform: the Gaussian draws come
from the C++ standard library, and libstdc++ and libc++ produce different streams for one seed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

D, SIGMA, SEED = 13, 0.56, 20261206
WEAK_SHOTS_PER_RANK = 50_000
STRONG_SHOTS_PER_NODE_RANK = 400_000


def node_steps(n: int) -> list[int]:
    """1, 2, 4, ... and the full allocation."""
    steps, k = [], 1
    while k < n:
        steps.append(k)
        k *= 2
    return steps + [n]


def command(launcher: str, nodes: int, ranks: int, per_node: int) -> list[str]:
    if launcher == "srun":
        return ["srun", f"--nodes={nodes}", f"--ntasks={ranks}", f"--ntasks-per-node={per_node}",
                "--cpus-per-task=1", "--cpu-bind=cores", "--exact"]
    if launcher == "mpirun":      # Open MPI inside the allocation
        return ["mpirun", "-np", str(ranks), "--map-by", f"ppr:{per_node}:node", "--bind-to", "core"]
    if launcher == "local":       # one machine, for trying the script out
        return ["mpirun", "--oversubscribe", "-np", str(ranks)]
    raise SystemExit(f"unknown launcher {launcher}")


def run(args, nodes: int, ranks: int, shots: int) -> tuple[float, int, int]:
    per_node = -(-ranks // nodes)
    # the output must be on a file system every node can see
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "m.csv"
        cmd = command(args.launcher, nodes, ranks, per_node) + [
            args.binary, "--noise=code_capacity", f"--d={D}", f"--sigma={SIGMA}", f"--shots={shots}",
            "--decoder=hard", f"--seed={SEED}", "--threads=1", f"--out={out}"]
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, "OMP_NUM_THREADS": "1"})
        if done.returncode != 0 or not out.exists():
            raise SystemExit(f"run failed ({done.returncode}): {' '.join(cmd)}\n{done.stdout[-2000:]}")
        row = next(csv.DictReader(out.open()))
        return float(row["seconds"]), int(row["fail_x"]), int(row["fail_z"])


def timed(args, nodes: int, ranks: int, shots: int) -> dict:
    runs = [run(args, nodes, ranks, shots) for _ in range(args.repeats)]
    if len({(fx, fz) for _, fx, fz in runs}) != 1:
        raise SystemExit(f"repeat counts differ at nodes={nodes} ranks={ranks}: {runs}")
    secs = [s for s, _, _ in runs]
    return dict(nodes=nodes, ranks=ranks, shots=shots, seconds=statistics.median(secs), seconds_min=min(secs),
                seconds_max=max(secs), fail_x=runs[0][1], fail_z=runs[0][2])


def first_line(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30).stdout
        return out.strip().splitlines()[0] if out.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine_info(args) -> dict:
    cpu = ""
    if Path("/proc/cpuinfo").exists():
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), "")
    return dict(
        nodes=args.nodes, tasks_per_node=args.tasks_per_node, launcher=args.launcher, repeats=args.repeats,
        node_list=os.environ.get("SLURM_JOB_NODELIST", ""), partition=os.environ.get("SLURM_JOB_PARTITION", ""),
        cluster=os.environ.get("SLURM_CLUSTER_NAME", ""), processor=cpu or platform.processor(),
        platform=platform.platform(),
        launcher_version=first_line(["srun" if args.launcher == "srun" else "mpirun", "--version"]),
        mpi=first_line(["mpirun", "--version"]) if shutil.which("mpirun") else "",
        d=D, sigma=SIGMA, seed=SEED)


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("binary")
    ap.add_argument("out", type=Path)
    ap.add_argument("--launcher", choices=["srun", "mpirun", "local"], default="srun")
    ap.add_argument("--nodes", type=int, default=int(os.environ.get("SLURM_JOB_NUM_NODES", 0)))
    ap.add_argument("--tasks-per-node", type=int, default=int(os.environ.get("SLURM_NTASKS_PER_NODE", 0)))
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.nodes < 1 or args.tasks_per_node < 1:
        raise SystemExit("give --nodes and --tasks-per-node, or run inside a Slurm allocation that sets them")
    args.binary = str(Path(args.binary).resolve())
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    T = args.tasks_per_node

    (args.out / "cluster_info.json").write_text(json.dumps(machine_info(args), indent=2) + "\n")
    print(f"wrote {args.out / 'cluster_info.json'}", flush=True)

    # Weak scaling: the same work per rank, on one rank, one full node, then more full nodes.
    weak = [timed(args, 1, 1, WEAK_SHOTS_PER_RANK)]
    for n in node_steps(args.nodes):
        weak.append(timed(args, n, n * T, WEAK_SHOTS_PER_RANK * n * T))
    t_rank, t_node = weak[0]["seconds"], weak[1]["seconds"]
    for r in weak:
        r["efficiency_vs_one_rank"] = t_rank / r["seconds"]
        r["efficiency_vs_one_node"] = t_node / r["seconds"]
        print(f"weak nodes={r['nodes']} ranks={r['ranks']}: {r['seconds']:.2f} s, "
              f"efficiency {r['efficiency_vs_one_node']:.2f} of one node, fail_x={r['fail_x']}", flush=True)
    # The largest weak-scaling run must give the counts of the same shots on a single node.
    if args.nodes > 1:
        _, fx, fz = run(args, 1, T, weak[-1]["shots"])
        if (fx, fz) != (weak[-1]["fail_x"], weak[-1]["fail_z"]):
            raise SystemExit(f"weak scaling on {args.nodes} nodes differs from one node: {(fx, fz)}")
        print(f"weak scaling on {args.nodes} nodes gives the counts of one node on {weak[-1]['shots']} shots", flush=True)
    write(args.out / "cluster_weak.csv", weak)

    # Strong scaling: fixed work, on 1, 2, 4, ... full nodes.
    shots = STRONG_SHOTS_PER_NODE_RANK * T
    strong = [timed(args, n, n * T, shots) for n in node_steps(args.nodes)]
    if len({(r["fail_x"], r["fail_z"]) for r in strong}) != 1:
        raise SystemExit(f"strong scaling: failure counts differ between node counts: {strong}")
    for r in strong:
        r["speedup"] = strong[0]["seconds"] / r["seconds"]
        r["efficiency"] = r["speedup"] / r["nodes"]
        print(f"strong nodes={r['nodes']} ranks={r['ranks']}: {r['seconds']:.2f} s, speedup {r['speedup']:.2f}, "
              f"fail_x={r['fail_x']}", flush=True)
    write(args.out / "cluster_strong.csv", strong)


if __name__ == "__main__":
    main()
