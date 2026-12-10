"""MPI scaling of lidmas_gkp across the nodes of a cluster (code capacity, d = 13, sigma = 0.56).

Run inside a Slurm allocation (see examples/thesis/cluster/bench_mpi.sbatch):

    python examples/thesis/bench_mpi_cluster.py LIDMAS_GKP_MPI_BINARY OUT_DIR
        [--launcher srun|mpirun] [--nodes N] [--tasks-per-node T] [--repeats R] [--stages LIST]

The node count and the ranks per node come from the allocation (SLURM_JOB_NUM_NODES,
SLURM_NTASKS_PER_NODE) unless given. Every rank runs one thread on its own core. Writes

  cluster_weak.csv    hard decoding, 5e4 shots per sector and rank:
                      one rank, then one node filled, then 2, 4, ... nodes filled
  cluster_strong.csv  fixed work (4e5 hard shots per sector per rank of one node) on 1, 2, 4, ... nodes
  cluster_info.json   node list, processor, launcher and MPI versions, as reported by the machine

Those two are the default stages (--stages weak,strong). Further stages, each with its own file:

  analog   cluster_analog.csv   analog decoding: strong scaling (1e5 shots per sector per rank of one
                                node) and weak scaling (2.5e4 per sector and rank), as above
  hybrid   cluster_hybrid.csv   the strong-scaling hard-decision work on the full allocation, as
                                R ranks x t threads per node for every R * t = T
  circuit  cluster_circuit.csv  circuit-level noise, strong scaling: hard (sigma_gkp = 0.165, 5e4 shots
                                per rank of one node) and analog (sigma_gkp = 0.19, 2e4)

Times are the engine's own wall clock for the point (both sectors, including the final
MPI_Allreduce; excluding launcher start-up), median of the repeats. Three checks stop a stage:
the failure counts must agree between repeats, between all rows of a strong-scaling or hybrid
experiment, and between the largest weak-scaling run and the same number of shots on one node.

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
ANALOG_WEAK_SHOTS_PER_RANK = 25_000
ANALOG_STRONG_SHOTS_PER_NODE_RANK = 100_000
CIRCUIT = [  # (label, decoder, sigma_gkp, shots per rank of one node); the points of bench_circuit.py
    ("hard", "hard", 0.165, 50_000),
    ("analog", "analog", 0.19, 20_000),
]
CODE_CAPACITY = ["--noise=code_capacity", f"--sigma={SIGMA}"]
STAGES = ["weak", "strong", "analog", "hybrid", "circuit"]


def node_steps(n: int) -> list[int]:
    """1, 2, 4, ... and the full allocation."""
    steps, k = [], 1
    while k < n:
        steps.append(k)
        k *= 2
    return steps + [n]


def command(launcher: str, nodes: int, ranks: int, per_node: int, threads: int = 1) -> list[str]:
    if launcher == "srun":
        return ["srun", f"--nodes={nodes}", f"--ntasks={ranks}", f"--ntasks-per-node={per_node}",
                f"--cpus-per-task={threads}", "--cpu-bind=cores", "--exact"]
    if launcher == "mpirun":      # Open MPI inside the allocation
        mapping = f"ppr:{per_node}:node" + (f":PE={threads}" if threads > 1 else "")
        return ["mpirun", "-np", str(ranks), "--map-by", mapping, "--bind-to", "core"]
    if launcher == "local":       # one machine, for trying the script out
        return ["mpirun", "--oversubscribe", "-np", str(ranks)]
    raise SystemExit(f"unknown launcher {launcher}")


def run(args, nodes: int, ranks: int, shots: int, decoder: str = "hard", threads: int = 1,
        noise: list[str] = CODE_CAPACITY) -> tuple[float, int, int]:
    per_node = -(-ranks // nodes)
    shots = max(1, round(shots * args.scale))
    # the output must be on a file system every node can see
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "m.csv"
        cmd = command(args.launcher, nodes, ranks, per_node, threads) + [
            args.binary, *noise, f"--d={D}", f"--shots={shots}",
            f"--decoder={decoder}", f"--seed={SEED}", f"--threads={threads}", f"--out={out}"]
        # The batch script asks for one CPU per task; a step with more threads per rank must not
        # inherit that, or srun stops on the contradiction.
        env = {k: v for k, v in os.environ.items() if k not in ("SLURM_CPUS_PER_TASK", "SLURM_TRES_PER_TASK")}
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**env, "OMP_NUM_THREADS": str(threads)})
        if done.returncode != 0 or not out.exists():
            raise SystemExit(f"run failed ({done.returncode}): {' '.join(cmd)}\n{done.stdout[-2000:]}")
        row = next(csv.DictReader(out.open()))
        return float(row["seconds"]), int(row["fail_x"]), int(row["fail_z"])


def timed(args, nodes: int, ranks: int, shots: int, **how) -> dict:
    runs = [run(args, nodes, ranks, shots, **how) for _ in range(args.repeats)]
    if len({(fx, fz) for _, fx, fz in runs}) != 1:
        raise SystemExit(f"repeat counts differ at nodes={nodes} ranks={ranks} {how}: {runs}")
    secs = [s for s, _, _ in runs]
    return dict(nodes=nodes, ranks=ranks, shots=max(1, round(shots * args.scale)),
                seconds=statistics.median(secs), seconds_min=min(secs),
                seconds_max=max(secs), fail_x=runs[0][1], fail_z=runs[0][2])


def strong_rows(args, shots: int, what: str, **how) -> list[dict]:
    """Fixed work on 1, 2, 4, ... full nodes; the counts must not depend on the number of nodes."""
    rows = [timed(args, n, n * args.tasks_per_node, shots, **how) for n in node_steps(args.nodes)]
    if len({(r["fail_x"], r["fail_z"]) for r in rows}) != 1:
        raise SystemExit(f"{what}: failure counts differ between node counts: {rows}")
    for r in rows:
        r["speedup"] = rows[0]["seconds"] / r["seconds"]
        r["efficiency"] = r["speedup"] / r["nodes"]
        print(f"{what} nodes={r['nodes']} ranks={r['ranks']}: {r['seconds']:.2f} s, speedup {r['speedup']:.2f}, "
              f"fail_x={r['fail_x']}", flush=True)
    return rows


def weak_rows(args, per_rank: int, what: str, **how) -> list[dict]:
    """The same work per rank on one rank, one full node, then more full nodes."""
    T = args.tasks_per_node
    rows = [timed(args, 1, 1, per_rank, **how)]
    for n in node_steps(args.nodes):
        rows.append(timed(args, n, n * T, per_rank * n * T, **how))
    t_rank, t_node = rows[0]["seconds"], rows[1]["seconds"]
    for r in rows:
        r["efficiency_vs_one_rank"] = t_rank / r["seconds"]
        r["efficiency_vs_one_node"] = t_node / r["seconds"]
        print(f"{what} nodes={r['nodes']} ranks={r['ranks']}: {r['seconds']:.2f} s, "
              f"efficiency {r['efficiency_vs_one_node']:.2f} of one node, fail_x={r['fail_x']}", flush=True)
    # The largest weak-scaling run must give the counts of the same shots on a single node.
    if args.nodes > 1:
        _, fx, fz = run(args, 1, T, per_rank * args.nodes * T, **how)
        if (fx, fz) != (rows[-1]["fail_x"], rows[-1]["fail_z"]):
            raise SystemExit(f"{what} on {args.nodes} nodes differs from one node: {(fx, fz)}")
        print(f"{what} on {args.nodes} nodes gives the counts of one node on {rows[-1]['shots']} shots", flush=True)
    return rows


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


def write_union(path: Path, rows: list[dict]) -> None:
    """Like write, for rows whose columns differ: every column, empty where a row has none."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    write(path, [{k: r.get(k, "") for k in fields} for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("binary")
    ap.add_argument("out", type=Path)
    ap.add_argument("--launcher", choices=["srun", "mpirun", "local"], default="srun")
    ap.add_argument("--nodes", type=int, default=int(os.environ.get("SLURM_JOB_NUM_NODES", 0)))
    ap.add_argument("--tasks-per-node", type=int, default=int(os.environ.get("SLURM_NTASKS_PER_NODE", 0)))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--stages", default="weak,strong", help=f"comma-separated, from {','.join(STAGES)}")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all shot counts (for trying the script out)")
    args = ap.parse_args()
    stages = args.stages.split(",")
    if not stages or any(s not in STAGES for s in stages):
        raise SystemExit(f"--stages takes a comma-separated list from {STAGES}")
    if args.nodes < 1 or args.tasks_per_node < 1:
        raise SystemExit("give --nodes and --tasks-per-node, or run inside a Slurm allocation that sets them")
    args.binary = str(Path(args.binary).resolve())
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    T = args.tasks_per_node

    (args.out / "cluster_info.json").write_text(json.dumps(machine_info(args), indent=2) + "\n")
    print(f"wrote {args.out / 'cluster_info.json'}", flush=True)

    def weak() -> None:
        write(args.out / "cluster_weak.csv", weak_rows(args, WEAK_SHOTS_PER_RANK, "weak scaling"))

    def strong() -> None:
        write(args.out / "cluster_strong.csv", strong_rows(args, STRONG_SHOTS_PER_NODE_RANK * T, "strong"))

    def analog() -> None:
        rows = [dict(experiment="strong", **r) for r in
                strong_rows(args, ANALOG_STRONG_SHOTS_PER_NODE_RANK * T, "analog strong", decoder="analog")]
        rows += [dict(experiment="weak", **r) for r in
                 weak_rows(args, ANALOG_WEAK_SHOTS_PER_RANK, "analog weak scaling", decoder="analog")]
        write_union(args.out / "cluster_analog.csv", rows)

    def hybrid() -> None:
        # The strong-scaling work on the full allocation, as R ranks x t threads per node, R * t = T.
        shots, rows = STRONG_SHOTS_PER_NODE_RANK * T, []
        for threads in [t for t in range(1, T + 1) if T % t == 0]:
            per_node = T // threads
            r = timed(args, args.nodes, args.nodes * per_node, shots, threads=threads)
            r = dict(nodes=r["nodes"], ranks_per_node=per_node, threads=threads,
                     **{k: v for k, v in r.items() if k != "nodes"})
            rows.append(r)
            print(f"hybrid {per_node} ranks x {threads} threads per node: {r['seconds']:.2f} s, "
                  f"fail_x={r['fail_x']}", flush=True)
        if len({(r["fail_x"], r["fail_z"]) for r in rows}) != 1:
            raise SystemExit(f"hybrid: failure counts differ between layouts: {rows}")
        for r in rows:
            r["relative_to_ranks_only"] = rows[0]["seconds"] / r["seconds"]
        write(args.out / "cluster_hybrid.csv", rows)

    def circuit() -> None:
        rows = []
        for label, decoder, sigma_gkp, per_node_rank in CIRCUIT:
            noise = ["--noise=circuit_level", f"--sigma-gkp={sigma_gkp!r}", "--sigma=0.0"]
            rows += [dict(point=label, decoder=decoder, sigma_gkp=sigma_gkp, **r) for r in
                     strong_rows(args, per_node_rank * T, f"circuit {label}", decoder=decoder, noise=noise)]
        write(args.out / "cluster_circuit.csv", rows)

    # A stage that fails does not stop the later ones; the script still exits with an error.
    failed = []
    for name in stages:
        try:
            {"weak": weak, "strong": strong, "analog": analog, "hybrid": hybrid, "circuit": circuit}[name]()
        except SystemExit as e:
            failed.append(name)
            print(f"stage {name} FAILED: {e}", flush=True)
    if failed:
        raise SystemExit(f"failed stages: {', '.join(failed)}")


if __name__ == "__main__":
    main()
