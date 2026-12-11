"""Figure for the multi-node MPI measurements (results/thesis_mpi_cluster and thesis_mpi_cluster2).

Left: strong-scaling efficiency relative to one full node for the four workloads. Right: time of
the hybrid MPI/OpenMP layouts on the full allocation relative to ranks only, with the range of
the repeats.

  python examples/thesis/plot_mpi_cluster.py [OUT.pdf]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "results"
plt.rcParams.update({"font.size": 9, "font.family": "serif"})


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def main(out: Path) -> None:
    one, two = ROOT / "thesis_mpi_cluster", ROOT / "thesis_mpi_cluster2"
    circuit = rows(two / "cluster_circuit.csv")
    series = [
        ("Code capacity, hard", rows(one / "cluster_strong.csv"), "o", "C0"),
        ("Code capacity, analog", [r for r in rows(two / "cluster_analog.csv") if r["experiment"] == "strong"], "s", "C1"),
        ("Circuit level, hard", [r for r in circuit if r["point"] == "hard"], "^", "C2"),
        ("Circuit level, analog", [r for r in circuit if r["point"] == "analog"], "D", "C3"),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for label, data, marker, color in series:
        a.plot([int(r["nodes"]) for r in data], [float(r["efficiency"]) for r in data],
               marker=marker, ms=4, lw=1, color=color, label=label)
    a.axhline(1.0, color="#999999", lw=0.8, ls="--")
    a.set_xscale("log", base=2)
    a.set_xticks([1, 2, 4], ["1 (24)", "2 (48)", "4 (96)"])
    a.set_ylim(0.9, 1.01)
    a.set_xlabel("Nodes (ranks)")
    a.set_ylabel("Strong-scaling efficiency")
    a.legend(frameon=False, fontsize=7.5, loc="lower left")

    hybrid = rows(two / "cluster_hybrid.csv")
    base = float(hybrid[0]["seconds"])
    x = range(len(hybrid))
    mid = [100 * (float(r["seconds"]) / base - 1) for r in hybrid]
    lo = [100 * (float(r["seconds"]) - float(r["seconds_min"])) / base for r in hybrid]
    hi = [100 * (float(r["seconds_max"]) - float(r["seconds"])) / base for r in hybrid]
    b.errorbar(x, mid, yerr=[lo, hi], fmt="o", ms=4, lw=1, capsize=2, color="C0")
    b.axhline(0.0, color="#999999", lw=0.8, ls="--")
    b.set_xticks(list(x), [f"{r['ranks_per_node']}$\\times${r['threads']}" for r in hybrid])
    b.set_ylim(-2, 2)
    b.set_xlabel("Ranks $\\times$ threads per node")
    b.set_ylabel("Time relative to ranks only (%)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mpi_cluster.pdf"))
