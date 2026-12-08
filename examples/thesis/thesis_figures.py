"""Figures for the thesis chapters that are not tied to one campaign.

    python examples/thesis/thesis_figures.py OUT_DIR [RESULTS_DIR]

Writes:
  architecture.pdf        Ch4  layers of the compiler-simulator and the path of a campaign (thesis_diagrams.py)
  surface_gkp_graph.pdf   Ch7  planar surface-GKP layout (d=5) and the X-sector matching graph
  llm4qec_loop.pdf        Ch9  the propose-verify loop (thesis_diagrams.py)
  phenom_threshold.pdf    Ch11 phenomenological threshold sweeps (needs RESULTS_DIR/thesis_tolerance)
  circuit_threshold.pdf   Ch6  circuit-level thresholds (RESULTS_DIR/thesis_circuit/circuit-threshold-*.csv)
  thread_scaling.pdf      Ch8  speedup vs threads (RESULTS_DIR/thesis_gkp_validation/cpp_thread_scaling.csv,
                               plus cpp_thread_scaling_inplace.csv: analog with in-place weights, median of reps)
  mpi_scaling.pdf         Ch8  MPI strong and weak scaling (RESULTS_DIR/thesis_mpi, from bench_mpi.py)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from lidmas.gkp_reference import PlanarSurfaceCode  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_diagrams import architecture, llm_loop  # noqa: E402,F401

plt.rcParams.update({"font.size": 9, "font.family": "serif"})
GREY = "#555555"


# ---------------------------------------------------------------------------


def _geometry(d: int):
    """Positions of data modes (edges), X stars (vertices), Z plaquettes (faces)."""
    n = d * d + (d - 1) * (d - 1)
    pos = np.zeros((n, 2))
    for y in range(d):
        for j in range(d):
            pos[y * d + j] = (j + 0.5, y)
    for y in range(d - 1):
        for x in range(d - 1):
            pos[d * d + y * (d - 1) + x] = (x + 1, y + 0.5)
    stars = [(x + 1, y) for y in range(d) for x in range(d - 1)]
    plaqs = [(j + 0.5, y + 0.5) for y in range(d - 1) for j in range(d)]
    return pos, stars, plaqs


def surface_graph(out: Path, d: int = 5, seed: int = 4) -> None:
    import pymatching

    code = PlanarSurfaceCode(d)
    pos, stars, plaqs = _geometry(d)
    hz = code.hz
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3))

    ax = axes[0]
    for (x, y) in stars:  # vertices
        ax.plot(x, y, "s", ms=6, color="#2b5c8a", zorder=3)
    for (x, y) in plaqs:
        ax.plot(x, y, "D", ms=5, color="#b07a1a", zorder=3)
    # lattice lines: horizontal edges incl. dangling ones, vertical edges
    for y in range(d):
        ax.plot([0, d], [y, y], color="#bbbbbb", lw=0.8, zorder=1)
    for x in range(1, d):
        ax.plot([x, x], [0, d - 1], color="#bbbbbb", lw=0.8, zorder=1)
    ax.plot(pos[:, 0], pos[:, 1], "o", ms=5, mfc="white", mec="black", zorder=4)
    zl = np.flatnonzero(code.z_logical)
    xl = np.flatnonzero(code.x_logical)
    ax.plot(pos[zl, 0], pos[zl, 1], "o", ms=8, mfc="none", mec="#a03030", mew=1.4, zorder=5)
    ax.plot(pos[xl, 0], pos[xl, 1], "o", ms=11, mfc="none", mec="#2a7a2a", mew=1.2, zorder=5)
    ax.set_title(f"planar surface-GKP code, d={d} ({code.n} modes)", fontsize=9)
    ax.plot([], [], "o", mfc="white", mec="black", label="data mode (GKP qubit)")
    ax.plot([], [], "s", color="#2b5c8a", label="X check (star)")
    ax.plot([], [], "D", color="#b07a1a", label="Z check (plaquette)")
    ax.plot([], [], "o", mfc="none", mec="#a03030", label=r"support of $\bar Z$")
    ax.plot([], [], "o", mfc="none", mec="#2a7a2a", label=r"support of $\bar X$")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)

    # X-sector graph: nodes = Z plaquettes, edges = data modes, boundary node
    ax = axes[1]
    m = pymatching.Matching.from_check_matrix(hz)
    while True:  # first seed with a small error whose correction differs from it by a stabilizer
        rng = np.random.default_rng(seed)
        err = (rng.random(code.n) < 0.08).astype(np.uint8)
        syn = hz @ err % 2
        corr = m.decode(syn)
        if 3 <= err.sum() <= 5 and syn.sum() >= 4 and (err ^ corr).any() \
                and not int((err ^ corr) @ code.z_logical % 2):
            break
        seed += 1
    left, right = ((d - 1) / 2, -0.75), ((d - 1) / 2, d - 1.25)  # bottom / top boundary nodes
    for q in range(code.n):
        checks = np.flatnonzero(hz[:, q])
        if len(checks) == 2:
            p0, p1 = plaqs[checks[0]], plaqs[checks[1]]
        else:
            p0 = plaqs[checks[0]]
            p1 = left if pos[q, 1] < (d - 1) / 2 else right
        col, lw, ls = "#bbbbbb", 0.8, "-"
        if corr[q]:
            col, lw, ls = "#2b5c8a", 2.2, "--"
        if err[q]:
            col, lw, ls = "#a03030", 2.2, "-"
        if err[q] and corr[q]:
            col, lw, ls = "#6b3f8f", 2.4, "-"
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=lw, ls=ls, zorder=1)
    for i, (x, y) in enumerate(plaqs):
        ax.plot(x, y, "o", ms=8 if syn[i] else 5, color="#e3a21a" if syn[i] else "#b07a1a",
                mec="black" if syn[i] else "#b07a1a", zorder=3)
    for b in (left, right):
        ax.plot(*b, "h", ms=11, color="#dddddd", mec=GREY, zorder=3)
    ax.text(left[0] + 0.75, left[1], "boundary", va="center", fontsize=6.5, color=GREY)
    ax.text(right[0] + 0.75, right[1], "boundary", va="center", fontsize=6.5, color=GREY)
    fail = int((err ^ corr) @ code.z_logical % 2)
    ax.set_title(f"X-sector matching graph: {int(err.sum())} flips, {int(syn.sum())} defects"
                 f"{' (logical failure)' if fail else ''}", fontsize=9)
    ax.plot([], [], "-", color="#a03030", lw=2, label="flipped mode")
    ax.plot([], [], "--", color="#2b5c8a", lw=2, label="MWPM correction")
    ax.plot([], [], "-", color="#6b3f8f", lw=2, label="both")
    ax.plot([], [], "o", color="#e3a21a", mec="black", label="defect")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    for a in axes:
        a.set_aspect("equal")
        a.axis("off")
        a.set_xlim(-0.6, d + 0.6)
        a.set_ylim(-1.1, d - 0.8)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.17, wspace=0.08)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------


def phenom_threshold(out: Path, root: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    pauli = list(csv.DictReader((root / "phenom_pauli_threshold.csv").open()))
    gkp = list(csv.DictReader((root / "phenom-threshold.csv").open()))
    for ax, rows, key, xl in ((axes[0], pauli, "p", r"flip probability $p$ (data = measurement)"),
                              (axes[1], gkp, "sigma", r"$\sigma$ ($\sigma_{\mathrm{data}}=\sigma_{\mathrm{meas}}$)")):
        ds = sorted({int(r["d"]) for r in rows})
        for i, d in enumerate(ds):
            rs = sorted((r for r in rows if int(r["d"]) == d), key=lambda r: float(r[key]))
            x = np.array([float(r[key]) for r in rs])
            k = np.array([int(r["fail_x"]) + int(r["fail_z"]) for r in rs])
            if "shots" in rs[0]:
                nshots = np.array([2 * int(r["shots"]) for r in rs])
                y = k / nshots
            else:
                y = np.array([float(r["ler_mean"]) for r in rs])
                nshots = np.where(y > 0, k / np.maximum(y, 1e-12), 1)
            err = 1.96 * np.sqrt(y * (1 - y) / nshots)
            ax.errorbar(x, y, yerr=err, fmt="o-", ms=3, lw=1, capsize=2, color=f"C{i}", label=f"d={d}")
        ax.set_xlabel(xl)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("logical error rate per sector")
    axes[0].set_yticks([0.02, 0.03, 0.05, 0.1, 0.15])
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[0].set_title("Pauli sweep", fontsize=9)
    axes[1].set_title("GKP sweep", fontsize=9)
    axes[1].axvline(0.41, ls="--", color=GREY, lw=0.8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def circuit_threshold(out: Path, folder: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, dec, ref in zip(axes, ("analog", "hard"), (0.194, None)):
        path = folder / f"circuit-threshold-{dec}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open()))
        for i, d in enumerate(sorted({int(r["d"]) for r in rows})):
            rs = sorted((r for r in rows if int(r["d"]) == d), key=lambda r: float(r["sigma_gkp"]))
            x = np.array([float(r["sigma_gkp"]) for r in rs])
            y = np.array([float(r["ler_mean"]) for r in rs])
            lo = np.array([float(r["ler_lo"]) for r in rs])
            hi = np.array([float(r["ler_hi"]) for r in rs])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", ms=3, lw=0.9, label=f"d={d}")
        if ref:
            ax.axvline(ref, ls="--", color=GREY, lw=0.8)
            ax.text(ref + 0.001, 2e-4, "Noh and\nChamberland", fontsize=6.5, color=GREY)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\sigma_{\mathrm{gkp}}$")
        ax.set_title(f"{dec} decoding", fontsize=9)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(r"$p_L$ per sector")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def thread_scaling(out: Path, path: Path, inplace: Path | None = None) -> None:
    rows = list(csv.DictReader(path.open()))

    def series(dec):
        rs = sorted((r for r in rows if r["decoder"] == dec), key=lambda r: int(r["threads"]))
        return np.array([int(r["threads"]) for r in rs]), np.array([float(r["seconds"]) for r in rs])

    t, hard = series("hard")
    _, analog = series("analog")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(t, t, ":", color=GREY, lw=1, label="ideal")
    ax.plot(t, hard[0] / hard, "o-", ms=4, label="hard decoding")
    ax.plot(t, analog[0] / analog, "s-", ms=4,
            label="analog, graph rebuilt per shot" if inplace else "analog decoding")
    if inplace is not None and inplace.exists():
        reps: dict[int, list[float]] = {}
        for r in csv.DictReader(inplace.open()):
            reps.setdefault(int(r["threads"]), []).append(float(r["seconds"]))
        ti = np.array(sorted(reps))
        med = np.array([np.median(reps[k]) for k in ti])
        ax.plot(ti, med[0] / med, "^-", ms=4, label="analog, in-place weights")
    ax.axvspan(20, 28, color="#dddddd", alpha=0.5, lw=0)
    ax.text(24, 2.0, "efficiency\ncores", ha="center", fontsize=7, color=GREY)
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup")
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 29)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def mpi_scaling(out: Path, folder: Path) -> None:
    strong = list(csv.DictReader((folder / "mpi_strong.csv").open()))
    weak = list(csv.DictReader((folder / "mpi_weak.csv").open()))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    p = np.array([int(r["ranks"]) for r in strong if r["decoder"] == "hard"])
    ax.plot(p, p, ":", color=GREY, lw=1, label="ideal")
    for dec, mk in (("hard", "o-"), ("analog", "s-")):
        rs = [r for r in strong if r["decoder"] == dec]
        ax.plot([int(r["ranks"]) for r in rs], [float(r["speedup"]) for r in rs], mk, ms=4,
                label=f"{dec} decoding")
    ax.axvspan(20, 28, color="#dddddd", alpha=0.5, lw=0)
    ax.text(24, 2.0, "efficiency\ncores", ha="center", fontsize=7, color=GREY)
    ax.set_xlabel("MPI ranks (one thread each)")
    ax.set_ylabel("speedup")
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 29)
    ax.set_title("(a) strong scaling", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    bx.plot([int(r["ranks"]) for r in weak], [float(r["efficiency"]) for r in weak], "o-", ms=4)
    bx.axhline(1.0, ls=":", color=GREY, lw=1)
    bx.axvspan(20, 28, color="#dddddd", alpha=0.5, lw=0)
    bx.set_xlabel("MPI ranks (one thread each)")
    bx.set_ylabel(r"weak-scaling efficiency $T_1/T_P$")
    bx.set_xlim(0, 29)
    bx.set_ylim(0, 1.1)
    bx.set_title(r"(b) weak scaling, $5\times10^4$ shots per rank", fontsize=9)
    bx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(out: Path, results: Path | None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    architecture(out / "architecture.pdf")
    surface_graph(out / "surface_gkp_graph.pdf")
    llm_loop(out / "llm4qec_loop.pdf")
    if results is not None:
        val = results / "thesis_gkp_validation"
        thread_scaling(out / "thread_scaling.pdf", val / "cpp_thread_scaling.csv",
                       val / "cpp_thread_scaling_inplace.csv")
        if (results / "thesis_mpi" / "mpi_strong.csv").exists():
            mpi_scaling(out / "mpi_scaling.pdf", results / "thesis_mpi")
        phenom_threshold(out / "phenom_threshold.pdf", results / "thesis_tolerance")
        circuit_threshold(out / "circuit_threshold.pdf", results / "thesis_circuit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None))
