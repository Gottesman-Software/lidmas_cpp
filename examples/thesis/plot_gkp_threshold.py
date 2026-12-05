"""Plot surface-GKP code-capacity threshold curves from gkp_reference CSVs.

Usage:
  python examples/thesis/plot_gkp_threshold.py OUT.pdf hard.csv [analog.csv]
"""
import csv
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIGMA_TH_HARD = 0.5435  # analytical: p_L(sigma) = 0.103 (MWPM code capacity)


def load(path):
    rows = list(csv.DictReader(open(path)))
    by_d = {}
    for r in rows:
        by_d.setdefault(int(r["d"]), []).append(r)
    return by_d


def panel(ax, by_d, title):
    for d in sorted(by_d):
        rs = sorted(by_d[d], key=lambda r: float(r["sigma"]))
        s = [float(r["sigma"]) for r in rs]
        p = [float(r["ler_mean"]) for r in rs]
        n = [2 * int(r["shots"]) for r in rs]
        err = [1.96 * math.sqrt(max(pi * (1 - pi), 1e-12) / ni) for pi, ni in zip(p, n)]
        ax.errorbar(s, p, yerr=err, marker="o", ms=3, lw=1, capsize=2, label=f"d = {d}")
    ax.axvline(SIGMA_TH_HARD, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel(r"shift noise $\sigma$")
    ax.set_title(title, fontsize=10)
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")


def main():
    out, hard = sys.argv[1], sys.argv[2]
    analog = sys.argv[3] if len(sys.argv) > 3 else None
    ncol = 2 if analog else 1
    fig, axes = plt.subplots(1, ncol, figsize=(4.2 * ncol, 3.2), sharey=True)
    axes = [axes] if ncol == 1 else list(axes)
    panel(axes[0], load(hard), "hard-decision GKP + MWPM")
    axes[0].set_ylabel("logical error rate per sector")
    if analog:
        panel(axes[1], load(analog), "analog GKP + weighted MWPM")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main()
