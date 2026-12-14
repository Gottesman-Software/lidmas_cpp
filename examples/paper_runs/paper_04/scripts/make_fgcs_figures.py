#!/usr/bin/env python3
"""Draw the two decoder figures of the paper_04 FGCS manuscript.

  fig_p4_surface_logical_error.pdf  logical error rate against data error rate,
                                    one panel per decoder, d = 3, 5, 7
  fig_p4_gkp_digitization.pdf       (a) GKP nearest rounding with MWPM against
                                    displacement width, (b) the four
                                    digitization rules at d = 5

Inputs are the sweep table written by sweep_logical_error.py and the main-matrix
table written by main_matrix.py. Needs matplotlib.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D_COLOR = {3: "#a6c8dd", 5: "#5a8fc4", 7: "#16295e"}
DEC_COLOR = {"MWPM": "#3a68ae", "UF": "#4c9b78", "BP": "#cc7f3a"}
DEC_LABEL = {"MWPM": "MWPM", "UF": "union-find", "BP": "BP"}
GREY = "#999999"
LINTHRESH = 2e-4          # below this the symlog axis is linear, so 0 can be shown
RULES = ["nearest rounding", "biased rounding", "noisy readout", "window threshold"]


def read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def rate_axis(ax, axis: str, top: float) -> None:
    ticks = [0, 1e-3, 1e-2, 1e-1]
    labels = ["0", "0.001", "0.01", "0.1"]
    if axis == "y":
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.35)
        ax.set_ylim(-0.45 * LINTHRESH, top)
        ax.set_yticks(ticks, labels)
    else:
        ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.35)
        ax.set_xlim(-0.45 * LINTHRESH, top)
        ax.set_xticks(ticks, labels)


def curve(ax, xs, rows, color) -> None:
    """Line through the non-zero points, Wilson bars, open marker for zero failures."""
    pts = [(x, float(r["logical_error_rate"]), float(r["ci95_low"]), float(r["ci95_high"]))
           for x, r in zip(xs, rows)]
    nz = [p for p in pts if p[1] > 0]
    ax.plot([p[0] for p in nz], [p[1] for p in nz], "-", color=color, lw=1.6, zorder=3)
    for x, y, lo, hi in nz:
        ax.plot([x, x], [lo, hi], "-", color=color, lw=1.0, zorder=2)
    ax.plot([p[0] for p in nz], [p[1] for p in nz], "o", color=color, ms=5, zorder=4)
    zero = [p[0] for p in pts if p[1] == 0]
    ax.plot(zero, [0] * len(zero), "o", mfc="white", mec=color, mew=1.4, ms=5, zorder=4, clip_on=False)


def panel_letter(ax, letter: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11)
    ax.text(-0.18, 1.03, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")


def surface_figure(sweep: list[dict], out: Path) -> None:
    rows = [r for r in sweep if r["family"] == "surface"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.9, bottom=0.175, wspace=0.07)
    for ax, (dec, title, letter) in zip(axes, [("mwpm", "MWPM", "a"), ("uf", "Union-find", "b"),
                                               ("bp", "Belief propagation", "c")]):
        for d in (3, 5, 7):
            sel = sorted((r for r in rows if r["decoder"] == dec and int(r["distance"]) == d),
                         key=lambda r: float(r["error_rate"]))
            curve(ax, [100 * float(r["error_rate"]) for r in sel], sel, D_COLOR[d])
        ref = sorted((r for r in rows if r["decoder"] == dec and int(r["distance"]) == 5),
                     key=lambda r: float(r["error_rate"]))
        ax.plot([100 * float(r["error_rate"]) for r in ref], [float(r["no_correction_rate"]) for r in ref],
                "--", color=GREY, lw=1.1, zorder=1)
        ax.set_xscale("log")
        xt = [0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0]
        ax.set_xticks(xt, ["0.4", "", "0.8", "", "1.2", "", "2.0"])
        ax.set_xticks([], minor=True)
        ax.set_xlim(0.36, 2.25)
        rate_axis(ax, "y", 0.6)
        ax.tick_params(labelsize=9)
        style(ax)
        panel_letter(ax, letter, title)
    axes[0].set_ylabel("logical error rate", fontsize=11)
    fig.supxlabel("data error rate per round (%)", fontsize=11, y=0.01)
    handles = [Line2D([], [], color=D_COLOR[d], lw=1.6, label=f"d = {d}") for d in (3, 5, 7)]
    handles.append(Line2D([], [], color=GREY, lw=1.1, ls="--", label="no correction (d = 5)"))
    axes[2].legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right", borderaxespad=0.2,
                         handlelength=1.6)
    fig.savefig(out, dpi=250)
    plt.close(fig)


def gkp_figure(sweep: list[dict], main: list[dict], out: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.105, right=0.985, top=0.9, bottom=0.16, wspace=0.52)

    rows = [r for r in sweep if r["family"] == "gkp" and r["decoder"] == "mwpm"]

    def shift(r):                      # displacement width used by the generator
        return float(r["sigma"]) * (0.75 + 1.1 * float(r["error_rate"]))

    for d in (3, 5, 7):
        sel = sorted((r for r in rows if int(r["distance"]) == d), key=shift)
        curve(ax, [shift(r) for r in sel], sel, D_COLOR[d])
    ref = sorted((r for r in rows if int(r["distance"]) == 5), key=shift)
    ax.plot([shift(r) for r in ref], [float(r["no_correction_rate"]) for r in ref], "--", color=GREY, lw=1.1)
    ax.text(shift(ref[0]) - 0.002, 0.45, "no correction (d = 5)", color="#888888", fontsize=8.5)
    rate_axis(ax, "y", 0.9)
    ax.set_xlabel("displacement width per round", fontsize=11)
    ax.set_ylabel("logical error rate", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.legend(handles=[Line2D([], [], color=D_COLOR[d], lw=1.6, marker="o", ms=5, label=f"d = {d}")
                       for d in (3, 5, 7)], frameon=False, fontsize=9.5, loc="lower right")
    style(ax)
    panel_letter(ax, "a", "Nearest rounding, MWPM")

    gkp = [r for r in main if r["stream"].startswith("GKP")]
    for i, rule in enumerate(RULES):
        for j, dec in enumerate(("MWPM", "UF", "BP")):
            r = next(x for x in gkp if x["stream"] == f"GKP, {rule}" and x["decoder"] == dec)
            y = -i + 0.22 * (1 - j)
            rate, lo, hi = float(r["ler"]), float(r["lo"]), float(r["hi"])
            if rate > 0:
                bx.plot([lo, hi], [y, y], "-", color=DEC_COLOR[dec], lw=1.1)
                bx.plot([rate], [y], "o", color=DEC_COLOR[dec], ms=5.5)
            else:
                bx.plot([0], [y], "o", mfc="white", mec=DEC_COLOR[dec], mew=1.4, ms=5.5)
    nocorr = float(gkp[0]["no_correction"])
    bx.axvline(nocorr, color=GREY, ls="--", lw=1.1)
    bx.text(nocorr * 0.9, 0.38, "no correction", color="#888888", fontsize=8.5, ha="right")
    bx.set_yticks([-i for i in range(len(RULES))], RULES)
    bx.set_ylim(-len(RULES) + 0.5, 0.6)
    rate_axis(bx, "x", 0.8)
    bx.set_xlabel("logical error rate (d = 5)", fontsize=11)
    bx.tick_params(labelsize=9)
    bx.legend(handles=[Line2D([], [], color=DEC_COLOR[d], marker="o", ms=5.5, ls="", label=DEC_LABEL[d])
                       for d in ("MWPM", "UF", "BP")], frameon=False, fontsize=9.5,
              loc="center left", bbox_to_anchor=(0.06, 0.6))
    style(bx)
    bx.set_title("Digitization rule sets the outcome", loc="left", fontsize=11)
    bx.text(-0.42, 1.03, "b", transform=bx.transAxes, fontsize=13, fontweight="bold", va="bottom")

    fig.savefig(out, dpi=250)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-csv", required=True, type=Path)
    ap.add_argument("--main-csv", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--format", default="pdf")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sweep, main_rows = read_csv(args.sweep_csv), read_csv(args.main_csv)
    surface_figure(sweep, args.out_dir / f"fig_p4_surface_logical_error.{args.format}")
    gkp_figure(sweep, main_rows, args.out_dir / f"fig_p4_gkp_digitization.{args.format}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
