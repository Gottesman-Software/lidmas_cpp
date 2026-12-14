#!/usr/bin/env python3
"""Draw the study-architecture figure of paper_04 (fig_p4_architecture.pdf).

Four stages from left to right: syndrome generation, the decoder-IO contract,
replay through the LiDMaS+ decoders, and scoring. The hidden-truth sidecar goes
from generation straight to scoring and bypasses the decoders. Needs matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1f2430"
MUTED = "#5c6370"
LINE = "#7a808c"
BLUE, BLUE_BG = "#3a68ae", "#eaf1f9"
ORANGE, ORANGE_BG = "#cc7f3a", "#fbf1e6"
GREEN, GREEN_BG = "#4c9b78", "#edf6f1"
GREY_BG = "#f3f4f6"


def box(ax, x, y, w, h, edge, face, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=face, ec=edge, lw=lw, zorder=2))


def chip(ax, x, y, w, text, edge, h=4.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="white", ec=edge, lw=0.9, zorder=3))
    ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", fontsize=8.6, color=INK, zorder=4)


def arrow(ax, p, q, color=LINE, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=lw, color=color,
                                 zorder=5, shrinkA=0, shrinkB=0))


def stage(ax, x, w, number, title):
    ax.text(x, 59.6, f"{number}", fontsize=10, fontweight="bold", color=MUTED, va="center")
    ax.text(x + 2.6, 59.6, title, fontsize=10, fontweight="bold", color=INK, va="center")
    ax.plot([x, x + w], [57.2, 57.2], color=LINE, lw=0.6)


def source(ax, y, edge, face, title, shared, chips, note):
    """One generator group: title, the shared noise, a 2 x 2 grid of streams, a note."""
    box(ax, 1, y, 31, 22, edge, face)
    ax.text(2.6, y + 19.3, title, fontsize=9.4, fontweight="bold", color=INK, va="center")
    ax.text(2.6, y + 15.6, shared, fontsize=8.4, color=MUTED, va="center")
    for i, name in enumerate(chips):
        chip(ax, 2.6 + (i % 2) * 14.2, y + 9.6 - (i // 2) * 4.7, 13.6, name, edge)
    ax.text(2.6, y + 2.3, note, fontsize=8.4, color=MUTED, va="center")


def draw(out: Path) -> None:
    # Fonts are sized for a printed width of about 12 cm (the figure is scaled to the text width).
    fig, ax = plt.subplots(figsize=(7.2, 4.46))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    stage(ax, 1, 31, 1, "Generation")
    source(ax, 33, BLUE, BLUE_BG, "Surface code, $d = 5$", "shared Pauli noise per shot",
           ["LiDMaS+ ref.", "Qiskit", "Cirq", "PennyLane"], "checked for bit identity")
    source(ax, 9, ORANGE, ORANGE_BG, "Digitized GKP", "shared displacements per shot",
           ["nearest", "biased", "noisy", "window"], "four digitization rules")

    stage(ax, 37, 27, 2, "Decoder-IO contract")
    box(ax, 37, 9, 27, 46, LINE, GREY_BG)
    ax.text(38.6, 52.3, "NDJSON,", fontsize=9, color=INK, va="center")
    ax.text(38.6, 48.8, "one line per shot", fontsize=9, color=INK, va="center")
    ax.text(38.6, 44.2, "detection events", fontsize=8.4, color=MUTED, va="center")
    ax.text(38.6, 40.9, "and noise metadata", fontsize=8.4, color=MUTED, va="center")
    ax.plot([38.6, 62.4], [36.8, 36.8], color=LINE, lw=0.5)
    ax.text(38.6, 32.8, "Gates", fontsize=9, fontweight="bold", color=INK, va="center")
    for i, gate in enumerate(["one response per line", "every line parses", "decoder name matches"]):
        y = 27.2 - 5.6 * i
        ax.plot([38.8, 39.5, 40.7], [y, y - 0.9, y + 1.2], color=GREEN, lw=1.6, zorder=5,
                solid_capstyle="round", solid_joinstyle="round")
        ax.text(42.0, y, gate, fontsize=8.4, color=INK, va="center")

    stage(ax, 68.5, 14.5, 3, "Replay")
    box(ax, 68.5, 9, 14.5, 46, LINE, GREY_BG)
    ax.text(75.75, 52.0, "LiDMaS+", fontsize=9, color=INK, va="center", ha="center")
    for i, name in enumerate(["MWPM", "UF", "BP"]):
        chip(ax, 70.5, 44.4 - 5.6 * i, 10.5, name, LINE)
    for i, line in enumerate(["events folded", "into one", "final syndrome"]):
        ax.text(75.75, 24.4 - 3.5 * i, line, fontsize=7.8, color=MUTED, va="center", ha="center")

    stage(ax, 87.5, 12, 4, "Scoring")
    box(ax, 87.5, 9, 12, 46, GREEN, GREEN_BG)
    for i, (a, b) in enumerate([("logical", "error rate"), ("syndrome", "consistency"), ("paired", "bootstrap")]):
        y = 49.6 - 13.2 * i
        ax.text(88.8, y, a, fontsize=8.4, color=INK, va="center")
        ax.text(88.8, y - 3.5, b, fontsize=8.4, color=INK, va="center")

    arrow(ax, (32.3, 44), (36.6, 39.5))
    arrow(ax, (32.3, 20), (36.6, 24.5))
    arrow(ax, (64.3, 41), (68.1, 41))
    arrow(ax, (83.3, 41), (87.1, 41))

    # the hidden truth bypasses the decoders
    dash = dict(color=GREEN, lw=1.4, ls=(0, (3, 2)), zorder=5)
    ax.plot([16.5, 16.5], [8.7, 3.4], **dash)
    ax.plot([16.5, 93.5], [3.4, 3.4], **dash)
    arrow(ax, (93.5, 3.4), (93.5, 8.6), color=GREEN)
    ax.text(55, 5.6, "hidden truth per shot, never shown to the decoders", fontsize=8.4, color=GREEN,
            ha="center", va="center", fontweight="bold")

    fig.savefig(out, dpi=250)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
