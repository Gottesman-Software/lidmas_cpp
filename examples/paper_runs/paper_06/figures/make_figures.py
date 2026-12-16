"""Figures for the paper_06 manuscript, from the engine CSVs in ../results/engine.

Rates are per sector: (fail_x + fail_z) / (2 shots); bars are 95% Wilson intervals.
Run:  python make_figures.py   (writes fig_*.pdf next to this file)
"""
import csv, glob, math, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "..", "results", "engine")

# Okabe-Ito hues (CVD-safe); identity also carried by marker shape.
COL = {"square": "#0072B2", "hex": "#E69F00", "d4": "#009E73", "tess": "#555555"}
MRK = {"square": "o", "hex": "^", "d4": "s"}
NAME = {"square": "square", "hex": "hexagonal", "d4": r"$D_4$"}

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2,
                     "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def load(pattern, dsel=None, extra=None):
    """Pool counts over files: returns {(d, extra_value): {sigma: [fails, trials]}}."""
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for f in sorted(glob.glob(os.path.join(E, pattern))):
        for r in csv.DictReader(open(f)):
            d = int(r["d"])
            if dsel and d not in dsel:
                continue
            k = (d, float(r[extra])) if extra else d
            c = acc[k][round(float(r["sigma"]), 4)]
            c[0] += int(r["fail_x"]) + int(r["fail_z"])
            c[1] += 2 * int(r["shots"])
    return acc


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(mid - half, 0), mid + half


def plot_curve(ax, curve, code, label, ls="-", shade=1.0):
    xs, ys, lo, hi = [], [], [], []
    for s in sorted(curve):
        k, n = curve[s]
        if k == 0:
            continue
        p, a, b = wilson(k, n)
        xs.append(s); ys.append(p); lo.append(p - a); hi.append(b - p)
    col = COL[code]
    ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=MRK[code], ls=ls, label=label,
                alpha=shade, capsize=0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.5)


def fig_code_capacity():
    sq13 = load("pair_sq_analog.csv", {13})[13]
    d4_9 = load("budget_d4_corrsym.csv", {9})[9]
    for s, v in load("pair_d4_corrsym_d9.csv", {9})[9].items():
        d4_9[s][0] += v[0]; d4_9[s][1] += v[1]
    hx13 = load("budget_hex_corrsym.csv", {13})[13]
    for s, v in load("pair_hex_corrsym_d13.csv", {13})[13].items():
        hx13[s][0] += v[0]; hx13[s][1] += v[1]
    sq21 = load("direct_sq_analog_d21.csv")[21]
    d4_15 = load("direct_d4_corrsym_d15_s0*.csv")[15]
    hx21 = load("direct_hex_corrsym_d21_s0*.csv")[21]

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, sets, title in [
        (axs[0], [(sq13, "square", "square, $d=13$ (313)"), (hx13, "hex", "hexagonal, $d=13$ (313)"),
                  (d4_9, "d4", r"$D_4$, $d=9$ (290)")], "(a) about 300 data modes"),
        (axs[1], [(sq21, "square", "square, $d=21$ (841)"), (hx21, "hex", "hexagonal, $d=21$ (841)"),
                  (d4_15, "d4", r"$D_4$, $d=15$ (842)")], "(b) about 840 data modes")]:
        for curve, code, lab in sets:
            plot_curve(ax, {s: v for s, v in curve.items() if s <= 0.53}, code, lab)
        ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_title(title, fontsize=8, loc="left")
        ax.grid(True, which="major", color="0.9", lw=0.5)
        ax.legend(frameon=False, loc="lower right")
    axs[0].set_ylabel("logical error rate per sector")
    axs[1].set_xticks([0.49, 0.50, 0.51]); axs[1].set_xticklabels(["0.49", "0.50", "0.51"])
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_code_capacity.pdf"))


def fig_phenomenological():
    sq = load("ph_sq_analog_d*.csv")
    d4 = load("ph_d4_corrsym_d*.csv")
    for f in ("ph2_d4_threshold*.csv", "ph2_d4_d*_low.csv"):
        for d, cur in load(f).items():
            for s, v in cur.items():
                d4[d][s][0] += v[0]; d4[d][s][1] += v[1]
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    styles = ["-", "--", ":", "-."]
    for i, d in enumerate(sorted(sq)):
        plot_curve(ax, sq[d], "square", f"square, $d={d}$", ls=styles[i], shade=0.55 + 0.15 * i)
    for i, d in enumerate(sorted(d4)):
        plot_curve(ax, d4[d], "d4", rf"$D_4$, $d={d}$", ls=styles[i], shade=0.55 + 0.15 * i)
    ax.axvline(0.45, color=COL["square"], lw=0.6, ls=(0, (2, 2)))
    ax.axvline(0.48, color=COL["d4"], lw=0.6, ls=(0, (2, 2)))
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("logical error rate per sector")
    ax.grid(True, which="major", color="0.9", lw=0.5)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.2))
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_phenomenological.pdf"))


def sigma_at(curve, target):
    s = sorted(curve)
    for a, b in zip(s, s[1:]):
        pa, pb = curve[a][0] / curve[a][1], curve[b][0] / curve[b][1]
        if pa > 0 and pa <= target < pb:
            t = (math.log(target) - math.log(pa)) / (math.log(pb) - math.log(pa))
            return a + t * (b - a)
    return None


def fig_ancilla():
    sq = load("anc_sq_r1.csv")
    hx = load("anc_hex_r1.csv")
    d4 = load("anc_d4_r*.csv", extra="anc_ratio")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    for i, d in enumerate(sorted(sq)):
        plot_curve(ax, sq[d], "square", f"square, $d={d}$", ls=["-", "--"][i])
    plot_curve(ax, hx[7], "hex", "hexagonal, $d=7$")
    for i, d in enumerate((5, 7)):
        plot_curve(ax, d4[(d, 1.0)], "d4", rf"$D_4$, $d={d}$", ls=["-", "--"][i])
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("logical error rate per sector")
    ax.set_title(r"(a) ancilla noise $\sigma_a=\sigma$", fontsize=8, loc="left")
    ax.grid(True, which="major", color="0.9", lw=0.5); ax.legend(frameon=False, loc="lower right")

    ax = axs[1]
    for (dsq, dd4, ls, lab) in [(7, 5, "-", "square 7 vs $D_4$ 5 (85/82 data modes)"),
                                (9, 7, "--", "square 9 vs $D_4$ 7 (289/254 all modes)")]:
        for target, mk in [(1e-3, "o"), (1e-4, "s")]:
            ref = sigma_at(sq[dsq], target)
            Ls, sv = [], []
            for L in sorted({k[1] for k in d4}):
                x = sigma_at(d4[(dd4, L)], target)
                if x is not None:
                    Ls.append(L); sv.append(20 * math.log10(x / ref))
            ax.plot(Ls, sv, color=COL["d4"], ls=ls, marker=mk, alpha=1.0 if target == 1e-4 else 0.6,
                    label=f"{lab}, $p_L=10^{{{int(math.log10(target))}}}$")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xlabel(r"$D_4$ ancilla noise ratio $L=\sigma_a/\sigma$")
    ax.set_ylabel(r"$D_4$ squeezing saving (dB)")
    ax.set_title("(b) break-even ancilla quality", fontsize=8, loc="left")
    ax.grid(True, which="major", color="0.9", lw=0.5); ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ancilla.pdf"))


def fig_bare_rates():
    """Sector flip probability of the bare inner codes (one qubit, ideal correction)."""
    R = os.path.join(HERE, "..", "results")
    sq, d4, hx, ts = {}, {}, {}, {}
    for r in csv.DictReader(open(os.path.join(R, "d4_rates.csv"))):
        s = float(r["sigma"]); sq[s] = float(r["p_square"]); d4[s] = float(r["p_sector_sym"])
    for r in csv.DictReader(open(os.path.join(R, "inner_rates.csv"))):
        s = float(r["sigma"]); hx[s] = float(r["p_hex"]); ts[s] = float(r["p_tess"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axs[0]
    for curve, code, lab, mk in [(sq, "square", "square (1 mode)", "o"), (hx, "hex", "hexagonal (1 mode)", "^"),
                                 (ts, "tess", "tesseract (2 modes)", "D"), (d4, "d4", r"$D_4$ (2 modes)", "s")]:
        xs = sorted(s for s in curve if curve[s] > 0)
        ax.plot(xs, [curve[s] for s in xs], color=COL[code], marker=mk, markevery=4,
                ls="--" if lab.startswith("tess") else "-", label=lab, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("sector flip probability")
    ax.set_title("(a) bare inner codes", fontsize=8, loc="left")
    ax.grid(True, which="major", color="0.9", lw=0.5); ax.legend(frameon=False, loc="lower right")
    ax = axs[1]
    xs = sorted(s for s in d4 if d4[s] > 0 and s in sq)
    ax.plot(xs, [sq[s] / d4[s] for s in xs], color=COL["d4"], marker="s", markevery=4, label=r"square / $D_4$",
            markeredgecolor="white", markeredgewidth=0.5)
    xs2 = sorted(s for s in hx if s in sq and hx[s] > 0)
    ax.plot(xs2, [sq[s] / hx[s] for s in xs2], color=COL["hex"], marker="^", markevery=4, label="square / hexagonal",
            markeredgecolor="white", markeredgewidth=0.5)
    ax.axhline(1, color="0.4", lw=0.6)
    for x, txt in [(0.45, "noisy meas."), (0.59, "code cap.")]:
        ax.axvline(x, color="0.6", lw=0.6, ls=(0, (2, 2)))
        ax.text(x + 0.004, 30, txt, fontsize=6, color="0.35", rotation=90, va="center")
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("ratio of flip probabilities")
    ax.set_title("(b) advantage per qubit", fontsize=8, loc="left")
    ax.grid(True, which="major", color="0.9", lw=0.5); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_bare_rates.pdf"))


def fig_decoders():
    """Decoder ladder for D4 d=9 (290 modes) against the analog square code d=13 (313 modes)."""
    sq13 = load("pair_sq_analog.csv", {13})[13]
    hard = load("budget_d4_hard.csv", {9})[9]
    ana = load("budget_d4_analog.csv", {9})[9]
    xf = load("budget_d4_correlated.csv", {9})[9]
    sym = load("budget_d4_corrsym.csv", {9})[9]
    for s, v in load("pair_d4_corrsym_d9.csv", {9})[9].items():
        sym[s][0] += v[0]; sym[s][1] += v[1]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    rng = lambda c: {s: v for s, v in c.items() if 0.44 <= s <= 0.53}
    plot_curve(ax, rng(sq13), "square", "square $d=13$, analog")
    greens = [("hard", hard, ":", 0.45), ("analog", ana, "-.", 0.6), (r"$X$-first correlated", xf, "--", 0.8),
              ("symmetric correlated", sym, "-", 1.0)]
    for lab, c, ls, a in greens:
        plot_curve(ax, rng(c), "d4", rf"$D_4$ $d=9$, {lab}", ls=ls, shade=a)
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("logical error rate per sector")
    ax.grid(True, which="major", color="0.9", lw=0.5); ax.legend(frameon=False, loc="lower right", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_decoders.pdf"))


if __name__ == "__main__":
    fig_bare_rates()
    fig_decoders()
    fig_code_capacity()
    fig_phenomenological()
    fig_ancilla()
    print("figures written")
