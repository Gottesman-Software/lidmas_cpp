"""Figures for the paper_06 manuscript, from the engine CSVs in ../results/engine.

Rates are per sector: (fail_x + fail_z) / (2 shots); bands are 95% Wilson intervals.
The top axis of every sigma plot gives the equivalent squeezing s_dB = -10 log10(2 sigma^2).
Run:  python make_figures.py   (writes fig_*.pdf next to this file)
"""
import csv, glob, math, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "..", "results", "engine")

# Okabe-Ito hues (CVD-safe); identity also carried by marker shape.
COL = {"square": "#0072B2", "hex": "#E69F00", "d4": "#009E73", "tess": "#555555"}
MRK = {"square": "o", "hex": "^", "d4": "s", "tess": "D"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.3,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.25,
    "lines.markersize": 3.8, "pdf.fonttype": 42, "font.family": "serif",
    "mathtext.fontset": "cm", "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45, "legend.handlelength": 2.4, "legend.borderaxespad": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def tint(hex_col, f):
    """Mix a hue with white: f = 1 is the hue, f = 0 is white."""
    r, g, b = to_rgb(hex_col)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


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
    return p, max(mid - half, 1e-12), mid + half


def plot_curve(ax, curve, code, label, ls="-", color=None, marker=None, z=3):
    """Line with markers and a shaded 95% Wilson band."""
    xs, ys, lo, hi = [], [], [], []
    for s in sorted(curve):
        k, n = curve[s]
        if k == 0:
            continue
        p, a, b = wilson(k, n)
        xs.append(s); ys.append(p); lo.append(a); hi.append(b)
    col = color if color is not None else COL[code]
    ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=z - 1)
    ax.plot(xs, ys, color=col, ls=ls, marker=marker or MRK[code], label=label, zorder=z,
            markeredgecolor="white", markeredgewidth=0.45)


def style(ax, logy=True):
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=30))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_on() if not logy else ax.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())
    ax.grid(True, which="major", color="0.88", lw=0.45, ls=(0, (1, 1.6)))
    ax.set_axisbelow(True)


def db_axis(ax, ticks):
    """Top axis with the equivalent squeezing of sigma, s_dB = -10 log10(2 sigma^2)."""
    fwd = lambda s: -10 * __import__("numpy").log10(2 * __import__("numpy").maximum(s, 1e-9) ** 2)
    inv = lambda db: __import__("numpy").sqrt(10 ** (-db / 10) / 2)
    top = ax.secondary_xaxis("top", functions=(fwd, inv))
    top.set_xticks(ticks)
    top.set_xticklabels([f"{t:g}" for t in ticks])
    top.tick_params(direction="in", labelsize=6.5, pad=1.5)
    top.set_xlabel("squeezing (dB)", fontsize=7, labelpad=3)
    ax.tick_params(axis="x", which="both", top=False)
    return top


def panel(ax, letter, text=None, x=0.03, y=0.95, **kw):
    s = rf"$\mathbf{{({letter})}}$" + (f"  {text}" if text else "")
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85), zorder=10, **kw)


def legend(ax, **kw):
    kw.setdefault("frameon", True)
    lg = ax.legend(**kw)
    lg.get_frame().set_linewidth(0.4); lg.get_frame().set_edgecolor("0.8"); lg.get_frame().set_alpha(0.92)
    return lg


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

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, sets, letter, title, ticks in [
        (axs[0], [(sq13, "square", "square, $d=13$ (313)"), (hx13, "hex", "hexagonal, $d=13$ (313)"),
                  (d4_9, "d4", r"$D_4$, $d=9$ (290)")], "a", "about 300 data modes", [2.5, 3.0, 3.5, 4.0]),
        (axs[1], [(sq21, "square", "square, $d=21$ (841)"), (hx21, "hex", "hexagonal, $d=21$ (841)"),
                  (d4_15, "d4", r"$D_4$, $d=15$ (842)")], "b", "about 840 data modes", [2.8, 2.9, 3.0, 3.1])]:
        for curve, code, lab in sets:
            plot_curve(ax, {s: v for s, v in curve.items() if s <= 0.53}, code, lab)
        style(ax); ax.set_xlabel(r"displacement noise $\sigma$")
        db_axis(ax, ticks)
        panel(ax, letter, title)
        legend(ax, loc="lower right")
    axs[0].set_ylabel(r"logical error rate per sector $p_L$")
    axs[1].set_xticks([0.49, 0.50, 0.51]); axs[1].set_xticklabels(["0.49", "0.50", "0.51"])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(HERE, "fig_code_capacity.pdf"))


def fig_phenomenological():
    sq = load("ph_sq_analog_d*.csv")
    d4 = load("ph_d4_corrsym_d*.csv")
    for f in ("ph2_d4_threshold*.csv", "ph2_d4_d*_low.csv"):
        for d, cur in load(f).items():
            for s, v in cur.items():
                d4[d][s][0] += v[0]; d4[d][s][1] += v[1]
    fig, ax = plt.subplots(figsize=(3.4, 3.45))
    for i, d in enumerate(sorted(sq)):
        f = 0.45 + 0.55 * i / max(len(sq) - 1, 1)
        plot_curve(ax, sq[d], "square", f"square, $d={d}$", color=tint(COL["square"], f))
    for i, d in enumerate(sorted(d4)):
        f = 0.40 + 0.60 * i / max(len(d4) - 1, 1)
        plot_curve(ax, d4[d], "d4", rf"$D_4$, $d={d}$", color=tint(COL["d4"], f))
    for x, code, lab in [(0.45, "square", r"$\sigma_{\rm th}\approx0.45$"), (0.48, "d4", r"$\sigma_{\rm th}\approx0.48$")]:
        ax.axvline(x, color=COL[code], lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(x - 0.003, 2.5e-7, lab, rotation=90, color=COL[code], fontsize=6.3, ha="right", va="bottom")
    ax.annotate("", xy=(0.48, 1.2e-7), xytext=(0.45, 1.2e-7),
                arrowprops=dict(arrowstyle="->", color="0.3", lw=0.7))
    ax.text(0.465, 1.45e-7, "+0.6 dB", fontsize=6, color="0.25", ha="center")
    style(ax); ax.set_xlabel(r"displacement noise $\sigma$"); ax.set_ylabel(r"logical error rate per sector $p_L$")
    db_axis(ax, [3.0, 3.5, 4.0, 4.5, 5.0])
    ax.set_ylim(top=0.5)
    legend(ax, ncol=3, loc="upper center", bbox_to_anchor=(0.47, -0.17), frameon=False, columnspacing=1.0)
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
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75))
    ax = axs[0]
    for i, d in enumerate(sorted(sq)):
        plot_curve(ax, sq[d], "square", f"square, $d={d}$", color=tint(COL["square"], [0.55, 1.0][i]))
    plot_curve(ax, hx[7], "hex", "hexagonal, $d=7$")
    for i, d in enumerate((5, 7)):
        plot_curve(ax, d4[(d, 1.0)], "d4", rf"$D_4$, $d={d}$", color=tint(COL["d4"], [0.55, 1.0][i]))
    style(ax); ax.set_xlabel(r"displacement noise $\sigma$"); ax.set_ylabel(r"logical error rate per sector $p_L$")
    db_axis(ax, [8, 8.5, 9, 9.5, 10])
    panel(ax, "a", r"ancilla noise $\sigma_a=\sigma$")
    legend(ax, loc="lower right")

    ax = axs[1]
    ax.axhspan(0, 1, color=tint(COL["d4"], 0.12), lw=0, zorder=0)
    ax.axhspan(-1, 0, color="0.95", lw=0, zorder=0)
    ax.axvspan(1.11, 1.12, color="0.55", alpha=0.35, lw=0, zorder=1)
    ax.text(1.005, 0.05, r"$D_4$ saves squeezing", fontsize=6.2, color=tint(COL["d4"], 1.0), va="bottom")
    ax.text(1.245, -0.05, r"$D_4$ costs squeezing", fontsize=6.2, color="0.35", va="top", ha="right")
    ax.annotate("break-even\n$L\\approx1.11$–$1.12$", xy=(1.115, 0.0), xytext=(1.155, 0.42),
                fontsize=6.2, color="0.25", ha="left",
                arrowprops=dict(arrowstyle="->", color="0.35", lw=0.6))
    for (dsq, dd4, ls, lab) in [(7, 5, "-", r"sq. 7 vs $D_4$ 5 (85/82 data)"),
                                (9, 7, "--", r"sq. 9 vs $D_4$ 7 (289/254 all)")]:
        for target, mk, f in [(1e-3, "o", 0.55), (1e-4, "s", 1.0)]:
            ref = sigma_at(sq[dsq], target)
            Ls, sv = [], []
            for L in sorted({k[1] for k in d4}):
                x = sigma_at(d4[(dd4, L)], target)
                if x is not None:
                    Ls.append(L); sv.append(20 * math.log10(x / ref))
            ax.plot(Ls, sv, color=tint(COL["d4"], f), ls=ls, marker=mk, markeredgecolor="white",
                    markeredgewidth=0.45, zorder=3, label=f"{lab}, $p_L=10^{{{int(math.log10(target))}}}$")
    ax.axhline(0, color="0.35", lw=0.6, zorder=2)
    ax.set_xlim(0.99, 1.26); ax.set_ylim(-0.85, 0.85)
    style(ax, logy=False)
    ax.set_xlabel(r"$D_4$ ancilla noise ratio $L=\sigma_a/\sigma$")
    ax.set_ylabel(r"$D_4$ squeezing saving (dB)")
    panel(ax, "b", "break-even ancilla quality", x=0.03, y=0.97)
    legend(ax, fontsize=5.4, loc="lower left", bbox_to_anchor=(0.0, 0.02))
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(HERE, "fig_ancilla.pdf"))


def fig_bare_rates():
    """Sector flip probability of the bare inner codes (one qubit, ideal correction)."""
    R = os.path.join(HERE, "..", "results")
    sq, d4, hx, ts = {}, {}, {}, {}
    for r in csv.DictReader(open(os.path.join(R, "d4_rates.csv"))):
        s = float(r["sigma"]); sq[s] = float(r["p_square"]); d4[s] = float(r["p_sector_sym"])
    for r in csv.DictReader(open(os.path.join(R, "inner_rates.csv"))):
        s = float(r["sigma"]); hx[s] = float(r["p_hex"]); ts[s] = float(r["p_tess"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.65))
    ax = axs[0]
    for curve, code, lab in [(sq, "square", "square (1 mode)"), (hx, "hex", "hexagonal (1 mode)"),
                             (ts, "tess", "tesseract (2 modes)"), (d4, "d4", r"$D_4$ (2 modes)")]:
        xs = sorted(s for s in curve if curve[s] > 0)
        ax.plot(xs, [curve[s] for s in xs], color=COL[code], marker=MRK[code], markevery=4,
                ls="--" if code == "tess" else "-", label=lab, markeredgecolor="white", markeredgewidth=0.45)
    style(ax); ax.set_xlabel(r"displacement noise $\sigma$"); ax.set_ylabel("sector flip probability")
    db_axis(ax, [0, 2, 4, 6, 8, 10])
    panel(ax, "a", "bare inner codes")
    legend(ax, loc="lower right")
    ax = axs[1]
    xs = sorted(s for s in d4 if d4[s] > 0 and s in sq)
    rd4 = [sq[s] / d4[s] for s in xs]
    ax.fill_between(xs, 1, rd4, color=COL["d4"], alpha=0.10, lw=0)
    ax.plot(xs, rd4, color=COL["d4"], marker="s", markevery=4, label=r"square / $D_4$",
            markeredgecolor="white", markeredgewidth=0.45)
    xs2 = sorted(s for s in hx if s in sq and hx[s] > 0)
    ax.plot(xs2, [sq[s] / hx[s] for s in xs2], color=COL["hex"], marker="^", markevery=4, label="square / hexagonal",
            markeredgecolor="white", markeredgewidth=0.45)
    ax.axhline(1, color="0.35", lw=0.6)
    for x, txt in [(0.45, "noisy meas."), (0.59, "code cap.")]:
        ax.axvline(x, color="0.55", lw=0.6, ls=(0, (3, 2)))
        ax.text(x + 0.004, 80, txt, fontsize=6, color="0.35", rotation=90, va="top")
    style(ax); ax.set_xlabel(r"displacement noise $\sigma$"); ax.set_ylabel("ratio of flip probabilities")
    db_axis(ax, [0, 2, 4, 6, 8, 10])
    panel(ax, "b", "advantage per qubit", x=0.20)
    legend(ax, loc="center right", bbox_to_anchor=(1.0, 0.42))
    fig.tight_layout(w_pad=1.2)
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
    fig, ax = plt.subplots(figsize=(3.4, 2.95))
    rng = lambda c: {s: v for s, v in c.items() if 0.44 <= s <= 0.53}
    plot_curve(ax, rng(sq13), "square", "square $d=13$, analog", z=6)
    ladder = [("hard", hard, ":", 0.35, "v"), ("analog", ana, "-.", 0.55, "D"),
              (r"$X$-first correlated", xf, "--", 0.78, "p"), ("symmetric correlated", sym, "-", 1.0, "s")]
    for lab, c, ls, f, mk in ladder:
        plot_curve(ax, rng(c), "d4", rf"$D_4$ $d=9$, {lab}", ls=ls, color=tint(COL["d4"], f), marker=mk)
    style(ax); ax.set_xlabel(r"displacement noise $\sigma$"); ax.set_ylabel(r"logical error rate per sector $p_L$")
    db_axis(ax, [2.5, 3.0, 3.5, 4.0])
    legend(ax, loc="lower right", fontsize=5.8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_decoders.pdf"))


if __name__ == "__main__":
    fig_bare_rates()
    fig_decoders()
    fig_code_capacity()
    fig_phenomenological()
    fig_ancilla()
    print("figures written")
