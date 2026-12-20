"""paper_08: circuit-level threshold crossings (Sec. II) and required
squeezing against distance (Sec. VI).

    PYTHONPATH=<lidmas>/python python figures_extra.py LIDMAS_ROOT OUT_DIR
"""
import csv, math, sys
from pathlib import Path
import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "examples/thesis"))
import tolerance_budget as tb
import circuit_budget as cb
from lidmas.gkp_reference import db_from_sigma, single_mode_logical_error
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = root / "results"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
cols = {5: "#1b6ca8", 7: "#d1495b", 9: "#2e8b57", 11: "#8e5ea2", 13: "#e08a00"}

# Circuit-level crossings, GKP noise only.
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=False)
for ax, dec, th, lab in ((axes[0], "analog", 0.1921, "(a) Analog"), (axes[1], "hard", 0.1689, "(b) Hard")):
    rows = list(csv.DictReader((R / f"thesis_circuit/circuit-crossing-{dec}.csv").open()))
    for d in sorted({int(r["d"]) for r in rows}):
        rr = sorted((r for r in rows if int(r["d"]) == d), key=lambda r: float(r["sigma_gkp"]))
        x = np.array([float(r["sigma_gkp"]) for r in rr]); y = np.array([float(r["ler_mean"]) for r in rr])
        lo = np.array([float(r["ler_lo"]) for r in rr]); hi = np.array([float(r["ler_hi"]) for r in rr])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", ms=2.4, lw=0.7, color=cols[d], label=f"$d={d}$")
    ax.axvline(th, ls=":", lw=0.7, color="0.4")
    ax.set_yscale("log"); ax.set_xlabel(r"$\sigma_{\mathrm{gkp}}$"); ax.set_title(lab, fontsize=7.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(direction="in", which="both")
axes[0].set_ylabel(r"$p_L$ per sector"); axes[0].legend(loc="lower right", frameon=False, handlelength=1.2)
fig.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(out / "thresholds.pdf"); plt.close(fig)

# Required squeezing against distance from the main fits (same fit as budgets.py).
def fit(d, s, k, n):
    m = (k >= tb.MIN_FAIL) & (k / n <= tb.PL_MAX); d, s, k, n = d[m], s[m], k[m], n[m]
    y = np.log10(k / n); w = 1.0 / np.sqrt(1.0 / k / math.log(10) ** 2 + (tb.SYS_FLOOR / math.log(10)) ** 2)
    lp = np.log10([single_mode_logical_error(x) for x in s]); h = (d + 1) / 2
    return least_squares(lambda t: (t[0] + (t[2] * h + t[3]) * (lp - t[1]) - y) * w, x0=[-1, -1.5, 1, 0]).x

def req_db(th, d, t):
    logC, lps, g, dl = th
    return db_from_sigma(tb.sigma_for_p(10 ** (lps + (math.log10(t) - logC) / (g * (d + 1) / 2 + dl))))

SER = [("budget-cc-hard", tb.load, "thesis_tolerance", "Code capacity, hard", "#1b6ca8", "--"),
       ("budget-cc-analog", tb.load, "thesis_tolerance", "Code capacity, analog", "#1b6ca8", "-"),
       ("budget-phenom", tb.load, "thesis_tolerance", "Phenomenological, hard", "#2e8b57", "--"),
       ("circuit-budget-hard", lambda p: cb.load(p)[0], "thesis_circuit", "Circuit level, hard", "#d1495b", "--"),
       ("circuit-budget-analog", lambda p: cb.load(p)[0], "thesis_circuit", "Circuit level, analog", "#d1495b", "-")]
# Measured requirements of the direct tests (Table IV, computed by direct.py): (series, target, d, dB).
MEAS = [("budget-cc-hard", 1e-6, 13, 5.49), ("budget-cc-hard", 1e-6, 17, 4.97), ("budget-cc-hard", 1e-6, 21, 4.61),
        ("budget-cc-hard", 1e-9, 13, 6.57), ("budget-cc-hard", 1e-9, 21, 5.45),
        ("budget-cc-analog", 1e-6, 13, 4.07), ("budget-cc-analog", 1e-6, 17, 3.65), ("budget-cc-analog", 1e-6, 21, 3.36),
        ("budget-phenom", 1e-6, 13, 6.42), ("budget-phenom", 1e-6, 17, 6.05), ("budget-phenom", 1e-6, 21, 5.80),
        ("circuit-budget-analog", 1e-6, 21, 12.35), ("circuit-budget-hard", 1e-6, 21, 13.67)]
ds = np.arange(5, 42, 2)
fig, axes = plt.subplots(1, 2, figsize=(7.06, 2.4), sharey=True)
for ax, t, lab in ((axes[0], 1e-6, r"(a) $p_L=10^{-6}$"), (axes[1], 1e-9, r"(b) $p_L=10^{-9}$")):
    ax.axvspan(4, 13, color="0.92", lw=0)
    for name, ld, sub, label, c, ls in SER:
        th = fit(*ld(R / f"{sub}/{name}.csv"))
        ax.plot(ds, [req_db(th, d, t) for d in ds], ls, lw=1.0, color=c, label=label)
        pts = [(d, v) for (n, tt, d, v) in MEAS if n == name and tt == t]
        if pts:
            ax.plot(*zip(*pts), "o", ms=3.2, mfc="white", mec=c, mew=0.9, ls="none")
    ax.set_xlim(4, 42); ax.set_xlabel("Distance $d$"); ax.set_title(lab, fontsize=7.5)
    ax.text(8.5, 2.4, "fitted", ha="center", fontsize=6.5, color="0.35")
    ax.tick_params(direction="in", which="both")
axes[0].set_ylabel("Required squeezing (dB)"); axes[0].set_ylim(2, 17)
axes[1].legend(loc="center right", frameon=False, handlelength=2.2)
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(out / "budget_vs_d.pdf"); plt.close(fig)

# Consistency check against the budget table.
for name, ld, sub, *_ in SER:
    th = fit(*ld(R / f"{sub}/{name}.csv"))
    print(name, " ".join(f"{req_db(th, d, t):.2f}" for t in (1e-6, 1e-9) for d in (13, 21, 31)))
