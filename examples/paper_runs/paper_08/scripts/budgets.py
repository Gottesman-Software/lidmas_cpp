"""paper_08 Sec. VI: budget tables and Fig. 3 from the thesis budget CSVs.

    PYTHONPATH=<lidmas>/python python budgets.py LIDMAS_ROOT OUT_DIR

Reads results/thesis_tolerance/budget/tolerance_budget.csv and
results/thesis_circuit/budget/circuit_budget.csv (written by
examples/thesis/tolerance_budget.py and circuit_budget.py), adds the
statistical error of each eta=1 budget from the fit covariance, and quotes
max(model, statistical) as the uncertainty.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "examples/thesis"))
import tolerance_budget as tb
import circuit_budget as cb
from lidmas.gkp_reference import db_from_sigma, single_mode_logical_error
from scipy.optimize import least_squares

R = root / "results"
TB = list(csv.DictReader((R / "thesis_tolerance/budget/tolerance_budget.csv").open()))
CB = list(csv.DictReader((R / "thesis_circuit/budget/circuit_budget.csv").open()))
CB_NAMES = {(1.0, "hard"): "circuit-budget-hard", (1.0, "analog"): "circuit-budget-analog",
            (0.999, "analog"): "circuit-budget-analog-eta999", (0.998, "analog"): "circuit-budget-analog-eta998"}

def fit_cov(d, s, k, n):
    m = (k >= tb.MIN_FAIL) & (k / n <= tb.PL_MAX); d, s, k, n = d[m], s[m], k[m], n[m]
    y = np.log10(k / n); w = 1.0 / np.sqrt(1.0 / k / math.log(10) ** 2 + (tb.SYS_FLOOR / math.log(10)) ** 2)
    lp = np.log10([single_mode_logical_error(x) for x in s]); h = (d + 1) / 2
    r = least_squares(lambda t: (t[0] + (t[2] * h + t[3]) * (lp - t[1]) - y) * w, x0=[-1, -1.5, 1, 0])
    chi2 = float((r.fun ** 2).sum()); dof = len(y) - 4
    return r.x, np.linalg.inv(r.jac.T @ r.jac) * max(1.0, chi2 / dof)

def stat_db(th, cov, d, t):
    """Delta method: the gradient of log10 p_req is analytic; d(dB)/d(log10 p) is
    taken by a central difference of width 0.02 in log10 p, which is well above
    the precision of the numerical inverse of p(sigma)."""
    logC, lps, g, dl = th; h = (d + 1) / 2; a = g * h + dl; q = math.log10(t) - logC
    lp = lps + q / a
    grad = np.array([-1 / a, 1.0, -q * h / a ** 2, -q / a ** 2])
    dbdlp = (db_from_sigma(tb.sigma_for_p(10 ** (lp + 0.01))) - db_from_sigma(tb.sigma_for_p(10 ** (lp - 0.01)))) / 0.02
    return float(abs(dbdlp) * math.sqrt(grad @ cov @ grad))

FITS = {}
for name in ("budget-cc-hard", "budget-cc-analog", "budget-phenom"):
    FITS[name] = fit_cov(*tb.load(R / f"thesis_tolerance/{name}.csv"))
for name in CB_NAMES.values():
    FITS[name] = fit_cov(*cb.load(R / f"thesis_circuit/{name}.csv")[0])

def entry(name, t, d):
    src = TB if name.startswith("budget-") else CB
    r = [x for x in src if x["campaign"] == name and float(x["target"]) == t and int(x["d"]) == d][0]
    st = stat_db(*FITS[name], d, t); mod = float(r["db_sys"])
    return dict(db=float(r["db_req"]), model=mod, stat=st, unc=max(mod, st), stat_dominant=st > mod,
                inside=r["sigma_in_data"] == "True", row=r)

ROWS = [("Code capacity, hard", "budget-cc-hard"), ("Code capacity, analog", "budget-cc-analog"),
        ("Phenomenological, hard", "budget-phenom"), ("Circuit level, hard", "circuit-budget-hard"),
        ("Circuit level, analog", "circuit-budget-analog"), ("Circuit, analog, $0.1\\%$ loss", "circuit-budget-analog-eta999"),
        ("Circuit, analog, $0.2\\%$ loss", "circuit-budget-analog-eta998")]
res = {}
lines = []
for label, name in ROWS:
    for i, t in enumerate((1e-6, 1e-9)):
        cells = []
        for d in (13, 21, 31):
            e = entry(name, t, d); res[f"{name}|{t:.0e}|{d}"] = {k: v for k, v in e.items() if k != "row"}
            u = f"{e['unc']:.2f}" if e["unc"] >= 0.005 else "{<}0.01"
            sup = "\\dagger" if not e["inside"] else ""
            mark = f"^{{{sup}}}" if sup else ""
            cells.append(f"${e['db']:.2f}\\pm{u}{mark}$")
        lab = label if i == 0 else ""
        lines.append(f"{lab} & $10^{{{int(round(math.log10(t)))}}}$ & " + " & ".join(cells) + " \\\\")
    if name in ("budget-phenom",):
        lines.append("\\colrule")
(out / "budget_table.tex").write_text("\n".join(lines) + "\n")

# Loss table (code capacity and phenomenological), amplifier convention.
PH_DAGGER = {("1e-06", "21", "db_req_eta099"), ("1e-06", "21", "db_req_eta095"), ("1e-09", "13", "loss_at_10db"),
             ("1e-09", "13", "loss_at_12db"), ("1e-09", "31", "db_req_eta099"), ("1e-09", "31", "db_req_eta095")}
lines = []
for label, name in ROWS[:3]:
    first = True
    for t, ds in (("1e-06", (13, 21)), ("1e-09", (13, 21, 31))):
        for j, d in enumerate(ds):
            r = [x for x in TB if x["campaign"] == name and f"{float(x['target']):.0e}" == t and int(x["d"]) == d][0]
            def c(col, pct=False):
                v = float(r[col]); s = f"{100 * v:.1f}\\%" if pct else f"{v:.2f}"
                dag = "^{\\dagger}" if name == "budget-phenom" and (t, str(d), col) in PH_DAGGER else ""
                return f"${s}{dag}$"
            tt = f"$10^{{{int(t[-2:]) * -1}}}$" if j == 0 else ""
            lines.append(f"{label if first else ''} & {tt} & {d} & {c('db_req_eta099')} & {c('db_req_eta095')} & {c('loss_at_10db', True)} & {c('loss_at_12db', True)} \\\\")
            first = False
    if name != "budget-phenom":
        lines.append("\\colrule")
(out / "loss_table.tex").write_text("\n".join(lines) + "\n")
(out / "budgets_paper08.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    if v["stat_dominant"] or not v["inside"]:
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})

# Fig. 3: required squeezing vs loss at 1e-9.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
TF = json.loads((R / "thesis_tolerance/budget/tolerance_fits.json").read_text())["fits"]
cols = {13: "#1b6ca8", 21: "#d1495b", 31: "#2e8b57"}
fig, ax = plt.subplots(figsize=(3.4, 2.9))
L = np.linspace(0, 0.13, 400)
for name, ls, dec in (("budget-cc-hard", "--", "hard"), ("budget-cc-analog", "-", "analog")):
    for d in (13, 21, 31):
        sr = tb.sigma_required(TF[name], d, 1e-9)
        ax.plot(100 * L, [tb.db_required_with_loss(sr, 1 - x) for x in L], ls, color=cols[d], lw=1.0)
for d in (13, 21, 31):
    r = [x for x in TB if x["campaign"] == "budget-phenom" and float(x["target"]) == 1e-9 and int(x["d"]) == d][0]
    xs = [0, 1, 5, 100 * float(r["loss_at_10db"]), 100 * float(r["loss_at_12db"])]
    ys = [float(r["db_req"]), float(r["db_req_eta099"]), float(r["db_req_eta095"]), 10, 12]
    ax.plot(xs, ys, "^", color=cols[d], ms=4, mfc="white", mew=1.0)
ax.set_xlim(-0.3, 13); ax.set_ylim(3, 14)
ax.set_xlabel(r"loss $1-\eta$ per mode or round (%)"); ax.set_ylabel(r"required squeezing (dB)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=cols[d], lw=1.2, label=f"$d={d}$") for d in (13, 21, 31)]
h += [Line2D([], [], color="0.3", ls="-", label="code capacity, analog"), Line2D([], [], color="0.3", ls="--", label="code capacity, hard"),
      Line2D([], [], color="0.3", ls="none", marker="^", mfc="white", label="phenomenological, hard")]
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2, columnspacing=0.8, handlelength=1.8)
ax.tick_params(direction="in", which="both")
fig.tight_layout(pad=0.3)
fig.savefig(out / "budget_map.pdf")
