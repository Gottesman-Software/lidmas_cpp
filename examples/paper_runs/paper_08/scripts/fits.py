"""paper_08 Sec. IV: refit the five budget campaigns, propagate the fit
covariance to the required squeezing, and draw Fig. 1.

    PYTHONPATH=<lidmas>/python python fits.py LIDMAS_ROOT OUT_DIR

Uses the fit of examples/thesis/tolerance_budget.py unchanged (weighted least
squares, >=10 failures, p_L <= 1e-2, Poisson errors plus a 3% floor,
covariance scaled by max(1, chi2/dof)).
"""
import json, math, sys
from pathlib import Path
import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "examples/thesis"))
import tolerance_budget as tb
import circuit_budget as cb
from lidmas.gkp_reference import db_from_sigma, single_mode_logical_error

R = root / "results"
CAMP = [  # name, label, csv, loader
    ("budget-cc-hard", "Code capacity, hard", R / "thesis_tolerance/budget-cc-hard.csv", tb.load),
    ("budget-cc-analog", "Code capacity, analog", R / "thesis_tolerance/budget-cc-analog.csv", tb.load),
    ("budget-phenom", "Phenomenological, hard", R / "thesis_tolerance/budget-phenom.csv", tb.load),
    ("circuit-budget-analog", "Circuit level, analog", R / "thesis_circuit/circuit-budget-analog.csv", lambda p: cb.load(p)[0]),
    ("circuit-budget-hard", "Circuit level, hard", R / "thesis_circuit/circuit-budget-hard.csv", lambda p: cb.load(p)[0]),
]

def fit_cov(d, s, k, n):
    """Same estimator as tb.fit, returning the parameter vector and covariance."""
    from scipy.optimize import least_squares
    m = (k >= tb.MIN_FAIL) & (k / n <= tb.PL_MAX)
    d, s, k, n = d[m], s[m], k[m], n[m]
    y = np.log10(k / n)
    w = 1.0 / np.sqrt(1.0 / k / math.log(10) ** 2 + (tb.SYS_FLOOR / math.log(10)) ** 2)
    lp = np.log10([single_mode_logical_error(x) for x in s]); h = (d + 1) / 2
    r = least_squares(lambda t: (t[0] + (t[2] * h + t[3]) * (lp - t[1]) - y) * w, x0=[-1, -1.5, 1, 0])
    chi2 = float((r.fun ** 2).sum()); dof = len(y) - 4
    cov = np.linalg.inv(r.jac.T @ r.jac) * max(1.0, chi2 / dof)
    return r.x, cov, chi2, dof, len(y)

def sdb(theta, d, t):
    f = dict(logC=theta[0], logp_star=theta[1], gamma=theta[2], delta=theta[3])
    return db_from_sigma(tb.sigma_required(f, d, t))

res, data = {}, {}
for name, label, path, loader in CAMP:
    arr = loader(path); data[name] = arr
    th, cov, chi2, dof, npts = fit_cov(*arr)
    ref = tb.fit(*arr)
    assert abs(ref["chi2"] - chi2) < 1e-6 and np.allclose([ref["logC"], ref["logp_star"], ref["gamma"], ref["delta"]], th, atol=1e-6)
    stat = {}
    for t in (1e-6, 1e-9):
        for dd in (13, 21, 31):
            logC, lps, gm, dl = th; h = (dd + 1) / 2; a = gm * h + dl; q = math.log10(t) - logC
            lp = lps + q / a
            grad = np.array([-1 / a, 1.0, -q * h / a ** 2, -q / a ** 2])
            dbdlp = (db_from_sigma(tb.sigma_for_p(10 ** (lp + 0.01))) - db_from_sigma(tb.sigma_for_p(10 ** (lp - 0.01)))) / 0.02
            stat[f"{t:.0e}_d{dd}"] = dict(db=sdb(th, dd, t), stat=float(abs(dbdlp) * math.sqrt(grad @ cov @ grad)))
    se = np.sqrt(np.diag(cov))
    eff = {dd: th[2] * (dd + 1) / 2 + th[3] for dd in (13, 21)}
    res[name] = dict(label=label, theta=th.tolist(), se=se.tolist(), chi2=chi2, dof=dof, points=npts,
                     corr=(cov / np.outer(se, se)).round(3).tolist(), eff_exponent=eff, budgets=stat,
                     sigma_star=tb.sigma_for_p(10 ** th[1]), p_star=10 ** th[1])
    print(f"{name}: logC={th[0]:.3f}({se[0]:.3f}) logp*={th[1]:.3f}({se[1]:.3f}) g={th[2]:.3f}({se[2]:.3f}) "
          f"d={th[3]:.3f}({se[3]:.3f}) chi2={chi2:.1f}/{dof} n={npts} s*={res[name]['sigma_star']:.3f} "
          f"eff13={eff[13]:.2f} eff21={eff[21]:.2f}")
    print("   stat dB:", {k: f"{v['db']:.2f}+-{v['stat']:.3f}" for k, v in stat.items()})
    print("   corr(gamma,delta)=", res[name]["corr"][2][3], "corr(logp*,gamma)=", res[name]["corr"][1][2])
(out / "fits_paper08.json").write_text(json.dumps(res, indent=2))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
show = ["budget-cc-hard", "budget-cc-analog", "budget-phenom", "circuit-budget-analog"]
xl = [r"$\sigma$", r"$\sigma$", r"$\sigma$", r"$\sigma_{\mathrm{gkp}}$"]
fig, axes = plt.subplots(1, 4, figsize=(7.06, 2.25))
cols = {5: "#1b6ca8", 7: "#d1495b", 9: "#2e8b57", 11: "#8e5ea2", 13: "#e08a00"}
for i, (ax, name) in enumerate(zip(axes, show)):
    d, s, k, n = data[name]; th = res[name]["theta"]
    f = dict(logC=th[0], logp_star=th[1], gamma=th[2], delta=th[3])
    for dd in sorted(set(d)):
        c = cols.get(int(dd), "k")
        used = (d == dd) & (k >= tb.MIN_FAIL) & (k / n <= tb.PL_MAX)
        other = (d == dd) & (k > 0) & ~used
        ax.errorbar(s[used], k[used] / n[used], yerr=np.sqrt(k[used]) / n[used], fmt="o", ms=2.6, lw=0.7, color=c, label=f"$d={dd}$")
        ax.errorbar(s[other], k[other] / n[other], yerr=np.sqrt(k[other]) / n[other], fmt="o", ms=2.6, lw=0.7, color=c, mfc="none")
        xs = np.linspace(s.min(), s.max(), 80)
        ax.plot(xs, [10 ** tb.predict(f, x, dd) for x in xs], "-", lw=0.8, color=c)
    ax.set_yscale("log"); ax.set_xlabel(xl[i])
    ax.set_title(f"({'abcd'[i]}) {res[name]['label']}", fontsize=7.5)
    ax.tick_params(direction="in", which="both")
axes[0].set_ylabel(r"$p_L$ per sector"); axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(out / "fits.pdf")
