"""Hardware tolerance budgets for surface-GKP memories from campaign results.

For each campaign CSV, fit the below-threshold ansatz

    log10 pL(sigma, d) = log10 C + (gamma * (d + 1)/2 + delta) * log10(p(sigma) / p_star)

where p(sigma) is the single-mode GKP flip probability (Eq. gkp_pl), by
weighted least squares over points with at least MIN_FAIL failures and
pL <= PL_MAX (the below-threshold regime), with Poisson errors plus a
relative systematic floor SYS_FLOOR. The same fit with delta = 0 is the
alternative model; the difference between the two is reported as the
systematic (model) uncertainty of every budget number.
The fit is then inverted to give, for a target logical error rate and a code
distance, the largest admissible shift width sigma_req, the minimum squeezing
(dB) at eta = 1, and the squeezing-versus-loss trade-off (sigma_sq^2 +
(1-eta)/eta <= sigma_req^2, code capacity only).

In the phenomenological model, loss widens only the data shifts, so the
code-capacity combination rule does not apply. For each simulated loss level
eta (campaigns PHENOM_LOSS), the data width sigma_data = sqrt(sigma(s)^2 +
(1-eta)/eta) and the measurement width sigma(s) are both fixed by the
squeezing s, so each campaign is a one-parameter family in sigma_data. The
same ansatz is fitted to it with p(sigma_data), and the required squeezing
follows from sigma(s)^2 = sigma_data_req^2 - (1-eta)/eta.
Conversely, campaigns at fixed squeezing s that sweep eta (PHENOM_SQUEEZE, C++
engine) give the admissible loss at that squeezing: the ansatz is fitted in
sigma_data along the sweep and (1-eta)/eta = sigma_data_req^2 - sigma(s)^2.
For code capacity the admissible loss follows from the same rule with the
eta = 1 fit.

Usage: python examples/thesis/tolerance_budget.py RESULTS_DIR OUT_DIR
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from lidmas.gkp_reference import db_from_sigma, single_mode_logical_error  # noqa: E402

MIN_FAIL = 10
PL_MAX = 0.01
SYS_FLOOR = 0.03
TARGETS = (1e-6, 1e-9)
DISTANCES = (9, 13, 17, 21, 25, 31)
CAMPAIGNS = {
    "budget-cc-hard": "Code capacity, hard",
    "budget-cc-analog": "Code capacity, analog",
    "budget-phenom": "Phenomenological, hard",
}
PHENOM_LOSS = {"budget-phenom-eta99": 0.99, "budget-phenom-eta95": 0.95}
PHENOM_SQUEEZE = {"budget-phenom-s10": 10.0, "budget-phenom-s12": 12.0}


def load(path: Path):
    rows = list(csv.DictReader(path.open()))
    d = np.array([int(r["d"]) for r in rows])
    s = np.array([float(r["sigma"]) for r in rows])
    k = np.array([int(r["fail_x"]) + int(r["fail_z"]) for r in rows])
    n = np.array([2 * int(r["shots"]) for r in rows])
    return d, s, k, n


def fit(d, s, k, n, offset: bool = True):
    m = (k >= MIN_FAIL) & (k / n <= PL_MAX)
    d, s, k, n = d[m], s[m], k[m], n[m]
    y = np.log10(k / n)
    w = 1.0 / np.sqrt(1.0 / k / math.log(10) ** 2 + (SYS_FLOOR / math.log(10)) ** 2)
    lp = np.log10([single_mode_logical_error(x) for x in s])
    h = (d + 1) / 2

    def resid(theta):
        logc, logp_star, gamma = theta[:3]
        delta = theta[3] if offset else 0.0
        return (logc + (gamma * h + delta) * (lp - logp_star) - y) * w

    x0 = [-1.0, -1.5, 1.0, 0.0] if offset else [-1.0, -1.5, 1.0]
    r = least_squares(resid, x0=x0)
    npar = len(x0)
    chi2 = float((r.fun ** 2).sum())
    dof = int(len(y) - npar)
    j = r.jac
    cov = np.linalg.inv(j.T @ j) * max(1.0, chi2 / max(1, dof))
    return dict(logC=r.x[0], logp_star=r.x[1], gamma=r.x[2], delta=r.x[3] if offset else 0.0,
                se=np.sqrt(np.diag(cov)).tolist(), chi2=chi2, dof=dof, points=int(len(y)),
                sigma_min=float(s.min()), sigma_max=float(s.max()), d_max=int(d.max()),
                p_star=10 ** r.x[1], sigma_star=sigma_for_p(10 ** r.x[1]))


def sigma_for_p(p: float) -> float:
    lo, hi = 1e-3, 1.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if single_mode_logical_error(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def predict(f, sigma, d):
    lp = math.log10(single_mode_logical_error(sigma))
    return f["logC"] + (f["gamma"] * (d + 1) / 2 + f["delta"]) * (lp - f["logp_star"])


def sigma_required(f, d, target):
    lp = f["logp_star"] + (math.log10(target) - f["logC"]) / (f["gamma"] * (d + 1) / 2 + f["delta"])
    return sigma_for_p(10 ** lp)


def db_required_with_loss(sigma_req, eta):
    var_loss = (1 - eta) / eta
    rem = sigma_req ** 2 - var_loss
    return db_from_sigma(math.sqrt(rem)) if rem > 0 else float("nan")


def admissible_loss(sigma_data_req, s_db):
    """Largest loss 1 - eta with sigma(s)^2 + (1-eta)/eta <= sigma_data_req^2 (nan if none)."""
    var = sigma_data_req ** 2 - 10 ** (-s_db / 10) / 2
    return 1.0 - 1.0 / (1.0 + var) if var > 0 else float("nan")


def min_distance(f, sigma, target, dmax=101):
    for d in range(3, dmax + 1, 2):
        if predict(f, sigma, d) <= math.log10(target):
            return d
    return None


def main(results: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    fits, data = {}, {}
    for name in CAMPAIGNS:
        p = results / f"{name}.csv"
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            continue
        data[name] = load(p)
        fits[name] = fit(*data[name])
        fits[name]["alt"] = fit(*data[name], offset=False)
        man = results / f"{name}.json"
        if man.exists():
            fits[name]["campaign_hash"] = json.loads(man.read_text()).get("campaign_hash")

    loss_fits = {}
    for name, eta in PHENOM_LOSS.items():
        p = results / f"{name}.csv"
        if not p.exists():
            continue
        dl = load(p)
        loss_fits[name] = fit(*dl)
        loss_fits[name]["alt"] = fit(*dl, offset=False)
        loss_fits[name]["eta"] = eta
        man = results / f"{name}.json"
        if man.exists():
            loss_fits[name]["campaign_hash"] = json.loads(man.read_text()).get("campaign_hash")

    sq_fits = {}
    for name, s_db in PHENOM_SQUEEZE.items():
        p = results / f"{name}.csv"
        if not p.exists():
            continue
        dl = load(p)
        sq_fits[name] = fit(*dl)
        sq_fits[name]["alt"] = fit(*dl, offset=False)
        sq_fits[name]["squeezing_db"] = s_db
        man = results / f"{name}.json"
        if man.exists():
            sq_fits[name]["campaign_hash"] = json.loads(man.read_text()).get("campaign_hash")

    def loss_at(name, f, s_db, d, t, alt=False):
        if name != "budget-phenom":
            g = f["alt"] if alt else f
            return admissible_loss(sigma_required(g, d, t), s_db)
        for h in sq_fits.values():
            if h["squeezing_db"] == s_db:
                g = h["alt"] if alt else h
                return admissible_loss(sigma_required(g, d, t), s_db)
        return float("nan")

    def phenom_loss_db(eta, d, t, alt=False):
        for f in loss_fits.values():
            if f["eta"] == eta:
                g = f["alt"] if alt else f
                return db_required_with_loss(sigma_required(g, d, t), eta)
        return float("nan")

    budget = []
    for name, f in fits.items():
        for t in TARGETS:
            for d in DISTANCES:
                sr = sigma_required(f, d, t)
                sa = sigma_required(f["alt"], d, t)
                budget.append(dict(campaign=name, target=t, d=d, sigma_req=sr,
                                   db_req=db_from_sigma(sr),
                                   db_req_alt=db_from_sigma(sa),
                                   db_sys=abs(db_from_sigma(sr) - db_from_sigma(sa)),
                                   sigma_in_data=f["sigma_min"] <= sr <= f["sigma_max"],
                                   db_req_eta099=db_required_with_loss(sr, 0.99)
                                   if name != "budget-phenom" else phenom_loss_db(0.99, d, t),
                                   db_req_eta095=db_required_with_loss(sr, 0.95)
                                   if name != "budget-phenom" else phenom_loss_db(0.95, d, t),
                                   db_sys_eta099=float("nan") if name != "budget-phenom"
                                   else abs(phenom_loss_db(0.99, d, t) - phenom_loss_db(0.99, d, t, True)),
                                   db_sys_eta095=float("nan") if name != "budget-phenom"
                                   else abs(phenom_loss_db(0.95, d, t) - phenom_loss_db(0.95, d, t, True)),
                                   loss_at_10db=loss_at(name, f, 10.0, d, t),
                                   loss_at_10db_alt=loss_at(name, f, 10.0, d, t, True),
                                   loss_at_12db=loss_at(name, f, 12.0, d, t),
                                   loss_at_12db_alt=loss_at(name, f, 12.0, d, t, True)))
    with (out / "tolerance_budget.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(budget[0]))
        w.writeheader()
        w.writerows(budget)
    mind = []
    for name, f in fits.items():
        for t in TARGETS:
            for s_db in (8.0, 10.0, 12.0, 15.0):
                sg = math.sqrt(10 ** (-s_db / 10) / 2)
                mind.append(dict(campaign=name, target=t, squeezing_db=s_db, sigma=sg,
                                 d_min=min_distance(f, sg, t), d_min_alt=min_distance(f["alt"], sg, t),
                                 sigma_in_data=f["sigma_min"] <= sg <= f["sigma_max"]))
    (out / "tolerance_fits.json").write_text(
        json.dumps(dict(fits=fits, phenom_loss_fits=loss_fits, phenom_squeeze_fits=sq_fits,
                        min_distance=mind), indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in CAMPAIGNS if n in fits]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        d, s, k, n = data[name]
        f = fits[name]
        for di, dd in enumerate(sorted(set(d))):
            c = f"C{di}"
            used = (d == dd) & (k >= MIN_FAIL) & (k / n <= PL_MAX)
            other = (d == dd) & (k > 0) & ~used
            ax.errorbar(s[used], k[used] / n[used], yerr=np.sqrt(k[used]) / n[used], fmt="o", ms=3,
                        color=c, label=f"d={dd}")
            ax.errorbar(s[other], k[other] / n[other], yerr=np.sqrt(k[other]) / n[other], fmt="o", ms=3,
                        color=c, mfc="none")
            xs = np.linspace(s.min(), s.max(), 60)
            ax.plot(xs, [10 ** predict(f, x, dd) for x in xs], "-", lw=0.8, color=c)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\sigma$")
        ax.set_title(CAMPAIGNS[name], fontsize=10)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("logical error rate per sector")
    fig.tight_layout()
    fig.savefig(out / "tolerance_fits.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    loss = np.linspace(0.0, 0.10, 200)
    for ax, t in zip(axes, TARGETS):
        for i, name in enumerate([x for x in ("budget-cc-hard", "budget-cc-analog") if x in fits]):
            ls = "--" if name.endswith("hard") else "-"
            for j, dd in enumerate((13, 21, 31)):
                sr = sigma_required(fits[name], dd, t)
                ax.plot(100 * loss, [db_required_with_loss(sr, 1 - L) for L in loss], ls,
                        color=f"C{j}", label=f"d={dd} ({'hard' if ls == '--' else 'analog'})")
        ax.set_ylim(0, 20)
        ax.set_xlabel("loss 1 - $\\eta$ (%)")
        ax.set_ylabel("required squeezing (dB)")
        ax.set_title(f"$p_L = 10^{{{int(round(math.log10(t)))}}}$ (code capacity)", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "tolerance_map.pdf")
    for name, f in list(fits.items()) + list(loss_fits.items()) + list(sq_fits.items()):
        a = f["alt"]
        print(f"{name}: p*={f['p_star']:.4g} (sigma*={f['sigma_star']:.4f}), gamma={f['gamma']:.3f}, "
              f"delta={f['delta']:.3f}, C={10**f['logC']:.3g}, chi2/dof={f['chi2']:.1f}/{f['dof']}, "
              f"points={f['points']}; alt (delta=0) chi2/dof={a['chi2']:.1f}/{a['dof']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
