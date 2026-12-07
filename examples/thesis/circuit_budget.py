"""Circuit-level tolerance budgets for the surface-GKP memory.

    python examples/thesis/circuit_budget.py RESULTS_DIR OUT_DIR

Fits the ansatz of tolerance_budget.py,

    log10 pL = log10 C + (gamma (d+1)/2 + delta) log10(p(sigma_gkp) / p_star),

to each circuit-level campaign (model of Noh and Chamberland 2020), with the
GKP-state width sigma_gkp as the variable and the circuit noise per time step
held fixed by the campaign.  Loss enters the circuit model through the
Gaussian noise of every gate, idle step, and measurement, sigma_c^2 =
(1-eta)/eta per time step (the amplifier construction); campaigns at fixed
eta therefore give the required squeezing directly, s_dB = -10 log10(2
sigma_gkp_req^2).  The circuit-level fits show a systematic trend with
distance (the rate falls faster with d than the ansatz), so the model
uncertainty is the largest difference to three variant fits: delta = 0 (as
for the other budgets), without d = 5, and with p_L <= 3e-3 only.

Writes circuit_budget.csv, circuit_fits.json, and circuit_fits.pdf.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from tolerance_budget import MIN_FAIL, PL_MAX, TARGETS, fit, predict, sigma_required  # noqa: E402

from lidmas.gkp_reference import db_from_sigma  # noqa: E402

DISTANCES = (9, 13, 17, 21, 25, 31)
CAMPAIGNS = {
    "circuit-budget-analog": ("Circuit level, analog", 1.0),
    "circuit-budget-hard": ("Circuit level, hard", 1.0),
    "circuit-budget-analog-eta999": (r"Circuit level, analog, $\eta=0.999$", 0.999),
    "circuit-budget-analog-eta998": (r"Circuit level, analog, $\eta=0.998$", 0.998),
}


def load(path: Path):
    rows = list(csv.DictReader(path.open()))
    d = np.array([int(r["d"]) for r in rows])
    s = np.array([float(r["sigma_gkp"]) for r in rows])
    k = np.array([int(r["fail_x"]) + int(r["fail_z"]) for r in rows])
    n = np.array([2 * int(r["shots"]) for r in rows])
    sc = sorted({float(r["sigma"]) for r in rows})
    if len(sc) != 1:
        raise ValueError(f"{path}: expected one circuit-noise width, found {sc}")
    return (d, s, k, n), sc[0]


def main(results: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    fits, data = {}, {}
    for name, (label, eta) in CAMPAIGNS.items():
        p = results / f"{name}.csv"
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            continue
        arrays, sc = load(p)
        data[name] = arrays
        f = fit(*arrays)
        f["alt"] = fit(*arrays, offset=False)
        d_, s_, k_, n_ = arrays
        m7 = d_ >= 7
        f["alt_d7"] = fit(d_[m7], s_[m7], k_[m7], n_[m7])
        mlow = k_ / n_ <= 3e-3
        f["alt_low"] = fit(d_[mlow], s_[mlow], k_[mlow], n_[mlow])
        f.update(label=label, eta=eta, sigma_circuit=sc)
        man = results / f"{name}.json"
        if man.exists():
            f["campaign_hash"] = json.loads(man.read_text()).get("campaign_hash")
        fits[name] = f

    budget = []
    for name, f in fits.items():
        for t in TARGETS:
            for d in DISTANCES:
                sr = sigma_required(f, d, t)
                var = {k: db_from_sigma(sigma_required(f[k], d, t)) for k in ("alt", "alt_d7", "alt_low")}
                budget.append(dict(campaign=name, eta=f["eta"], sigma_circuit=f["sigma_circuit"],
                                   target=t, d=d, sigma_req=sr, db_req=db_from_sigma(sr),
                                   db_req_alt=var["alt"], db_req_d7=var["alt_d7"],
                                   db_req_low=var["alt_low"],
                                   db_sys=max(abs(db_from_sigma(sr) - v) for v in var.values()),
                                   sigma_in_data=f["sigma_min"] <= sr <= f["sigma_max"]))
    with (out / "circuit_budget.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(budget[0]))
        w.writeheader()
        w.writerows(budget)
    (out / "circuit_fits.json").write_text(json.dumps(fits, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "serif"})
    names = list(fits)
    ncol = min(2, len(names))
    nrow = -(-len(names) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        d, s, k, n = data[name]
        f = fits[name]
        used = (k >= MIN_FAIL) & (k / n <= PL_MAX)
        for i, dd in enumerate(sorted(set(d))):
            m = d == dd
            c = f"C{i}"
            pl = np.where(k[m] > 0, k[m] / n[m], np.nan)
            err = np.sqrt(np.maximum(k[m], 1)) / n[m]
            ax.errorbar(s[m][used[m]], pl[used[m]], yerr=err[used[m]], fmt="o", ms=3.5, color=c,
                        label=f"d={dd}")
            ax.errorbar(s[m][~used[m]], pl[~used[m]], yerr=err[~used[m]], fmt="o", ms=3.5, color=c,
                        mfc="none")
            xs = np.linspace(s.min(), s.max(), 60)
            ax.plot(xs, [10 ** predict(f, x, dd) for x in xs], "-", color=c, lw=0.9)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\sigma_{\mathrm{gkp}}$")
        ax.set_ylabel(r"$p_L$ per sector")
        ax.set_title(f["label"], fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="lower right")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "circuit_fits.pdf")
    plt.close(fig)

    for name, f in fits.items():
        print(f"{name}: variants chi2/dof alt {f['alt']['chi2']:.1f}/{f['alt']['dof']}, "
              f"d>=7 {f['alt_d7']['chi2']:.1f}/{f['alt_d7']['dof']}, low {f['alt_low']['chi2']:.1f}/{f['alt_low']['dof']}")
        print(f"{name}: sigma*={f['sigma_star']:.4f}, gamma={f['gamma']:.3f}, delta={f['delta']:.3f}, "
              f"chi2/dof={f['chi2']:.1f}/{f['dof']}, points={f['points']}, "
              f"sigma range {f['sigma_min']:.3f}-{f['sigma_max']:.3f}")
        for t in TARGETS:
            row = [b for b in budget if b["campaign"] == name and b["target"] == t]
            print("   ", t, "  ".join(f"d={b['d']}: {b['db_req']:.2f}+-{b['db_sys']:.2f}"
                                       f"{'' if b['sigma_in_data'] else '*'}" for b in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
