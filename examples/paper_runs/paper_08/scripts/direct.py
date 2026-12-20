"""paper_08 Sec. V: collect every direct test, recompute the recorded
predictions from the fits, write the appendix table and draw Fig. 2.

    PYTHONPATH=<lidmas>/python python direct.py LIDMAS_ROOT DIRECT_1E9_ROOT OUT_DIR
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

root, d9, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / "examples/thesis"))
import tolerance_budget as tb

R = root / "results"
TF = json.loads((R / "thesis_tolerance/budget/tolerance_fits.json").read_text())["fits"]
CF = json.loads((R / "thesis_circuit/budget/circuit_fits.json").read_text())
CF = CF.get("fits", CF)

GROUPS = [  # key, label, fit, csv files, variable column
    ("cc-hard", "Code capacity, hard", TF["budget-cc-hard"],
     [R / f"thesis_tolerance/direct-cc-hard-d{d}.csv" for d in (13, 17, 21)]
     + [d9 / "results/thesis_tolerance/direct-cc-hard-d13-1e9.csv", d9 / "results/thesis_tolerance/direct-cc-hard-d21-1e9.csv"], "sigma"),
    ("cc-analog", "Code capacity, analog", TF["budget-cc-analog"],
     [R / f"thesis_tolerance/direct-cc-analog-d{d}.csv" for d in (13, 17, 21)], "sigma"),
    ("phenom", "Phenomenological, hard", TF["budget-phenom"],
     [R / f"thesis_tolerance/direct-phenom-hard-d{d}.csv" for d in (13, 17, 21)], "sigma"),
    ("circ-analog", "Circuit level, analog", CF["circuit-budget-analog"],
     [d9 / "results/thesis_circuit/direct-circuit-analog-d13-1e8.csv", R / "thesis_circuit/direct-circuit-analog-d17.csv",
      R / "thesis_circuit/direct-circuit-analog-d21.csv"], "sigma_gkp"),
    ("circ-hard", "Circuit level, hard", CF["circuit-budget-hard"],
     [R / "thesis_circuit/direct-circuit-hard-d21.csv"], "sigma_gkp"),
]

def wilson(k, n, z=1.959963985):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

rows = []
for key, label, fit, files, col in GROUPS:
    for f in files:
        man = f.with_suffix(".json")
        h = json.loads(man.read_text()).get("campaign_hash", "")[:12] if man.exists() else ""
        for r in csv.DictReader(f.open()):
            d = int(r["d"]); s = float(r[col]); n = 2 * int(r["shots"]); k = int(r["fail_x"]) + int(r["fail_z"])
            lo, hi = wilson(k, n)
            rows.append(dict(group=key, label=label, d=d, sigma=s, db=-10 * math.log10(2 * s * s),
                             shots=int(r["shots"]), seed=int(r["seed"]), fx=int(r["fail_x"]), fz=int(r["fail_z"]),
                             pl=k / n, lo=lo, hi=hi, pred=10 ** tb.predict(fit, s, d),
                             pred_alt=10 ** tb.predict(fit["alt"], s, d), hash=h,
                             seconds=float(r.get("seconds") or r.get("cpu_seconds"))))
(out / "direct_tests.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    r["ratio"] = r["pred"] / r["pl"]; r["inside"] = r["lo"] <= r["pred"] <= r["hi"]
print(len(rows), "points; ratio range", min(r["ratio"] for r in rows), max(r["ratio"] for r in rows))
print("below interval (fit optimistic):", [(r["group"], r["d"], r["sigma"]) for r in rows if r["pred"] < r["lo"]])
print("inside:", sum(r["inside"] for r in rows), "above:", sum(r["pred"] > r["hi"] for r in rows))
print("alt below interval:", [(r["group"], r["d"], r["sigma"], round(r["pred_alt"]/r["pl"],2)) for r in rows if r["pred_alt"] < r["lo"]])
for g in [x[0] for x in GROUPS]:
    rr = [r for r in rows if r["group"] == g]
    print(g, "ratio %.2f-%.2f" % (min(r["ratio"] for r in rr), max(r["ratio"] for r in rr)), "min pL %.2e" % min(r["pl"] for r in rr),
          "hashes", sorted({r["hash"] for r in rr}), "seeds", sorted({r["seed"] for r in rr}))

def m(x):
    e = math.floor(math.log10(x)); return e, x / 10 ** e
def sci(x):
    e, a = m(x); return f"${a:.2f}\\times10^{{{e}}}$"
lines = []
for key, label, *_ in GROUPS:
    rr = [r for r in rows if r["group"] == key]
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{label}}}}}\\\\")
    prev = None
    for r in sorted(rr, key=lambda r: (r["d"] if key != "cc-hard" else (r["shots"] > 1e9, r["d"]), r["sigma"])):
        e, a = m(r["pl"]); lo, hi = r["lo"] / 10 ** e, r["hi"] / 10 ** e
        dd = str(r["d"]) if (r["d"], r["shots"]) != prev else ""
        prev = (r["d"], r["shots"])
        ns = f"$10^{{{int(round(math.log10(r['shots'])))}}}$" if abs(math.log10(r['shots']) - round(math.log10(r['shots']))) < 1e-9 else f"${r['shots']/10**math.floor(math.log10(r['shots'])):.1f}\\times10^{{{math.floor(math.log10(r['shots']))}}}$"
        lines.append(f"{dd} & {r['sigma']:.3f} & {ns} & {r['fx']}/{r['fz']} & ${a:.2f}\\,[{lo:.2f},{hi:.2f}]\\times10^{{{e}}}$ & {sci(r['pred'])} & {sci(r['pred_alt'])} & {r['ratio']:.2f} \\\\")
    lines.append("\\colrule" if key != GROUPS[-1][0] else "")
(out / "direct_table.tex").write_text("\n".join(lines) + "\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, ax = plt.subplots(figsize=(3.4, 2.75))
sty = {"cc-hard": ("o", "#1b6ca8"), "cc-analog": ("s", "#d1495b"), "phenom": ("^", "#2e8b57"),
       "circ-analog": ("D", "#8e5ea2"), "circ-hard": ("v", "#e08a00")}
for key, label, *_ in GROUPS:
    rr = [r for r in rows if r["group"] == key]; mk, c = sty[key]
    x = np.array([r["pl"] for r in rr]); y = np.array([r["ratio"] for r in rr])
    yl = y - np.array([r["pred"] / r["hi"] for r in rr]); yh = np.array([r["pred"] / r["lo"] for r in rr]) - y
    ax.errorbar(x, y, yerr=[yl, yh], fmt=mk, ms=3.2, lw=0.7, color=c, mfc=c, label=label, capsize=0)
ax.axhline(1, color="0.4", lw=0.7, ls="--")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"measured $p_L$ per sector"); ax.set_ylabel("predicted / measured")
ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
ax.minorticks_off(); ax.set_xticks([1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
ax.tick_params(direction="in", which="both")
ax.set_ylim(0.45, 9)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2, handletextpad=0.3, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(out / "direct.pdf")
