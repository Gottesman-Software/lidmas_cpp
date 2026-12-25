"""Analysis and figures of paper_02. Reads data/*.csv, writes data/results.json and figures/*.pdf."""
import json, math, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.colors import TwoSlopeNorm
from scipy.optimize import least_squares, brentq
from scipy.special import erfc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
                     "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = {"mwpm": "#2a78d6", "uf": "#eb6834", "bp": "#4a3aa7"}; NAME = {"mwpm": "MWPM", "uf": "UF", "bp": "BP"}; MK = {"mwpm": "o", "uf": "s", "bp": "^"}
D = [3, 5, 7, 9, 11, 13]; DC = dict(zip(D, plt.cm.viridis(np.linspace(0, .88, 6)))); DM = dict(zip(D, "osD^vP"))
RNG = np.random.default_rng(20261225); B = 4000; IDX = RNG.integers(0, 20, (B, 20)); R = {}
SP = math.sqrt(math.pi)
def psig(s):
    a = SP / (2 * math.sqrt(2) * s); return sum(erfc((4*k+1)*a) - erfc((4*k+3)*a) for k in range(40))
def conv(a, b): return a*(1-b) + b*(1-a)
def q(s, g=.005, i=.005, l=.005): return (1-l)*conv(conv(psig(s), g), i) + l/2
def ci(x, lo=2.5, hi=97.5): return [float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))]
def wil(k, n, z=1.959964):
    p = k/n; den = 1+z*z/n; c = (p+z*z/2/n)/den; h = z/den*np.sqrt((p*(1-p)+z*z/4/n)/n); return c-h, c+h

S = pd.read_csv(ROOT / "data/sweep.csv"); assert len(S) == 16200 and S.groupby(["mode", "decoder", "d", "x"]).seed.nunique().eq(20).all()
S["ler"] = S.fails / S.trials
P = {k: g.sort_values("seed").ler.values for k, g in S.groupby(["mode", "decoder", "d", "x"])}
XS = {m: np.array(sorted(S[S["mode"] == m].x.unique())) for m in ("gkp", "pauli")}
def M(m, dec, d, xs): return np.array([P[(m, dec, d, x)] for x in xs])            # (x, batch)
def boot(A): return A[:, IDX].mean(2)                                             # (x, B): same batches for every decoder, d and x
# pairing check: identical defect counts for all decoders at the same seed
pv = S[S.d <= 7].pivot_table(index=["mode", "d", "x", "seed"], columns="decoder", values="defect_mean"); R["max_defect_mismatch"] = float((pv.max(axis=1) - pv.min(axis=1)).max())

# ---- crossings (pairwise, bootstrapped) and finite-size scaling
DENSE = {"gkp": XS["gkp"][(XS["gkp"] > .4595) & (XS["gkp"] < .6005)], "pauli": XS["pauli"][(XS["pauli"] > .0845) & (XS["pauli"] < .1155)]}
def smooth_cross(x, a, b, w):
    """zero of a weighted quadratic fit to LER_d1 - LER_d2 over the dense window; NaN if there is no upward sign change inside it"""
    c = np.polyfit(x - x.mean(), a - b, 2, w=w); r = np.roots(c); r = r[np.abs(r.imag) < 1e-12].real + x.mean()
    r = [v for v in r if x[0] <= v <= x[-1] and np.polyval(np.polyder(c), v - x.mean()) < 0]; return r[0] if len(r) == 1 else np.nan
def lin_cross(x, dl):
    k = np.where((dl[:-1] > 0) & (dl[1:] <= 0))[0]; return [x[i] + (x[i+1]-x[i])*dl[i]/(dl[i]-dl[i+1]) for i in k]
R["cross"] = {}; CB = {}; CWIN = {"gkp": (.4899, .5601), "pauli": (.0899, .1126)}   # narrow enough for a quadratic
for m in ("gkp", "pauli"):
    x = DENSE[m]; x = x[(x > CWIN[m][0]) & (x < CWIN[m][1])]
    for dec in ("mwpm", "uf", "bp"):
        for d1, d2 in zip(D[:-1], D[1:]):
            if dec == "bp" and d2 > 7: continue
            A, C = M(m, dec, d1, x), M(m, dec, d2, x); w = 1/np.sqrt(A.var(1, ddof=1)/20 + C.var(1, ddof=1)/20 + 1e-12)
            est = smooth_cross(x, A.mean(1), C.mean(1), w); bA, bC = boot(A), boot(C)
            bs = np.array([smooth_cross(x, bA[:, j], bC[:, j], w) for j in range(2000)]); CB[(m, dec, d1, d2)] = bs
            lc = lin_cross(x, A.mean(1) - C.mean(1))
            R["cross"][f"{m}/{dec}/{d1}-{d2}"] = dict(est=None if np.isnan(est) else float(est), ci=ci(bs) if np.isfinite(bs).any() else None, valid=int(np.isfinite(bs).sum()), n=2000, linear=[float(v) for v in lc])
def fss(m, dec, ds, x, Y, SE, p0):
    dd = np.repeat(ds, len(x)); xx = np.tile(x, len(ds)); y = Y.ravel(); e = SE.ravel()
    def f(t): u = (xx - t[0]) * dd**(1/t[1]); return (t[2] + t[3]*u + t[4]*u*u + t[5]*u**3 - y)/e
    r = least_squares(f, p0, x_scale=[.01, .1, .01, .1, .1, .1]); return r.x, 2*r.cost, len(y) - 6
R["fss"] = {}; FSB = {}
for m, c0 in (("gkp", .53), ("pauli", .102)):
    h = {"gkp": .031, "pauli": .0101}[m]; x = DENSE[m]; x = x[np.abs(x - c0) < h]
    for dec in ("mwpm", "uf"):
        for ds in ([7, 9, 11, 13], [9, 11, 13]):
            A = np.array([M(m, dec, d, x) for d in ds]); Y = A.mean(2); SE = np.sqrt(Y*(1-Y)/2e5)
            t, chi, dof = fss(m, dec, np.array(ds, float), x, Y, SE, [c0, 1.5, .2, 1., 0., 0.])
            bs = np.array([fss(m, dec, np.array(ds, float), x, A[:, :, IDX[j]].mean(2), SE, t)[0][:2] for j in range(300)])
            FSB[(m, dec, len(ds))] = bs; R["fss"][f"{m}/{dec}/d{ds[0]}-13"] = dict(xc=float(t[0]), ci=ci(bs[:, 0]), nu=float(t[1]), nu_ci=ci(bs[:, 1]), chi2=float(chi), dof=dof, plc=float(t[2]))
R["pred_sigma_mwpm"] = {str(p): float(brentq(lambda s: q(s) - p, .3, .8)) for p in (.1030, .1031)}
for dec in ("mwpm", "uf"):   # GKP crossing predicted from the measured Pauli crossing of the same decoder and distances
    R[f"pred_from_pauli_{dec}"] = {k.split("/")[-1]: float(brentq(lambda s: q(s) - v["est"], .3, .8)) for k, v in R["cross"].items() if k.startswith(f"pauli/{dec}/")}
    R[f"pred_from_pauli_fss_{dec}"] = float(brentq(lambda s: q(s) - R["fss"][f"pauli/{dec}/d7-13"]["xc"], .3, .8))

# ---- tables: LER, distance gains, effect sizes, ranks, decoder failures
R["ler"] = {}
for (m, dec, d, x), g in S.groupby(["mode", "decoder", "d", "x"]):
    k, n = g.fails.sum(), g.trials.sum(); lo, hi = wil(k, n)
    R["ler"][f"{m}/{dec}/{d}/{x:g}"] = [k/n, lo, hi, int(k), int(n), g.dec_fails.sum()/n, float((g.seconds/g.trials*1e6).median())]
COARSE = np.array([x for x in XS["gkp"] if abs(x/.05 - round(x/.05)) < 1e-6]); R["coarse"] = COARSE.tolist()
def eff(a, b, d, xs):
    df = M("gkp", a, d, xs) - M("gkp", b, d, xs); bb = boot(df); return df.mean(1), bb
R["effect"] = {}; R["diff"] = {}
for d in D:
    for a, b in (("mwpm", "uf"), ("bp", "mwpm"), ("bp", "uf")):
        mean, bb = eff(a, b, d, COARSE); R["effect"][f"{a}-{b}/{d}"] = [float(mean.mean()), *ci(bb.mean(0))]
        for j, x in enumerate(COARSE): R["diff"][f"{a}-{b}/{d}/{x:g}"] = [float(mean[j]), *ci(bb[j])]
R["gain"] = {}
for dec in ("mwpm", "uf", "bp"):
    for d1, d2 in zip(D[:-1], D[1:]):
        for x in XS["gkp"]:
            A, C = P[("gkp", dec, d1, x)], P[("gkp", dec, d2, x)]; k = S[(S["mode"] == "gkp") & (S.decoder == dec) & (S.d == d2) & (S.x == x)].fails.sum()
            bb = A[IDX].mean(1) / np.maximum(C[IDX].mean(1), 1e-12); R["gain"][f"{dec}/{d1}-{d2}/{x:g}"] = [float(A.mean()/C.mean()) if C.mean() else None, *ci(bb), int(k)]

# ---- analytic checks
def defects(p, d, sectors): f = lambda w: (1-(1-2*p)**w)/2; return sectors*((d-1)*(d-2)*f(4) + 2*(d-1)*f(3))
rows = []
for (m, d, x), g in S[S.decoder == "mwpm"].groupby(["mode", "d", "x"]):
    mu = defects(q(x) if m == "gkp" else x, d, 2 if m == "gkp" else 1); v = g.defect_mean.values; rows.append((m, d, x, v.mean(), mu, (v.mean()-mu)/(v.std(ddof=1)/math.sqrt(20))))
DF = pd.DataFrame(rows, columns="mode d x meas pred z".split()); R["defect_check"] = dict(n=len(DF), max_rel=float((DF.meas/DF.pred-1).abs().max()), max_z=float(DF.z.abs().max()), rms_z=float(np.sqrt((DF.z**2).mean())))
ref = pd.read_csv(ROOT / "data/reference.csv"); rg = ref.groupby(["decoder", "d", "sigma"])[["trials", "fails", "invalid"]].sum().reset_index(); zz = []
for _, r in rg[rg.decoder.isin(["mwpm", "bp"])].iterrows():
    key = f"gkp/{r.decoder}/{r.d}/{r.sigma:g}"
    if key not in R["ler"]: continue
    k, n = R["ler"][key][3:5]; p = (k + r.fails)/(n + r.trials)
    if k + r.fails >= 20: zz.append((r.decoder, r.d, r.sigma, k/n, r.fails/r.trials, (k/n - r.fails/r.trials)/math.sqrt(p*(1-p)*(1/n + 1/r.trials))))
Z = pd.DataFrame(zz, columns="dec d sigma eng ref z".split()); R["ref_check"] = {dd: dict(n=len(g), max_z=float(g.z.abs().max()), rms_z=float(np.sqrt((g.z**2).mean()))) for dd, g in Z.groupby("dec")}
R["reference"] = {f"{r.decoder}/{r.d}/{r.sigma:g}": [r.fails/r.trials, *map(float, wil(r.fails, r.trials)), int(r.trials), r.invalid/r.trials] for _, r in rg.iterrows()}

# ---- ties: weight check (independent of the tie rule), exact bounds, tie-rule spread
T2 = pd.read_csv(ROOT / "data/ties.csv"); R["ties"] = {}; tz = []; inb = []; RT = {}
for (d, s_), g in T2.groupby(["d", "sigma"]):
    e = S[(S["mode"] == "gkp") & (S.decoder == "mwpm") & (S.d == d) & (np.abs(S.x - s_) < 1e-6)]; N = g.trials.sum(); RT[(d, s_)] = g.sort_values("seed").rnd.values/10000
    z_ = (e.weight_mean.mean() - g.weight.mean())/math.sqrt(e.weight_mean.var()/20 + g.weight.var()/20); tz.append(z_)
    k = f"mwpm/{d}/{s_:g}"; rf = R["reference"].get(k, [None])[0]; en = R["ler"]["gkp/"+k][0]; lo, hi, rn = (float(g[c].sum()/N) for c in ("lo", "hi", "rnd"))
    R["ties"][f"{d}/{s_:g}"] = dict(lo=lo, hi=hi, rnd=rn, eng=en, ref=rf, uf=R["ler"][f"gkp/uf/{d}/{s_:g}"][0], tie_frac=float(g.ties.sum()/N/2), weight_eng=float(e.weight_mean.mean()), weight_ref=float(g.weight.mean()), z=float(z_))
    if en*N > 50: inb.append(lo < en < hi and (rf is None or lo < rf < hi))
R["tie_check"] = dict(n=len(tz), rms_z=float(np.sqrt(np.mean(np.square(tz)))), max_z=float(np.max(np.abs(tz))), max_rel_weight=float(max(abs(v["weight_eng"]/v["weight_ref"]-1) for v in R["ties"].values())), in_bounds=int(sum(inb)), n_bounds=len(inb))
xt = np.array([.5, .51, .52, .53, .54, .55]); R["cross_rnd"] = {}
for d1, d2 in zip(D[:-1], D[1:]):
    A, C = (np.array([RT[(d, x)] for x in xt]) for d in (d1, d2)); w = 1/np.sqrt(A.var(1, ddof=1)/20 + C.var(1, ddof=1)/20); bs = np.array([smooth_cross(xt, A[:, IDX[j]].mean(1), C[:, IDX[j]].mean(1), w) for j in range(1000)])
    est = smooth_cross(xt, A.mean(1), C.mean(1), w); R["cross_rnd"][f"{d1}-{d2}"] = dict(est=None if np.isnan(est) else float(est), ci=ci(bs), valid=int(np.isfinite(bs).sum()))

# ---- figures from the sweep
def save(f, n): f.savefig(FIG / f"{n}.pdf"); plt.close(f)
def curves(ax, m, dec, xs, ds=D, band=True):
    for d in ds:
        v = np.array([R["ler"][f"{m}/{dec}/{d}/{x:g}"][:3] for x in xs]); ok = v[:, 0] > 0
        ax.plot(xs[ok], v[ok, 0], color=DC[d], marker=DM[d], ms=3, label=f"$d={d}$")
        if band: ax.fill_between(xs[ok], v[ok, 1], v[ok, 2], color=DC[d], alpha=.22, lw=0)
f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for a, dec, t in zip(ax[:2], ("mwpm", "uf"), "ab"):
    curves(a, "pauli", dec, XS["pauli"]); a.set_yscale("log"); a.set_title(f"({t}) {NAME[dec]}", loc="left", fontsize=8); a.set_xlabel("physical error rate $p$"); a.axvline(.103, color="#777", ls=":", lw=1)
ax[0].set_ylabel("LER"); ax[0].legend(fontsize=6.5)
mid = [math.sqrt(a*b) for a, b in zip(D[:-1], D[1:])]
for dec, off in (("mwpm", -.08), ("uf", .08)):
    c = [R["cross"][f"pauli/{dec}/{a}-{b}"] for a, b in zip(D[:-1], D[1:])]; y = np.array([v["est"] for v in c]); e = np.abs(np.array([v["ci"] for v in c]).T - y)
    ax[2].errorbar(np.arange(5)+off, y, e, fmt=MK[dec], color=COL[dec], ms=4, capsize=2, label=NAME[dec])
ax[2].axhline(.103, color="#777", ls=":", lw=1); ax[2].text(-.35, .1032, "0.103", ha="left", va="bottom", fontsize=6.5, color="#555"); ax[2].set_xticks(range(5), [f"{a}/{b}" for a, b in zip(D[:-1], D[1:])])
ax[2].set_xlabel("distance pair"); ax[2].set_ylabel("crossing $p^\\star$"); ax[2].set_title("(c) Pairwise crossings", loc="left", fontsize=8); lo_, hi_ = ax[2].get_ylim(); ax[2].set_ylim(lo_ - .3*(hi_-lo_), hi_); ax[2].legend(loc="lower center", ncol=2, fontsize=6.5); f.tight_layout(); save(f, "figure_pauli_benchmark")

f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for a, dec, t in zip(ax, ("mwpm", "uf"), "ab"):
    curves(a, "gkp", dec, DENSE["gkp"]); a.set_xlabel("displacement width $\\sigma$"); a.set_title(f"({t}) {NAME[dec]}", loc="left", fontsize=8)
    xc = R["fss"][f"gkp/{dec}/d7-13"]["xc"]; a.axvline(xc, color="#777", ls=":", lw=1); a.text(xc-.002, .56, f"$\\sigma_c={xc:.4f}$", ha="right", fontsize=7, color="#444")
ax[0].set_ylabel("LER"); ax[0].legend(loc="upper left", fontsize=7, bbox_to_anchor=(0, .92)); f.tight_layout(); save(f, "figure_critical_window_zoom")

f, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for a, dec, t in zip(ax, ("mwpm", "uf"), "ab"):
    prs = list(zip(D[:-1], D[1:])); v = a.violinplot([CB[("gkp", dec, *p)][np.isfinite(CB[("gkp", dec, *p)])] for p in prs], positions=range(5), widths=.75, showextrema=False)
    for b in v["bodies"]: b.set_facecolor(COL[dec]); b.set_alpha(.35)
    c = [R["cross"][f"gkp/{dec}/{p[0]}-{p[1]}"] for p in prs]; y = np.array([q_["est"] for q_ in c]); a.errorbar(range(5), y, np.abs(np.array([q_["ci"] for q_ in c]).T - y), fmt="o", ms=3.5, color=COL[dec], capsize=2, label="GKP crossing")
    a.plot(range(5), [R[f"pred_from_pauli_{dec}"][f"{p[0]}-{p[1]}"] for p in prs], "x", color="#222", ms=5, label="predicted from the Pauli crossing"); a.axhline(R["pred_sigma_mwpm"]["0.103"], color="#777", ls=":", lw=1, label="$q(\\sigma)=0.103$")
    a.set_xticks(range(5), [f"{p[0]}/{p[1]}" for p in prs]); a.set_xlabel("distance pair"); a.set_title(f"({t}) {NAME[dec]}", loc="left", fontsize=8); a.legend(fontsize=6.5, loc="lower right")
lo_, hi_ = ax[0].get_ylim(); ax[0].set_ylim(lo_ - .35*(hi_-lo_), hi_); ax[0].set_ylabel("crossing $\\sigma^\\star$"); f.tight_layout(); save(f, "figure_crossing_bootstrap")

GX = np.array([.1, .2, .3, .35, .4, .45, .47, .49, .5, .51, .52, .53, .54, .55, .56, .58, .6]); GX = np.array([x for x in GX if x in XS["gkp"]])
f, ax = plt.subplots(3, 1, figsize=(7.2, 4.6), height_ratios=[5, 5, 2], sharex=True)
for a, dec in zip(ax, ("mwpm", "uf", "bp")):
    prs = [p for p in zip(D[:-1], D[1:]) if dec != "bp" or p[1] <= 7]; Q = np.full((len(prs), len(GX)), np.nan)
    for i, p in enumerate(prs):
        for j, x in enumerate(GX):
            r = R["gain"][f"{dec}/{p[0]}-{p[1]}/{x:g}"]
            if r[3] >= 10: Q[i, j] = r[0]
            a.text(j, i, "<10" if r[3] < 10 else (f"{r[0]:.2f}" if r[0] < 10 else f"{r[0]:.0f}"), ha="center", va="center", fontsize=5.6, color="#888" if r[3] < 10 else ("white" if abs(np.log10(r[0])) > .55 else "#222"))
    im = a.imshow(np.log10(Q), cmap="RdBu", norm=TwoSlopeNorm(0, -1, 1), aspect="auto"); a.set_facecolor("#eeeeec"); a.grid(False); a.set_yticks(range(len(prs)), [f"{p[0]}→{p[1]}" for p in prs]); a.set_ylabel(NAME[dec])
ax[2].set_xticks(range(len(GX)), [f"{x:g}" for x in GX]); ax[2].set_xlabel("$\\sigma$"); cb = f.colorbar(im, ax=ax, shrink=.8, pad=.015, ticks=[-1, 0, 1]); cb.ax.set_yticklabels(["0.1", "1", "10"]); cb.set_label("distance gain LER($d_1$)/LER($d_2$)"); save(f, "figure_distance_gain_heatmap")

f, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, d, t in zip(ax, (5, 7), "ab"):
    for dec in ("mwpm", "uf", "bp"):
        r = np.array([[R["ler"][f"gkp/{dec}/{d}/{x:g}"][i] for i in (6, 0)] for x in COARSE]); a.plot(r[:, 0], r[:, 1], color=COL[dec], marker=MK[dec], ms=3.5, label=NAME[dec])
        for x, (u, v) in zip(COARSE, r):
            if round(x, 2) in ((.05, .5) if dec == "bp" else (.4, .5)): a.annotate(f"{x:g}", (u, v), xytext=(4, -7), textcoords="offset points", fontsize=5.8, color="#555")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([20, 50, 100, 200] if d == 5 else [50, 100, 200, 500]); a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d")); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xlabel("single-thread time per trial (µs)"); a.set_title(f"({t}) $d={d}$, labels give $\\sigma$", loc="left", fontsize=8)
ax[0].set_ylabel("LER"); ax[0].legend(loc="lower right"); f.tight_layout(); save(f, "figure_decoder_pareto")

f, ax = plt.subplots(1, 2, figsize=(7.2, 2.6)); R["rank"] = {}
for dec in ("mwpm", "uf", "bp"):
    bl = {e: boot(M("gkp", e, 5, COARSE)) for e in COL}; rk = 1 + sum((bl[e] < bl[dec]).astype(float) + .5*(bl[e] == bl[dec]) for e in COL if e != dec); lo, hi = np.percentile(rk, [2.5, 97.5], axis=1)
    R["rank"][dec] = [[float(a), float(b), float(c)] for a, b, c in zip(rk.mean(1), lo, hi)]; ax[0].fill_between(COARSE, lo, hi, color=COL[dec], alpha=.18, lw=0); ax[0].plot(COARSE, rk.mean(1), color=COL[dec], marker=MK[dec], ms=3.5, label=NAME[dec])
ax[0].invert_yaxis(); ax[0].set_yticks([1, 2, 3]); ax[0].set_xlabel("$\\sigma$"); ax[0].set_ylabel("rank"); ax[0].legend(loc="center", bbox_to_anchor=(.5, .27), ncol=3); ax[0].set_title("(a) Rank at $d=5$", loc="left", fontsize=8)
for d in D:
    v = np.array([R["diff"][f"mwpm-uf/{d}/{x:g}"] for x in COARSE]); ax[1].errorbar(COARSE, v[:, 0], np.abs(v[:, 1:].T - v[:, 0]), color=DC[d], marker=DM[d], ms=3, lw=1, capsize=1.5, label=f"$d={d}$")
ax[1].axhline(0, color="#777", lw=.8); ax[1].set_xlabel("$\\sigma$"); ax[1].set_ylabel("LER(MWPM) − LER(UF)"); ax[1].legend(fontsize=6.5); ax[1].set_title("(b) Paired difference", loc="left", fontsize=8); f.tight_layout(); save(f, "figure_rank_stability")

f, ax = plt.subplots(figsize=(3.5, 2.7)); K = ["mwpm", "uf", "bp"]; Q = np.zeros((3, 3))
for i, a in enumerate(K):
    for j, b in enumerate(K):
        if i == j: ax.text(j, i, "0", ha="center", va="center"); continue
        m_, bb = eff(a, b, 5, COARSE); Q[i, j] = m_.mean(); lo, hi = ci(bb.mean(0)); dg = 5 if {a, b} == {"mwpm", "uf"} else 3
        ax.text(j, i, f"{m_.mean():+.{dg}f}\n[{lo:+.{dg}f},\n{hi:+.{dg}f}]", ha="center", va="center", fontsize=6.3, color="white" if abs(Q[i, j]) > .3 else "#222")
im = ax.imshow(Q, cmap="RdBu_r", vmin=-.5, vmax=.5); ax.grid(False); ax.set_xticks(range(3), [NAME[k] for k in K]); ax.set_yticks(range(3), [NAME[k] for k in K]); ax.set_xlabel("column decoder"); ax.set_ylabel("row decoder"); f.colorbar(im, label="mean LER difference (row − column)"); save(f, "figure_effect_size_heatmap")

# ---- system-model figure
f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), width_ratios=[1, 1.15, 1.1]); a = ax[0]; a.grid(False); a.axis("off"); a.set_aspect("equal"); d = 3
h = [(2*x, 2*y) for y in range(d) for x in range(d)]; v = [(2*x+1, 2*y+1) for y in range(d-1) for x in range(d-1)]
for x in range(d-1):
    for y in range(d): a.plot([2*x, 2*x+2], [2*y, 2*y], color="#bbb", lw=1, zorder=0); a.plot(2*x+1, 2*y, "s", color="#2a78d6", ms=7); a.plot([2*x+1]*2, [max(0, 2*y-1), min(2*d-2, 2*y+1)], color="#bbb", lw=1, zorder=0)
for x in range(d):
    for y in range(d-1): a.plot(2*x, 2*y+1, "D", color="#eb6834", ms=6); a.plot([2*x]*2, [2*y, 2*y+2], color="#e0c8b8", lw=.8, zorder=0); a.plot([max(0, 2*x-1), min(2*d-2, 2*x+1)], [2*y+1]*2, color="#e0c8b8", lw=.8, zorder=0)
a.plot(*zip(*(h+v)), "o", color="white", mec="#222", ms=7, ls=""); a.plot([0, 2, 4], [2, 2, 2], "o", color="#222", ms=7, ls=""); a.set_title("(a) Planar code, $d=3$", loc="left", fontsize=8); a.set_ylim(-1.7, 4.5); a.set_xlim(-.7, 5)
for i, (mk, c, l) in enumerate((("o", "white", "data"), ("s", "#2a78d6", "$X$ check"), ("D", "#eb6834", "$Z$ check"))): a.plot(-.4+1.75*i, -1.2, mk, color=c, mec="#222" if i == 0 else c, ms=5); a.text(-.15+1.75*i, -1.2, l, va="center", fontsize=6.3)
a = ax[1]; u = np.linspace(-1.75, 1.75, 800); s0 = .5; g = np.exp(-(u*SP)**2/2/s0**2)/math.sqrt(2*math.pi)/s0; a.plot(u, g, color="#222"); odd = (np.abs(np.rint(u)).astype(int) % 2) == 1
a.fill_between(u, 0, g, where=~odd, color="#2a78d6", alpha=.25, lw=0, label="even: no flip"); a.fill_between(u, 0, g, where=odd, color="#eb6834", alpha=.75, lw=0, label="odd: flip"); a.set_xlabel("displacement $/\\sqrt{\\pi}$"); a.set_yticks([]); a.set_title("(b) Digitization, $\\sigma=0.5$", loc="left", fontsize=8); a.legend(fontsize=6.3, loc="upper right"); a.set_ylim(0, 1.05)
a = ax[2]; u = np.linspace(.05, .65, 200); a.plot(u, [q(s) for s in u], color="#222", label="Eq. (1)"); a.plot(u, [psig(s) for s in u], color="#777", ls="--", lw=1, label="displacement only"); fl = ref.groupby("sigma").flip.mean(); a.plot(fl.index, fl.values, "o", ms=3.5, color="#1baf7a", label="sampled"); a.axhline(.103, color="#777", ls=":", lw=1); a.set_xlabel("$\\sigma$"); a.set_ylabel("flip probability per sector"); a.set_title("(c) Effective flip rate", loc="left", fontsize=8); a.legend(fontsize=6.3); f.tight_layout(); save(f, "figure_system_model")

if True:  # ablation, convergence and threading blocks
    # ablation
    A = pd.read_csv(ROOT / "data/ablation.csv"); assert len(A) == 1800; A["ler"] = A.fails/A.trials; A["ch"] = A.block.str[9:]; R["abl"] = {}
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.6)); CH = {"gate": ("#1baf7a", "o"), "idle": ("#e0a500", "s"), "loss": ("#e34948", "^")}
    for a, dec, t in zip(ax, ("mwpm", "uf"), "ab"):
        for c, (col, mk) in CH.items():
            for sg in (.4, .5):
                g = A[(A.decoder == dec) & (A.ch == c) & (A.x == sg)].pivot(index=c, columns="seed", values="ler"); y = g.values; se = y.std(1, ddof=1)/math.sqrt(20)
                if sg == .5: a.errorbar(g.index, y.mean(1), 1.96*se, color=col, marker=mk, ms=3.5, capsize=2, label=c, lw=1)
        a.set_xlabel("strength of the varied channel"); a.set_title(f"({t}) {NAME[dec]}, $\\sigma=0.50$, $d=5$", loc="left", fontsize=8)
    ax[0].set_ylabel("LER"); ax[0].legend(); f.tight_layout(); save(f, "figure_noise_ablation")
    for (dec, c, sg), g in A.groupby(["decoder", "ch", "x"]):
        y = g.pivot(index=c, columns="seed", values="ler"); sl = lambda Y: np.polyfit(y.index.values, Y, 1)[0]; est = sl(y.values.mean(1)); bs = sl(y.values[:, IDX[:2000]].mean(2))
        xw = np.array([x for x in XS["gkp"] if (.345 < x < .485 if sg == .4 else .445 < x < .555)]); qx = np.array([q(v) for v in xw]) - q(sg); lg = lambda p_: np.log(p_/(1-p_))
        e = 1e-5; dq = (q(sg, **{c[0]: .005+e}) - q(sg, **{c[0]: .005-e}))/2/e; qa = np.array([q(sg, **{c[0]: v}) for v in y.index]) - q(sg); L0 = M("gkp", dec, 5, xw); n_ = L0.shape[1]*1e4
        def prd(m_): w_ = np.sqrt(n_*m_*(1-m_)); return sl(1/(1+np.exp(-np.polyval(np.polyfit(qx, lg(m_), 3, w=w_), qa))))   # slope expected from the sigma sweep alone, through q
        bp_ = np.array([prd(L0[:, IDX[j]].mean(1)) for j in range(1000)])
        R["abl"][f"{dec}/{c}/{sg:g}"] = dict(slope=float(est), ci=ci(bs), pred=float(prd(L0.mean(1))), pred_ci=ci(bp_), z=float((est-prd(L0.mean(1)))/math.hypot(bs.std(), bp_.std())), dqde=float(dq))
    # matched flip probability: two different channel settings with nearly the same q must give the same LER (no fit involved)
    R["matched"] = {}; mz = []
    for dec in ("mwpm", "uf", "bp"):
        for sg in (.4, .5):
            G = {(c, v): g for c in CH for v, g in A[(A.decoder == dec) & (A.ch == c) & (A.x == sg)].groupby(c)}
            for (c1, v1), (c2, v2) in ((("gate", .0025), ("loss", 0.)), (("idle", .0025), ("loss", 0.)), (("gate", .0075), ("loss", .01)), (("idle", .0075), ("loss", .01))):
                a_, b_ = G[(c1, v1)], G[(c2, v2)]; l1, l2 = a_.fails.sum()/a_.trials.sum(), b_.fails.sum()/b_.trials.sum(); pz = (l1+l2)/2; z_ = (l1-l2)/math.sqrt(2*pz*(1-pz)/4e5)
                R["matched"][f"{dec}/{sg:g}/{c1}{v1:g}-{c2}{v2:g}"] = [q(sg, **{c1[0]: v1}), q(sg, **{c2[0]: v2}), float(l1), float(l2), float(z_)]; mz.append(z_)
    R["matched_check"] = dict(n=len(mz), rms_z=float(np.sqrt(np.mean(np.square(mz)))), max_z=float(np.max(np.abs(mz))), max_dq=float(max(abs(v[0]-v[1]) for v in R["matched"].values())))
    # convergence
    C = pd.read_csv(ROOT / "data/convergence.csv"); assert len(C) == 200; C["ler"] = C.fails/C.trials; R["conv"] = {}
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5)); a = ax[0]
    for m, mk, cc in (("pauli", "s", "#eb6834"), ("gkp", "o", "#2a78d6")): g = DF[DF["mode"] == m]; a.plot(g.pred, g.meas/g.pred-1, mk, ms=2.5, color=cc, label={"pauli": "Pauli", "gkp": "native GKP"}[m], alpha=.7, mew=0)
    a.set_xscale("log"); a.axhline(0, color="#777", lw=.8); a.set_xlabel("predicted mean defect count"); a.set_ylabel("measured/predicted − 1"); a.legend(fontsize=6.5); a.set_title("(a) Defect density", loc="left", fontsize=8); a.set_ylim(-.02, .02)
    a = ax[1]; tv = [R["ties"][f"{d}/0.5"] for d in D]; rn = np.array([v["rnd"] for v in tv])
    a.fill_between(D, np.array([v["lo"] for v in tv])/rn, np.array([v["hi"] for v in tv])/rn, color="#2a78d6", alpha=.13, lw=0, label="bounds, any tie rule"); a.axhline(1, color="#777", lw=.8)
    for key, lab, mk, c in (("eng", "MWPM, LiDMaS+", "o", "#2a78d6"), ("ref", "MWPM, PyMatching", "D", "#1baf7a"), ("uf", "UF", "s", "#eb6834")): a.plot(D, np.array([v[key] for v in tv])/rn, marker=mk, ms=3.5, lw=1, color=c, label=lab)
    a.set_xticks(D); a.set_ylim(.4, 2.25); a.set_xlabel("$d$"); a.set_ylabel("LER / LER(random ties)"); a.legend(fontsize=6, loc="upper right"); a.set_title("(b) Tie rule, $\\sigma=0.50$", loc="left", fontsize=8)
    a = ax[2]
    for dec in ("mwpm", "uf"):
        g = C[C.decoder == dec].groupby("trials").ler; a.plot(g.std().index, g.std().values, MK[dec], ms=4, color=COL[dec], label=NAME[dec])
        for n in g.groups: R["conv"][f"{dec}/{n}"] = [float(g.mean()[n]), float(g.std()[n]), float(g.min()[n]), float(g.max()[n])]
    n = np.geomspace(800, 1.3e5, 50); p = R["ler"]["gkp/mwpm/5/0.5"][0]; a.plot(n, np.sqrt(p*(1-p)/n), color="#777", lw=1, label="binomial"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("trials per point"); a.set_ylabel("s.d. of LER, 20 runs"); a.legend(fontsize=6.5); a.set_title("(c) Convergence", loc="left", fontsize=8); f.tight_layout(); save(f, "figure_validation")
    # threading
    T = pd.read_csv(ROOT / "data/threading.csv"); R["thr"] = {}; f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a, m, t in zip(ax[:2], ("pauli", "gkp"), "ab"):
        g = T[(T.kind == "agree") & (T["mode"] == m)].pivot(index="x", columns="threads", values="ler"); N = 100000
        for thr, col, off in ((4, "#2a78d6", -1), (8, "#eb6834", 1)):
            dl = g[thr]-g[1]; se = np.sqrt((g[thr]*(1-g[thr]) + g[1]*(1-g[1]))/N); xo = off*.06*(g.index[1]-g.index[0]); a.errorbar(g.index+xo, dl*1e3, 1.96*se*1e3, fmt="o", ms=3, color=col, capsize=1.5, label=f"{thr} threads")
            z = dl/se; R["thr"][f"agree/{m}/{thr}"] = dict(n=len(g), mean_abs=float(dl.abs().mean()), max_abs=float(dl.abs().max()), max_z=float(z.abs().max()), chi2=float((z**2).sum()), out95=int((z.abs() > 1.96).sum()), max_equiv=float((dl.abs()+1.645*se).max()), corr=float(g[thr].corr(g[1])))
        a.axhline(0, color="#777", lw=.8); a.set_xlabel("$p$" if m == "pauli" else "$\\sigma$"); a.set_title(f"({t}) {'Pauli' if m == 'pauli' else 'Native GKP'}, $d=5$", loc="left", fontsize=8)
    ax[0].set_ylabel("ΔLER (threaded − serial), $10^{-3}$"); ax[0].legend(fontsize=6.5); a = ax[2]
    for (m, d), g in T[T.kind == "time"].groupby(["mode", "d"]):
        w = g.pivot(index="rep", columns="threads", values="seconds").values; est = np.median(w[:, :1]/w, 0); ix = RNG.integers(0, 10, (B, 10)); bs = np.median((w[:, :1]/w)[ix], 1); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        R["thr"][f"speed/{m}/{d}"] = dict(serial=float(np.median(w[:, 0])), speedup=est.tolist(), lo=lo.tolist(), hi=hi.tolist()); a.errorbar([1, 2, 4, 8], est, [est-lo, hi-est], marker={"pauli": "s", "gkp": "o"}[m], ls={5: "--", 9: "-"}[d], color={"pauli": "#eb6834", "gkp": "#2a78d6"}[m], ms=3.5, capsize=2, lw=1.1, label=f"{'Pauli' if m == 'pauli' else 'GKP'}, $d={d}$")
    a.plot([1, 8], [1, 8], color="#777", ls=":", lw=1); a.set_xticks([1, 2, 4, 8]); a.set_xlabel("threads"); a.set_ylabel("speedup"); a.legend(fontsize=6.3); a.set_title("(c) Speedup", loc="left", fontsize=8); f.tight_layout(); save(f, "figure_threading_fidelity")
    g = T[T.kind == "decoder"]; R["dec_time"] = {f"{m}/{d}": [float(v.seconds.div(v.trials*13).median()*1e6), float(v.seconds.div(v.trials*13).quantile(.25)*1e6), float(v.seconds.div(v.trials*13).quantile(.75)*1e6)] for (m, d), v in g.groupby(["mode", "d"])}; R["load"] = [float(T.loadavg.min()), float(T.loadavg.max())]
json.dump(R, open(ROOT / "data/results.json", "w"), indent=1)
print("written")
