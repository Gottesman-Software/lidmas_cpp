r"""Generate the thesis Appendix A campaign tables from the campaign documents.

Reads every campaign JSON in CAMPAIGN_DIR, computes its content hash exactly as
``lidmas.campaign`` does (SHA-256 of the canonical JSON), and writes the LaTeX
for Table A.1 (surface-code memory campaigns) and Table A.2 (logical-circuit
campaigns), ready for ``\input{appendix_campaign_tables}``.

    python examples/thesis/gen_appendix_tables.py [CAMPAIGN_DIR] [OUT.tex]

Defaults: CAMPAIGN_DIR = examples/thesis/campaigns next to this script,
OUT.tex = appendix_campaign_tables.tex in the current directory.
"""
import glob
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "campaigns")
out = sys.argv[2] if len(sys.argv) > 2 else "appendix_campaign_tables.tex"
camps = []
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    with open(f) as fh:
        c = json.load(fh)
    h = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    camps.append((c, h[:12], os.path.basename(f)))


def num(x):
    s = f"{x:g}"
    return s


def shots(n):
    e = int(math.floor(math.log10(n)))
    m = n / 10 ** e
    if abs(m - round(m)) < 1e-9:
        m = int(round(m))
    return f"$10^{{{e}}}$" if m == 1 else f"${m}{{\\times}}10^{{{e}}}$"


def lst(v):
    if len(v) == 1:
        return num(v[0])
    return f"{num(v[0])}--{num(v[-1])} ({len(v)})"


def rng(r):
    a, b, s = r
    n = int(round((b - a) / s)) + 1
    return f"{num(a)}--{num(b)} ({n})"


def sweep(ph):
    p = ph["parameterization"]
    if p == "sigma":
        if "values" in ph:
            t = r"$\sigma$ " + lst(ph["values"])
        else:
            t = r"$\sigma$ " + rng(ph["range"])
        if "sigma_meas" in ph:
            t += r", $\sigma_{\mathrm{meas}}$ given"
        return t
    if p == "squeezing_db":
        return r"$s$ " + rng(ph["range"]) + " dB"
    if p == "squeezing_loss":
        g = ph["grid"]
        s = g["squeezing_db"]
        st = rng(s["range"]) if isinstance(s, dict) else lst(s)
        e = g["eta"]
        et = rng(e["range"]) if isinstance(e, dict) else lst(e)
        return rf"$s$ {st} dB, $\eta$ {et}"
    raise ValueError(p)


DEC = {"mwpm": "MWPM", "uf": "UF", "bp": "BP", "bpm": "BP+M", "gkp_lattice": "lattice"}
MODEL = {"code_capacity": "Code capacity (planar surface code)",
         "phenomenological": r"Phenomenological (planar surface code, $d$ noisy rounds $+\,1$ perfect round)",
         "circuit_level": r"Circuit level (rotated surface code, $d$ noisy rounds $+\,1$ noiseless round)"}


def dist(ds):
    if len(ds) == 1:
        return str(ds[0])
    if all(b - a == 2 for a, b in zip(ds, ds[1:])):
        return f"{ds[0]}--{ds[-1]}"
    return ", ".join(map(str, ds))


def tt(s):
    return "\\texttt{" + s.replace("-", "-\\allowbreak{}") + "}"


R = r">{\raggedright\arraybackslash}"
L = [r"% Generated from the LiDMaS+ campaign documents (examples/thesis/campaigns/) by a script that",
     r"% recomputes every campaign hash; regenerate rather than edit by hand."]
L.append(r"{\footnotesize\setlength{\tabcolsep}{2.8pt}")
L.append(r"\begin{longtable}{" + R + "p{2.2cm}" + R + "p{0.95cm}" + R + "p{1.85cm}" + R + "p{1.35cm}"
         + R + "p{0.65cm}" + R + "p{1.45cm}" + R + "p{1.9cm}}")
L.append(r"\caption{Surface-code memory campaigns of this monograph, generated from the campaign documents in "
         r"\texttt{examples/thesis/campaigns/}. $d$: a range lists every odd distance in it. Sweep: parameter, first--last value and number of values in "
         r"parentheses. Decoder: algorithm and GKP decoding (h: hard, a: analog). Engine: C++ (\texttt{lidmas\_gkp}) "
         r"or reference path. Shots are per point and sector.}")
L.append(r"\label{tab:app_campaigns}\\")
head = (r"\hline\noalign{\smallskip}" "\n"
        r"Campaign & $d$ & Sweep & Decoder & Eng. & Shots / seed & Hash \\" "\n"
        r"\noalign{\smallskip}\hline\noalign{\smallskip}")
L.append(head)
L.append(r"\endfirsthead")
L.append(r"\multicolumn{7}{l}{\emph{Table~\ref{tab:app_campaigns}, continued}}\\")
L.append(head)
L.append(r"\endhead")
order = ["code_capacity", "phenomenological", "circuit_level"]
for m in order:
    rows = [(c, h) for c, h, _ in camps if c["program"].get("noise_model") == m]
    L.append(r"\multicolumn{7}{l}{\emph{" + MODEL[m] + r"}}\\")
    for c, h in sorted(rows, key=lambda t: t[0]["name"]):
        p, d, e = c["program"], c["decoder"], c["execution"]
        dec = f"{DEC[d['name']]}, {d['mode'][0]}"
        eng = "C++" if e["engine"] == "cpp" else "ref."
        name = tt(c["name"]) + ("$^{\\ast}$" if e.get("tier") != "T2" else "")
        L.append(f"{name} & {dist(p['distances'])} & {sweep(c['physics'])} & {dec} & {eng} & "
                 f"{shots(e['shots'])} / {e['seed']} & \\texttt{{{h}}} \\\\")
    L.append(r"\noalign{\smallskip}")
L.append(r"\hline\noalign{\smallskip}")
L.append(r"\multicolumn{7}{p{11.2cm}}{$^{\ast}$\,Fidelity tier T1 (demonstration); all other campaigns are T2. "
         r"Threads: 24 for the \texttt{decoders-*} campaigns, 1 for the T1 campaign, 20 otherwise.}\\")
L.append(r"\end{longtable}")
L.append(r"}")

# logical circuits
L.append("")
L.append(r"\begin{table}[!t]")
L.append(r"\caption{Logical-circuit campaigns (IR v0.3, reference engine, decoder \texttt{gkp\_lattice}, "
         r"one thread, $10^6$ shots per point). Squeezing $s$ in dB, number of values in parentheses; extra noise: "
         r"gate width $\sigma_{\mathrm{gate}}$, homodyne width $\sigma_{\mathrm{hom}}$, transmissivity per "
         r"\texttt{wait} $\eta$.}")
L.append(r"\label{tab:app_logical}")
L.append(r"\small")
L.append(r"\begin{tabular}{" + R + "p{3.4cm}" + R + "p{2.2cm}" + R + "p{2.75cm}" + R + "p{0.8cm}" + R + "p{2.0cm}}")
L.append(r"\hline\noalign{\smallskip}")
L.append(r"Campaign & Squeezing & Extra noise & Seed & Hash \\")
L.append(r"\noalign{\smallskip}\hline\noalign{\smallskip}")
for c, h, _ in sorted(camps, key=lambda t: t[0]["name"]):
    if c["program"].get("form") != "gkp_circuit":
        continue
    ph, e = c["physics"], c["execution"]
    extra = []
    if "sigma_gate" in ph:
        extra.append(rf"$\sigma_{{\mathrm{{gate}}}}={num(ph['sigma_gate'])}$")
    if "sigma_homodyne" in ph:
        extra.append(rf"$\sigma_{{\mathrm{{hom}}}}={num(ph['sigma_homodyne'])}$")
    if "eta_wait" in ph:
        extra.append(rf"$\eta={num(ph['eta_wait'])}$")
    L.append(f"{tt(c['name'])} & {rng(ph['range'])} & {', '.join(extra) or 'none'} & {e['seed']} & "
             f"\\texttt{{{h}}} \\\\")
L.append(r"\noalign{\smallskip}\hline\noalign{\smallskip}")
L.append(r"\end{tabular}")
L.append(r"\end{table}")
with open(out, "w") as fh:
    fh.write("\n".join(L) + "\n")
print(f"{len(camps)} campaigns -> {out}")
