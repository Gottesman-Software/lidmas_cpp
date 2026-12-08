"""Box-and-arrow diagrams for the thesis: Fig. 4.1 (architecture) and Fig. 9.1 (LLM4QEC loop).

    python examples/thesis/thesis_diagrams.py OUT_DIR

Writes architecture.pdf and llm4qec_loop.pdf. thesis_figures.py imports both
functions, so running that script also regenerates them.
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

RC = {"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif"}

INK, GREY, LIGHT = "#1f1f1f", "#555555", "#9a9a9a"
BLUE, BLUE_F = "#2b5c8a", "#eef3fa"
REF, REF_F = "#5a5a5a", "#f3f3f3"
PURP, PURP_F = "#6b3f8f", "#f3ecf8"
RED, RED_F = "#a03030", "#fdeeee"
GREEN, GREEN_F = "#2a7a2a", "#eaf5ea"
AMB, AMB_F = "#b07a1a", "#fff6e5"


def rbox(ax, x, y, w, h, fc, ec, lw=0.9, r=0.10, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z))


def label(ax, x, y, s, fs=7.5, c=INK, w="normal", ha="center", va="center", st="normal", z=5, **kw):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, style=st, zorder=z, **kw)


def arr(ax, p, q, c=INK, lw=0.9, style="-|>", rad=0.0, ls="-", ms=8, z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def poly_arrow(ax, pts, c=INK, lw=0.9, ms=8, ls="-", z=4):
    """Orthogonal path through pts, arrow head at the end."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    arr(ax, pts[-2], pts[-1], c=c, lw=lw, ms=ms, ls=ls, z=z)


def chevron(ax, x, y, w, h, fc, ec, first=False, tip=0.22):
    pts = [(x, y), (x + w - tip, y), (x + w, y + h / 2), (x + w - tip, y + h), (x, y + h)]
    if not first:
        pts.append((x + tip, y + h / 2))
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=0.8, zorder=2))


# ---------------------------------------------------------------------------
# Fig. 4.1


@plt.rc_context(RC)
def architecture(out: Path) -> None:
    W, H = 14.0, 16.0
    fig = plt.figure(figsize=(5.6, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ty, th = 11.9, 3.95  # top row

    # ---- campaign document -------------------------------------------------
    cx, cw = 0.15, 3.95
    fold = 0.42
    ax.add_patch(Polygon([(cx, ty), (cx + cw, ty), (cx + cw, ty + th - fold), (cx + cw - fold, ty + th),
                          (cx, ty + th)], closed=True, fc=AMB_F, ec=AMB, lw=0.9, zorder=1))
    ax.add_patch(Polygon([(cx + cw - fold, ty + th), (cx + cw - fold, ty + th - fold), (cx + cw, ty + th - fold)],
                         closed=True, fc="#f0dcb4", ec=AMB, lw=0.9, zorder=2))
    label(ax, cx + 0.2, ty + th - 0.33, "Campaign", fs=8.5, w="bold", ha="left")
    label(ax, cx + 0.2, ty + th - 0.72, "one JSON file, IR v0.1–v0.3", fs=6.2, c=GREY, ha="left")
    blocks = [("Program", "code, $d$, rounds"), ("Physics", r"$\sigma$, dB or squeezing"),
              ("Decoder", "hard | analog, algo"), ("Execution", "engine, shots, seed"),
              ("Record", "output, conventions")]
    for i, (k, v) in enumerate(blocks):
        y = ty + th - 1.32 - i * 0.5
        ax.add_patch(Rectangle((cx + 0.15, y - 0.21), cw - 0.3, 0.42, fc="white", ec="#e2c58f", lw=0.6, zorder=2))
        label(ax, cx + 0.25, y, k, fs=5.9, w="bold", ha="left", c="#7a5410")
        label(ax, cx + 1.5, y, v, fs=5.6, ha="left")

    # ---- front end ---------------------------------------------------------
    fx, fw = 4.45, 5.35
    rbox(ax, fx, ty, fw, th, BLUE_F, BLUE)
    label(ax, fx + fw / 2, ty + th - 0.33, "Front end (Ch. 5)", fs=8.5, w="bold")
    label(ax, fx + fw / 2, ty + th - 0.72, "validate before anything runs", fs=6.2, c=GREY)
    steps = [("Structure", "fields,\ntypes"), ("Semantics", "physics,\nlogic"),
             ("Policy", "tier min.\nshots"), ("Compile", "plan,\nhash")]
    sw = 1.4
    for i, (t, b) in enumerate(steps):
        x = fx + 0.1 + i * (sw - 0.08)
        last = i == 3
        chevron(ax, x, ty + 1.85, sw, 0.78, "#dfe9f5" if last else "white", BLUE, first=i == 0, tip=0.2)
        label(ax, x + sw / 2 + 0.05, ty + 2.24, t, fs=5.0, w="bold")
        label(ax, x + sw / 2 + 0.05, ty + 1.42, b, fs=5.4, c=GREY, linespacing=1.15)
    label(ax, fx + fw / 2, ty + 0.72, "errors name the field, e.g.", fs=5.8, c=RED)
    label(ax, fx + fw / 2, ty + 0.38, "$.program.distances[0]: distance must be >= 3", fs=5.3, c=RED,
          family="monospace")

    # ---- LLM4QEC agent -------------------------------------------------------
    ax_, aw = 11.0, 2.85
    rbox(ax, ax_, ty + 1.1, aw, th - 1.1, PURP_F, PURP)
    label(ax, ax_ + aw / 2, ty + th - 0.33, "LLM4QEC agent", fs=8.0, w="bold")
    label(ax, ax_ + aw / 2, ty + th - 0.72, "(Ch. 9)", fs=6.2, c=GREY)
    label(ax, ax_ + aw / 2, ty + 2.05, "proposes campaigns\nin the same IR;\nsees data, never\nverdicts", fs=6.1,
          linespacing=1.25)
    arr(ax, (cx + cw, ty + 2.24), (fx, ty + 2.24))
    arr(ax, (ax_, ty + 3.2), (fx + fw, ty + 3.2), c=PURP)
    label(ax, (fx + fw + ax_) / 2, ty + 3.48, "propose", fs=5.9, c=PURP)
    arr(ax, (fx + fw, ty + 1.75), (ax_, ty + 1.75), c=RED)
    label(ax, (fx + fw + ax_) / 2, ty + 2.03, "reject", fs=5.9, c=RED)

    # ---- two paths x three layers ------------------------------------------
    lx, lw_ = 0.15, 1.4
    rx, rw = 1.7, 4.75
    gx, gw = 6.62, 0.9
    ox, ow = 7.7, 5.65
    dx = 13.78          # data line back to the agent
    hy = 10.95          # column headers
    cmp_x = fx + fw - 0.8
    poly_arrow(ax, [(cmp_x, ty), (cmp_x, 11.45), (rx + rw / 2, 11.45), (rx + rw / 2, hy + 0.3)], ms=7)
    poly_arrow(ax, [(cmp_x, 11.45), (ox + ow / 2, 11.45), (ox + ow / 2, hy + 0.3)], ms=7)
    label(ax, 5.95, 11.62, "run plan: points, engine call, output path, hash", fs=5.9,
          bbox=dict(fc="white", ec="none", pad=0.3))
    label(ax, rx + rw / 2, hy, "Reference path", fs=8.0, w="bold", c=REF)
    label(ax, rx + rw / 2, hy - 0.38, "Python: lidmas.gkp_reference, gkp_circuit", fs=5.9, c=GREY)
    label(ax, ox + ow / 2, hy, "Optimized path", fs=8.0, w="bold", c=BLUE)
    label(ax, ox + ow / 2, hy - 0.38, "C++: lidmas_gkp with OpenMP and MPI", fs=5.9, c=GREY)

    layers = [
        ("Physical\nlayer", "Ch. 6",
         "code capacity, phenomenological,\ncircuit level\nGaussian shifts → GKP rounding:\nbit flips + analog residuals",
         "the same three noise models\ncircuit level: exact widths from\ncovariance propagation\nbit flips + analog residuals"),
        ("Decoding\nlayer", "Ch. 7",
         "codes from $H_X$, $H_Z$, checked\n→ sector graphs\nexact MWPM (PyMatching)\nhard | analog weights",
         "the same sector graphs\nMWPM (sparse blossom), union-find,\nBP, BP + matching\nanalog weights updated in place"),
        ("Runtime", "Ch. 8",
         "vectorized NumPy\none process\nits own random streams",
         "blocks of 1024 shots, seeded by identity\nOpenMP threads × MPI ranks\ninteger sum of failure counts"),
    ]
    lh, gap, y0 = 2.2, 0.3, 10.2
    ys = [y0 - (i + 1) * lh - i * gap for i in range(3)]
    for (name, chap, rt, ot), y in zip(layers, ys):
        rbox(ax, lx, y, lw_, lh, "#fafafa", LIGHT, lw=0.7)
        label(ax, lx + lw_ / 2, y + lh / 2 + 0.25, name, fs=6.6, w="bold", linespacing=1.1)
        label(ax, lx + lw_ / 2, y + 0.4, chap, fs=6.0, c=GREY)
        rbox(ax, rx, y, rw, lh, REF_F, REF)
        label(ax, rx + rw / 2, y + lh / 2, rt, fs=6.1, linespacing=1.28)
        rbox(ax, ox, y, ow, lh, BLUE_F, BLUE)
        label(ax, ox + ow / 2, y + lh / 2, ot, fs=6.1, linespacing=1.28)
        yc = y + lh / 2
        arr(ax, (gx, yc), (rx + rw, yc), c=GREEN, ms=6)
        arr(ax, (gx + gw, yc), (ox, yc), c=GREEN, ms=6)
    for a, b in zip(ys[:-1], ys[1:]):
        arr(ax, (rx + rw / 2, a), (rx + rw / 2, b + lh), ms=6)
        arr(ax, (ox + ow / 2, a), (ox + ow / 2, b + lh), ms=6)
    yb = ys[-1]
    rbox(ax, gx, yb, gw, y0 - yb, GREEN_F, GREEN, lw=0.8, r=0.18)
    label(ax, gx + gw / 2 - 0.17, (y0 + yb) / 2, "statistical agreement", fs=6.4, c=GREEN, w="bold", rotation=90)
    label(ax, gx + gw / 2 + 0.2, (y0 + yb) / 2, "two-proportion tests, family-wise control", fs=5.8, c=GREEN,
          rotation=90)

    # badges under the runtime row
    by = yb - 0.72
    rbox(ax, rx + 0.05, by, rw - 0.1, 0.5, "white", AMB, lw=0.8, r=0.12, ls="--", z=6)
    label(ax, rx + rw / 2, by + 0.25, "anchored to analytical and published values", fs=5.6, c=AMB, z=7)
    rbox(ax, ox + 0.05, by, ow - 0.1, 0.5, "white", GREEN, lw=0.8, r=0.12, z=6)
    label(ax, ox + ow / 2, by + 0.25, "exact equality of counts for any threads × ranks", fs=5.6, c=GREEN, z=7)
    ax.plot([rx + rw / 2, rx + rw / 2], [yb, by + 0.5], color=INK, lw=0.9)
    ax.plot([ox + ow / 2, ox + ow / 2], [yb, by + 0.5], color=INK, lw=0.9)

    # ---- outputs ---------------------------------------------------------
    oy, oh = 0.3, 1.55
    csv_x, csv_w = 0.15, 3.65
    man_x, man_w = 4.05, 5.3
    inv_x, inv_w = 9.85, 3.5
    rbox(ax, csv_x, oy, csv_w, oh, GREEN_F, GREEN)
    label(ax, csv_x + csv_w / 2, oy + oh - 0.32, "Result CSV", fs=7.8, w="bold")
    label(ax, csv_x + csv_w / 2, oy + 0.55, "failure counts per sector,\nWilson intervals, time", fs=5.9,
          linespacing=1.2)
    rbox(ax, man_x, oy, man_w, oh, GREEN_F, GREEN)
    label(ax, man_x + man_w / 2, oy + oh - 0.32, "Manifest (JSON)", fs=7.8, w="bold")
    label(ax, man_x + man_w / 2, oy + 0.55,
          "campaign + SHA-256 hash, IR version, engine and\nmatching library, seed, block size, threads, ranks", fs=5.7,
          linespacing=1.2)
    rbox(ax, inv_x, oy, inv_w, oh, "white", GREEN, ls="--")
    label(ax, inv_x + inv_w / 2, oy + oh - 0.32, "Artifact inventory", fs=7.4, w="bold")
    label(ax, inv_x + inv_w / 2, oy + 0.55, "every table and figure\n→ campaign hash (Appendix)", fs=5.8,
          linespacing=1.2)
    arr(ax, (man_x + man_w, oy + oh / 2), (inv_x, oy + oh / 2), c=GREEN, ms=6)
    # collector from both paths
    cy_ = by - 0.32
    ax.plot([rx + rw / 2, rx + rw / 2], [by, cy_], color=INK, lw=0.9)
    ax.plot([ox + ow / 2, ox + ow / 2], [by, cy_], color=INK, lw=0.9)
    ax.plot([csv_x + csv_w / 2, ox + ow / 2], [cy_, cy_], color=INK, lw=0.9)
    arr(ax, (csv_x + csv_w / 2, cy_), (csv_x + csv_w / 2, oy + oh), ms=6)
    arr(ax, (man_x + man_w / 2, cy_), (man_x + man_w / 2, oy + oh), ms=6)
    # data back to the agent
    ax.plot([csv_x + 0.5, csv_x + 0.5, dx, dx], [oy, 0.1, 0.1, ty - 0.4], color=PURP, lw=0.9, zorder=3)
    arr(ax, (dx, ty - 0.4), (dx, ty + 1.1), c=PURP)
    label(ax, dx, 6.0, "data only", fs=6.0, c=PURP, rotation=90, bbox=dict(fc="white", ec="none", pad=0.5))
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 9.1


@plt.rc_context(RC)
def llm_loop(out: Path) -> None:
    W, H = 14.0, 11.6
    fig = plt.figure(figsize=(5.6, 4.64))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    top_y, top_h = 6.3, 4.45
    bot_y, bot_h = 2.0, 2.9
    mx, mw = 0.35, 3.5
    hx, hw = 4.6, 3.5
    gx, gw = 9.3, 4.35

    rbox(ax, 0.1, 1.15, 13.8, 10.35, "white", LIGHT, lw=0.8, r=0.25, ls=(0, (4, 3)))
    label(ax, 13.75, 1.45, "one trial: at most 10 steps within a fixed budget of mode-shots", fs=5.9, c=GREY,
          ha="right", st="italic")

    # ---- model -----------------------------------------------------------
    rbox(ax, mx, top_y, mw, top_h, PURP_F, PURP)
    label(ax, mx + mw / 2, 10.38, "Local model", fs=8.5, w="bold")
    label(ax, mx + mw / 2, 9.98, "Qwen3 32B via Ollama", fs=6.2, c=GREY)
    label(ax, mx + mw / 2, 9.63, "structured JSON output", fs=5.6, c=GREY)
    rbox(ax, mx + 0.15, 7.95, mw - 0.3, 1.38, "white", "#c9b3dc", lw=0.6, r=0.06)
    label(ax, mx + 0.27, 8.64, '{"action":"run",\n "distances":[5,9,13],\n "sigma":[0.53,0.55],\n "shots":20000}',
          fs=5.2, ha="left", family="monospace", linespacing=1.15, c="#3d2457")
    rbox(ax, mx + 0.15, 6.5, mw - 0.3, 1.25, "white", "#c9b3dc", lw=0.6, r=0.06)
    label(ax, mx + 0.27, 7.12, '{"action":"answer",\n "value":0.544,\n "uncertainty":0.004,…}', fs=5.2,
          ha="left", family="monospace", linespacing=1.15, c="#3d2457")

    # ---- harness ---------------------------------------------------------
    rbox(ax, hx, top_y, hw, top_h, BLUE_F, BLUE)
    label(ax, hx + hw / 2, 10.38, "Harness", fs=8.5, w="bold")
    label(ax, hx + hw / 2, 9.98, "writes an IR campaign", fs=6.2, c=GREY)
    label(ax, hx + 0.88, 9.35, "free\n(model)", fs=6.0, w="bold", c=PURP, linespacing=1.05)
    label(ax, hx + 2.6, 9.35, "pinned\n(task)", fs=6.0, w="bold", c=BLUE, linespacing=1.05)
    ax.plot([hx + 1.72, hx + 1.72], [6.55, 9.75], color="#b9cbe0", lw=0.7)
    for i, f in enumerate(["distances", r"$\sigma$ values", "shots"]):
        label(ax, hx + 0.88, 8.7 - i * 0.4, f, fs=6.0)
    for i, f in enumerate(["noise model", "decoder", "engine", "convention tag", "seed", "record path"]):
        label(ax, hx + 2.6, 8.7 - i * 0.4, f, fs=6.0)

    # ---- gate ------------------------------------------------------------
    rbox(ax, gx, top_y, gw, top_h, RED_F, RED)
    label(ax, gx + gw / 2, 10.38, "Gate", fs=8.5, w="bold")
    label(ax, gx + gw / 2, 9.98, "all three checks must pass", fs=6.2, c=GREY)
    checks = [("1", "IR validator (Ch. 5)", "unchanged; errors as JSON paths"),
              ("2", "Task limits", r"odd $d \leq d_{\max}$, $\sigma$ in range," "\n" r"at most 12 values, shot cap"),
              ("3", "Budget", "mode-shots = shots × modes\nmust fit what is left")]
    for i, (n, t, b) in enumerate(checks):
        y = 9.05 - i * 1.0
        ax.add_patch(plt.Circle((gx + 0.4, y), 0.2, fc="white", ec=RED, lw=0.8, zorder=3))
        label(ax, gx + 0.4, y, n, fs=6.2, w="bold", c=RED)
        label(ax, gx + 0.75, y + 0.16, t, fs=6.4, w="bold", ha="left")
        label(ax, gx + 0.75, y - 0.28, b, fs=5.7, ha="left", c=GREY, linespacing=1.1)

    # ---- bottom row --------------------------------------------------------
    rbox(ax, gx, bot_y, gw, bot_h, GREEN_F, GREEN)
    label(ax, gx + gw / 2, bot_y + bot_h - 0.35, "Engine (Ch. 6–8)", fs=8.5, w="bold")
    label(ax, gx + gw / 2, bot_y + 1.15, "reference path or lidmas_gkp\nresult CSV + manifest\nwith campaign hash", fs=6.2,
          linespacing=1.3)
    rbox(ax, hx, bot_y, hw, bot_h, BLUE_F, BLUE)
    label(ax, hx + hw / 2, bot_y + bot_h - 0.35, "Feedback", fs=8.5, w="bold")
    tx0, ty0 = hx + 0.25, bot_y + 1.6
    cxs = [tx0 + 0.15, tx0 + 0.72, tx0 + 1.4, tx0 + 2.45]
    for c, xx in zip([r"$d$", r"$\sigma$", "shots", r"$p_L$ [95% CI]"], cxs):
        label(ax, xx, ty0 + 0.12, c, fs=5.7, w="bold")
    ax.plot([tx0 - 0.05, tx0 + 2.95], [ty0 - 0.1, ty0 - 0.1], color="#9ab", lw=0.6)
    for j, r in enumerate([("9", "0.54", "40 k", "…"), ("13", "0.54", "40 k", "…")]):
        for c, xx in zip(r, cxs):
            label(ax, xx, ty0 - 0.4 - j * 0.36, c, fs=5.7, c=GREY)
    label(ax, hx + hw / 2, bot_y + 0.3, "all data so far; budget, steps left", fs=5.7)
    rbox(ax, mx, bot_y, mw, bot_h, AMB_F, AMB)
    label(ax, mx + mw / 2, bot_y + bot_h - 0.35, "Scoring", fs=8.5, w="bold")
    label(ax, mx + mw / 2, bot_y + 1.15,
          "stated answer, and the\ncommon estimator on its data,\nagainst grid, random and\nadaptive baselines",
          fs=6.0, linespacing=1.25)

    # ---- arrows ------------------------------------------------------------
    yr = 8.65
    arr(ax, (mx + mw, yr), (hx, yr), c=PURP)
    label(ax, (mx + mw + hx) / 2, yr + 0.3, "run", fs=6.0, c=PURP)
    arr(ax, (hx + hw, yr), (gx, yr))
    label(ax, (hx + hw + gx) / 2, yr + 0.3, "campaign", fs=6.0)
    arr(ax, (gx + gw / 2, top_y), (gx + gw / 2, bot_y + bot_h), c=GREEN)
    label(ax, gx + gw / 2 + 0.2, 5.6, "accept", fs=6.2, c=GREEN, w="bold", ha="left")
    arr(ax, (gx, bot_y + 1.05), (hx + hw, bot_y + 1.05), c=GREEN)
    label(ax, (gx + hx + hw) / 2, bot_y + 1.35, "data", fs=6.0, c=GREEN)
    poly_arrow(ax, [(hx + hw / 2, bot_y + bot_h), (hx + hw / 2, 5.6), (mx + mw - 0.6, 5.6), (mx + mw - 0.6, top_y)])
    label(ax, hx + hw / 2 - 0.15, 5.85, "next step", fs=6.0, ha="right")
    poly_arrow(ax, [(gx + gw - 0.6, top_y + top_h), (gx + gw - 0.6, 11.1), (mx + 0.9, 11.1), (mx + 0.9, top_y + top_h)],
               c=RED)
    label(ax, 7.0, 11.1, "reject: reasons returned verbatim; costs no budget", fs=6.0, c=RED,
          bbox=dict(fc="white", ec="none", pad=0.4))
    arr(ax, (mx + 0.9, top_y), (mx + 0.9, bot_y + bot_h), c=AMB)
    label(ax, mx + 1.1, 5.6, "answer", fs=6.2, c=AMB, w="bold", ha="left")

    rbox(ax, 0.1, 0.15, 13.8, 0.8, "#f6f6f6", LIGHT, lw=0.7, r=0.12)
    label(ax, 7.0, 0.55,
          "transcript.jsonl, every step: raw output, reasoning length, verdict and reasons, campaign hashes, results, timings",
          fs=5.8, c=GREY, st="italic")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    o = Path(sys.argv[1])
    o.mkdir(parents=True, exist_ok=True)
    architecture(o / "architecture.pdf")
    llm_loop(o / "llm4qec_loop.pdf")
