"""Plot LLM4QEC agent trials against the grid / adaptive error-budget curves.

Usage: python examples/thesis/llm4qec_figure.py RESULTS_DIR OUT.pdf
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASKS = ["cc-hard", "cc-analog", "phenom", "target-d9"]


def load(root: Path):
    out = defaultdict(list)
    for f in glob.glob(str(root / "*" / "*" / "result.json")):
        p = Path(f)
        cfg = p.parent.name.rsplit("-trial", 1)[0]
        out[(p.parent.parent.name, cfg)].append(json.loads(p.read_text()))
    for f in glob.glob(str(root / "*" / "agent-trial*" / "transcript.jsonl")):
        p = Path(f)
        for line in p.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "end":
                out[(p.parent.parent.name, "agent")].append(e)
    return out


def main(root: Path, out: Path) -> int:
    R = load(root)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=True)
    for ax, t in zip(axes.flat, TASKS):
        for method, color in (("grid", "C0"), ("adaptive", "C2")):
            xs, med, lo, hi = [], [], [], []
            for (task, cfg), rs in R.items():
                if task != t or not cfg.startswith(method):
                    continue
                e = [r["estimate_error"] for r in rs if r.get("estimate_error") is not None]
                if not e:
                    continue
                xs.append(st.median(r["budget_used"] for r in rs))
                med.append(st.median(e)), lo.append(min(e)), hi.append(max(e))
            if xs:
                o = sorted(range(len(xs)), key=xs.__getitem__)
                xs, med, lo, hi = ([v[i] for i in o] for v in (xs, med, lo, hi))
                ax.plot(xs, med, "o-", color=color, ms=4, label=f"{method} (median, range)")
                ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
        ag = R.get((t, "agent"), [])
        ax.plot([r["budget_used"] for r in ag], [max(r["estimate_error"], 1e-5) for r in ag], "s",
                color="C3", ms=6, label="agent: estimator on its data")
        ax.plot([r["budget_used"] for r in ag], [max(r["answer_error"], 1e-5) for r in ag], "^",
                mfc="none", color="C3", ms=6, label="agent: stated answer")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 0.2)
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    for ax in axes[1]:
        ax.set_xlabel("fraction of budget used")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$|\hat\sigma-\sigma_{\mathrm{ref}}|$")
    axes[0][0].legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
