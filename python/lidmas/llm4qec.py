"""LLM4QEC: a small propose -> verify -> simulate loop with a local language model.

The agent's job is experiment design under a simulation budget. Two task
kinds: "threshold" (locate the threshold sigma_th of a surface-GKP noise
model) and "target" (find the noise level sigma* at which a fixed distance
reaches a target logical error rate - a tolerance-budget question). Each step
the model returns one JSON object:

    {"action": "run", "distances": [5, 9, 13], "sigma": [0.50, 0.55], "shots": 20000,
     "note": "why"}
    {"action": "answer", "value": 0.54, "uncertainty": 0.01, "reasoning": "..."}

The harness is the deterministic verifier around the model:
  * a proposal is mapped onto a campaign IR document whose fixed fields
    (noise model, decoder, engine, conventions, seed) are pinned by the task;
  * the campaign is checked by `lidmas.campaign.validate`, by per-task limits,
    and by the remaining budget; any rejection is returned to the model
    verbatim and costs nothing;
  * accepted campaigns run on the LiDMaS+ engines; the model sees all data
    collected so far as a table.
Every step is logged (JSONL) with the raw model output, the verdict and the
campaign hash. The model can only propose; it never runs anything itself.

Cost of a point = shots * (2d - 1)^2 * layers, i.e. mode-shots of a memory
experiment including syndrome ancillas (layers = 1 for code capacity and
d + 1 for the phenomenological model).

The same crossing estimator scores the agent's data and the baselines (grid
and random designs with the same budget), separating the quality of the
experiment design from the quality of the agent's own inference.

Backend: Ollama's local HTTP API (standard library only). A scripted backend
is used by the tests.

CLI:
  python -m lidmas.llm4qec agent    --task cc-hard --trials 3 [--model qwen3:32b]
  python -m lidmas.llm4qec baseline --task cc-hard --method grid|random --trials 3
  python -m lidmas.llm4qec summary  [--root results/llm4qec]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from lidmas.campaign import CONVENTIONS, canonical_hash, compile_plan, run as run_campaign, validate

# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    name: str
    noise_model: str
    mode: str
    engine: str
    sigma_ref: float          # reference threshold (see thesis Ch. 6 and Ch. 11)
    prior: tuple[float, float]
    max_d: int
    budget: float             # mode-shots
    max_shots: int
    description: str
    kind: str = "threshold"   # "threshold" or "target"
    d_fixed: int = 0          # target tasks: the distance
    target: float = 0.0       # target tasks: logical error rate per sector


TASKS = {
    "cc-hard": Task("cc-hard", "code_capacity", "hard", "cpp", 0.5435, (0.30, 0.80), 15, 2.0e8, 200_000,
                    "code-capacity noise (one Gaussian shift per data mode, perfect GKP syndrome), "
                    "hard-decision MWPM"),
    "cc-analog": Task("cc-analog", "code_capacity", "analog", "cpp", 0.60, (0.30, 0.80), 13, 2.0e8, 100_000,
                      "code-capacity noise, MWPM with analog GKP edge weights"),
    "phenom": Task("phenom", "phenomenological", "hard", "reference", 0.41, (0.25, 0.65), 11, 4.0e8, 100_000,
                   "phenomenological noise (d noisy syndrome rounds with data and measurement shifts of "
                   "the same width sigma, then one perfect round), hard-decision space-time MWPM"),
    # Reference: 2e7 shots/point at sigma = 0.370..0.400, quadratic fit of log10 pL, bootstrap sd 1e-4
    # (results/llm4qec/reference/target-cc-hard-d9.csv).
    "target-d9": Task("target-d9", "code_capacity", "hard", "cpp", 0.3865, (0.30, 0.60), 9, 1.0e8, 200_000,
                      "code-capacity noise, hard-decision MWPM", kind="target", d_fixed=9, target=1e-4),
}


def point_cost(task: Task, d: int, shots: int) -> float:
    layers = d + 1 if task.noise_model == "phenomenological" else 1
    return float(shots) * (2 * d - 1) ** 2 * layers


# ---------------------------------------------------------------------------
# Data and estimator
# ---------------------------------------------------------------------------


@dataclass
class Point:
    d: int
    sigma: float
    shots: int        # per sector
    fails: int        # summed over both sectors

    @property
    def ler(self) -> float:
        return self.fails / (2 * self.shots)


def merge(points: list[Point]) -> dict[tuple[int, float], Point]:
    out: dict[tuple[int, float], Point] = {}
    for p in points:
        key = (p.d, round(p.sigma, 6))
        if key in out:
            q = out[key]
            out[key] = Point(p.d, p.sigma, q.shots + p.shots, q.fails + p.fails)
        else:
            out[key] = Point(p.d, p.sigma, p.shots, p.fails)
    return out


def crossing_estimate(points: list[Point]) -> float | None:
    """Median over distance pairs of the sigma where log LER(d_large) - log LER(d_small) changes sign.

    For each pair, the sign change is located between consecutive common
    sigma values and linearly interpolated. Points with zero failures use 0.5
    failures (continuity correction).
    """
    data = merge(points)
    ds = sorted({d for d, _ in data})
    found = []
    for i, a in enumerate(ds):
        for b in ds[i + 1:]:
            common = sorted({s for (d, s) in data if d == a} & {s for (d, s) in data if d == b})
            diffs = []
            for s in common:
                pa, pb = data[(a, s)], data[(b, s)]
                la = math.log(max(pa.fails, 0.5) / (2 * pa.shots))
                lb = math.log(max(pb.fails, 0.5) / (2 * pb.shots))
                diffs.append((s, lb - la))
            for (s0, g0), (s1, g1) in zip(diffs, diffs[1:]):
                if g0 < 0 <= g1:
                    found.append(s0 + (s1 - s0) * (-g0) / (g1 - g0))
                    break
    if not found:
        return None
    found.sort()
    m = len(found)
    return found[m // 2] if m % 2 else 0.5 * (found[m // 2 - 1] + found[m // 2])


def target_estimate(points: list[Point], d: int, target: float) -> float | None:
    """sigma where log10 LER(d) = log10 target, from a weighted linear fit of log10 LER vs sigma.

    Uses points at distance d with at least 3 failures within 1.5 decades of
    the target; falls back to interpolation between the bracketing points.
    """
    data = sorted((p for p in merge(points).values() if p.d == d), key=lambda p: p.sigma)
    lt = math.log10(target)
    sel = [p for p in data if p.fails >= 3 and abs(math.log10(p.ler) - lt) <= 1.5]
    if len(sel) >= 2 and len({p.sigma for p in sel}) >= 2:
        w = [p.fails for p in sel]
        xs = [p.sigma for p in sel]
        ys = [math.log10(p.ler) for p in sel]
        sw = sum(w)
        mx = sum(wi * x for wi, x in zip(w, xs)) / sw
        my = sum(wi * y for wi, y in zip(w, ys)) / sw
        sxx = sum(wi * (x - mx) ** 2 for wi, x in zip(w, xs))
        sxy = sum(wi * (x - mx) * (y - my) for wi, x, y in zip(w, xs, ys))
        if sxx > 0 and sxy > 0:
            return mx + (lt - my) * sxx / sxy
    for a, b in zip(data, data[1:]):
        la = math.log10(max(a.fails, 0.5) / (2 * a.shots))
        lb = math.log10(max(b.fails, 0.5) / (2 * b.shots))
        if la <= lt <= lb and lb > la:
            return a.sigma + (b.sigma - a.sigma) * (lt - la) / (lb - la)
    return None


def estimate(task: "Task", points: list[Point]) -> float | None:
    if task.kind == "target":
        return target_estimate(points, task.d_fixed, task.target)
    return crossing_estimate(points)


def table(points: list[Point]) -> str:
    rows = sorted(merge(points).values(), key=lambda p: (p.d, p.sigma))
    lines = ["d   sigma    shots/sector  failures  LER/sector   95% CI"]
    for p in rows:
        n = 2 * p.shots
        lo, hi = _wilson(p.fails, n)
        lines.append(f"{p.d:<3} {p.sigma:<8.4f} {p.shots:<13d} {p.fails:<9d} {p.ler:<11.4g}  [{lo:.3g}, {hi:.3g}]")
    return "\n".join(lines)


def _wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - hw), min(1.0, c + hw)


# ---------------------------------------------------------------------------
# Verifier and executor
# ---------------------------------------------------------------------------


def build_campaign(task: Task, prop: dict, name: str, seed: int, out_dir: Path, threads: int) -> dict:
    return {
        "ir_version": "0.2",
        "name": name,
        "program": {"code": "planar_surface", "distances": prop.get("distances"),
                    "noise_model": task.noise_model, "sectors": ["X", "Z"]},
        "physics": {"parameterization": "sigma", "values": prop.get("sigma"), "conventions": CONVENTIONS},
        "decoder": {"name": "mwpm", "mode": task.mode, "prior": "matched"},
        "execution": {"engine": task.engine, "shots": prop.get("shots"), "seed": seed,
                      "threads": threads, "tier": "T0"},
        "record": {"out_dir": str(out_dir)},
    }


def check_proposal(task: Task, prop: dict, campaign: dict, remaining: float) -> tuple[list[str], float]:
    """Return (errors, cost). Errors come from the IR validator and from task limits."""
    errors = list(validate(campaign).errors)
    cost = 0.0
    ds, sig, shots = prop.get("distances"), prop.get("sigma"), prop.get("shots")
    if task.kind == "target" and ds != [task.d_fixed]:
        errors.append(f"distances: this task uses exactly [{task.d_fixed}]")
    if isinstance(ds, list) and all(isinstance(d, int) and not isinstance(d, bool) for d in ds):
        for d in ds:
            if d % 2 == 0:
                errors.append(f"distances: {d} is even; use odd distances")
            if d > task.max_d:
                errors.append(f"distances: {d} exceeds the task limit d <= {task.max_d}")
    if isinstance(sig, list):
        if len(sig) > 12:
            errors.append("sigma: at most 12 values per step")
        for s in sig:
            if isinstance(s, (int, float)) and not task.prior[0] <= s <= task.prior[1]:
                errors.append(f"sigma: {s} outside the search range {list(task.prior)}")
    if isinstance(shots, int) and not isinstance(shots, bool):
        if shots > task.max_shots:
            errors.append(f"shots: {shots} exceeds the per-step limit {task.max_shots}")
        if isinstance(ds, list) and isinstance(sig, list) and not errors:
            cost = sum(point_cost(task, d, shots) for d in ds) * len(sig)
            if cost > remaining:
                errors.append(f"budget: this step costs {cost:.3g} mode-shots but only {remaining:.3g} remain")
    return errors, cost


def execute(campaign: dict) -> list[Point]:
    rc = run_campaign(campaign)
    if rc != 0:
        raise RuntimeError(f"engine exited with {rc}")
    csv_path = Path(campaign["record"]["out_dir"]) / f"{campaign['name']}.csv"
    pts = []
    for r in csv.DictReader(csv_path.open()):
        pts.append(Point(int(r["d"]), float(r["sigma"]), int(r["shots"]), int(r["fail_x"]) + int(r["fail_z"])))
    return pts


# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------


PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["run", "answer"]},
        "distances": {"type": "array", "items": {"type": "integer"}},
        "sigma": {"type": "array", "items": {"type": "number"}},
        "shots": {"type": "integer"},
        "note": {"type": "string"},
        "value": {"type": "number"},
        "uncertainty": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["action"],
}


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.6,
                 think: bool = True, timeout: float = 900.0):
        self.model, self.host, self.temperature, self.think, self.timeout = model, host, temperature, think, timeout

    def info(self) -> dict:
        req = urllib.request.Request(f"{self.host}/api/show", data=json.dumps({"model": self.model}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            meta = json.loads(r.read())
        details = meta.get("details", {})
        return dict(model=self.model, family=details.get("family"), parameter_size=details.get("parameter_size"),
                    quantization=details.get("quantization_level"))

    def chat(self, messages: list[dict], seed: int) -> dict:
        body = {"model": self.model, "messages": messages, "stream": False, "format": PROPOSAL_SCHEMA,
                "think": self.think, "options": {"temperature": self.temperature, "seed": seed, "num_ctx": 16384}}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        msg = out.get("message", {})
        return dict(content=msg.get("content", ""), thinking=msg.get("thinking", ""),
                    seconds=round(time.time() - t0, 2), eval_count=out.get("eval_count"),
                    prompt_eval_count=out.get("prompt_eval_count"))


class ScriptedBackend:
    """Replays fixed responses (tests)."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)

    def info(self) -> dict:
        return dict(model="scripted")

    def chat(self, messages: list[dict], seed: int) -> dict:
        return dict(content=self.responses.pop(0), thinking="", seconds=0.0)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


def system_prompt(task: Task) -> str:
    lo, hi = task.prior
    if task.kind == "target":
        goal = f"""Goal: find sigma*, the noise level at which distance d = {task.d_fixed} reaches a logical
error rate (LER, per X/Z sector) of exactly {task.target:g}. The LER rises steeply and smoothly with
sigma (roughly exponentially in this regime). sigma* lies somewhere in [{lo}, {hi}]. Estimate it
as accurately as possible. Rare failures need many shots: with n shots per sector, an LER
near {task.target:g} gives about {2 * task.target:g} * n failures in total."""
        dist = f"[{task.d_fixed}] (fixed for this task)"
        name = "sigma*"
    else:
        goal = f"""The threshold sigma_th is the noise level at which the logical error rate (LER) stops
improving with code distance: for sigma < sigma_th, larger d gives a LOWER LER; for
sigma > sigma_th, larger d gives a HIGHER LER. Curves for different d cross at sigma_th.

Goal: estimate sigma_th as accurately as possible. It lies somewhere in [{lo}, {hi}]."""
        dist = f"[odd integers 3..{task.max_d}]"
        name = "sigma_th"
    return f"""You design simulation experiments for quantum error correction.

System: the planar surface code with GKP qubits. Each mode suffers Gaussian displacement
noise of standard deviation sigma; larger sigma means more noise. Noise model: {task.description}.
{goal}

Each turn reply with exactly one JSON object:
  run a simulation: {{"action": "run", "distances": {dist},
                      "sigma": [up to 12 values in [{lo}, {hi}]], "shots": integer <= {task.max_shots},
                      "note": "short reason"}}
  finish:           {{"action": "answer", "value": {name} as a number, "uncertainty": number,
                      "reasoning": "short justification from the data"}}

Every distance is simulated at every sigma with the given shots (per X/Z sector).
Budget: {task.budget:.3g} mode-shots in total. One point costs shots * (2d-1)^2{' * (d+1)' if task.noise_model == 'phenomenological' else ''}.
Large distances are expensive. Statistical error of an LER estimate p from n shots is about
sqrt(p/n). Results from repeated points are pooled. Invalid or over-budget proposals are
rejected with the reason and cost nothing. Answer before the budget or the step limit runs out."""


def parse_reply(text: str) -> tuple[dict | None, str | None]:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "reply contained no JSON object"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(obj, dict) or obj.get("action") not in ("run", "answer"):
        return None, 'JSON must have "action": "run" or "answer"'
    return obj, None


@dataclass
class TrialResult:
    task: str
    trial: int
    method: str
    answer: float | None = None
    answer_unc: float | None = None
    estimate: float | None = None
    spent: float = 0.0
    steps: int = 0
    accepted: int = 0
    rejected: int = 0
    parse_errors: int = 0
    llm_seconds: float = 0.0
    sim_seconds: float = 0.0
    points: list = field(default_factory=list)


def run_agent(task: Task, backend, trial: int, out_root: Path, max_steps: int = 10,
              threads: int = 20, seed: int = 1000) -> TrialResult:
    out = out_root / task.name / f"agent-trial{trial:02d}"
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "transcript.jsonl").open("w")
    res = TrialResult(task.name, trial, "agent")
    messages = [{"role": "system", "content": system_prompt(task)},
                {"role": "user", "content": f"No data yet. Remaining budget: {task.budget:.3g} mode-shots. "
                                            f"Steps left: {max_steps}. Propose your first experiment."}]
    log.write(json.dumps(dict(event="start", task=task.name, trial=trial, seed=seed, backend=backend.info(),
                              system_prompt_sha256=hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
                              max_steps=max_steps, budget=task.budget)) + "\n")
    pts: list[Point] = []
    for step in range(1, max_steps + 1):
        res.steps = step
        reply = backend.chat(messages, seed=seed + 7919 * trial + step)
        res.llm_seconds += reply.get("seconds", 0.0)
        messages.append({"role": "assistant", "content": reply["content"]})
        prop, perr = parse_reply(reply["content"])
        entry = dict(event="step", step=step, raw=reply["content"], thinking_chars=len(reply.get("thinking", "")),
                     llm_seconds=reply.get("seconds"), eval_count=reply.get("eval_count"))
        left = max_steps - step
        if perr:
            res.parse_errors += 1
            entry.update(verdict="parse_error", errors=[perr])
            feedback = f"Rejected: {perr}. Reply with one JSON object. Steps left: {left}."
        elif prop["action"] == "answer":
            res.answer = _num(prop.get("value", prop.get("sigma_th", prop.get("sigma_star"))))
            res.answer_unc = _num(prop.get("uncertainty"))
            entry.update(verdict="answer", proposal=prop)
            log.write(json.dumps(entry) + "\n")
            break
        else:
            name = f"step{step:02d}"
            camp = build_campaign(task, prop, name, seed=seed + 1000 * trial + step, out_dir=out, threads=threads)
            errors, cost = check_proposal(task, prop, camp, task.budget - res.spent)
            entry.update(proposal=prop)
            if errors:
                res.rejected += 1
                entry.update(verdict="rejected", errors=errors)
                feedback = ("Rejected (no cost):\n- " + "\n- ".join(errors) +
                            f"\nRemaining budget: {task.budget - res.spent:.3g} mode-shots. Steps left: {left}.")
            else:
                t0 = time.time()
                new = execute(camp)
                res.sim_seconds += time.time() - t0
                pts += new
                res.spent += cost
                res.accepted += 1
                entry.update(verdict="accepted", cost=cost, campaign_hash=canonical_hash(camp),
                             results=[p.__dict__ for p in new])
                feedback = (f"Accepted. All data so far:\n{table(pts)}\n"
                            f"Remaining budget: {task.budget - res.spent:.3g} mode-shots. Steps left: {left}.")
                if left == 0:
                    feedback += " This was the last step."
        log.write(json.dumps(entry) + "\n")
        if step == max_steps:
            break
        if left == 1:
            feedback += ' Next reply must be {"action": "answer", ...}.'
        messages.append({"role": "user", "content": feedback})
    res.points = [p.__dict__ for p in pts]
    res.estimate = estimate(task, pts)
    log.write(json.dumps(dict(event="end", **_summary(task, res))) + "\n")
    log.close()
    return res


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def run_baseline(task: Task, method: str, trial: int, out_root: Path, threads: int = 20,
                 seed: int = 5000, distances: tuple[int, ...] | None = None, n_sigma: int = 11,
                 fraction: float = 1.0) -> TrialResult:
    """Spend `fraction` of the budget on one fixed design (no adaptation), then apply the estimator."""
    tag = "" if fraction == 1.0 else f"-f{fraction:g}"
    out = out_root / task.name / f"{method}{tag}-trial{trial:02d}"
    out.mkdir(parents=True, exist_ok=True)
    if task.kind == "target":
        ds = [task.d_fixed]
    else:
        ds = list(distances or ((5, 9, 13) if task.max_d >= 13 else (5, 7, 9)))
    lo, hi = task.prior
    if method == "adaptive":
        return _run_adaptive(task, trial, out, ds, fraction, threads, seed, tag)
    if method == "grid":
        sig = [round(lo + (hi - lo) * i / (n_sigma - 1), 4) for i in range(n_sigma)]
    elif method == "random":
        rng = random.Random(seed + trial)
        sig = sorted(round(rng.uniform(lo, hi), 4) for _ in range(n_sigma))
    else:
        raise ValueError(method)
    per_shot = sum(point_cost(task, d, 1) for d in ds) * len(sig)
    shots = min(task.max_shots, int(fraction * task.budget // per_shot))
    prop = dict(distances=ds, sigma=sig, shots=shots)
    camp = build_campaign(task, prop, "design", seed=seed + 1000 * trial, out_dir=out, threads=threads)
    errors, cost = check_proposal(task, prop, camp, task.budget)
    if errors:
        raise ValueError(errors)
    res = TrialResult(task.name, trial, method + tag, steps=1, accepted=1)
    t0 = time.time()
    pts = execute(camp)
    res.sim_seconds = time.time() - t0
    res.spent = cost
    res.points = [p.__dict__ for p in pts]
    res.estimate = estimate(task, pts)
    (out / "result.json").write_text(json.dumps(dict(**_summary(task, res), campaign_hash=canonical_hash(camp)),
                                                indent=2))
    return res


def _run_adaptive(task: Task, trial: int, out: Path, ds: list[int], fraction: float, threads: int,
                  seed: int, tag: str) -> TrialResult:
    """Classical two-stage design: coarse grid with 20% of the budget, then 5 points within
    +-0.01 of the coarse estimate with the rest (if the coarse stage brackets nothing, the
    rest is spent repeating the coarse grid)."""
    lo, hi = task.prior
    budget = fraction * task.budget
    res = TrialResult(task.name, trial, "adaptive" + tag)
    pts: list[Point] = []
    hashes = []
    stages = [([round(lo + (hi - lo) * i / 8, 4) for i in range(9)], 0.2 * budget)]
    for k in range(2):
        if k == 1:
            c = estimate(task, pts)
            if c is None:   # no bracket yet: repeat the coarse grid with the remaining budget
                sig = stages[0][0]
            else:
                sig = [round(min(hi, max(lo, c + dx)), 4) for dx in (-0.01, -0.005, 0.0, 0.005, 0.01)]
            stages.append((sig, budget - res.spent))
        sig, b = stages[k]
        per_shot = sum(point_cost(task, d, 1) for d in ds) * len(sig)
        shots = min(task.max_shots, int(b // per_shot))
        if shots < 1:
            break
        prop = dict(distances=ds, sigma=sig, shots=shots)
        camp = build_campaign(task, prop, f"stage{k + 1}", seed=seed + 1000 * trial + k, out_dir=out,
                              threads=threads)
        errors, cost = check_proposal(task, prop, camp, task.budget - res.spent)
        if errors:
            raise ValueError(errors)
        t0 = time.time()
        pts += execute(camp)
        res.sim_seconds += time.time() - t0
        res.spent += cost
        res.steps += 1
        res.accepted += 1
        hashes.append(canonical_hash(camp))
    res.points = [p.__dict__ for p in pts]
    res.estimate = estimate(task, pts)
    (out / "result.json").write_text(json.dumps(dict(**_summary(task, res), campaign_hashes=hashes), indent=2))
    return res


def _summary(task: Task, r: TrialResult) -> dict:
    err = lambda x: None if x is None else round(abs(x - task.sigma_ref), 5)  # noqa: E731
    return dict(task=r.task, trial=r.trial, method=r.method, sigma_ref=task.sigma_ref,
                answer=r.answer, answer_unc=r.answer_unc, answer_error=err(r.answer),
                estimate=r.estimate, estimate_error=err(r.estimate),
                budget_used=round(r.spent / task.budget, 4), steps=r.steps, accepted=r.accepted,
                rejected=r.rejected, parse_errors=r.parse_errors, llm_seconds=round(r.llm_seconds, 1),
                sim_seconds=round(r.sim_seconds, 1))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lidmas.llm4qec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agent")
    a.add_argument("--task", choices=sorted(TASKS), required=True)
    a.add_argument("--trials", type=int, default=3)
    a.add_argument("--first-trial", type=int, default=0)
    a.add_argument("--model", default="qwen3:32b")
    a.add_argument("--no-think", action="store_true")
    a.add_argument("--max-steps", type=int, default=10)
    a.add_argument("--threads", type=int, default=20)
    a.add_argument("--out", default="results/llm4qec")
    b = sub.add_parser("baseline")
    b.add_argument("--task", choices=sorted(TASKS), required=True)
    b.add_argument("--method", choices=["grid", "random", "adaptive"], required=True)
    b.add_argument("--trials", type=int, default=3)
    b.add_argument("--first-trial", type=int, default=0)
    b.add_argument("--fraction", type=float, default=1.0, help="fraction of the task budget to spend")
    b.add_argument("--threads", type=int, default=20)
    b.add_argument("--out", default="results/llm4qec")
    s = sub.add_parser("summary")
    s.add_argument("--out", default="results/llm4qec")
    args = ap.parse_args(argv)
    root = Path(args.out)

    if args.cmd == "summary":
        rows = []
        for f in sorted(root.glob("*/*/transcript.jsonl")):
            last = f.read_text().strip().splitlines()[-1]
            ev = json.loads(last)
            if ev.get("event") == "end":
                rows.append(ev)
        for f in sorted(root.glob("*/*/result.json")):
            rows.append(json.loads(f.read_text()))
        if not rows:
            print("no results")
            return 1
        keys = list(rows[0])
        with (root / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{r['task']:10} {r['method']:7} t{r['trial']:02d} answer={r['answer']} est={r['estimate']} "
                  f"err(ans)={r['answer_error']} err(est)={r['estimate_error']} budget={r['budget_used']} "
                  f"steps={r['steps']} rej={r['rejected']} parse={r['parse_errors']}")
        return 0

    task = TASKS[args.task]
    for t in range(args.first_trial, args.first_trial + args.trials):
        if args.cmd == "agent":
            r = run_agent(task, OllamaBackend(args.model, think=not args.no_think), t, root,
                          max_steps=args.max_steps, threads=args.threads)
        else:
            r = run_baseline(task, args.method, t, root, threads=args.threads, fraction=args.fraction)
        print(json.dumps(_summary(task, r)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
