import json
import math
import shutil
from pathlib import Path

import pytest

from lidmas.llm4qec import (TASKS, Point, ScriptedBackend, build_campaign, check_proposal, crossing_estimate,
                            parse_reply, point_cost, run_agent)

ROOT = Path(__file__).resolve().parents[2]


def test_crossing_estimate_recovers_synthetic_threshold():
    # pL = A (s/st)^((d+1)/2): curves cross exactly at st
    st, pts = 0.5, []
    for d in (5, 9, 13):
        for s in (0.40, 0.45, 0.48, 0.52, 0.55, 0.60):
            pl = 0.1 * (s / st) ** ((d + 1) / 2)
            pts.append(Point(d, s, 10**9, int(round(2 * 10**9 * min(pl, 0.5)))))
    est = crossing_estimate(pts)
    assert est is not None and abs(est - st) < 0.005


def test_crossing_estimate_none_without_sign_change():
    pts = [Point(d, s, 1000, 10 * d) for d in (5, 9) for s in (0.3, 0.4)]
    assert crossing_estimate(pts) is None


def test_parse_reply():
    assert parse_reply('blah {"action": "run", "shots": 3} tail')[0]["shots"] == 3
    assert parse_reply("no json")[1]
    assert parse_reply('{"action": "dance"}')[1]


def test_check_proposal_limits_and_budget():
    task = TASKS["cc-hard"]
    prop = dict(distances=[4, 17], sigma=[0.1], shots=10**6)
    camp = build_campaign(task, prop, "x", 1, Path("/tmp/x"), 1)
    errs, _ = check_proposal(task, prop, camp, task.budget)
    joined = " ".join(errs)
    for needle in ("even", "exceeds the task limit", "outside the search range", "per-step limit"):
        assert needle in joined, errs
    prop = dict(distances=[13], sigma=[0.5] * 3, shots=200_000)
    camp = build_campaign(task, prop, "x", 1, Path("/tmp/x"), 1)
    errs, _ = check_proposal(task, prop, camp, 1e6)
    assert any("budget" in e for e in errs)
    assert point_cost(TASKS["phenom"], 5, 10) == 10 * 81 * 6


@pytest.mark.skipif(not (ROOT / "build-thesis/lidmas_gkp").exists(), reason="C++ engine not built")
def test_agent_loop_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    replies = [
        "I think we should start",                                                   # parse error
        json.dumps({"action": "run", "distances": [4], "sigma": [0.9], "shots": 10}),  # rejected
        json.dumps({"action": "run", "distances": [15], "sigma": [0.5] * 12, "shots": 200000}),  # over budget
        json.dumps({"action": "run", "distances": [3, 5], "sigma": [0.45, 0.65], "shots": 300}),  # accepted
        json.dumps({"action": "answer", "value": 0.55, "uncertainty": 0.05, "reasoning": "crossing"}),
    ]
    task = TASKS["cc-hard"]
    res = run_agent(task, ScriptedBackend(replies), 0, tmp_path, max_steps=6, threads=2)
    assert (res.parse_errors, res.rejected, res.accepted) == (1, 2, 1)
    assert res.answer == 0.55 and res.steps == 5
    assert 0 < res.spent <= task.budget
    log = [json.loads(l) for l in (tmp_path / "cc-hard/agent-trial00/transcript.jsonl").read_text().splitlines()]
    assert [e.get("verdict") for e in log if e["event"] == "step"] == [
        "parse_error", "rejected", "rejected", "accepted", "answer"]
    acc = [e for e in log if e.get("verdict") == "accepted"][0]
    assert len(acc["campaign_hash"]) == 64 and len(acc["results"]) == 4
    assert log[-1]["event"] == "end" and log[-1]["answer_error"] == round(abs(0.55 - task.sigma_ref), 5)


def test_target_estimate_on_exponential_curve():
    from lidmas.llm4qec import target_estimate
    # log10 pL = -4 + 40 (s - 0.3865)
    pts = [Point(9, s, 10**8, int(2 * 10**8 * 10 ** (-4 + 40 * (s - 0.3865)))) for s in (0.36, 0.38, 0.39, 0.41)]
    est = target_estimate(pts, 9, 1e-4)
    assert abs(est - 0.3865) < 1e-3


def test_target_task_requires_fixed_distance():
    task = TASKS["target-d9"]
    prop = dict(distances=[5, 9], sigma=[0.4], shots=100)
    camp = build_campaign(task, prop, "x", 1, Path("/tmp/x"), 1)
    errs, _ = check_proposal(task, prop, camp, task.budget)
    assert any("exactly [9]" in e for e in errs)
