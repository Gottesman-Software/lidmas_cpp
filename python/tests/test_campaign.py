import copy
import json
from pathlib import Path

import pytest

from lidmas.campaign import canonical_hash, compile_plan, to_sigma, validate

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/thesis/campaigns/code_capacity_analog_db.json"


def base():
    return json.loads(EXAMPLE.read_text())


def test_example_is_valid_and_compiles():
    c = base()
    assert validate(c).ok
    plan = compile_plan(c)
    assert len(plan["points"]) == 3 * 5
    assert plan["command"][0].endswith("lidmas_gkp")
    assert abs(plan["points"][0]["sigma"] - to_sigma("squeezing_db", 1.0)) < 1e-12


@pytest.mark.parametrize("mutate,needle", [
    (lambda c: c["program"].update(distances=[1, 5]), "distances[0]"),
    (lambda c: c["physics"].update(conventions="sigma2=Delta2"), "conventions"),
    (lambda c: c["physics"].update(parameterization="loss", range=[0.5, 1.5, 0.5]), "eta must be"),
    (lambda c: c["decoder"].update(mode="soft"), "decoder.mode"),
    (lambda c: c["execution"].update(tier="T3", shots=50000), "agreement_reference"),
    (lambda c: c["execution"].update(tier="T2", shots=500), "requires at least"),
    (lambda c: c.pop("record"), "$.record"),
    (lambda c: c["physics"].update(values=[0.5]), "exactly one of"),
])
def test_invalid_campaigns_are_rejected_with_paths(mutate, needle):
    c = base()
    mutate(c)
    rep = validate(c)
    assert not rep.ok
    assert any(needle in e for e in rep.errors), rep.errors


def test_hash_is_order_independent_and_content_sensitive():
    c = base()
    c2 = json.loads(json.dumps(c, sort_keys=True))
    assert canonical_hash(c) == canonical_hash(c2)
    c3 = copy.deepcopy(c)
    c3["execution"]["seed"] += 1
    assert canonical_hash(c) != canonical_hash(c3)
