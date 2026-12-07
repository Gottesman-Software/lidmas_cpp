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


PHENOM = EXAMPLE.parent / "phenomenological_squeezing_loss.json"


def phenom():
    return json.loads(PHENOM.read_text())


def test_v02_phenomenological_grid_compiles():
    c = phenom()
    rep = validate(c)
    assert rep.ok, rep.errors
    plan = compile_plan(c)
    assert plan["noise_model"] == "phenomenological"
    assert len(plan["points"]) == 2 * 2 * 2
    pt = plan["points"][1]  # d=5, 10 dB, eta=0.99
    s_sq, s_l = to_sigma("squeezing_db", 10.0), to_sigma("loss", 0.99)
    assert abs(pt["sigma"] - (s_sq ** 2 + s_l ** 2) ** 0.5) < 1e-12
    assert abs(pt["sigma_meas"] - s_sq) < 1e-12
    assert "--noise" in plan["command"] and "--sigma-meas" in plan["command"]


def test_v02_phenomenological_compiles_to_cpp_engine():
    c = phenom()
    c["execution"]["engine"] = "cpp"
    assert validate(c).ok
    cmd = compile_plan(c)["command"]
    assert cmd[1] == "--noise=phenomenological"
    assert any(a.startswith("--sigma-meas=") for a in cmd)


def test_v02_code_capacity_grid_runs_on_cpp():
    c = phenom()
    c["program"]["noise_model"] = "code_capacity"
    c["execution"]["engine"] = "cpp"
    assert validate(c).ok
    assert "--noise" not in compile_plan(c)["command"]


@pytest.mark.parametrize("mutate,needle", [
    (lambda c: c["decoder"].update(mode="analog"), "hard decoding only"),
    (lambda c: c.update(ir_version="0.1"), "requires ir_version 0.2"),
    (lambda c: c["physics"]["grid"].update(eta=[1.0, 1.2]), "grid.eta[1]"),
    (lambda c: c["physics"]["grid"].pop("squeezing_db"), "grid.squeezing_db"),
    (lambda c: c["program"].update(rounds=0), "program.rounds"),
    (lambda c: c["physics"].update(values=[0.3]), "uses 'grid'"),
])
def test_v02_invalid_campaigns(mutate, needle):
    c = phenom()
    mutate(c)
    rep = validate(c)
    assert not rep.ok
    assert any(needle in e for e in rep.errors), rep.errors


def test_rounds_rejected_for_code_capacity():
    c = base()
    c["program"]["rounds"] = 3
    assert any("program.rounds" in e for e in validate(c).errors)


@pytest.mark.parametrize("algo", ["uf", "bp", "bpm"])
def test_graph_decoders_compile_to_cpp_only(algo):
    c = phenom()
    c["decoder"]["name"] = algo
    assert any("cpp engine only" in e for e in validate(c).errors)
    c["execution"]["engine"] = "cpp"
    assert validate(c).ok
    assert f"--algo={algo}" in compile_plan(c)["command"]


def test_bp_iters_validation_and_mwpm_command_unchanged():
    c = phenom()
    c["execution"]["engine"] = "cpp"
    assert not any(a.startswith("--algo") for a in compile_plan(c)["command"])
    c["decoder"]["bp_iters"] = 20
    assert any("bp_iters" in e for e in validate(c).errors)
    c["decoder"]["name"] = "bpm"
    assert "--bp-iters=20" in compile_plan(c)["command"]
    c["decoder"]["bp_iters"] = 0
    assert any("positive integer" in e for e in validate(c).errors)
