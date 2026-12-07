"""IR v0.3: logical circuits of GKP qubits (lidmas.gkp_logical)."""
import copy
import json
import math
import os
from pathlib import Path

import pytest

from lidmas import gkp_logical as g
from lidmas.campaign import compile_plan, validate
from lidmas.gkp_reference import single_mode_logical_error

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "examples" / "thesis" / "campaigns"


def prog(ops, qubits=("a",)):
    return {"form": "gkp_circuit", "qubits": list(qubits), "operations": ops}


def P(q, b):
    return {"op": "prepare", "qubits": q, "basis": b}


def M(q, b):
    return {"op": "measure", "qubits": q, "basis": b}


BARE = prog([P(["a"], "Z"), M(["a"], "Z")])
BELL = prog([P(["a"], "X"), P(["b"], "Z"), {"op": "cnot", "qubits": ["a", "b"]}, M(["a", "b"], "Z")], ("a", "b"))


def ec(gadget):
    return prog([P(["a"], "Z"), {"op": "ec", "qubits": ["a"], "gadget": gadget}, M(["a"], "Z")])


def _z(k, n, exact):
    return (k / n - exact) / math.sqrt(exact * (1 - exact) / n)


def ec_x(gadget):
    return prog([P(["a"], "X"), {"op": "ec", "qubits": ["a"], "gadget": gadget}, M(["a"], "X")])


@pytest.mark.parametrize("program,exact", [
    (BARE, lambda s, h: single_mode_logical_error(math.hypot(s, h))),
    (ec("steane"), g.exact_steane_z),
    (ec("knill"), g.exact_knill_z),
    (ec_x("steane"), lambda s, h: g.exact_steane(s, h, "X")),
    (ec_x("knill"), lambda s, h: g.exact_knill(s, h, "X")),
    (BELL, g.exact_bell_zz),
])
@pytest.mark.parametrize("sigma,sigma_h", [(0.30, 0.0), (0.35, 0.1)])
def test_monte_carlo_matches_closed_form(program, exact, sigma, sigma_h):
    n = 300_000
    r = g.run_point(program, sigma, n, seed=11, sigma_homodyne=sigma_h)
    assert abs(_z(r["failures"], n, exact(sigma, sigma_h))) < 4.0


@pytest.mark.parametrize("ops,qubits,checks", [
    ([P(["a"], "X"), P(["b"], "Z"), {"op": "cnot", "qubits": ["a", "b"]}, M(["a", "b"], "Z")], "ab", ["Z_a Z_b"]),
    ([P(["a", "b", "c"], "Z"), {"op": "h", "qubits": ["a"]}, {"op": "cnot", "qubits": ["a", "b"]},
      {"op": "cnot", "qubits": ["a", "c"]}, M(["a", "b", "c"], "X")], "abc", ["X_a X_b X_c"]),
    ([P(["a", "b"], "X"), {"op": "cz", "qubits": ["a", "b"]}, M(["a"], "X"), M(["b"], "Z")], "ab", ["X_a Z_b"]),
    ([P(["a"], "X"), {"op": "s", "qubits": ["a"]}, {"op": "s", "qubits": ["a"]}, M(["a"], "X")], "a", ["X_a"]),
    ([P(["a"], "X"), {"op": "s", "qubits": ["a"]}, M(["a"], "X")], "a", []),
    ([P(["a"], "Z"), {"op": "h", "qubits": ["a"]}, M(["a"], "X")], "a", ["X_a"]),
])
def test_logical_analysis_finds_deterministic_parities(ops, qubits, checks):
    assert g.analyse(prog(ops, tuple(qubits))).check_strings == checks


def test_fourier_four_times_is_exact_identity_without_gate_noise():
    four = prog([P(["a"], "Z")] + [{"op": "h", "qubits": ["a"]}] * 4 + [M(["a"], "Z")])
    assert g.run_point(four, 0.4, 50_000, seed=3) == g.run_point(BARE, 0.4, 50_000, seed=3)


def test_knill_teleports_onto_a_fresh_mode():
    prim, nmodes = g.expand(ec("knill"))
    assert nmodes == 3
    assert prim[-1] == ("out", 2, "q", 0)  # the logical qubit is measured on the second ancilla


def base():
    return json.loads((CAMPAIGNS / "logical_cluster2.json").read_text())


@pytest.mark.parametrize("mutate,needle", [
    (lambda c: c.update(ir_version="0.2"), "require ir_version 0.3"),
    (lambda c: c["program"].update(form="surface_circuit"), "unsupported program form"),
    (lambda c: c["program"]["operations"][1].update(qubits=["a", "x"]), "operations[1].qubits[1]: undeclared"),
    (lambda c: c["program"]["operations"].insert(0, {"op": "h", "qubits": ["a"]}), "used before it is prepared"),
    (lambda c: c["program"]["operations"].append({"op": "h", "qubits": ["a"]}), "used after its measurement"),
    (lambda c: c["program"]["operations"].pop(), "never measured"),
    (lambda c: c["program"]["operations"][1].update(qubits=["a"]), "exactly two qubits"),
    (lambda c: c["program"]["operations"].insert(1, P(["a"], "Z")), "prepared twice"),
    (lambda c: c["program"]["operations"].insert(1, {"op": "t", "qubits": ["a"]}), "unknown operation"),
    (lambda c: c["program"]["operations"][4].update(gadget="shor"), "gadget"),
    (lambda c: c["program"]["operations"][0].update(basis="Y"), "operations[0].basis"),
    (lambda c: c["program"].update(qubits=["a", "a", "b"]), "duplicate qubit"),
    (lambda c: c["program"]["operations"][5].update(basis="Z"), "nothing to score"),
    (lambda c: c["decoder"].update(name="mwpm"), "gkp_lattice"),
    (lambda c: c["execution"].update(engine="cpp"), "reference engine"),
    (lambda c: c["execution"].update(tier="T3"), "use T2"),
    (lambda c: c["physics"].update(eta_wait=1.5), "physics.eta_wait"),
    (lambda c: c["physics"].update(sigma_circuit=0.1), "physics.sigma_circuit"),
    (lambda c: c["physics"].update(parameterization="loss"), "physics.parameterization"),
])
def test_ill_formed_circuits_are_rejected_with_paths(mutate, needle):
    c = base()
    assert validate(c).ok
    mutate(c)
    rep = validate(c)
    assert not rep.ok
    assert any(needle in e for e in rep.errors), rep.errors


def test_random_outcome_outside_every_check_is_a_warning():
    c = base()
    c["program"]["qubits"].append("r")
    c["program"]["operations"] += [P(["r"], "X"), M(["r"], "Z")]
    rep = validate(c)
    assert rep.ok and any("'r'" in w for w in rep.warnings)


def test_memory_forms_reject_gkp_lattice_decoder():
    c = json.loads((CAMPAIGNS / "phenomenological_squeezing_loss.json").read_text())
    c["decoder"]["name"] = "gkp_lattice"
    assert any("gkp_circuit programs only" in e for e in validate(c).errors)


def test_campaign_compiles_and_runs_end_to_end(tmp_path):
    c = copy.deepcopy(base())
    c.update(name="t")
    c["execution"].update(shots=2000, tier="T0")
    c["physics"]["range"] = [10.0, 11.0, 1.0]
    c["record"]["out_dir"] = str(tmp_path)
    plan = compile_plan(c)
    assert plan["circuit"]["checks"] == ["X_a Z_b"]
    from lidmas.campaign import run
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"))
    old = os.environ.copy()
    os.environ.update(env)
    try:
        assert run(c) == 0
    finally:
        os.environ.clear()
        os.environ.update(old)
    rows = (tmp_path / "t.csv").read_text().splitlines()
    assert len(rows) == 3
    man = json.loads((tmp_path / "t.json").read_text())
    assert man["campaign_hash"] == plan["campaign_hash"] and man["checks"] == ["X_a Z_b"]
