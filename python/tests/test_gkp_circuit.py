import copy
import json
from pathlib import Path

import numpy as np
import pytest

from lidmas.campaign import compile_plan, to_sigma, validate
from lidmas.gkp_circuit import (RotatedLayout, calibrate, noh_case1_widths, run_point,
                                simulate, syndrome_bits)
from lidmas.gkp_reference import gf2_rank

CAMPAIGNS = Path(__file__).resolve().parents[2] / "examples/thesis/campaigns"


@pytest.mark.parametrize("d", [3, 5, 7])
def test_rotated_layout_encodes_one_qubit_with_commuting_checks(d):
    lay = RotatedLayout(d)
    assert lay.hz.shape == lay.hx.shape == ((d * d - 1) // 2, d * d)
    assert not ((lay.hz.astype(int) @ lay.hx.T.astype(int)) % 2).any()
    assert d * d - gf2_rank(lay.hz) - gf2_rank(lay.hx) == 1
    # every check touched once per used step, every data mode at most once per step
    for steps, h in ((lay.z_steps, lay.hz), (lay.x_steps, lay.hx)):
        for c in range(h.shape[0]):
            assert sorted(steps[:, c][steps[:, c] >= 0]) == sorted(np.nonzero(h[c])[0])


def test_case1_widths_match_noh_chamberland():
    d = 5
    lay = RotatedLayout(d)
    cal = calibrate(lay, 1.0, 0.0, 40000, seed=3)
    noh = noh_case1_widths(lay, 1.0)
    for key in ("data_q", "data_p"):
        assert np.allclose(cal[key][1:d] ** 2, noh[key], rtol=0.04)
    # vertical widths: 4 sigma_gkp^2 on boundary checks, 7 sigma_gkp^2 in the bulk (Eq. B32)
    for key in ("syn_z", "syn_x"):
        assert set(np.rint(cal[key][1:d] ** 2).astype(int).ravel()) == {4, 7}


def test_noiseless_circuit_has_trivial_syndrome_and_no_failure():
    lay = RotatedLayout(5)
    rec = simulate(lay, 0.0, 0.0, 10, np.random.default_rng(1))
    assert not syndrome_bits(rec.syn_z).any() and not syndrome_bits(rec.syn_x).any()
    r = run_point(5, 1e-6, 0.0, 200, "analog", seed=2)
    assert r.fail_x == r.fail_z == 0


def test_logical_rate_falls_with_distance_below_threshold():
    a = run_point(3, 0.15, 0.0, 4000, "analog", seed=4)
    b = run_point(7, 0.15, 0.0, 4000, "analog", seed=4)
    assert b.fail_x + b.fail_z < a.fail_x + a.fail_z


def _circuit_campaign():
    return json.loads((CAMPAIGNS / "circuit_crossing_analog.json").read_text())


def test_circuit_campaign_compiles_to_reference_circuit_engine():
    c = _circuit_campaign()
    assert validate(c).ok
    plan = compile_plan(c)
    assert plan["command"][2] == "lidmas.gkp_circuit"
    assert all(p["sigma_circuit"] == 0.0 for p in plan["points"])


def test_circuit_campaign_compiles_to_cpp_engine():
    c = _circuit_campaign()
    c["execution"]["engine"] = "cpp"
    assert validate(c).ok
    plan = compile_plan(c, cpp_binary="lidmas_gkp")
    cmd = plan["command"]
    assert cmd[:2] == ["lidmas_gkp", "--noise=circuit_level"]
    assert "--sigma-gkp=0.184,0.187,0.19,0.193,0.196" in cmd and "--decoder=analog" in cmd


def test_squeezing_loss_maps_loss_to_circuit_noise():
    c = _circuit_campaign()
    c["physics"] = {"parameterization": "squeezing_loss",
                    "grid": {"squeezing_db": [12.0], "eta": [0.999]},
                    "conventions": c["physics"]["conventions"]}
    plan = compile_plan(c)
    p = plan["points"][0]
    assert abs(p["sigma_gkp"] - to_sigma("squeezing_db", 12.0)) < 1e-12
    assert abs(p["sigma_circuit"] - to_sigma("loss", 0.999)) < 1e-12


@pytest.mark.parametrize("mutate,needle", [
    (lambda c: c["program"].update(code="planar_surface"), "rotated surface code"),
    (lambda c: c["program"].update(distances=[7, 8]), "odd distances"),
    (lambda c: c["physics"].update(sigma_circuit=1.5), "sigma_circuit"),
    (lambda c: c["program"].update(noise_model="code_capacity"), "rotated_surface is only"),
    (lambda c: c.update(ir_version="0.1"), "requires ir_version 0.2"),
])
def test_invalid_circuit_campaigns_are_rejected(mutate, needle):
    c = _circuit_campaign()
    mutate(c)
    rep = validate(c)
    assert not rep.ok
    assert any(needle in e for e in rep.errors), rep.errors
