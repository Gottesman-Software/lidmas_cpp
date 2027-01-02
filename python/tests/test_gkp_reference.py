"""Correctness tests for the surface-GKP reference simulator."""
import csv
import itertools
import json
import math

import numpy as np
import pytest

from lidmas.gkp_reference import (
    PlanarSurfaceCode,
    code_dimension,
    gkp_flip_probability,
    main,
    run_point,
    sample_gkp,
    sigma_from_db,
    sigma_from_loss,
    single_mode_logical_error,
)


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_code_parameters(d):
    code = PlanarSurfaceCode(d)
    assert code.n == d * d + (d - 1) ** 2
    assert code_dimension(code) == 1
    # X and Z checks commute.
    assert not ((code.hx.astype(int) @ code.hz.T.astype(int)) % 2).any()
    # Logical X commutes with Z checks, logical Z with X checks, and they anticommute.
    assert not ((code.hz.astype(int) @ code.x_logical) % 2).any()
    assert not ((code.hx.astype(int) @ code.z_logical) % 2).any()
    assert int(code.x_logical @ code.z_logical) % 2 == 1
    assert code.x_logical.sum() == d and code.z_logical.sum() == d


def _min_logical_weight(h, logical, n, wmax):
    """Smallest weight error with trivial syndrome that flips the logical."""
    for w in range(1, wmax + 1):
        for supp in itertools.combinations(range(n), w):
            e = np.zeros(n, dtype=np.uint8)
            e[list(supp)] = 1
            if not ((h @ e) % 2).any() and int(e @ logical) % 2 == 1:
                return w
    return None


def test_distance_d3_bruteforce():
    code = PlanarSurfaceCode(3)
    assert _min_logical_weight(code.hz, code.z_logical, code.n, 3) == 3
    assert _min_logical_weight(code.hx, code.x_logical, code.n, 3) == 3


@pytest.mark.parametrize("d", [3, 5])
def test_corrects_all_low_weight_errors(d):
    import pymatching

    code = PlanarSurfaceCode(d)
    t = (d - 1) // 2
    for h, logical in ((code.hz, code.z_logical), (code.hx, code.x_logical)):
        m = pymatching.Matching.from_check_matrix(h)
        for w in range(1, t + 1):
            for supp in itertools.combinations(range(code.n), w):
                e = np.zeros(code.n, dtype=np.uint8)
                e[list(supp)] = 1
                c = m.decode((h @ e) % 2)
                assert int(((e ^ c) @ logical)) % 2 == 0, supp


def test_single_mode_flip_rate_matches_analytics():
    rng = np.random.default_rng(1)
    for sigma in (0.3, 0.45, 0.55):
        flips, _ = sample_gkp(rng, 400000, 1, sigma)
        p = flips.mean()
        exact = single_mode_logical_error(sigma)
        se = math.sqrt(exact * (1 - exact) / 400000)
        assert abs(p - exact) < 5 * se


def test_kzero_approximation_and_conversions():
    s = 0.5
    approx = math.erfc(math.sqrt(math.pi) / (2 * math.sqrt(2) * s))
    assert abs(single_mode_logical_error(s) / approx - 1) < 1e-4
    assert abs(sigma_from_db(10.0) - math.sqrt(0.05)) < 1e-12
    assert abs(sigma_from_loss(0.9) ** 2 - 0.1 / 0.9) < 1e-12


def test_flip_probability_properties():
    sigma = 0.5
    r = np.linspace(-math.sqrt(math.pi) / 2, math.sqrt(math.pi) / 2, 101)
    p = gkp_flip_probability(r, sigma)
    assert np.all(p >= 0) and np.all(p <= 0.5 + 1e-12)
    assert p[50] < p[0]  # most reliable at the lattice point
    assert abs(p[0] - 0.5) < 1e-9  # exactly ambiguous at the cell edge
    # Averaging over r reproduces the single-mode logical error rate.
    rng = np.random.default_rng(3)
    flips, res = sample_gkp(rng, 200000, 1, sigma)
    assert abs(gkp_flip_probability(res[:, 0], sigma).mean() - flips.mean()) < 0.003


def test_analog_beats_hard_below_threshold():
    rx_h, rz_h = run_point(5, 0.45, 3000, "hard", seed=11)
    rx_a, rz_a = run_point(5, 0.45, 3000, "analog", seed=11)
    assert rx_a.failures + rz_a.failures < rx_h.failures + rz_h.failures


def test_phenomenological_corrects_every_single_fault():
    import pymatching
    from lidmas.gkp_reference import PlanarSurfaceCode as Code

    d = 3
    code = Code(d)
    layers = d + 1
    for h, logical in ((code.hz, code.z_logical), (code.hx, code.x_logical)):
        m, n = h.shape
        mt = pymatching.Matching.from_check_matrix(
            h, error_probabilities=0.01, repetitions=layers, measurement_error_probabilities=0.01)
        for layer in range(layers):
            for q in range(n):
                flips = np.zeros((layers, n), np.uint8)
                flips[layer, q] = 1
                cum = np.bitwise_xor.accumulate(flips, axis=0)
                s = (cum @ h.T) % 2
                det = s.copy()
                det[1:] ^= s[:-1]
                pred = mt.decode(det.reshape(-1))
                assert ((cum[-1] ^ pred) @ logical) % 2 == 0
        for r in range(d):
            for k in range(m):
                s = np.zeros((layers, m), np.uint8)
                s[r, k] = 1
                det = s.copy()
                det[1:] ^= s[:-1]
                assert not mt.decode(det.reshape(-1)).any()


def test_phenomenological_noiseless_and_monotone():
    from lidmas.gkp_reference import run_point_phenomenological

    rx, rz = run_point_phenomenological(5, 0.0, 0.0, 500, seed=1)
    assert rx.failures == 0 and rz.failures == 0
    lo = run_point_phenomenological(5, 0.01, 0.01, 4000, seed=2)
    hi = run_point_phenomenological(5, 0.05, 0.05, 4000, seed=2)
    assert lo[0].failures + lo[1].failures < hi[0].failures + hi[1].failures


def test_main_creates_missing_output_directories(tmp_path):
    out = tmp_path / "results" / "nested" / "test.csv"
    assert main(["--d=3", "--sigma=0.5", "--shots=10", f"--out={out}"]) == 0
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["shots"] == "10"
    assert json.loads(out.with_suffix(".json").read_text())["csv"] == out.name


def test_main_rejects_invalid_output_directory_before_simulating(tmp_path, monkeypatch, capsys):
    parent = tmp_path / "not-a-directory"
    parent.write_text("existing file")

    def unexpected_job(task):
        pytest.fail("simulation started before checking the output directory")

    monkeypatch.setattr("lidmas.gkp_reference._run_job", unexpected_job)
    with pytest.raises(SystemExit) as exc:
        main(["--d=3", "--sigma=0.5", "--shots=10", f"--out={parent / 'test.csv'}"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--out" in error and parent.name in error
    assert parent.read_text() == "existing file"
