"""Shot-by-shot agreement of the C++ circuit-level decoder with the reference path.

The reference path simulates measurement records; both decoders then decode the
same records with the same effective widths, and the failure flag of every
shot must agree.  Skipped if the lidmas_gkp binary is not available (set
LIDMAS_GKP_BIN or build build-thesis/lidmas_gkp).
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lidmas.gkp_circuit import (RotatedLayout, calibrate, decode_sector, simulate,
                                space_time_graph, syndrome_bits)

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("LIDMAS_GKP_BIN", ROOT / "build-thesis" / "lidmas_gkp"))

pytestmark = pytest.mark.skipif(not BIN.exists(), reason=f"{BIN} not built")


def _fmt(a: np.ndarray) -> str:
    return " ".join(repr(float(x)) for x in np.asarray(a).ravel())


@pytest.mark.parametrize("d,sg,sc", [(5, 0.20, 0.0), (5, 0.17, 0.05), (7, 0.19, 0.02)])
@pytest.mark.parametrize("decoder,weights", [("analog", "llr"), ("hard", "llr"), ("analog", "neglog")])
def test_cpp_decoder_matches_reference_shot_by_shot(tmp_path, d, sg, sc, decoder, weights):
    lay = RotatedLayout(d)
    shots = 300
    cal = calibrate(lay, sg, sc, 4000, seed=5)
    rec = simulate(lay, sg, sc, shots, np.random.default_rng(17))
    rounds = d + 1
    for sector, h, data, syn, fin, wd, ws in (
            ("z", lay.hz, rec.data_q, rec.syn_z, rec.final_q, cal["data_q"], cal["syn_z"]),
            ("x", lay.hx, rec.data_p, rec.syn_x, rec.final_p, cal["data_p"], cal["syn_x"])):
        g = space_time_graph(h, rounds)
        bits = syndrome_bits(syn)
        ref = np.array([decode_sector(g, bits[s:s + 1], data[s:s + 1], syn[s:s + 1], wd, ws,
                                      fin[s:s + 1], decoder, weights) for s in range(shots)])
        inp = tmp_path / f"in_{sector}.txt"
        lines = [f"{d} {sector} {decoder} {weights} {shots}", _fmt(wd), _fmt(ws)]
        for s in range(shots):
            lines.append(_fmt(data[s]) + " " + _fmt(syn[s]) + " " + _fmt(fin[s]))
        inp.write_text("\n".join(lines) + "\n")
        out = tmp_path / f"out_{sector}.txt"
        subprocess.run([str(BIN), "--noise=circuit_level", f"--check-decode={inp}", f"--out={out}"],
                       check=True, capture_output=True)
        cpp = np.array([int(x) for x in out.read_text().split()])
        assert cpp.shape == ref.shape
        assert ref.sum() > 0, "test point should produce some failures"
        assert (cpp == ref).all(), f"sector {sector}: {int((cpp != ref).sum())} of {shots} shots differ"
