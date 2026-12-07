"""Graph decoders of the C++ engine (union-find, belief propagation, belief-matching).

Runs the engine's exhaustive self-test (every decoder except plain BP must
correct all errors of weight <= (d-1)/2 for d = 3, 5, 7; union-find must give
a valid correction on dense random space-time syndromes) and checks that the
decoders are ordered as expected on one code-capacity point.
Skipped if the lidmas_gkp binary is not available.
"""
import csv
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("LIDMAS_GKP_BIN", ROOT / "build-thesis" / "lidmas_gkp"))

pytestmark = pytest.mark.skipif(not BIN.exists(), reason=f"{BIN} not built")


def test_self_test_passes():
    r = subprocess.run([str(BIN), "--self-test"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "self-test passed" in r.stdout


def _ler(tmp_path, algo, decoder="hard"):
    out = tmp_path / f"{algo}.csv"
    subprocess.run([str(BIN), "--d=9", "--sigma=0.5", "--shots=20000", f"--decoder={decoder}",
                    f"--algo={algo}", "--seed=3", "--threads=4", f"--out={out}"], check=True, capture_output=True)
    (row,) = csv.DictReader(out.open())
    assert row["algo"] == algo
    return float(row["ler_mean"])


def test_decoder_ordering_code_capacity(tmp_path):
    mwpm, uf, bp, bpm = (_ler(tmp_path, a) for a in ("mwpm", "uf", "bp", "bpm"))
    assert mwpm < uf < bp            # union-find is close to matching; plain BP is far worse
    assert uf < 1.4 * mwpm
    assert abs(bpm - mwpm) < 0.15 * mwpm
