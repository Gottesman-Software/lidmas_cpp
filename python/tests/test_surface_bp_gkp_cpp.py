"""Belief propagation in the native GKP mode of the surface engine (`lidmas`).

The GKP path decodes the two CSS sectors in separate calls. BP must return the
correction of the sector it was asked for, and it needs the flip probability of
the GKP channel as its prior. With either one missing, BP fails on almost every
non-trivial syndrome. Skipped if the lidmas binary is not available.
"""
import csv
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("LIDMAS_BIN", ROOT / "build" / "lidmas"))

pytestmark = pytest.mark.skipif(not BIN.exists(), reason=f"{BIN} not built")


def _row(tmp_path, decoder, sigma):
    out = tmp_path / f"{decoder}_{sigma}.csv"
    subprocess.run([str(BIN), "--surface_threshold", "--mode=gkp", f"--decoder={decoder}", "--d=3",
                    f"--sigma_start={sigma}", f"--sigma_end={sigma}", "--sigma_step=0.05",
                    "--gkp_gate=0.005", "--gkp_idle=0.005", "--gkp_loss=0.005", "--gkp_meas=0",
                    "--trials=20000", "--seed=11", "--threads=1", f"--out={out}"],
                   check=True, capture_output=True, cwd=tmp_path)
    (row,) = csv.DictReader(out.open())
    return row


def test_bp_decodes_both_sectors(tmp_path):
    bp, mwpm = (_row(tmp_path, dec, 0.1) for dec in ("bp", "mwpm"))
    assert float(bp["defect_mean"]) == float(mwpm["defect_mean"])  # same noise samples
    # More than a quarter of the trials contain an error at this point. BP
    # corrects most of them; LiDMaS+ 1.4.1 gives 0.155 here.
    assert float(mwpm["ler"]) < float(bp["ler"]) < 0.05
