"""Belief propagation in the surface engine (`lidmas`): GKP mode and replay.

Both paths decode the two CSS sectors in separate calls. BP must return the
correction of the sector it was asked for, and in GKP mode it needs the flip
probability of the channel as its prior. Skipped if the lidmas binary is not available.
"""
import csv
import json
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


def test_bp_replay_answers_x_checks(tmp_path):
    cfg = json.loads((ROOT / "schemas/surface_decoder_adapter_config.json").read_text())
    (tmp_path / "cfg.json").write_text(json.dumps({**cfg, "distance": 5, "decoder_name": "bp"}))
    req = {"code_id": "surface_d5", "round_index": 0, "n_qubits": 41,
           "events": [{"type": "X", "index": 0, "time_ns": 0}],
           "noise": {"gate_error_rate": 0.004}, "metadata": {}}
    (tmp_path / "req.ndjson").write_text(json.dumps(req) + "\n")
    subprocess.run([str(BIN), "--decoder_io_replay", "--decoder_io_in=req.ndjson", "--decoder_io_out=resp.ndjson",
                    "--decoder_io_config=cfg.json"], check=True, capture_output=True, cwd=tmp_path)
    corr = json.loads((tmp_path / "resp.ndjson").read_text())["correction"]
    assert corr["qubit_flips_z"]  # empty in LiDMaS+ 1.4.1
    assert not corr.get("qubit_flips_x")
