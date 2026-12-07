"""Direct test of the circuit-level fits at d = 21 (C++ engine).

    python examples/thesis/direct_circuit_d21.py

Compares the measured per-sector logical error rates of the campaigns
direct-circuit-analog-d21 and direct-circuit-hard-d21 with the predictions
recorded before the runs (results/thesis_circuit/direct-circuit-d21-predictions.json),
and converts the ratio into squeezing: the width at which the fit predicts
the measured rate, compared with the width actually simulated.
Writes results/thesis_circuit/direct-circuit-d21-comparison.json.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "thesis"))
sys.path.insert(0, str(ROOT / "python"))
from tolerance_budget import sigma_required  # noqa: E402

from lidmas.gkp_reference import db_from_sigma, wilson  # noqa: E402

RES = ROOT / "results" / "thesis_circuit"
FITS = {"direct-circuit-analog-d21": "circuit-budget-analog", "direct-circuit-hard-d21": "circuit-budget-hard"}


def main() -> int:
    pred = json.loads((RES / "direct-circuit-d21-predictions.json").read_text())
    fits = json.loads((RES / "budget" / "circuit_fits.json").read_text())
    out = {"d": 21, "rows": []}
    for camp, fitname in FITS.items():
        p = RES / f"{camp}.csv"
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            continue
        man = json.loads((RES / f"{camp}.json").read_text())
        for r in csv.DictReader(p.open()):
            sg = float(r["sigma_gkp"])
            k = int(r["fail_x"]) + int(r["fail_z"])
            n = 2 * int(r["shots"])
            lo, hi = wilson(k, n)
            pr = pred["campaigns"][camp]["pred"][str(sg)]
            # width at which the main fit predicts the measured rate: the squeezing error of the fit
            s_fit = sigma_required(fits[fitname], 21, k / n) if k else float("nan")
            row = dict(campaign=camp, campaign_hash=man.get("campaign_hash"), sigma_gkp=sg,
                       db=db_from_sigma(sg), shots=int(r["shots"]), failures=k, p_meas=k / n,
                       p_lo=lo, p_hi=hi, p_pred=pr, ratio_pred_meas=pr / (k / n) if k else float("inf"),
                       pred_in_interval=lo <= pr <= hi,
                       p_pred_d7=pred["campaigns"][camp]["pred_d7"][str(sg)],
                       db_error=db_from_sigma(s_fit) - db_from_sigma(sg) if k else float("nan"),
                       seconds=float(r["seconds"]))
            out["rows"].append(row)
            print(f"{camp} sigma={sg} ({row['db']:.2f} dB): {k} failures, p={k / n:.3g} "
                  f"[{lo:.3g}, {hi:.3g}], predicted {pr:.3g} (ratio {row['ratio_pred_meas']:.2f}, "
                  f"d>=7 fit {row['p_pred_d7']:.3g}), squeezing error of fit {row['db_error']:+.3f} dB, "
                  f"{row['seconds'] / 60:.1f} min")
    (RES / "direct-circuit-d21-comparison.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
