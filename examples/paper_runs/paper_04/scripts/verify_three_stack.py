#!/usr/bin/env python3
"""Check that Qiskit, Cirq and PennyLane syndrome streams are bit-identical to the LiDMaS+ reference.

For each library, compares decoder_requests_<src>.ndjson and truth_<src>.ndjson line by line
against the lidmas_reference files and writes three_stack_identity.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

SOURCES = ("pennylane", "qiskit", "cirq")
REFERENCE = "lidmas_reference"
EXPECTED_BACKEND = {
    "pennylane": "pennylane_surface_rounds",
    "qiskit": "qiskit_surface_rounds",
    "cirq": "cirq_surface_rounds",
}
PACKAGES = ("qiskit", "cirq-core", "pennylane", "stim", "numpy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        default=str(Path(__file__).resolve().parents[1] / "results" / "three_stack_verification"),
        help="Directory holding the decoder_requests_*.ndjson and truth_*.ndjson files.",
    )
    parser.add_argument("--max-mismatches", type=int, default=5, help="Mismatching line numbers to list.")
    return parser.parse_args()


def read_lines(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_commit(repo_dir: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def compare(src: list[Any], ref: list[Any], key, limit: int) -> tuple[int, list[int]]:
    identical = 0
    mismatches: list[int] = []
    for i in range(max(len(src), len(ref))):
        a = key(src[i]) if i < len(src) else None
        b = key(ref[i]) if i < len(ref) else None
        if a is not None and a == b:
            identical += 1
        elif len(mismatches) < limit:
            mismatches.append(i + 1)  # 1-based line numbers
    return identical, mismatches


def main() -> int:
    args = parse_args()
    d = Path(args.dir)
    ref_req = read_lines(d / f"decoder_requests_{REFERENCE}.ndjson")
    ref_truth = read_lines(d / f"truth_{REFERENCE}.ndjson")

    results: dict[str, Any] = {}
    all_ok = True
    for src in SOURCES:
        req = read_lines(d / f"decoder_requests_{src}.ndjson")
        truth = read_lines(d / f"truth_{src}.ndjson")
        backends = sorted({r.get("metadata", {}).get("source_backend", "") for r in req})
        ev_same, ev_mis = compare(req, ref_req, lambda r: r.get("events"), args.max_mismatches)
        tr_same, tr_mis = compare(truth, ref_truth, lambda r: r.get("x_error_indices"), args.max_mismatches)
        ok = (
            backends == [EXPECTED_BACKEND[src]]
            and len(req) == len(ref_req)
            and ev_same == len(ref_req)
            and tr_same == len(ref_truth)
        )
        all_ok &= ok
        results[src] = {
            "lines": len(req),
            "source_backend": backends,
            "identical_events": ev_same,
            "identical_truth": tr_same,
            "first_mismatches": {"events": ev_mis, "truth": tr_mis},
        }

    report = {
        "library_versions": {p: metadata.version(p) for p in PACKAGES},
        "git_commit": git_commit(Path(__file__).resolve().parent),
        "shots": len(ref_req),
        "reference": {"lines": len(ref_req), "truth_lines": len(ref_truth)},
        "results": results,
        "all_identical": all_ok,
    }
    out = d / "three_stack_identity.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
