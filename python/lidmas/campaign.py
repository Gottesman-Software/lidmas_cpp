"""Campaign IR v0: validate, compile, and run surface-GKP campaigns.

A campaign is a JSON document with five blocks, mirroring the thesis'
Campaign = (Program, Physics, Decoder, Execution, Record):

  {
    "ir_version": "0.1",
    "name": "code-capacity-hard",
    "program":   {"code": "planar_surface", "distances": [5, 7, 9],
                  "noise_model": "code_capacity", "sectors": ["X", "Z"]},
    "physics":   {"parameterization": "sigma" | "squeezing_db" | "loss",
                  "values": [..] | "range": [start, stop, step],
                  "conventions": "vac1/2;sdb=-10log10(D2);s2=D2/2"},
    "decoder":   {"name": "mwpm", "mode": "hard" | "analog", "prior": "matched"},
    "execution": {"engine": "reference" | "cpp", "shots": 10000, "seed": 1,
                  "threads": 8, "tier": "T0" | "T1" | "T2" | "T3"},
    "record":    {"out_dir": "results/..."}
  }

Validation runs in passes (structure, semantics, tier policy); every error is
reported with a JSON path. `compile` turns a valid campaign into a concrete
run plan (per-point sigma, seeds, engine command) and a content hash that is
recorded in every output manifest. Agents (LLM4QEC) propose campaigns in this
format; nothing runs unless validation passes.

CLI:  python -m lidmas.campaign validate|plan|run CAMPAIGN.json
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

IR_VERSION = "0.1"
CONVENTIONS = "vac1/2;sdb=-10log10(D2);s2=D2/2"
SUPPORTED = {
    "code": {"planar_surface"},
    "noise_model": {"code_capacity"},
    "parameterization": {"sigma", "squeezing_db", "loss"},
    "decoder": {"mwpm"},
    "mode": {"hard", "analog"},
    "prior": {"matched"},
    "engine": {"reference", "cpp"},
    "tier": {"T0", "T1", "T2", "T3"},
}
MIN_SHOTS = {"T0": 1, "T1": 1000, "T2": 10000, "T3": 40000}


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def err(self, path: str, msg: str) -> None:
        self.errors.append(f"{path}: {msg}")

    def warn(self, path: str, msg: str) -> None:
        self.warnings.append(f"{path}: {msg}")


def _need(rep: Report, obj: dict, path: str, key: str, typ):
    if key not in obj:
        rep.err(f"{path}.{key}", "missing")
        return None
    val = obj[key]
    if typ is int and isinstance(val, bool):
        rep.err(f"{path}.{key}", "expected integer")
        return None
    if not isinstance(val, typ):
        rep.err(f"{path}.{key}", f"expected {getattr(typ, '__name__', typ)}")
        return None
    return val


def _enum(rep: Report, val, path: str, kind: str) -> None:
    if val is not None and val not in SUPPORTED[kind]:
        rep.err(path, f"unsupported value {val!r}; supported: {sorted(SUPPORTED[kind])}")


def physics_values(phys: dict) -> list[float]:
    if "values" in phys:
        return [float(v) for v in phys["values"]]
    a, b, s = (float(x) for x in phys["range"])
    k = int(round((b - a) / s))
    return [round(a + i * s, 10) for i in range(k + 1)]


def to_sigma(param: str, value: float) -> float:
    if param == "sigma":
        return value
    if param == "squeezing_db":
        return math.sqrt(10.0 ** (-value / 10.0) / 2.0)
    if param == "loss":
        return math.sqrt((1.0 - value) / value)
    raise ValueError(param)


def validate(c: dict) -> Report:
    rep = Report()
    # Pass 1: structure
    if not isinstance(c, dict):
        rep.err("$", "campaign must be a JSON object")
        return rep
    ver = _need(rep, c, "$", "ir_version", str)
    if ver is not None and ver != IR_VERSION:
        rep.err("$.ir_version", f"unsupported IR version {ver!r} (expected {IR_VERSION})")
    _need(rep, c, "$", "name", str)
    blocks = {}
    for b in ("program", "physics", "decoder", "execution", "record"):
        blocks[b] = _need(rep, c, "$", b, dict) or {}
    pr, ph, de, ex, rc = (blocks[b] for b in ("program", "physics", "decoder", "execution", "record"))

    _enum(rep, _need(rep, pr, "$.program", "code", str), "$.program.code", "code")
    _enum(rep, _need(rep, pr, "$.program", "noise_model", str), "$.program.noise_model", "noise_model")
    ds = _need(rep, pr, "$.program", "distances", list)
    sectors = pr.get("sectors", ["X", "Z"])
    param = _need(rep, ph, "$.physics", "parameterization", str)
    _enum(rep, param, "$.physics.parameterization", "parameterization")
    conv = _need(rep, ph, "$.physics", "conventions", str)
    _enum(rep, _need(rep, de, "$.decoder", "name", str), "$.decoder.name", "decoder")
    mode = _need(rep, de, "$.decoder", "mode", str)
    _enum(rep, mode, "$.decoder.mode", "mode")
    _enum(rep, de.get("prior", "matched"), "$.decoder.prior", "prior")
    engine = _need(rep, ex, "$.execution", "engine", str)
    _enum(rep, engine, "$.execution.engine", "engine")
    shots = _need(rep, ex, "$.execution", "shots", int)
    _need(rep, ex, "$.execution", "seed", int)
    tier = _need(rep, ex, "$.execution", "tier", str)
    _enum(rep, tier, "$.execution.tier", "tier")
    threads = ex.get("threads", 1)
    _need(rep, rc, "$.record", "out_dir", str)

    # Pass 2: semantics
    if ds is not None:
        if not ds or not all(isinstance(d, int) and not isinstance(d, bool) for d in ds):
            rep.err("$.program.distances", "must be a non-empty list of integers")
        else:
            for i, d in enumerate(ds):
                if d < 3:
                    rep.err(f"$.program.distances[{i}]", "distance must be >= 3")
            if len(set(ds)) != len(ds):
                rep.err("$.program.distances", "duplicate distances")
            if len(ds) < 2:
                rep.warn("$.program.distances", "a single distance cannot locate a threshold")
    if sorted(sectors) != ["X", "Z"]:
        rep.err("$.program.sectors", "v0.1 decodes both sectors; must be ['X', 'Z']")
    if conv is not None and conv != CONVENTIONS:
        rep.err("$.physics.conventions", f"convention tag {conv!r} does not match engine convention {CONVENTIONS!r}")
    has_v, has_r = "values" in ph, "range" in ph
    if has_v == has_r:
        rep.err("$.physics", "exactly one of 'values' or 'range' is required")
    elif has_r and (not isinstance(ph["range"], list) or len(ph["range"]) != 3 or float(ph["range"][2]) <= 0):
        rep.err("$.physics.range", "must be [start, stop, step] with step > 0")
    elif param in SUPPORTED["parameterization"]:
        try:
            vals = physics_values(ph)
        except (TypeError, ValueError):
            rep.err("$.physics", "values must be numbers")
            vals = []
        for i, v in enumerate(vals):
            p = f"$.physics.values[{i}]"
            if param == "sigma" and not 0 < v < 2:
                rep.err(p, "sigma must be in (0, 2)")
            if param == "loss" and not 0 < v <= 1:
                rep.err(p, "transmissivity eta must be in (0, 1]")
            if param == "squeezing_db" and not -5 < v < 40:
                rep.err(p, "squeezing must be in (-5, 40) dB")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        rep.err("$.execution.threads", "must be a positive integer")

    # Pass 3: tier policy
    if tier in MIN_SHOTS and isinstance(shots, int) and shots < MIN_SHOTS[tier]:
        rep.err("$.execution.shots", f"tier {tier} requires at least {MIN_SHOTS[tier]} shots per point")
    if tier == "T3" and engine == "cpp" and not ex.get("agreement_reference"):
        rep.err("$.execution.agreement_reference",
                "tier T3 with the cpp engine requires a reference-path CSV for agreement testing")
    if engine == "cpp" and tier == "T0":
        rep.warn("$.execution.engine", "T0 smoke tests normally use the reference engine")
    return rep


def canonical_hash(c: dict) -> str:
    blob = json.dumps(c, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def compile_plan(c: dict, cpp_binary: str = "build-thesis/lidmas_gkp") -> dict:
    rep = validate(c)
    if not rep.ok:
        raise ValueError("invalid campaign:\n  " + "\n  ".join(rep.errors))
    ph, ex = c["physics"], c["execution"]
    vals = physics_values(ph)
    sigmas = [to_sigma(ph["parameterization"], v) for v in vals]
    out = Path(c["record"]["out_dir"]) / f"{c['name']}.csv"
    d_arg = ",".join(str(d) for d in c["program"]["distances"])
    s_arg = ",".join(f"{s:.10g}" for s in sigmas)
    if ex["engine"] == "cpp":
        cmd = [cpp_binary, f"--d={d_arg}", f"--sigma={s_arg}", f"--shots={ex['shots']}",
               f"--decoder={c['decoder']['mode']}", f"--seed={ex['seed']}",
               f"--threads={ex.get('threads', 1)}", f"--out={out}"]
    else:
        cmd = [sys.executable, "-m", "lidmas.gkp_reference", "--d", d_arg, "--sigma", s_arg,
               "--shots", str(ex["shots"]), "--decoder", c["decoder"]["mode"],
               "--seed", str(ex["seed"]), "--out", str(out)]
    return dict(campaign_hash=canonical_hash(c), ir_version=IR_VERSION, tier=ex["tier"],
                points=[dict(d=d, value=v, sigma=s) for d in c["program"]["distances"]
                        for v, s in zip(vals, sigmas)],
                command=cmd, output_csv=str(out), warnings=rep.warnings)


def run(c: dict) -> int:
    plan = compile_plan(c)
    Path(plan["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    if c["execution"]["engine"] == "cpp" and not shutil.which(plan["command"][0]) \
            and not Path(plan["command"][0]).exists():
        print(f"engine binary not found: {plan['command'][0]}", file=sys.stderr)
        return 2
    rc = subprocess.call(plan["command"])
    if rc == 0:
        man = Path(plan["output_csv"]).with_suffix(".json")
        data = json.loads(man.read_text()) if man.exists() else {}
        data.update(campaign=c, campaign_hash=plan["campaign_hash"], ir_version=IR_VERSION)
        man.write_text(json.dumps(data, indent=2))
    return rc


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] not in {"validate", "plan", "run"}:
        print(__doc__.split("CLI:")[1].strip(), file=sys.stderr)
        return 2
    c = json.loads(Path(argv[1]).read_text())
    if argv[0] == "validate":
        rep = validate(c)
        for w in rep.warnings:
            print("warning:", w)
        for e in rep.errors:
            print("error:", e)
        print("VALID" if rep.ok else "INVALID")
        return 0 if rep.ok else 1
    if argv[0] == "plan":
        print(json.dumps(compile_plan(c), indent=2))
        return 0
    return run(c)


if __name__ == "__main__":
    raise SystemExit(main())
