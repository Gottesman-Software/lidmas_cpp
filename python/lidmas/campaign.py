"""Campaign IR (v0.2; v0.1 accepted): validate, compile, and run surface-GKP campaigns.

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
    # v0.2 additions:
    #   "program.noise_model": "phenomenological" (+ optional "rounds", default d)
    #   "physics.parameterization": "squeezing_loss" with
    #       "grid": {"squeezing_db": [..] | {"range": [..]}, "eta": [..] | {"range": [..]}}
    #     sigma_data = sqrt(sigma_sq^2 + sigma_loss^2); sigma_meas = sigma_sq (ancilla)
    #   "physics.sigma_meas": fixed measurement width for parameterization "sigma"
    #   "program.noise_model": "circuit_level" with "program.code": "rotated_surface"
    #     (circuit and noise model of Noh & Chamberland 2020, d noisy rounds + 1 ideal);
    #     the physics value sets the GKP-state width sigma_gkp; circuit noise per time
    #     step comes from "physics.sigma_circuit" (number or "same") or, with
    #     parameterization "squeezing_loss", from the loss: sigma_c^2 = (1-eta)/eta.
    #   Both noisy-round models run on either engine ("reference" or "cpp").
    "decoder":   {"name": "mwpm" | "uf" | "bp" | "bpm", "mode": "hard" | "analog",
                  "prior": "matched", "bp_iters": 30},
    #   uf (weighted union-find), bp (belief propagation) and bpm (belief-matching)
    #   run on the cpp engine only; mwpm runs on both engines.
    "execution": {"engine": "reference" | "cpp", "shots": 10000, "seed": 1,
                  "threads": 8, "tier": "T0" | "T1" | "T2" | "T3"},
    "record":    {"out_dir": "results/..."}
  }

IR v0.3 adds a second program form, logical circuits of GKP qubits
(see lidmas.gkp_logical):

    "program": {"form": "gkp_circuit", "qubits": ["a", "b"],
                "operations": [{"op": "prepare", "qubits": ["a"], "basis": "X"}, ...]}
    "physics": {"parameterization": "sigma" | "squeezing_db", "values" | "range",
                "sigma_gate": 0, "sigma_homodyne": 0, "eta_wait": 1, "conventions": ...}
    "decoder": {"name": "gkp_lattice", "mode": "hard"}
    "execution": engine "reference"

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

IR_VERSION = "0.3"
SUPPORTED_VERSIONS = {"0.1", "0.2", "0.3"}
CONVENTIONS = "vac1/2;sdb=-10log10(D2);s2=D2/2"
SUPPORTED = {
    "code": {"planar_surface", "rotated_surface"},
    "noise_model": {"code_capacity", "phenomenological", "circuit_level"},
    "parameterization": {"sigma", "squeezing_db", "loss", "squeezing_loss"},
    "decoder": {"mwpm", "uf", "bp", "bpm", "gkp_lattice"},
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


def _expand_range(rng) -> list[float]:
    a, b, s = (float(x) for x in rng)
    k = int(round((b - a) / s))
    return [round(a + i * s, 10) for i in range(k + 1)]


def physics_values(phys: dict) -> list[float]:
    if "values" in phys:
        return [float(v) for v in phys["values"]]
    return _expand_range(phys["range"])


def _axis_values(axis) -> list[float]:
    if isinstance(axis, dict):
        return _expand_range(axis["range"])
    return [float(v) for v in axis]


def physics_points(phys: dict, noise_model: str = "code_capacity") -> list[dict]:
    """Expand the physics block into points with sigma (data) and sigma_meas.

    For circuit-level noise, points carry sigma_gkp and sigma_circuit instead.
    """
    param = phys["parameterization"]
    if noise_model == "circuit_level":
        pts = []
        if param == "squeezing_loss":
            for s_db in _axis_values(phys["grid"]["squeezing_db"]):
                for eta in _axis_values(phys["grid"]["eta"]):
                    pts.append(dict(value=[s_db, eta], sigma_gkp=to_sigma("squeezing_db", s_db),
                                    sigma_circuit=to_sigma("loss", eta)))
            return pts
        sc = phys.get("sigma_circuit", 0.0)
        for v in physics_values(phys):
            sg = to_sigma(param, v)
            pts.append(dict(value=v, sigma_gkp=sg, sigma_circuit=sg if sc == "same" else float(sc)))
        return pts
    if param == "squeezing_loss":
        pts = []
        for s_db in _axis_values(phys["grid"]["squeezing_db"]):
            for eta in _axis_values(phys["grid"]["eta"]):
                s_sq = to_sigma("squeezing_db", s_db)
                s_l = to_sigma("loss", eta)
                pts.append(dict(value=[s_db, eta], sigma=math.sqrt(s_sq ** 2 + s_l ** 2), sigma_meas=s_sq))
        return pts
    out = []
    for v in physics_values(phys):
        s = to_sigma(param, v)
        out.append(dict(value=v, sigma=s, sigma_meas=float(phys.get("sigma_meas", s))))
    return out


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
    if ver is not None and ver not in SUPPORTED_VERSIONS:
        rep.err("$.ir_version", f"unsupported IR version {ver!r} (supported: {sorted(SUPPORTED_VERSIONS)})")
    _need(rep, c, "$", "name", str)
    blocks = {}
    for b in ("program", "physics", "decoder", "execution", "record"):
        blocks[b] = _need(rep, c, "$", b, dict) or {}
    pr, ph, de, ex, rc = (blocks[b] for b in ("program", "physics", "decoder", "execution", "record"))
    if "form" in pr:
        _validate_circuit(rep, ver, pr, ph, de, ex, rc)
        return rep

    _enum(rep, _need(rep, pr, "$.program", "code", str), "$.program.code", "code")
    noise = _need(rep, pr, "$.program", "noise_model", str)
    _enum(rep, noise, "$.program.noise_model", "noise_model")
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
    algo = de.get("name")
    if algo == "gkp_lattice":
        rep.err("$.decoder.name", "gkp_lattice decodes gkp_circuit programs only")
    if algo in SUPPORTED["decoder"] and algo != "mwpm" and engine == "reference":
        rep.err("$.decoder.name", f"decoder {algo!r} is implemented on the cpp engine only")
    bpi = de.get("bp_iters")
    if bpi is not None and (isinstance(bpi, bool) or not isinstance(bpi, int) or bpi < 1):
        rep.err("$.decoder.bp_iters", "must be a positive integer")
    elif bpi is not None and algo not in {"bp", "bpm"}:
        rep.err("$.decoder.bp_iters", "only meaningful for decoders bp and bpm")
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
    v01 = ver == "0.1"
    if v01 and noise == "phenomenological":
        rep.err("$.program.noise_model", "phenomenological noise requires ir_version 0.2")
    if v01 and param == "squeezing_loss":
        rep.err("$.physics.parameterization", "squeezing_loss requires ir_version 0.2")
    if noise == "phenomenological":
        if mode is not None and mode != "hard":
            rep.err("$.decoder.mode", "phenomenological noise currently supports hard decoding only")
        rounds = pr.get("rounds")
        if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1):
            rep.err("$.program.rounds", "must be a positive integer")
    elif "rounds" in pr:
        rep.err("$.program.rounds", "only meaningful for phenomenological noise")
    code = pr.get("code")
    circ = noise == "circuit_level"
    if circ:
        if v01:
            rep.err("$.program.noise_model", "circuit_level noise requires ir_version 0.2")
        if code is not None and code != "rotated_surface":
            rep.err("$.program.code", "circuit_level noise is defined for the rotated surface code")
        if param == "loss":
            rep.err("$.physics.parameterization",
                    "circuit_level noise needs a GKP width; use sigma, squeezing_db or squeezing_loss")
        if isinstance(ds, list):
            for i, d in enumerate(ds):
                if isinstance(d, int) and not isinstance(d, bool) and d % 2 == 0:
                    rep.err(f"$.program.distances[{i}]", "the rotated layout needs odd distances")
    elif code == "rotated_surface":
        rep.err("$.program.code", "rotated_surface is only implemented for circuit_level noise")
    if "sigma_circuit" in ph:
        sc = ph["sigma_circuit"]
        if not circ or param == "squeezing_loss":
            rep.err("$.physics.sigma_circuit",
                    "only allowed with circuit_level noise and parameterization sigma or squeezing_db")
        elif sc != "same" and (isinstance(sc, bool) or not isinstance(sc, (int, float)) or not 0 <= sc < 1):
            rep.err("$.physics.sigma_circuit", "must be a number in [0, 1) or 'same'")
    if "sigma_meas" in ph:
        sm = ph["sigma_meas"]
        if noise != "phenomenological" or param != "sigma":
            rep.err("$.physics.sigma_meas", "only allowed with phenomenological noise and parameterization 'sigma'")
        elif isinstance(sm, bool) or not isinstance(sm, (int, float)) or not 0 < sm < 2:
            rep.err("$.physics.sigma_meas", "must be a number in (0, 2)")
    has_v, has_r = "values" in ph, "range" in ph
    if param == "squeezing_loss":
        grid = ph.get("grid")
        if has_v or has_r:
            rep.err("$.physics", "squeezing_loss uses 'grid', not 'values'/'range'")
        if not isinstance(grid, dict):
            rep.err("$.physics.grid", "missing; expected {'squeezing_db': .., 'eta': ..}")
        else:
            for ax, lo_ok in (("squeezing_db", lambda v: -5 < v < 40), ("eta", lambda v: 0 < v <= 1)):
                if ax not in grid:
                    rep.err(f"$.physics.grid.{ax}", "missing")
                    continue
                a = grid[ax]
                try:
                    if isinstance(a, dict):
                        r = a.get("range")
                        if not isinstance(r, list) or len(r) != 3 or float(r[2]) <= 0:
                            raise ValueError
                    vals = _axis_values(a)
                    if not vals:
                        raise ValueError
                except (TypeError, ValueError, KeyError):
                    rep.err(f"$.physics.grid.{ax}", "must be a list of numbers or {'range': [start, stop, step]}")
                    continue
                for i, v in enumerate(vals):
                    if not lo_ok(v):
                        rep.err(f"$.physics.grid.{ax}[{i}]",
                                "squeezing must be in (-5, 40) dB" if ax == "squeezing_db"
                                else "transmissivity eta must be in (0, 1]")
    elif has_v == has_r:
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


CIRCUIT_PARAMS = {"sigma", "squeezing_db"}
CIRCUIT_EXTRAS = {"sigma_gate": (0.0, 1.0, 0.0), "sigma_homodyne": (0.0, 1.0, 0.0), "eta_wait": (0.0, 1.0, 1.0)}


def _validate_circuit(rep: Report, ver, pr: dict, ph: dict, de: dict, ex: dict, rc: dict) -> None:
    """Three passes for the v0.3 program form gkp_circuit."""
    from lidmas import gkp_logical

    # Pass 1: structure
    if ver is not None and ver != "0.3":
        rep.err("$.program.form", "program forms require ir_version 0.3")
    if pr.get("form") != "gkp_circuit":
        rep.err("$.program.form", f"unsupported program form {pr.get('form')!r}; supported: ['gkp_circuit']")
        return
    for k in pr:
        if k not in ("form", "qubits", "operations"):
            rep.err(f"$.program.{k}", "not a field of a gkp_circuit program")
    param = _need(rep, ph, "$.physics", "parameterization", str)
    if param is not None and param not in CIRCUIT_PARAMS:
        rep.err("$.physics.parameterization", f"gkp_circuit programs use one of {sorted(CIRCUIT_PARAMS)}")
    conv = _need(rep, ph, "$.physics", "conventions", str)
    name = _need(rep, de, "$.decoder", "name", str)
    if name is not None and name != "gkp_lattice":
        rep.err("$.decoder.name", "gkp_circuit programs are decoded by 'gkp_lattice' (lattice rounding)")
    mode = _need(rep, de, "$.decoder", "mode", str)
    if mode is not None and mode != "hard":
        rep.err("$.decoder.mode", "gkp_lattice decoding is 'hard'")
    engine = _need(rep, ex, "$.execution", "engine", str)
    if engine is not None and engine != "reference":
        rep.err("$.execution.engine", "gkp_circuit programs run on the reference engine")
    shots = _need(rep, ex, "$.execution", "shots", int)
    _need(rep, ex, "$.execution", "seed", int)
    tier = _need(rep, ex, "$.execution", "tier", str)
    _enum(rep, tier, "$.execution.tier", "tier")
    _need(rep, rc, "$.record", "out_dir", str)

    # Pass 2: semantics (well-formedness of the circuit, physics ranges)
    gkp_logical.check_program(pr, rep.err, rep.warn)
    if conv is not None and conv != CONVENTIONS:
        rep.err("$.physics.conventions", f"convention tag {conv!r} does not match engine convention {CONVENTIONS!r}")
    for k, (lo, hi, _) in CIRCUIT_EXTRAS.items():
        if k in ph:
            v = ph[k]
            ok = not isinstance(v, bool) and isinstance(v, (int, float))
            ok = ok and ((lo < v <= hi) if k == "eta_wait" else (lo <= v < hi))
            if not ok:
                rep.err(f"$.physics.{k}", "must be in (0, 1]" if k == "eta_wait" else "must be in [0, 1)")
    for k in ph:
        if k not in ("parameterization", "values", "range", "conventions", *CIRCUIT_EXTRAS):
            rep.err(f"$.physics.{k}", "not a field of a gkp_circuit physics block")
    has_v, has_r = "values" in ph, "range" in ph
    if has_v == has_r:
        rep.err("$.physics", "exactly one of 'values' or 'range' is required")
    elif has_r and (not isinstance(ph["range"], list) or len(ph["range"]) != 3 or float(ph["range"][2]) <= 0):
        rep.err("$.physics.range", "must be [start, stop, step] with step > 0")
    elif param in CIRCUIT_PARAMS:
        try:
            vals = physics_values(ph)
        except (TypeError, ValueError):
            rep.err("$.physics", "values must be numbers")
            vals = []
        for i, v in enumerate(vals):
            if param == "sigma" and not 0 < v < 2:
                rep.err(f"$.physics.values[{i}]", "sigma must be in (0, 2)")
            if param == "squeezing_db" and not -5 < v < 40:
                rep.err(f"$.physics.values[{i}]", "squeezing must be in (-5, 40) dB")
    if rep.ok:
        lg = gkp_logical.analyse(pr)
        if len(lg.checks) == 0:
            rep.err("$.program.operations",
                    "no parity of the measurement outcomes is deterministic in the ideal circuit; nothing to score")
        else:
            used = lg.checks.any(axis=0)
            for i, (q, b) in enumerate(lg.measurements):
                if not used[i]:
                    rep.warn("$.program.operations",
                             f"the outcome of measuring {q!r} in basis {b} is random and enters no check")

    # Pass 3: tier policy
    if tier in MIN_SHOTS and isinstance(shots, int) and shots < MIN_SHOTS[tier]:
        rep.err("$.execution.shots", f"tier {tier} requires at least {MIN_SHOTS[tier]} shots per point")
    if tier == "T3":
        rep.err("$.execution.tier", "T3 needs an independent engine for agreement; gkp_circuit has one engine (use T2)")


def _compile_circuit(c: dict, rep: Report) -> dict:
    from lidmas import gkp_logical

    ph, ex, pr = c["physics"], c["execution"], c["program"]
    pts = [dict(value=v, sigma_gkp=to_sigma(ph["parameterization"], v)) for v in physics_values(ph)]
    out = Path(c["record"]["out_dir"]) / f"{c['name']}.csv"
    plan_path = out.with_suffix(".plan.json")
    lg = gkp_logical.analyse(pr)
    prim, nmodes = gkp_logical.expand(pr)
    extras = {k: float(ph.get(k, d)) for k, (_, _, d) in CIRCUIT_EXTRAS.items()}
    return dict(campaign_hash=canonical_hash(c), ir_version=c["ir_version"], tier=ex["tier"],
                noise_model="gkp_circuit", points=pts,
                circuit=dict(measurements=[f"{b}_{q}" for q, b in lg.measurements], checks=lg.check_strings,
                             primitive_operations=len(prim), modes=nmodes),
                engine_plan=dict(program=pr, points=pts, shots=ex["shots"], seed=ex["seed"], extras=extras),
                plan_file=str(plan_path),
                command=[sys.executable, "-m", "lidmas.gkp_logical", "--plan", str(plan_path), "--out", str(out)],
                output_csv=str(out), warnings=rep.warnings)


def canonical_hash(c: dict) -> str:
    blob = json.dumps(c, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def compile_plan(c: dict, cpp_binary: str = "build-thesis/lidmas_gkp") -> dict:
    rep = validate(c)
    if not rep.ok:
        raise ValueError("invalid campaign:\n  " + "\n  ".join(rep.errors))
    if "form" in c["program"]:
        return _compile_circuit(c, rep)
    ph, ex, pr = c["physics"], c["execution"], c["program"]
    pts = physics_points(ph, pr["noise_model"])
    out = Path(c["record"]["out_dir"]) / f"{c['name']}.csv"
    d_arg = ",".join(str(d) for d in pr["distances"])
    s_arg = ",".join(f"{p['sigma']:.10g}" for p in pts if "sigma" in p)
    phenom = pr["noise_model"] == "phenomenological"
    algo_args = []
    if c["decoder"]["name"] != "mwpm":
        algo_args = [f"--algo={c['decoder']['name']}"]
        if c["decoder"].get("bp_iters") is not None:
            algo_args.append(f"--bp-iters={c['decoder']['bp_iters']}")
    if pr["noise_model"] == "circuit_level" and ex["engine"] == "cpp":
        cmd = [cpp_binary, "--noise=circuit_level", f"--d={d_arg}",
               "--sigma-gkp=" + ",".join(f"{p['sigma_gkp']:.10g}" for p in pts),
               "--sigma=" + ",".join(f"{p['sigma_circuit']:.10g}" for p in pts),
               f"--shots={ex['shots']}", f"--decoder={c['decoder']['mode']}", f"--seed={ex['seed']}",
               f"--threads={ex.get('threads', 1)}", f"--out={out}"] + algo_args
        return dict(campaign_hash=canonical_hash(c), ir_version=c["ir_version"], tier=ex["tier"],
                    noise_model=pr["noise_model"],
                    points=[dict(d=d, **p) for d in pr["distances"] for p in pts],
                    command=cmd, output_csv=str(out), warnings=rep.warnings)
    if pr["noise_model"] == "circuit_level":
        cmd = [sys.executable, "-m", "lidmas.gkp_circuit", "--d", d_arg,
               "--sigma-gkp", ",".join(f"{p['sigma_gkp']:.10g}" for p in pts),
               "--sigma", ",".join(f"{p['sigma_circuit']:.10g}" for p in pts),
               "--shots", str(ex["shots"]), "--decoder", c["decoder"]["mode"],
               "--seed", str(ex["seed"]), "--workers", str(ex.get("threads", 1)), "--out", str(out)]
        return dict(campaign_hash=canonical_hash(c), ir_version=c["ir_version"], tier=ex["tier"],
                    noise_model=pr["noise_model"],
                    points=[dict(d=d, **p) for d in pr["distances"] for p in pts],
                    command=cmd, output_csv=str(out), warnings=rep.warnings)
    if ex["engine"] == "cpp":
        cmd = [cpp_binary, f"--d={d_arg}", f"--sigma={s_arg}", f"--shots={ex['shots']}",
               f"--decoder={c['decoder']['mode']}", f"--seed={ex['seed']}",
               f"--threads={ex.get('threads', 1)}", f"--out={out}"]
        if phenom:
            cmd[1:1] = ["--noise=phenomenological"]
            cmd += ["--sigma-meas=" + ",".join(f"{p['sigma_meas']:.10g}" for p in pts)]
            if pr.get("rounds") is not None:
                cmd += [f"--rounds={pr['rounds']}"]
        cmd += algo_args
    else:
        cmd = [sys.executable, "-m", "lidmas.gkp_reference", "--d", d_arg, "--sigma", s_arg,
               "--shots", str(ex["shots"]), "--decoder", c["decoder"]["mode"],
               "--seed", str(ex["seed"]), "--workers", str(ex.get("threads", 1)), "--out", str(out)]
        if phenom:
            cmd += ["--noise", "phenomenological",
                    "--sigma-meas", ",".join(f"{p['sigma_meas']:.10g}" for p in pts)]
            if pr.get("rounds") is not None:
                cmd += ["--rounds", str(pr["rounds"])]
    return dict(campaign_hash=canonical_hash(c), ir_version=c["ir_version"], tier=ex["tier"],
                noise_model=pr["noise_model"],
                points=[dict(d=d, **p) if phenom else dict(d=d, value=p["value"], sigma=p["sigma"])
                        for d in pr["distances"] for p in pts],
                command=cmd, output_csv=str(out), warnings=rep.warnings)


def run(c: dict) -> int:
    plan = compile_plan(c)
    Path(plan["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    if "plan_file" in plan:
        Path(plan["plan_file"]).write_text(json.dumps(plan["engine_plan"], indent=1))
    if c["execution"]["engine"] == "cpp" and not shutil.which(plan["command"][0]) \
            and not Path(plan["command"][0]).exists():
        print(f"engine binary not found: {plan['command'][0]}", file=sys.stderr)
        return 2
    rc = subprocess.call(plan["command"])
    if rc == 0:
        man = Path(plan["output_csv"]).with_suffix(".json")
        data = json.loads(man.read_text()) if man.exists() else {}
        data.update(campaign=c, campaign_hash=plan["campaign_hash"], ir_version=c["ir_version"])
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
