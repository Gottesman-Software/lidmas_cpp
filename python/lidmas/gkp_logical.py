"""Logical circuits of GKP qubits (campaign IR v0.3, program form "gkp_circuit").

Each logical qubit is one GKP mode on the square lattice (vacuum variance 1/2,
lattice spacing sqrt(pi)). A circuit is a list of logical operations:

    prepare (basis Z|X), h, s, x, z, cnot, cz, wait, ec (gadget steane|knill),
    measure (basis Z|X)

Compilation
-----------
* Logical analysis. The ideal circuit is a Clifford circuit with all
  measurements deferrable to the end (no operation may follow a measurement on
  the same qubit). A stabilizer tableau over GF(2) gives the final stabilizer
  group; the parities of measurement outcomes that are deterministic in the
  ideal circuit form the check matrix C (one row per independent parity).
* Expansion into primitive mode operations. Logical gates become Gaussian
  Clifford gates acting on the shift errors: h -> Fourier (q,p) -> (-p,q),
  s -> shear p += q, cnot -> SUM (q_t += q_c, p_c -= p_t), cz -> p_a += q_b,
  p_b += q_a; x and z are ideal displacements (no effect on the errors).
  Correction gadgets are macros:
    steane: ancilla |+> , SUM(data -> anc), homodyne q of anc, data q -= R(m);
            ancilla |0> , SUM(anc -> data), homodyne p of anc, data p += R(m)
    knill:  Bell pair |+>|0> with SUM, Bell measurement of data and the first
            ancilla (SUM, homodyne q and p), Pauli feed-forward on the second
            ancilla, which then carries the logical qubit
  with R(m) the residual of m with respect to the lattice sqrt(pi) Z.

Noise (one Gaussian per quadrature, independent): every prepared GKP state
(data and ancilla) has shift width sigma_gkp; every Gaussian gate is followed
by sigma_gate on the modes it acts on; every homodyne measurement adds
sigma_homodyne to the measured quadrature; each wait adds the loss variance
(1 - eta)/eta (amplifier convention, as everywhere in this monograph).

Simulation is exact in the error frame: shifts are propagated through the
gates, measurements are decoded by rounding to the lattice, and the flips of
the logical measurement outcomes f are scored against C: a shot fails if
C f != 0.

CLI:  python -m lidmas.gkp_logical --plan PLAN.json --out OUT.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SQRT_PI = math.sqrt(math.pi)
LOGICAL_OPS = {"prepare", "measure", "h", "s", "x", "z", "cnot", "cz", "wait", "ec"}
TWO_QUBIT = {"cnot", "cz"}
GADGETS = {"steane", "knill"}
MAX_QUBITS = 32
MAX_OPS = 2000
BLOCK = 100_000
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")


# ---------------------------------------------------------------------------
# Well-formedness
# ---------------------------------------------------------------------------
def check_program(pr: dict, err, warn) -> None:
    """Structure and well-formedness of a gkp_circuit program block.

    err(path, msg) / warn(path, msg) report findings with JSON paths.
    """
    qubits = pr.get("qubits")
    ops = pr.get("operations")
    if not isinstance(qubits, list) or not qubits:
        err("$.program.qubits", "must be a non-empty list of qubit names")
        qubits = []
    if not isinstance(ops, list) or not ops:
        err("$.program.operations", "must be a non-empty list")
        ops = []
    if len(qubits) > MAX_QUBITS:
        err("$.program.qubits", f"at most {MAX_QUBITS} qubits")
    if len(ops) > MAX_OPS:
        err("$.program.operations", f"at most {MAX_OPS} operations")
    declared = set()
    for i, q in enumerate(qubits):
        if not isinstance(q, str) or not _NAME.match(q):
            err(f"$.program.qubits[{i}]", "names start with a letter and use letters, digits and '_' (max 32)")
        elif q in declared:
            err(f"$.program.qubits[{i}]", f"duplicate qubit {q!r}")
        else:
            declared.add(q)
    state = {q: "new" for q in declared}  # new -> live -> measured
    for i, op in enumerate(ops):
        p = f"$.program.operations[{i}]"
        if not isinstance(op, dict):
            err(p, "must be an object")
            continue
        name = op.get("op")
        if name not in LOGICAL_OPS:
            err(f"{p}.op", f"unknown operation {name!r}; supported: {sorted(LOGICAL_OPS)}")
            continue
        qs = op.get("qubits")
        if not isinstance(qs, list) or not qs:
            err(f"{p}.qubits", "must be a non-empty list")
            continue
        if name in TWO_QUBIT and len(qs) != 2:
            err(f"{p}.qubits", f"{name} acts on exactly two qubits [control, target]")
            continue
        if len(set(map(str, qs))) != len(qs):
            err(f"{p}.qubits", "a qubit appears twice in one operation")
            continue
        allowed = {"op", "qubits"} | ({"basis"} if name in ("prepare", "measure") else set()) \
            | ({"gadget"} if name == "ec" else set())
        for k in op:
            if k not in allowed:
                err(f"{p}.{k}", f"not a field of operation {name!r}")
        if name in ("prepare", "measure") and op.get("basis") not in ("Z", "X"):
            err(f"{p}.basis", "must be 'Z' or 'X'")
        if name == "ec" and op.get("gadget") not in GADGETS:
            err(f"{p}.gadget", f"must be one of {sorted(GADGETS)}")
        for j, q in enumerate(qs):
            qp = f"{p}.qubits[{j}]"
            if q not in declared:
                err(qp, f"undeclared qubit {q!r}")
                continue
            st = state[q]
            if name == "prepare":
                if st != "new":
                    err(qp, f"qubit {q!r} is prepared twice")
                state[q] = "live"
            elif st == "new":
                err(qp, f"qubit {q!r} is used before it is prepared")
            elif st == "measured":
                err(qp, f"qubit {q!r} is used after its measurement")
            elif name == "measure":
                state[q] = "measured"
    for q, st in sorted(state.items()):
        if st == "new":
            err("$.program.qubits", f"qubit {q!r} is never prepared")
        elif st == "live":
            err("$.program.operations", f"qubit {q!r} is never measured; every qubit must end in a measurement")


# ---------------------------------------------------------------------------
# Logical (stabilizer) analysis
# ---------------------------------------------------------------------------
@dataclass
class Logical:
    qubits: list[str]
    measurements: list[tuple[str, str]]          # (qubit, basis) in order
    checks: np.ndarray                           # r x k over GF(2)
    check_strings: list[str] = field(default_factory=list)


def _gf2_nullspace(a: np.ndarray) -> np.ndarray:
    """Basis of {x : a x = 0} over GF(2), as rows."""
    a = (a.copy() % 2).astype(np.uint8)
    rows, cols = a.shape
    pivots = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if a[i, c]), None)
        if piv is None:
            continue
        a[[r, piv]] = a[[piv, r]]
        for i in range(rows):
            if i != r and a[i, c]:
                a[i] ^= a[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    free = [c for c in range(cols) if c not in pivots]
    basis = []
    for f in free:
        x = np.zeros(cols, dtype=np.uint8)
        x[f] = 1
        for i, c in enumerate(pivots):
            x[c] = a[i, f]
        basis.append(x)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), cols)


def analyse(pr: dict) -> Logical:
    qubits = list(pr["qubits"])
    n = len(qubits)
    idx = {q: i for i, q in enumerate(qubits)}
    gens: list[np.ndarray] = []   # symplectic vectors [x(n) | z(n)]
    meas: list[tuple[str, str]] = []
    pvec: list[np.ndarray] = []

    def single(q: int, basis: str) -> np.ndarray:
        v = np.zeros(2 * n, dtype=np.uint8)
        v[q if basis == "X" else n + q] = 1
        return v

    for op in pr["operations"]:
        name = op["op"]
        qs = [idx[q] for q in op["qubits"]]
        if name == "prepare":
            for q in qs:
                gens.append(single(q, op["basis"]))
        elif name == "measure":
            for q, qn in zip(qs, op["qubits"]):
                meas.append((qn, op["basis"]))
                pvec.append(single(q, op["basis"]))
        elif name in ("h", "s"):
            for g in gens:
                for q in qs:
                    if name == "h":
                        g[q], g[n + q] = g[n + q], g[q]
                    else:
                        g[n + q] ^= g[q]
        elif name == "cnot":
            c, t = qs
            for g in gens:
                g[t] ^= g[c]
                g[n + c] ^= g[n + t]
        elif name == "cz":
            a, b = qs
            for g in gens:
                g[n + a] ^= g[b]
                g[n + b] ^= g[a]
        # x, z, wait, ec: logical identity on the stabilizer group (up to signs)
    k = len(pvec)
    # P = sum a_i P_i lies in the (Lagrangian) stabilizer space iff it commutes with every generator
    sym = np.zeros((len(gens), k), dtype=np.uint8)
    for j, g in enumerate(gens):
        for i, pv in enumerate(pvec):
            sym[j, i] = (int(np.dot(g[:n], pv[n:])) + int(np.dot(g[n:], pv[:n]))) % 2
    checks = _gf2_nullspace(sym) if k else np.zeros((0, 0), dtype=np.uint8)
    strings = [" ".join(f"{meas[i][1]}_{meas[i][0]}" for i in range(k) if row[i]) for row in checks]
    return Logical(qubits, meas, checks, strings)


# ---------------------------------------------------------------------------
# Expansion into primitive mode operations
# ---------------------------------------------------------------------------
def expand(pr: dict) -> tuple[list[tuple], int]:
    """Primitive operations on modes and the number of modes.

    Primitives: ("prep", m), ("sum", c, t), ("cz", a, b), ("fourier", m),
    ("shear", m), ("wait", m), ("meas", m, quad, reg), ("ff_res", m, quad, reg, sign),
    ("ff_pauli", m, quad, reg), ("out", m, quad, k).
    """
    mode = {q: i for i, q in enumerate(pr["qubits"])}
    nmodes = len(mode)
    nreg = 0
    nout = 0
    prim: list[tuple] = []

    def new_mode() -> int:
        nonlocal nmodes
        nmodes += 1
        return nmodes - 1

    def new_reg() -> int:
        nonlocal nreg
        nreg += 1
        return nreg - 1

    for op in pr["operations"]:
        name = op["op"]
        if name in TWO_QUBIT:
            a, b = (mode[q] for q in op["qubits"])
            prim.append(("sum", a, b) if name == "cnot" else ("cz", a, b))
            continue
        for q in op["qubits"]:
            d = mode[q]
            if name == "prepare":
                prim.append(("prep", d))
            elif name == "h":
                prim.append(("fourier", d))
            elif name == "s":
                prim.append(("shear", d))
            elif name == "wait":
                prim.append(("wait", d))
            elif name == "measure":
                prim.append(("out", d, "q" if op["basis"] == "Z" else "p", nout))
                nout += 1
            elif name == "ec" and op["gadget"] == "steane":
                a = new_mode()
                r = new_reg()
                prim += [("prep", a), ("sum", d, a), ("meas", a, "q", r), ("ff_res", d, "q", r, -1)]
                b = new_mode()
                r = new_reg()
                prim += [("prep", b), ("sum", b, d), ("meas", b, "p", r), ("ff_res", d, "p", r, +1)]
            elif name == "ec" and op["gadget"] == "knill":
                a1, a2 = new_mode(), new_mode()
                r1, r2 = new_reg(), new_reg()
                prim += [("prep", a1), ("prep", a2), ("sum", a1, a2), ("sum", d, a1),
                         ("meas", a1, "q", r1), ("meas", d, "p", r2),
                         ("ff_pauli", a2, "q", r1), ("ff_pauli", a2, "p", r2)]
                mode[q] = a2
            # x, z: ideal displacements, no effect on the error frame
    return prim, nmodes


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def residual(x: np.ndarray) -> np.ndarray:
    return x - SQRT_PI * np.round(x / SQRT_PI)


def flips(x: np.ndarray) -> np.ndarray:
    return (np.round(x / SQRT_PI).astype(np.int64) & 1).astype(np.uint8)


def simulate(prim: list[tuple], nmodes: int, nout: int, shots: int, rng: np.random.Generator,
             sigma_gkp: float, sigma_gate: float = 0.0, sigma_homodyne: float = 0.0,
             eta_wait: float = 1.0) -> np.ndarray:
    """Flips of the logical measurement outcomes, shape (shots, nout)."""
    q = np.zeros((nmodes, shots))
    p = np.zeros((nmodes, shots))
    reg: dict[int, np.ndarray] = {}
    out = np.zeros((shots, nout), dtype=np.uint8)
    s_wait = math.sqrt((1.0 - eta_wait) / eta_wait) if eta_wait < 1 else 0.0

    def gate_noise(*ms):
        if sigma_gate > 0:
            for m in ms:
                q[m] += rng.normal(0.0, sigma_gate, shots)
                p[m] += rng.normal(0.0, sigma_gate, shots)

    for op in prim:
        kind = op[0]
        if kind == "prep":
            m = op[1]
            q[m] = rng.normal(0.0, sigma_gkp, shots)
            p[m] = rng.normal(0.0, sigma_gkp, shots)
        elif kind == "sum":
            c, t = op[1], op[2]
            q[t] += q[c]
            p[c] -= p[t]
            gate_noise(c, t)
        elif kind == "cz":
            a, b = op[1], op[2]
            pa = p[a] + q[b]
            p[b] += q[a]
            p[a] = pa
            gate_noise(a, b)
        elif kind == "fourier":
            m = op[1]
            q[m], p[m] = -p[m], q[m].copy()
            gate_noise(m)
        elif kind == "shear":
            m = op[1]
            p[m] += q[m]
            gate_noise(m)
        elif kind == "wait":
            if s_wait > 0:
                q[op[1]] += rng.normal(0.0, s_wait, shots)
                p[op[1]] += rng.normal(0.0, s_wait, shots)
        elif kind in ("meas", "out"):
            m, quad = op[1], op[2]
            v = (q if quad == "q" else p)[m]
            if sigma_homodyne > 0:
                v = v + rng.normal(0.0, sigma_homodyne, shots)
            if kind == "meas":
                reg[op[3]] = v
            else:
                out[:, op[3]] = flips(v)
        elif kind == "ff_res":
            m, quad, r, sign = op[1:]
            (q if quad == "q" else p)[m] += sign * residual(reg[r])
        elif kind == "ff_pauli":
            m, quad, r = op[1:]
            (q if quad == "q" else p)[m] += SQRT_PI * np.round(reg[r] / SQRT_PI)
        else:
            raise ValueError(kind)
    return out


def run_point(pr: dict, sigma_gkp: float, shots: int, seed: int, point: int = 0, sigma_gate: float = 0.0,
              sigma_homodyne: float = 0.0, eta_wait: float = 1.0) -> dict:
    lg = analyse(pr)
    prim, nmodes = expand(pr)
    k = len(lg.measurements)
    fail = 0
    per_check = np.zeros(len(lg.checks), dtype=np.int64)
    for b in range((shots + BLOCK - 1) // BLOCK):
        n = min(BLOCK, shots - b * BLOCK)
        rng = np.random.default_rng(np.random.SeedSequence([seed, point, b]))
        f = simulate(prim, nmodes, k, n, rng, sigma_gkp, sigma_gate, sigma_homodyne, eta_wait)
        syn = (f.astype(np.int64) @ lg.checks.T.astype(np.int64)) % 2
        per_check += syn.sum(axis=0)
        fail += int(syn.any(axis=1).sum())
    return dict(shots=shots, failures=fail, per_check=per_check.tolist())


# ---------------------------------------------------------------------------
# Closed forms used for validation
# ---------------------------------------------------------------------------
def _p_odd_shifted(tau: float, s: np.ndarray, kmax: int = 30) -> np.ndarray:
    """P(round((X + s)/sqrt(pi)) odd) for X ~ N(0, tau^2), vectorized in s."""
    from math import erf
    erf_v = np.vectorize(erf)
    tot = np.zeros_like(s)
    for k in range(-kmax, kmax + 1):
        if k % 2 == 0:
            continue
        a = ((k - 0.5) * SQRT_PI - s) / (tau * math.sqrt(2))
        b = ((k + 0.5) * SQRT_PI - s) / (tau * math.sqrt(2))
        tot += 0.5 * (erf_v(b) - erf_v(a))
    return tot


def parity_of_two(tau1: float, tau2: float, sigma_s: float, npts: int = 4001) -> float:
    """P(round((X1+S)/sqrt pi) + round((X2+S)/sqrt pi) odd), X1, X2, S independent
    centred Gaussians of widths tau1, tau2, sigma_s (the common shift S makes the
    two roundings correlated). Trapezoidal quadrature over S."""
    s = np.linspace(-10 * sigma_s, 10 * sigma_s, npts)
    w = np.exp(-s ** 2 / (2 * sigma_s ** 2)) / (sigma_s * math.sqrt(2 * math.pi))
    a, b = _p_odd_shifted(tau1, s), _p_odd_shifted(tau2, s)
    return float(np.trapezoid(w * (a * (1 - b) + (1 - a) * b), s))


def _w(*xs: float) -> float:
    return max(math.sqrt(sum(x * x for x in xs)), 1e-12)


def exact_steane(sigma: float, sigma_h: float = 0.0, basis: str = "Z") -> float:
    """prepare, ec steane, measure, all in one basis (no gate noise, no loss).

    Z: k = round((u_d + s)/sqrt pi), s = u_a + n1; final round((u_b + n2 - s)/sqrt pi).
    X: the first SUM adds the q-ancilla's p shift to the data before the p
       correction: k = round((u_a - u_d + s)/sqrt pi), s = u_b + n1; final round((n2 + s)/sqrt pi).
    """
    if basis == "Z":
        return parity_of_two(_w(sigma), _w(sigma, sigma_h), _w(sigma, sigma_h))
    return parity_of_two(_w(sigma, sigma), _w(sigma_h), _w(sigma, sigma_h))


def exact_knill(sigma: float, sigma_h: float = 0.0, basis: str = "Z") -> float:
    """prepare, ec knill, measure, all in one basis (no gate noise, no loss).

    Z: k = round((u_d + n1 + v1)/sqrt pi), final round((v2 + n2 + v1)/sqrt pi), common v1 (q).
    X: k = round((u_d - v1 + n1 + v2)/sqrt pi), final round((n2 + v2)/sqrt pi), common v2 (p).
    """
    if basis == "Z":
        return parity_of_two(_w(sigma, sigma_h), _w(sigma, sigma_h), _w(sigma))
    return parity_of_two(_w(sigma, sigma, sigma_h), _w(sigma_h), _w(sigma))


def exact_steane_z(sigma: float, sigma_h: float = 0.0) -> float:
    return exact_steane(sigma, sigma_h, "Z")


def exact_knill_z(sigma: float, sigma_h: float = 0.0) -> float:
    return exact_knill(sigma, sigma_h, "Z")


def exact_bell_zz(sigma: float, sigma_h: float = 0.0) -> float:
    """prepare a X, b Z, cnot a b, measure Z Z; check Z_a Z_b."""
    return parity_of_two(_w(sigma_h), _w(sigma, sigma_h), _w(sigma))


# ---------------------------------------------------------------------------
# Plan execution
# ---------------------------------------------------------------------------
def run_plan(plan: dict, out: Path) -> int:
    pr = plan["program"]
    lg = analyse(pr)
    prim, nmodes = expand(pr)
    ex = plan["extras"]
    rows = []
    t_all = time.perf_counter()
    for i, pt in enumerate(plan["points"]):
        t0 = time.perf_counter()
        r = run_point(pr, pt["sigma_gkp"], plan["shots"], plan["seed"], i, ex["sigma_gate"],
                      ex["sigma_homodyne"], ex["eta_wait"])
        k, n = r["failures"], r["shots"]
        z = 1.959963984540054
        ph = k / n
        den = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / den
        hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        rows.append(dict(value=pt["value"], sigma_gkp=pt["sigma_gkp"],
                         db=-10 * math.log10(2 * pt["sigma_gkp"] ** 2), sigma_gate=ex["sigma_gate"],
                         sigma_homodyne=ex["sigma_homodyne"], eta_wait=ex["eta_wait"], shots=n, seed=plan["seed"],
                         failures=k, ler=ph, ler_lo=max(0.0, c - hw), ler_hi=min(1.0, c + hw),
                         per_check=";".join(map(str, r["per_check"])), seconds=time.perf_counter() - t0))
        print(f"sigma_gkp={pt['sigma_gkp']:.6g}: {k}/{n} failures ({ph:.4g})", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    man = dict(tool="lidmas.gkp_logical", form="gkp_circuit", qubits=lg.qubits,
               measurements=[f"{b}_{q}" for q, b in lg.measurements], checks=lg.check_strings,
               primitive_operations=len(prim), modes=nmodes, block_size=BLOCK,
               noise="GKP states sigma_gkp; Gaussian gates + sigma_gate; homodyne + sigma_homodyne; "
                     "wait + (1-eta)/eta", wall_seconds=time.perf_counter() - t_all,
               conventions="vacuum variance 1/2; s_dB=-10log10(2 sigma^2); lattice sqrt(pi)")
    out.with_suffix(".json").write_text(json.dumps(man, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return run_plan(json.loads(Path(a.plan).read_text()), Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
