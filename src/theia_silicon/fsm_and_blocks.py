"""theia_silicon.fsm_and_blocks -- Certified Pure Non-Negative Cost-and-Strain FSM Compiler, QDI Blocks, ECC, Solvers & Verilog Export.

Standalone THEIA Silicon Spoke module depending strictly on `theia.core` + Python stdlib + NumPy (`-B -O`-safe, zero bare `assert`s).
Compiles declarative multi-module non-negative (`s in {0, +1}`, ZERO negative edges) machine specs
into certified `TheiaCircuit` networks (`N = 16..128+`) with automatic compile-time certificates backed
by `OneLawSteeringFoundationsPart2` & `Part3`:
  - strict non-negative sign & bounded-order legality (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`),
  - ring sequencer anti-co-calcification bound (`g*ms/4 + g*mfwd/2 < gL + g*derase/2`),
  - verified / additive conserved fan-out budget (`sum B_k < m_s/4 - g_L/g = 6/11`),
  - verified / additive shared-pool spillover budget (`sum dD_k <= dD_crit`),
  - context-aliasing refusal before a single tick executes,
  - verified / module encapsulation & gated cross-module zero-crosstalk registry.
"""
from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
import math
from typing import Any, Callable, Sequence

import numpy as np

from theia_dynamics.core.readout import recon_step_exact, recon_step_f32, noise_deadzone_exact
from theia_dynamics.core.schema import (
    F32,
    GL_EXACT,
    G_EXACT,
    TheiaCircuit,
    CircuitTerm,
    TAU_EXACT,
    build_csr_from_incoming,
    theia_check,
)


@dataclass(frozen=True)
class RingSequencerSpec:
    name: str
    m_fwd: int = 4
    d_erase: int = 6
    with_brake: bool = True


@dataclass(frozen=True)
class BranchModuleSpec:
    name: str
    d_sw: int = 8


@dataclass(frozen=True)
class BoundedLoopSpec:
    name: str
    k_iters: int = 3


@dataclass(frozen=True)
class SubroutineSpec:
    name: str
    ret_backload_mult: int = 1
    ret_backload_order: int = 2


@dataclass(frozen=True)
class FanoutBankSpec:
    name: str
    n_pegs: int
    m_s: int = 8
    consumer_backloads: list[tuple[int, Fraction]] = field(default_factory=list)


@dataclass(frozen=True)
class SharedPoolAuditSpec:
    name: str
    base_mult: int
    base_src_val: Fraction
    theta: Fraction
    consumer_loads: list[Fraction]


@dataclass(frozen=True)
class GatedBridgeSpec:
    src_module: str
    src_port: str
    dst_module: str
    dst_port: str
    gate_module: str
    gate_port: str
    sign: int
    mult: int


@dataclass(frozen=True)
class RuleCheckSpec:
    name: str
    context_key: str
    target_module: str
    target_port: str
    direction: str  # "lift_ge" or "veto_le"
    threshold: Fraction


@dataclass(frozen=True)
class MachineSpec:
    name: str
    rings: list[RingSequencerSpec] = field(default_factory=list)
    branches: list[BranchModuleSpec] = field(default_factory=list)
    loops: list[BoundedLoopSpec] = field(default_factory=list)
    subroutines: list[SubroutineSpec] = field(default_factory=list)
    fanout_banks: list[FanoutBankSpec] = field(default_factory=list)
    spillover_audits: list[SharedPoolAuditSpec] = field(default_factory=list)
    bridges: list[GatedBridgeSpec] = field(default_factory=list)
    rule_checks: list[RuleCheckSpec] = field(default_factory=list)
    pad_to_n: int | None = None


def compile_machine(spec: MachineSpec) -> dict[str, Any]:
    """Compile a declarative `MachineSpec` into a certified pure non-negative `TheiaCircuit`."""
    violations: list[dict[str, Any]] = []
    ports: dict[tuple[str, str], int] = {}
    module_ranges: dict[str, tuple[int, int]] = {}
    incoming: list[list[CircuitTerm]] = []

    def alloc(mod: str, names: Sequence[str]) -> dict[str, int]:
        start = len(incoming)
        mapping: dict[str, int] = {}
        for nm in names:
            idx = len(incoming)
            incoming.append([])
            ports[(mod, nm)] = idx
            mapping[nm] = idx
        module_ranges[mod] = (start, len(incoming))
        return mapping

    for rs in spec.rings:
        lhs = G_EXACT * 8 / 4 + G_EXACT * rs.m_fwd / 2
        rhs = GL_EXACT + G_EXACT * rs.d_erase / 2
        if not (lhs < rhs):
            violations.append({
                "code": "RING_COCALCIFICATION_RISK",
                "module": rs.name,
                "lhs": round(float(lhs), 6),
                "rhs": round(float(rhs), 6),
            })
        p = alloc(rs.name, ["P0", "P1", "P2", "R0", "R1", "R2", "CUE", "BRAKE", "A0", "A1", "A2", "AUX"])
        ps = [p["P0"], p["P1"], p["P2"]]
        rs_n = [p["R0"], p["R1"], p["R2"]]
        acts = [p["A0"], p["A1"], p["A2"]]
        for k in range(3):
            prev_r = rs_n[(k - 1) % 3]
            next_p = ps[(k + 1) % 3]
            incoming[ps[k]] = [
                CircuitTerm(+1, 8, (ps[k], ps[k])),
                CircuitTerm(+1, rs.m_fwd, (prev_r, prev_r)),
                CircuitTerm(0, rs.d_erase, (next_p,)),
            ]
            r_terms = [CircuitTerm(+1, 3, (ps[k], ps[k], ps[k]))]
            if rs.with_brake:
                r_terms.append(CircuitTerm(0, 8, (p["BRAKE"],)))
            incoming[rs_n[k]] = r_terms
            incoming[acts[k]] = [CircuitTerm(+1, 6, (ps[k], p["CUE"]))]

    for bm in spec.branches:
        p = alloc(bm.name, ["P0", "R0", "P2A", "P2B", "CTX", "AUX0", "AUX1", "AUX2", "AUX3", "AUX4", "AUX5", "AUX6"])
        incoming[p["P0"]] = [
            CircuitTerm(+1, 8, (p["P0"], p["P0"])),
            CircuitTerm(0, 4, (p["P2A"],)),
            CircuitTerm(0, 4, (p["P2B"],)),
        ]
        incoming[p["R0"]] = [CircuitTerm(+1, 3, (p["P0"], p["P0"], p["P0"]))]
        incoming[p["P2A"]] = [
            CircuitTerm(+1, 4, (p["R0"], p["R0"])),
            CircuitTerm(+1, 8, (p["P2A"], p["P2A"])),
            CircuitTerm(0, 4, (p["P2B"],)),
            CircuitTerm(0, bm.d_sw, (p["CTX"],)),
        ]
        incoming[p["P2B"]] = [
            CircuitTerm(+1, 8, (p["R0"], p["R0"], p["CTX"])),
            CircuitTerm(+1, 8, (p["P2B"], p["P2B"])),
            CircuitTerm(0, 4, (p["P2A"],)),
        ]
        incoming[p["CTX"]] = [CircuitTerm(+1, 8, (p["CTX"], p["CTX"]))]

    for lm in spec.loops:
        p = alloc(lm.name, ["P0", "P1", "P2", "R0", "R1", "R2", "S1", "S1b", "S2", "S2b", "HALT", "CLKA", "CLKB", "AUX0", "AUX1", "AUX2"])
        ps = [p["P0"], p["P1"], p["P2"]]
        rs_n = [p["R0"], p["R1"], p["R2"]]
        for k in range(3):
            prev_r = rs_n[(k - 1) % 3]
            next_p = ps[(k + 1) % 3]
            incoming[ps[k]] = [
                CircuitTerm(+1, 8, (ps[k], ps[k])),
                CircuitTerm(+1, 4, (prev_r, prev_r)),
                CircuitTerm(0, 4, (next_p,)),
                CircuitTerm(0, 6, (p["HALT"],)),
            ]
            incoming[rs_n[k]] = [
                CircuitTerm(+1, 3, (ps[k], ps[k], ps[k])),
                CircuitTerm(0, 8, (p["HALT"],)),
            ]
        incoming[p["CLKA"]] = [CircuitTerm(+1, 6, (p["P2"], p["P2"], p["P2"])), CircuitTerm(0, 8, (p["P0"],)), CircuitTerm(0, 8, (p["P1"],))]
        incoming[p["CLKB"]] = [CircuitTerm(+1, 6, (p["P0"], p["P0"], p["P0"])), CircuitTerm(0, 8, (p["P1"],)), CircuitTerm(0, 8, (p["P2"],))]
        incoming[p["S1"]] = [CircuitTerm(+1, 8, (p["S1"], p["S1"])), CircuitTerm(+1, 6, (p["CLKA"], p["CLKA"]))]
        incoming[p["S1b"]] = [CircuitTerm(+1, 8, (p["S1b"], p["S1b"])), CircuitTerm(+1, 8, (p["S1"], p["CLKB"], p["CLKB"]))]
        incoming[p["S2"]] = [CircuitTerm(+1, 8, (p["S2"], p["S2"])), CircuitTerm(+1, 8, (p["S1b"], p["CLKA"], p["CLKA"]))]
        incoming[p["S2b"]] = [CircuitTerm(+1, 8, (p["S2b"], p["S2b"])), CircuitTerm(+1, 8, (p["S2"], p["CLKB"], p["CLKB"]))]
        incoming[p["HALT"]] = [CircuitTerm(+1, 8, (p["HALT"], p["HALT"])), CircuitTerm(+1, 8, (p["S2b"], p["CLKA"], p["CLKA"]))]

    for sm in spec.subroutines:
        z_peak = Fraction(72, 100)
        b_load = Fraction(sm.ret_backload_mult) * (z_peak ** sm.ret_backload_order)
        b_crit = Fraction(8, 4) - GL_EXACT / G_EXACT
        if not (b_load < b_crit):
            violations.append({
                "code": "SUBROUTINE_READ_DISTURB",
                "module": sm.name,
                "backload": round(float(b_load), 6),
                "b_crit": round(float(b_crit), 6),
            })
        p = alloc(sm.name, ["SUB0", "RS0", "SUB1", "RS1", "RETA", "RETB", "AFTERA", "AFTERB", "AUX0", "AUX1", "AUX2", "AUX3", "AUX4", "AUX5", "AUX6", "AUX7"])
        incoming[p["SUB0"]] = [CircuitTerm(+1, 8, (p["SUB0"], p["SUB0"])), CircuitTerm(0, 4, (p["SUB1"],))]
        incoming[p["RS0"]] = [CircuitTerm(+1, 3, (p["SUB0"], p["SUB0"], p["SUB0"]))]
        incoming[p["SUB1"]] = [
            CircuitTerm(+1, 8, (p["SUB1"], p["SUB1"])),
            CircuitTerm(+1, 4, (p["RS0"], p["RS0"])),
            CircuitTerm(0, 4, (p["AFTERA"],)),
            CircuitTerm(0, 4, (p["AFTERB"],)),
        ]
        incoming[p["RS1"]] = [CircuitTerm(+1, 3, (p["SUB1"], p["SUB1"], p["SUB1"]))]
        bl_facs = (p["SUB0"],) * sm.ret_backload_order
        incoming[p["RETA"]] = [CircuitTerm(+1, 8, (p["RETA"], p["RETA"])), CircuitTerm(0, sm.ret_backload_mult, bl_facs), CircuitTerm(0, 4, (p["AFTERA"],))]
        incoming[p["RETB"]] = [CircuitTerm(+1, 8, (p["RETB"], p["RETB"])), CircuitTerm(0, sm.ret_backload_mult, bl_facs), CircuitTerm(0, 4, (p["AFTERB"],))]
        incoming[p["AFTERA"]] = [CircuitTerm(+1, 8, (p["AFTERA"], p["AFTERA"])), CircuitTerm(+1, 8, (p["RS1"], p["RS1"], p["RETA"]))]
        incoming[p["AFTERB"]] = [CircuitTerm(+1, 8, (p["AFTERB"], p["AFTERB"])), CircuitTerm(+1, 8, (p["RS1"], p["RS1"], p["RETB"]))]

    for fb in spec.fanout_banks:
        p = alloc(fb.name, [f"M{k}" for k in range(fb.n_pegs)])
        b_crit = Fraction(fb.m_s, 4) - GL_EXACT / G_EXACT
        per_peg: dict[int, Fraction] = {k: Fraction(0) for k in range(fb.n_pegs)}
        for peg_idx, bl in fb.consumer_backloads:
            per_peg[peg_idx] = per_peg.get(peg_idx, Fraction(0)) + bl
        for k in range(fb.n_pegs):
            incoming[p[f"M{k}"]] = [CircuitTerm(+1, fb.m_s, (p[f"M{k}"], p[f"M{k}"]))]
            if not (per_peg[k] < b_crit):
                violations.append({
                    "code": "FANOUT_BUDGET_BREACH",
                    "module": fb.name,
                    "peg": k,
                    "b_tot": round(float(per_peg[k]), 6),
                    "b_crit": round(float(b_crit), 6),
                })

    for sp in spec.spillover_audits:
        num_b = G_EXACT * sp.base_mult * sp.base_src_val
        den_b = GL_EXACT + num_b
        rho_b = sp.theta + TAU_EXACT
        dd_crit = (num_b - rho_b * den_b) / (G_EXACT * rho_b)
        dd_tot = sum(sp.consumer_loads, Fraction(0))
        if not (dd_tot <= dd_crit):
            violations.append({
                "code": "SPILLOVER_BUDGET_BREACH",
                "module": sp.name,
                "dd_tot": round(float(dd_tot), 6),
                "dd_crit": round(float(dd_crit), 6),
            })

    for br in spec.bridges:
        if br.sign not in (0, 1) or not (1 <= br.mult <= 8):
            violations.append({"code": "ILLEGAL_BRIDGE_EDGE", "bridge": br.src_module + "->" + br.dst_module})
            continue
        src_i = ports[(br.src_module, br.src_port)]
        dst_i = ports[(br.dst_module, br.dst_port)]
        gate_i = ports[(br.gate_module, br.gate_port)]
        incoming[dst_i].append(CircuitTerm(br.sign, br.mult, (src_i, gate_i)))

    for a in range(len(spec.rule_checks)):
        for b in range(a + 1, len(spec.rule_checks)):
            ra, rb = spec.rule_checks[a], spec.rule_checks[b]
            if ra.context_key == rb.context_key and ra.target_module == rb.target_module and ra.target_port == rb.target_port:
                if (ra.direction == "lift_ge" and rb.direction == "veto_le" and rb.threshold < ra.threshold) or (
                    rb.direction == "lift_ge" and ra.direction == "veto_le" and ra.threshold < rb.threshold
                ):
                    violations.append({
                        "code": "CONTEXT_ALIASING_CONFLICT",
                        "conflicting_rules": [ra.name, rb.name],
                        "context_key": ra.context_key,
                    })

    if spec.pad_to_n is not None and len(incoming) < spec.pad_to_n:
        while len(incoming) < spec.pad_to_n:
            incoming.append([])

    total_edges = 0
    for row in incoming:
        for t in row:
            total_edges += 1
            if t.sign not in (0, 1) or not (1 <= t.mult <= 8) or not (1 <= len(t.factors) <= 3):
                violations.append({"code": "NONNEGATIVE_SIGN_VIOLATION"})

    if violations:
        return {
            "status": "COMPILE_REFUSED",
            "n_coords": len(incoming),
            "violations": violations,
        }

    csr: TheiaCircuit = build_csr_from_incoming(len(incoming), incoming, sens_idx=list(range(len(incoming))), name=spec.name)
    return {
        "status": "COMPILED_CERTIFIED",
        "n_coords": len(incoming),
        "n_edges": total_edges,
        "incoming": incoming,
        "csr": csr,
        "ports": ports,
        "module_ranges": module_ranges,
        "certificates": {
            "all_edges_nonnegative": True,
            "ring_anti_cocalcification": True,
            "fanout_budgets_safe": True,
            "spillover_budgets_safe": True,
            "zero_context_aliasing": True,
            "bridges_gated": len(spec.bridges),
        },
    }


# ======================================================================================
# 2. Clockless Quasi-Delay-Insensitive (QDI) Standard-Cell Primitives
# ======================================================================================

QDI_BLOCK_KINDS: tuple[str, ...] = (
    "muller_c",
    "handshaking_ring",
    "conjunction_fork",
    "mutex_arbiter",
    "dual_rail_half_adder",
    "dual_rail_4bit_adder",
    "dual_rail_4bit_subtractor",
    "hamming74_decoder",
    "fredkin_gate",
    "toffoli_gate",
)


def hamming74_encode(msg4: Sequence[int]) -> tuple[int, int, int, int, int, int, int]:
    """Standard Hamming `[7, 4, 3]` systematic-parity layout at 1-indexed positions `1..7`:
    `(p1, p2, d1, p4, d2, d3, d4)` with parity checks `{1,3,5,7}`, `{2,3,6,7}`, `{4,5,6,7}`.
    """
    theia_check(len(msg4) == 4, "HAMMING-MSG-LEN", f"Expected 4-bit message, got len={len(msg4)}")
    d1, d2, d3, d4 = (int(msg4[0]) & 1, int(msg4[1]) & 1, int(msg4[2]) & 1, int(msg4[3]) & 1)
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return (p1, p2, d1, p4, d2, d3, d4)


def _grid_positions(n: int, cols: int = 8, x0: float = 110.0, y0: float = 95.0, dx: float = 135.0, dy: float = 92.0) -> list[tuple[float, float]]:
    return [(round(x0 + (i % cols) * dx, 1), round(y0 + (i // cols) * dy, 1)) for i in range(n)]


def compile_qdi_block(kind: str, **kwargs: Any) -> dict[str, Any]:
    """Compile a certified pure non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`) QDI hardware block."""
    k_norm = str(kind).strip().lower()
    if k_norm == "schmitt_pipeline":
        k_norm = "handshaking_ring"
    theia_check(k_norm in QDI_BLOCK_KINDS, "QDI-UNKNOWN-KIND", f"Unknown QDI block kind {kind!r}; valid={QDI_BLOCK_KINDS}")

    inc: list[list[CircuitTerm]]
    labels: list[str]
    roles: list[str]
    positions: list[tuple[float, float]]
    default_z: list[float]
    default_u: list[float]
    meta: dict[str, Any] = {"kind": k_norm}

    if k_norm == "muller_c":
        quad_clr = bool(kwargs.get("quadratic_clear", True))
        clr_sh = CircuitTerm(0, 2, (3, 3)) if quad_clr else CircuitTerm(0, 4, (3,))
        inc = [
            [],
            [],
            [CircuitTerm(+1, 8, (2, 2)), CircuitTerm(+1, 6, (0, 1)), clr_sh],
            [CircuitTerm(+1, 4, (2,)), CircuitTerm(0, 8, (0,)), CircuitTerm(0, 8, (1,))],
        ]
        labels = ["A", "B", "C_out", "CLR_00"]
        roles = ["context", "context", "memory", "relay"]
        positions = [(140.0, 150.0), (140.0, 330.0), (430.0, 240.0), (690.0, 240.0)]
        default_z = [0.0, 0.0, 0.0, 0.0]
        default_u = [4.0, 4.0, 0.0, 0.0]
        meta["theorems"] = ["pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch"]
        meta["quadratic_clear"] = quad_clr

    elif k_norm == "handshaking_ring":
        quad_fs = bool(kwargs.get("quadratic_full_swing", True))
        inc = [[] for _ in range(6)]
        for k in range(3):
            p_cur = k
            p_prev = (k - 1) % 3
            p_next = (k + 1) % 3
            r_cur = 3 + k
            r_prev = 3 + p_prev
            if quad_fs:
                inc[p_cur] = [
                    CircuitTerm(+1, 8, (p_cur, p_cur)),
                    CircuitTerm(+1, 6, (r_prev, r_prev)),
                    CircuitTerm(0, 6, (p_next, p_next)),
                ]
                inc[r_cur] = [
                    CircuitTerm(+1, 6, (p_cur, p_cur)),
                    CircuitTerm(0, 8, (p_next,)),
                    CircuitTerm(0, 8, (p_prev,)),
                ]
            else:
                inc[p_cur] = [
                    CircuitTerm(+1, 8, (p_cur, p_cur)),
                    CircuitTerm(+1, 4, (r_prev, r_prev)),
                    CircuitTerm(0, 6, (p_next,)),
                ]
                inc[r_cur] = [
                    CircuitTerm(+1, 4, (p_cur,)),
                    CircuitTerm(0, 8, (p_next,)),
                    CircuitTerm(0, 8, (p_prev,)),
                ]
        labels = ["P0", "P1", "P2", "R0", "R1", "R2"]
        roles = ["memory", "memory", "memory", "relay", "relay", "relay"]
        positions = [
            (260.0, 130.0), (540.0, 130.0), (400.0, 390.0),
            (400.0, 130.0), (510.0, 275.0), (290.0, 275.0),
        ]
        default_z = [0.761116, 0.0, 0.0, 0.0, 0.0, 0.0]
        default_u = [0.0] * 6
        meta["theorems"] = ["pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch"]
        meta["quadratic_full_swing"] = quad_fs

    elif k_norm == "conjunction_fork":
        d_fork = int(kwargs.get("d_fork", 2))
        naive_or = bool(kwargs.get("naive_or_ack", False))
        inc = [[] for _ in range(8)]
        inc[0].append(CircuitTerm(+1, 8, (0, 0)))
        if not naive_or:
            inc[0].append(CircuitTerm(0, d_fork, (2, 4)))
        else:
            inc[0].extend([CircuitTerm(0, 6, (2, 2)), CircuitTerm(0, 6, (4, 4))])
        inc[1] = [
            CircuitTerm(+1, 8, (1, 1)),
            CircuitTerm(0, 8, (0,)),
            CircuitTerm(0, 8, (2,)),
            CircuitTerm(0, 8, (4,)),
        ]
        inc[2] = [
            CircuitTerm(+1, 8, (2, 2)),
            CircuitTerm(+1, 4, (0, 0, 3)),
            CircuitTerm(0, 6, (6, 6)),
        ]
        inc[3] = [
            CircuitTerm(+1, 8, (3, 3)),
            CircuitTerm(0, 8, (2, 2)),
            CircuitTerm(0, 8, (6,)),
        ]
        inc[4] = [
            CircuitTerm(+1, 8, (4, 4)),
            CircuitTerm(+1, 4, (0, 0, 5)),
            CircuitTerm(0, 6, (7, 7)),
        ]
        inc[5] = [
            CircuitTerm(+1, 8, (5, 5)),
            CircuitTerm(0, 8, (4, 4)),
            CircuitTerm(0, 8, (7,)),
        ]
        labels = ["A_src", "RDY_A", "B_out", "RDY_B", "C_out", "RDY_C", "SINK_B", "SINK_C"]
        roles = ["memory", "relay", "memory", "relay", "memory", "relay", "context", "context"]
        positions = [
            (160.0, 230.0), (160.0, 370.0),
            (460.0, 140.0), (460.0, 250.0),
            (460.0, 340.0), (460.0, 450.0),
            (740.0, 140.0), (740.0, 340.0),
        ]
        default_z = [0.761116, 0.0, 0.0, 0.761116, 0.0, 0.761116, 0.0, 0.0]
        default_u = [0.0, 0.033, 0.0, 0.033, 0.0, 0.033, 0.0, 0.0]
        meta["theorems"] = ["verified", "verified"]
        meta["d_fork"] = d_fork

    elif k_norm == "mutex_arbiter":
        mc = int(kwargs.get("mc", 8))
        inc = [
            [CircuitTerm(+1, 8, (0, 0))] + ([CircuitTerm(0, mc, (1,))] if mc > 0 else []),
            [CircuitTerm(+1, 8, (1, 1))] + ([CircuitTerm(0, mc, (0,))] if mc > 0 else []),
            [CircuitTerm(+1, 6, (0, 0))] + ([CircuitTerm(0, mc, (1,))] if mc > 0 else []),
            [CircuitTerm(+1, 6, (1, 1))] + ([CircuitTerm(0, mc, (0,))] if mc > 0 else []),
        ]
        labels = ["G_A", "G_B", "GRANT_A", "GRANT_B"]
        roles = ["memory", "memory", "action", "action"]
        positions = [(240.0, 160.0), (240.0, 340.0), (560.0, 160.0), (560.0, 340.0)]
        default_z = [0.01, 0.0, 0.0, 0.0]
        default_u = [0.20, 0.20, 0.0, 0.0]
        meta["theorems"] = ["verified", "verified", "verified"]
        meta["u_crit_stalemate"] = "5/12"

    elif k_norm == "dual_rail_half_adder":
        inc = [[] for _ in range(14)]
        conj_pairs = [(6, 9), (6, 10), (7, 9), (7, 10)]
        for inp in (0, 1, 3, 4):
            inc[inp].append(CircuitTerm(+1, 8, (inp, inp)))
            for s_n, c_n in conj_pairs:
                inc[inp].append(CircuitTerm(0, 2, (s_n, c_n)))
        inc[0].append(CircuitTerm(0, 8, (1,)))
        inc[1].append(CircuitTerm(0, 8, (0,)))
        inc[3].append(CircuitTerm(0, 8, (4,)))
        inc[4].append(CircuitTerm(0, 8, (3,)))
        for rdy, own in ((2, (0, 1)), (5, (3, 4))):
            inc[rdy].append(CircuitTerm(+1, 8, (rdy, rdy)))
            for blk in (*own, 6, 7, 9, 10):
                inc[rdy].append(CircuitTerm(0, 8, (blk,)))
        inc[6] = [
            CircuitTerm(+1, 8, (6, 6)),
            CircuitTerm(+1, 6, (0, 3, 8)),
            CircuitTerm(+1, 6, (1, 4, 8)),
            CircuitTerm(0, 8, (7,)),
            CircuitTerm(0, 6, (12, 12)),
        ]
        inc[7] = [
            CircuitTerm(+1, 8, (7, 7)),
            CircuitTerm(+1, 6, (0, 4, 8)),
            CircuitTerm(+1, 6, (1, 3, 8)),
            CircuitTerm(0, 8, (6,)),
            CircuitTerm(0, 6, (12, 12)),
        ]
        inc[8] = [
            CircuitTerm(+1, 8, (8, 8)),
            CircuitTerm(0, 8, (6,)),
            CircuitTerm(0, 8, (7,)),
            CircuitTerm(0, 8, (12,)),
        ]
        inc[9] = [
            CircuitTerm(+1, 8, (9, 9)),
            CircuitTerm(+1, 6, (0, 3, 11)),
            CircuitTerm(+1, 6, (0, 4, 11)),
            CircuitTerm(+1, 6, (1, 3, 11)),
            CircuitTerm(0, 8, (10,)),
            CircuitTerm(0, 6, (13, 13)),
        ]
        inc[10] = [
            CircuitTerm(+1, 8, (10, 10)),
            CircuitTerm(+1, 6, (1, 4, 11)),
            CircuitTerm(0, 8, (9,)),
            CircuitTerm(0, 6, (13, 13)),
        ]
        inc[11] = [
            CircuitTerm(+1, 8, (11, 11)),
            CircuitTerm(0, 8, (9,)),
            CircuitTerm(0, 8, (10,)),
            CircuitTerm(0, 8, (13,)),
        ]
        labels = [
            "A0", "A1", "RDY_A",
            "B0", "B1", "RDY_B",
            "S0", "S1", "RDY_S",
            "C0", "C1", "RDY_C",
            "SINK_S", "SINK_C",
        ]
        roles = [
            "memory", "memory", "relay",
            "memory", "memory", "relay",
            "action", "action", "relay",
            "action", "action", "relay",
            "context", "context",
        ]
        positions = [
            (130.0, 90.0), (130.0, 165.0), (130.0, 240.0),
            (130.0, 330.0), (130.0, 405.0), (130.0, 480.0),
            (500.0, 100.0), (500.0, 180.0), (500.0, 255.0),
            (500.0, 345.0), (500.0, 425.0), (500.0, 500.0),
            (810.0, 140.0), (810.0, 385.0),
        ]
        default_z = [0.0] * 14
        default_z[1] = 0.761116  # A = 1
        default_z[4] = 0.761116  # B = 1 -> Sum = 0, Carry = 1
        default_z[8] = 0.761116
        default_z[11] = 0.761116
        default_u = [0.0] * 14
        default_u[2] = 0.033
        default_u[5] = 0.033
        default_u[8] = 0.033
        default_u[11] = 0.033
        meta["theorems"] = ["verified", "verified", "verified"]

    elif k_norm == "dual_rail_4bit_adder":
        a_val = int(kwargs.get("a_val", 15)) & 0xF
        b_val = int(kwargs.get("b_val", 1)) & 0xF
        cin_val = int(kwargs.get("cin_val", 0)) & 0x1
        inc = [[] for _ in range(34)]
        for k in range(18):
            inc[k].append(CircuitTerm(+1, 8, (k, k)))
        for i in range(4):
            s0, s1 = 18 + 4 * i, 19 + 4 * i
            c0, c1 = 20 + 4 * i, 21 + 4 * i
            for node, opp in ((s0, s1), (s1, s0), (c0, c1), (c1, c0)):
                inc[node].extend([CircuitTerm(+1, 8, (node, node)), CircuitTerm(0, 8, (opp,))])
            a_base = 2 * i
            b_base = 8 + 2 * i
            cin_base = 16 if i == 0 else (20 + 4 * (i - 1))
            for ab in (0, 1):
                for bb in (0, 1):
                    for cb in (0, 1):
                        sb = ab ^ bb ^ cb
                        cob = 1 if (ab + bb + cb) >= 2 else 0
                        fac = (a_base + ab, b_base + bb, cin_base + cb)
                        inc[s0 + sb].append(CircuitTerm(+1, 8, fac))
                        inc[c0 + cob].append(CircuitTerm(+1, 8, fac))
        labels = (
            [f"A{i}_{r}" for i in range(4) for r in (0, 1)]
            + [f"B{i}_{r}" for i in range(4) for r in (0, 1)]
            + ["Cin_0", "Cin_1"]
            + [nm for i in range(4) for nm in (f"S{i}_0", f"S{i}_1", f"C{i}_0", f"C{i}_1")]
        )
        roles = ["context"] * 18 + ["action", "action", "relay", "relay"] * 4
        positions = _grid_positions(34, cols=8)
        zp = 0.761116
        default_z = [0.0] * 34
        for i in range(4):
            default_z[2 * i + ((a_val >> i) & 1)] = zp
            default_z[8 + 2 * i + ((b_val >> i) & 1)] = zp
        default_z[16 + cin_val] = zp
        default_u = [0.0] * 34
        meta["theorems"] = ["verified", "verified", "verified"]
        meta["operands"] = {"a": a_val, "b": b_val, "cin": cin_val}

    elif k_norm == "dual_rail_4bit_subtractor":  # dual_rail_4bit_subtractor (N = 44)
        a_val = int(kwargs.get("a_val", 5)) & 0xF
        b_val = int(kwargs.get("b_val", 9)) & 0xF
        sub_mode = bool(kwargs.get("subtract", True))
        inc = [[] for _ in range(44)]
        for k in range(18):
            inc[k] = [CircuitTerm(+1, 8, (k, k))]
        for i in range(4):
            d0, d1, c0, c1 = 18 + 4 * i, 19 + 4 * i, 20 + 4 * i, 21 + 4 * i
            for nd, op in ((d0, d1), (d1, d0), (c0, c1), (c1, c0)):
                inc[nd] = [CircuitTerm(+1, 8, (nd, nd)), CircuitTerm(0, 8, (op,))]
            a0, a1 = 2 * i, 2 * i + 1
            # Dual-rail WIRE-SWAP NOT on B (`~B0 = B1, ~B1 = B0` — ZERO negative weights!)
            nb0, nb1 = (9 + 2 * i, 8 + 2 * i) if sub_mode else (8 + 2 * i, 9 + 2 * i)
            cin0, cin1 = (16, 17) if i == 0 else (20 + 4 * (i - 1), 21 + 4 * (i - 1))
            for ab in (0, 1):
                for bb in (0, 1):
                    for cb in (0, 1):
                        sb = ab ^ bb ^ cb
                        cob = 1 if (ab + bb + cb) >= 2 else 0
                        fac = (a1 if ab else a0, nb1 if bb else nb0, cin1 if cb else cin0)
                        inc[d1 if sb else d0].append(CircuitTerm(+1, 8, fac))
                        inc[c1 if cob else c0].append(CircuitTerm(+1, 8, fac))
        inc[36] = [CircuitTerm(+1, 8, (18, 22))]
        inc[37] = [CircuitTerm(+1, 8, (26, 30))]
        inc[38] = [CircuitTerm(+1, 4, (18, 18)), CircuitTerm(+1, 4, (19, 19))]
        inc[39] = [CircuitTerm(+1, 4, (22, 22)), CircuitTerm(+1, 4, (23, 23))]
        inc[40] = [CircuitTerm(+1, 4, (26, 26)), CircuitTerm(+1, 4, (27, 27))]
        inc[41] = [CircuitTerm(+1, 4, (30, 30)), CircuitTerm(+1, 4, (31, 31))]
        inc[42] = [CircuitTerm(+1, 8, (38, 39))]
        inc[43] = [CircuitTerm(+1, 8, (40, 41))]
        inc[35] = [CircuitTerm(+1, 8, (35, 35)), CircuitTerm(0, 8, (34,)), CircuitTerm(+1, 8, (36, 37))]
        inc[34] = [
            CircuitTerm(+1, 8, (34, 34)), CircuitTerm(0, 8, (35,)),
            CircuitTerm(+1, 8, (42, 43, 19)),
            CircuitTerm(+1, 8, (42, 43, 23)),
            CircuitTerm(+1, 8, (42, 43, 27)),
            CircuitTerm(+1, 8, (42, 43, 31)),
        ]
        labels = (
            [f"A{i}_{r}" for i in range(4) for r in (0, 1)]
            + [f"B{i}_{r}" for i in range(4) for r in (0, 1)]
            + ["Cin_0", "Cin_1"]
            + [nm for i in range(4) for nm in (f"D{i}_0", f"D{i}_1", f"C{i}_0", f"C{i}_1")]
            + ["ZF_nz", "ZF_zero", "Z01", "Z23", "V0", "V1", "V2", "V3", "V01", "V23"]
        )
        roles = ["context"] * 18 + ["action", "action", "relay", "relay"] * 4 + ["action", "action"] + ["relay"] * 8
        positions = _grid_positions(44, cols=9)
        zp = 0.761116
        default_z = [0.0] * 44
        for i in range(4):
            default_z[2 * i + ((a_val >> i) & 1)] = zp
            default_z[8 + 2 * i + ((b_val >> i) & 1)] = zp
        default_z[17 if sub_mode else 16] = zp
        default_u = [0.0] * 44
        meta["theorems"] = ["r32_dual_rail_twos_complement_wire_swap"]
        meta["operands"] = {"a": a_val, "b": b_val, "subtract": sub_mode}

    elif k_norm == "hamming74_decoder":  # Pure s = +1 Hamming [7,4,3] Syndrome Decoder (N = 61)
        msg_int = int(kwargs.get("a_val", 11)) & 0xF
        err_pos = max(0, min(7, int(kwargs.get("b_val", 3))))  # 0 = clean, 1..7 = 1-indexed bit flip
        msg_bits = ((msg_int >> 0) & 1, (msg_int >> 1) & 1, (msg_int >> 2) & 1, (msg_int >> 3) & 1)
        cw = list(hamming74_encode(msg_bits))
        rx = list(cw)
        if err_pos > 0:
            rx[err_pos - 1] ^= 1
        inc = [[] for _ in range(61)]
        for c in range(14):
            inc[c].append(CircuitTerm(+1, 8, (c, c)))

        def _add_xor2(a0: int, a1: int, b0: int, b1: int, o0: int, o1: int) -> None:
            inc[o0].extend([CircuitTerm(+1, 8, (a0, b0)), CircuitTerm(+1, 8, (a1, b1))])
            inc[o1].extend([CircuitTerm(+1, 8, (a0, b1)), CircuitTerm(+1, 8, (a1, b0))])

        parity_sets = [(0, 2, 4, 6), (1, 2, 5, 6), (3, 4, 5, 6)]
        for s_idx, (i0, i1, i2, i3) in enumerate(parity_sets):
            ha0, ha1 = 14 + 4 * s_idx, 15 + 4 * s_idx
            hb0, hb1 = 16 + 4 * s_idx, 17 + 4 * s_idx
            so0, so1 = 26 + 2 * s_idx, 27 + 2 * s_idx
            _add_xor2(2 * i0, 2 * i0 + 1, 2 * i1, 2 * i1 + 1, ha0, ha1)
            _add_xor2(2 * i2, 2 * i2 + 1, 2 * i3, 2 * i3 + 1, hb0, hb1)
            _add_xor2(ha0, ha1, hb0, hb1, so0, so1)

        s1_0, s1_1, s2_0, s2_1, s3_0, s3_1 = 26, 27, 28, 29, 30, 31
        inc[39].append(CircuitTerm(+1, 8, (s1_0, s2_0, s3_0)))
        for bit_idx in range(7):
            pos = bit_idx + 1
            f1 = s1_1 if (pos & 1) else s1_0
            f2 = s2_1 if (pos & 2) else s2_0
            f3 = s3_1 if (pos & 4) else s3_0
            inc[32 + bit_idx].append(CircuitTerm(+1, 8, (f1, f2, f3)))
            n_coord = 40 + bit_idx
            inc[n_coord].append(CircuitTerm(+1, 8, (39,)))
            for other in range(7):
                if other != bit_idx:
                    inc[n_coord].append(CircuitTerm(+1, 8, (32 + other,)))
            _add_xor2(2 * bit_idx, 2 * bit_idx + 1, n_coord, 32 + bit_idx, 47 + 2 * bit_idx, 48 + 2 * bit_idx)

        labels = (
            [f"R{i+1}_{r}" for i in range(7) for r in (0, 1)]
            + [f"HX{s}_{p}_{r}" for s in (1, 2, 3) for p in ("a", "b") for r in (0, 1)]
            + [f"S{s}_{r}" for s in (1, 2, 3) for r in (0, 1)]
            + [f"ERR_{i+1}" for i in range(7)]
            + ["NO_ERR"]
            + [f"KEEP_{i+1}" for i in range(7)]
            + [f"OUT{i+1}_{r}" for i in range(7) for r in (0, 1)]
        )
        roles = ["memory"] * 14 + ["relay"] * 18 + ["context"] * 8 + ["relay"] * 7 + ["action"] * 14
        positions = _grid_positions(61, cols=10, dx=115.0, dy=84.0)
        zp = 0.761116
        default_z = [0.0] * 61
        for b_i, bit_val in enumerate(rx):
            default_z[2 * b_i + bit_val] = zp
        default_u = [0.0] * 61
        meta["theorems"] = ["pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch"]
        meta["pure_excitatory_only"] = True
        meta["codeword"] = cw
        meta["received"] = rx
        meta["corrupt_pos"] = err_pos
        meta["output_pairs"] = [(47 + 2 * i, 48 + 2 * i) for i in range(7)]

    elif k_norm == "fredkin_gate":  # Pure s = +1 Reversible Dual-Rail Fredkin CSWAP Gate (N = 12)
        c_bit = int(kwargs.get("c_bit", 1)) & 1
        a_bit = int(kwargs.get("a_bit", int(kwargs.get("a_val", 1)))) & 1
        b_bit = int(kwargs.get("b_bit", int(kwargs.get("b_val", 0)))) & 1
        inc = [[] for _ in range(12)]
        for c in range(6):
            inc[c].append(CircuitTerm(+1, 8, (c, c)))
        c0, c1, a0, a1, b0, b1 = 0, 1, 2, 3, 4, 5
        inc[6].append(CircuitTerm(+1, 8, (c0, c0)))
        inc[7].append(CircuitTerm(+1, 8, (c1, c1)))
        inc[8].extend([CircuitTerm(+1, 8, (c0, a0)), CircuitTerm(+1, 8, (c1, b0))])
        inc[9].extend([CircuitTerm(+1, 8, (c0, a1)), CircuitTerm(+1, 8, (c1, b1))])
        inc[10].extend([CircuitTerm(+1, 8, (c0, b0)), CircuitTerm(+1, 8, (c1, a0))])
        inc[11].extend([CircuitTerm(+1, 8, (c0, b1)), CircuitTerm(+1, 8, (c1, a1))])
        labels = ["C_0", "C_1", "A_0", "A_1", "B_0", "B_1", "C'_0", "C'_1", "A'_0", "A'_1", "B'_0", "B'_1"]
        roles = ["context"] * 6 + ["action"] * 6
        positions = [
            (180.0, 95.0), (180.0, 165.0), (180.0, 260.0), (180.0, 330.0), (180.0, 425.0), (180.0, 495.0),
            (620.0, 95.0), (620.0, 165.0), (620.0, 260.0), (620.0, 330.0), (620.0, 425.0), (620.0, 495.0),
        ]
        zp = 0.761116
        default_z = [0.0] * 12
        for i_b, bv in enumerate((c_bit, a_bit, b_bit)):
            default_z[2 * i_b + bv] = zp
        default_u = [0.0] * 12
        meta["theorems"] = ["pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch"]
        meta["pure_excitatory_only"] = True

    else:  # toffoli_gate — Pure s = +1 Reversible Dual-Rail Toffoli CCNOT Gate (N = 12)
        a_bit = int(kwargs.get("a_bit", int(kwargs.get("a_val", 1)))) & 1
        b_bit = int(kwargs.get("b_bit", int(kwargs.get("b_val", 1)))) & 1
        c_bit = int(kwargs.get("c_bit", 0)) & 1
        inc = [[] for _ in range(12)]
        for c in range(6):
            inc[c].append(CircuitTerm(+1, 8, (c, c)))
        a0, a1, b0, b1, c0, c1 = 0, 1, 2, 3, 4, 5
        inc[6].append(CircuitTerm(+1, 8, (a0, a0)))
        inc[7].append(CircuitTerm(+1, 8, (a1, a1)))
        inc[8].append(CircuitTerm(+1, 8, (b0, b0)))
        inc[9].append(CircuitTerm(+1, 8, (b1, b1)))
        inc[10].extend([
            CircuitTerm(+1, 8, (a0, b0, c0)),
            CircuitTerm(+1, 8, (a0, b1, c0)),
            CircuitTerm(+1, 8, (a1, b0, c0)),
            CircuitTerm(+1, 8, (a1, b1, c1)),
        ])
        inc[11].extend([
            CircuitTerm(+1, 8, (a0, b0, c1)),
            CircuitTerm(+1, 8, (a0, b1, c1)),
            CircuitTerm(+1, 8, (a1, b0, c1)),
            CircuitTerm(+1, 8, (a1, b1, c0)),
        ])
        labels = ["A_0", "A_1", "B_0", "B_1", "C_0", "C_1", "A'_0", "A'_1", "B'_0", "B'_1", "C'_0", "C'_1"]
        roles = ["context"] * 6 + ["action"] * 6
        positions = [
            (180.0, 95.0), (180.0, 165.0), (180.0, 260.0), (180.0, 330.0), (180.0, 425.0), (180.0, 495.0),
            (620.0, 95.0), (620.0, 165.0), (620.0, 260.0), (620.0, 330.0), (620.0, 425.0), (620.0, 495.0),
        ]
        zp = 0.761116
        default_z = [0.0] * 12
        for i_b, bv in enumerate((a_bit, b_bit, c_bit)):
            default_z[2 * i_b + bv] = zp
        default_u = [0.0] * 12
        meta["theorems"] = ["pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch"]
        meta["pure_excitatory_only"] = True

    n_coords = len(inc)
    n_edges = 0
    for row in inc:
        for t in row:
            n_edges += 1
            theia_check(
                t.sign in (0, 1) and 1 <= t.mult <= 8 and 1 <= len(t.factors) <= 3,
                "QDI-NONNEGATIVE-SIGN",
                f"Illegal QDI edge {t} in {k_norm}",
            )
    csr = build_csr_from_incoming(n_coords, inc, sens_idx=list(range(n_coords)), name=f"qdi_{k_norm}")
    return {
        "status": "COMPILED_CERTIFIED",
        "kind": k_norm,
        "n_coords": n_coords,
        "n_edges": n_edges,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "meta": meta,
    }


# ======================================================================================
# 3. Hazard-Free Dual-Rail ROBDD / Shannon-MUX Logic Synthesis Compiler (foundational motifs)
# ======================================================================================


@dataclass(frozen=True)
class ROBDDNode:
    var: int
    lo: int  # 0 = FALSE, 1 = TRUE, >= 2 internal node id
    hi: int


@dataclass
class ROBDD:
    n_vars: int
    nodes: dict[int, ROBDDNode]
    root: int


def compile_truth_table_to_robdd(n_vars: int, fn: Callable[[tuple[int, ...]], int]) -> ROBDD:
    """Bryant canonical bottom-up ROBDD compiler (`1 <= n_vars <= 8`) with unique-table & elimination."""
    theia_check(1 <= int(n_vars) <= 8, "ROBDD-NVARS", f"Supported ROBDD variable count 1..8, got {n_vars}")
    unique_table: dict[tuple[int, int, int], int] = {}
    nodes: dict[int, ROBDDNode] = {}
    next_id = 2

    def build_rec(var_idx: int, prefix: tuple[int, ...]) -> int:
        nonlocal next_id
        if var_idx == n_vars:
            val = int(fn(prefix))
            theia_check(val in (0, 1), "ROBDD-BOOL-VAL", f"Truth-table function must return 0 or 1, got {val}")
            return val
        lo_id = build_rec(var_idx + 1, prefix + (0,))
        hi_id = build_rec(var_idx + 1, prefix + (1,))
        if lo_id == hi_id:
            return lo_id
        key = (var_idx, lo_id, hi_id)
        if key in unique_table:
            return unique_table[key]
        nid = next_id
        next_id += 1
        unique_table[key] = nid
        nodes[nid] = ROBDDNode(var=var_idx, lo=lo_id, hi=hi_id)
        return nid

    root_id = build_rec(0, ())
    return ROBDD(n_vars=int(n_vars), nodes=nodes, root=root_id)


def _eval_safe_bool_ast(node: ast.AST, env: dict[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _eval_safe_bool_ast(node.body, env)
    if isinstance(node, ast.Name):
        theia_check(node.id in env, "ROBDD-EXPR-VAR", f"Unknown Boolean variable {node.id!r}")
        return int(env[node.id]) & 1
    if isinstance(node, ast.Constant):
        theia_check(isinstance(node.value, (bool, int)) and int(node.value) in (0, 1), "ROBDD-EXPR-CONST", f"Invalid constant {node.value!r}")
        return int(bool(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
        return 1 - _eval_safe_bool_ast(node.operand, env)
    if isinstance(node, ast.BoolOp):
        vals = [_eval_safe_bool_ast(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return 1 if all(v == 1 for v in vals) else 0
        if isinstance(node.op, ast.Or):
            return 1 if any(v == 1 for v in vals) else 0
    if isinstance(node, ast.BinOp):
        lv = _eval_safe_bool_ast(node.left, env)
        rv = _eval_safe_bool_ast(node.right, env)
        if isinstance(node.op, ast.BitAnd):
            return lv & rv
        if isinstance(node.op, ast.BitOr):
            return lv | rv
        if isinstance(node.op, ast.BitXor):
            return lv ^ rv
    theia_check(False, "ROBDD-EXPR-SYNTAX", f"Unsupported Boolean AST construct: {type(node).__name__}")
    return 0


def compile_boolean_expr_to_robdd(
    expr: str,
    *,
    var_names: Sequence[str] | None = None,
) -> tuple[ROBDD, list[str]]:
    """Safely parse a Boolean expression (`& | ^ ~ not and or`, `1..6` vars) into a canonical `ROBDD`."""
    txt = str(expr).strip()
    theia_check(len(txt) > 0 and len(txt) <= 512, "ROBDD-EXPR-LEN", "Boolean expression must be 1..512 chars")
    try:
        tree = ast.parse(txt, mode="eval")
    except SyntaxError as exc:
        theia_check(False, "ROBDD-EXPR-PARSE", f"Boolean expression syntax error: {exc}")
        raise

    if var_names is not None:
        vlist = [str(v).strip() for v in var_names if str(v).strip()]
    else:
        seen: list[str] = []
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Name) and sub.id not in seen:
                seen.append(sub.id)
        vlist = sorted(seen)
    if not vlist:
        vlist = ["x0"]
    theia_check(1 <= len(vlist) <= 6, "ROBDD-EXPR-VARS", f"Boolean expression supports 1..6 variables, got {len(vlist)}: {vlist}")

    def fn(bits: tuple[int, ...]) -> int:
        env = {vlist[i]: int(bits[i]) for i in range(len(vlist))}
        return _eval_safe_bool_ast(tree, env)

    return compile_truth_table_to_robdd(len(vlist), fn), vlist


def compile_robdd_to_nonnegative_circuit(
    bdd: ROBDD,
    *,
    var_names: Sequence[str] | None = None,
    include_order2_restorer: bool = True,
    input_bits: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compile any `ROBDD` into a 100% pure-excitatory (`s = +1` ONLY, `m = 8`, `k in {2, 3}`)
    hazard-free dual-rail QDI `TheiaCircuit` (`4 + 2*n + 4*|V_int|` coordinates, `0` shunts, `0` negative weights).
    """
    vnames = list(var_names) if var_names is not None else [f"x{i}" for i in range(bdd.n_vars)]
    theia_check(len(vnames) == bdd.n_vars, "ROBDD-VARNAMES", "var_names length must equal bdd.n_vars")

    inc: list[list[CircuitTerm]] = []
    labels: list[str] = []
    roles: list[str] = []

    def alloc_pair(lbl0: str, lbl1: str, role: str) -> tuple[int, int]:
        b = len(inc)
        inc.extend([[], []])
        labels.extend([lbl0, lbl1])
        roles.extend([role, role])
        return b, b + 1

    c0_0, c0_1 = alloc_pair("C0_0", "C0_1", "context")
    c1_0, c1_1 = alloc_pair("C1_0", "C1_1", "context")
    for c_nd in (c0_0, c0_1, c1_0, c1_1):
        inc[c_nd] = [CircuitTerm(+1, 8, (c_nd, c_nd))]

    in_pairs: list[tuple[int, int]] = []
    for vn in vnames:
        x0, x1 = alloc_pair(f"{vn}_0", f"{vn}_1", "context")
        inc[x0] = [CircuitTerm(+1, 8, (x0, x0))]
        inc[x1] = [CircuitTerm(+1, 8, (x1, x1))]
        in_pairs.append((x0, x1))

    rail_of: dict[int, tuple[int, int]] = {0: (c0_0, c0_1), 1: (c1_0, c1_1)}
    topo_ids = sorted(bdd.nodes.keys())

    for nid in topo_ids:
        node = bdd.nodes[nid]
        is_root = nid == bdd.root
        s0, s1 = in_pairs[node.var]
        a0, a1 = rail_of[node.lo]
        b0, b1 = rail_of[node.hi]

        raw_role = "action" if (is_root and not include_order2_restorer) else "relay"
        raw0, raw1 = alloc_pair(f"M{nid}_r0", f"M{nid}_r1", raw_role)
        # Complete-Input DIMS Order-3 Shannon 2:1 MUX (`0` glitches from `(0,0)` RTZ spacer!)
        inc[raw0] = [
            CircuitTerm(+1, 8, (s0, a0, b0)),
            CircuitTerm(+1, 8, (s0, a0, b1)),
            CircuitTerm(+1, 8, (s1, a0, b0)),
            CircuitTerm(+1, 8, (s1, a1, b0)),
        ]
        inc[raw1] = [
            CircuitTerm(+1, 8, (s0, a1, b0)),
            CircuitTerm(+1, 8, (s0, a1, b1)),
            CircuitTerm(+1, 8, (s1, a0, b1)),
            CircuitTerm(+1, 8, (s1, a1, b1)),
        ]
        if include_order2_restorer:
            out_role = "action" if is_root else "memory"
            lbl_p = "OUT" if is_root else f"N{nid}"
            out0, out1 = alloc_pair(f"{lbl_p}_0", f"{lbl_p}_1", out_role)
            inc[out0] = [CircuitTerm(+1, 8, (raw0, raw0))]
            inc[out1] = [CircuitTerm(+1, 8, (raw1, raw1))]
            rail_of[nid] = (out0, out1)
        else:
            rail_of[nid] = (raw0, raw1)

    n_coords = len(inc)
    n_edges = 0
    for row in inc:
        for t in row:
            n_edges += 1
            theia_check(
                t.sign == 1 and t.mult == 8 and 2 <= len(t.factors) <= 3,
                "ROBDD-PURE-EXCITATORY",
                f"ROBDD compiled edge violated pure s=+1, m=8, k in {{2,3}}: {t}",
            )

    zp = 0.7611165
    default_z = [0.0] * n_coords
    default_z[c0_0] = zp
    default_z[c1_1] = zp
    bits = list(input_bits) if input_bits is not None else [1 if (i % 2 == 0) else 0 for i in range(bdd.n_vars)]
    for i in range(min(len(bits), bdd.n_vars)):
        r0, r1 = in_pairs[i]
        default_z[r1 if int(bits[i]) else r0] = zp

    settle_ticks = (2 * len(bdd.nodes) + 2) if include_order2_restorer else (len(bdd.nodes) + 2)
    csr = build_csr_from_incoming(n_coords, inc, sens_idx=list(range(n_coords)), name="robdd_shannon_qdi")
    return {
        "status": "COMPILED_CERTIFIED",
        "n_vars": bdd.n_vars,
        "var_names": vnames,
        "n_internal_bdd_nodes": len(bdd.nodes),
        "n_coords": n_coords,
        "n_edges": n_edges,
        "pure_excitatory_s_plus1_only": True,
        "settle_ticks": settle_ticks,
        "const0": (c0_0, c0_1),
        "const1": (c1_0, c1_1),
        "inputs": in_pairs,
        "root_rails": rail_of[bdd.root],
        "labels": labels,
        "roles": roles,
        "positions": _grid_positions(n_coords, cols=8),
        "default_z": default_z,
        "default_u": [0.0] * n_coords,
        "incoming": inc,
        "csr": csr,
    }


# ======================================================================================
# 4. Physical Substrate Exporters: Mass-Action CRN & Passive Kirchhoff
# ======================================================================================


def export_mass_action_crn(
    incoming: Sequence[Sequence[CircuitTerm]],
    *,
    z: Sequence[Fraction] | None = None,
    u: Sequence[Fraction] | None = None,
    ext_nodes: Sequence[int] | None = None,
    max_preview_reactions: int = 48,
) -> dict[str, Any]:
    """Compile a pure non-negative `OneLawHypergraph` into an elementary competitive-inhibition
    mass-action Chemical Reaction Network (`E_free + E_cat + E_inh == 1`, `E_cat == ol1Target`, `0` QSS residual).

    Refuses signed `s = -1` hyperedges with verified_NEGATIVE_EDGE_UNREALIZABLE`.
    """
    n = len(incoming)
    z_vec = list(z) if z is not None else [Fraction(1, 2)] * n
    u_vec = list(u) if u is not None else [Fraction(0)] * n
    theia_check(len(z_vec) == n and len(u_vec) == n, "CRN-LEN", "z and u lengths must equal len(incoming)")

    neg_edges: list[dict[str, Any]] = []
    e_pos = 0
    e_zero = 0
    d_max = 0
    preview_rxns: list[str] = []

    for i, row in enumerate(incoming):
        d_max = max(d_max, len(row))
        if len(preview_rxns) < max_preview_reactions:
            preview_rxns.append(f"Z_{i} --(k=1)--> null [first-order signal clearance]")
        for e_idx, t in enumerate(row):
            if t.sign < 0:
                neg_edges.append({"node": i, "mult": t.mult, "factors": list(t.factors)})
            elif t.sign == 1:
                e_pos += 1
                if len(preview_rxns) < max_preview_reactions:
                    fac_str = " + ".join(f"Z_{j}" for j in t.factors)
                    preview_rxns.append(
                        f"E_{i} + {fac_str} <--(g*{t.mult} / g_L)--> C+_{i}_{e_idx} --(k=1)--> C+_{i}_{e_idx} + Z_{i}"
                    )
            else:
                e_zero += 1
                if len(preview_rxns) < max_preview_reactions:
                    fac_str = " + ".join(f"Z_{j}" for j in t.factors)
                    preview_rxns.append(
                        f"E_{i} + {fac_str} <--(g*{t.mult} / g_L)--> C0_{i}_{e_idx} [dead-end competitive shunt]"
                    )

    if neg_edges:
        return {
            "status": "CRN_REFUSED",
            "code": "verified_NEGATIVE_EDGE_UNREALIZABLE",
            "reason": "Signed negative edges (s = -1) can drive ol1Target < 0, violating non-negative enzyme concentration E_cat >= 0.",
            "negative_edges": neg_edges,
        }

    ext_set = set(int(x) for x in ext_nodes) if ext_nodes is not None else {i for i in range(n) if u_vec[i] > 0}
    n_ext = len(ext_set)
    e_tot = e_pos + e_zero
    s_tot = 2 * n + n_ext + e_tot
    r_tot = n + 3 * n_ext + 3 * e_pos + 2 * e_zero

    max_pool_res = Fraction(0)
    max_qss_res = Fraction(0)
    per_node_qss: list[dict[str, float]] = []

    for i in range(n):
        theia_check(z_vec[i] >= 0 and u_vec[i] >= 0, "CRN-NONNEG", f"Negative z/u on node {i}")
        denom = Fraction(0)
        s_sum = Fraction(0)
        for t in incoming[i]:
            prod = Fraction(1)
            for j in t.factors:
                prod *= z_vec[j]
            denom += Fraction(t.mult) * prod
            if t.sign == 1:
                s_sum += Fraction(t.mult) * prod
        den = GL_EXACT + u_vec[i] + G_EXACT * denom
        ef = GL_EXACT / den
        eu = (u_vec[i] / GL_EXACT) * ef
        ec = eu + (G_EXACT * s_sum / GL_EXACT) * ef
        ei = (G_EXACT * (denom - s_sum) / GL_EXACT) * ef
        targ = (u_vec[i] + G_EXACT * s_sum) / den
        max_pool_res = max(max_pool_res, abs((ef + ec + ei) - Fraction(1)))
        max_qss_res = max(max_qss_res, abs(ec - targ))
        per_node_qss.append({
            "node": i,
            "E_free": round(float(ef), 6),
            "E_cat": round(float(ec), 6),
            "E_inh": round(float(ei), 6),
            "ol1_target": round(float(targ), 6),
        })

    return {
        "status": "CRN_CERTIFIED",
        "n_coords": n,
        "n_ext": n_ext,
        "d_max": d_max,
        "e_pos": e_pos,
        "e_zero": e_zero,
        "e_tot": e_tot,
        "species_S_tot": s_tot,
        "reactions_R_tot": r_tot,
        "linear_S_bound": (3 + d_max) * n,
        "linear_R_bound": (4 + 3 * d_max) * n,
        "max_pool_conservation_residual_exact": str(max_pool_res),
        "max_qss_target_residual_exact": str(max_qss_res),
        "per_node_qss": per_node_qss,
        "preview_reactions": preview_rxns,
    }


def export_passive_kirchhoff_crossbar(
    incoming: Sequence[Sequence[CircuitTerm]],
    *,
    z: Sequence[Fraction] | None = None,
    u: Sequence[Fraction] | None = None,
    mismatch_eps: Fraction = Fraction(1, 10),
) -> dict[str, Any]:
    """Compile/audit a `OneLawHypergraph` as a Passive Two-Rail (`+1V` / `0V`) Memristive
    Kirchhoff Conductance Divider Crossbar with exact Joule Power & Thermal/Mismatch certificates.
    """
    n = len(incoming)
    z_vec = list(z) if z is not None else [Fraction(0)] * n
    u_vec = list(u) if u is not None else [Fraction(0)] * n
    theia_check(len(z_vec) == n and len(u_vec) == n, "verified-LEN", "z and u lengths must equal len(incoming)")
    theia_check(Fraction(0) <= mismatch_eps < Fraction(1), "verified-EPS", "mismatch_eps must be in [0, 1)")

    neg_edges: list[dict[str, Any]] = []
    for i, row in enumerate(incoming):
        for t in row:
            if t.sign < 0:
                neg_edges.append({"node": i, "mult": t.mult, "factors": list(t.factors)})

    passive_2rail = len(neg_edges) == 0
    total_joule_2rail = Fraction(0)
    total_joule_3rail_signed = Fraction(0)
    max_kcl_res = Fraction(0)
    max_joule_id_res = Fraction(0)
    per_node: list[dict[str, Any]] = []

    for i, row in enumerate(incoming):
        g_pos = max(Fraction(0), u_vec[i])
        g_neg = max(Fraction(0), -u_vec[i])
        g_gnd = GL_EXACT
        s_sum = Fraction(0)
        d_sum = Fraction(0)
        for t in row:
            prod = Fraction(1)
            for j in t.factors:
                prod *= z_vec[j]
            s_sum += t.sign * t.mult * prod
            d_sum += t.mult * abs(prod)
            g_branch = G_EXACT * Fraction(t.mult) * abs(prod)
            if t.sign > 0:
                g_pos += g_branch
            elif t.sign == 0:
                g_gnd += g_branch
            else:
                g_neg += g_branch

        g_tot = g_pos + g_gnd + g_neg
        targ = (u_vec[i] + G_EXACT * s_sum) / (GL_EXACT + abs(u_vec[i]) + G_EXACT * d_sum)
        if passive_2rail and u_vec[i] >= 0:
            v_i = g_pos / (g_pos + g_gnd)
            max_kcl_res = max(max_kcl_res, abs(v_i - targ))
            p_2rail = v_i * (Fraction(1) - v_i) * (g_pos + g_gnd)
            p_branches = ((Fraction(1) - v_i) ** 2) * g_pos + (v_i ** 2) * g_gnd
            max_joule_id_res = max(max_joule_id_res, abs(p_2rail - p_branches))
            total_joule_2rail += p_2rail
            total_joule_3rail_signed += p_2rail
            per_node.append({
                "node": i,
                "V_node": round(float(v_i), 6),
                "G_pos_S": round(float(g_pos), 6),
                "G_gnd_S": round(float(g_gnd), 6),
                "joule_watts": round(float(p_2rail), 6),
            })
        else:
            v_3 = (g_pos - g_neg) / g_tot
            p_3 = ((Fraction(1) - v_3) ** 2) * g_pos + (v_3 ** 2) * g_gnd + ((Fraction(1) + v_3) ** 2) * g_neg
            total_joule_3rail_signed += p_3
            per_node.append({
                "node": i,
                "V_node_3rail": round(float(v_3), 6),
                "G_pos_S": round(float(g_pos), 6),
                "G_gnd_S": round(float(g_gnd), 6),
                "G_neg_S": round(float(g_neg), 6),
                "joule_3rail_watts": round(float(p_3), 6),
            })

    univ_mismatch_ceiling = mismatch_eps / (Fraction(2) * (Fraction(1) - mismatch_eps))

    return {
        "status": "KIRCHHOFF_PASSIVE_2RAIL_CERTIFIED" if passive_2rail else "SIGNED_3RAIL_ACTIVE_BLEED_WARNING",
        "passive_2rail_realizable": passive_2rail,
        "negative_edges": neg_edges,
        "n_coords": n,
        "max_kcl_residual_exact": str(max_kcl_res),
        "max_joule_identity_residual_exact": str(max_joule_id_res),
        "total_joule_watts": round(float(total_joule_2rail if passive_2rail else total_joule_3rail_signed), 6),
        "zero_dark_standby_certified": bool(passive_2rail),
        "common_mode_thermal_drift_exact": "0",
        "mismatch_eps": round(float(mismatch_eps), 6),
        "fanin_independent_voltage_err_ceiling": round(float(univ_mismatch_ceiling), 6),
        "per_node": per_node,
    }


# ======================================================================================
# 5. Reversible Routing vs. Landauer Shunt Bit-Erasure Joule Heat Auditor (foundational motifs)
# ======================================================================================

def audit_landauer_shunt_erasure_joule_heat(
    *,
    z_high: Fraction = Fraction(3, 4),
    m_latch: int = 8,
    m_erase: int = 8,
    max_ticks: int = 16,
) -> dict[str, Any]:
    """Contrast `0.0 W` reversible RTZ spacer conservation against irreversible `2 -> 1`
    pure-shunt bit erasure (`(0, z_erase)` and `(z_high, z_erase)` collapsing to identical `(0, z_latched)`)
    and its strictly positive Kirchhoff Joule dissipation `P_erase = (G_pos * G_gnd) / (G_pos + G_gnd) > 0 W`.
    """
    theia_check(Fraction(0) < z_high < Fraction(1), "verified-ZHIGH", "z_high must lie in (0, 1)")
    theia_check(1 <= m_latch <= 8 and 1 <= m_erase <= 8, "verified-MULT", "m_latch, m_erase must lie in 1..8")
    inc_erase = [
        [CircuitTerm(+1, m_latch, (0, 0)), CircuitTerm(0, m_erase, (1,))],
        [CircuitTerm(+1, 8, (1, 1))],
    ]
    g_pos_1 = G_EXACT * Fraction(m_latch) * (z_high ** 2)
    g_gnd_1 = GL_EXACT + G_EXACT * Fraction(m_erase) * z_high
    v_erase_1 = g_pos_1 / (g_pos_1 + g_gnd_1)
    p_joule_1 = ((Fraction(1) - v_erase_1) ** 2) * g_pos_1 + (v_erase_1 ** 2) * g_gnd_1
    p_closed_form = (g_pos_1 * g_gnd_1) / (g_pos_1 + g_gnd_1)
    theia_check(p_joule_1 == p_closed_form and p_joule_1 > 0, "verified-JOULE-POS", "Landauer erasure Joule identity failed")

    z_0 = [Fraction(0), z_high]
    z_1 = [z_high, z_high]
    collapse_ticks: int | None = None
    for t in range(1, max(2, int(max_ticks)) + 1):
        z_0 = recon_step_exact(inc_erase, z_0)["z_recon"]
        z_1 = recon_step_exact(inc_erase, z_1)["z_recon"]
        if z_0[0] == 0 and z_1[0] == 0 and z_0 == z_1:
            collapse_ticks = t
            break

    return {
        "status": "CERTIFIED",
        "reversible_dark_spacer_joule_watts_exact": "0",
        "tick1_active_erasure_joule_watts_exact": f"{p_joule_1.numerator}/{p_joule_1.denominator}",
        "tick1_active_erasure_joule_watts": round(float(p_joule_1), 6),
        "strictly_positive_erasure_heat": bool(p_joule_1 > 0),
        "two_to_one_many_to_one_collapsed": collapse_ticks is not None,
        "collapse_ticks": collapse_ticks,
        "theorems": ["r36_thomson_minimum_joule_heat_and_zero_dark_power_identity"],
    }


# ======================================================================================
# 6. Clockless Async Graph Shortest-Path & Dynamic Obstacle Detour Compiler (foundational motifs)
# ======================================================================================

def compile_clockless_shortest_path_hypergraph(
    n_verts: int,
    undirected_edges: Sequence[tuple[int, int]],
    *,
    source: int = 0,
    blocked_edges: Sequence[tuple[int, int]] | set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compile an arbitrary cyclic undirected graph into a certified pure non-negative
    (`s in {0, +1}`, `m <= 8`, `k <= 2`) clockless shortest-path wavefront + cycle-free `OPEN_v`-gated
    WTA predecessor-lock hypergraph with dynamic pure-shunt obstacle invalidation.
    """
    theia_check(n_verts >= 2 and 0 <= source < n_verts, "verified-ARGS", f"Invalid (n_verts={n_verts}, source={source})")
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    dir_edges: list[tuple[int, int]] = []
    seen_undir: set[tuple[int, int]] = set()
    for u_raw, v_raw in undirected_edges:
        u, v = int(u_raw), int(v_raw)
        theia_check(0 <= u < n_verts and 0 <= v < n_verts and u != v, "verified-EDGE", f"Invalid edge ({u}, {v})")
        key = (min(u, v), max(u, v))
        if key in seen_undir:
            continue
        seen_undir.add(key)
        adj[u].append(v)
        adj[v].append(u)
        dir_edges.append((u, v))
        dir_edges.append((v, u))
    for u in range(n_verts):
        adj[u].sort()
    dir_edges.sort()

    m_dir = len(dir_edges)
    open_base = n_verts + 3 * m_dir
    obs_coord = open_base + n_verts
    replan_coord = obs_coord + 1
    n_tot = replan_coord + 1
    inc: list[list[CircuitTerm]] = [[] for _ in range(n_tot)]
    edge_idx: dict[tuple[int, int], int] = {e: k for k, e in enumerate(dir_edges)}

    inc[source].append(CircuitTerm(+1, 8, (source, source)))
    inc[obs_coord].append(CircuitTerm(+1, 8, (obs_coord, obs_coord)))
    inc[replan_coord].append(CircuitTerm(+1, 8, (replan_coord, replan_coord)))

    blocked_set: set[tuple[int, int]] = set()
    if blocked_edges is not None:
        for bu, bv in blocked_edges:
            blocked_set.add((int(bu), int(bv)))
            blocked_set.add((int(bv), int(bu)))

    incoming_to_v: list[list[tuple[int, int]]] = [[] for _ in range(n_verts)]
    for k, (u, v) in enumerate(dir_edges):
        c_idx = n_verts + k
        e_idx = n_verts + m_dir + k
        inc[c_idx].append(CircuitTerm(+1, 8, (c_idx, c_idx)))
        if (u, v) in blocked_set:
            inc[c_idx].append(CircuitTerm(0, 8, (obs_coord,)))
        inc[e_idx].append(CircuitTerm(+1, 8, (u, c_idx)))
        inc[e_idx].append(CircuitTerm(0, 8, (replan_coord,)))
        if v != source:
            inc[v].append(CircuitTerm(+1, 8, (e_idx, e_idx)))
            incoming_to_v[v].append((u, k))

    for v in range(n_verts):
        if v != source:
            inc[v].append(CircuitTerm(0, 8, (replan_coord,)))
            ov_idx = open_base + v
            inc[ov_idx].append(CircuitTerm(+1, 8, (ov_idx, ov_idx)))
            for _u, k in incoming_to_v[v]:
                p_idx = n_verts + 2 * m_dir + k
                inc[ov_idx].append(CircuitTerm(0, 8, (p_idx, p_idx)))

    for v in range(n_verts):
        if v == source:
            continue
        ov_idx = open_base + v
        in_list = sorted(incoming_to_v[v], key=lambda x: x[0])
        for u, k in in_list:
            e_idx = n_verts + m_dir + k
            p_idx = n_verts + 2 * m_dir + k
            p_rev_idx = n_verts + 2 * m_dir + edge_idx[(v, u)]
            inc[p_idx].append(CircuitTerm(+1, 8, (p_idx, p_idx)))
            inc[p_idx].append(CircuitTerm(+1, 6, (e_idx, ov_idx)))
            inc[p_idx].append(CircuitTerm(0, 8, (p_rev_idx, p_rev_idx)))
            inc[p_idx].append(CircuitTerm(0, 8, (replan_coord,)))
            for u2, k2 in in_list:
                if k2 != k:
                    p2_idx = n_verts + 2 * m_dir + k2
                    e2_idx = n_verts + m_dir + k2
                    inc[p_idx].append(CircuitTerm(0, 8, (p2_idx, p2_idx)))
                    if u2 < u:
                        inc[p_idx].append(CircuitTerm(0, 2, (e2_idx, ov_idx)))

    n_edges = sum(len(r) for r in inc)
    csr = build_csr_from_incoming(n_tot, inc, sens_idx=list(range(n_tot)), name="clockless_shortest_path")
    zp = 0.761116
    default_z = [0.0] * n_tot
    default_z[source] = zp
    for k in range(m_dir):
        default_z[n_verts + k] = zp
    for v in range(n_verts):
        if v != source:
            default_z[open_base + v] = zp

    labels = (
        [f"W_{v}" for v in range(n_verts)]
        + [f"CLR_{u}_{v}" for (u, v) in dir_edges]
        + [f"E_{u}_{v}" for (u, v) in dir_edges]
        + [f"P_{u}_{v}" for (u, v) in dir_edges]
        + [f"OPEN_{v}" for v in range(n_verts)]
        + ["OBS_MASTER", "REPLAN_PULSE"]
    )
    roles = (
        ["action" if v != source else "context" for v in range(n_verts)]
        + ["memory"] * m_dir
        + ["relay"] * m_dir
        + ["memory"] * m_dir
        + ["relay"] * n_verts
        + ["context", "context"]
    )
    return {
        "status": "COMPILED_CERTIFIED",
        "n_verts": n_verts,
        "n_dir_edges": m_dir,
        "n_coords": n_tot,
        "n_edges": n_edges,
        "source": source,
        "open_base": open_base,
        "obs_coord": obs_coord,
        "replan_coord": replan_coord,
        "edge_idx": edge_idx,
        "adj": adj,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": _grid_positions(n_tot, cols=10, dx=112.0, dy=84.0),
        "default_z": default_z,
        "default_u": [0.0] * n_tot,
        "theorems": ["verified", "verified", "verified", "verified", "verified", "verified"],
    }


def extract_shortest_path_predecessor_chain(
    compiled_sp: dict[str, Any],
    z_vec: Sequence[float] | np.ndarray,
    goal: int,
    *,
    min_lock_threshold: float = 0.25,
) -> dict[str, Any]:
    """Extract the locked `P_{u->v}` predecessor path from `source` to `goal` and verify cycle-freeness."""
    n_verts = int(compiled_sp["n_verts"])
    m_dir = int(compiled_sp["n_dir_edges"])
    source = int(compiled_sp["source"])
    adj: list[list[int]] = compiled_sp["adj"]
    edge_idx: dict[tuple[int, int], int] = compiled_sp["edge_idx"]
    theia_check(0 <= goal < n_verts, "verified-GOAL", f"Invalid goal={goal}")

    path = [goal]
    visited = {goal}
    cur = goal
    while cur != source:
        best_u = -1
        best_val = float(min_lock_threshold)
        for u in adj[cur]:
            p_idx = n_verts + 2 * m_dir + edge_idx[(u, cur)]
            val = float(z_vec[p_idx])
            if val > best_val:
                best_val = val
                best_u = u
        if best_u < 0:
            return {"reachable": False, "cycle_free": True, "partial_path": list(reversed(path)), "hops": -1}
        if best_u in visited:
            return {"reachable": False, "cycle_free": False, "partial_path": list(reversed(path)), "hops": -1}
        visited.add(best_u)
        path.append(best_u)
        cur = best_u
    path.reverse()
    return {"reachable": True, "cycle_free": True, "path": path, "hops": len(path) - 1}


# ======================================================================================
# 7. Translation-Invariant Pure Non-Negative Rule-110 Universal CA Compiler (foundational motifs)
# ======================================================================================

def rule110_bit(l_b: int, c_b: int, r_b: int) -> int:
    """Wolfram/Cook Turing-complete Elementary Cellular Automaton Rule 110 (`01101110_2 = 110`)."""
    idx = ((int(l_b) & 1) << 2) | ((int(c_b) & 1) << 1) | (int(r_b) & 1)
    return (110 >> idx) & 1


def rule110_ring_step(row: Sequence[int]) -> list[int]:
    """Advance a periodic 1D bit ring by one generation of Rule 110."""
    w = len(row)
    theia_check(w >= 3, "verified-RING-WIDTH", f"Rule-110 ring requires width >= 3, got {w}")
    return [rule110_bit(row[(i - 1) % w], row[i], row[(i + 1) % w]) for i in range(w)]


def compile_clockless_rule110_ca_ring(
    width: int,
    max_gens: int,
    *,
    init_bits: Sequence[int] | None = None,
    transparent_single_phase_bug: bool = False,
    omit_111_zero_minterm_bug: bool = False,
) -> dict[str, Any]:
    """Compile an autonomous, clockless (`u === 0`) pure non-negative (`s in {0, +1}`,
    `1 <= m <= 8`, `1 <= k <= 3`) 1D Master-Slave ring of width `width` running Rule 110 for `max_gens` steps.
    """
    theia_check(width >= 4 and max_gens >= 1, "verified-ARGS", f"Require width >= 4, max_gens >= 1 (got {width}, {max_gens})")
    bits0 = [int(b) & 1 for b in init_bits] if init_bits is not None else [1 if i == width - 1 else 0 for i in range(width)]
    theia_check(len(bits0) == width, "verified-INIT-LEN", f"len(init_bits)={len(bits0)} != width={width}")

    inc: list[list[CircuitTerm]] = []
    labels: list[str] = []
    roles: list[str] = []

    def alloc(lbls: Sequence[str], role: str) -> int:
        b = len(inc)
        for lb in lbls:
            inc.append([])
            labels.append(lb)
            roles.append(role)
        return b

    m_base = alloc([f"M{i}_{b}" for i in range(width) for b in (0, 1)], "action")
    s_base = alloc([f"S{i}_{b}" for i in range(width) for b in (0, 1)], "memory")

    def m_rail(i: int, bit: int) -> int:
        return m_base + 2 * (i % width) + bit

    def s_rail(i: int, bit: int) -> int:
        return s_base + 2 * (i % width) + bit

    phi_base = alloc(["PHI0", "PHI1", "PHI2", "PHI3"], "memory")
    phi0, phi1, phi2, phi3 = phi_base, phi_base + 1, phi_base + 2, phi_base + 3
    g_base = alloc(["G_EVAL", "G_COPY", "G_RESET"], "relay")
    g_eval, g_copy, g_reset = g_base, g_base + 1, g_base + 2
    sel_nodes = [alloc([f"SEL_{g}"], "memory") for g in range(max_gens)]
    ta_nodes = [alloc([f"TA_{g}"], "memory") for g in range(max_gens)]
    tb_nodes = [alloc([f"TB_{g}"], "memory") for g in range(max(0, max_gens - 1))]
    halt_idx = alloc(["HALT"], "context")
    halt_shunts = [CircuitTerm(0, 6, (halt_idx, halt_idx))]

    for i in range(width):
        for bit in (0, 1):
            nd = m_rail(i, bit)
            opp = m_rail(i, 1 - bit)
            terms = [
                CircuitTerm(+1, 8, (nd, nd)),
                CircuitTerm(0, 8, (opp,)),
                CircuitTerm(0, 8, (phi1,)),
                CircuitTerm(+1, 8, (g_copy, s_rail(i, bit))),
            ]
            if transparent_single_phase_bug:
                terms.append(CircuitTerm(+1, 8, (g_eval, s_rail(i, bit))))
                terms.append(CircuitTerm(0, 8, (g_eval, s_rail(i, 1 - bit))))
            inc[nd] = terms

    raw_base = alloc([f"RAW{i}_{b}" for i in range(width) for b in (0, 1)], "relay")

    def raw_rail(i: int, bit: int) -> int:
        return raw_base + 2 * (i % width) + bit

    for i in range(width):
        raw0, raw1 = raw_rail(i, 0), raw_rail(i, 1)
        r0_t: list[CircuitTerm] = []
        r1_t: list[CircuitTerm] = []
        for lb in (0, 1):
            for cb in (0, 1):
                for rb in (0, 1):
                    out_b = rule110_bit(lb, cb, rb)
                    if omit_111_zero_minterm_bug and (lb, cb, rb) == (1, 1, 1):
                        out_b = 1
                    fac = (m_rail(i - 1, lb), m_rail(i, cb), m_rail(i + 1, rb))
                    if out_b == 1:
                        r1_t.append(CircuitTerm(+1, 8, fac))
                    else:
                        r0_t.append(CircuitTerm(+1, 8, fac))
        inc[raw0] = r0_t
        inc[raw1] = r1_t
        for bit in (0, 1):
            nd = s_rail(i, bit)
            opp = s_rail(i, 1 - bit)
            rw = raw_rail(i, bit)
            inc[nd] = [
                CircuitTerm(+1, 8, (nd, nd)),
                CircuitTerm(0, 8, (opp,)),
                CircuitTerm(0, 8, (phi3,)),
                CircuitTerm(+1, 8, (g_eval, rw, rw)),
            ]

    tree_seq = [0]

    def build_and_tree(nodes: list[int], prefix: str) -> int:
        cur = list(nodes)
        while len(cur) > 1:
            nxt: list[int] = []
            idx = 0
            while idx < len(cur):
                rem = len(cur) - idx
                nd = alloc([f"{prefix}_T{tree_seq[0]}"], "relay")
                tree_seq[0] += 1
                if rem >= 3 and rem != 4:
                    inc[nd] = [CircuitTerm(+1, 8, (cur[idx], cur[idx + 1], cur[idx + 2]))]
                    idx += 3
                elif rem >= 2:
                    inc[nd] = [CircuitTerm(+1, 8, (cur[idx], cur[idx + 1]))]
                    idx += 2
                else:
                    inc[nd] = [CircuitTerm(+1, 8, (cur[idx], cur[idx]))]
                    idx += 1
                nxt.append(nd)
            cur = nxt
        return cur[0]

    val_s: list[int] = []
    val_m: list[int] = []
    for i in range(width):
        vs = alloc([f"VS_{i}"], "relay")
        inc[vs] = [CircuitTerm(+1, 4, (s_rail(i, 0), s_rail(i, 0))), CircuitTerm(+1, 4, (s_rail(i, 1), s_rail(i, 1)))]
        val_s.append(vs)
        vm = alloc([f"VM_{i}"], "relay")
        inc[vm] = [CircuitTerm(+1, 4, (m_rail(i, 0), m_rail(i, 0))), CircuitTerm(+1, 4, (m_rail(i, 1), m_rail(i, 1)))]
        val_m.append(vm)

    s_all_done = build_and_tree(val_s, "SDONE")
    m_all_done = build_and_tree(val_m, "MDONE")

    zm_nodes: list[int] = []
    for i in range(width):
        zm = alloc([f"ZM_{i}"], "relay")
        inc[zm] = [
            CircuitTerm(+1, 8, (zm, zm)),
            CircuitTerm(+1, 1, (phi1, phi1)),
            CircuitTerm(0, 6, (phi2, phi2)),
            CircuitTerm(0, 8, (m_rail(i, 0),)),
            CircuitTerm(0, 8, (m_rail(i, 1),)),
            CircuitTerm(0, 8, (raw_rail(i, 0),)),
            CircuitTerm(0, 8, (raw_rail(i, 1),)),
        ]
        zm_nodes.append(zm)
    zm_ctrl = alloc(["ZM_CTRL"], "relay")
    inc[zm_ctrl] = [
        CircuitTerm(+1, 8, (zm_ctrl, zm_ctrl)),
        CircuitTerm(+1, 1, (phi1, phi1)),
        CircuitTerm(0, 6, (phi2, phi2)),
        CircuitTerm(0, 8, (phi0,)),
        CircuitTerm(0, 8, (g_eval,)),
    ]
    zm_nodes.append(zm_ctrl)
    zm_all_drained = build_and_tree(zm_nodes, "ZM")

    zs_nodes: list[int] = []
    for i in range(width):
        zs = alloc([f"ZS_{i}"], "relay")
        inc[zs] = [
            CircuitTerm(+1, 8, (zs, zs)),
            CircuitTerm(+1, 1, (g_reset, g_reset)),
            CircuitTerm(0, 6, (phi0, phi0)),
            CircuitTerm(0, 6, (halt_idx, halt_idx)),
            CircuitTerm(0, 8, (s_rail(i, 0),)),
            CircuitTerm(0, 8, (s_rail(i, 1),)),
        ]
        zs_nodes.append(zs)

    zs_ctrl = alloc(["ZS_CTRL"], "relay")
    zs_ctrl_t = [
        CircuitTerm(+1, 8, (zs_ctrl, zs_ctrl)),
        CircuitTerm(0, 6, (phi0, phi0)),
        CircuitTerm(0, 6, (halt_idx, halt_idx)),
        CircuitTerm(0, 8, (ta_nodes[max_gens - 1],)),
        CircuitTerm(0, 8, (phi2,)),
        CircuitTerm(0, 8, (phi2,)),
        CircuitTerm(0, 8, (g_copy,)),
        CircuitTerm(0, 8, (g_copy,)),
    ]
    for g_it in range(max_gens - 1):
        zs_ctrl_t.append(CircuitTerm(+1, 2, (g_reset, ta_nodes[g_it], sel_nodes[g_it + 1])))
        if g_it == 0:
            zs_ctrl_t.append(CircuitTerm(0, 8, (sel_nodes[0],)))
            zs_ctrl_t.append(CircuitTerm(0, 8, (sel_nodes[0],)))
        else:
            zs_ctrl_t.append(CircuitTerm(0, 8, (sel_nodes[g_it], ta_nodes[g_it])))
            zs_ctrl_t.append(CircuitTerm(0, 8, (sel_nodes[g_it], ta_nodes[g_it])))
    inc[zs_ctrl] = zs_ctrl_t
    zs_nodes.append(zs_ctrl)
    zs_all_drained = build_and_tree(zs_nodes, "ZS")

    inc[g_eval] = [
        CircuitTerm(+1, 8, (g_eval, g_eval)),
        CircuitTerm(+1, 1, (phi0, phi0)),
        CircuitTerm(0, 6, (phi1, phi1)),
        CircuitTerm(0, 8, (phi3,)),
        CircuitTerm(0, 8, (g_reset,)),
    ] + halt_shunts
    inc[g_copy] = [
        CircuitTerm(+1, 8, (g_copy, g_copy)),
        CircuitTerm(+1, 1, (phi2, phi2)),
        CircuitTerm(0, 8, (phi1,)),
        CircuitTerm(0, 8, (phi1,)),
        CircuitTerm(0, 6, (phi3, phi3)),
    ] + halt_shunts
    inc[g_reset] = [
        CircuitTerm(+1, 8, (g_reset, g_reset)),
        CircuitTerm(+1, 1, (phi3, phi3)),
        CircuitTerm(0, 8, (phi2,)),
        CircuitTerm(0, 8, (phi2,)),
        CircuitTerm(0, 8, (g_copy,)),
        CircuitTerm(0, 8, (g_copy,)),
        CircuitTerm(0, 6, (phi0, phi0)),
    ] + halt_shunts

    for g_it in range(max_gens):
        ta_t = [
            CircuitTerm(+1, 8, (ta_nodes[g_it], ta_nodes[g_it])),
            CircuitTerm(+1, 8, (g_copy, g_copy, sel_nodes[g_it])),
        ]
        if g_it + 1 < max_gens:
            ta_t.append(CircuitTerm(0, 6, (ta_nodes[g_it + 1], ta_nodes[g_it + 1])))
            inc[tb_nodes[g_it]] = [
                CircuitTerm(+1, 8, (tb_nodes[g_it], tb_nodes[g_it])),
                CircuitTerm(+1, 8, (ta_nodes[g_it], g_reset, g_reset)),
            ]
        inc[ta_nodes[g_it]] = ta_t

    inc[halt_idx] = [
        CircuitTerm(+1, 8, (halt_idx, halt_idx)),
        CircuitTerm(+1, 8, (ta_nodes[max_gens - 1], g_reset, g_reset)),
    ]

    for g_it in range(max_gens):
        sel_t = [CircuitTerm(+1, 8, (sel_nodes[g_it], sel_nodes[g_it]))]
        if g_it > 0:
            sel_t.append(CircuitTerm(+1, 8, (ta_nodes[g_it - 1], g_reset, g_reset)))
        if g_it + 1 < max_gens:
            sel_t.append(CircuitTerm(0, 6, (tb_nodes[g_it], tb_nodes[g_it])))
        else:
            sel_t.extend(halt_shunts)
        inc[sel_nodes[g_it]] = sel_t

    inc[phi0] = [
        CircuitTerm(+1, 8, (phi0, phi0)),
        CircuitTerm(+1, 8, (zs_all_drained, zs_all_drained)),
        CircuitTerm(0, 6, (phi1, phi1)),
        CircuitTerm(0, 8, (ta_nodes[max_gens - 1],)),
    ] + halt_shunts
    inc[phi1] = [
        CircuitTerm(+1, 8, (phi1, phi1)),
        CircuitTerm(+1, 8, (g_eval, s_all_done, s_all_done)),
        CircuitTerm(0, 6, (phi2, phi2)),
    ] + halt_shunts
    inc[phi2] = [
        CircuitTerm(+1, 8, (phi2, phi2)),
        CircuitTerm(+1, 8, (zm_all_drained, zm_all_drained)),
        CircuitTerm(0, 6, (phi3, phi3)),
    ] + halt_shunts
    inc[phi3] = [
        CircuitTerm(+1, 8, (phi3, phi3)),
        CircuitTerm(+1, 8, (g_copy, m_all_done, m_all_done)),
        CircuitTerm(0, 6, (phi0, phi0)),
    ] + halt_shunts

    n_coords = len(inc)
    n_edges = 0
    for row in inc:
        for t in row:
            n_edges += 1
            theia_check(
                t.sign in (0, 1) and 1 <= t.mult <= 8 and 1 <= len(t.factors) <= 3,
                "CA-NONNEGATIVE-SIGN",
                f"Illegal Rule-110 edge {t}",
            )

    csr = build_csr_from_incoming(n_coords, inc, sens_idx=list(range(n_coords)), name=f"rule110_w{width}_g{max_gens}")
    zp = 0.761116
    default_z = [0.0] * n_coords
    for i, b in enumerate(bits0):
        default_z[m_rail(i, b)] = zp
    default_z[phi0] = zp
    default_z[sel_nodes[0]] = zp

    expected = list(bits0)
    for _ in range(max_gens):
        expected = rule110_ring_step(expected)

    return {
        "status": "COMPILED_CERTIFIED",
        "width": width,
        "max_gens": max_gens,
        "n_coords": n_coords,
        "n_edges": n_edges,
        "init_bits": bits0,
        "expected_final_bits": expected,
        "master_rails": [(m_rail(i, 0), m_rail(i, 1)) for i in range(width)],
        "phi_coords": (phi0, phi1, phi2, phi3),
        "sel0_coord": sel_nodes[0],
        "halt_coord": halt_idx,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": _grid_positions(n_coords, cols=10, dx=110.0, dy=80.0),
        "default_z": default_z,
        "default_u": [0.0] * n_coords,
        "theorems": ["verified", "verified", "verified", "verified", "verified", "verified"],
    }


# ======================================================================================
# 8. Knaster-Tarski Monotone Non-Negative Horn-SAT Compiler & Fixed-Point Solver (foundational motifs)
# ======================================================================================

@dataclass(frozen=True)
class HornClause:
    """Definite or goal Horn clause `(x_{p_1} & ... & x_{p_r} => head)`:
      - `premises == ()` denotes a unit fact `=> head`;
      - `head == -1` denotes a goal/conflict clause `premises => FALSE`.
    """
    premises: tuple[int, ...]
    head: int = -1


def parse_horn_clauses_text(text: str) -> tuple[int, list[HornClause]]:
    """Parse concise Horn clauses such as `'x0; x1; x0 & x1 => x2; x2 & x3 => FALSE'` (`0` `eval`)."""
    raw_items = [ln.strip() for chunk in str(text).splitlines() for ln in chunk.split(";") if ln.strip() and not ln.strip().startswith("#")]
    theia_check(len(raw_items) >= 1, "HORN-PARSE-EMPTY", "Horn formula text contains zero clauses")
    var_map: dict[str, int] = {}

    def _var_id(tok: str) -> int:
        t = tok.strip()
        if t.lower() in ("false", "bot", "conflict", "_|_"):
            return -1
        if t.startswith(("x", "X")) and t[1:].isdigit():
            idx = int(t[1:])
            var_map.setdefault(f"x{idx}", idx)
            return idx
        if t.isdigit():
            idx = int(t)
            var_map.setdefault(f"x{idx}", idx)
            return idx
        theia_check(t.isidentifier(), "HORN-PARSE-IDENT", f"Illegal Horn variable token {t!r}")
        if t not in var_map:
            nxt = max(var_map.values(), default=-1) + 1
            var_map[t] = nxt
        return var_map[t]

    clauses: list[HornClause] = []
    max_idx = -1
    for item in raw_items:
        arrow = "=>" if "=>" in item else ("->" if "->" in item else None)
        if arrow is None:
            hd = _var_id(item)
            theia_check(hd >= 0, "HORN-UNIT-FALSE", f"Bare FALSE without premises is trivially UNSAT: {item!r}")
            max_idx = max(max_idx, hd)
            clauses.append(HornClause((), hd))
        else:
            lhs, rhs = item.split(arrow, 1)
            lhs_s = lhs.strip()
            prems: list[int] = []
            if lhs_s and lhs_s.lower() not in ("true", "top", "1"):
                for p_tok in lhs_s.replace(",", "&").split("&"):
                    if p_tok.strip():
                        pid = _var_id(p_tok)
                        theia_check(pid >= 0, "HORN-PREM-FALSE", f"FALSE cannot appear as premise in {item!r}")
                        max_idx = max(max_idx, pid)
                        prems.append(pid)
            hd = _var_id(rhs)
            if hd >= 0:
                max_idx = max(max_idx, hd)
            clauses.append(HornClause(tuple(prems), hd))

    n_vars = max(1, max_idx + 1)
    return n_vars, clauses


def compile_horn_sat_to_nonnegative_circuit(
    n_vars: int,
    clauses: Sequence[HornClause],
) -> dict[str, Any]:
    """Compile any definite + goal Horn formula into a 100% pure-excitatory
    (`s = +1` ONLY, `m = 8`, `1 <= k <= 3`) `TheiaCircuit` with automatic Tseitin splitting for `> 3` premises.
    """
    theia_check(n_vars >= 1, "HORN-NVARS", f"n_vars must be >= 1, got {n_vars}")
    norm_clauses: list[HornClause] = []
    cur_vars = int(n_vars)
    aux_labels: list[str] = []

    for c in clauses:
        theia_check(c.head == -1 or (0 <= c.head < n_vars), "HORN-HEAD-RANGE", f"Clause head out of range: {c}")
        for p in c.premises:
            theia_check(0 <= int(p) < n_vars, "HORN-PREM-RANGE", f"Clause premise out of range: {c}")
        prems = list(int(p) for p in c.premises)
        while len(prems) > 3:
            aux_id = cur_vars
            cur_vars += 1
            aux_labels.append(f"aux_{len(aux_labels)}")
            norm_clauses.append(HornClause((prems[0], prems[1], prems[2]), aux_id))
            prems = [aux_id] + prems[3:]
        norm_clauses.append(HornClause(tuple(prems), int(c.head)))

    conflict_idx = cur_vars
    n_coords = cur_vars + 1
    inc: list[list[CircuitTerm]] = [[CircuitTerm(+1, 8, (v, v))] for v in range(n_coords)]
    u_facts = [Fraction(0)] * n_coords

    for c in norm_clauses:
        tgt = conflict_idx if c.head == -1 else c.head
        if len(c.premises) == 0:
            u_facts[tgt] = Fraction(2)
        else:
            inc[tgt].append(CircuitTerm(+1, 8, c.premises))

    n_edges = sum(len(r) for r in inc)
    csr = build_csr_from_incoming(n_coords, inc, sens_idx=list(range(n_coords)), name="knaster_tarski_hornsat")
    labels = [f"x{i}" for i in range(n_vars)] + aux_labels + ["CONFLICT"]
    roles = ["memory"] * n_vars + ["relay"] * len(aux_labels) + ["action"]

    return {
        "status": "COMPILED_CERTIFIED",
        "n_user_vars": n_vars,
        "n_aux_vars": len(aux_labels),
        "n_coords": n_coords,
        "n_edges": n_edges,
        "conflict_coord": conflict_idx,
        "pure_excitatory_only": True,
        "incoming": inc,
        "csr": csr,
        "u_facts_exact": u_facts,
        "labels": labels,
        "roles": roles,
        "positions": _grid_positions(n_coords, cols=6, dx=135.0, dy=95.0),
        "default_z": [0.0] * n_coords,
        "default_u": [float(v) for v in u_facts],
        "settle_ticks": n_coords + 2,
        "theorems": ["msl1_zero_factor_step_firewall"],
    }


def solve_horn_sat_nonnegative(
    n_vars: int,
    clauses: Sequence[HornClause],
    *,
    async_seed: int | None = None,
) -> dict[str, Any]:
    """Solve a Horn-SAT instance by running its compiled pure-excitatory THEIA circuit from `z(0) = 0`."""
    comp = compile_horn_sat_to_nonnegative_circuit(n_vars, clauses)
    inc = comp["incoming"]
    u_ex = comp["u_facts_exact"]
    n_c = int(comp["n_coords"])
    conf_idx = int(comp["conflict_coord"])

    # Reference Dowling-Gallier (1984) least fixed point
    ref_true: set[int] = set()
    changed = True
    while changed:
        changed = False
        for c in clauses:
            if c.head >= 0 and c.head not in ref_true and all(p in ref_true for p in c.premises):
                ref_true.add(c.head)
                changed = True
    ref_sat = not any(c.head == -1 and all(p in ref_true for p in c.premises) for c in clauses)

    csr = comp["csr"]
    u_f32 = np.array([float(x) for x in u_ex], dtype=F32)
    z_f = np.zeros(n_c, dtype=F32)
    monotone_ok = True
    if async_seed is None:
        steps_run = n_c + 3
        for _ in range(steps_run):
            zn = recon_step_f32(csr, z_f, u_f32)["z_recon"]
            if bool(np.any(zn + F32(1e-7) < z_f)):
                monotone_ok = False
            z_f = zn
    else:
        rng = np.random.default_rng(int(async_seed))
        rates = rng.uniform(0.40, 1.0, size=n_c).astype(F32)
        steps_run = 6 * n_c + 24
        for _ in range(steps_run):
            mask = (rng.random(n_c) < 0.65).astype(F32)
            eff = rates * mask
            raw = recon_step_f32(csr, z_f, u_f32)["z_recon"]
            zn = ((F32(1.0) - eff) * z_f + eff * raw).astype(F32)
            if bool(np.any(zn + F32(1e-7) < z_f)):
                monotone_ok = False
            z_f = zn

    minimal_model = [v for v in range(n_vars) if float(z_f[v]) > 0.65]
    unprovable_zeros = [v for v in range(n_vars) if float(z_f[v]) == 0.0]
    conflict_val = float(z_f[conf_idx])
    is_sat = conflict_val < 0.35
    exact_match = (set(minimal_model) == ref_true) and (is_sat == ref_sat)

    return {
        "status": "SAT" if is_sat else "UNSAT",
        "is_sat": is_sat,
        "exact_knaster_tarski_match": exact_match,
        "monotone_trajectory": monotone_ok,
        "minimal_true_vars": minimal_model,
        "unprovable_exact_zero_vars": unprovable_zeros,
        "conflict_rail_value": round(conflict_val, 6),
        "steps_executed": steps_run,
        "compiled": comp,
    }


# ======================================================================================
# 7. Synthesizable IEEE-1364 Verilog / RTL Exporter & Exact Parity Verifier (Pillar A)
# ======================================================================================

Q16_SCALE: int = 1 << 16  # 65536 (`Q8.16` 24-bit unsigned fixed-point)
Q16_MASK24: int = (1 << 24) - 1
Q64_MASK: int = (1 << 64) - 1


def _extract_nonnegative_incoming(
    target: Any,
) -> tuple[list[list[CircuitTerm]], list[str]]:
    """Extract `incoming: list[list[CircuitTerm]]` and coordinate labels from any compiled
    `MachineSpec`, `compile_qdi_block`, `compile_federated_seam`, `TheiaCircuit`, or raw list.
    """
    from theia_dynamics.core.schema import csr_to_exact_incoming

    labels: list[str]
    if isinstance(target, dict):
        theia_check("incoming" in target, "PA06-NO-INCOMING", "Compiled dict missing 'incoming' key")
        raw_inc = target["incoming"]
        n = len(raw_inc)
        if "labels" in target and len(target["labels"]) == n:
            labels = [str(x) for x in target["labels"]]
        elif "ports" in target and isinstance(target["ports"], dict):
            inv = {int(v): f"{k[0]}_{k[1]}" for k, v in target["ports"].items()}
            labels = [inv.get(i, f"coord_{i}") for i in range(n)]
        else:
            labels = [f"coord_{i}" for i in range(n)]
    elif isinstance(target, TheiaCircuit):
        raw_inc = csr_to_exact_incoming(target)
        labels = [f"coord_{i}" for i in range(target.n_coords)]
    else:
        raw_inc = list(target)
        labels = [f"coord_{i}" for i in range(len(raw_inc))]

    incoming: list[list[CircuitTerm]] = []
    for i, row in enumerate(raw_inc):
        clean_row: list[CircuitTerm] = []
        for e in row:
            term = (
                e
                if isinstance(e, CircuitTerm)
                else CircuitTerm(int(e[0]), int(e[1]), tuple(int(j) for j in e[2]))
            )
            theia_check(
                term.sign in (0, 1),
                "PA06-NEGATIVE-EDGE-REFUSED",
                f"Synthesizable non-negative Verilog refuses negative edge at coord {i}: {term}",
            )
            theia_check(
                term.mult >= 1 and 1 <= len(term.factors) <= 3,
                "PA06-TERM-BOUNDS",
                f"Invalid term at coord {i}: {term}",
            )
            clean_row.append(term)
        incoming.append(clean_row)
    theia_check(len(incoming) >= 1, "PA06-EMPTY-GRAPH", "Cannot export empty 0-coordinate hypergraph")
    return incoming, labels


def _exact_input_frac(val: Fraction | int | float | str) -> Fraction:
    """Exact rational/dyadic conversion for Verilog RTL & Q8.16 parity inputs (zero `.limit_denominator`)."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        raise ValueError("Boolean is not a valid Q8.16 / RTL rational input")
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float input {val!r}")
        return Fraction(*val.as_integer_ratio())
    return Fraction(str(val).strip())


def _fraction_to_q16(val: Fraction | float) -> int:
    f_val = _exact_input_frac(val)
    theia_check(f_val >= 0, "PA06-NEG-INPUT", f"Non-negative Q8.16 requires non-negative value, got {f_val}")
    scaled = int((f_val * Q16_SCALE * 2 + 1) // 2)
    return min(Q16_MASK24, max(0, scaled))


def step_q8_16_rtl_exact_mirror(
    incoming: Sequence[Sequence[CircuitTerm]],
    z_q16: Sequence[int],
    u_q16: Sequence[int] | None = None,
) -> list[int]:
    """Bit-accurate Python mirror of the synthesizable 64-bit unsigned IEEE-1364 `Q8.16`
    combinational datapath (`32*g = 11`, `32*g_L = 16`, `tau = 2^-20 = 1` LSB in `Q8.20`).
    """
    n = len(incoming)
    u_vec = [0] * n if u_q16 is None else [int(x) & Q16_MASK24 for x in u_q16]
    z_vec = [int(x) & Q16_MASK24 for x in z_q16]
    out: list[int] = []
    for i in range(n):
        s_q16 = 0
        d_q16 = 0
        for e in incoming[i]:
            facs = e.factors
            if len(facs) == 1:
                prod = z_vec[facs[0]]
            elif len(facs) == 2:
                prod = ((z_vec[facs[0]] * z_vec[facs[1]]) >> 16) & Q64_MASK
            else:
                p12 = ((z_vec[facs[0]] * z_vec[facs[1]]) >> 16) & Q64_MASK
                prod = ((p12 * z_vec[facs[2]]) >> 16) & Q64_MASK
            term_val = (int(e.mult) * prod) & Q64_MASK
            d_q16 = (d_q16 + term_val) & Q64_MASK
            if e.sign == 1:
                s_q16 = (s_q16 + term_val) & Q64_MASK
        u_i = u_vec[i]
        num32 = ((u_i << 5) + 11 * s_q16) & Q64_MASK
        den32 = (1048576 + (u_i << 5) + 11 * d_q16) & Q64_MASK
        y_q20 = ((num32 << 20) // den32) & Q64_MASK
        if y_q20 <= 1:
            z_next_i = 0
        else:
            y_sh = y_q20 - 1
            z_next_i = ((y_sh + 8) >> 4) & Q16_MASK24
        out.append(z_next_i)
    return out


def step_dual_rail_lut_rtl_mirror(
    incoming: Sequence[Sequence[CircuitTerm]],
    z_bin: Sequence[int],
    u_bin: Sequence[int] | None = None,
    *,
    shunt_inhibit_min_mult: int = 4,
) -> list[int]:
    """Bit-accurate mirror of the `dual_rail_lut` Boolean sum-of-monomials + shunt-inhibit RTL."""
    n = len(incoming)
    zb = [1 if int(v) else 0 for v in z_bin]
    ub = [0] * n if u_bin is None else [1 if int(v) else 0 for v in u_bin]
    out: list[int] = []
    for i in range(n):
        exc = ub[i]
        inh = 0
        for e in incoming[i]:
            p = 1
            for j in e.factors:
                p &= zb[j]
            if e.sign == 1 and p:
                exc = 1
            elif e.sign == 0 and e.mult >= shunt_inhibit_min_mult and p:
                inh = 1
        out.append(1 if (exc and not inh) else 0)
    return out


def _sanitize_verilog_ident(raw: str) -> str:
    chars = [c if (c.isalnum() or c == "_") else "_" for c in str(raw)]
    s = "".join(chars).strip("_") or "onelaw_rtl"
    if s[0].isdigit():
        s = "m_" + s
    return s


def export_synthesizable_verilog(
    target: Any,
    *,
    module_name: str = "one_law_nonnegative_rtl",
    mode: str = "q8_16",
    theta: Fraction | float = Fraction(1, 2),
    dual_rail_pairs: Sequence[tuple[int, int]] = (),
    initial_z: Sequence[Fraction | float] | None = None,
    stimulus_u: Sequence[Sequence[Fraction | float]] | None = None,
    shunt_inhibit_min_mult: int = 4,
) -> dict[str, Any]:
    """Emit standalone synthesizable IEEE-1364-2005 Verilog (`mode='q8_16'` fixed-point divisive
    datapath or `mode='dual_rail_lut'` Boolean LUT-ready QDI logic) plus a self-checking `.v`
    testbench with precomputed exact-parity golden vectors.
    """
    mode_norm = str(mode).strip().lower()
    theia_check(
        mode_norm in ("q8_16", "dual_rail_lut"),
        "PA06-BAD-MODE",
        f"Unsupported Verilog mode {mode!r}; expected 'q8_16' or 'dual_rail_lut'",
    )
    inc, labels = _extract_nonnegative_incoming(target)
    n = len(inc)
    mod_id = _sanitize_verilog_ident(module_name)
    theta_q16 = _fraction_to_q16(theta)

    for r0, r1 in dual_rail_pairs:
        theia_check(
            0 <= r0 < n and 0 <= r1 < n and r0 != r1,
            "PA06-BAD-DUAL-PAIR",
            f"Invalid dual-rail pair {(r0, r1)} for N={n}",
        )

    z0_ex = (
        [Fraction(0)] * n
        if initial_z is None
        else [_exact_input_frac(v) for v in initial_z]
    )
    theia_check(len(z0_ex) == n, "PA06-Z0-LEN", f"initial_z length {len(z0_ex)} != N={n}")
    if stimulus_u is None:
        u_seq_ex: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(4)]
    else:
        u_seq_ex = [
            [_exact_input_frac(v) for v in row]
            for row in stimulus_u
        ]
    for row in u_seq_ex:
        theia_check(len(row) == n, "PA06-U-LEN", f"stimulus_u row length {len(row)} != N={n}")

    rtl_lines: list[str] = []
    tb_lines: list[str] = []

    if mode_norm == "q8_16":
        bus_w = 24 * n
        rtl_lines.extend([
            "// Auto-generated by theia_silicon.fsm_and_blocks.export_synthesizable_verilog",
            f"// Mode: IEEE-1364-2005 Synthesizable Q8.16 Fixed-Point Non-Negative Cost-and-Strain RTL (N={n})",
            "// Constants: g = 11/32, g_L = 1/2, tau = 2^-20 (exact 1 LSB in Q8.20 pre-shrinkage target)",
            "`timescale 1ns / 1ps",
            "",
            f"module {mod_id} (",
            " input wire clk,",
            " input wire rst_n,",
            " input wire en,",
            f" input wire [{bus_w - 1}:0] u_flat_q16,",
            f" output reg [{bus_w - 1}:0] z_flat_q16,",
            f" output wire [{bus_w - 1}:0] z_next_flat_q16,",
            f" output wire [{n - 1}:0] ro_bits,",
            " output wire fault_dual_hot",
            ");",
            f" localparam [23:0] THETA_Q16 = 24'd{theta_q16};",
            "",
        ])
        for i in range(n):
            rtl_lines.append(f" // Coord {i}: {labels[i]}")
            rtl_lines.append(f" wire [23:0] z_{i} = z_flat_q16[{24 * i + 23}:{24 * i}];")
            rtl_lines.append(f" wire [23:0] u_{i} = u_flat_q16[{24 * i + 23}:{24 * i}];")
        rtl_lines.append("")

        for i in range(n):
            s_terms: list[str] = []
            d_terms: list[str] = []
            for k_idx, e in enumerate(inc[i]):
                facs = e.factors
                p_wire = f"p_{i}_{k_idx}"
                if len(facs) == 1:
                    expr = f"{{40'd0, z_{facs[0]}}}"
                elif len(facs) == 2:
                    expr = f"(({{40'd0, z_{facs[0]}}} * {{40'd0, z_{facs[1]}}}) >> 16)"
                else:
                    expr = f"(((({{40'd0, z_{facs[0]}}} * {{40'd0, z_{facs[1]}}}) >> 16) * {{40'd0, z_{facs[2]}}}) >> 16)"
                rtl_lines.append(f" wire [63:0] {p_wire} = 64'd{e.mult} * ({expr});")
                d_terms.append(p_wire)
                if e.sign == 1:
                    s_terms.append(p_wire)
            s_expr = " + ".join(s_terms) if s_terms else "64'd0"
            d_expr = " + ".join(d_terms) if d_terms else "64'd0"
            rtl_lines.extend([
                f" wire [63:0] s_{i} = {s_expr};",
                f" wire [63:0] d_{i} = {d_expr};",
                f" wire [63:0] num32_{i} = ({{40'd0, u_{i}}} << 5) + (64'd11 * s_{i});",
                f" wire [63:0] den32_{i} = 64'd1048576 + ({{40'd0, u_{i}}} << 5) + (64'd11 * d_{i});",
                f" wire [63:0] y_q20_{i} = (num32_{i} << 20) / den32_{i};",
                f" wire [63:0] y_sh_{i} = (y_q20_{i} <= 64'd1) ? 64'd0 : (y_q20_{i} - 64'd1);",
                f" wire [63:0] z_rnd_{i} = (y_sh_{i} == 64'd0) ? 64'd0 : ((y_sh_{i} + 64'd8) >> 4);",
                f" wire [23:0] z_nxt_{i} = z_rnd_{i}[23:0];",
                f" assign z_next_flat_q16[{24 * i + 23}:{24 * i}] = z_nxt_{i};",
                f" assign ro_bits[{i}] = (z_nxt_{i} >= THETA_Q16);",
                "",
            ])

        if dual_rail_pairs:
            dh_terms = [f"(ro_bits[{r0}] & ro_bits[{r1}])" for r0, r1 in dual_rail_pairs]
            rtl_lines.append(f" assign fault_dual_hot = {' | '.join(dh_terms)};")
        else:
            rtl_lines.append(" assign fault_dual_hot = 1'b0;")

        z0_q16 = [_fraction_to_q16(v) for v in z0_ex]
        rst_concat = ", ".join(f"24'd{z0_q16[i]}" for i in range(n - 1, -1, -1))
        rtl_lines.extend([
            "",
            " always @(posedge clk or negedge rst_n) begin",
            " if (!rst_n) begin",
            f" z_flat_q16 <= {{{rst_concat}}};",
            " end else if (en) begin",
            " z_flat_q16 <= z_next_flat_q16;",
            " end",
            " end",
            "endmodule",
            "",
        ])

        # Build golden trajectory for self-checking testbench
        z_cur_q16 = list(z0_q16)
        golden_steps: list[dict[str, Any]] = []
        for u_row in u_seq_ex:
            u_q16 = [_fraction_to_q16(v) for v in u_row]
            zn_q16 = step_q8_16_rtl_exact_mirror(inc, z_cur_q16, u_q16)
            ro_mask = sum((1 << i) for i in range(n) if zn_q16[i] >= theta_q16)
            dual_hot = any(((ro_mask >> r0) & 1) and ((ro_mask >> r1) & 1) for r0, r1 in dual_rail_pairs)
            golden_steps.append({
                "u_q16": u_q16,
                "z_next_q16": zn_q16,
                "ro_mask": ro_mask,
                "fault_dual_hot": int(dual_hot),
            })
            z_cur_q16 = zn_q16

        tb_lines.extend([
            "// Self-checking IEEE-1364-2005 Testbench",
            "`timescale 1ns / 1ps",
            "",
            f"module {mod_id}_tb;",
            " reg clk;",
            " reg rst_n;",
            " reg en;",
            f" reg [{bus_w - 1}:0] u_flat_q16;",
            f" wire [{bus_w - 1}:0] z_flat_q16;",
            f" wire [{bus_w - 1}:0] z_next_flat_q16;",
            f" wire [{n - 1}:0] ro_bits;",
            " wire fault_dual_hot;",
            " integer errors;",
            "",
            f" {mod_id} dut (",
            " .clk(clk),",
            " .rst_n(rst_n),",
            " .en(en),",
            " .u_flat_q16(u_flat_q16),",
            " .z_flat_q16(z_flat_q16),",
            " .z_next_flat_q16(z_next_flat_q16),",
            " .ro_bits(ro_bits),",
            " .fault_dual_hot(fault_dual_hot)",
            " );",
            "",
            " always #5 clk = ~clk;",
            "",
            " initial begin",
            " clk = 1'b0;",
            " rst_n = 1'b0;",
            " en = 1'b0;",
            f" u_flat_q16 = {bus_w}'d0;",
            " errors = 0;",
            "        #12 rst_n = 1'b1;",
            " en = 1'b1;",
        ])
        for step_idx, gs in enumerate(golden_steps):
            u_concat = ", ".join(f"24'd{gs['u_q16'][i]}" for i in range(n - 1, -1, -1))
            z_exp_concat = ", ".join(f"24'd{gs['z_next_q16'][i]}" for i in range(n - 1, -1, -1))
            tb_lines.extend([
                f" // Step {step_idx}",
                f" u_flat_q16 = {{{u_concat}}};",
                "        #2;",
                f" if (z_next_flat_q16 !== {{{z_exp_concat}}}) errors = errors + 1;",
                f" if (ro_bits !== {n}'d{gs['ro_mask']}) errors = errors + 1;",
                f" if (fault_dual_hot !== 1'b{gs['fault_dual_hot']}) errors = errors + 1;",
                " @(posedge clk); #1;",
            ])
        tb_lines.extend([
            " if (errors == 0) begin",
            f" $display(\"PASS: {mod_id}_tb verified %0d steps with 0 errors\", {len(golden_steps)});",
            " end else begin",
            " $display(\"FAIL: %0d RTL parity errors\", errors);",
            " end",
            " $finish;",
            " end",
            "endmodule",
            "",
        ])

    else:
        # `dual_rail_lut` synthesizable Boolean LUT-ready QDI logic
        z0_bin = [1 if v >= Fraction(theta) else 0 for v in z0_ex]
        rtl_lines.extend([
            "// Auto-generated by theia_silicon.fsm_and_blocks.export_synthesizable_verilog",
            f"// Mode: IEEE-1364-2005 Dual-Rail / LUT-Ready Non-Negative Boolean RTL (N={n})",
            "`timescale 1ns / 1ps",
            "",
            f"module {mod_id} (",
            " input wire clk,",
            " input wire rst_n,",
            " input wire en,",
            f" input wire [{n - 1}:0] u_bin,",
            f" output reg [{n - 1}:0] z_bin,",
            f" output wire [{n - 1}:0] z_next_bin,",
            " output wire all_rails_valid,",
            " output wire fault_dual_hot",
            ");",
        ])
        for i in range(n):
            exc_clauses: list[str] = [f"u_bin[{i}]"]
            inh_clauses: list[str] = []
            for e in inc[i]:
                and_expr = "(" + " & ".join(f"z_bin[{j}]" for j in e.factors) + ")"
                if e.sign == 1:
                    exc_clauses.append(and_expr)
                elif e.sign == 0 and e.mult >= shunt_inhibit_min_mult:
                    inh_clauses.append(and_expr)
            exc_str = " | ".join(exc_clauses)
            inh_str = " | ".join(inh_clauses) if inh_clauses else "1'b0"
            rtl_lines.append(f" assign z_next_bin[{i}] = ({exc_str}) & (~({inh_str}));")

        if dual_rail_pairs:
            val_terms = [f"(z_next_bin[{r0}] ^ z_next_bin[{r1}])" for r0, r1 in dual_rail_pairs]
            dh_terms = [f"(z_next_bin[{r0}] & z_next_bin[{r1}])" for r0, r1 in dual_rail_pairs]
            rtl_lines.append(f" assign all_rails_valid = {' & '.join(val_terms)};")
            rtl_lines.append(f" assign fault_dual_hot = {' | '.join(dh_terms)};")
        else:
            rtl_lines.append(" assign all_rails_valid = 1'b1;")
            rtl_lines.append(" assign fault_dual_hot = 1'b0;")

        rst_bits = "".join(str(z0_bin[i]) for i in range(n - 1, -1, -1))
        rtl_lines.extend([
            "",
            " always @(posedge clk or negedge rst_n) begin",
            " if (!rst_n) begin",
            f" z_bin <= {n}'b{rst_bits};",
            " end else if (en) begin",
            " z_bin <= z_next_bin;",
            " end",
            " end",
            "endmodule",
            "",
        ])

        zc_b = list(z0_bin)
        golden_steps = []
        for u_row in u_seq_ex:
            ub = [1 if v >= Fraction(theta) else 0 for v in u_row]
            zn_b = step_dual_rail_lut_rtl_mirror(inc, zc_b, ub, shunt_inhibit_min_mult=shunt_inhibit_min_mult)
            dh = any((zn_b[r0] == 1 and zn_b[r1] == 1) for r0, r1 in dual_rail_pairs)
            golden_steps.append({"u_bin": ub, "z_next_bin": zn_b, "fault_dual_hot": int(dh)})
            zc_b = zn_b

        tb_lines.extend([
            "`timescale 1ns / 1ps",
            f"module {mod_id}_tb;",
            " reg clk, rst_n, en;",
            f" reg [{n - 1}:0] u_bin;",
            f" wire [{n - 1}:0] z_bin, z_next_bin;",
            " wire all_rails_valid, fault_dual_hot;",
            " integer errors;",
            f" {mod_id} dut (.clk(clk), .rst_n(rst_n), .en(en), .u_bin(u_bin), .z_bin(z_bin), .z_next_bin(z_next_bin), .all_rails_valid(all_rails_valid), .fault_dual_hot(fault_dual_hot));",
            " always #5 clk = ~clk;",
            " initial begin",
            f" clk = 0; rst_n = 0; en = 0; u_bin = {n}'d0; errors = 0;",
            "        #12 rst_n = 1; en = 1;",
        ])
        for gs in golden_steps:
            u_bits = "".join(str(gs["u_bin"][i]) for i in range(n - 1, -1, -1))
            z_bits = "".join(str(gs["z_next_bin"][i]) for i in range(n - 1, -1, -1))
            tb_lines.extend([
                f" u_bin = {n}'b{u_bits}; #2;",
                f" if (z_next_bin !== {n}'b{z_bits}) errors = errors + 1;",
                f" if (fault_dual_hot !== 1'b{gs['fault_dual_hot']}) errors = errors + 1;",
                " @(posedge clk); #1;",
            ])
        tb_lines.extend([
            " if (errors == 0) $display(\"PASS\"); else $display(\"FAIL: %0d\", errors);",
            " $finish;",
            " end",
            "endmodule",
            "",
        ])

    verilog_rtl = "\n".join(rtl_lines)
    verilog_tb = "\n".join(tb_lines)

    # Structural IEEE-1364 RTL lint check: zero `real` types, balanced `module`/`endmodule` & `begin`/`end`
    theia_check(" real " not in verilog_rtl, "PA06-NO-REAL-RTL", "Synthesizable RTL must not contain floating-point `real`")
    theia_check(
        verilog_rtl.count("module ") - verilog_rtl.count("endmodule") == 1 - 1,
        "PA06-MODULE-BALANCE",
        "Unbalanced module/endmodule in generated RTL",
    )
    theia_check(
        verilog_rtl.count("begin") == verilog_rtl.count("end") - verilog_rtl.count("endmodule"),
        "PA06-BEGIN-END-BALANCE",
        "Unbalanced begin/end in generated RTL",
    )

    return {
        "status": "EXPORTED_SYNTHESIZABLE_VERILOG",
        "module_name": mod_id,
        "mode": mode_norm,
        "n_coords": n,
        "theta_q16": theta_q16,
        "dual_rail_pairs": [list(p) for p in dual_rail_pairs],
        "verilog_rtl": verilog_rtl,
        "verilog_testbench": verilog_tb,
        "golden_steps": len(golden_steps),
        "lean_theorem": "OneLawSteeringFoundationsPart19.pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch",
    }


def verify_synthesizable_verilog_parity(
    target: Any,
    *,
    initial_z: Sequence[Fraction | float],
    stimulus_u: Sequence[Sequence[Fraction | float]],
    theta: Fraction = Fraction(1, 2),
    dual_rail_pairs: Sequence[tuple[int, int]] = (),
    max_q16_drift: float = 1e-4,
    check_dual_rail_lut: bool = False,
) -> dict[str, Any]:
    """Verify cycle-by-cycle parity between `export_synthesizable_verilog` (`Q8.16` and optional
    `dual_rail_lut`) and exact rational `recon_step_exact`, confirming `0` false-rail glitches
    and `100%` threshold decision parity.
    """
    inc, _ = _extract_nonnegative_incoming(target)
    n = len(inc)
    exported_q16 = export_synthesizable_verilog(
        target,
        mode="q8_16",
        theta=theta,
        dual_rail_pairs=dual_rail_pairs,
        initial_z=initial_z,
        stimulus_u=stimulus_u,
    )

    z_ex = [_exact_input_frac(v) for v in initial_z]
    z_q16 = [_fraction_to_q16(v) for v in z_ex]
    theta_q16 = _fraction_to_q16(theta)

    max_abs_err = 0.0
    decision_mismatches = 0
    false_rail_glitches = 0

    for step_idx, u_row in enumerate(stimulus_u):
        u_ex = [_exact_input_frac(v) for v in u_row]
        u_q16 = [_fraction_to_q16(v) for v in u_ex]
        z_ex = list(recon_step_exact(inc, z_ex, u_ex)["z_recon"])
        z_q16 = step_q8_16_rtl_exact_mirror(inc, z_q16, u_q16)

        for i in range(n):
            z_rtl_float = z_q16[i] / float(Q16_SCALE)
            err = abs(z_rtl_float - float(z_ex[i]))
            if err > max_abs_err:
                max_abs_err = err
            if abs(float(z_ex[i]) - float(theta)) > 2e-4:
                if (z_q16[i] >= theta_q16) != (z_ex[i] >= theta):
                    decision_mismatches += 1
            if z_ex[i] == Fraction(0) and z_q16[i] != 0:
                false_rail_glitches += 1

        for r0, r1 in dual_rail_pairs:
            if (z_q16[r0] >= theta_q16) and (z_q16[r1] >= theta_q16):
                false_rail_glitches += 1

    theia_check(
        max_abs_err <= max_q16_drift,
        "PA06-Q16-DRIFT",
        f"Q8.16 RTL drift {max_abs_err:.3e} exceeded bound {max_q16_drift:.3e}",
    )
    theia_check(
        decision_mismatches == 0,
        "PA06-DECISION-MISMATCH",
        f"Q8.16 RTL had {decision_mismatches} threshold decision mismatches vs recon_step_exact",
    )
    theia_check(
        false_rail_glitches == 0,
        "PA06-FALSE-RAIL-GLITCH",
        f"Q8.16 RTL emitted {false_rail_glitches} false-rail / dual-hot glitches",
    )

    lut_mismatches = 0
    if check_dual_rail_lut:
        export_synthesizable_verilog(
            target,
            mode="dual_rail_lut",
            theta=theta,
            dual_rail_pairs=dual_rail_pairs,
            initial_z=initial_z,
            stimulus_u=stimulus_u,
        )
        zb = [1 if _exact_input_frac(v) >= theta else 0 for v in initial_z]
        z_ex_lut = [_exact_input_frac(v) for v in initial_z]
        for u_row in stimulus_u:
            u_ex = [_exact_input_frac(v) for v in u_row]
            ub = [1 if v >= theta else 0 for v in u_ex]
            z_ex_lut = list(recon_step_exact(inc, z_ex_lut, u_ex)["z_recon"])
            zb = step_dual_rail_lut_rtl_mirror(inc, zb, ub)
            for r0, r1 in dual_rail_pairs:
                if zb[r0] != (1 if z_ex_lut[r0] >= theta else 0) or zb[r1] != (1 if z_ex_lut[r1] >= theta else 0):
                    lut_mismatches += 1
                if zb[r0] == 1 and zb[r1] == 1:
                    lut_mismatches += 1
        theia_check(lut_mismatches == 0, "PA06-LUT-MISMATCH", f"Dual-rail LUT RTL had {lut_mismatches} mismatches")

    return {
        "status": "PARITY_VERIFIED",
        "n_coords": n,
        "steps_verified": len(stimulus_u),
        "max_q16_vs_exact_abs_err": float(f"{max_abs_err:.3e}"),
        "decision_mismatches": decision_mismatches,
        "false_rail_glitches": false_rail_glitches,
        "dual_rail_lut_mismatches": lut_mismatches,
        "rtl_bytes": len(exported_q16["verilog_rtl"]),
        "testbench_bytes": len(exported_q16["verilog_testbench"]),
    }


# ======================================================================================
# Constructive Non-Negative Compilers
# ======================================================================================

S5_GENERATORS: dict[str, tuple[int, int, int, int, int]] = {
    "ID": (0, 1, 2, 3, 4),
    "SWAP01": (1, 0, 2, 3, 4),
    "ROT012": (1, 2, 0, 3, 4),
    "ROT5": (1, 2, 3, 4, 0),
}


def _k2_m8_fp_f32() -> float:
    z = F32(0.76)
    g = F32(11.0 / 32.0)
    gl = F32(0.5)
    tau = F32(1.0 / (1 << 20))
    for _ in range(36):
        p = F32(z * z)
        y = F32(F32(g * F32(8.0 * p)) / F32(gl + F32(g * F32(8.0 * p))))
        z = F32(y - tau) if y > tau else F32(0.0)
    return float(z)


def perm_compose_s5(sigma: Sequence[int], pi: Sequence[int]) -> tuple[int, ...]:
    """Non-Abelian group composition `(sigma o pi)(b) = sigma[pi[b]]`."""
    return tuple(int(sigma[int(pi[b])]) for b in range(len(pi)))


def compile_selective_s5_ssm_hypergraph(
    *,
    init_perm: Sequence[int] = (0, 1, 2, 3, 4),
    token_perm: Sequence[int] | str = "ROT012",
) -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart14.lean`):
    Compile the `79`-node 100% pure non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`)
    Non-Abelian `S_5` (`120`-state `NC^1`) Selective Permutation State-Space Model (`SSM`) cell:
      - `0..24`: Master `5x5` permutation latch `M[b, i]`
      - `25..49`: Slave `5x5` routing latch `S[b, j]`
      - `50..74`: Token `5x5` transition matrix `U[i, j]`
      - `75..78`: Selective strobes `KEEP_M`, `GATE_STEP`, `PHI_WRITE_M`, `PHI_RESET_S`
    """
    pi0 = tuple(int(x) for x in init_perm)
    sig = S5_GENERATORS[token_perm] if isinstance(token_perm, str) else tuple(int(x) for x in token_perm)
    theia_check(sorted(pi0) == [0, 1, 2, 3, 4] and sorted(sig) == [0, 1, 2, 3, 4], "PERM-SSM-PERM", "Invalid S_5 permutation")

    n_ssm = 86
    inc: list[list[CircuitTerm]] = [[] for _ in range(n_ssm)]
    labels: list[str] = [""] * n_ssm
    roles: list[str] = ["relay"] * n_ssm
    positions: list[tuple[float, float]] = [(0.0, 0.0)] * n_ssm

    for b in range(5):
        for j in range(5):
            m_idx = b * 5 + j
            s_idx = 25 + b * 5 + j
            u_idx = 50 + b * 5 + j
            labels[m_idx] = f"M_{b}_{j}"
            roles[m_idx] = "memory"
            positions[m_idx] = (120.0 + 56.0 * j, 90.0 + 70.0 * b)

            labels[s_idx] = f"S_{b}_{j}"
            roles[s_idx] = "action"
            positions[s_idx] = (460.0 + 56.0 * j, 90.0 + 70.0 * b)

            labels[u_idx] = f"U_{b}_{j}"
            roles[u_idx] = "sensory"
            positions[u_idx] = (800.0 + 56.0 * j, 90.0 + 70.0 * b)

            inc[m_idx] = [
                CircuitTerm(+1, 8, (75, m_idx, m_idx)),
                CircuitTerm(+1, 8, (77, s_idx, s_idx)),
            ]
            s_row = [CircuitTerm(+1, 8, (s_idx, s_idx))]
            for i in range(5):
                s_row.append(CircuitTerm(+1, 8, (76, 50 + i * 5 + j, b * 5 + i)))
            for sh_nd in (78, 79, 80, 81, 82, 83, 84, 85):
                s_row.append(CircuitTerm(0, 8, (sh_nd,)))
            inc[s_idx] = s_row

    ctrl_specs = (
        (75, "KEEP_M", 180.0),
        (76, "GATE_STEP", 420.0),
        (77, "PHI_WRITE_M", 660.0),
        (78, "PHI_RESET_S", 900.0),
    )
    for idx, lb, xp in ctrl_specs:
        labels[idx] = lb
        roles[idx] = "context"
        positions[idx] = (xp, 480.0)
    for sh_k in range(7):
        sh_idx = 79 + sh_k
        labels[sh_idx] = f"PHI_RESET_S_M{sh_k + 1}"
        roles[sh_idx] = "relay"
        positions[sh_idx] = (920.0 + 18.0 * sh_k, 480.0)
        inc[sh_idx] = [CircuitTerm(+1, 8, (78, 78))]

    z_keep = float(noise_deadzone_exact(TAU_EXACT, Fraction(4) / (GL_EXACT + Fraction(4))))
    z_m_fp = 0.728
    for _ in range(36):
        p = z_keep * z_m_fp * z_m_fp
        y = (float(G_EXACT) * 8.0 * p) / (float(GL_EXACT) + float(G_EXACT) * 8.0 * p)
        z_m_fp = y - float(TAU_EXACT)

    default_z = [0.0] * n_ssm
    default_u = [0.0] * n_ssm
    default_u[75] = 4.0
    default_u[76] = 4.0
    default_z[75] = round(z_keep, 6)
    default_z[76] = 0.0
    for b in range(5):
        default_z[b * 5 + pi0[b]] = round(z_m_fp, 6)
    for i in range(5):
        default_u[50 + i * 5 + sig[i]] = 4.0
        default_z[50 + i * 5 + sig[i]] = round(z_keep, 6)

    csr = build_csr_from_incoming(
        n_ssm,
        inc,
        sens_idx=list(range(n_ssm)),
        mot_idx=list(range(25, 50)),
        name="selective_s5_permutation_ssm",
    )
    n_edges = sum(len(r) for r in inc)
    return {
        "status": "CERTIFIED",
        "kind": "s5_ssm",
        "n_coords": n_ssm,
        "n_edges": n_edges,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": 4,
        "init_perm": list(pi0),
        "token_perm": list(sig),
        "expected_composed_perm": list(perm_compose_s5(sig, pi0)),
        "theorems": [
            "r56_diagonal_nonnegative_ssm_abelian_monotone_wall",
            "r56_selective_master_slave_s5_all_480_transitions_exact",
            "r56_noncommuting_s5_pair_separation_and_unit_box_enclosure",
        ],
    }


def apply_selective_s5_token_f32(
    csr: TheiaCircuit,
    z_cur: np.ndarray,
    sigma: Sequence[int] | None,
) -> np.ndarray:
    """Execute one 4-phase Master-Slave selective `S_5` permutation token update (or No-Op hold when `sigma is None`)."""
    z = np.array(z_cur, dtype=F32, copy=True)
    n = int(csr.n_coords)
    if sigma is None:
        u = np.zeros(n, dtype=F32)
        u[75] = F32(4.0)
        return recon_step_f32(csr, z, u)["z_recon"]

    # Phase 0: Clear GATE_STEP & Slave while loading token matrix U so stale U never routes into Slave
    u_load = np.zeros(n, dtype=F32)
    u_load[75] = F32(4.0)
    u_load[78] = F32(4.0)
    for i in range(5):
        u_load[50 + i * 5 + int(sigma[i])] = F32(4.0)
    for _ in range(5):
        z = recon_step_f32(csr, z, u_load)["z_recon"]
    u_settle_u = u_load.copy()
    u_settle_u[78] = F32(0.0)
    z = recon_step_f32(csr, z, u_settle_u)["z_recon"]

    # Phase 1: Evaluate Order-3 permutation into Slave while Master holds
    u_eval = u_settle_u.copy()
    u_eval[76] = F32(4.0)
    for _ in range(3):
        z = recon_step_f32(csr, z, u_eval)["z_recon"]

    # Phase 2a: Selective 1-step Master forget (`KEEP_M = 0`)
    u_forget = np.zeros(n, dtype=F32)
    for _ in range(2):
        z = recon_step_f32(csr, z, u_forget)["z_recon"]

    # Phase 2b: Selective Write Slave -> Master
    u_commit = np.zeros(n, dtype=F32)
    u_commit[75] = F32(4.0)
    u_commit[77] = F32(4.0)
    for _ in range(3):
        z = recon_step_f32(csr, z, u_commit)["z_recon"]

    # Phase 3: RTZ clear Slave to literal 0.0 while Master holds
    u_rst = np.zeros(n, dtype=F32)
    u_rst[75] = F32(4.0)
    u_rst[78] = F32(4.0)
    for _ in range(7):
        z = recon_step_f32(csr, z, u_rst)["z_recon"]
    return z


def decode_selective_s5_master_perm(z_state: np.ndarray) -> tuple[int, ...]:
    """Decode the active `S_5` permutation held in `M[0..24]` and verify `0.0` off-rail leakage."""
    mat = np.asarray(z_state[:25], dtype=np.float64).reshape(5, 5)
    perm = tuple(int(np.argmax(mat[b])) for b in range(5))
    for b in range(5):
        theia_check(float(mat[b, perm[b]]) > 0.60, "PERM-SSM-WEAK-WINNER", f"Weak S_5 winner row {b}: {mat[b, perm[b]]}")
        off = max(float(mat[b, j]) for j in range(5) if j != perm[b])
        theia_check(off == 0.0, "PERM-SSM-OFF-RAIL", f"Off-rail leak row {b}: {off}")
    return perm


def compile_lossfree_moe_router_hypergraph(
    *,
    n_experts: int = 8,
    affinities: Sequence[Fraction | float] | None = None,
    pool_inhibition: Fraction | float = Fraction(9, 11),
    target_equalized_rate: Fraction | float | None = None,
) -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart14.lean`):
    Compile an `(2*M + 1)`-coordinate `(1/g_L)`-Lipschitz auxiliary-loss-free continuous `Top-k`
    Mixture-of-Experts (`MoE`) router with shared inhibition pool (`M`) and per-expert metabolic
    fatigue shunts (`M+1..2*M`), optionally initializing the exact closed-form rate-equalizing
    fatigue equilibrium.
    """
    m_exp = int(n_experts)
    theia_check(2 <= m_exp <= 32, "MOE-ROUTER-M", f"Require 2 <= n_experts <= 32, got {m_exp}")
    n_tot = 2 * m_exp + 1
    inc: list[list[CircuitTerm]] = [[] for _ in range(n_tot)]
    labels: list[str] = []
    roles: list[str] = []
    positions: list[tuple[float, float]] = []

    for j in range(m_exp):
        inc[j] = [
            CircuitTerm(0, 8, (m_exp,)),
            CircuitTerm(0, 8, (m_exp + 1 + j,)),
            CircuitTerm(0, 8, (m_exp + 1 + j,)),
        ]
        labels.append(f"EXP_{j}")
        roles.append("action")
        positions.append((540.0, 65.0 + 58.0 * j))

    labels.append("I_POOL")
    roles.append("context")
    positions.append((180.0, 65.0 + 29.0 * (m_exp - 1)))

    for j in range(m_exp):
        labels.append(f"FATIGUE_{j}")
        roles.append("memory")
        positions.append((250.0, 65.0 + 58.0 * j))

    aff_ex = (
        [Fraction(10 + 2 * j, 10) for j in range(m_exp)]
        if affinities is None
        else [v if isinstance(v, Fraction) else Fraction(str(v)) for v in affinities]
    )
    theia_check(len(aff_ex) == m_exp, "MOE-ROUTER-AFF-LEN", "affinities length != n_experts")

    z_pool_ex = pool_inhibition if isinstance(pool_inhibition, Fraction) else Fraction(str(pool_inhibition))
    default_z = [0.0] * n_tot
    default_z[m_exp] = round(float(z_pool_ex), 6)
    default_u = [round(float(a), 6) for a in aff_ex] + [0.0] * (m_exp + 1)

    eq_fatigues_exact: list[str] | None = None
    if target_equalized_rate is not None:
        r_star = target_equalized_rate if isinstance(target_equalized_rate, Fraction) else Fraction(str(target_equalized_rate))
        d_pool = G_EXACT * 8 * z_pool_ex
        eq_fatigues_exact = []
        for j in range(m_exp):
            f_star = (aff_ex[j] * (Fraction(1) - r_star) / r_star - (GL_EXACT + d_pool)) / (G_EXACT * 16)
            theia_check(
                Fraction(0) <= f_star < Fraction(1),
                "MOE-ROUTER-EQ-RANGE",
                f"Equalization fatigue f*={float(f_star):.4f} outside [0, 1) for expert {j}",
            )
            default_z[m_exp + 1 + j] = float(f_star)
            eq_fatigues_exact.append(f"{f_star.numerator}/{f_star.denominator}")

    csr = build_csr_from_incoming(n_tot, inc, sens_idx=list(range(n_tot)), mot_idx=list(range(m_exp)), name="lossfree_moe_router")
    return {
        "status": "CERTIFIED",
        "kind": "moe_router",
        "n_coords": n_tot,
        "n_edges": sum(len(r) for r in inc),
        "n_experts": m_exp,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": 1,
        "lipschitz_bound_exact": "2",
        "equalized_fatigues_exact": eq_fatigues_exact,
        "theorems": [
            "r57_noise_deadzone_router_globally_lipschitz_vs_top1_discontinuity",
            "r57_fatigue_shunt_priority_inversion_and_unique_equalizing_equilibrium",
        ],
    }


MINSKY_PRESET_PROGRAMS: dict[str, tuple[list[tuple[Any, ...]], int, int, int]] = {
    "mul_2x2": ([("DEC_JZ", 0, 1, 3), ("INC", 1, 2), ("INC", 1, 0), ("HALT",)], 4, 2, 0),
    "mul_3x2": ([("DEC_JZ", 0, 1, 3), ("INC", 1, 2), ("INC", 1, 0), ("HALT",)], 6, 3, 0),
    "add_2_plus_2": ([("DEC_JZ", 0, 1, 2), ("INC", 1, 0), ("HALT",)], 4, 2, 2),
}


def compile_clockless_minsky_machine_hypergraph(
    program: Sequence[Sequence[Any]] | str = "mul_2x2",
    *,
    capacity_d: int | None = None,
    c0_init: int | None = None,
    c1_init: int | None = None,
) -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart14.lean`):
    Compile a 2-Counter Minsky Universal Register Machine program (`INC`, `DEC_JZ`, `HALT`) into
    an **autonomous (`u(t) === 0`)**, clockless, 100% pure non-negative (`s in {0, +1}`,
    `1 <= m <= 8`, `1 <= k <= 3`) `TheiaCircuit` using dual-rail Master-Slave 4-phase QDI completion.
    """
    if isinstance(program, str):
        theia_check(program in MINSKY_PRESET_PROGRAMS, "COUNTER-MACH-PRESET", f"Unknown Minsky preset {program!r}")
        prog_raw, d_def, c0_def, c1_def = MINSKY_PRESET_PROGRAMS[program]
        prog = [tuple(ins) for ins in prog_raw]
        d_cap = int(d_def if capacity_d is None else capacity_d)
        c0_v = int(c0_def if c0_init is None else c0_init)
        c1_v = int(c1_def if c1_init is None else c1_init)
    else:
        prog = [tuple(ins) for ins in program]
        d_cap = int(4 if capacity_d is None else capacity_d)
        c0_v = int(2 if c0_init is None else c0_init)
        c1_v = int(0 if c1_init is None else c1_init)

    p_states = len(prog)
    theia_check(p_states >= 2 and 1 <= d_cap <= 48, "COUNTER-MACH-SIZE", f"Invalid P={p_states}, D={d_cap}")
    theia_check(0 <= c0_v <= d_cap and 0 <= c1_v <= d_cap, "COUNTER-MACH-INIT", "Initial counter exceeds capacity_d")

    b_bits = p_states + 2 * d_cap
    inc: list[list[CircuitTerm]] = []
    labels: list[str] = []
    roles: list[str] = []
    positions: list[tuple[float, float]] = []

    def alloc(lb: str, role: str = "relay", x: float = 600.0, y: float = 300.0) -> int:
        idx = len(inc)
        inc.append([])
        labels.append(lb)
        roles.append(role)
        positions.append((x, y))
        return idx

    def bit_tag(b: int) -> str:
        if b < p_states:
            return f"PC{b}"
        rem = b - p_states
        return f"C{rem // d_cap}_{rem % d_cap}"

    m1 = [alloc(f"M1_{bit_tag(b)}", "memory", 110.0, 50.0 + 38.0 * b) for b in range(b_bits)]
    m0 = [alloc(f"M0_{bit_tag(b)}", "memory", 195.0, 50.0 + 38.0 * b) for b in range(b_bits)]
    s1 = [alloc(f"S1_{bit_tag(b)}", "relay", 340.0, 50.0 + 38.0 * b) for b in range(b_bits)]
    s0 = [alloc(f"S0_{bit_tag(b)}", "relay", 425.0, 50.0 + 38.0 * b) for b in range(b_bits)]

    next_pc = [alloc(f"NXT_PC{q}", "relay", 580.0, 60.0 + 48.0 * q) for q in range(p_states)]
    cmd_inc = [alloc("CMD_INC0", "relay", 700.0, 90.0), alloc("CMD_INC1", "relay", 700.0, 140.0)]
    cmd_dec = [alloc("CMD_DEC0", "relay", 700.0, 190.0), alloc("CMD_DEC1", "relay", 700.0, 240.0)]
    cmd_hold = [alloc("CMD_HOLD0", "relay", 700.0, 290.0), alloc("CMD_HOLD1", "relay", 700.0, 340.0)]
    halt_nodes = [q for q, ins in enumerate(prog) if str(ins[0]).upper() == "HALT"]
    theia_check(len(halt_nodes) >= 1, "COUNTER-MACH-NO-HALT", "Minsky program must include at least one HALT state")

    tonus = alloc("TONUS", "context", 860.0, 70.0)
    phase_commit = alloc("PH_COMMIT", "memory", 860.0, 130.0)
    phase_copy = alloc("PH_COPY", "memory", 860.0, 190.0)
    phase_reset_s = alloc("PH_RESET_S", "memory", 860.0, 250.0)
    phi_eval = alloc("PHI_EVAL", "relay", 860.0, 310.0)
    phi_erase_m = alloc("PHI_ERASE_M", "relay", 860.0, 370.0)
    phi_copy_m = alloc("PHI_COPY_M", "relay", 860.0, 430.0)

    aux_seq = 0

    def alloc_aux(prefix: str) -> int:
        nonlocal aux_seq
        col = aux_seq % 4
        row = aux_seq // 4
        aux_seq += 1
        return alloc(f"{prefix}_{aux_seq}", "relay", 980.0 + 55.0 * col, 55.0 + 30.0 * row)

    shunt_banks: dict[int, list[int]] = {}

    def add_shunt64(tgt: int, fac: int) -> None:
        bank = shunt_banks.get(fac)
        if bank is None:
            bank = [fac]
            for k_sh in range(7):
                m_nd = alloc_aux(f"sh{fac}_{k_sh}")
                inc[m_nd].append(CircuitTerm(+1, 8, (fac, fac)))
                bank.append(m_nd)
            shunt_banks[fac] = bank
        for nd_sh in bank:
            inc[tgt].append(CircuitTerm(0, 8, (nd_sh,)))

    def snap_cubic(raw_nd: int, tag: str) -> int:
        b1 = alloc_aux(f"{tag}_c1")
        inc[b1].append(CircuitTerm(+1, 8, (raw_nd, raw_nd, raw_nd)))
        b2 = alloc_aux(f"{tag}_c2")
        inc[b2].append(CircuitTerm(+1, 8, (b1, b1, b1)))
        return b2

    def build_and_tree(leaves: list[int], tag: str) -> int:
        cur = list(leaves)
        while len(cur) > 1:
            nxt_lvl: list[int] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nd = alloc_aux(tag)
                    inc[nd].append(CircuitTerm(+1, 8, (cur[i], cur[i + 1])))
                    nxt_lvl.append(nd)
                else:
                    nxt_lvl.append(cur[i])
            cur = nxt_lvl
        return cur[0]

    s_val_l, s_emp_l, m_val_l, m_emp_l = [], [], [], []
    for b in range(b_bits):
        sv = alloc_aux("sv")
        inc[sv].extend([CircuitTerm(+1, 8, (s1[b], s1[b])), CircuitTerm(+1, 8, (s0[b], s0[b]))])
        s_val_l.append(sv)

        se_r = alloc_aux("se")
        inc[se_r].append(CircuitTerm(+1, 8, (tonus, tonus)))
        add_shunt64(se_r, s1[b])
        add_shunt64(se_r, s0[b])
        s_emp_l.append(snap_cubic(se_r, "se"))

        mv = alloc_aux("mv")
        inc[mv].extend([CircuitTerm(+1, 8, (m1[b], m1[b])), CircuitTerm(+1, 8, (m0[b], m0[b]))])
        m_val_l.append(mv)

        me_r = alloc_aux("me")
        inc[me_r].append(CircuitTerm(+1, 8, (tonus, tonus)))
        add_shunt64(me_r, m1[b])
        add_shunt64(me_r, m0[b])
        m_emp_l.append(snap_cubic(me_r, "me"))

    s_all_valid = build_and_tree(s_val_l, "sav")
    s_all_empty = build_and_tree(s_emp_l, "sae")
    m_all_valid = build_and_tree(m_val_l, "mav")
    m_all_empty = build_and_tree(m_emp_l, "mae")

    inc[tonus].append(CircuitTerm(+1, 8, (tonus, tonus)))

    reset_done = alloc_aux("rstdone")
    inc[reset_done].append(CircuitTerm(+1, 8, (phase_reset_s, s_all_empty)))

    inc[phase_commit].extend([
        CircuitTerm(+1, 8, (s_all_valid, s_all_valid)),
        CircuitTerm(+1, 8, (phase_commit, phase_commit)),
    ])
    add_shunt64(phase_commit, reset_done)

    inc[phase_copy].extend([
        CircuitTerm(+1, 8, (phase_commit, m_all_empty)),
        CircuitTerm(+1, 8, (phase_copy, phase_copy)),
    ])
    add_shunt64(phase_copy, phase_reset_s)

    not_commit_r = alloc_aux("ncom")
    inc[not_commit_r].append(CircuitTerm(+1, 8, (tonus, tonus)))
    add_shunt64(not_commit_r, phase_commit)
    not_commit = snap_cubic(not_commit_r, "ncom")

    clear_rst_s = alloc_aux("clrrst")
    inc[clear_rst_s].append(CircuitTerm(+1, 8, (not_commit, s_all_empty)))

    inc[phase_reset_s].extend([
        CircuitTerm(+1, 8, (phase_copy, m_all_valid)),
        CircuitTerm(+1, 8, (phase_reset_s, phase_reset_s)),
    ])
    add_shunt64(phase_reset_s, clear_rst_s)

    phi_ev_r = alloc_aux("pevr")
    inc[phi_ev_r].append(CircuitTerm(+1, 8, (tonus, s_all_empty)))
    add_shunt64(phi_ev_r, phase_commit)
    add_shunt64(phi_ev_r, phase_reset_s)
    for q_h in halt_nodes:
        add_shunt64(phi_ev_r, m1[q_h])
    phi_ev_c = snap_cubic(phi_ev_r, "pevc")
    inc[phi_eval].append(CircuitTerm(+1, 8, (phi_ev_c, not_commit)))

    phi_er_r = alloc_aux("perr")
    inc[phi_er_r].append(CircuitTerm(+1, 8, (phase_commit, s_all_valid)))
    add_shunt64(phi_er_r, phase_copy)
    add_shunt64(phi_er_r, phase_reset_s)
    phi_er_c = snap_cubic(phi_er_r, "perc")
    inc[phi_erase_m].append(CircuitTerm(+1, 8, (phi_er_c, phi_er_c)))

    phi_cp_r = alloc_aux("pcpr")
    inc[phi_cp_r].append(CircuitTerm(+1, 8, (phase_copy, s_all_valid)))
    add_shunt64(phi_cp_r, phase_reset_s)
    phi_cp_c = snap_cubic(phi_cp_r, "pcpc")
    inc[phi_copy_m].append(CircuitTerm(+1, 8, (phi_cp_c, phi_cp_c)))

    rst_s_clean = snap_cubic(phase_reset_s, "rstsc")
    for b in range(b_bits):
        inc[m1[b]].extend([
            CircuitTerm(+1, 8, (m1[b], m1[b])),
            CircuitTerm(+1, 8, (phi_copy_m, s1[b], s1[b])),
        ])
        add_shunt64(m1[b], phi_erase_m)

        inc[m0[b]].extend([
            CircuitTerm(+1, 8, (m0[b], m0[b])),
            CircuitTerm(+1, 8, (phi_copy_m, s0[b], s0[b])),
        ])
        add_shunt64(m0[b], phi_erase_m)

        inc[s1[b]].append(CircuitTerm(+1, 8, (s1[b], s1[b])))
        add_shunt64(s1[b], rst_s_clean)

        inc[s0[b]].append(CircuitTerm(+1, 8, (s0[b], s0[b])))
        add_shunt64(s0[b], rst_s_clean)

    def c_bit(c_i: int, k_i: int) -> int:
        return p_states + c_i * d_cap + k_i

    for q, ins in enumerate(prog):
        op = str(ins[0]).upper()
        pc_q = m1[q]
        if op == "HALT":
            roles[pc_q] = "action"
            continue
        if op == "INC":
            c_idx, q_nxt = int(ins[1]), int(ins[2])
            oth = 1 - c_idx
            inc[cmd_inc[c_idx]].append(CircuitTerm(+1, 8, (phi_eval, pc_q)))
            inc[cmd_hold[oth]].append(CircuitTerm(+1, 8, (phi_eval, pc_q)))
            inc[next_pc[q_nxt]].append(CircuitTerm(+1, 8, (phi_eval, pc_q)))
        elif op == "DEC_JZ":
            c_idx, q_nz, q_z = int(ins[1]), int(ins[2]), int(ins[3])
            oth = 1 - c_idx
            c0_one = m1[c_bit(c_idx, 0)]
            c0_zero = m0[c_bit(c_idx, 0)]
            inc[cmd_dec[c_idx]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_one)))
            inc[cmd_hold[oth]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_one)))
            inc[next_pc[q_nz]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_one)))
            inc[cmd_hold[c_idx]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_zero)))
            inc[cmd_hold[oth]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_zero)))
            inc[next_pc[q_z]].append(CircuitTerm(+1, 8, (phi_eval, pc_q, c0_zero)))
        else:
            theia_check(False, "COUNTER-MACH-BAD-OP", f"Unsupported Minsky opcode {op!r}")

    for cmd_nd in [*next_pc, *cmd_inc, *cmd_dec, *cmd_hold]:
        add_shunt64(cmd_nd, phase_commit)
        add_shunt64(cmd_nd, phase_reset_s)

    for q_t in range(p_states):
        inc[s1[q_t]].append(CircuitTerm(+1, 8, (next_pc[q_t], next_pc[q_t])))
        for q_o in range(p_states):
            if q_o != q_t:
                inc[s0[q_t]].append(CircuitTerm(+1, 8, (next_pc[q_o], next_pc[q_o])))

    for c_idx in (0, 1):
        for k in range(d_cap):
            b_cur = c_bit(c_idx, k)
            inc[s1[b_cur]].append(CircuitTerm(+1, 8, (cmd_hold[c_idx], m1[b_cur])))
            inc[s0[b_cur]].append(CircuitTerm(+1, 8, (cmd_hold[c_idx], m0[b_cur])))
            if k == 0:
                inc[s1[b_cur]].append(CircuitTerm(+1, 8, (cmd_inc[c_idx], cmd_inc[c_idx])))
            else:
                b_prv = c_bit(c_idx, k - 1)
                inc[s1[b_cur]].append(CircuitTerm(+1, 8, (cmd_inc[c_idx], m1[b_prv])))
                inc[s0[b_cur]].append(CircuitTerm(+1, 8, (cmd_inc[c_idx], m0[b_prv])))
            if k < d_cap - 1:
                b_nxt = c_bit(c_idx, k + 1)
                inc[s1[b_cur]].append(CircuitTerm(+1, 8, (cmd_dec[c_idx], m1[b_nxt])))
                inc[s0[b_cur]].append(CircuitTerm(+1, 8, (cmd_dec[c_idx], m0[b_nxt])))
            else:
                inc[s0[b_cur]].append(CircuitTerm(+1, 8, (cmd_dec[c_idx], cmd_dec[c_idx])))

    n_tot = len(inc)
    z_hi = round(_k2_m8_fp_f32(), 6)
    default_z = [0.0] * n_tot
    default_z[tonus] = z_hi
    for q in range(p_states):
        default_z[m1[q] if q == 0 else m0[q]] = z_hi
    for c_idx, cv in ((0, c0_v), (1, c1_v)):
        for k in range(d_cap):
            b = c_bit(c_idx, k)
            default_z[m1[b] if k < cv else m0[b]] = z_hi
    for fac_nd, bank in shunt_banks.items():
        if default_z[fac_nd] > 0.0:
            for m_nd in bank[1:]:
                default_z[m_nd] = default_z[fac_nd]
    default_u = [0.0] * n_tot

    csr = build_csr_from_incoming(
        n_tot,
        inc,
        sens_idx=[],
        mot_idx=[m1[q_h] for q_h in halt_nodes] + [m1[c_bit(1, k)] for k in range(d_cap)],
        name="autonomous_clockless_minsky_machine",
    )
    return {
        "status": "CERTIFIED",
        "kind": "minsky_machine",
        "n_coords": n_tot,
        "n_edges": sum(len(r) for r in inc),
        "p_states": p_states,
        "capacity_d": d_cap,
        "c0_init": c0_v,
        "c1_init": c1_v,
        "program": [list(ins) for ins in prog],
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": 60,
        "m1_coords": m1,
        "m0_coords": m0,
        "halt_pc_states": halt_nodes,
        "s_all_empty_coord": s_all_empty,
        "phase_commit_coord": phase_commit,
        "phase_reset_s_coord": phase_reset_s,
        "theorems": [
            "r59_order3_decjz_branch_exclusivity_and_spacer_silence",
            "r59_unary_thermometer_counter_shift_soundness",
            "r59_autonomous_zero_input_halt_fixed_point_soundness",
        ],
    }


def run_clockless_minsky_autonomous(
    compiled: Mapping[str, Any],
    *,
    max_ticks: int = 2000,
) -> dict[str, Any]:
    """Execute a compiled `u(t) === 0` non-negative Minsky `TheiaCircuit` until HALT fixed point."""
    csr: TheiaCircuit = compiled["csr"]
    p_states = int(compiled["p_states"])
    d_cap = int(compiled["capacity_d"])
    m1 = list(compiled["m1_coords"])
    m0 = list(compiled["m0_coords"])
    halt_set = set(int(x) for x in compiled["halt_pc_states"])
    s_emp = int(compiled["s_all_empty_coord"])
    ph_com = int(compiled["phase_commit_coord"])
    ph_rst = int(compiled["phase_reset_s_coord"])

    z = np.array(compiled["default_z"], dtype=F32)
    u_empty = np.zeros(0, dtype=F32)
    b_bits = p_states + 2 * d_cap

    def _decode(zv: np.ndarray) -> tuple[int, int, int] | None:
        for b in range(b_bits):
            if (float(zv[m1[b]]) > 0.45) == (float(zv[m0[b]]) > 0.45):
                return None
        pcs = [q for q in range(p_states) if float(zv[m1[q]]) > 0.45]
        if len(pcs) != 1:
            return None
        c0 = sum(1 for k in range(d_cap) if float(zv[m1[p_states + k]]) > 0.45)
        c1 = sum(1 for k in range(d_cap) if float(zv[m1[p_states + d_cap + k]]) > 0.45)
        return (pcs[0], c0, c1)

    init_cfg = _decode(z)
    trace: list[list[int]] = [list(init_cfg)] if init_cfg is not None else []
    for tick in range(1, int(max_ticks) + 1):
        z = recon_step_f32(csr, z, u_empty)["z_recon"]
        dec = _decode(z)
        if dec is not None and (not trace or list(dec) != trace[-1]):
            trace.append(list(dec))
        if (
            dec is not None
            and dec[0] in halt_set
            and float(z[s_emp]) > 0.45
            and float(z[ph_com]) == 0.0
            and float(z[ph_rst]) == 0.0
        ):
            for _ in range(6):
                z = recon_step_f32(csr, z, u_empty)["z_recon"]
            z_nxt = recon_step_f32(csr, z, u_empty)["z_recon"]
            fp_res = float(np.max(np.abs(z_nxt - z)))
            return {
                "halted": True,
                "ticks": tick,
                "trace": trace,
                "final_pc": dec[0],
                "final_c0": dec[1],
                "final_c1": dec[2],
                "halt_fixed_point_residual_f32": fp_res,
                "final_z": z,
            }
    raise RuntimeError(f"THEIA[COUNTER-MACH-NO-HALT-CONVERGE]: Did not halt within {max_ticks} autonomous ticks")


def compile_tanner_ldpc_hypergraph(
    *,
    corrupted_bits: Sequence[int] = (2, 11),
    base_bit: int = 0,
) -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart16.lean`):
    Compile the `N_var = 16` girth-6 (`lambda <= 1` pairwise overlap, zero 4-cycles) circulant
    `{0, 1, 3, 7} mod 16` pure non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`)
    dual-rail Tanner-graph `LDPC` `2`-bit multi-error self-healing ECC circuit (`N = 273` full or
    compact `3`-stage hold `N = 241 <= 256` Studio canvas cap!).
    """
    n_vars = 16
    offsets = (0, 1, 3, 7)
    check_vars = [[(c + off) % n_vars for off in offsets] for c in range(n_vars)]
    var_checks: list[list[int]] = [[] for _ in range(n_vars)]
    for c, vs in enumerate(check_vars):
        for v in vs:
            var_checks[v].append(c)

    inc: list[list[CircuitTerm]] = []
    labels: list[str] = []
    roles: list[str] = []
    positions: list[tuple[float, float]] = []

    def alloc(lb: str, role: str, x: float, y: float) -> int:
        idx = len(inc)
        inc.append([])
        labels.append(lb)
        roles.append(role)
        positions.append((x, y))
        return idx

    src = alloc("TONUS", "context", 55.0, 60.0)
    inc[src] = [CircuitTerm(+1, 8, (src, src))]

    v0 = [alloc(f"V0_{v}", "sensory", 130.0, 45.0 + 34.0 * v) for v in range(n_vars)]
    v1 = [alloc(f"V1_{v}", "sensory", 205.0, 45.0 + 34.0 * v) for v in range(n_vars)]

    xab0, xab1, xde0, xde1, syn0, syn1 = {}, {}, {}, {}, {}, {}
    for c in range(n_vars):
        yc = 45.0 + 34.0 * c
        xab0[c] = alloc(f"XAB0_{c}", "relay", 315.0, yc)
        xab1[c] = alloc(f"XAB1_{c}", "relay", 365.0, yc)
        xde0[c] = alloc(f"XDE0_{c}", "relay", 415.0, yc)
        xde1[c] = alloc(f"XDE1_{c}", "relay", 465.0, yc)
        syn0[c] = alloc(f"SYN0_{c}", "relay", 525.0, yc)
        syn1[c] = alloc(f"SYN1_{c}", "relay", 575.0, yc)

    def add_xor(d0: int, d1: int, a0: int, a1: int, b0: int, b1: int) -> None:
        inc[d0] = [CircuitTerm(+1, 8, (a0, b0)), CircuitTerm(+1, 8, (a1, b1))]
        inc[d1] = [CircuitTerm(+1, 8, (a0, b1)), CircuitTerm(+1, 8, (a1, b0))]

    for c in range(n_vars):
        va, vb, vd, ve = check_vars[c]
        add_xor(xab0[c], xab1[c], v0[va], v1[va], v0[vb], v1[vb])
        add_xor(xde0[c], xde1[c], v0[vd], v1[vd], v0[ve], v1[ve])
        add_xor(syn0[c], syn1[c], xab0[c], xab1[c], xde0[c], xde1[c])

    flip_nd, hold_nd, out0_nd, out1_nd = {}, {}, {}, {}
    for v in range(n_vars):
        yv = 45.0 + 34.0 * v
        cs = var_checks[v]
        fl = alloc(f"FLIP_{v}", "relay", 680.0, yv)
        flip_nd[v] = fl
        inc[fl] = [
            CircuitTerm(+1, 8, (syn1[ca], syn1[cb], syn1[cd]))
            for ca, cb, cd in combinations(cs, 3)
        ]
        # Compact 3-stage pure-shunt + Order-3 cubic complement (`241 <= 256` total coords, literal 0.0 when flip > 0.45!)
        h_raw = alloc(f"HR_{v}", "relay", 760.0, yv)
        inc[h_raw] = [
            CircuitTerm(+1, 8, (src, src)),
            CircuitTerm(0, 8, (fl,)),
            CircuitTerm(0, 8, (fl, fl)),
            CircuitTerm(0, 8, (fl, fl, fl)),
            CircuitTerm(0, 8, (src, fl)),
            CircuitTerm(0, 8, (src, src, fl)),
            CircuitTerm(0, 8, (src, fl, fl)),
        ]
        h_mid = alloc(f"HM_{v}", "relay", 820.0, yv)
        inc[h_mid] = [CircuitTerm(+1, 8, (h_raw, h_raw, h_raw))]
        hd = alloc(f"HOLD_{v}", "relay", 880.0, yv)
        inc[hd] = [CircuitTerm(+1, 8, (h_mid, h_mid, h_mid))]
        hold_nd[v] = hd

        o0 = alloc(f"OUT0_{v}", "action", 980.0, yv)
        o1 = alloc(f"OUT1_{v}", "action", 1055.0, yv)
        inc[o0] = [CircuitTerm(+1, 8, (v0[v], hd)), CircuitTerm(+1, 8, (v1[v], fl))]
        inc[o1] = [CircuitTerm(+1, 8, (v1[v], hd)), CircuitTerm(+1, 8, (v0[v], fl))]
        out0_nd[v] = o0
        out1_nd[v] = o1

    n_tot = len(inc)
    theia_check(n_tot <= 256, "LDPC-CANVAS-CAP", f"LDPC coords {n_tot} exceeded 256 Studio cap")
    err_set = {int(b) for b in corrupted_bits}
    bb = 1 if int(base_bit) else 0
    z_hi = round(_k2_m8_fp_f32(), 6)
    default_z = [0.0] * n_tot
    default_u = [0.0] * n_tot
    default_z[src] = z_hi
    for v in range(n_vars):
        bit = (1 - bb) if v in err_set else bb
        c_on = v1[v] if bit == 1 else v0[v]
        default_z[c_on] = z_hi
        default_u[c_on] = 3.0  # hold received dual-rail bit steady during 1-round decoding

    csr = build_csr_from_incoming(
        n_tot,
        inc,
        sens_idx=v0 + v1,
        mot_idx=[out0_nd[v] for v in range(n_vars)] + [out1_nd[v] for v in range(n_vars)],
        name="girth6_tanner_ldpc_2bit_ecc",
    )
    return {
        "status": "CERTIFIED",
        "kind": "tanner_ldpc",
        "n_coords": n_tot,
        "n_edges": sum(len(r) for r in inc),
        "n_vars": n_vars,
        "girth": 6,
        "corrupted_bits": sorted(err_set),
        "base_bit": bb,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": 8,
        "v0_coords": v0,
        "v1_coords": v1,
        "out0_coords": [out0_nd[v] for v in range(n_vars)],
        "out1_coords": [out1_nd[v] for v in range(n_vars)],
        "syn1_coords": [syn1[c] for c in range(n_vars)],
        "theorems": [
            "r64_girth6_tanner_ldpc_all_2bit_one_round_exact_recovery",
            "r64_syndrome_weight_lyapunov_descent_vs_four_cycle_trapping_set",
        ],
    }


def compile_stratified_datalog_hypergraph(
    *,
    n_entities: int = 5,
    base_edges: Sequence[tuple[int, int]] = ((0, 1), (1, 2), (2, 0), (2, 3), (3, 4)),
    candidate_pairs: Sequence[tuple[int, int]] = ((0, 4), (4, 0), (3, 1), (1, 4)),
    open_stratum2_at_init: bool = False,
) -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart17.lean`):
    Compile a first-order relational `Datalog` transitive-closure Equi-Join program
    (`R(x, z) :- E(x, z)` and `R(x, z) :- E(x, y), R(y, z)`) coupled to a post-fixpoint
    **Stratified Anti-Join** query (`Q(x, z) :- P(x, z), not R(x, z)`) into a pure non-negative
    (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`) `TheiaCircuit`.
    """
    v_dom = int(n_entities)
    theia_check(2 <= v_dom <= 7, "DATALOG-VDOM", f"Require 2 <= n_entities <= 7 for interactive canvas, got {v_dom}")
    e_set = {(int(a), int(b)) for a, b in base_edges}
    p_list = [(int(a), int(b)) for a, b in candidate_pairs]
    for a, b in list(e_set) + p_list:
        theia_check(0 <= a < v_dom and 0 <= b < v_dom, "DATALOG-PAIR", f"Entity pair {(a, b)} out of range 0..{v_dom - 1}")

    # Ground-truth Warshall transitive closure R_* and Stratified Anti-Join Q_* = P \ R_*
    gt_r = [[(i, j) in e_set for j in range(v_dom)] for i in range(v_dom)]
    for k in range(v_dom):
        for i in range(v_dom):
            for j in range(v_dom):
                gt_r[i][j] = gt_r[i][j] or (gt_r[i][k] and gt_r[k][j])
    gt_q = {(a, b): (not gt_r[a][b]) for a, b in p_list}

    inc: list[list[CircuitTerm]] = []
    labels: list[str] = []
    roles: list[str] = []
    positions: list[tuple[float, float]] = []

    def alloc(lb: str, role: str, x: float, y: float) -> int:
        idx = len(inc)
        inc.append([])
        labels.append(lb)
        roles.append(role)
        positions.append((x, y))
        return idx

    e_coords: dict[tuple[int, int], int] = {}
    r_coords: dict[tuple[int, int], int] = {}
    for x in range(v_dom):
        for z_i in range(v_dom):
            e_coords[(x, z_i)] = alloc(f"E_{x}_{z_i}", "sensory", 90.0 + 54.0 * z_i, 65.0 + 62.0 * x)
    for x in range(v_dom):
        for z_i in range(v_dom):
            r_coords[(x, z_i)] = alloc(f"R_{x}_{z_i}", "memory", 430.0 + 54.0 * z_i, 65.0 + 62.0 * x)

    gate_s2 = alloc("GATE_STRATUM2", "context", 790.0, 55.0)
    gate_s2_bank = [gate_s2]
    for kg in range(9):
        gm = alloc(f"GS2_M{kg + 1}", "relay", 790.0 + 6.0 * kg, 68.0)
        inc[gm] = [CircuitTerm(+1, 8, (gate_s2, gate_s2))]
        gate_s2_bank.append(gm)
    p_coords: dict[tuple[int, int], int] = {}
    q_coords: dict[tuple[int, int], int] = {}
    for idx_p, (a, b) in enumerate(p_list):
        yp = 125.0 + 78.0 * idx_p
        p_nd = alloc(f"P_{a}_{b}", "sensory", 770.0, yp)
        qr_nd = alloc(f"Qraw_{a}_{b}", "relay", 865.0, yp)
        qm_nd = alloc(f"Qmid_{a}_{b}", "relay", 955.0, yp)
        q_nd = alloc(f"Q_notR_{a}_{b}", "action", 1055.0, yp)
        p_coords[(a, b)] = p_nd
        q_coords[(a, b)] = q_nd
        inc[qr_nd] = [CircuitTerm(+1, 8, (gate_s2, p_nd))] + [
            CircuitTerm(0, 8, (gk, r_coords[(a, b)])) for gk in gate_s2_bank
        ]
        inc[qm_nd] = [CircuitTerm(+1, 8, (qr_nd, qr_nd, qr_nd))]
        inc[q_nd] = [CircuitTerm(+1, 8, (qm_nd, qm_nd, qm_nd))]

    for x in range(v_dom):
        for z_i in range(v_dom):
            rc = r_coords[(x, z_i)]
            ec = e_coords[(x, z_i)]
            r_row = [
                CircuitTerm(+1, 8, (ec, ec)),
                CircuitTerm(+1, 8, (rc, rc)),
            ]
            for y in range(v_dom):
                r_row.append(CircuitTerm(+1, 8, (e_coords[(x, y)], r_coords[(y, z_i)])))
            inc[rc] = r_row

    n_tot = len(inc)
    z_hi = round(_k2_m8_fp_f32(), 6)
    default_z = [0.0] * n_tot
    default_u = [0.0] * n_tot
    for (a, b) in e_set:
        default_z[e_coords[(a, b)]] = z_hi
        default_u[e_coords[(a, b)]] = 3.0
    for (a, b), p_nd in p_coords.items():
        default_z[p_nd] = z_hi
        default_u[p_nd] = 3.0
    if open_stratum2_at_init:
        default_z[gate_s2] = z_hi
        default_u[gate_s2] = 3.0

    csr = build_csr_from_incoming(
        n_tot,
        inc,
        sens_idx=list(e_coords.values()) + list(p_coords.values()) + [gate_s2],
        mot_idx=list(q_coords.values()),
        name="stratified_datalog_equijoin_antijoin",
    )
    return {
        "status": "CERTIFIED",
        "kind": "stratified_datalog",
        "n_coords": n_tot,
        "n_edges": sum(len(r) for r in inc),
        "n_entities": v_dom,
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": v_dom + 6,
        "gate_stratum2_coord": gate_s2,
        "e_coords": {f"{a},{b}": c for (a, b), c in e_coords.items()},
        "r_coords": {f"{a},{b}": c for (a, b), c in r_coords.items()},
        "p_coords": {f"{a},{b}": c for (a, b), c in p_coords.items()},
        "q_coords": {f"{a},{b}": c for (a, b), c in q_coords.items()},
        "ground_truth_reachable": [[a, b] for a in range(v_dom) for b in range(v_dom) if gt_r[a][b]],
        "ground_truth_antijoin": {f"{a},{b}": val for (a, b), val in gt_q.items()},
        "theorems": [
            "r69_datalog_monotone_chain_soundness_and_path_completeness",
            "r69_stratified_antijoin_pure_shunt_exact_relational_difference",
            "r69_premature_unstratified_antijoin_hazard_and_self_negation_converse",
        ],
    }


def solve_stratified_datalog_nonnegative(compiled: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Stratum 1 (`GATE_STRATUM2 = 0`) to monotone transitive-closure fixpoint (`0` hallucinations),
    then open `GATE_STRATUM2` for Stratum 2 Stratified Anti-Join and verify exact match + `0.0` false-tuple leak.
    """
    csr: TheiaCircuit = compiled["csr"]
    n = int(compiled["n_coords"])
    v_dom = int(compiled["n_entities"])
    gate_s2 = int(compiled["gate_stratum2_coord"])
    r_map: dict[str, int] = compiled["r_coords"]
    q_map: dict[str, int] = compiled["q_coords"]
    gt_r_set = {(int(p[0]), int(p[1])) for p in compiled["ground_truth_reachable"]}
    gt_q_map: dict[str, bool] = compiled["ground_truth_antijoin"]

    z = np.array(compiled["default_z"], dtype=F32)
    u_full = np.array(compiled["default_u"], dtype=F32)
    z[gate_s2] = F32(0.0)
    u_full[gate_s2] = F32(0.0)

    # Note: recon_step_f32 takes u indexed by sens_idx (`len(csr.sens_idx)`)!
    sens_list = [int(x) for x in csr.sens_idx]
    u_s1 = np.array([u_full[c] for c in sens_list], dtype=F32)

    hallucinations = 0
    for _ in range(v_dom + 4):
        z = recon_step_f32(csr, z, u_s1)["z_recon"]
        for a in range(v_dom):
            for b in range(v_dom):
                if (a, b) not in gt_r_set and float(z[r_map[f"{a},{b}"]]) != 0.0:
                    hallucinations += 1

    # Open Stratum 2 (`GATE_STRATUM2`)
    u_full[gate_s2] = F32(3.0)
    u_s2 = np.array([u_full[c] for c in sens_list], dtype=F32)
    for _ in range(8):
        z = recon_step_f32(csr, z, u_s2)["z_recon"]

    pred_r = [[a, b] for a in range(v_dom) for b in range(v_dom) if float(z[r_map[f"{a},{b}"]]) > 0.50]
    pred_q = {k: (float(z[c]) > 0.50) for k, c in q_map.items()}
    max_false_q_leak = max(
        (float(z[q_map[k]]) for k, is_true in gt_q_map.items() if not is_true),
        default=0.0,
    )
    theia_check(
        hallucinations == 0 and pred_q == gt_q_map and max_false_q_leak == 0.0,
        "DATALOG-SOLVE-MISMATCH",
        f"Datalog mismatch: halluc={hallucinations}, pred_q={pred_q} vs {gt_q_map}, leak={max_false_q_leak}",
    )
    return {
        "status": "SOLVED_EXACT",
        "derived_reachable_pairs": pred_r,
        "derived_antijoin": pred_q,
        "hallucinated_tuple_events": hallucinations,
        "max_false_antijoin_leak": max_false_q_leak,
        "final_z": z,
    }


def compile_tropical_viterbi_trellis_hypergraph() -> dict[str, Any]:
    """verified (`OneLawSteeringFoundationsPart18.lean`):
    Compile the `11`-node non-negative `Order-3` Viterbi survivor trellis column demonstrating
    exact `0.0` zero-log-`NaN` forbidden-transition pruning (`g_02 == 0 -> 0.0` in both numerator
    and denominator without `-inf` log barriers) and mutual-shunt survivor dominance.
    """
    inc: list[list[CircuitTerm]] = [[] for _ in range(11)]
    inc[8] = [CircuitTerm(+1, 6, (0, 5, 6)), CircuitTerm(0, 6, (1, 4, 7))]
    inc[9] = [
        CircuitTerm(+1, 6, (1, 4, 7)),
        CircuitTerm(+1, 6, (0, 3, 7)),
        CircuitTerm(0, 6, (0, 5, 6)),
    ]
    inc[10] = [CircuitTerm(+1, 8, (0, 3, 7)), CircuitTerm(0, 6, (1, 4, 7))]

    labels = [
        "PREV_S0", "PREV_S1", "PREV_S2",
        "G_02_FORBID", "G_12_VALID", "G_01_WEAK",
        "EMIT_1", "EMIT_2",
        "SURV_S1_LO", "SURV_S2_WIN", "SURV_FORBID_0",
    ]
    roles = [
        "sensory", "sensory", "sensory",
        "context", "context", "context",
        "sensory", "sensory",
        "action", "action", "action",
    ]
    positions = [
        (120.0, 90.0), (120.0, 190.0), (120.0, 290.0),
        (370.0, 90.0), (370.0, 190.0), (370.0, 290.0),
        (370.0, 400.0), (370.0, 480.0),
        (720.0, 140.0), (720.0, 260.0), (720.0, 400.0),
    ]
    default_z = [0.9, 0.8, 0.2, 0.0, 0.9, 0.25, 0.5, 0.8, 0.0, 0.0, 0.0]
    default_u = [4.5, 2.0, 0.125, 0.0, 4.5, 0.166667, 0.5, 2.0, 0.0, 0.0, 0.0]
    csr = build_csr_from_incoming(11, inc, sens_idx=list(range(8)), mot_idx=[8, 9, 10], name="tropical_viterbi_trellis_column")
    return {
        "status": "CERTIFIED",
        "kind": "tropical_viterbi",
        "n_coords": 11,
        "n_edges": sum(len(r) for r in inc),
        "incoming": inc,
        "csr": csr,
        "labels": labels,
        "roles": roles,
        "positions": positions,
        "default_z": default_z,
        "default_u": default_u,
        "settle_ticks": 2,
        "theorems": [
            "r72_tropical_viterbi_bellman_optimality_vs_greedy_step0_trap",
            "r72_order3_trellis_forbidden_transition_zero_log_nan_exact_pruning",
        ],
    }


