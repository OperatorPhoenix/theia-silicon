"""theia_silicon.compiler -- Fail-Closed Typed Bounded Python-to-THEIA Compiler & 5-Pass Exact
Quotient / Simplification Middle-End (`theia_program_symbols_v1` / `theia_v1`).

Standalone THEIA Silicon Spoke module depending strictly on `theia.core` + Python stdlib + NumPy
(`-B -O`-safe; fails closed via `theia_check` / `TheiaRefusal`, zero bare `assert`s).

Implements:
  - Stage 1 (P0): Fail-closed typed bounded Python AST -> SSA IR (`TheiaProgramIR`) + symbol schema
  - Stage 2 (P1): Raw non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`) Mode-A spatial
    lowering (reusing `fsm_and_blocks.py` ROBDD Shannon-MUX + verified 2's-complement bit-slice motifs
    + autonomous non-negative frame clock) & Stage-4 circuit design-rule legalizer
  - Stage 3 (P2): 5-pass exact quotient/simplification middle-end reusing `theia.core` quotient,
    enclosure, and microscope primitives, emitting machine-checkable `leaking_witness` + pivotal-peg
    + Hodge-curl incompressibility certificates
  - Stage 4 (P3): Mode-B stored-program verified micro-ISA backend and `.npz` + `.theia_symbols.json`
    bundle export.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import pathlib
from typing import Any, Mapping, Sequence

import numpy as np

from theia_dynamics import core as _theia_core
from theia_dynamics.core.program_ir import (
    LoopKernelDescriptor,
    MAX_ARRAY_LEN,
    MAX_ENUM_STATES,
    MAX_INT_WIDTH,
    MAX_UINT_WIDTH,
    MAX_UNROLL_ITERS,
    MIN_ENUM_STATES,
    MIN_INT_WIDTH,
    REFUSAL_INVALID_SCHEMA,
    REFUSAL_TYPE_MISMATCH,
    REFUSAL_UNBOUNDED_CONTROL,
    REFUSAL_UNBOUNDED_TYPE,
    SSAStmt,
    TheiaProgramIR,
    VarDecl,
    VarType,
    bool_type,
    enum_type,
    eval_program_ir_step,
    fixed_array_type,
    int_type,
    uint_type,
)
from theia_dynamics.core.readout import recon_step_exact, recon_step_f32
from theia_dynamics.core.schema import (
    F32,
    TheiaCircuit,
    CircuitTerm,
    THEIA_SCHEMA_VERSION,
    TheiaRefusal,
    build_csr_from_incoming,
    csr_to_exact_incoming,
    theia_check,
)
from .fsm_and_blocks import ROBDD, compile_truth_table_to_robdd

THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION: str = "theia_program_symbols_v1"

_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "print",
        "input",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "list",
        "dict",
        "set",
        "tuple",
        "str",
        "bytes",
        "bytearray",
        "float",
        "complex",
        "object",
        "type",
    }
)


@dataclass(frozen=True)
class ProgramSymbolEntry:
    """Bidirectional source-variable <-> TheiaCircuit coordinate binding (`theia_program_symbols_v1`)."""

    source_var: str
    role: str  # "state" | "input" | "output"
    vtype: dict[str, Any]
    encoding: str  # "dual_rail" | "one_hot" | "single_rail_motor" | "eliminated"
    rail_coords: tuple[tuple[int, ...], ...]
    clock_phase: str
    eliminated: bool = False
    elimination_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "source_var": self.source_var,
            "role": self.role,
            "type": self.vtype,
            "encoding": self.encoding,
            "rail_coords": [list(pair) for pair in self.rail_coords],
            "clock_phase": self.clock_phase,
            "eliminated": bool(self.eliminated),
            "elimination_reason": self.elimination_reason,
        }


@dataclass(frozen=True)
class IncompressibilityCertificate:
    """Machine-checkable proof that a surviving state variable/class cannot be merged or stripped."""

    var_name: str
    kind: str  # "cegar_leaking_witness" | "pivotal_peg" | "hodge_curl"
    state_1: dict[str, Any]
    state_2: dict[str, Any]
    input_sequence: tuple[dict[str, Any], ...]
    divergence_horizon_k: int
    output_pin: str
    output_1: Any
    output_2: Any
    tipping_threshold_p_star: float | None = None
    hodge_harmonic_l2_floor: float | None = None
    tipping_threshold_estimation_kind: str | None = None

    def __post_init__(self) -> None:
        if self.tipping_threshold_p_star is not None and not self.tipping_threshold_estimation_kind:
            object.__setattr__(self, "tipping_threshold_estimation_kind", "bounded_grid_bisection_float_estimate")

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "var_name": self.var_name,
            "kind": self.kind,
            "state_1": self.state_1,
            "state_2": self.state_2,
            "input_sequence": list(self.input_sequence),
            "divergence_horizon_k": int(self.divergence_horizon_k),
            "output_pin": self.output_pin,
            "output_1": self.output_1,
            "output_2": self.output_2,
        }
        if self.tipping_threshold_p_star is not None:
            out["tipping_threshold_p_star"] = float(self.tipping_threshold_p_star)
            out["tipping_threshold_estimation_kind"] = str(
                self.tipping_threshold_estimation_kind or "bounded_grid_bisection_float_estimate"
            )
        if self.hodge_harmonic_l2_floor is not None:
            out["hodge_harmonic_l2_floor"] = float(self.hodge_harmonic_l2_floor)
        return out


@dataclass(frozen=True)
class ProgramReductionLedger:
    """Exact accounting of raw vs. reduced coordinates, edges, latches, legalization buffers,
    and quotient completeness status (`exact` vs. `bounded_incomplete`)."""

    raw_coords: int
    reduced_coords: int
    raw_edges: int
    reduced_edges: int
    raw_state_bits: int
    reduced_state_bits: int
    raw_latches: int
    reduced_latches: int
    eliminated_vars: tuple[dict[str, Any], ...]
    merged_clone_vars: tuple[dict[str, Any], ...]
    bisimulation_macro_classes: int
    bisimulation_raw_states: int
    inserted_fanin_hubs: int
    inserted_fanout_repeaters: int
    isolated_output_relays: int
    quotient_certificate_status: str = "exact"
    reachability_closed: bool = True
    refinement_stabilized: bool = True
    peel_complete: bool = True
    bisimulation_classes_exact: bool = True
    incompleteness_reasons: tuple[str, ...] = ()
    quotient_budgets: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        theia_check(
            self.quotient_certificate_status in ("exact", "bounded_incomplete"),
            REFUSAL_INVALID_SCHEMA,
            f"Invalid quotient_certificate_status {self.quotient_certificate_status!r}",
        )
        for fname, val in (
            ("reachability_closed", self.reachability_closed),
            ("refinement_stabilized", self.refinement_stabilized),
            ("peel_complete", self.peel_complete),
            ("bisimulation_classes_exact", self.bisimulation_classes_exact),
        ):
            theia_check(type(val) is bool, REFUSAL_INVALID_SCHEMA, f"Field '{fname}' must be bool, got {type(val).__name__}")
        theia_check(
            not isinstance(self.incompleteness_reasons, (str, bytes, Mapping)),
            REFUSAL_INVALID_SCHEMA,
            "Field 'incompleteness_reasons' must be a sequence of strings",
        )
        reasons_t = tuple(str(r).strip() for r in self.incompleteness_reasons if str(r).strip())
        object.__setattr__(self, "incompleteness_reasons", reasons_t)
        theia_check(isinstance(self.quotient_budgets, Mapping), REFUSAL_INVALID_SCHEMA, "Field 'quotient_budgets' must be a mapping")
        budgets_norm = {str(k): int(v) for k, v in self.quotient_budgets.items()}
        object.__setattr__(self, "quotient_budgets", budgets_norm)

        all_closed = bool(self.reachability_closed and self.refinement_stabilized and self.peel_complete)
        if self.quotient_certificate_status == "exact" or self.bisimulation_classes_exact:
            theia_check(
                all_closed
                and len(reasons_t) == 0
                and self.quotient_certificate_status == "exact"
                and self.bisimulation_classes_exact,
                "PROG-QUOTIENT-INCONSISTENT",
                (
                    f"Exact quotient certificate requires reachability_closed={self.reachability_closed}, "
                    f"refinement_stabilized={self.refinement_stabilized}, peel_complete={self.peel_complete}, "
                    f"bisimulation_classes_exact={self.bisimulation_classes_exact}, "
                    f"status={self.quotient_certificate_status!r}, reasons={reasons_t!r}"
                ),
            )
        else:
            theia_check(
                (not all_closed) or len(reasons_t) > 0,
                "PROG-QUOTIENT-INCONSISTENT",
                "bounded_incomplete quotient certificate must record at least one incomplete flag or reason",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "raw_coords": int(self.raw_coords),
            "reduced_coords": int(self.reduced_coords),
            "raw_edges": int(self.raw_edges),
            "reduced_edges": int(self.reduced_edges),
            "raw_state_bits": int(self.raw_state_bits),
            "reduced_state_bits": int(self.reduced_state_bits),
            "raw_latches": int(self.raw_latches),
            "reduced_latches": int(self.reduced_latches),
            "eliminated_vars": list(self.eliminated_vars),
            "merged_clone_vars": list(self.merged_clone_vars),
            "bisimulation_macro_classes": int(self.bisimulation_macro_classes),
            "bisimulation_raw_states": int(self.bisimulation_raw_states),
            "inserted_fanin_hubs": int(self.inserted_fanin_hubs),
            "inserted_fanout_repeaters": int(self.inserted_fanout_repeaters),
            "isolated_output_relays": int(self.isolated_output_relays),
            "quotient_certificate_status": str(self.quotient_certificate_status),
            "reachability_closed": bool(self.reachability_closed),
            "refinement_stabilized": bool(self.refinement_stabilized),
            "peel_complete": bool(self.peel_complete),
            "bisimulation_classes_exact": bool(self.bisimulation_classes_exact),
            "incompleteness_reasons": list(self.incompleteness_reasons),
            "quotient_budgets": {str(k): int(v) for k, v in sorted(self.quotient_budgets.items())},
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "ProgramReductionLedger":
        theia_check(isinstance(data, Mapping), REFUSAL_INVALID_SCHEMA, "reduction_ledger must be a JSON object")
        req_ints = (
            "raw_coords",
            "reduced_coords",
            "raw_edges",
            "reduced_edges",
            "raw_state_bits",
            "reduced_state_bits",
            "raw_latches",
            "reduced_latches",
            "bisimulation_macro_classes",
            "bisimulation_raw_states",
            "inserted_fanin_hubs",
            "inserted_fanout_repeaters",
            "isolated_output_relays",
        )
        for k in req_ints:
            theia_check(k in data and type(data[k]) is int, REFUSAL_INVALID_SCHEMA, f"reduction_ledger missing int '{k}'")
        for k in ("quotient_certificate_status", "reachability_closed", "refinement_stabilized", "peel_complete", "bisimulation_classes_exact", "incompleteness_reasons", "quotient_budgets"):
            theia_check(k in data, REFUSAL_INVALID_SCHEMA, f"reduction_ledger missing completeness field '{k}'")
        elim = data.get("eliminated_vars", ())
        merged = data.get("merged_clone_vars", ())
        theia_check(isinstance(elim, (list, tuple)), REFUSAL_INVALID_SCHEMA, "eliminated_vars must be a list")
        theia_check(isinstance(merged, (list, tuple)), REFUSAL_INVALID_SCHEMA, "merged_clone_vars must be a list")
        return cls(
            raw_coords=int(data["raw_coords"]),
            reduced_coords=int(data["reduced_coords"]),
            raw_edges=int(data["raw_edges"]),
            reduced_edges=int(data["reduced_edges"]),
            raw_state_bits=int(data["raw_state_bits"]),
            reduced_state_bits=int(data["reduced_state_bits"]),
            raw_latches=int(data["raw_latches"]),
            reduced_latches=int(data["reduced_latches"]),
            eliminated_vars=tuple(dict(x) for x in elim),
            merged_clone_vars=tuple(dict(x) for x in merged),
            bisimulation_macro_classes=int(data["bisimulation_macro_classes"]),
            bisimulation_raw_states=int(data["bisimulation_raw_states"]),
            inserted_fanin_hubs=int(data["inserted_fanin_hubs"]),
            inserted_fanout_repeaters=int(data["inserted_fanout_repeaters"]),
            isolated_output_relays=int(data["isolated_output_relays"]),
            quotient_certificate_status=str(data["quotient_certificate_status"]),
            reachability_closed=data["reachability_closed"],
            refinement_stabilized=data["refinement_stabilized"],
            peel_complete=data["peel_complete"],
            bisimulation_classes_exact=data["bisimulation_classes_exact"],
            incompleteness_reasons=tuple(data["incompleteness_reasons"]),
            quotient_budgets=dict(data["quotient_budgets"]),
        )


def compute_program_symbol_map_digest(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 integrity digest over a `TheiaProgramSymbolMap` JSON payload."""
    body = {k: v for k, v in payload.items() if k != "certificate_integrity_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _expected_outer_law_summary(led: ProgramReductionLedger) -> str:
    if led.quotient_certificate_status == "exact":
        quotient_desc = f"exact behavioral quotienting ({int(led.bisimulation_macro_classes)} macro classes)"
    else:
        reasons_txt = ", ".join(led.incompleteness_reasons) or "budget_exhausted"
        quotient_desc = (
            f"bounded_incomplete quotient (>={int(led.bisimulation_macro_classes)} macro classes; "
            f"reasons: {reasons_txt})"
        )
    return (
        f"Stripped {len(led.eliminated_vars)} dead/cloned register(s) "
        f"({int(led.raw_coords)}->{int(led.reduced_coords)} coords) via {quotient_desc}."
    )


def _expected_macro_classes_display(led: ProgramReductionLedger) -> str:
    if led.bisimulation_classes_exact:
        return f"{int(led.bisimulation_macro_classes)} (exact)"
    return f"bounded_incomplete (>={int(led.bisimulation_macro_classes)})"


def compute_outer_compile_decision_projection(outer: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the canonical decision-bearing outer fields from a Studio or CLI compile response."""
    theia_check(isinstance(outer, Mapping), REFUSAL_INVALID_SCHEMA, "Outer compile response must be a JSON object")
    if "bloat_summary" in outer:
        bs = outer.get("bloat_summary")
        bp = outer.get("bench_preset")
        theia_check(isinstance(bs, Mapping), REFUSAL_INVALID_SCHEMA, "Studio response missing bloat_summary object")
        theia_check(isinstance(bp, Mapping), REFUSAL_INVALID_SCHEMA, "Studio response missing bench_preset object")
        return {
            "outer_kind": "studio",
            "program_name": outer.get("program_name"),
            "lowering_mode": outer.get("lowering_mode"),
            "raw_coords": outer.get("raw_coords"),
            "reduced_coords": outer.get("reduced_coords"),
            "raw_edges": outer.get("raw_edges"),
            "reduced_edges": outer.get("reduced_edges"),
            "bloat_summary": {
                "declared_state_bits": bs.get("declared_state_bits"),
                "surviving_state_bits": bs.get("surviving_state_bits"),
                "eliminated_state_bits": bs.get("eliminated_state_bits"),
                "raw_coords": bs.get("raw_coords"),
                "reduced_coords": bs.get("reduced_coords"),
                "raw_edges": bs.get("raw_edges"),
                "reduced_edges": bs.get("reduced_edges"),
                "bisimulation_macro_classes": bs.get("bisimulation_macro_classes"),
                "bisimulation_macro_classes_display": bs.get("bisimulation_macro_classes_display"),
                "bisimulation_classes_exact": bs.get("bisimulation_classes_exact"),
                "quotient_certificate_status": bs.get("quotient_certificate_status"),
                "reachability_closed": bs.get("reachability_closed"),
                "refinement_stabilized": bs.get("refinement_stabilized"),
                "peel_complete": bs.get("peel_complete"),
                "incompleteness_reasons": list(bs.get("incompleteness_reasons", ())),
                "quotient_budgets": dict(bs.get("quotient_budgets", {})),
                "trajectory_replay_status": bs.get("trajectory_replay_status"),
                "certificate_integrity_sha256": bs.get("certificate_integrity_sha256"),
                "eliminated_vars": list(bs.get("eliminated_vars", ())),
                "surviving_vars": list(bs.get("surviving_vars", ())),
                "incompressibility_certificates": list(bs.get("incompressibility_certificates", ())),
                "preflight_drc_ok": bs.get("preflight_drc_ok"),
                "exact_parity_verified": bs.get("exact_parity_verified"),
            },
            "bench_preset_law_summary": bp.get("law_summary"),
        }
    return {
        "outer_kind": "cli",
        "program_name": outer.get("program_name"),
        "lowering_mode": outer.get("lowering_mode"),
        "declared_state_bits": outer.get("declared_state_bits"),
        "surviving_state_bits": outer.get("surviving_state_bits"),
        "raw_coords": outer.get("raw_coords"),
        "reduced_coords": outer.get("reduced_coords"),
        "raw_state_bits": outer.get("raw_state_bits"),
        "reduced_state_bits": outer.get("reduced_state_bits"),
        "bisimulation_macro_classes": outer.get("bisimulation_macro_classes"),
        "bisimulation_classes_exact": outer.get("bisimulation_classes_exact"),
        "quotient_certificate_status": outer.get("quotient_certificate_status"),
        "reachability_closed": outer.get("reachability_closed"),
        "refinement_stabilized": outer.get("refinement_stabilized"),
        "peel_complete": outer.get("peel_complete"),
        "incompleteness_reasons": list(outer.get("incompleteness_reasons", ())),
        "quotient_budgets": dict(outer.get("quotient_budgets", {})),
        "trajectory_replay_status": outer.get("trajectory_replay_status"),
        "certificate_integrity_sha256": outer.get("certificate_integrity_sha256"),
        "eliminated_vars": list(outer.get("eliminated_vars", ())),
        "surviving_vars": list(outer.get("surviving_vars", ())),
        "n_incompressibility_certificates": outer.get("n_incompressibility_certificates"),
        "incompressibility_certificates": list(outer.get("incompressibility_certificates", ())),
        "preflight_drc": dict(outer.get("preflight_drc", {})),
    }


def compute_outer_compile_decision_projection_sha256(outer: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 digest over every outer decision-bearing compile response field."""
    proj = compute_outer_compile_decision_projection(outer)
    raw = json.dumps(proj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _verify_outer_compile_response_consistency(
    outer: Mapping[str, Any],
    *,
    symbol_map: "TheiaProgramSymbolMap | Mapping[str, Any] | None" = None,
) -> dict[str, Any]:
    theia_check(outer.get("status") == "COMPILED", REFUSAL_INVALID_SCHEMA, f"Outer response status must be 'COMPILED', got {outer.get('status')!r}")
    raw_sm = symbol_map if symbol_map is not None else outer.get("symbol_map")
    theia_check(raw_sm is not None, "PROG-OUTER-MISSING-SYMBOL-MAP", "Outer compile response missing symbol_map for cross-check")
    sm_dict = raw_sm.to_json() if isinstance(raw_sm, TheiaProgramSymbolMap) else raw_sm
    verify_program_symbol_map_consistency(sm_dict)
    sm = TheiaProgramSymbolMap.from_json(sm_dict)
    led = sm.reduction_ledger
    eq = sm.equivalence_receipt
    expected_surviving = sorted({s.source_var for s in sm.symbols if s.role == "state" and not s.eliminated})
    expected_traj_status = eq.get("trajectory_replay_status")

    got_proj_sha = outer.get("decision_projection_sha256")
    exp_proj_sha = compute_outer_compile_decision_projection_sha256(outer)
    theia_check(
        isinstance(got_proj_sha, str) and len(got_proj_sha) == 64 and got_proj_sha == exp_proj_sha,
        "PROG-OUTER-PROJECTION-TAMPER",
        f"decision_projection_sha256 mismatch (got={got_proj_sha!r}, expected={exp_proj_sha!r})",
    )

    if "bloat_summary" in outer:
        bs = outer["bloat_summary"]
        bp = outer["bench_preset"]
        theia_check(isinstance(bs, Mapping) and isinstance(bp, Mapping), REFUSAL_INVALID_SCHEMA, "Invalid Studio response structure")
        expected_certs = [
            {
                "var_name": c.var_name,
                "kind": c.kind,
                "divergence_horizon_k": int(c.divergence_horizon_k),
                "output_pin": c.output_pin,
                "witness_steps": len(c.input_sequence),
            }
            for c in sm.incompressibility_certificates
        ]
        drc = sm.preflight_drc or {}
        exp_drc_ok = bool(drc.get("all_pass", drc.get("ok", True)))
        checks = (
            ("program_name", outer.get("program_name"), sm.program_name),
            ("lowering_mode", outer.get("lowering_mode"), sm.lowering_mode),
            ("raw_coords", outer.get("raw_coords"), int(led.raw_coords)),
            ("reduced_coords", outer.get("reduced_coords"), int(led.reduced_coords)),
            ("raw_edges", outer.get("raw_edges"), int(led.raw_edges)),
            ("reduced_edges", outer.get("reduced_edges"), int(led.reduced_edges)),
            ("bloat_summary.declared_state_bits", bs.get("declared_state_bits"), int(led.raw_state_bits)),
            ("bloat_summary.surviving_state_bits", bs.get("surviving_state_bits"), int(led.reduced_state_bits)),
            ("bloat_summary.raw_coords", bs.get("raw_coords"), int(led.raw_coords)),
            ("bloat_summary.reduced_coords", bs.get("reduced_coords"), int(led.reduced_coords)),
            ("bloat_summary.raw_edges", bs.get("raw_edges"), int(led.raw_edges)),
            ("bloat_summary.reduced_edges", bs.get("reduced_edges"), int(led.reduced_edges)),
            ("bloat_summary.bisimulation_macro_classes", bs.get("bisimulation_macro_classes"), int(led.bisimulation_macro_classes)),
            ("bloat_summary.bisimulation_macro_classes_display", bs.get("bisimulation_macro_classes_display"), _expected_macro_classes_display(led)),
            ("bloat_summary.bisimulation_classes_exact", bs.get("bisimulation_classes_exact"), bool(led.bisimulation_classes_exact)),
            ("bloat_summary.quotient_certificate_status", bs.get("quotient_certificate_status"), led.quotient_certificate_status),
            ("bloat_summary.reachability_closed", bs.get("reachability_closed"), bool(led.reachability_closed)),
            ("bloat_summary.refinement_stabilized", bs.get("refinement_stabilized"), bool(led.refinement_stabilized)),
            ("bloat_summary.peel_complete", bs.get("peel_complete"), bool(led.peel_complete)),
            ("bloat_summary.incompleteness_reasons", list(bs.get("incompleteness_reasons", ())), list(led.incompleteness_reasons)),
            ("bloat_summary.quotient_budgets", dict(bs.get("quotient_budgets", {})), dict(led.quotient_budgets)),
            ("bloat_summary.trajectory_replay_status", bs.get("trajectory_replay_status"), expected_traj_status),
            ("bloat_summary.certificate_integrity_sha256", bs.get("certificate_integrity_sha256"), sm.certificate_integrity_sha256),
            ("bloat_summary.eliminated_vars", list(bs.get("eliminated_vars", ())), list(led.eliminated_vars)),
            ("bloat_summary.surviving_vars", list(bs.get("surviving_vars", ())), expected_surviving),
            ("bloat_summary.incompressibility_certificates", list(bs.get("incompressibility_certificates", ())), expected_certs),
            ("bloat_summary.preflight_drc_ok", bs.get("preflight_drc_ok"), exp_drc_ok),
            ("bench_preset.law_summary", bp.get("law_summary"), _expected_outer_law_summary(led)),
        )
        for field_label, got_v, exp_v in checks:
            theia_check(
                type(got_v) is type(exp_v) and got_v == exp_v,
                "PROG-OUTER-DRIFT",
                f"Outer Studio field '{field_label}' drifted from verified symbol_map: got={got_v!r}, expected={exp_v!r}",
            )
        outer_kind = "studio"
    else:
        expected_certs = [
            {
                "var_name": c.var_name,
                "kind": c.kind,
                "divergence_horizon_k": int(c.divergence_horizon_k),
                "output_pin": c.output_pin,
            }
            for c in sm.incompressibility_certificates
        ]
        checks = (
            ("program_name", outer.get("program_name"), sm.program_name),
            ("lowering_mode", outer.get("lowering_mode"), sm.lowering_mode),
            ("declared_state_bits", outer.get("declared_state_bits"), int(led.raw_state_bits)),
            ("surviving_state_bits", outer.get("surviving_state_bits"), int(led.reduced_state_bits)),
            ("raw_coords", outer.get("raw_coords"), int(led.raw_coords)),
            ("reduced_coords", outer.get("reduced_coords"), int(led.reduced_coords)),
            ("raw_state_bits", outer.get("raw_state_bits"), int(led.raw_state_bits)),
            ("reduced_state_bits", outer.get("reduced_state_bits"), int(led.reduced_state_bits)),
            ("bisimulation_macro_classes", outer.get("bisimulation_macro_classes"), int(led.bisimulation_macro_classes)),
            ("bisimulation_classes_exact", outer.get("bisimulation_classes_exact"), bool(led.bisimulation_classes_exact)),
            ("quotient_certificate_status", outer.get("quotient_certificate_status"), led.quotient_certificate_status),
            ("reachability_closed", outer.get("reachability_closed"), bool(led.reachability_closed)),
            ("refinement_stabilized", outer.get("refinement_stabilized"), bool(led.refinement_stabilized)),
            ("peel_complete", outer.get("peel_complete"), bool(led.peel_complete)),
            ("incompleteness_reasons", list(outer.get("incompleteness_reasons", ())), list(led.incompleteness_reasons)),
            ("quotient_budgets", dict(outer.get("quotient_budgets", {})), dict(led.quotient_budgets)),
            ("trajectory_replay_status", outer.get("trajectory_replay_status"), expected_traj_status),
            ("certificate_integrity_sha256", outer.get("certificate_integrity_sha256"), sm.certificate_integrity_sha256),
            ("eliminated_vars", list(outer.get("eliminated_vars", ())), list(led.eliminated_vars)),
            ("surviving_vars", list(outer.get("surviving_vars", ())), expected_surviving),
            ("n_incompressibility_certificates", outer.get("n_incompressibility_certificates"), len(expected_certs)),
            ("incompressibility_certificates", list(outer.get("incompressibility_certificates", ())), expected_certs),
            ("preflight_drc", dict(outer.get("preflight_drc", {})), dict(sm.preflight_drc)),
        )
        for field_label, got_v, exp_v in checks:
            theia_check(
                type(got_v) is type(exp_v) and got_v == exp_v,
                "PROG-OUTER-DRIFT",
                f"Outer CLI field '{field_label}' drifted from verified symbol_map: got={got_v!r}, expected={exp_v!r}",
            )
        outer_kind = "cli"

    return {
        "ok": True,
        "outer_kind": outer_kind,
        "program_name": sm.program_name,
        "quotient_certificate_status": led.quotient_certificate_status,
        "bisimulation_classes_exact": led.bisimulation_classes_exact,
        "bisimulation_macro_classes": led.bisimulation_macro_classes,
        "trajectory_replay_status": expected_traj_status,
        "incompleteness_reasons": list(led.incompleteness_reasons),
        "certificate_integrity_sha256": sm.certificate_integrity_sha256,
        "decision_projection_sha256": exp_proj_sha,
    }


def verify_program_symbol_map_consistency(
    payload_or_obj: "TheiaProgramSymbolMap | Mapping[str, Any]",
    *,
    symbol_map: "TheiaProgramSymbolMap | Mapping[str, Any] | None" = None,
) -> dict[str, Any]:
    """Fail-closed consistency & tamper verifier for `.theia_symbols.json`, `TheiaProgramSymbolMap`,
    or an outer Studio (`api_silicon_compile_program`) / CLI compile response dict.

    Refuses with `TheiaRefusal` if:
      - `quotient_certificate_status == "exact"` or `bisimulation_classes_exact is True` while any
        of `reachability_closed`, `refinement_stabilized`, `peel_complete` is `False` or
        `incompleteness_reasons` is non-empty;
      - `equivalence_receipt` disagrees with `reduction_ledger` on completeness status, flags,
        macro class count, or reasons;
      - `certificate_integrity_sha256` is missing or fails exact canonical SHA-256 verification;
      - When given an outer Studio or CLI compile response, ANY decision-bearing outer field or
        `decision_projection_sha256` drifts from the verified `symbol_map`.
    """
    if isinstance(payload_or_obj, Mapping) and (
        "bloat_summary" in payload_or_obj
        or (payload_or_obj.get("status") == "COMPILED" and "declared_state_bits" in payload_or_obj)
    ):
        return _verify_outer_compile_response_consistency(payload_or_obj, symbol_map=symbol_map)

    payload = payload_or_obj.to_json() if isinstance(payload_or_obj, TheiaProgramSymbolMap) else payload_or_obj
    theia_check(isinstance(payload, Mapping), REFUSAL_INVALID_SCHEMA, "Symbol map payload must be a JSON object")
    theia_check(
        payload.get("schema") == THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION,
        REFUSAL_INVALID_SCHEMA,
        f"Unexpected symbol map schema {payload.get('schema')!r}",
    )
    ledger_raw = payload.get("reduction_ledger")
    ledger = ProgramReductionLedger.from_json(ledger_raw)

    eq_rec = payload.get("equivalence_receipt")
    theia_check(isinstance(eq_rec, Mapping), REFUSAL_INVALID_SCHEMA, "equivalence_receipt must be a JSON object")
    for key, expected in (
        ("quotient_certificate_status", ledger.quotient_certificate_status),
        ("reachability_closed", ledger.reachability_closed),
        ("refinement_stabilized", ledger.refinement_stabilized),
        ("peel_complete", ledger.peel_complete),
        ("bisimulation_classes_exact", ledger.bisimulation_classes_exact),
        ("bisimulation_macro_classes", ledger.bisimulation_macro_classes),
    ):
        if key in eq_rec:
            theia_check(
                type(eq_rec[key]) is type(expected) and eq_rec[key] == expected,
                "PROG-QUOTIENT-INCONSISTENT",
                f"equivalence_receipt['{key}']={eq_rec[key]!r} disagrees with reduction_ledger={expected!r}",
            )
    if "incompleteness_reasons" in eq_rec:
        theia_check(
            isinstance(eq_rec["incompleteness_reasons"], (list, tuple))
            and tuple(str(x) for x in eq_rec["incompleteness_reasons"]) == ledger.incompleteness_reasons,
            "PROG-QUOTIENT-INCONSISTENT",
            "equivalence_receipt['incompleteness_reasons'] disagrees with reduction_ledger",
        )
    if "quotient_budgets" in eq_rec:
        theia_check(
            isinstance(eq_rec["quotient_budgets"], Mapping)
            and {str(k): int(v) for k, v in eq_rec["quotient_budgets"].items()} == ledger.quotient_budgets,
            "PROG-QUOTIENT-INCONSISTENT",
            "equivalence_receipt['quotient_budgets'] disagrees with reduction_ledger",
        )
    if "trajectory_replay_status" in eq_rec:
        theia_check(
            eq_rec["trajectory_replay_status"] in ("exact_sampled_trajectories", "f32_sampled_trajectories_only"),
            "PROG-QUOTIENT-INCONSISTENT",
            f"Invalid trajectory_replay_status {eq_rec['trajectory_replay_status']!r}",
        )

    got_sha = payload.get("certificate_integrity_sha256")
    exp_sha = compute_program_symbol_map_digest(payload)
    theia_check(
        isinstance(got_sha, str) and len(got_sha) == 64 and got_sha == exp_sha,
        "PROG-CERT-INTEGRITY",
        f"certificate_integrity_sha256 mismatch (got={got_sha!r}, expected={exp_sha!r})",
    )
    return {
        "ok": True,
        "program_name": str(payload.get("program_name", "")),
        "quotient_certificate_status": ledger.quotient_certificate_status,
        "bisimulation_classes_exact": ledger.bisimulation_classes_exact,
        "bisimulation_macro_classes": ledger.bisimulation_macro_classes,
        "trajectory_replay_status": eq_rec.get("trajectory_replay_status"),
        "incompleteness_reasons": list(ledger.incompleteness_reasons),
        "certificate_integrity_sha256": exp_sha,
    }


@dataclass(frozen=True)
class TheiaProgramSymbolMap:
    """Complete durable `.theia_symbols.json` payload (`theia_program_symbols_v1`)."""

    schema: str
    csr_schema: str
    program_name: str
    source_sha256: str
    lowering_mode: str
    frame_period_substeps: int
    symbols: tuple[ProgramSymbolEntry, ...]
    reduction_ledger: ProgramReductionLedger
    incompressibility_certificates: tuple[IncompressibilityCertificate, ...]
    preflight_drc: dict[str, Any] = field(default_factory=dict)
    equivalence_receipt: dict[str, Any] = field(default_factory=dict)
    certificate_integrity_sha256: str = ""

    def __post_init__(self) -> None:
        base_payload = self._base_json_without_digest()
        exp_sha = compute_program_symbol_map_digest(base_payload)
        if not self.certificate_integrity_sha256:
            object.__setattr__(self, "certificate_integrity_sha256", exp_sha)
        verify_program_symbol_map_consistency(self.to_json())

    def _base_json_without_digest(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "csr_schema": self.csr_schema,
            "program_name": self.program_name,
            "source_sha256": self.source_sha256,
            "lowering_mode": self.lowering_mode,
            "frame_period_substeps": int(self.frame_period_substeps),
            "symbols": {s.source_var: s.to_json() for s in self.symbols},
            "reduction_ledger": self.reduction_ledger.to_json(),
            "incompressibility_certificates": [c.to_json() for c in self.incompressibility_certificates],
            "preflight_drc": self.preflight_drc,
            "equivalence_receipt": self.equivalence_receipt,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._base_json_without_digest()
        out["certificate_integrity_sha256"] = self.certificate_integrity_sha256
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "TheiaProgramSymbolMap":
        verify_program_symbol_map_consistency(data)
        syms_raw = data.get("symbols")
        theia_check(isinstance(syms_raw, Mapping), REFUSAL_INVALID_SCHEMA, "symbols must be a JSON object")
        sym_entries: list[ProgramSymbolEntry] = []
        for s_name, s_d in syms_raw.items():
            theia_check(isinstance(s_d, Mapping), REFUSAL_INVALID_SCHEMA, f"symbol '{s_name}' must be a JSON object")
            sym_entries.append(
                ProgramSymbolEntry(
                    source_var=str(s_d.get("source_var", s_name)),
                    role=str(s_d["role"]),
                    vtype=dict(s_d["type"] if "type" in s_d else s_d["vtype"]),
                    encoding=str(s_d["encoding"]),
                    rail_coords=tuple(tuple(int(c) for c in pair) for pair in s_d.get("rail_coords", ())),
                    clock_phase=str(s_d["clock_phase"]),
                    eliminated=bool(s_d["eliminated"]),
                    elimination_reason=s_d.get("elimination_reason"),
                )
            )
        certs_raw = data.get("incompressibility_certificates", ())
        theia_check(isinstance(certs_raw, (list, tuple)), REFUSAL_INVALID_SCHEMA, "incompressibility_certificates must be a list")
        certs: list[IncompressibilityCertificate] = []
        for c_d in certs_raw:
            theia_check(isinstance(c_d, Mapping), REFUSAL_INVALID_SCHEMA, "certificate entry must be a JSON object")
            certs.append(
                IncompressibilityCertificate(
                    var_name=str(c_d["var_name"]),
                    kind=str(c_d["kind"]),
                    state_1=dict(c_d["state_1"]),
                    state_2=dict(c_d["state_2"]),
                    input_sequence=tuple(dict(step) for step in c_d.get("input_sequence", ())),
                    divergence_horizon_k=int(c_d["divergence_horizon_k"]),
                    output_pin=str(c_d["output_pin"]),
                    output_1=c_d["output_1"],
                    output_2=c_d["output_2"],
                    tipping_threshold_p_star=c_d.get("tipping_threshold_p_star"),
                    hodge_harmonic_l2_floor=c_d.get("hodge_harmonic_l2_floor"),
                    tipping_threshold_estimation_kind=c_d.get("tipping_threshold_estimation_kind"),
                )
            )
        return cls(
            schema=str(data["schema"]),
            csr_schema=str(data["csr_schema"]),
            program_name=str(data["program_name"]),
            source_sha256=str(data["source_sha256"]),
            lowering_mode=str(data["lowering_mode"]),
            frame_period_substeps=int(data["frame_period_substeps"]),
            symbols=tuple(sym_entries),
            reduction_ledger=ProgramReductionLedger.from_json(data["reduction_ledger"]),
            incompressibility_certificates=tuple(certs),
            preflight_drc=dict(data.get("preflight_drc", {})),
            equivalence_receipt=dict(data.get("equivalence_receipt", {})),
            certificate_integrity_sha256=str(data["certificate_integrity_sha256"]),
        )


def load_compiled_program_symbol_map(path: str | pathlib.Path) -> TheiaProgramSymbolMap:
    """Reload and fail-closed validate a durable `.theia_symbols.json` file."""
    p = pathlib.Path(path)
    theia_check(p.is_file(), REFUSAL_INVALID_SCHEMA, f"Symbol map file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        theia_check(False, REFUSAL_INVALID_SCHEMA, f"Malformed symbol map JSON at {p}: {exc}")
        raise
    return TheiaProgramSymbolMap.from_json(raw)


@dataclass(frozen=True)
class CompiledProgramBundle:
    """In-memory and serializable result of compiling a bounded Python program to `TheiaCircuit`."""

    ir: TheiaProgramIR
    raw_csr: TheiaCircuit
    reduced_csr: TheiaCircuit
    symbol_map: TheiaProgramSymbolMap
    meta: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 3. Stage 1 (P0): Fail-Closed AST Parser, Typechecker & SSA Lowerer
# =============================================================================


def _parse_int_literal(node: ast.AST, ctx: str) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return 1 if node.value else 0
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_parse_int_literal(node.operand, ctx)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _parse_int_literal(node.operand, ctx)
    theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"{ctx} requires static integer literal, got {ast.dump(node)}")
    return 0


def _parse_type_annotation(ann: ast.AST | None, field_name: str) -> VarType:
    theia_check(ann is not None, REFUSAL_UNBOUNDED_TYPE, f"Field '{field_name}' is missing a bounded type annotation")
    if isinstance(ann, ast.Name):
        if ann.id == "Bool":
            return bool_type()
        if ann.id in ("bool", "int", "float", "str", "list", "dict", "set", "bytes", "object", "Any"):
            theia_check(
                ann.id == "bool",
                REFUSAL_UNBOUNDED_TYPE,
                f"Field '{field_name}' uses unbounded type '{ann.id}'; use Bool, UInt[W], Int[W], Enum[K], or FixedArray[T, L]",
            )
            return bool_type()
        theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unknown type annotation '{ann.id}' on field '{field_name}'")
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
        base = ann.value.id
        sl = ann.slice
        if base == "UInt":
            return uint_type(_parse_int_literal(sl, f"UInt[...] on '{field_name}'"))
        if base == "Int":
            return int_type(_parse_int_literal(sl, f"Int[...] on '{field_name}'"))
        if base == "Enum":
            if isinstance(sl, ast.Tuple):
                k = _parse_int_literal(sl.elts[0], f"Enum[...] on '{field_name}'")
                labels: list[str] = []
                for el in sl.elts[1:]:
                    theia_check(
                        isinstance(el, ast.Constant) and isinstance(el.value, str),
                        REFUSAL_UNBOUNDED_TYPE,
                        f"Enum labels on '{field_name}' must be string literals",
                    )
                    labels.append(str(el.value))
                return enum_type(k, labels)
            return enum_type(_parse_int_literal(sl, f"Enum[...] on '{field_name}'"))
        if base == "FixedArray":
            theia_check(
                isinstance(sl, ast.Tuple) and len(sl.elts) == 2,
                REFUSAL_UNBOUNDED_TYPE,
                f"FixedArray on '{field_name}' must have 2 args: FixedArray[ElemType, Length]",
            )
            assert_elts = sl.elts if isinstance(sl, ast.Tuple) else []
            elem_t = _parse_type_annotation(assert_elts[0], f"{field_name}[]")
            arr_len = _parse_int_literal(assert_elts[1], f"FixedArray length on '{field_name}'")
            return fixed_array_type(elem_t, arr_len)
        theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unsupported generic type '{base}' on field '{field_name}'")
    theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unsupported type annotation on field '{field_name}': {ast.dump(ann) if ann else 'None'}")
    return bool_type()


def _parse_init_literal(node: ast.AST | None, vtype: VarType, field_name: str) -> Any:
    if node is None:
        if vtype.kind == "array":
            et = vtype.elem_type
            return tuple(0 for _ in range(int(vtype.width))) if et is not None else ()
        return 0
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float):
            theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Float literal not allowed in '{field_name}'")
        if isinstance(node.value, (bool, int)):
            return vtype.normalize_value(node.value)
        theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unsupported literal {type(node.value).__name__} in '{field_name}'")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return vtype.normalize_value(_parse_int_literal(node, f"init of '{field_name}'"))
    if isinstance(node, (ast.Tuple, ast.List)) and vtype.kind == "array":
        et = vtype.elem_type
        theia_check(et is not None, REFUSAL_INVALID_SCHEMA, f"FixedArray '{field_name}' missing elem_type")
        vals = tuple(_parse_init_literal(el, et, f"{field_name}[i]") for el in node.elts) if et is not None else ()
        return vtype.normalize_value(vals)
    theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Initial value of '{field_name}' must be a static bounded literal")
    return 0


def _decorator_role(cls_node: ast.ClassDef) -> str | None:
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in ("state", "inputs", "outputs"):
            return dec.id
    low = cls_node.name.lower()
    if low == "state":
        return "state"
    if low in ("inputs", "input"):
        return "inputs"
    if low in ("outputs", "output"):
        return "outputs"
    return None


def _extract_bounded_fuel_while(node: ast.While) -> tuple[ast.AST, int] | None:
    """Validate `while bounded_fuel(<cond>, max_steps=K):` (with static integer `1 <= K <= MAX_UNROLL_ITERS`)."""
    if node.orelse or not isinstance(node.test, ast.Call):
        return None
    call = node.test
    if not (isinstance(call.func, ast.Name) and call.func.id == "bounded_fuel"):
        return None
    if len(call.args) == 1 and len(call.keywords) == 1 and call.keywords[0].arg == "max_steps":
        fuel_k = _parse_int_literal(call.keywords[0].value, "bounded_fuel(..., max_steps=K)")
        cond_ast = call.args[0]
    elif len(call.args) == 2 and len(call.keywords) == 0:
        cond_ast = call.args[0]
        fuel_k = _parse_int_literal(call.args[1], "bounded_fuel(cond, K)")
    else:
        return None
    theia_check(
        1 <= fuel_k <= MAX_UNROLL_ITERS,
        REFUSAL_UNBOUNDED_CONTROL,
        f"bounded_fuel max_steps={fuel_k} outside 1..{MAX_UNROLL_ITERS}",
    )
    return cond_ast, fuel_k


def _match_counted_add_body(body: Sequence[ast.stmt], iter_var: str) -> tuple[str, ast.AST] | None:
    """Match `acc = acc + step` or `acc += step` (with `acc` and `iter_var` absent from `step`)."""
    if len(body) != 1:
        return None
    st = body[0]
    acc_nm: str | None = None
    step_ast: ast.AST | None = None
    if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and isinstance(st.op, ast.Add):
        acc_nm = st.target.id
        step_ast = st.value
    elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
        tgt_id = st.targets[0].id
        val = st.value
        if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
            if isinstance(val.left, ast.Name) and val.left.id == tgt_id:
                acc_nm = tgt_id
                step_ast = val.right
            elif isinstance(val.right, ast.Name) and val.right.id == tgt_id:
                acc_nm = tgt_id
                step_ast = val.left
    if acc_nm is None or step_ast is None:
        return None
    used_names = {n.id for n in ast.walk(step_ast) if isinstance(n, ast.Name)}
    if acc_nm in used_names or iter_var in used_names:
        return None
    return acc_nm, step_ast


def _match_euclid_gcd_body(body: Sequence[ast.stmt]) -> tuple[str, str] | None:
    """Match `if a > b: a = a - b elif b > a: b = b - a` (or `a -= b` / `b -= a`)."""
    if len(body) != 1 or not isinstance(body[0], ast.If):
        return None
    if1 = body[0]
    if len(if1.body) != 1 or len(if1.orelse) != 1 or not isinstance(if1.orelse[0], ast.If):
        return None
    if2 = if1.orelse[0]
    if len(if2.body) != 1 or if2.orelse:
        return None

    def _is_gt(test: ast.AST) -> tuple[str, str] | None:
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Gt)
            and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Name)
        ):
            return test.left.id, test.comparators[0].id
        return None

    def _is_sub_assign(stmt: ast.stmt, lhs_nm: str, rhs_nm: str) -> bool:
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Sub):
            return (
                isinstance(stmt.target, ast.Name)
                and stmt.target.id == lhs_nm
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id == rhs_nm
            )
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id != lhs_nm:
                return False
            v = stmt.value
            return (
                isinstance(v, ast.BinOp)
                and isinstance(v.op, ast.Sub)
                and isinstance(v.left, ast.Name)
                and v.left.id == lhs_nm
                and isinstance(v.right, ast.Name)
                and v.right.id == rhs_nm
            )
        return False

    p1 = _is_gt(if1.test)
    p2 = _is_gt(if2.test)
    if p1 is None or p2 is None:
        return None
    a_nm, b_nm = p1
    if a_nm == b_nm or p2 != (b_nm, a_nm):
        return None
    if _is_sub_assign(if1.body[0], a_nm, b_nm) and _is_sub_assign(if2.body[0], b_nm, a_nm):
        return a_nm, b_nm
    return None


def _check_module_hygiene(tree: ast.Module) -> None:
    """Fail closed on imports, side effects, unbounded loops, floats, heap objects, and recursion."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"External imports are forbidden in compiled THEIA programs: {ast.dump(node)}")
        if isinstance(node, ast.While):
            theia_check(
                _extract_bounded_fuel_while(node) is not None,
                REFUSAL_UNBOUNDED_CONTROL,
                "Unbounded 'while' loops are forbidden; use 'for _ in range(K)' or 'while bounded_fuel(cond, max_steps=K):'",
            )
        if isinstance(node, (ast.Try, ast.With, ast.AsyncWith, ast.AsyncFor, ast.AsyncFunctionDef, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda, ast.Global, ast.Nonlocal, ast.Delete, ast.Raise, ast.Assert)):
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported control/effect construct '{type(node).__name__}'")
        if isinstance(node, (ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Dynamic container '{type(node).__name__}' is forbidden")
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex, bytes)):
            theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unbounded literal type '{type(node.value).__name__}' is forbidden")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "step":
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, "Recursion ('step(...)') is forbidden in bounded THEIA programs")


class _SSALowerer:
    """Converts `step(state, inputs)` AST into pure typed acyclic SSA statements."""

    def __init__(
        self,
        state_decls: dict[str, VarDecl],
        input_decls: dict[str, VarDecl],
        output_decls: dict[str, VarDecl],
        state_param: str,
        input_param: str,
        state_cls_name: str,
        output_cls_name: str,
    ) -> None:
        self.state_decls = state_decls
        self.input_decls = input_decls
        self.output_decls = output_decls
        self.state_param = state_param
        self.input_param = input_param
        self.state_cls_name = state_cls_name
        self.output_cls_name = output_cls_name
        self.stmts: list[SSAStmt] = []
        self.loop_kernels: list[LoopKernelDescriptor] = []
        self.types: dict[str, VarType] = {}
        self._counter = 0

        for nm, d in state_decls.items():
            self.types[f"state.{nm}"] = d.vtype
        for nm, d in input_decls.items():
            self.types[f"input.{nm}"] = d.vtype

    def _fresh(self, prefix: str, vtype: VarType) -> str:
        self._counter += 1
        name = f"%{prefix}_{self._counter}"
        self.types[name] = vtype
        return name

    def emit(self, prefix: str, vtype: VarType, op: str, *args: Any) -> str:
        dst = self._fresh(prefix, vtype)
        self.stmts.append(SSAStmt(dst=dst, vtype=vtype, op=op, args=tuple(args)))
        return dst

    def _const_for(self, val: int, vtype: VarType) -> str:
        norm = vtype.normalize_value(val)
        return self.emit("c", vtype, "const", norm)

    def _coerce_type(self, ssa_name: str, target_t: VarType) -> str:
        src_t = self.types[ssa_name]
        if src_t == target_t:
            return ssa_name
        if src_t.kind == "array" or target_t.kind == "array":
            theia_check(False, REFUSAL_TYPE_MISMATCH, f"Cannot coerce {src_t.kind} to {target_t.kind}")
        return self.emit("cast", target_t, "cast", ssa_name)

    def _common_numeric_type(self, t1: VarType, t2: VarType) -> VarType:
        theia_check(t1.kind != "array" and t2.kind != "array", REFUSAL_TYPE_MISMATCH, "Numeric op on FixedArray")
        if t1 == t2:
            return t1
        if t1.kind == "int" or t2.kind == "int":
            return int_type(max(t1.total_bits(), t2.total_bits(), MIN_INT_WIDTH))
        if t1.kind == "enum" and t2.kind == "uint":
            return uint_type(max(t1.total_bits(), t2.total_bits()))
        if t2.kind == "enum" and t1.kind == "uint":
            return uint_type(max(t1.total_bits(), t2.total_bits()))
        return uint_type(max(t1.total_bits(), t2.total_bits()))

    def lower_expr(self, expr: ast.AST, env: dict[str, str], loop_consts: dict[str, int]) -> str:
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, bool):
                return self.emit("c", bool_type(), "const", 1 if expr.value else 0)
            if isinstance(expr.value, int):
                v = int(expr.value)
                if v < 0:
                    w = max(MIN_INT_WIDTH, (-v - 1).bit_length() + 1)
                    return self.emit("c", int_type(min(w, MAX_INT_WIDTH)), "const", v)
                w = max(1, v.bit_length())
                return self.emit("c", uint_type(min(w, MAX_UINT_WIDTH)), "const", v)
            theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unsupported constant {expr.value!r}")

        if isinstance(expr, ast.Name):
            if expr.id in loop_consts:
                v = loop_consts[expr.id]
                w = max(1, v.bit_length()) if v >= 0 else max(2, (-v - 1).bit_length() + 1)
                return self.emit("c", uint_type(min(w, MAX_UINT_WIDTH)), "const", v)
            theia_check(expr.id in env, REFUSAL_INVALID_SCHEMA, f"Undefined variable '{expr.id}' in step()")
            return env[expr.id]

        if isinstance(expr, ast.Attribute):
            theia_check(isinstance(expr.value, ast.Name), REFUSAL_UNBOUNDED_TYPE, f"Dynamic attribute access forbidden: {ast.dump(expr)}")
            obj_name = expr.value.id if isinstance(expr.value, ast.Name) else ""
            attr = expr.attr
            if obj_name == self.state_param:
                theia_check(attr in self.state_decls, REFUSAL_INVALID_SCHEMA, f"Unknown state field '{attr}'")
                return env[f"state.{attr}"]
            if obj_name == self.input_param:
                theia_check(attr in self.input_decls, REFUSAL_INVALID_SCHEMA, f"Unknown input field '{attr}'")
                return f"input.{attr}"
            theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Attribute access '{obj_name}.{attr}' is forbidden (no heap objects or methods)")

        if isinstance(expr, ast.Subscript):
            arr_ssa = self.lower_expr(expr.value, env, loop_consts)
            arr_t = self.types[arr_ssa]
            theia_check(arr_t.kind == "array" and arr_t.elem_type is not None, REFUSAL_TYPE_MISMATCH, "Subscript requires FixedArray")
            elem_t = arr_t.elem_type
            assert_et = elem_t if elem_t is not None else bool_type()
            # Try constant index first
            if isinstance(expr.slice, ast.Name) and expr.slice.id in loop_consts:
                idx_c = loop_consts[expr.slice.id]
                theia_check(0 <= idx_c < int(arr_t.width), REFUSAL_TYPE_MISMATCH, f"Array index {idx_c} out of range 0..{arr_t.width - 1}")
                return self.emit("aget", assert_et, "array_get_const", arr_ssa, idx_c)
            if isinstance(expr.slice, ast.Constant) and isinstance(expr.slice.value, int) and not isinstance(expr.slice.value, bool):
                idx_c = int(expr.slice.value)
                theia_check(0 <= idx_c < int(arr_t.width), REFUSAL_TYPE_MISMATCH, f"Array index {idx_c} out of range 0..{arr_t.width - 1}")
                return self.emit("aget", assert_et, "array_get_const", arr_ssa, idx_c)
            idx_ssa = self.lower_expr(expr.slice, env, loop_consts)
            return self.emit("aget", assert_et, "array_get", arr_ssa, idx_ssa)

        if isinstance(expr, ast.UnaryOp):
            operand = self.lower_expr(expr.operand, env, loop_consts)
            ot = self.types[operand]
            if isinstance(expr.op, ast.Not):
                cond = self._to_bool(operand)
                return self.emit("not", bool_type(), "not", cond)
            if isinstance(expr.op, ast.Invert):
                theia_check(ot.kind in ("bool", "uint", "int"), REFUSAL_TYPE_MISMATCH, f"Bitwise ~ unsupported on {ot.kind}")
                return self.emit("bnot", ot, "bit_not", operand)
            if isinstance(expr.op, ast.USub):
                if isinstance(expr.operand, ast.Constant) and isinstance(expr.operand.value, int) and not isinstance(expr.operand.value, bool):
                    v = -int(expr.operand.value)
                    w = max(MIN_INT_WIDTH, (-v - 1).bit_length() + 1)
                    return self.emit("c", int_type(min(w, MAX_INT_WIDTH)), "const", v)
                nt = int_type(max(ot.total_bits(), MIN_INT_WIDTH))
                coerced = self._coerce_type(operand, nt)
                zero_c = self._const_for(0, nt)
                return self.emit("neg", nt, "sub", zero_c, coerced)
            if isinstance(expr.op, ast.UAdd):
                return operand
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported unary op {type(expr.op).__name__}")

        if isinstance(expr, ast.BoolOp):
            op_name = "and" if isinstance(expr.op, ast.And) else "or"
            cur = self._to_bool(self.lower_expr(expr.values[0], env, loop_consts))
            for nxt_e in expr.values[1:]:
                nxt = self._to_bool(self.lower_expr(nxt_e, env, loop_consts))
                cur = self.emit(op_name, bool_type(), op_name, cur, nxt)
            return cur

        if isinstance(expr, ast.BinOp):
            lhs = self.lower_expr(expr.left, env, loop_consts)
            rhs = self.lower_expr(expr.right, env, loop_consts)
            lt, rt = self.types[lhs], self.types[rhs]
            ct = self._common_numeric_type(lt, rt)
            lc = self._coerce_type(lhs, ct)
            rc = self._coerce_type(rhs, ct)
            if isinstance(expr.op, ast.Add):
                return self.emit("add", ct, "add", lc, rc)
            if isinstance(expr.op, ast.Sub):
                return self.emit("sub", ct, "sub", lc, rc)
            if isinstance(expr.op, ast.BitAnd):
                return self.emit("band", ct, "bit_and", lc, rc)
            if isinstance(expr.op, ast.BitOr):
                return self.emit("bor", ct, "bit_or", lc, rc)
            if isinstance(expr.op, ast.BitXor):
                return self.emit("bxor", ct, "bit_xor", lc, rc)
            if isinstance(expr.op, ast.RShift):
                sh = _parse_int_literal(expr.right, "bit shift")
                theia_check(0 <= sh < ct.total_bits(), REFUSAL_TYPE_MISMATCH, f"Shift {sh} out of range")
                return self.emit("rsh", ct, "rshift_const", lc, sh)
            if isinstance(expr.op, ast.LShift):
                sh = _parse_int_literal(expr.right, "bit shift")
                theia_check(0 <= sh < ct.total_bits(), REFUSAL_TYPE_MISMATCH, f"Shift {sh} out of range")
                return self.emit("lsh", ct, "lshift_const", lc, sh)
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported binary op '{type(expr.op).__name__}' (no division/float/pow)")

        if isinstance(expr, ast.Compare):
            theia_check(len(expr.ops) >= 1, REFUSAL_INVALID_SCHEMA, "Empty comparison")
            prev_e = expr.left
            acc: str | None = None
            for op_node, comp_e in zip(expr.ops, expr.comparators):
                lhs = self.lower_expr(prev_e, env, loop_consts)
                rhs = self.lower_expr(comp_e, env, loop_consts)
                ct = self._common_numeric_type(self.types[lhs], self.types[rhs])
                lc = self._coerce_type(lhs, ct)
                rc = self._coerce_type(rhs, ct)
                op_map = {
                    ast.Eq: "eq",
                    ast.NotEq: "ne",
                    ast.Lt: "lt",
                    ast.LtE: "le",
                    ast.Gt: "gt",
                    ast.GtE: "ge",
                }
                op_str = op_map.get(type(op_node))
                theia_check(op_str is not None, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported comparison '{type(op_node).__name__}'")
                res = self.emit("cmp", bool_type(), str(op_str), lc, rc)
                acc = res if acc is None else self.emit("and", bool_type(), "and", acc, res)
                prev_e = comp_e
            return acc if acc is not None else self._const_for(1, bool_type())

        if isinstance(expr, ast.IfExp):
            cond = self._to_bool(self.lower_expr(expr.test, env, loop_consts))
            t_v = self.lower_expr(expr.body, env, loop_consts)
            f_v = self.lower_expr(expr.orelse, env, loop_consts)
            ct = self._common_numeric_type(self.types[t_v], self.types[f_v])
            return self.emit("mux", ct, "select", cond, self._coerce_type(t_v, ct), self._coerce_type(f_v, ct))

        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute):
                theia_check(
                    False,
                    REFUSAL_UNBOUNDED_TYPE,
                    f"Method call '.{expr.func.attr}()' is forbidden in bounded THEIA programs",
                )
            if isinstance(expr.func, ast.Name):
                fn_name = expr.func.id
                if fn_name in _FORBIDDEN_CALL_NAMES:
                    code = REFUSAL_UNBOUNDED_TYPE if fn_name in ("list", "dict", "set", "tuple", "str", "bytes", "bytearray", "float", "complex", "object", "type") else REFUSAL_UNBOUNDED_CONTROL
                    theia_check(False, code, f"Call '{fn_name}()' is forbidden in compiled THEIA programs")
                if fn_name == "step":
                    theia_check(False, REFUSAL_UNBOUNDED_CONTROL, "Recursion ('step(...)') is forbidden in bounded THEIA programs")
                if fn_name == "Bool":
                    theia_check(len(expr.args) == 1, REFUSAL_TYPE_MISMATCH, "Bool(x) takes 1 argument")
                    return self._to_bool(self.lower_expr(expr.args[0], env, loop_consts))
                if fn_name == "select" and len(expr.args) == 3:
                    cond = self._to_bool(self.lower_expr(expr.args[0], env, loop_consts))
                    t_v = self.lower_expr(expr.args[1], env, loop_consts)
                    f_v = self.lower_expr(expr.args[2], env, loop_consts)
                    ct = self._common_numeric_type(self.types[t_v], self.types[f_v])
                    return self.emit("mux", ct, "select", cond, self._coerce_type(t_v, ct), self._coerce_type(f_v, ct))
                theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unknown/unbounded function call '{fn_name}()' is forbidden")
            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported call expression: {ast.dump(expr)}")

        theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported expression node '{type(expr).__name__}'")
        return ""

    def _to_bool(self, ssa_name: str) -> str:
        t = self.types[ssa_name]
        if t.kind == "bool":
            return ssa_name
        theia_check(t.kind != "array", REFUSAL_TYPE_MISMATCH, "Cannot convert FixedArray to Bool")
        zero = self._const_for(0, t)
        return self.emit("nz", bool_type(), "ne", ssa_name, zero)

    def _lower_block(
        self,
        body: Sequence[ast.stmt],
        env: dict[str, str],
        loop_consts: dict[str, int],
        path_guard: str | None = None,
    ) -> tuple[dict[str, str], tuple[dict[str, str], dict[str, str]] | None]:
        cur_env = dict(env)
        ret_pair: tuple[dict[str, str], dict[str, str]] | None = None
        for idx_s, st in enumerate(body):
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue  # docstring
            if isinstance(st, ast.Expr):
                # Still lower to catch forbidden calls like x.append(...) or print(...)
                self.lower_expr(st.value, cur_env, loop_consts)
                continue
            if isinstance(st, (ast.Assign, ast.AnnAssign)):
                if isinstance(st, ast.AnnAssign):
                    ann_t = _parse_type_annotation(st.annotation, ast.dump(st.target))
                    theia_check(st.value is not None, REFUSAL_INVALID_SCHEMA, "Annotated assignment requires value")
                    rhs = self.lower_expr(st.value, cur_env, loop_consts) if st.value is not None else ""
                    rhs = self._coerce_type(rhs, ann_t)
                    targets: list[ast.AST] = [st.target]
                else:
                    theia_check(len(st.targets) == 1, REFUSAL_UNBOUNDED_CONTROL, "Chained assignment is unsupported")
                    rhs = self.lower_expr(st.value, cur_env, loop_consts)
                    targets = [st.targets[0]]
                tgt = targets[0]
                if isinstance(tgt, ast.Name):
                    cur_env[tgt.id] = rhs
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == self.state_param:
                    theia_check(tgt.attr in self.state_decls, REFUSAL_INVALID_SCHEMA, f"Unknown state field '{tgt.attr}'")
                    cur_env[f"state.{tgt.attr}"] = self._coerce_type(rhs, self.state_decls[tgt.attr].vtype)
                elif isinstance(tgt, ast.Subscript):
                    # Bounded array element update: arr[idx] = val -> functional SSA array_set
                    if isinstance(tgt.value, ast.Name) and tgt.value.id in cur_env:
                        arr_key = tgt.value.id
                    elif isinstance(tgt.value, ast.Attribute) and isinstance(tgt.value.value, ast.Name) and tgt.value.value.id == self.state_param:
                        arr_key = f"state.{tgt.value.attr}"
                        theia_check(tgt.value.attr in self.state_decls, REFUSAL_INVALID_SCHEMA, f"Unknown state array '{tgt.value.attr}'")
                    else:
                        theia_check(False, REFUSAL_UNBOUNDED_TYPE, "Array write target must be local or state FixedArray")
                        arr_key = ""
                    arr_ssa = cur_env[arr_key]
                    arr_t = self.types[arr_ssa]
                    theia_check(arr_t.kind == "array" and arr_t.elem_type is not None, REFUSAL_TYPE_MISMATCH, "Subscript target must be FixedArray")
                    et = arr_t.elem_type
                    val_c = self._coerce_type(rhs, et) if et is not None else rhs
                    if isinstance(tgt.slice, ast.Name) and tgt.slice.id in loop_consts:
                        ic = loop_consts[tgt.slice.id]
                        theia_check(0 <= ic < int(arr_t.width), REFUSAL_TYPE_MISMATCH, f"Array index {ic} out of range")
                        cur_env[arr_key] = self.emit("aset", arr_t, "array_set_const", arr_ssa, ic, val_c)
                    elif isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, int) and not isinstance(tgt.slice.value, bool):
                        ic = int(tgt.slice.value)
                        theia_check(0 <= ic < int(arr_t.width), REFUSAL_TYPE_MISMATCH, f"Array index {ic} out of range")
                        cur_env[arr_key] = self.emit("aset", arr_t, "array_set_const", arr_ssa, ic, val_c)
                    else:
                        idx_s = self.lower_expr(tgt.slice, cur_env, loop_consts)
                        cur_env[arr_key] = self.emit("aset", arr_t, "array_set", arr_ssa, idx_s, val_c)
                else:
                    theia_check(False, REFUSAL_UNBOUNDED_TYPE, f"Unsupported assignment target: {ast.dump(tgt)}")
                continue

            if isinstance(st, ast.AugAssign):
                theia_check(isinstance(st.target, (ast.Name, ast.Attribute)), REFUSAL_UNBOUNDED_TYPE, "Unsupported augmented assignment target")
                bin_expr = ast.BinOp(left=st.target, op=st.op, right=st.value)
                rhs = self.lower_expr(bin_expr, cur_env, loop_consts)
                if isinstance(st.target, ast.Name):
                    cur_env[st.target.id] = self._coerce_type(rhs, self.types[cur_env[st.target.id]])
                elif isinstance(st.target, ast.Attribute) and isinstance(st.target.value, ast.Name) and st.target.value.id == self.state_param:
                    theia_check(st.target.attr in self.state_decls, REFUSAL_INVALID_SCHEMA, f"Unknown state field '{st.target.attr}'")
                    cur_env[f"state.{st.target.attr}"] = self._coerce_type(rhs, self.state_decls[st.target.attr].vtype)
                continue

            if isinstance(st, ast.If):
                cond = self._to_bool(self.lower_expr(st.test, cur_env, loop_consts))
                guard_t = cond if path_guard is None else self.emit("pguard", bool_type(), "and", path_guard, cond)
                not_cond = self.emit("pnot", bool_type(), "not", cond)
                guard_f = not_cond if path_guard is None else self.emit("pguard", bool_type(), "and", path_guard, not_cond)
                env_t, ret_t = self._lower_block(st.body, cur_env, loop_consts, path_guard=guard_t)
                env_f, ret_f = self._lower_block(st.orelse, cur_env, loop_consts, path_guard=guard_f)
                theia_check(ret_t is None and ret_f is None, REFUSAL_UNBOUNDED_CONTROL, "Early 'return' inside 'if' is not supported; assign variables and return at end of step()")
                # Merge SSA phi-nodes for all modified variables present in both branches or original env
                all_keys = sorted(set(cur_env.keys()) | (set(env_t.keys()) & set(env_f.keys())))
                merged_env = dict(cur_env)
                for k in all_keys:
                    if k in env_t and k in env_f:
                        vt, vf = env_t[k], env_f[k]
                        if vt == vf:
                            merged_env[k] = vt
                        else:
                            tt, tf = self.types[vt], self.types[vf]
                            if tt.kind == "array" and tf.kind == "array" and tt == tf:
                                merged_env[k] = self.emit("phi", tt, "select", cond, vt, vf)
                            else:
                                ct = self._common_numeric_type(tt, tf)
                                merged_env[k] = self.emit("phi", ct, "select", cond, self._coerce_type(vt, ct), self._coerce_type(vf, ct))
                cur_env = merged_env
                continue

            if isinstance(st, ast.For):
                theia_check(
                    isinstance(st.target, ast.Name)
                    and isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == "range"
                    and len(st.iter.args) in (1, 2)
                    and not st.orelse,
                    REFUSAL_UNBOUNDED_CONTROL,
                    "Only statically bounded 'for i in range(K)' / 'range(A, B)' loops are supported",
                )
                r_args = st.iter.args if isinstance(st.iter, ast.Call) else []
                if len(r_args) == 1:
                    r_start, r_stop = 0, _parse_int_literal(r_args[0], "range(K)")
                else:
                    r_start = _parse_int_literal(r_args[0], "range(A, B)")
                    r_stop = _parse_int_literal(r_args[1], "range(A, B)")
                n_it = max(0, r_stop - r_start)
                theia_check(n_it <= MAX_UNROLL_ITERS, REFUSAL_UNBOUNDED_CONTROL, f"Loop trip count {n_it} exceeds MAX_UNROLL_ITERS={MAX_UNROLL_ITERS}")
                var_nm = st.target.id if isinstance(st.target, ast.Name) else "_"

                # Detect offloadable `counted_add` iterative arithmetic loop (`1 <= K <= 63`, `UInt[1..6]`)
                cadd_match = _match_counted_add_body(st.body, var_nm) if 1 <= n_it <= 63 else None
                pre_cadd_info: tuple[str, VarType, str, str, str] | None = None
                if cadd_match is not None and cadd_match[0] in cur_env:
                    acc_nm_m, step_ast_m = cadd_match
                    acc_ssa_0 = cur_env[acc_nm_m]
                    acc_t_0 = self.types[acc_ssa_0]
                    if acc_t_0.kind == "uint" and 1 <= acc_t_0.total_bits() <= 6:
                        step_ssa_0 = self._coerce_type(self.lower_expr(step_ast_m, cur_env, loop_consts), acc_t_0)
                        k_ssa_0 = self._const_for(n_it, uint_type(6))
                        trig_0 = path_guard if path_guard is not None else self._const_for(1, bool_type())
                        pre_cadd_info = (acc_nm_m, acc_t_0, acc_ssa_0, k_ssa_0, step_ssa_0)
                stmt_idx_before = len(self.stmts)

                for iv in range(r_start, r_stop):
                    inner_consts = dict(loop_consts)
                    inner_consts[var_nm] = iv
                    cur_env, ret_i = self._lower_block(st.body, cur_env, inner_consts, path_guard=path_guard)
                    theia_check(ret_i is None, REFUSAL_UNBOUNDED_CONTROL, "Early 'return' inside 'for' loop is not supported")

                if pre_cadd_info is not None:
                    acc_nm_m, acc_t_0, acc_ssa_0, k_ssa_0, step_ssa_0 = pre_cadd_info
                    unrolled_dsts = frozenset(s.dst for s in self.stmts[stmt_idx_before:])
                    self.loop_kernels.append(
                        LoopKernelDescriptor(
                            kernel_id=len(self.loop_kernels),
                            kind="counted_add",
                            trip_count=n_it,
                            width=acc_t_0.total_bits(),
                            unroll_cost=n_it * acc_t_0.total_bits(),
                            trigger_ssa=trig_0,
                            arg0_ssa=acc_ssa_0,
                            arg1_ssa=k_ssa_0,
                            arg2_ssa=step_ssa_0,
                            result_ssa=cur_env[acc_nm_m],
                            result_aux_ssa=None,
                            unrolled_stmt_dsts=unrolled_dsts,
                            program_slots=(
                                ("ADD", "R0", "ARG2"),
                                ("SUB_UNC", "R1", "IMM1"),
                                ("BNZ", "R1", "IMM1"),
                                ("HALT", "R0", "REGB"),
                            ),
                        )
                    )
                continue

            if isinstance(st, ast.While):
                bf_info = _extract_bounded_fuel_while(st)
                theia_check(
                    bf_info is not None,
                    REFUSAL_UNBOUNDED_CONTROL,
                    "Unbounded 'while' loops are forbidden; use 'while bounded_fuel(cond, max_steps=K):'",
                )
                cond_ast, fuel_k = bf_info if bf_info is not None else (ast.Constant(value=False), 0)

                gcd_match = _match_euclid_gcd_body(st.body) if 1 <= fuel_k <= 63 else None
                pre_gcd_info: tuple[str, str, VarType, str, str, str, str] | None = None
                if gcd_match is not None and gcd_match[0] in cur_env and gcd_match[1] in cur_env:
                    a_nm_m, b_nm_m = gcd_match
                    a_ssa_0 = cur_env[a_nm_m]
                    b_ssa_0 = cur_env[b_nm_m]
                    ta_0, tb_0 = self.types[a_ssa_0], self.types[b_ssa_0]
                    if ta_0 == tb_0 and ta_0.kind == "uint" and 1 <= ta_0.total_bits() <= 6:
                        z_t = self._const_for(0, ta_0)
                        nz_a = self.emit("gnza", bool_type(), "ne", a_ssa_0, z_t)
                        nz_b = self.emit("gnzb", bool_type(), "ne", b_ssa_0, z_t)
                        neq_ab = self.emit("gneq", bool_type(), "ne", a_ssa_0, b_ssa_0)
                        need_g = self.emit("gneed", bool_type(), "and", self.emit("gnz2", bool_type(), "and", nz_a, nz_b), neq_ab)
                        if path_guard is not None:
                            need_g = self.emit("gtrig", bool_type(), "and", path_guard, need_g)
                        z6 = self._const_for(0, uint_type(6))
                        pre_gcd_info = (a_nm_m, b_nm_m, ta_0, need_g, a_ssa_0, b_ssa_0, z6)

                stmt_idx_before_w = len(self.stmts)
                still_running = self._const_for(1, bool_type())
                for _wstep in range(fuel_k):
                    c_now = self._to_bool(self.lower_expr(cond_ast, cur_env, loop_consts))
                    still_running = self.emit("wrun", bool_type(), "and", still_running, c_now)
                    w_guard = still_running if path_guard is None else self.emit("wpguard", bool_type(), "and", path_guard, still_running)
                    body_env, ret_w = self._lower_block(st.body, cur_env, loop_consts, path_guard=w_guard)
                    theia_check(ret_w is None, REFUSAL_UNBOUNDED_CONTROL, "Early 'return' inside 'while' loop is not supported")
                    merged_w = dict(cur_env)
                    for k_w in sorted(set(cur_env.keys()) & set(body_env.keys())):
                        if body_env[k_w] != cur_env[k_w]:
                            tw_new, tw_old = self.types[body_env[k_w]], self.types[cur_env[k_w]]
                            if tw_new.kind == "array" and tw_old == tw_new:
                                merged_w[k_w] = self.emit("wphi", tw_old, "select", still_running, body_env[k_w], cur_env[k_w])
                            else:
                                ct_w = self._common_numeric_type(tw_new, tw_old)
                                merged_w[k_w] = self.emit(
                                    "wphi",
                                    ct_w,
                                    "select",
                                    still_running,
                                    self._coerce_type(body_env[k_w], ct_w),
                                    self._coerce_type(cur_env[k_w], ct_w),
                                )
                    cur_env = merged_w

                if pre_gcd_info is not None:
                    a_nm_m, b_nm_m, ta_0, need_g, a_ssa_0, b_ssa_0, z6 = pre_gcd_info
                    unrolled_dsts_w = frozenset(s.dst for s in self.stmts[stmt_idx_before_w:])
                    self.loop_kernels.append(
                        LoopKernelDescriptor(
                            kernel_id=len(self.loop_kernels),
                            kind="euclid_gcd",
                            trip_count=fuel_k,
                            width=ta_0.total_bits(),
                            unroll_cost=4 * fuel_k * ta_0.total_bits(),
                            trigger_ssa=need_g,
                            arg0_ssa=a_ssa_0,
                            arg1_ssa=b_ssa_0,
                            arg2_ssa=z6,
                            result_ssa=cur_env[a_nm_m],
                            result_aux_ssa=cur_env[b_nm_m],
                            unrolled_stmt_dsts=unrolled_dsts_w,
                            program_slots=(
                                ("SUB_GT", "R0", "REGB"),
                                ("SUB_GT", "R1", "REGB"),
                                ("BNZ", "R0", "REGB"),
                                ("HALT", "R0", "REGB"),
                            ),
                        )
                    )
                continue

            if isinstance(st, ast.Return):
                theia_check(idx_s == len(body) - 1, REFUSAL_UNBOUNDED_CONTROL, "Unreachable statements after 'return'")
                ret_pair = self._lower_return(st.value, cur_env, loop_consts)
                break

            theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported statement '{type(st).__name__}' in step()")

        return cur_env, ret_pair

    def _lower_record_call(
        self,
        node: ast.AST,
        expected_cls: str,
        decls: dict[str, VarDecl],
        env: dict[str, str],
        loop_consts: dict[str, int],
        *,
        allow_state_var: bool = False,
    ) -> dict[str, str]:
        if allow_state_var and isinstance(node, ast.Name) and node.id == self.state_param:
            return {nm: env[f"state.{nm}"] for nm in decls}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == expected_cls:
            theia_check(len(node.args) == 0, REFUSAL_INVALID_SCHEMA, f"Construct {expected_cls}(...) using keyword arguments")
            out: dict[str, str] = {}
            for kw in node.keywords:
                theia_check(kw.arg is not None and kw.arg in decls, REFUSAL_INVALID_SCHEMA, f"Unknown field '{kw.arg}' in {expected_cls}(...)")
                if kw.arg is not None:
                    val_s = self.lower_expr(kw.value, env, loop_consts)
                    out[kw.arg] = self._coerce_type(val_s, decls[kw.arg].vtype)
            for nm in decls:
                if nm not in out:
                    if allow_state_var:
                        out[nm] = env[f"state.{nm}"]
                    else:
                        theia_check(False, REFUSAL_INVALID_SCHEMA, f"Missing output field '{nm}' in {expected_cls}(...)")
            return out
        theia_check(False, REFUSAL_INVALID_SCHEMA, f"Expected {expected_cls}(...) return record, got {ast.dump(node)}")
        return {}

    def _lower_return(
        self,
        val: ast.AST | None,
        env: dict[str, str],
        loop_consts: dict[str, int],
    ) -> tuple[dict[str, str], dict[str, str]]:
        theia_check(val is not None, REFUSAL_INVALID_SCHEMA, "step() must return (next_state, outputs)")
        if isinstance(val, ast.Tuple) and len(val.elts) == 2:
            nxt_s = self._lower_record_call(val.elts[0], self.state_cls_name, self.state_decls, env, loop_consts, allow_state_var=True)
            out_m = self._lower_record_call(val.elts[1], self.output_cls_name, self.output_decls, env, loop_consts, allow_state_var=False)
            return nxt_s, out_m
        theia_check(False, REFUSAL_INVALID_SCHEMA, "step() must return a 2-tuple (next_state, outputs)")
        return {}, {}


def parse_program_to_ir(source_or_path: str | pathlib.Path, *, name: str | None = None) -> TheiaProgramIR:
    """Parse and typecheck a bounded Python program into `TheiaProgramIR` (zero `eval`/`exec`, fail-closed)."""
    if isinstance(source_or_path, pathlib.Path):
        src = source_or_path.read_text(encoding="utf-8")
        prog_name = name or source_or_path.stem
    else:
        src = str(source_or_path)
        prog_name = name or "theia_program"

    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        theia_check(False, REFUSAL_INVALID_SCHEMA, f"Program syntax error: {exc}")
        raise

    _check_module_hygiene(tree)

    state_decls_list: list[VarDecl] = []
    input_decls_list: list[VarDecl] = []
    output_decls_list: list[VarDecl] = []
    state_cls_name = "State"
    output_cls_name = "Outputs"
    step_fn: ast.FunctionDef | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.ClassDef):
            role = _decorator_role(stmt)
            theia_check(role is not None, REFUSAL_INVALID_SCHEMA, f"Class '{stmt.name}' must be decorated with @state, @inputs, or @outputs")
            if role == "state":
                state_cls_name = stmt.name
            elif role == "outputs":
                output_cls_name = stmt.name
            target_list = state_decls_list if role == "state" else (input_decls_list if role == "inputs" else output_decls_list)
            decl_role = "state" if role == "state" else ("input" if role == "inputs" else "output")
            seen_fields: set[str] = set()
            for item in stmt.body:
                if isinstance(item, ast.Pass):
                    continue
                if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                    continue
                theia_check(isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name), REFUSAL_INVALID_SCHEMA, f"Fields in {stmt.name} must be annotated assignments")
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fname = item.target.id
                    theia_check(fname not in seen_fields, REFUSAL_INVALID_SCHEMA, f"Duplicate field '{fname}' in {stmt.name}")
                    seen_fields.add(fname)
                    vt = _parse_type_annotation(item.annotation, f"{stmt.name}.{fname}")
                    init_v = _parse_init_literal(item.value, vt, f"{stmt.name}.{fname}")
                    target_list.append(VarDecl(name=fname, vtype=vt, role=decl_role, init_value=init_v))
            continue
        if isinstance(stmt, ast.FunctionDef):
            theia_check(stmt.name == "step", REFUSAL_UNBOUNDED_CONTROL, f"Only top-level 'def step(state, inputs)' is supported; found '{stmt.name}'")
            theia_check(step_fn is None, REFUSAL_INVALID_SCHEMA, "Duplicate 'step' function definition")
            step_fn = stmt
            continue
        theia_check(False, REFUSAL_UNBOUNDED_CONTROL, f"Unsupported top-level statement '{type(stmt).__name__}'")

    theia_check(step_fn is not None, REFUSAL_INVALID_SCHEMA, "Program must define 'def step(state, inputs)'")
    theia_check(len(output_decls_list) >= 1, REFUSAL_INVALID_SCHEMA, "Program must declare at least 1 output field")
    assert_fn = step_fn
    if assert_fn is None:
        raise RuntimeError("unreachable")
    theia_check(len(assert_fn.args.args) == 2, REFUSAL_INVALID_SCHEMA, "step() must take exactly 2 arguments: (state, inputs)")

    state_param = assert_fn.args.args[0].arg
    input_param = assert_fn.args.args[1].arg
    state_map = {d.name: d for d in state_decls_list}
    input_map = {d.name: d for d in input_decls_list}
    output_map = {d.name: d for d in output_decls_list}

    lowerer = _SSALowerer(
        state_decls=state_map,
        input_decls=input_map,
        output_decls=output_map,
        state_param=state_param,
        input_param=input_param,
        state_cls_name=state_cls_name,
        output_cls_name=output_cls_name,
    )
    init_env = {f"state.{d.name}": f"state.{d.name}" for d in state_decls_list}
    _final_env, ret_pair = lowerer._lower_block(assert_fn.body, init_env, {})
    theia_check(ret_pair is not None, REFUSAL_INVALID_SCHEMA, "step() must end with 'return (next_state, outputs)'")
    nxt_s, out_m = ret_pair if ret_pair is not None else ({}, {})

    src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return TheiaProgramIR(
        name=prog_name,
        source_sha256=src_sha,
        state_decls=tuple(state_decls_list),
        input_decls=tuple(input_decls_list),
        output_decls=tuple(output_decls_list),
        stmts=tuple(lowerer.stmts),
        next_state_map=tuple((d.name, nxt_s[d.name]) for d in state_decls_list),
        output_map=tuple((d.name, out_m[d.name]) for d in output_decls_list),
        loop_kernels=tuple(lowerer.loop_kernels),
    )


# =============================================================================
# 5. Stage 2 & Stage 4 (P1): Mode-A Non-Negative Lowering + circuit design-rule Legalizer
# =============================================================================

MAX_DEG_IN: int = 64
MAX_TUPLE_MULT: int = 8
MAX_ORDER: int = 3
LOGIC_HIGH_THR: float = 0.35


def _t(sign: int, mult: int, *factors: int) -> CircuitTerm:
    return CircuitTerm(int(sign), int(mult), tuple(sorted(int(f) for f in factors)))


class _NonNegativeBuilder:
    """Pure non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`) dual-rail hypergraph emitter.

    Reuses foundational motifs dual-rail 2's-complement ripple-carry arithmetic (`~B` = wire swap + `cin = 1`)
    and foundational motifs `ROBDD` Shannon-MUX lowering (`fsm_and_blocks.py`), plus Stage-4 circuit design-rule
    legalization.
    """

    def __init__(self) -> None:
        self.rows: list[list[CircuitTerm]] = []
        self.depths: list[int] = []
        self.roles: list[str] = []

    def alloc(self, k: int = 1, *, depth: int = 0, role: str = "comb") -> list[int]:
        base = len(self.rows)
        for _ in range(int(k)):
            self.rows.append([])
            self.depths.append(int(depth))
            self.roles.append(str(role))
        return list(range(base, base + int(k)))

    def set_row(self, idx: int, terms: Sequence[CircuitTerm], *, depth: int | None = None) -> None:
        self.rows[int(idx)] = list(terms)
        if depth is not None:
            self.depths[int(idx)] = int(depth)
        else:
            d_max = 0
            for tm in terms:
                for f in tm.factors:
                    if int(f) != int(idx) and int(f) < len(self.depths):
                        d_max = max(d_max, self.depths[int(f)] + 1)
            self.depths[int(idx)] = d_max

    def emit_not(self, rail: tuple[int, int]) -> tuple[int, int]:
        """verified/verified zero-cost non-negative dual-rail NOT via wire swap `(r0, r1) -> (r1, r0)`."""
        return (rail[1], rail[0])

    def emit_and(self, a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        if a == b:
            return a
        o0, o1 = self.alloc(2, role="comb_and")
        self.set_row(o1, [_t(1, 8, a[1], b[1])])
        self.set_row(o0, [_t(1, 8, a[0], b[0]), _t(1, 8, a[0], b[1]), _t(1, 8, a[1], b[0])])
        return (o0, o1)

    def emit_or(self, a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        if a == b:
            return a
        o0, o1 = self.alloc(2, role="comb_or")
        self.set_row(o1, [_t(1, 8, a[1], b[1]), _t(1, 8, a[1], b[0]), _t(1, 8, a[0], b[1])])
        self.set_row(o0, [_t(1, 8, a[0], b[0])])
        return (o0, o1)

    def emit_xor(self, a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        o0, o1 = self.alloc(2, role="comb_xor")
        self.set_row(o1, [_t(1, 8, a[0], b[1]), _t(1, 8, a[1], b[0])])
        self.set_row(o0, [_t(1, 8, a[0], b[0]), _t(1, 8, a[1], b[1])])
        return (o0, o1)

    def emit_mux(self, sel: tuple[int, int], hi_r: tuple[int, int], lo_r: tuple[int, int]) -> tuple[int, int]:
        """verified / Dual-rail non-negative Shannon MUX (`sel ? hi_r : lo_r`)."""
        if hi_r == lo_r:
            return hi_r
        o0, o1 = self.alloc(2, role="comb_mux")
        self.set_row(o0, [_t(1, 8, sel[1], hi_r[0]), _t(1, 8, sel[0], lo_r[0])])
        self.set_row(o1, [_t(1, 8, sel[1], hi_r[1]), _t(1, 8, sel[0], lo_r[1])])
        return (o0, o1)

    def emit_full_adder(
        self,
        a: tuple[int, int],
        b: tuple[int, int],
        cin: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Lifted verified non-negative dual-rail 1-bit full adder (`k = 3`, `s = +1`, `m = 8`)."""
        s0, s1, c0, c1 = self.alloc(4, role="comb_fa")
        s0_t: list[CircuitTerm] = []
        s1_t: list[CircuitTerm] = []
        c0_t: list[CircuitTerm] = []
        c1_t: list[CircuitTerm] = []
        for ab in (0, 1):
            for bb in (0, 1):
                for cb in (0, 1):
                    sm = ab ^ bb ^ cb
                    co = 1 if (ab + bb + cb) >= 2 else 0
                    tm = _t(1, 8, a[ab], b[bb], cin[cb])
                    (s1_t if sm else s0_t).append(tm)
                    (c1_t if co else c0_t).append(tm)
        self.set_row(s0, s0_t)
        self.set_row(s1, s1_t)
        self.set_row(c0, c0_t)
        self.set_row(c1, c1_t)
        return (s0, s1), (c0, c1)

    def emit_dual_rail_adder_subtractor(
        self,
        a_bits: Sequence[tuple[int, int]],
        b_bits: Sequence[tuple[int, int]],
        const0: tuple[int, int],
        const1: tuple[int, int],
        *,
        subtract: bool = False,
    ) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        """Lifted verified W-bit non-negative dual-rail ripple adder / 2's-complement subtractor (`A + ~B + 1`)."""
        theia_check(len(a_bits) == len(b_bits) and len(a_bits) >= 1, "P1-ADD-WIDTH", "Adder operand widths must match and be >= 1")
        carry = const1 if subtract else const0
        out_bits: list[tuple[int, int]] = []
        for ab, bb in zip(a_bits, b_bits):
            b_eff = self.emit_not(bb) if subtract else bb
            sm, carry = self.emit_full_adder(ab, b_eff, carry)
            out_bits.append(sm)
        return out_bits, carry

    def emit_and_tree(self, rails: Sequence[tuple[int, int]], const1: tuple[int, int]) -> tuple[int, int]:
        if not rails:
            return const1
        cur = list(rails)
        while len(cur) > 1:
            nxt: list[tuple[int, int]] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.emit_and(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def emit_robdd_dual_rail(
        self,
        bdd: ROBDD,
        var_rails: Sequence[tuple[int, int]],
        const0: tuple[int, int],
        const1: tuple[int, int],
    ) -> tuple[int, int]:
        """Lower a canonical Bryant `ROBDD` (`fsm_and_blocks.py`) into pure non-negative Shannon-MUX nodes."""
        memo: dict[int, tuple[int, int]] = {0: const0, 1: const1}

        def _lower_node(nid: int) -> tuple[int, int]:
            if nid in memo:
                return memo[nid]
            nd = bdd.nodes[nid]
            lo_r = _lower_node(nd.lo)
            hi_r = _lower_node(nd.hi)
            res = self.emit_mux(var_rails[nd.var], hi_r, lo_r)
            memo[nid] = res
            return res

        return _lower_node(bdd.root)


def legalize_nonnegative_rows(
    rows: list[list[CircuitTerm]],
    sens_idx: Sequence[int],
    mot_idx: Sequence[int],
    *,
    power_coord: int,
    max_deg_in: int = MAX_DEG_IN,
    max_mult: int = MAX_TUPLE_MULT,
    max_latch_fanout: int = 8,
    wrap_isolated_output_relays: bool = True,
) -> tuple[list[list[CircuitTerm]], list[int], dict[str, int]]:
    """Stage-4 Physical Cost-and-Strain Legalizer (fan-in/weight cap fan-in trees, verified latch repeaters, output-isolation motor relays).

    Guarantees:
      1. Coalesced multiplicity `<= max_mult` (`8`) and `deg_in <= max_deg_in` (`64`) on every row
         via balanced non-negative `Order-2` concentrator hubs (`inserted_fanin_hubs`).
      2. Self-sustaining latches (`(1, m >= 6, (i, i))`) with downstream fan-out `> max_latch_fanout`
         receive isolated non-back-loading quadratic repeater trees so latch state
         suffers `0.0` read-disturb (`inserted_fanout_repeaters`).
      3. When `wrap_isolated_output_relays=True`, every `mot_idx` coordinate is emitted through a non-latching
         sensory-power-gated readout relay `[(1, 8, (internal_sig, power_coord))]` (`0` output-isolation leaks).
    """
    sens_set = {int(s) for s in sens_idx}
    out_rows: list[list[CircuitTerm]] = [list(r) for r in rows]
    inserted_fanin_hubs = 0
    inserted_fanout_repeaters = 0
    isolated_output_relays = 0

    # 1. Coalesce duplicate sorted tuples and split any coalesced mult > max_mult via quadratic hubs
    def _coalesce_row(row: Sequence[CircuitTerm]) -> list[CircuitTerm]:
        by_key: dict[tuple[int, tuple[int, ...]], int] = {}
        for tm in row:
            theia_check(tm.sign in (0, 1), "LEG-POS-CONE", f"Non-positive sign {tm.sign}")
            theia_check(1 <= len(tm.factors) <= MAX_ORDER, "LEG-ORDER", f"Invalid edge order {len(tm.factors)}")
            key = (int(tm.sign), tuple(sorted(int(f) for f in tm.factors)))
            by_key[key] = by_key.get(key, 0) + int(tm.mult)
        res: list[CircuitTerm] = []
        for (sg, facs), tot_m in by_key.items():
            if tot_m <= max_mult:
                res.append(CircuitTerm(sg, tot_m, facs))
            else:
                nonlocal inserted_fanin_hubs
                rem = tot_m
                while rem > max_mult:
                    hub = len(out_rows)
                    out_rows.append([CircuitTerm(1, max_mult, facs)])
                    inserted_fanin_hubs += 1
                    res.append(CircuitTerm(sg, max_mult, (hub, hub)))
                    rem -= max_mult
                if rem > 0:
                    res.append(CircuitTerm(sg, rem, facs))
        return res

    for i in range(len(out_rows)):
        out_rows[i] = _coalesce_row(out_rows[i])

    # 2. Balanced fan-in concentrator trees for any row with deg_in > max_deg_in
    idx_scan = 0
    while idx_scan < len(out_rows):
        row = out_rows[idx_scan]
        if len(row) > max_deg_in:
            pos_terms = [tm for tm in row if tm.sign == 1]
            sh_terms = [tm for tm in row if tm.sign == 0]
            new_row: list[CircuitTerm] = []
            for group_sg, group_terms in ((1, pos_terms), (0, sh_terms)):
                cur_terms = list(group_terms)
                while len(cur_terms) > (max_deg_in // 2):
                    next_terms: list[CircuitTerm] = []
                    chunk_sz = max(2, max_deg_in // 2)
                    for off in range(0, len(cur_terms), chunk_sz):
                        chunk = cur_terms[off : off + chunk_sz]
                        if len(chunk) == 1:
                            next_terms.extend(chunk)
                            continue
                        hub = len(out_rows)
                        # Concentrator hub sums positive amplitudes (`s = +1` inside hub)
                        out_rows.append([CircuitTerm(1, tm.mult, tm.factors) for tm in chunk])
                        inserted_fanin_hubs += 1
                        next_terms.append(CircuitTerm(group_sg, 8, (hub, hub)))
                    cur_terms = next_terms
                new_row.extend(cur_terms)
            out_rows[idx_scan] = _coalesce_row(new_row)
        idx_scan += 1

    # 3. Conserved latch fan-out repeater trees
    latch_coords = [
        i
        for i, row in enumerate(out_rows)
        if i not in sens_set and any(tm.sign == 1 and tm.mult >= 6 and tm.factors == (i, i) for tm in row)
    ]
    if max_latch_fanout >= 2:
        for lc in latch_coords:
            consumers: list[tuple[int, int]] = []
            for dst, row in enumerate(out_rows):
                if dst == lc:
                    continue
                for e_idx, tm in enumerate(row):
                    if lc in tm.factors:
                        consumers.append((dst, e_idx))
            if len(consumers) > max_latch_fanout:
                n_reps = (len(consumers) + max_latch_fanout - 1) // max_latch_fanout
                # Build balanced tree of repeaters if n_reps > max_latch_fanout
                level_srcs = [lc]
                while len(level_srcs) < n_reps:
                    next_level: list[int] = []
                    for src_c in level_srcs:
                        fan = min(max_latch_fanout, n_reps - len(next_level))
                        if fan <= 0:
                            break
                        for _ in range(max(1, min(max_latch_fanout, (n_reps + len(level_srcs) - 1) // len(level_srcs)))):
                            rep = len(out_rows)
                            out_rows.append([_t(1, 8, src_c, src_c)])
                            inserted_fanout_repeaters += 1
                            next_level.append(rep)
                            if len(next_level) >= n_reps:
                                break
                    level_srcs = next_level
                rep_nodes = level_srcs[:n_reps]
                for c_ord, (dst, e_idx) in enumerate(consumers):
                    rep_id = rep_nodes[c_ord % len(rep_nodes)]
                    tm = out_rows[dst][e_idx]
                    new_facs = tuple(sorted(rep_id if f == lc else f for f in tm.factors))
                    out_rows[dst][e_idx] = CircuitTerm(tm.sign, tm.mult, new_facs)

    # 4. output-isolation Dark-Motor Firewall: every motor output passes through a sensory-power-gated relay
    final_mot: list[int] = []
    if wrap_isolated_output_relays:
        for mc in mot_idx:
            relay = len(out_rows)
            out_rows.append([_t(1, 8, int(mc), int(power_coord))])
            final_mot.append(relay)
            isolated_output_relays += 1
    else:
        final_mot = [int(mc) for mc in mot_idx]

    stats = {
        "inserted_fanin_hubs": inserted_fanin_hubs,
        "inserted_fanout_repeaters": inserted_fanout_repeaters,
        "isolated_output_relays": isolated_output_relays,
    }
    return out_rows, final_mot, stats


def _emit_autonomous_frame_clock(
    b: _NonNegativeBuilder,
    *,
    u_auto_clock: int,
    u_frame_strobe: int,
    u_init: int,
    chain_len: int,
) -> dict[str, Any]:
    """Autonomous non-negative hysteretic relaxation frame clock (two-stage non-negative oscillator)."""
    L = max(8, int(chain_len))
    clk_chain = b.alloc(L, role="clock_chain")
    clk_keep = b.alloc(3, role="clock_keep")
    (clk_ref, clk_pulse, frame_tick) = b.alloc(3, role="clock_ctrl")
    clk_rst = [
        _t(0, 8, clk_ref),
        _t(0, 8, clk_ref, clk_ref),
        _t(0, 8, clk_ref, clk_ref, clk_ref),
        _t(0, 8, u_init),
        _t(0, 8, u_init, u_init),
    ]
    b.set_row(clk_chain[0], [_t(1, 2, u_auto_clock), *clk_rst], depth=1)
    for j in range(1, L):
        b.set_row(clk_chain[j], [_t(1, 8, clk_chain[j - 1], clk_chain[j - 1]), *clk_rst], depth=j + 1)
    b.set_row(clk_keep[0], [_t(1, 8, clk_chain[0], clk_chain[0]), _t(0, 8, u_init)], depth=2)
    b.set_row(clk_keep[1], [_t(1, 8, clk_keep[0], clk_keep[0]), _t(0, 8, u_init)], depth=3)
    b.set_row(clk_keep[2], [_t(1, 8, clk_keep[1], clk_keep[1]), _t(0, 8, u_init)], depth=4)
    c_end = clk_chain[-1]
    b.set_row(
        clk_pulse,
        [_t(1, 8, c_end, c_end), _t(0, 8, clk_ref), _t(0, 8, clk_ref, clk_ref), _t(0, 8, u_init)],
        depth=L + 1,
    )
    b.set_row(
        clk_ref,
        [_t(1, 8, c_end, c_end), _t(1, 8, clk_ref, clk_ref, clk_keep[2]), _t(0, 8, u_init)],
        depth=L + 1,
    )
    b.set_row(frame_tick, [_t(1, 8, u_frame_strobe), _t(1, 8, clk_pulse, clk_pulse)], depth=L + 2)
    return {
        "clk_chain": tuple(clk_chain),
        "clk_keep": tuple(clk_keep),
        "clk_ref": clk_ref,
        "clk_pulse": clk_pulse,
        "frame_tick": frame_tick,
        "period_substeps": L + 5,
    }


def _collect_ssa_bit_width_and_eval(
    ir: TheiaProgramIR,
    *,
    active_state_vars: set[str] | None = None,
    clone_aliases: Mapping[str, str] | None = None,
    constant_overrides: Mapping[str, Any] | None = None,
    use_robdd_folding: bool = False,
    max_latch_fanout: int = 8,
    min_clock_chain: int = 10,
    csr_name: str | None = None,
) -> tuple[TheiaCircuit, dict[str, Any]]:
    """Mode-A spatial non-negative lowerer (`TheiaProgramIR -> TheiaCircuit` + full symbol bindings)."""
    b = _NonNegativeBuilder()

    # Sensory control pins: u_power, u_init, u_auto_clock, u_frame_strobe
    (u_power, u_init, u_auto_clock, u_frame_strobe) = b.alloc(4, depth=0, role="sens_ctrl")
    sens_idx: list[int] = [u_power, u_init, u_auto_clock, u_frame_strobe]

    # Powered dual-rail constants: C0 = (high, 0), C1 = (0, high)
    (c_hi, c_lo) = b.alloc(2, depth=1, role="const")
    b.set_row(c_hi, [_t(1, 8, u_power, u_power)], depth=1)
    b.set_row(c_lo, [], depth=0)
    const0 = (c_hi, c_lo)
    const1 = (c_lo, c_hi)

    # Input sensory pins + clean dual-rail encoders (`in1 = u_in * u_pwr`, `in0 = u_pwr^2 shunted by u_in -> sharpened`)
    input_sens_pins: dict[str, tuple[int, ...]] = {}
    input_rails: dict[str, list[tuple[int, int]]] = {}
    for d in ir.input_decls:
        nb = d.vtype.total_bits()
        pins = b.alloc(nb, depth=0, role=f"sens_in:{d.name}")
        sens_idx.extend(pins)
        input_sens_pins[d.name] = tuple(pins)
        rails: list[tuple[int, int]] = []
        for p_c in pins:
            in1_raw, in0_raw, in0_clean, in1_clean = b.alloc(4, role=f"enc_in:{d.name}")
            b.set_row(in1_raw, [_t(1, 8, p_c, u_power)], depth=1)
            b.set_row(
                in0_raw,
                [_t(1, 8, u_power, u_power), _t(0, 8, p_c), _t(0, 8, p_c, p_c), _t(0, 8, p_c, p_c, p_c)],
                depth=1,
            )
            b.set_row(in1_clean, [_t(1, 8, in1_raw, in1_raw)], depth=2)
            b.set_row(
                in0_clean,
                [
                    _t(1, 8, in0_raw, in0_raw, in0_raw),
                    _t(0, 8, p_c),
                    _t(0, 8, p_c, p_c),
                    _t(0, 8, in1_raw),
                    _t(0, 8, in1_raw, in1_raw),
                ],
                depth=2,
            )
            # Final cubic restorer eliminates the ~0.004 residual cleanly to 0.0
            in0_sharp, in1_sharp = b.alloc(2, role=f"enc_in_sharp:{d.name}")
            b.set_row(in0_sharp, [_t(1, 8, in0_clean, in0_clean, in0_clean)], depth=3)
            b.set_row(in1_sharp, [_t(1, 8, in1_clean, in1_clean)], depth=3)
            rails.append((in0_sharp, in1_sharp))
        input_rails[d.name] = rails

    # Allocate state latches `(q0, q1)` for every active (non-eliminated, non-cloned) state variable
    aliases = dict(clone_aliases or {})
    const_ov = dict(constant_overrides or {})
    keep_set = {d.name for d in ir.state_decls} if active_state_vars is None else set(active_state_vars)
    state_rails: dict[str, list[tuple[int, int]]] = {}
    state_latch_coords: dict[str, list[tuple[int, int]]] = {}

    for d in ir.state_decls:
        if d.name in const_ov:
            cbits = d.vtype.to_bits(const_ov[d.name])
            state_rails[d.name] = [const1 if bt else const0 for bt in cbits]
            continue
        if d.name in aliases:
            continue
        if d.name not in keep_set:
            cbits = d.vtype.to_bits(d.init_value)
            state_rails[d.name] = [const1 if bt else const0 for bt in cbits]
            continue
        nb = d.vtype.total_bits()
        pairs: list[tuple[int, int]] = []
        for _ in range(nb):
            q0, q1 = b.alloc(2, depth=0, role=f"latch:{d.name}")
            pairs.append((q0, q1))
        state_rails[d.name] = pairs
        state_latch_coords[d.name] = pairs

    for alias_nm, target_nm in aliases.items():
        if target_nm in state_rails:
            state_rails[alias_nm] = list(state_rails[target_nm])

    # Lower SSA statements to bit-vectors of dual-rail pairs
    env_bits: dict[str, list[tuple[int, int]]] = {}
    env_types: dict[str, VarType] = {}
    for d in ir.state_decls:
        env_bits[f"state.{d.name}"] = list(state_rails[d.name])
        env_types[f"state.{d.name}"] = d.vtype
    for d in ir.input_decls:
        env_bits[f"input.{d.name}"] = list(input_rails[d.name])
        env_types[f"input.{d.name}"] = d.vtype

    def _resize_bits(bits: Sequence[tuple[int, int]], src_t: VarType, dst_t: VarType) -> list[tuple[int, int]]:
        w_dst = dst_t.total_bits()
        cur = list(bits)
        if len(cur) >= w_dst:
            return cur[:w_dst]
        pad = cur[-1] if src_t.kind == "int" else const0
        return cur + [pad] * (w_dst - len(cur))

    # When lowering a reduced CSR (`active_state_vars is not None`), fold compile-time constant
    # branches/tautologies and prune dead SSA statements outside the active backward cone!
    live_ssa_dsts: set[str] | None = None
    ssa_const_vals: dict[str, Any] = {}
    if active_state_vars is not None:
        for d in ir.state_decls:
            if d.name in const_ov:
                ssa_const_vals[f"state.{d.name}"] = d.vtype.normalize_value(const_ov[d.name])
            elif d.name not in aliases and d.name not in keep_set:
                ssa_const_vals[f"state.{d.name}"] = d.vtype.normalize_value(d.init_value)
        stmt_by_dst: dict[str, SSAStmt] = {}
        for st in ir.stmts:
            stmt_by_dst[st.dst] = st
            op_c, args_c, vt_c = st.op, st.args, st.vtype
            if op_c == "const":
                ssa_const_vals[st.dst] = vt_c.normalize_value(args_c[0])
            elif op_c == "cast" and args_c[0] in ssa_const_vals:
                ssa_const_vals[st.dst] = vt_c.normalize_value(ssa_const_vals[args_c[0]])
            elif op_c == "not" and args_c[0] in ssa_const_vals:
                ssa_const_vals[st.dst] = 0 if ssa_const_vals[args_c[0]] else 1
            elif op_c == "and":
                if (args_c[0] in ssa_const_vals and not ssa_const_vals[args_c[0]]) or (
                    args_c[1] in ssa_const_vals and not ssa_const_vals[args_c[1]]
                ):
                    ssa_const_vals[st.dst] = 0
                elif args_c[0] in ssa_const_vals and args_c[1] in ssa_const_vals:
                    ssa_const_vals[st.dst] = 1
            elif op_c == "or":
                if (args_c[0] in ssa_const_vals and ssa_const_vals[args_c[0]]) or (
                    args_c[1] in ssa_const_vals and ssa_const_vals[args_c[1]]
                ):
                    ssa_const_vals[st.dst] = 1
                elif args_c[0] in ssa_const_vals and args_c[1] in ssa_const_vals:
                    ssa_const_vals[st.dst] = 0
            elif op_c == "eq" and args_c[0] == args_c[1]:
                ssa_const_vals[st.dst] = 1
            elif op_c == "ne" and args_c[0] == args_c[1]:
                ssa_const_vals[st.dst] = 0
            elif op_c in ("eq", "ne") and args_c[0] in ssa_const_vals and args_c[1] in ssa_const_vals:
                eq_v = 1 if ssa_const_vals[args_c[0]] == ssa_const_vals[args_c[1]] else 0
                ssa_const_vals[st.dst] = eq_v if op_c == "eq" else (1 - eq_v)
            elif op_c == "select" and args_c[0] in ssa_const_vals:
                chosen_arg = args_c[1] if ssa_const_vals[args_c[0]] else args_c[2]
                if chosen_arg in ssa_const_vals:
                    ssa_const_vals[st.dst] = vt_c.normalize_value(ssa_const_vals[chosen_arg])

        nxt_m_tmp = dict(ir.next_state_map)
        out_m_tmp = dict(ir.output_map)
        roots = [nxt_m_tmp[d.name] for d in ir.state_decls if d.name in state_latch_coords] + [
            out_m_tmp[d.name] for d in ir.output_decls
        ]
        live_ssa_dsts = set()
        work_stk = list(roots)
        while work_stk:
            cur_s = work_stk.pop()
            if not isinstance(cur_s, str) or cur_s in live_ssa_dsts or cur_s not in stmt_by_dst:
                continue
            live_ssa_dsts.add(cur_s)
            if cur_s in ssa_const_vals:
                continue
            st_c = stmt_by_dst[cur_s]
            if st_c.op == "select" and st_c.args[0] in ssa_const_vals:
                taken = st_c.args[1] if ssa_const_vals[st_c.args[0]] else st_c.args[2]
                work_stk.append(taken)
            else:
                for a_x in st_c.args:
                    if isinstance(a_x, str):
                        work_stk.append(a_x)

    for st in ir.stmts:
        if live_ssa_dsts is not None and st.dst not in live_ssa_dsts:
            continue
        if live_ssa_dsts is not None and st.dst in ssa_const_vals:
            env_bits[st.dst] = [const1 if bt else const0 for bt in st.vtype.to_bits(ssa_const_vals[st.dst])]
            env_types[st.dst] = st.vtype
            continue
        if live_ssa_dsts is not None and st.op == "select" and st.args[0] in ssa_const_vals:
            chosen_nm = st.args[1] if ssa_const_vals[st.args[0]] else st.args[2]
            env_bits[st.dst] = _resize_bits(env_bits[chosen_nm], env_types[chosen_nm], st.vtype)
            env_types[st.dst] = st.vtype
            continue
        op = st.op
        args = st.args
        vt = st.vtype
        if op == "const":
            res_bits = [const1 if bt else const0 for bt in vt.to_bits(args[0])]
        elif op == "cast":
            res_bits = _resize_bits(env_bits[args[0]], env_types[args[0]], vt)
        elif op == "not":
            res_bits = [b.emit_not(env_bits[args[0]][0])]
        elif op == "bit_not":
            res_bits = [b.emit_not(r) for r in env_bits[args[0]]]
        elif op == "and":
            res_bits = [b.emit_and(env_bits[args[0]][0], env_bits[args[1]][0])]
        elif op == "or":
            res_bits = [b.emit_or(env_bits[args[0]][0], env_bits[args[1]][0])]
        elif op == "bit_and":
            res_bits = [b.emit_and(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "bit_or":
            res_bits = [b.emit_or(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "bit_xor":
            res_bits = [b.emit_xor(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "rshift_const":
            sh = int(args[1])
            src_b = env_bits[args[0]]
            pad = src_b[-1] if vt.kind == "int" else const0
            res_bits = list(src_b[sh:]) + [pad] * min(sh, len(src_b))
        elif op == "lshift_const":
            sh = int(args[1])
            src_b = env_bits[args[0]]
            res_bits = [const0] * min(sh, len(src_b)) + list(src_b[: max(0, len(src_b) - sh)])
        elif op == "add":
            res_bits, _ = b.emit_dual_rail_adder_subtractor(env_bits[args[0]], env_bits[args[1]], const0, const1, subtract=False)
        elif op == "sub":
            res_bits, _ = b.emit_dual_rail_adder_subtractor(env_bits[args[0]], env_bits[args[1]], const0, const1, subtract=True)
        elif op in ("eq", "ne"):
            eq_bits = [b.emit_not(b.emit_xor(x, y)) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
            eq_r = b.emit_and_tree(eq_bits, const1)
            res_bits = [eq_r if op == "eq" else b.emit_not(eq_r)]
        elif op in ("lt", "le", "gt", "ge"):
            # All 4 order comparisons reduce to `<` (`a < b`, `b < a`, or wire-swap NOT)
            lhs_nm, rhs_nm = (args[0], args[1]) if op in ("lt", "ge") else (args[1], args[0])
            a_b = env_bits[lhs_nm]
            b_b = env_bits[rhs_nm]
            op_t = env_types[lhs_nm]
            _, cout = b.emit_dual_rail_adder_subtractor(a_b, b_b, const0, const1, subtract=True)
            ult = b.emit_not(cout)  # unsigned a < b iff borrow = ~cout
            if op_t.kind == "int":
                # 2's-complement signed a < b: (a_sign & ~b_sign) | (~(a_sign ^ b_sign) & ult)
                a_s = a_b[-1]
                b_s = b_b[-1]
                a_neg_b_pos = b.emit_and(a_s, b.emit_not(b_s))
                same_sign = b.emit_not(b.emit_xor(a_s, b_s))
                lt_r = b.emit_or(a_neg_b_pos, b.emit_and(same_sign, ult))
            else:
                lt_r = ult
            res_bits = [b.emit_not(lt_r) if op in ("le", "ge") else lt_r]
        elif op == "select":
            sel_r = env_bits[args[0]][0]
            res_bits = [b.emit_mux(sel_r, t_r, f_r) for t_r, f_r in zip(env_bits[args[1]], env_bits[args[2]])]
        elif op == "array_get_const":
            arr_t = env_types[args[0]]
            eb = arr_t.elem_type.total_bits() if arr_t.elem_type is not None else 1
            idx_c = int(args[1])
            res_bits = list(env_bits[args[0]][idx_c * eb : (idx_c + 1) * eb])
        elif op == "array_set_const":
            arr_t = env_types[args[0]]
            eb = arr_t.elem_type.total_bits() if arr_t.elem_type is not None else 1
            idx_c = int(args[1])
            out_b = list(env_bits[args[0]])
            out_b[idx_c * eb : (idx_c + 1) * eb] = list(env_bits[args[2]])
            res_bits = out_b
        elif op == "array_get":
            arr_t = env_types[args[0]]
            eb = arr_t.elem_type.total_bits() if arr_t.elem_type is not None else 1
            arr_len = int(arr_t.width)
            idx_b = env_bits[args[1]]
            idx_w = len(idx_b)
            # Mux chain over 0..arr_len-1
            cur_elem = list(env_bits[args[0]][(arr_len - 1) * eb : arr_len * eb])
            for k_i in range(arr_len - 2, -1, -1):
                k_bits = [const1 if ((k_i >> bi) & 1) else const0 for bi in range(idx_w)]
                eq_k = b.emit_and_tree([b.emit_not(b.emit_xor(x, y)) for x, y in zip(idx_b, k_bits)], const1)
                elem_k = env_bits[args[0]][k_i * eb : (k_i + 1) * eb]
                cur_elem = [b.emit_mux(eq_k, ek, ce) for ek, ce in zip(elem_k, cur_elem)]
            res_bits = cur_elem
        elif op == "array_set":
            arr_t = env_types[args[0]]
            eb = arr_t.elem_type.total_bits() if arr_t.elem_type is not None else 1
            arr_len = int(arr_t.width)
            idx_b = env_bits[args[1]]
            idx_w = len(idx_b)
            val_b = env_bits[args[2]]
            out_b: list[tuple[int, int]] = []
            for k_i in range(arr_len):
                k_bits = [const1 if ((k_i >> bi) & 1) else const0 for bi in range(idx_w)]
                eq_k = b.emit_and_tree([b.emit_not(b.emit_xor(x, y)) for x, y in zip(idx_b, k_bits)], const1)
                old_k = env_bits[args[0]][k_i * eb : (k_i + 1) * eb]
                out_b.extend(b.emit_mux(eq_k, vk, ok) for vk, ok in zip(val_b, old_k))
            res_bits = out_b
        else:
            theia_check(False, REFUSAL_INVALID_SCHEMA, f"Cannot lower unknown SSA op '{op}'")
            res_bits = []
        env_bits[st.dst] = res_bits
        env_types[st.dst] = vt

    # Optional Stage-3 Pass 3.2 canonical ROBDD folding of next-state & output bit functions (when total
    # active state+input bits <= 8 -> compiles directly through Bryant canonical ROBDDs!)
    robdd_folded_bits = 0
    robdd_node_count = 0
    active_state_order = [d for d in ir.state_decls if d.name in state_latch_coords]
    total_prim_bits = sum(d.vtype.total_bits() for d in active_state_order) + sum(d.vtype.total_bits() for d in ir.input_decls)

    nxt_state_bits: dict[str, list[tuple[int, int]]] = {}
    out_bits_map: dict[str, list[tuple[int, int]]] = {}

    if use_robdd_folding and 1 <= total_prim_bits <= 8:
        # Build flat primary bit list (active states + inputs) and fold EVERY next-state & output bit via Bryant ROBDD!
        prim_rails: list[tuple[int, int]] = []
        for d in active_state_order:
            prim_rails.extend(state_latch_coords[d.name])
        for d in ir.input_decls:
            prim_rails.extend(input_rails[d.name])

        def _unpack_prim(bits_tup: tuple[int, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
            off = 0
            st_d = ir.default_state()
            for nm_c, val_c in const_ov.items():
                st_d[nm_c] = ir.state_by_name()[nm_c].vtype.normalize_value(val_c)
            for d in active_state_order:
                w = d.vtype.total_bits()
                st_d[d.name] = d.vtype.from_bits(bits_tup[off : off + w])
                off += w
            for al_nm, tg_nm in aliases.items():
                if tg_nm in st_d:
                    st_d[al_nm] = st_d[tg_nm]
            in_d: dict[str, Any] = {}
            for d in ir.input_decls:
                w = d.vtype.total_bits()
                in_d[d.name] = d.vtype.from_bits(bits_tup[off : off + w])
                off += w
            return st_d, in_d

        # Evaluate truth table once across all 2^total_prim_bits combinations
        table_cache: dict[tuple[int, ...], tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]] = {}
        n_rows_tt = 1 << total_prim_bits
        for mask in range(n_rows_tt):
            bt = tuple((mask >> k) & 1 for k in range(total_prim_bits))
            sd, ind = _unpack_prim(bt)
            ns_d, out_d = eval_program_ir_step(ir, sd, ind)
            table_cache[bt] = (
                {d.name: d.vtype.to_bits(ns_d[d.name]) for d in active_state_order},
                {d.name: d.vtype.to_bits(out_d[d.name]) for d in ir.output_decls},
            )

        # Fresh clean builder with ONLY primary pins, constants, input encoders, and active latches (all raw dead combinational gates dropped!)
        b_opt = _NonNegativeBuilder()
        (u_power, u_init, u_auto_clock, u_frame_strobe) = b_opt.alloc(4, depth=0, role="sens_ctrl")
        sens_idx = [u_power, u_init, u_auto_clock, u_frame_strobe]
        (c_hi, c_lo) = b_opt.alloc(2, depth=1, role="const")
        b_opt.set_row(c_hi, [_t(1, 8, u_power, u_power)], depth=1)
        b_opt.set_row(c_lo, [], depth=0)
        const0 = (c_hi, c_lo)
        const1 = (c_lo, c_hi)

        input_sens_pins = {}
        input_rails = {}
        for d in ir.input_decls:
            nb = d.vtype.total_bits()
            pins = b_opt.alloc(nb, depth=0, role=f"sens_in:{d.name}")
            sens_idx.extend(pins)
            input_sens_pins[d.name] = tuple(pins)
            rails = []
            for p_c in pins:
                in1_raw, in0_raw, in0_clean, in1_clean = b_opt.alloc(4, role=f"enc_in:{d.name}")
                b_opt.set_row(in1_raw, [_t(1, 8, p_c, u_power)], depth=1)
                b_opt.set_row(
                    in0_raw,
                    [_t(1, 8, u_power, u_power), _t(0, 8, p_c), _t(0, 8, p_c, p_c), _t(0, 8, p_c, p_c, p_c)],
                    depth=1,
                )
                b_opt.set_row(in1_clean, [_t(1, 8, in1_raw, in1_raw)], depth=2)
                b_opt.set_row(
                    in0_clean,
                    [
                        _t(1, 8, in0_raw, in0_raw, in0_raw),
                        _t(0, 8, p_c),
                        _t(0, 8, p_c, p_c),
                        _t(0, 8, in1_raw),
                        _t(0, 8, in1_raw, in1_raw),
                    ],
                    depth=2,
                )
                in0_sharp, in1_sharp = b_opt.alloc(2, role=f"enc_in_sharp:{d.name}")
                b_opt.set_row(in0_sharp, [_t(1, 8, in0_clean, in0_clean, in0_clean)], depth=3)
                b_opt.set_row(in1_sharp, [_t(1, 8, in1_clean, in1_clean)], depth=3)
                rails.append((in0_sharp, in1_sharp))
            input_rails[d.name] = rails

        state_latch_coords = {}
        state_rails = {}
        for d in active_state_order:
            pairs = [tuple(b_opt.alloc(2, depth=0, role=f"latch:{d.name}")) for _ in range(d.vtype.total_bits())]
            state_latch_coords[d.name] = [(p[0], p[1]) for p in pairs]
            state_rails[d.name] = [(p[0], p[1]) for p in pairs]

        prim_rails = []
        for d in active_state_order:
            prim_rails.extend(state_latch_coords[d.name])
        for d in ir.input_decls:
            prim_rails.extend(input_rails[d.name])

        b = b_opt
        for d in active_state_order:
            nb = d.vtype.total_bits()
            ns_r: list[tuple[int, int]] = []
            for bi in range(nb):
                bdd = compile_truth_table_to_robdd(
                    total_prim_bits,
                    lambda bt, _nm=d.name, _bi=bi: table_cache[bt][0][_nm][_bi],
                )
                robdd_folded_bits += 1
                robdd_node_count += len(bdd.nodes)
                ns_r.append(b.emit_robdd_dual_rail(bdd, prim_rails, const0, const1))
            nxt_state_bits[d.name] = ns_r
        for d in ir.output_decls:
            nb = d.vtype.total_bits()
            out_r: list[tuple[int, int]] = []
            for bi in range(nb):
                bdd = compile_truth_table_to_robdd(
                    total_prim_bits,
                    lambda bt, _nm=d.name, _bi=bi: table_cache[bt][1][_nm][_bi],
                )
                robdd_folded_bits += 1
                robdd_node_count += len(bdd.nodes)
                out_r.append(b.emit_robdd_dual_rail(bdd, prim_rails, const0, const1))
            out_bits_map[d.name] = out_r
    elif use_robdd_folding and total_prim_bits > 8:
        # Scale-free shared Symbolic ROBDD DAG folding (`total_prim_bits > 8`, `0` truth-table enumeration!)
        compile_ir_to_symbolic_bdd = _theia_core.compile_ir_to_symbolic_bdd

        sym_f = compile_ir_to_symbolic_bdd(ir)
        mgr_f = sym_f.mgr
        active_names_set = {d.name for d in active_state_order}
        fixed_bit_map: dict[int, int] = {}
        clone_subst_map: dict[int, int] = {}
        for d in ir.state_decls:
            if d.name in active_names_set:
                continue
            if d.name in aliases and aliases[d.name] in active_names_set:
                tgt_vs = sym_f.state_s_vars[aliases[d.name]]
                for sv_src, sv_tgt in zip(sym_f.state_s_vars[d.name], tgt_vs):
                    clone_subst_map[sv_src] = mgr_f.var(sv_tgt)
            else:
                c_val = const_ov.get(d.name, d.init_value)
                for sv_c, bt_c in zip(sym_f.state_s_vars[d.name], d.vtype.to_bits(c_val)):
                    fixed_bit_map[sv_c] = int(bt_c)

        def _proj_root(raw_nid: int) -> int:
            r1 = mgr_f.restrict(raw_nid, fixed_bit_map) if fixed_bit_map else raw_nid
            return mgr_f.compose(r1, clone_subst_map) if clone_subst_map else r1

        proj_ns: dict[str, list[int]] = {
            d.name: [_proj_root(nid) for nid in sym_f.next_state_bdds[d.name]] for d in active_state_order
        }
        proj_out: dict[str, list[int]] = {
            d.name: [_proj_root(nid) for nid in sym_f.output_bdds[d.name]] for d in ir.output_decls
        }
        # Count unique shared internal ROBDD nodes across all projected roots
        shared_seen: set[int] = set()
        stk_dag = [nid for lst in list(proj_ns.values()) + list(proj_out.values()) for nid in lst if nid not in (0, 1)]
        while stk_dag:
            cn = stk_dag.pop()
            if cn in shared_seen or cn in (0, 1):
                continue
            shared_seen.add(cn)
            stk_dag.append(mgr_f._lo[cn])
            stk_dag.append(mgr_f._hi[cn])

        if len(shared_seen) <= 2048:
            b_opt = _NonNegativeBuilder()
            (u_power, u_init, u_auto_clock, u_frame_strobe) = b_opt.alloc(4, depth=0, role="sens_ctrl")
            sens_idx = [u_power, u_init, u_auto_clock, u_frame_strobe]
            (c_hi, c_lo) = b_opt.alloc(2, depth=1, role="const")
            b_opt.set_row(c_hi, [_t(1, 8, u_power, u_power)], depth=1)
            b_opt.set_row(c_lo, [], depth=0)
            const0 = (c_hi, c_lo)
            const1 = (c_lo, c_hi)

            input_sens_pins = {}
            input_rails = {}
            for d in ir.input_decls:
                nb = d.vtype.total_bits()
                pins = b_opt.alloc(nb, depth=0, role=f"sens_in:{d.name}")
                sens_idx.extend(pins)
                input_sens_pins[d.name] = tuple(pins)
                rails = []
                for p_c in pins:
                    in1_raw, in0_raw, in0_clean, in1_clean = b_opt.alloc(4, role=f"enc_in:{d.name}")
                    b_opt.set_row(in1_raw, [_t(1, 8, p_c, u_power)], depth=1)
                    b_opt.set_row(
                        in0_raw,
                        [_t(1, 8, u_power, u_power), _t(0, 8, p_c), _t(0, 8, p_c, p_c), _t(0, 8, p_c, p_c, p_c)],
                        depth=1,
                    )
                    b_opt.set_row(in1_clean, [_t(1, 8, in1_raw, in1_raw)], depth=2)
                    b_opt.set_row(
                        in0_clean,
                        [
                            _t(1, 8, in0_raw, in0_raw, in0_raw),
                            _t(0, 8, p_c),
                            _t(0, 8, p_c, p_c),
                            _t(0, 8, in1_raw),
                            _t(0, 8, in1_raw, in1_raw),
                        ],
                        depth=2,
                    )
                    in0_sharp, in1_sharp = b_opt.alloc(2, role=f"enc_in_sharp:{d.name}")
                    b_opt.set_row(in0_sharp, [_t(1, 8, in0_clean, in0_clean, in0_clean)], depth=3)
                    b_opt.set_row(in1_sharp, [_t(1, 8, in1_clean, in1_clean)], depth=3)
                    rails.append((in0_sharp, in1_sharp))
                input_rails[d.name] = rails

            state_latch_coords = {}
            state_rails = {}
            for d in active_state_order:
                pairs = [tuple(b_opt.alloc(2, depth=0, role=f"latch:{d.name}")) for _ in range(d.vtype.total_bits())]
                state_latch_coords[d.name] = [(p[0], p[1]) for p in pairs]
                state_rails[d.name] = [(p[0], p[1]) for p in pairs]

            bdd_var_rail: dict[int, tuple[int, int]] = {}
            for d in ir.input_decls:
                for uv, rl in zip(sym_f.input_bit_vars[d.name], input_rails[d.name]):
                    bdd_var_rail[uv] = rl
            for d in active_state_order:
                for sv, rl in zip(sym_f.state_s_vars[d.name], state_latch_coords[d.name]):
                    bdd_var_rail[sv] = rl

            shared_memo: dict[int, tuple[int, int]] = {0: const0, 1: const1}

            def _lower_sym_node(nid: int) -> tuple[int, int]:
                if nid in shared_memo:
                    return shared_memo[nid]
                vr = bdd_var_rail[mgr_f._var[nid]]
                lo_r = _lower_sym_node(mgr_f._lo[nid])
                hi_r = _lower_sym_node(mgr_f._hi[nid])
                res = lo_r if lo_r == hi_r else b_opt.emit_mux(vr, hi_r, lo_r)
                shared_memo[nid] = res
                return res

            b = b_opt
            robdd_node_count = len(shared_seen)
            for d in active_state_order:
                nxt_state_bits[d.name] = [_lower_sym_node(nid) for nid in proj_ns[d.name]]
                robdd_folded_bits += len(proj_ns[d.name])
            for d in ir.output_decls:
                out_bits_map[d.name] = [_lower_sym_node(nid) for nid in proj_out[d.name]]
                robdd_folded_bits += len(proj_out[d.name])
        else:
            nxt_map = dict(ir.next_state_map)
            out_map = dict(ir.output_map)
            for d in active_state_order:
                nxt_state_bits[d.name] = list(env_bits[nxt_map[d.name]])
            for d in ir.output_decls:
                out_bits_map[d.name] = list(env_bits[out_map[d.name]])
    else:
        nxt_map = dict(ir.next_state_map)
        out_map = dict(ir.output_map)
        for d in active_state_order:
            nxt_state_bits[d.name] = list(env_bits[nxt_map[d.name]])
        for d in ir.output_decls:
            out_bits_map[d.name] = list(env_bits[out_map[d.name]])

    # Compute exact combinational settling depth and emit the autonomous non-negative frame clock
    max_comb_depth = 3
    for pairs in list(nxt_state_bits.values()) + list(out_bits_map.values()):
        for r0, r1 in pairs:
            max_comb_depth = max(max_comb_depth, b.depths[r0], b.depths[r1])
    clk_info = _emit_autonomous_frame_clock(
        b,
        u_auto_clock=u_auto_clock,
        u_frame_strobe=u_frame_strobe,
        u_init=u_init,
        chain_len=max(int(min_clock_chain), max_comb_depth + 4),
    )
    frame_tick = int(clk_info["frame_tick"])

    # Wire every active state latch `(q0, q1)` with 2-substep directional handover relays
    for d in active_state_order:
        init_bits = d.vtype.to_bits(d.init_value)
        for bi, ((q0, q1), (n0, n1)) in enumerate(zip(state_latch_coords[d.name], nxt_state_bits[d.name])):
            tr0_s0, tr0_s1, tr1_s0, tr1_s1 = b.alloc(4, role=f"handover:{d.name}:{bi}")
            b.set_row(tr0_s0, [_t(1, 8, n0, frame_tick), _t(0, 8, n1)])
            b.set_row(tr0_s1, [_t(1, 8, tr0_s0, tr0_s0)])
            b.set_row(tr1_s0, [_t(1, 8, n1, frame_tick), _t(0, 8, n0)])
            b.set_row(tr1_s1, [_t(1, 8, tr1_s0, tr1_s0)])

            init_is_one = bool(init_bits[bi])
            q0_terms = [
                _t(1, 8, q0, q0),
                _t(1, 8, tr0_s0),
                _t(1, 8, tr0_s1),
                _t(0, 8, tr1_s0),
                _t(0, 8, tr1_s0, tr1_s0),
                _t(0, 8, tr1_s1),
                _t(0, 8, tr1_s1, tr1_s1),
            ]
            q1_terms = [
                _t(1, 8, q1, q1),
                _t(1, 8, tr1_s0),
                _t(1, 8, tr1_s1),
                _t(0, 8, tr0_s0),
                _t(0, 8, tr0_s0, tr0_s0),
                _t(0, 8, tr0_s1),
                _t(0, 8, tr0_s1, tr0_s1),
            ]
            if init_is_one:
                q1_terms.append(_t(1, 8, u_init))
                q0_terms.extend([_t(0, 8, u_init), _t(0, 8, u_init, u_init)])
            else:
                q0_terms.append(_t(1, 8, u_init))
                q1_terms.extend([_t(0, 8, u_init), _t(0, 8, u_init, u_init)])
            b.set_row(q0, q0_terms, depth=0)
            b.set_row(q1, q1_terms, depth=0)

    # Collect raw observable motor outputs (1-rail high bits for each output field)
    raw_mot_coords: list[int] = []
    out_mot_slices: dict[str, tuple[int, int]] = {}
    for d in ir.output_decls:
        start_m = len(raw_mot_coords)
        for _r0, r1 in out_bits_map[d.name]:
            raw_mot_coords.append(int(r1))
        out_mot_slices[d.name] = (start_m, len(raw_mot_coords))

    # Stage-4 Legalizer: fan-in/weight cap fan-in balancing, verified latch fan-out repeaters, and output-isolation dark-motor relays!
    leg_rows, final_mot_idx, leg_stats = legalize_nonnegative_rows(
        b.rows,
        sens_idx,
        raw_mot_coords,
        power_coord=u_power,
        max_deg_in=MAX_DEG_IN,
        max_mult=MAX_TUPLE_MULT,
        max_latch_fanout=max_latch_fanout,
        wrap_isolated_output_relays=True,
    )

    csr = build_csr_from_incoming(
        len(leg_rows),
        [[(tm.sign, tm.mult, tm.factors) for tm in row] for row in leg_rows],
        sens_idx=sens_idx,
        mot_idx=final_mot_idx,
        name=csr_name or f"{ir.name}_one_law",
    )

    output_motor_coords: dict[str, tuple[int, ...]] = {
        nm: tuple(final_mot_idx[lo:hi]) for nm, (lo, hi) in out_mot_slices.items()
    }
    extra_leg_depth = (2 if leg_stats["inserted_fanin_hubs"] > 0 else 0) + (2 if leg_stats["inserted_fanout_repeaters"] > 0 else 0)
    eff_comb_depth = max_comb_depth + extra_leg_depth
    meta: dict[str, Any] = {
        "u_power": u_power,
        "u_init": u_init,
        "u_auto_clock": u_auto_clock,
        "u_frame_strobe": u_frame_strobe,
        "sens_pos": {int(c): i for i, c in enumerate(sens_idx)},
        "input_sens_pins": input_sens_pins,
        "input_rails": {k: tuple(v) for k, v in input_rails.items()},
        "state_latch_coords": {k: tuple(v) for k, v in state_latch_coords.items()},
        "output_motor_coords": output_motor_coords,
        "clock": clk_info,
        "comb_depth": eff_comb_depth,
        "frame_period_substeps": int(clk_info["period_substeps"]),
        "legalizer_stats": leg_stats,
        "robdd_folded_bits": robdd_folded_bits,
        "robdd_node_count": robdd_node_count,
    }
    return csr, meta


def lower_ir_to_mode_a_csr(
    ir: TheiaProgramIR,
    *,
    active_state_vars: set[str] | None = None,
    clone_aliases: Mapping[str, str] | None = None,
    constant_overrides: Mapping[str, Any] | None = None,
    use_robdd_folding: bool = False,
    max_latch_fanout: int = 8,
    csr_name: str | None = None,
) -> tuple[TheiaCircuit, dict[str, Any]]:
    """Lower `TheiaProgramIR` into a Stage-4 legalized pure non-negative Mode-A `TheiaCircuit`."""
    return _collect_ssa_bit_width_and_eval(
        ir,
        active_state_vars=active_state_vars,
        clone_aliases=clone_aliases,
        constant_overrides=constant_overrides,
        use_robdd_folding=use_robdd_folding,
        max_latch_fanout=max_latch_fanout,
        csr_name=csr_name,
    )


def _build_program_u_sens_f32(
    ir: TheiaProgramIR,
    meta: Mapping[str, Any],
    inputs: Mapping[str, Any],
    *,
    power: float = 3.0,
    init_pulse: float = 0.0,
    auto_clock: float = 0.0,
    strobe: float = 0.0,
) -> np.ndarray:
    sens_pos: Mapping[int, int] = meta["sens_pos"]
    u = np.zeros(len(sens_pos), dtype=F32)
    u[sens_pos[int(meta["u_power"])]] = F32(power)
    u[sens_pos[int(meta["u_init"])]] = F32(init_pulse)
    u[sens_pos[int(meta["u_auto_clock"])]] = F32(auto_clock)
    u[sens_pos[int(meta["u_frame_strobe"])]] = F32(strobe)
    in_pins: Mapping[str, Sequence[int]] = meta["input_sens_pins"]
    for d in ir.input_decls:
        val = inputs.get(d.name, d.init_value)
        bits = d.vtype.to_bits(val)
        for p_c, bt in zip(in_pins[d.name], bits):
            u[sens_pos[int(p_c)]] = F32(3.0 if bt else 0.0)
    return u


def decode_compiled_outputs(ir: TheiaProgramIR, meta: Mapping[str, Any], z: Sequence[float] | np.ndarray) -> dict[str, Any]:
    out_coords: Mapping[str, Sequence[int]] = meta["output_motor_coords"]
    out: dict[str, Any] = {}
    for d in ir.output_decls:
        bits = [1 if float(z[int(c)]) >= LOGIC_HIGH_THR else 0 for c in out_coords[d.name]]
        out[d.name] = d.vtype.from_bits(bits)
    return out


def decode_compiled_state(ir: TheiaProgramIR, meta: Mapping[str, Any], z: Sequence[float] | np.ndarray) -> dict[str, Any]:
    latches: Mapping[str, Sequence[tuple[int, int]]] = meta["state_latch_coords"]
    st: dict[str, Any] = {}
    for d in ir.state_decls:
        if d.name not in latches:
            continue
        bits = [1 if float(z[int(q1)]) >= float(z[int(q0)]) else 0 for q0, q1 in latches[d.name]]
        st[d.name] = d.vtype.from_bits(bits)
    return st


def run_compiled_program_trace_f32(
    ir: TheiaProgramIR,
    csr: TheiaCircuit,
    meta: Mapping[str, Any],
    input_seq: Sequence[Mapping[str, Any]],
    *,
    use_autonomous_clock: bool = False,
) -> dict[str, Any]:
    """Execute a compiled Mode-A `TheiaCircuit` across `input_seq` via canonical `recon_step_f32`."""
    z = np.zeros(csr.n_coords, dtype=F32)
    u_init = _build_program_u_sens_f32(ir, meta, ir.default_inputs(), power=3.0, init_pulse=3.0)
    for _ in range(4):
        z = recon_step_f32(csr, z, u_init)["z_recon"]

    settle_steps = int(meta["comb_depth"]) + 3
    period = int(meta["frame_period_substeps"])
    clk_pulse_c = int(meta["clock"]["clk_pulse"])
    outputs_trace: list[dict[str, Any]] = []
    states_trace: list[dict[str, Any]] = []
    z_history: list[np.ndarray] = [z.copy()]
    u_history: list[np.ndarray] = []

    for inp in input_seq:
        if use_autonomous_clock:
            u_auto = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=3.0, strobe=0.0)
            tick_seen = False
            post_tick = 0
            out_snap: dict[str, Any] | None = None
            for _ in range(period + 8):
                z = recon_step_f32(csr, z, u_auto)["z_recon"]
                u_history.append(u_auto)
                z_history.append(z.copy())
                if not tick_seen and float(z[clk_pulse_c]) >= LOGIC_HIGH_THR:
                    out_snap = decode_compiled_outputs(ir, meta, z)
                    tick_seen = True
                    post_tick = 0
                elif tick_seen:
                    post_tick += 1
                    if post_tick >= 4:
                        break
            theia_check(tick_seen and out_snap is not None, "P1-AUTOCLOCK-TIMEOUT", "Autonomous clock failed to emit frame tick")
            outputs_trace.append(out_snap if out_snap is not None else decode_compiled_outputs(ir, meta, z))
            states_trace.append(decode_compiled_state(ir, meta, z))
        else:
            u_idle = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=0.0, strobe=0.0)
            u_strb = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=0.0, strobe=3.0)
            for _ in range(settle_steps):
                z = recon_step_f32(csr, z, u_idle)["z_recon"]
                u_history.append(u_idle)
                z_history.append(z.copy())
            # Capture outputs settled for (state_t, input_t) right before advancing latches!
            outputs_trace.append(decode_compiled_outputs(ir, meta, z))
            z = recon_step_f32(csr, z, u_strb)["z_recon"]
            u_history.append(u_strb)
            z_history.append(z.copy())
            for _ in range(4):
                z = recon_step_f32(csr, z, u_idle)["z_recon"]
                u_history.append(u_idle)
                z_history.append(z.copy())
            states_trace.append(decode_compiled_state(ir, meta, z))

    return {
        "outputs_trace": outputs_trace,
        "states_trace": states_trace,
        "z_history": z_history,
        "u_history": u_history,
        "z_final": z,
    }


def run_compiled_program_trace_exact(
    ir: TheiaProgramIR,
    csr: TheiaCircuit,
    meta: Mapping[str, Any],
    input_seq: Sequence[Mapping[str, Any]],
    *,
    exact_window_steps: int = 3,
) -> dict[str, Any]:
    """Execute a compiled Mode-A `TheiaCircuit` across `input_seq` with residual-0 exact `Fraction`
    `recon_step_exact` verification at every frame readout & handover transition window (`0` fan residual).
    """
    inc = csr_to_exact_incoming(csr)
    sens_list = csr.sens_idx.tolist()
    max_fan_res = Fraction(0, 1)
    max_f32_vs_exact_err = 0.0
    n_exact_steps = 0

    def _u_full_ex(u_f32: np.ndarray) -> list[Fraction]:
        uf = [Fraction(0, 1)] * csr.n_coords
        for pos, sc in enumerate(sens_list):
            raw_v = u_f32[pos]
            theia_check(not isinstance(raw_v, (bool, np.bool_)), "EXACT-U-BOOL", f"u_f32[{pos}] cannot be bool")
            v = float(raw_v)
            theia_check(math.isfinite(v), "EXACT-U-FINITE", f"u_f32[{pos}] must be finite, got {raw_v!r}")
            if v != 0.0:
                uf[int(sc)] = Fraction(*v.as_integer_ratio())
        return uf

    def _exact_check_step(z_f32: np.ndarray, u_f32: np.ndarray) -> np.ndarray:
        nonlocal max_fan_res, max_f32_vs_exact_err, n_exact_steps
        z_ex = [Fraction.from_float(float(v)) for v in z_f32.tolist()]
        u_ex = _u_full_ex(u_f32)
        step_ex = recon_step_exact(inc, z_ex, u_ex)
        z_nxt_f32 = recon_step_f32(csr, z_f32, u_f32)["z_recon"]
        max_fan_res = max(max_fan_res, step_ex["max_abs_balance_residual"])
        err = max(abs(float(step_ex["z_recon"][i]) - float(z_nxt_f32[i])) for i in range(csr.n_coords))
        max_f32_vs_exact_err = max(max_f32_vs_exact_err, err)
        n_exact_steps += 1
        return z_nxt_f32

    z = np.zeros(csr.n_coords, dtype=F32)
    u_init = _build_program_u_sens_f32(ir, meta, ir.default_inputs(), power=3.0, init_pulse=3.0)
    for k_i in range(4):
        z = _exact_check_step(z, u_init) if k_i < 2 else recon_step_f32(csr, z, u_init)["z_recon"]

    settle_steps = int(meta["comb_depth"]) + 3
    outputs_trace: list[dict[str, Any]] = []
    states_trace: list[dict[str, Any]] = []
    for inp in input_seq:
        u_idle = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=0.0, strobe=0.0)
        u_strb = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=0.0, strobe=3.0)
        for s_k in range(settle_steps):
            if s_k == settle_steps - 1:
                z = _exact_check_step(z, u_idle)
            else:
                z = recon_step_f32(csr, z, u_idle)["z_recon"]
        outputs_trace.append(decode_compiled_outputs(ir, meta, z))
        z = _exact_check_step(z, u_strb)
        for s_p in range(4):
            if s_p < int(exact_window_steps):
                z = _exact_check_step(z, u_idle)
            else:
                z = recon_step_f32(csr, z, u_idle)["z_recon"]
        states_trace.append(decode_compiled_state(ir, meta, z))

    return {
        "outputs_trace": outputs_trace,
        "states_trace": states_trace,
        "max_abs_balance_residual": max_fan_res,
        "max_f32_vs_exact_err": max_f32_vs_exact_err,
        "n_exact_steps": n_exact_steps,
    }


# =============================================================================


def _enumerate_input_domain(ir: TheiaProgramIR, *, max_inputs: int = 64) -> list[dict[str, Any]]:
    """Enumerate all bounded input combinations (up to `max_inputs`, deterministic stride if larger)."""
    if not ir.input_decls:
        return [{}]
    domains: list[tuple[str, list[Any]]] = []
    total = 1
    for d in ir.input_decls:
        vt = d.vtype
        if vt.kind == "bool":
            vals = [0, 1]
        elif vt.kind == "enum":
            vals = list(range(int(vt.width)))
        elif vt.kind == "uint":
            vals = list(range(1 << int(vt.width)))
        elif vt.kind == "int":
            half = 1 << (int(vt.width) - 1)
            vals = list(range(-half, half))
        else:
            vals = [d.vtype.normalize_value(d.init_value)]
        domains.append((d.name, vals))
        total *= len(vals)

    out: list[dict[str, Any]] = []
    if total <= max_inputs:
        def _rec(idx: int, cur: dict[str, Any]) -> None:
            if idx == len(domains):
                out.append(dict(cur))
                return
            nm, vs = domains[idx]
            for v in vs:
                cur[nm] = v
                _rec(idx + 1, cur)
        _rec(0, {})
        return out

    # Deterministic structured sample covering boundary + init + per-field sweeps
    base = ir.default_inputs()
    out.append(dict(base))
    for nm, vs in domains:
        for v in vs[: max(2, max_inputs // max(1, len(domains)))]:
            cand = dict(base)
            cand[nm] = v
            if cand not in out:
                out.append(cand)
            if len(out) >= max_inputs:
                break
        if len(out) >= max_inputs:
            break
    return out


def _state_key(ir: TheiaProgramIR, st: Mapping[str, Any], var_names: Sequence[str] | None = None) -> tuple[Any, ...]:
    names = [d.name for d in ir.state_decls] if var_names is None else list(var_names)
    return tuple(st[nm] for nm in names)


def _out_key(ir: TheiaProgramIR, out: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(out[d.name] for d in ir.output_decls)


def _explore_reachable_states_with_status(
    ir: TheiaProgramIR,
    input_domain: Sequence[dict[str, Any]],
    *,
    max_states: int = 2048,
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], list[dict[str, Any]]], bool]:
    """BFS reachable micro-states from `ir.default_state()`, also reporting whether `max_states` truncated."""
    init_st = ir.default_state()
    k0 = _state_key(ir, init_st)
    seen: dict[tuple[Any, ...], dict[str, Any]] = {k0: init_st}
    traces: dict[tuple[Any, ...], list[dict[str, Any]]] = {k0: []}
    queue: list[tuple[Any, ...]] = [k0]
    head = 0
    truncated = False
    cap = max(1, int(max_states))
    while head < len(queue):
        cur_k = queue[head]
        head += 1
        cur_st = seen[cur_k]
        cur_tr = traces[cur_k]
        for inp in input_domain:
            nxt_st, _ = eval_program_ir_step(ir, cur_st, inp)
            nk = _state_key(ir, nxt_st)
            if nk not in seen:
                if len(seen) >= cap:
                    truncated = True
                    break
                seen[nk] = nxt_st
                traces[nk] = [*cur_tr, inp]
                queue.append(nk)
        if truncated:
            break
    return list(seen.values()), traces, truncated


def _explore_reachable_states(
    ir: TheiaProgramIR,
    input_domain: Sequence[dict[str, Any]],
    *,
    max_states: int = 2048,
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], list[dict[str, Any]]]]:
    """BFS reachable micro-states from `ir.default_state()`, storing shortest reaching input trace."""
    states, traces, _ = _explore_reachable_states_with_status(ir, input_domain, max_states=max_states)
    return states, traces


def _find_distinguishing_witness(
    ir: TheiaProgramIR,
    s1: Mapping[str, Any],
    s2: Mapping[str, Any],
    input_domain: Sequence[dict[str, Any]],
    *,
    max_horizon: int = 6,
    step_cache: dict[tuple[tuple[Any, ...], int], tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]]] | None = None,
) -> tuple[tuple[dict[str, Any], ...], int, str, Any, Any] | None:
    """BFS shortest finite input sequence `ws` where `obs(run(s1, ws)) != obs(run(s2, ws))`."""
    out_names = [d.name for d in ir.output_decls]
    cache = step_cache if step_cache is not None else {}

    def _eval_cached(st: dict[str, Any], sk: tuple[Any, ...], inp_idx: int) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]]:
        ck = (sk, inp_idx)
        hit = cache.get(ck)
        if hit is not None:
            return hit
        ns, out = eval_program_ir_step(ir, st, input_domain[inp_idx])
        nk = _state_key(ir, ns)
        res = (ns, nk, out)
        cache[ck] = res
        return res

    sk1_0 = _state_key(ir, s1)
    sk2_0 = _state_key(ir, s2)
    if sk1_0 == sk2_0:
        return None
    visited_pairs: set[tuple[tuple[Any, ...], tuple[Any, ...]]] = {(sk1_0, sk2_0)}
    frontier: list[tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, ...], tuple[dict[str, Any], ...]]] = [
        (dict(s1), sk1_0, dict(s2), sk2_0, ())
    ]

    for depth in range(1, int(max_horizon) + 1):
        next_frontier: list[tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, ...], tuple[dict[str, Any], ...]]] = []
        for cur1, k1, cur2, k2, path in frontier:
            for inp_idx, inp in enumerate(input_domain):
                n1, nk1, o1 = _eval_cached(cur1, k1, inp_idx)
                n2, nk2, o2 = _eval_cached(cur2, k2, inp_idx)
                new_path = (*path, inp)
                for onm in out_names:
                    if o1[onm] != o2[onm]:
                        return new_path, depth, onm, o1[onm], o2[onm]
                pk = (nk1, nk2)
                if pk not in visited_pairs and nk1 != nk2:
                    visited_pairs.add(pk)
                    next_frontier.append((n1, nk1, n2, nk2, new_path))
                    if len(next_frontier) >= 256:
                        break
            if len(next_frontier) >= 256:
                break
        frontier = next_frontier
        if not frontier:
            break
    return None


def _compute_mealy_bisimulation_classes(
    ir: TheiaProgramIR,
    states: Sequence[dict[str, Any]],
    input_domain: Sequence[dict[str, Any]],
    *,
    step_cache: dict[tuple[tuple[Any, ...], int], tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]]] | None = None,
) -> dict[tuple[Any, ...], int]:
    """Exact Moore/Mealy multi-input partition refinement `E_1 >= E_2 >= ... -> E_inf`."""
    keys = [_state_key(ir, s) for s in states]
    state_by_key = {k: s for k, s in zip(keys, states)}
    cache = step_cache if step_cache is not None else {}
    # 1-step output signature
    cls_map: dict[tuple[Any, ...], int] = {}
    sig_to_id: dict[Any, int] = {}
    transitions: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], tuple[Any, ...]]]] = {}
    for k in keys:
        st = state_by_key[k]
        step_list: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []
        outs_sig: list[tuple[Any, ...]] = []
        for inp_idx, inp in enumerate(input_domain):
            ck = (k, inp_idx)
            hit = cache.get(ck)
            if hit is not None:
                ns, nk, out = hit
            else:
                ns, out = eval_program_ir_step(ir, st, inp)
                nk = _state_key(ir, ns)
                cache[ck] = (ns, nk, out)
            ok = _out_key(ir, out)
            step_list.append((nk, ok))
            outs_sig.append(ok)
        transitions[k] = step_list
        sig = tuple(outs_sig)
        if sig not in sig_to_id:
            sig_to_id[sig] = len(sig_to_id)
        cls_map[k] = sig_to_id[sig]

    for _ in range(len(keys) + 1):
        new_sig_to_id: dict[Any, int] = {}
        new_cls: dict[tuple[Any, ...], int] = {}
        for k in keys:
            ref_sig = (cls_map[k], tuple(cls_map.get(nk, -1) for nk, _ in transitions[k]))
            if ref_sig not in new_sig_to_id:
                new_sig_to_id[ref_sig] = len(new_sig_to_id)
            new_cls[k] = new_sig_to_id[ref_sig]
        if len(new_sig_to_id) == len(set(cls_map.values())):
            return new_cls
        cls_map = new_cls
    return cls_map


def _count_supercritical_latches(csr: TheiaCircuit) -> int:
    pegs = _theia_core.detect_holding_peg_groups(csr, min_holding_mult=6)
    return int(len(pegs.get("peg_coords", ())))


def compile_program_to_theia(
    source_or_path: str | pathlib.Path,
    *,
    name: str | None = None,
    use_robdd_folding: bool = True,
    max_latch_fanout: int = 8,
    verify_exact_fraction: bool = True,
    quotient_backend: str = "auto",
    lowering_mode: str = "mode_a",
    max_macro_classes_peel: int = 1024,
    max_reach_steps: int = 1024,
    max_bisim_horizon: int = 128,
    max_bdd_nodes: int = 200_000,
    out_npz_path: str | pathlib.Path | None = None,
) -> CompiledProgramBundle:
    """End-to-end Stages 1..5 Program-to-Cost-and-Strain Compiler & 5-Pass Exact Quotient Middle-End.

    `quotient_backend` selects `"auto"` (Symbolic ROBDD whenever declared state space > 512, else
    explicit BFS), `"symbolic_bdd"` (hash-consed ROBDD reachability + partition refinement over
    `2^32..2^64+` states), or `"explicit_bfs"`.
    `lowering_mode` selects `"mode_a"` (spatial HLS), `"hybrid_auto"` (cost-guided Mode-A + Mode-B
    co-processor offload), or `"mode_b"` (force Mode-B co-processor offload on iterative kernels).
    Returns a `CompiledProgramBundle` (and optionally writes `<out>.npz` + `<out>.theia_symbols.json`).
    """
    theia_check(
        quotient_backend in ("auto", "symbolic_bdd", "explicit_bfs"),
        REFUSAL_INVALID_SCHEMA,
        f"Invalid quotient_backend '{quotient_backend}' (expected auto | symbolic_bdd | explicit_bfs)",
    )
    theia_check(
        lowering_mode in ("mode_a", "mode_b", "hybrid_auto"),
        REFUSAL_INVALID_SCHEMA,
        f"Invalid lowering_mode '{lowering_mode}' (expected mode_a | mode_b | hybrid_auto)",
    )
    if lowering_mode in ("hybrid_auto", "mode_b"):
        from .coprocessor import DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD, compile_program_hybrid_to_theia

        thr = 1 if lowering_mode == "mode_b" else DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD
        if lowering_mode == "mode_b":
            ir_chk = parse_program_to_ir(source_or_path, name=name)
            theia_check(len(ir_chk.loop_kernels) >= 1, "HYBRID-NO-KERNEL", "lowering_mode='mode_b' requires an iterative loop kernel")
        return compile_program_hybrid_to_theia(
            source_or_path,
            name=name,
            offload_cost_threshold=thr,
            quotient_backend=("symbolic_bdd" if quotient_backend == "auto" else quotient_backend),
            verify_exact_fraction=verify_exact_fraction,
            max_macro_classes_peel=max_macro_classes_peel,
            max_reach_steps=max_reach_steps,
            max_bisim_horizon=max_bisim_horizon,
            max_bdd_nodes=max_bdd_nodes,
            out_npz_path=out_npz_path,
        )
    # Stage 1: Fail-closed AST -> typed SSA IR
    ir = parse_program_to_ir(source_or_path, name=name)

    # Stage 2: Raw non-negative Mode-A lowering (all declared state variables intact, no ROBDD folding)
    raw_csr, raw_meta = lower_ir_to_mode_a_csr(
        ir,
        active_state_vars=None,
        use_robdd_folding=False,
        max_latch_fanout=max_latch_fanout,
        csr_name=f"{ir.name}_raw",
    )

    # Stage 3: THEIA 5-Pass Optimizing & Quotienting Middle-End
    input_domain = _enumerate_input_domain(ir, max_inputs=32)
    total_declared_states = 1
    for d_st in ir.state_decls:
        total_declared_states *= d_st.vtype.domain_size()
    effective_backend = (
        ("symbolic_bdd" if total_declared_states > 512 else "explicit_bfs")
        if quotient_backend == "auto"
        else quotient_backend
    )

    raw_liveness = _theia_core.audit_syntactic_vs_differential_liveness(raw_csr)
    raw_bwd_live_coords = set(range(raw_csr.n_coords)) - set(raw_liveness["syntactic_dead_interior_coords"])
    sample_inputs = [input_domain[i % len(input_domain)] for i in range(min(6, max(2, len(input_domain))))]
    bdd_total_nodes_used = 0
    sym_witness_reach: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    if effective_backend == "symbolic_bdd":
        run_symbolic_bdd_quotient = _theia_core.run_symbolic_bdd_quotient

        sym_res = run_symbolic_bdd_quotient(
            ir,
            max_reach_steps=max_reach_steps,
            max_bisim_horizon=max_bisim_horizon,
            max_bdd_nodes=max_bdd_nodes,
            max_macro_classes_peel=max_macro_classes_peel,
        )
        bdd_total_nodes_used = int(sym_res["bdd_total_nodes"])
        eliminated_vars = dict(sym_res["eliminated_vars"])
        constant_overrides = dict(sym_res["constant_overrides"])
        clone_aliases = dict(sym_res["clone_aliases"])
        merged_clones = list(sym_res["merged_clones"])
        n_bisim_classes = int(sym_res["n_bisim_classes"])
        bisim_raw_state_count = int(sym_res["symbolic_reachable_states"])
        reachability_closed = bool(sym_res.get("reachability_closed", False))
        refinement_stabilized = bool(sym_res.get("refinement_stabilized", False))
        peel_complete = bool(sym_res.get("peel_complete", False))
        raw_inc_reasons: list[str] = []
        ber = sym_res.get("budget_exhausted_reason")
        if ber:
            raw_inc_reasons.extend(part.strip() for part in str(ber).split(";") if part.strip())
        if not reachability_closed and not any("reach" in r for r in raw_inc_reasons):
            raw_inc_reasons.append(f"max_reach_steps={int(max_reach_steps)}")
        if not refinement_stabilized and not any("bisim" in r or "horizon" in r for r in raw_inc_reasons):
            raw_inc_reasons.append(f"max_bisim_horizon={int(max_bisim_horizon)}")
        if not peel_complete and not any("peel" in r for r in raw_inc_reasons):
            raw_inc_reasons.append(f"max_macro_classes_peel={int(max_macro_classes_peel)}")
        incompleteness_reasons = tuple(dict.fromkeys(raw_inc_reasons))
        bisimulation_classes_exact = bool(
            reachability_closed and refinement_stabilized and peel_complete and len(incompleteness_reasons) == 0
        )
        quotient_certificate_status = "exact" if bisimulation_classes_exact else "bounded_incomplete"
        quotient_budgets = {
            "max_macro_classes_peel": int(max_macro_classes_peel),
            "max_reach_steps": int(max_reach_steps),
            "max_bisim_horizon": int(max_bisim_horizon),
            "max_bdd_nodes": int(max_bdd_nodes),
        }
        var_witnesses = dict(sym_res["var_witnesses"])
        sym_witness_reach = dict(sym_res["witness_reach_traces"])
        reachable_states = list(sym_res["macro_representatives"]) or [ir.default_state()]
        reach_traces: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for w_var, (ws1, ws2, *_wrest) in var_witnesses.items():
            tr1, tr2 = sym_witness_reach.get(w_var, ([], []))
            reach_traces[_state_key(ir, ws1)] = tr1
            reach_traces[_state_key(ir, ws2)] = tr2
        longest_tr = max(reach_traces.values(), key=len) if reach_traces else []
        probe_seq = list(longest_tr[:6]) if len(longest_tr) >= 2 else sample_inputs
        raw_probe_run = run_compiled_program_trace_f32(ir, raw_csr, raw_meta, probe_seq, use_autonomous_clock=False)
        bwd_dag_report = _theia_core.decompile_backward_leverage_dag(
            raw_csr,
            raw_probe_run["z_history"],
            raw_probe_run["u_history"],
            int(raw_csr.mot_idx[0]),
            horizon=min(6, max(1, len(raw_probe_run["u_history"]))),
            counterfactual_cohorts=False,
        )
        # Confirm 0-ULP clone collapse on `raw_csr` via THEIA `audit_clone_collapse_and_equitability`
        probe_u_stream = list(raw_probe_run["u_history"][: min(32, len(raw_probe_run["u_history"]))])
        for mc in merged_clones:
            grp_a = [c for pair in raw_meta["state_latch_coords"][mc["canonical_var"]] for c in pair]
            grp_b = [c for pair in raw_meta["state_latch_coords"][mc["eliminated_var"]] for c in pair]
            clone_rep = _theia_core.audit_clone_collapse_and_equitability(
                raw_csr, [grp_a, grp_b], probe_inputs=probe_u_stream, rollout_steps=len(probe_u_stream)
            )
            mc["n_cloned_column_pairs"] = int(clone_rep["n_cloned_column_pairs"])

        active_state_set = {d.name for d in ir.state_decls if d.name not in eliminated_vars}
        surviving_vars = [d for d in ir.state_decls if d.name in active_state_set]

        step_cache_sym: dict[tuple[tuple[Any, ...], int], tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]]] = {}
        state_keys_list = [_state_key(ir, s) for s in reachable_states]
        state_by_key = {k: s for k, s in zip(state_keys_list, reachable_states)}
        rep_inp_idx = min(1, len(input_domain) - 1)
        rep_inp = input_domain[rep_inp_idx]

        def _step_fixed_sym(sk: tuple[Any, ...]) -> tuple[Any, ...]:
            ns, out = eval_program_ir_step(ir, state_by_key[sk], rep_inp)
            nk = _state_key(ir, ns)
            step_cache_sym[(sk, rep_inp_idx)] = (ns, nk, out)
            return nk if nk in state_by_key else sk

        def _obs_fixed_sym(sk: tuple[Any, ...]) -> tuple[Any, ...]:
            hit = step_cache_sym.get((sk, rep_inp_idx))
            if hit is not None:
                return _out_key(ir, hit[2])
            _, o = eval_program_ir_step(ir, state_by_key[sk], rep_inp)
            return _out_key(ir, o)

        cegar_summary = _theia_core.cegar_split_macro_partition(state_keys_list, _step_fixed_sym, _obs_fixed_sym)
        horizon_tower = _theia_core.compute_horizon_quotient_tower(state_keys_list, _step_fixed_sym, _obs_fixed_sym, max_horizon=8)
    else:
        max_bfs_states = max(1, int(max_macro_classes_peel))
        reachable_states, reach_traces, bfs_truncated = _explore_reachable_states_with_status(
            ir, input_domain, max_states=max_bfs_states
        )
        bisim_raw_state_count = len(reachable_states)
        step_cache: dict[tuple[tuple[Any, ...], int], tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]]] = {}
        bisim_classes = _compute_mealy_bisimulation_classes(ir, reachable_states, input_domain, step_cache=step_cache)
        n_bisim_classes = len(set(bisim_classes.values()))
        reachability_closed = not bfs_truncated
        refinement_stabilized = not bfs_truncated
        peel_complete = not bfs_truncated
        incompleteness_reasons = (f"max_bfs_states={max_bfs_states}",) if bfs_truncated else ()
        bisimulation_classes_exact = bool(reachability_closed and refinement_stabilized and peel_complete)
        quotient_certificate_status = "exact" if bisimulation_classes_exact else "bounded_incomplete"
        quotient_budgets = {
            "max_bfs_states": int(max_bfs_states),
            "max_macro_classes_peel": int(max_macro_classes_peel),
            "max_reach_steps": int(max_reach_steps),
            "max_bisim_horizon": int(max_bisim_horizon),
            "max_bdd_nodes": int(max_bdd_nodes),
        }

        # ---- Pass 3.1: Backward Cone-of-Influence & Differential Zombie Stripping ----
        # Prefer the longest reaching trace so state variables actually exercise their dynamics!
        longest_tr = max(reach_traces.values(), key=len) if reach_traces else []
        probe_seq = list(longest_tr[:6]) if len(longest_tr) >= 2 else sample_inputs
        raw_probe_run = run_compiled_program_trace_f32(ir, raw_csr, raw_meta, probe_seq, use_autonomous_clock=False)
        bwd_dag_report = _theia_core.decompile_backward_leverage_dag(
            raw_csr,
            raw_probe_run["z_history"],
            raw_probe_run["u_history"],
            int(raw_csr.mot_idx[0]),
            horizon=min(6, max(1, len(raw_probe_run["u_history"]))),
            counterfactual_cohorts=False,
        )

        # Exact semantic cone-of-influence + constant-value detection across reachable states
        eliminated_vars = {}
        constant_overrides = {}
        clone_aliases = {}
        merged_clones = []

        # Step 3.1a: Syntactic dead check directly from THEIA liveness + constant check across reachable states
        for d in ir.state_decls:
            latches_d = raw_meta["state_latch_coords"].get(d.name, ())
            all_coords_d = [c for pair in latches_d for c in pair]
            if all_coords_d and all(c not in raw_bwd_live_coords for c in all_coords_d):
                eliminated_vars[d.name] = "pass_3_1_syntactic_dead_cone_of_influence"
                continue
            vals_seen = {st[d.name] for st in reachable_states}
            if len(vals_seen) == 1:
                only_val = next(iter(vals_seen))
                constant_overrides[d.name] = only_val
                eliminated_vars[d.name] = f"pass_3_1_constant_state_folded({only_val})"

        # Step 3.1b: Differential/semantic observability check (strips cosmetic counters & tautology-masked vars!)
        for d in ir.state_decls:
            if d.name in eliminated_vars:
                continue
            vals_d = sorted({st[d.name] for st in reachable_states}, key=str)
            if len(vals_d) <= 1:
                continue
            has_obs_effect = False
            other_names = [od.name for od in ir.state_decls if od.name != d.name]
            by_other: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for st in reachable_states:
                by_other.setdefault(_state_key(ir, st, other_names), []).append(st)
            for group in by_other.values():
                if len(group) < 2:
                    continue
                ref_s = group[0]
                ref_k = _state_key(ir, ref_s)
                for alt_s in group[1:]:
                    if alt_s[d.name] == ref_s[d.name]:
                        continue
                    alt_k = _state_key(ir, alt_s)
                    if bisim_classes.get(ref_k) != bisim_classes.get(alt_k):
                        has_obs_effect = True
                        break
                if has_obs_effect:
                    break
            if not has_obs_effect:
                for st in reachable_states[:32]:
                    st_k = _state_key(ir, st)
                    for alt_v in vals_d:
                        if alt_v == st[d.name]:
                            continue
                        alt_st = dict(st)
                        alt_st[d.name] = alt_v
                        alt_k = _state_key(ir, alt_st)
                        if alt_k in bisim_classes:
                            if bisim_classes[st_k] != bisim_classes[alt_k]:
                                has_obs_effect = True
                                break
                            continue
                        if _find_distinguishing_witness(ir, st, alt_st, input_domain, max_horizon=5, step_cache=step_cache) is not None:
                            has_obs_effect = True
                            break
                    if has_obs_effect:
                        break
            if not has_obs_effect:
                eliminated_vars[d.name] = "pass_3_1_differential_cosmetic_zombie_zero_observable_effect"

        # ---- Pass 3.3a: Clone-Column Merging via THEIA `audit_clone_collapse_and_equitability` ----
        surviving_after_3_1 = [d for d in ir.state_decls if d.name not in eliminated_vars]
        probe_u_stream = list(raw_probe_run["u_history"][: min(32, len(raw_probe_run["u_history"]))])
        for i_a in range(len(surviving_after_3_1)):
            da = surviving_after_3_1[i_a]
            if da.name in eliminated_vars:
                continue
            for i_b in range(i_a + 1, len(surviving_after_3_1)):
                db = surviving_after_3_1[i_b]
                if db.name in eliminated_vars or da.vtype != db.vtype:
                    continue
                if all(st[da.name] == st[db.name] for st in reachable_states):
                    grp_a = [c for pair in raw_meta["state_latch_coords"][da.name] for c in pair]
                    grp_b = [c for pair in raw_meta["state_latch_coords"][db.name] for c in pair]
                    clone_rep = _theia_core.audit_clone_collapse_and_equitability(
                        raw_csr,
                        [grp_a, grp_b],
                        probe_inputs=probe_u_stream,
                        rollout_steps=len(probe_u_stream),
                    )
                    if clone_rep["has_clone_collapse"]:
                        clone_aliases[db.name] = da.name
                        eliminated_vars[db.name] = f"pass_3_3_clone_collapsed_to:{da.name}"
                        merged_clones.append(
                            {
                                "eliminated_var": db.name,
                                "canonical_var": da.name,
                                "n_cloned_column_pairs": clone_rep["n_cloned_column_pairs"],
                            }
                        )

        surviving_vars = [d for d in ir.state_decls if d.name not in eliminated_vars]
        active_state_set = {d.name for d in surviving_vars}

        # ---- Pass 3.3b: Cone-Local CEGAR Bisimulation & Myhill–Nerode `leaking_witness` Certificates ----
        state_keys_list = [_state_key(ir, s) for s in reachable_states]
        state_by_key = {k: s for k, s in zip(state_keys_list, reachable_states)}
        rep_inp_idx = min(1, len(input_domain) - 1)
        rep_inp = input_domain[rep_inp_idx]

        def _step_fixed(sk: tuple[Any, ...]) -> tuple[Any, ...]:
            hit = step_cache.get((sk, rep_inp_idx))
            if hit is not None:
                nk = hit[1]
            else:
                ns, out = eval_program_ir_step(ir, state_by_key[sk], rep_inp)
                nk = _state_key(ir, ns)
                step_cache[(sk, rep_inp_idx)] = (ns, nk, out)
            return nk if nk in state_by_key else sk

        def _obs_fixed(sk: tuple[Any, ...]) -> tuple[Any, ...]:
            hit = step_cache.get((sk, rep_inp_idx))
            if hit is not None:
                o = hit[2]
            else:
                ns, o = eval_program_ir_step(ir, state_by_key[sk], rep_inp)
                step_cache[(sk, rep_inp_idx)] = (ns, _state_key(ir, ns), o)
            return _out_key(ir, o)

        cegar_summary = _theia_core.cegar_split_macro_partition(state_keys_list, _step_fixed, _obs_fixed)
        horizon_tower = _theia_core.compute_horizon_quotient_tower(state_keys_list, _step_fixed, _obs_fixed, max_horizon=8)

        var_witnesses = {}
        for d in list(surviving_vars):
            other_active = [od.name for od in surviving_vars if od.name != d.name]
            by_other_act: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for st in reachable_states:
                by_other_act.setdefault(_state_key(ir, st, other_active), []).append(st)
            found_w = None
            for grp in by_other_act.values():
                if len(grp) < 2:
                    continue
                for idx_1 in range(len(grp)):
                    k1 = _state_key(ir, grp[idx_1])
                    for idx_2 in range(idx_1 + 1, len(grp)):
                        if grp[idx_1][d.name] == grp[idx_2][d.name]:
                            continue
                        k2 = _state_key(ir, grp[idx_2])
                        if bisim_classes.get(k1) == bisim_classes.get(k2):
                            continue
                        w_res = _find_distinguishing_witness(ir, grp[idx_1], grp[idx_2], input_domain, max_horizon=6, step_cache=step_cache)
                        if w_res is not None:
                            found_w = (grp[idx_1], grp[idx_2], *w_res)
                            break
                    if found_w is not None:
                        break
                if found_w is not None:
                    break
            if found_w is None:
                vals_d = sorted({st[d.name] for st in reachable_states}, key=str)
                for st in reachable_states:
                    for alt_v in vals_d:
                        if alt_v == st[d.name]:
                            continue
                        alt_st = dict(st)
                        alt_st[d.name] = alt_v
                        w_res = _find_distinguishing_witness(ir, st, alt_st, input_domain, max_horizon=6)
                        if w_res is not None:
                            found_w = (st, alt_st, *w_res)
                            break
                    if found_w is not None:
                        break
            if found_w is None:
                eliminated_vars[d.name] = "pass_3_3_exact_bisimulation_quotient_merged"
                active_state_set.discard(d.name)
            else:
                var_witnesses[d.name] = found_w

        surviving_vars = [d for d in ir.state_decls if d.name in active_state_set]

    # ---- Pass 3.2: Canonical ROBDD & Algebraic Cohort Folding -> Re-Lower Reduced Non-Negative CSR ----
    reduced_csr, reduced_meta = lower_ir_to_mode_a_csr(
        ir,
        active_state_vars=active_state_set,
        clone_aliases=clone_aliases,
        constant_overrides=constant_overrides,
        use_robdd_folding=use_robdd_folding,
        max_latch_fanout=max_latch_fanout,
        csr_name=f"{ir.name}_reduced",
    )

    # Run THEIA Pass 3.2 algebraic audits on `reduced_csr`
    red_probe_run = run_compiled_program_trace_f32(ir, reduced_csr, reduced_meta, probe_seq, use_autonomous_clock=False)
    z_a_probe = red_probe_run["z_history"][min(len(red_probe_run["z_history"]) - 1, max(1, len(red_probe_run["z_history"]) // 2))]
    z_b_probe = red_probe_run["z_final"]
    u_probe_last = red_probe_run["u_history"][-1] if red_probe_run["u_history"] else np.zeros(reduced_csr.sens_idx.size, dtype=F32)
    shunt_bound_rep = _theia_core.compute_shunt_contracted_perturbation_bound(reduced_csr, z_a_probe, z_b_probe, u_probe_last)
    theia_check(bool(shunt_bound_rep["bound_holds_everywhere"]), "P2-SHUNT-BOUND", "Shunt contraction bound violated on reduced CSR")

    forces_red = recon_step_f32(reduced_csr, z_b_probe, u_probe_last)
    mot0 = int(reduced_csr.mot_idx[0])
    e0_lo, e0_hi = int(reduced_csr.row_off[mot0]), int(reduced_csr.row_off[mot0 + 1])
    cohort_shift_rep = (
        _theia_core.exact_cohort_removal_shift(reduced_csr, forces_red, mot0, list(range(e0_lo, e0_hi)))
        if e0_hi > e0_lo
        else {"shift_y": 0.0}
    )

    # Second-order Möbius synergy check on first 2-edge interior/motor gate (if present)
    mobius_rep: dict[str, Any] = {"checked": False}
    for cand_i in range(reduced_csr.n_coords):
        elo, ehi = int(reduced_csr.row_off[cand_i]), int(reduced_csr.row_off[cand_i + 1])
        if ehi - elo >= 2 and float(z_b_probe[cand_i]) > 0.1:
            mobius_rep = _theia_core.audit_second_order_mobius_synergy(
                reduced_csr,
                z_b_probe,
                cand_i,
                [elo],
                [elo + 1],
                u_seq=[u_probe_last],
            )
            mobius_rep["checked"] = True
            break

    # ---- Pass 3.4: Pivotal vs. Bystander Holding-Peg Classification & 4-Cycle Hodge Curl ----
    peg_groups_raw = _theia_core.detect_holding_peg_groups(raw_csr, min_holding_mult=6)
    peg_groups_red = _theia_core.detect_holding_peg_groups(reduced_csr, min_holding_mult=6)

    # Measure tipping threshold p* on active surviving latches using THEIA `analyze_peg_tipping_points`
    surviving_latch_ids = [
        int(q1)
        for d in surviving_vars
        for _q0, q1 in reduced_meta["state_latch_coords"].get(d.name, ())
    ]
    tipping_by_coord: dict[int, float] = {}
    if surviving_latch_ids and len(red_probe_run["z_history"]) >= 4:
        t_dec = len(red_probe_run["z_history"]) - 1
        win_start = max(0, t_dec - 6)
        tip_rep = _theia_core.analyze_peg_tipping_points(
            reduced_csr,
            red_probe_run["z_history"][win_start : t_dec + 1],
            red_probe_run["u_history"][win_start:t_dec],
            [int(reduced_csr.mot_idx[0])],
            peg_coords=surviving_latch_ids[:8],
            threshold=LOGIC_HIGH_THR,
            grid_points=9,
            refine_iters=6,
        )
        for rec in tip_rep.get("peg_analyses", ()):
            p_star = rec.get("tipping_threshold")
            if p_star is not None:
                tipping_by_coord[int(rec["peg_coord"])] = float(p_star)

    # Check 4-cycle episode-order Hodge curl on non-Markov / delayed surviving variables
    incomp_certs: list[IncompressibilityCertificate] = []
    settle_r = int(reduced_meta["comb_depth"]) + 3

    def _episode_u_seq(inp: Mapping[str, Any]) -> list[np.ndarray]:
        u_id = _build_program_u_sens_f32(ir, reduced_meta, inp, power=3.0, auto_clock=0.0, strobe=0.0)
        u_st = _build_program_u_sens_f32(ir, reduced_meta, inp, power=3.0, auto_clock=0.0, strobe=3.0)
        return [u_id] * settle_r + [u_st] + [u_id] * 4

    z_init_red = np.zeros(reduced_csr.n_coords, dtype=F32)
    u_init_r = _build_program_u_sens_f32(ir, reduced_meta, ir.default_inputs(), power=3.0, init_pulse=3.0)
    for _ in range(4):
        z_init_red = recon_step_f32(reduced_csr, z_init_red, u_init_r)["z_recon"]

    for d in surviving_vars:
        s1, s2, in_seq_w, horiz_k, out_pin, o1_v, o2_v = var_witnesses[d.name]
        latch_pairs_d = reduced_meta["state_latch_coords"].get(d.name, ())
        p_star_val = next((tipping_by_coord[int(q1)] for _q0, q1 in latch_pairs_d if int(q1) in tipping_by_coord), None)

        # Compute 4-cycle episode-order Hodge curl using THEIA `audit_episode_order_commutator_curl`
        hodge_floor: float | None = None
        readout_c = int(reduced_meta["output_motor_coords"][out_pin][0])
        if len(input_domain) >= 2:
            best_floor = 0.0
            cand_pairs = [(input_domain[a], input_domain[b]) for a in range(min(4, len(input_domain))) for b in range(a + 1, min(4, len(input_domain)))]
            # Also try pairs drawn directly from the reaching trace + witness trace
            tr_a = reach_traces.get(_state_key(ir, s1), [])
            tr_b = reach_traces.get(_state_key(ir, s2), [])
            ep_tests: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
            if tr_a and in_seq_w:
                ep_tests.append(
                    (
                        [u for inp_x in tr_a[:3] for u in _episode_u_seq(inp_x)],
                        [u for inp_x in in_seq_w[:4] for u in _episode_u_seq(inp_x)],
                    )
                )
            if tr_a and tr_b and tr_a != tr_b:
                ep_tests.append(
                    (
                        [u for inp_x in tr_a[:2] for u in _episode_u_seq(inp_x)],
                        [u for inp_x in tr_b[:2] for u in _episode_u_seq(inp_x)],
                    )
                )
            for inp_a, inp_b in cand_pairs[:4]:
                ep_tests.append((_episode_u_seq(inp_a), _episode_u_seq(inp_b)))
            for ep_a, ep_b in ep_tests:
                for rc_mot in reduced_csr.mot_idx.tolist():
                    curl = _theia_core.audit_episode_order_commutator_curl(reduced_csr, z_init_red, ep_a, ep_b, readout_coord=int(rc_mot))
                    if float(curl["hodge_harmonic_l2_floor"]) > best_floor:
                        best_floor = float(curl["hodge_harmonic_l2_floor"])
                if best_floor > 0.01:
                    break
            if best_floor > 0.0:
                hodge_floor = best_floor

        cert_kind = "hodge_curl" if (horiz_k >= 2 and hodge_floor is not None and hodge_floor > 0.0) else "cegar_leaking_witness"
        incomp_certs.append(
            IncompressibilityCertificate(
                var_name=d.name,
                kind=cert_kind,
                state_1={k: (list(v) if isinstance(v, tuple) else v) for k, v in s1.items()},
                state_2={k: (list(v) if isinstance(v, tuple) else v) for k, v in s2.items()},
                input_sequence=tuple(in_seq_w),
                divergence_horizon_k=int(horiz_k),
                output_pin=out_pin,
                output_1=list(o1_v) if isinstance(o1_v, tuple) else o1_v,
                output_2=list(o2_v) if isinstance(o2_v, tuple) else o2_v,
                tipping_threshold_p_star=p_star_val,
                hodge_harmonic_l2_floor=hodge_floor,
            )
        )

    # ---- Pass 3.5: Post-Reduction Residual-0 Equivalence Replay + Pre-Flight DRC ----
    # Replay multiple trajectories (longest reach trace + distinguishing sequences + all single inputs)
    replay_seqs: list[list[dict[str, Any]]] = []
    if longest_tr:
        replay_seqs.append(list(longest_tr))
    for w_cert in incomp_certs[:2]:
        base_tr = reach_traces.get(_state_key(ir, {k: tuple(v) if isinstance(v, list) else v for k, v in w_cert.state_1.items()}), [])
        seq_c = list(base_tr) + list(w_cert.input_sequence)
        if seq_c and seq_c not in replay_seqs:
            replay_seqs.append(seq_c)
    if not replay_seqs:
        replay_seqs.append(sample_inputs[:4])

    total_frames_checked = 0
    exact_steps_checked = 0
    max_fan_res_all = Fraction(0, 1)
    max_f32_exact_err_all = 0.0

    for seq_idx, seq in enumerate(replay_seqs):
        ref_outs: list[dict[str, Any]] = []
        st_ref = ir.default_state()
        for inp in seq:
            st_ref, o_ref = eval_program_ir_step(ir, st_ref, inp)
            ref_outs.append(dict(o_ref))
        raw_run = run_compiled_program_trace_f32(ir, raw_csr, raw_meta, seq, use_autonomous_clock=False)
        red_run = run_compiled_program_trace_f32(ir, reduced_csr, reduced_meta, seq, use_autonomous_clock=False)
        theia_check(
            raw_run["outputs_trace"] == ref_outs,
            "P2-RAW-EQUIV",
            f"Raw CSR output mismatch on seq #{seq_idx}: got={raw_run['outputs_trace']} vs ref={ref_outs}",
        )
        theia_check(
            red_run["outputs_trace"] == ref_outs,
            "P2-REDUCED-EQUIV",
            f"Reduced CSR output mismatch on seq #{seq_idx}: got={red_run['outputs_trace']} vs ref={ref_outs}",
        )
        total_frames_checked += len(seq)
        if verify_exact_fraction and seq_idx == 0:
            ex_rep = run_compiled_program_trace_exact(ir, reduced_csr, reduced_meta, seq[: min(6, len(seq))])
            theia_check(
                ex_rep["outputs_trace"] == ref_outs[: min(6, len(seq))]
                and ex_rep["max_abs_balance_residual"] == Fraction(0, 1),
                "P2-EXACT-EQUIV",
                f"Exact Fraction mismatch on reduced CSR: got={ex_rep['outputs_trace']} vs ref={ref_outs[:min(6, len(seq))]}",
            )
            exact_steps_checked += int(ex_rep["n_exact_steps"])
            max_fan_res_all = max(max_fan_res_all, ex_rep["max_abs_balance_residual"])
            max_f32_exact_err_all = max(max_f32_exact_err_all, float(ex_rep["max_f32_vs_exact_err"]))

    legalized_red = _theia_core.audit_circuit_design_rules(reduced_csr)
    pc_red = _theia_core.audit_nonnegative_and_basin_motifs(reduced_csr)
    dag_red = _theia_core.audit_origin_order1_jacobian_and_strong_loops(reduced_csr)
    theia_check(
        legalized_red["holds"] and legalized_red["n_dark_motor_leaks"] == 0 and pc_red["holds"] and dag_red["is_order1_dag"],
        "P2-REDUCED-DRC",
        f"Reduced CSR failed DRC: drc={legalized_red}, pc={pc_red['holds']}, dag={dag_red['is_order1_dag']}",
    )

    # Assemble Stage-5 durable symbol map (`theia_program_symbols_v1`)
    sym_entries: list[ProgramSymbolEntry] = []
    for d in ir.state_decls:
        if d.name in eliminated_vars:
            sym_entries.append(
                ProgramSymbolEntry(
                    source_var=d.name,
                    role="state",
                    vtype=d.vtype.to_json(),
                    encoding="eliminated",
                    rail_coords=(),
                    clock_phase="none",
                    eliminated=True,
                    elimination_reason=eliminated_vars[d.name],
                )
            )
        else:
            sym_entries.append(
                ProgramSymbolEntry(
                    source_var=d.name,
                    role="state",
                    vtype=d.vtype.to_json(),
                    encoding="dual_rail",
                    rail_coords=tuple(reduced_meta["state_latch_coords"][d.name]),
                    clock_phase="frame_tick_handover",
                    eliminated=False,
                    elimination_reason=None,
                )
            )
    for d in ir.input_decls:
        sym_entries.append(
            ProgramSymbolEntry(
                source_var=d.name,
                role="input",
                vtype=d.vtype.to_json(),
                encoding="dual_rail",
                rail_coords=tuple((int(p),) for p in reduced_meta["input_sens_pins"][d.name]),
                clock_phase="sensory",
                eliminated=False,
                elimination_reason=None,
            )
        )
    for d in ir.output_decls:
        sym_entries.append(
            ProgramSymbolEntry(
                source_var=d.name,
                role="output",
                vtype=d.vtype.to_json(),
                encoding="single_rail_motor",
                rail_coords=tuple((int(c),) for c in reduced_meta["output_motor_coords"][d.name]),
                clock_phase="ol3_power_gated_readout",
                eliminated=False,
                elimination_reason=None,
            )
        )

    raw_state_bits = sum(d.vtype.total_bits() for d in ir.state_decls)
    red_state_bits = sum(d.vtype.total_bits() for d in surviving_vars)
    leg_s = reduced_meta["legalizer_stats"]
    ledger = ProgramReductionLedger(
        raw_coords=raw_csr.n_coords,
        reduced_coords=reduced_csr.n_coords,
        raw_edges=int(raw_csr.edges.size),
        reduced_edges=int(reduced_csr.edges.size),
        raw_state_bits=raw_state_bits,
        reduced_state_bits=red_state_bits,
        raw_latches=int(len(peg_groups_raw.get("peg_coords", ()))),
        reduced_latches=int(len(peg_groups_red.get("peg_coords", ()))),
        eliminated_vars=tuple({"var": k, "reason": v} for k, v in sorted(eliminated_vars.items())),
        merged_clone_vars=tuple(merged_clones),
        bisimulation_macro_classes=n_bisim_classes,
        bisimulation_raw_states=bisim_raw_state_count,
        inserted_fanin_hubs=int(leg_s["inserted_fanin_hubs"]),
        inserted_fanout_repeaters=int(leg_s["inserted_fanout_repeaters"]),
        isolated_output_relays=int(leg_s["isolated_output_relays"]),
        quotient_certificate_status=quotient_certificate_status,
        reachability_closed=reachability_closed,
        refinement_stabilized=refinement_stabilized,
        peel_complete=peel_complete,
        bisimulation_classes_exact=bisimulation_classes_exact,
        incompleteness_reasons=incompleteness_reasons,
        quotient_budgets=quotient_budgets,
    )

    sym_map = TheiaProgramSymbolMap(
        schema=THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION,
        csr_schema=THEIA_SCHEMA_VERSION,
        program_name=ir.name,
        source_sha256=ir.source_sha256,
        lowering_mode="mode_a_spatial_hls",
        frame_period_substeps=int(reduced_meta["frame_period_substeps"]),
        symbols=tuple(sym_entries),
        reduction_ledger=ledger,
        incompressibility_certificates=tuple(incomp_certs),
        preflight_drc={
            "ol2_holds": bool(legalized_red["holds"]),
            "max_deg_in": int(legalized_red["observed_max_deg_in"]),
            "max_coalesced_mult": int(legalized_red["observed_max_coalesced_mult"]),
            "n_smuggling_violations": int(legalized_red["n_smuggling_violations"]),
            "n_degree_violations": int(legalized_red["n_degree_violations"]),
            "n_dark_motor_leaks": int(legalized_red["n_dark_motor_leaks"]),
            "nonnegative_holds": bool(pc_red["holds"]),
            "is_order1_dag": bool(dag_red["is_order1_dag"]),
            "rho_j0": float(dag_red.get("rho_j0", 0.0)),
        },
        equivalence_receipt={
            "trajectories_verified": len(replay_seqs),
            "frames_verified": total_frames_checked,
            "exact_fraction_steps_verified": exact_steps_checked,
            "trajectory_replay_status": (
                "exact_sampled_trajectories" if exact_steps_checked > 0 else "f32_sampled_trajectories_only"
            ),
            "exact_max_abs_balance_residual": str(max_fan_res_all),
            "max_f32_vs_exact_err": max_f32_exact_err_all,
            "tipping_threshold_estimation_kind": (
                "bounded_grid_bisection_float_estimate" if tipping_by_coord else "not_computed"
            ),
            "quotient_backend": effective_backend,
            "quotient_certificate_status": quotient_certificate_status,
            "reachability_closed": reachability_closed,
            "refinement_stabilized": refinement_stabilized,
            "peel_complete": peel_complete,
            "bisimulation_classes_exact": bisimulation_classes_exact,
            "bisimulation_macro_classes": int(n_bisim_classes),
            "incompleteness_reasons": list(incompleteness_reasons),
            "quotient_budgets": dict(quotient_budgets),
            "bdd_total_nodes": bdd_total_nodes_used,
            "robdd_folded_bits": int(reduced_meta["robdd_folded_bits"]),
            "robdd_node_count": int(reduced_meta["robdd_node_count"]),
            "cegar_step1_classes": int(cegar_summary["n_cegar_step1_classes"]),
            "cegar_horizon_depth": int(horizon_tower.get("stabilized_horizon", 0)),
            "backward_leverage_nodes": int(len(bwd_dag_report.get("nodes", ()))),
            "motor0_cohort_shift_y": float(cohort_shift_rep.get("shift_y", 0.0)),
            "mobius_checked": bool(mobius_rep.get("checked", False)),
        },
    )

    bundle = CompiledProgramBundle(
        ir=ir,
        raw_csr=raw_csr,
        reduced_csr=reduced_csr,
        symbol_map=sym_map,
        meta={
            "raw_meta": raw_meta,
            "reduced_meta": reduced_meta,
        },
    )

    if out_npz_path is not None:
        save_compiled_program_bundle(bundle, out_npz_path)

    return bundle


def save_compiled_program_bundle(
    bundle: CompiledProgramBundle,
    out_npz_path: str | pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write durable `<name>.npz` (`theia_v1` `TheiaCircuit` + `z(0)`) and `<name>.theia_symbols.json`."""
    npz_p = pathlib.Path(out_npz_path)
    npz_p.parent.mkdir(parents=True, exist_ok=True)
    csr = bundle.reduced_csr
    z0 = np.zeros(csr.n_coords, dtype=F32)
    np.savez_compressed(
        npz_p,
        row_off=csr.row_off,
        edges=csr.edges,
        sens_idx=csr.sens_idx,
        mot_idx=csr.mot_idx,
        z=z0,
    )
    sym_p = npz_p.with_suffix(".theia_symbols.json")
    sym_p.write_text(json.dumps(bundle.symbol_map.to_json(), indent=2), encoding="utf-8")
    return npz_p, sym_p


def build_stored_program_cpu_csr(*, name: str = "theia_r32_stored_program_cpu") -> tuple[TheiaCircuit, dict[str, Any]]:
    """Lifted verified pure non-negative (`s in {0, +1}`, `1 <= m <= 8`, `1 <= k <= 3`) 4-bit
    Stored-Program Micro-CPU (`N = 196` coords, `IMEM` latches `22..57`, `ADD/SUB_UNC/SUB_GT/BNZ/HALT`).
    """
    n_tot = 196
    rows: list[list[CircuitTerm]] = [[] for _ in range(n_tot)]

    PHI0, PHI1, PHI2, PHI3 = 135, 136, 137, 138
    G_EVAL, G_COPY, G_RESET = 139, 140, 141
    HALT = 142
    halt_sh = [_t(0, 6, HALT, HALT)]

    # 1. Immutable `IMEM` latches (22..57): zero read-disturb
    for idx in range(22, 58):
        rows[idx] = [_t(1, 8, idx, idx)]

    # 2. Master Architectural Registers: R0 (0..7), R1 (8..15), ZF (16..17), PC (18..21)
    for i in range(4):
        for base_m, base_s in ((0, 113), (8, 121)):
            m0, m1 = base_m + 2 * i, base_m + 2 * i + 1
            s0, s1 = base_s + 2 * i, base_s + 2 * i + 1
            rows[m0] = [_t(1, 8, m0, m0), _t(0, 8, m1), _t(0, 8, PHI1), _t(1, 8, G_COPY, s0)]
            rows[m1] = [_t(1, 8, m1, m1), _t(0, 8, m0), _t(0, 8, PHI1), _t(1, 8, G_COPY, s1)]
    rows[16] = [_t(1, 8, 16, 16), _t(0, 8, 17), _t(0, 8, PHI1), _t(1, 8, G_COPY, 129)]
    rows[17] = [_t(1, 8, 17, 17), _t(0, 8, 16), _t(0, 8, PHI1), _t(1, 8, G_COPY, 130)]
    for s in range(4):
        pc_s, npc_s = 18 + s, 131 + s
        others = [18 + k for k in range(4) if k != s]
        rows[pc_s] = [_t(1, 8, pc_s, pc_s), _t(0, 8, PHI1), _t(1, 8, G_COPY, npc_s)] + [_t(0, 8, ot) for ot in others]

    # 3. Instruction Decode (58..65) + HALT (142)
    clr_eval = [_t(0, 8, PHI1), _t(0, 8, PHI3)] + halt_sh
    for off, cur_nd in ((0, 58), (1, 59), (2, 60), (3, 61), (5, 62), (6, 63), (7, 64), (8, 65)):
        rows[cur_nd] = [_t(1, 8, cur_nd, cur_nd)] + clr_eval + [
            _t(1, 8, G_EVAL, 18 + s, 22 + 9 * s + off) for s in range(4)
        ]
    rows[HALT] = [_t(1, 8, HALT, HALT)] + [_t(1, 8, G_EVAL, 18 + s, 22 + 9 * s + 4) for s in range(4)]

    CUR_ADD, CUR_SUB_UNC, CUR_SUB_GT, CUR_BNZ = 58, 59, 60, 61
    CUR_R0, CUR_R1, CUR_REGB, CUR_IMM1 = 62, 63, 64, 65

    # 4. ALU Operand Routing + Wire-Swap `~B` + `Cin`
    for i in range(4):
        a0, a1 = 66 + 2 * i, 67 + 2 * i
        rows[a0] = [_t(1, 8, a0, a0), _t(0, 8, a1), _t(1, 8, CUR_R0, 2 * i), _t(1, 8, CUR_R1, 8 + 2 * i)] + clr_eval
        rows[a1] = [_t(1, 8, a1, a1), _t(0, 8, a0), _t(1, 8, CUR_R0, 2 * i + 1), _t(1, 8, CUR_R1, 8 + 2 * i + 1)] + clr_eval

        rb0, rb1 = 180 + 2 * i, 181 + 2 * i
        rb0_t = [
            _t(1, 8, rb0, rb0), _t(0, 8, rb1),
            _t(1, 8, CUR_REGB, CUR_R0, 8 + 2 * i),
            _t(1, 8, CUR_REGB, CUR_R1, 2 * i),
        ] + clr_eval
        rb1_t = [
            _t(1, 8, rb1, rb1), _t(0, 8, rb0),
            _t(1, 8, CUR_REGB, CUR_R0, 8 + 2 * i + 1),
            _t(1, 8, CUR_REGB, CUR_R1, 2 * i + 1),
        ] + clr_eval
        if i == 0:
            rb1_t.append(_t(1, 8, CUR_IMM1, CUR_IMM1))
        else:
            rb0_t.append(_t(1, 8, CUR_IMM1, CUR_IMM1))
        rows[rb0] = rb0_t
        rows[rb1] = rb1_t

        b0, b1 = 74 + 2 * i, 75 + 2 * i
        rows[b0] = [_t(1, 8, b0, b0), _t(0, 8, b1), _t(1, 8, CUR_ADD, rb0), _t(1, 8, CUR_SUB_UNC, rb1), _t(1, 8, CUR_SUB_GT, rb1)] + clr_eval
        rows[b1] = [_t(1, 8, b1, b1), _t(0, 8, b0), _t(1, 8, CUR_ADD, rb1), _t(1, 8, CUR_SUB_UNC, rb0), _t(1, 8, CUR_SUB_GT, rb0)] + clr_eval

    rows[82] = [_t(1, 8, 82, 82), _t(0, 8, 83), _t(1, 8, CUR_ADD, CUR_ADD)] + clr_eval
    rows[83] = [_t(1, 8, 83, 83), _t(0, 8, 82), _t(1, 8, CUR_SUB_UNC, CUR_SUB_UNC), _t(1, 8, CUR_SUB_GT, CUR_SUB_GT)] + clr_eval

    # 5. Shared 4-Bit Ripple-Carry Dual-Rail Adder (84..99)
    for i in range(4):
        d0, d1 = 84 + 2 * i, 85 + 2 * i
        c0, c1 = 92 + 2 * i, 93 + 2 * i
        rows[d0] = [_t(1, 8, d0, d0), _t(0, 8, d1)] + clr_eval
        rows[d1] = [_t(1, 8, d1, d1), _t(0, 8, d0)] + clr_eval
        rows[c0] = [_t(1, 8, c0, c0), _t(0, 8, c1)] + clr_eval
        rows[c1] = [_t(1, 8, c1, c1), _t(0, 8, c0)] + clr_eval
        a0, a1 = 66 + 2 * i, 67 + 2 * i
        b0, b1 = 74 + 2 * i, 75 + 2 * i
        ci0, ci1 = (82, 83) if i == 0 else (92 + 2 * (i - 1), 93 + 2 * (i - 1))
        for ab in (0, 1):
            for bb in (0, 1):
                for cb in (0, 1):
                    sb = ab ^ bb ^ cb
                    cob = 1 if (ab + bb + cb) >= 2 else 0
                    tm = _t(1, 8, a1 if ab else a0, b1 if bb else b0, ci1 if cb else ci0)
                    rows[d1 if sb else d0].append(tm)
                    rows[c1 if cob else c0].append(tm)

    # 6. ALU Completion & Zero Flag + Write Commit
    rows[100] = [_t(1, 8, 84, 86)]
    rows[101] = [_t(1, 8, 88, 90)]
    for i in range(4):
        rows[102 + i] = [_t(1, 4, 84 + 2 * i, 84 + 2 * i), _t(1, 4, 85 + 2 * i, 85 + 2 * i)]
    rows[106] = [_t(1, 8, 102, 103)]
    rows[107] = [_t(1, 8, 104, 105)]
    rows[108] = [_t(1, 4, 98, 98), _t(1, 4, 99, 99)]
    ALL_ALU_DONE = 188
    rows[ALL_ALU_DONE] = [_t(1, 8, 106, 107, 108)]

    ALU_Z0, ALU_Z1 = 109, 110
    rows[ALU_Z1] = [_t(1, 8, ALU_Z1, ALU_Z1), _t(0, 8, ALU_Z0), _t(1, 8, 100, 101, 108)] + clr_eval
    rows[ALU_Z0] = [
        _t(1, 8, ALU_Z0, ALU_Z0), _t(0, 8, ALU_Z1),
        _t(1, 8, ALL_ALU_DONE, 85),
        _t(1, 8, ALL_ALU_DONE, 87),
        _t(1, 8, ALL_ALU_DONE, 89),
        _t(1, 8, ALL_ALU_DONE, 91),
    ] + clr_eval
    ALU_Z_VALID = 189
    rows[ALU_Z_VALID] = [_t(1, 4, ALU_Z0, ALU_Z0), _t(1, 4, ALU_Z1, ALU_Z1)]

    W_KEEP, W_ALU = 111, 112
    rows[W_ALU] = [
        _t(1, 8, W_ALU, W_ALU), _t(0, 8, W_KEEP),
        _t(1, 8, CUR_ADD, ALL_ALU_DONE, ALU_Z_VALID),
        _t(1, 8, CUR_SUB_UNC, ALL_ALU_DONE, ALU_Z_VALID),
        _t(1, 8, CUR_SUB_GT, 99, ALU_Z0),
    ] + clr_eval
    rows[W_KEEP] = [
        _t(1, 8, W_KEEP, W_KEEP), _t(0, 8, W_ALU),
        _t(1, 8, CUR_BNZ, CUR_BNZ),
        _t(1, 8, CUR_SUB_GT, 98, ALU_Z_VALID),
        _t(1, 8, CUR_SUB_GT, 99, ALU_Z1),
    ] + clr_eval

    # 7. Slave Snapshot (113..134)
    clr_slave = [_t(0, 8, PHI3)] + halt_sh
    for i in range(4):
        sr0_0, sr0_1 = 113 + 2 * i, 114 + 2 * i
        sr1_0, sr1_1 = 121 + 2 * i, 122 + 2 * i
        d0, d1 = 84 + 2 * i, 85 + 2 * i
        rows[sr0_0] = [_t(1, 8, sr0_0, sr0_0), _t(0, 8, sr0_1), _t(1, 8, CUR_R1, 2 * i), _t(1, 8, CUR_BNZ, 2 * i), _t(1, 8, CUR_R0, W_KEEP, 2 * i), _t(1, 8, CUR_R0, W_ALU, d0)] + clr_slave
        rows[sr0_1] = [_t(1, 8, sr0_1, sr0_1), _t(0, 8, sr0_0), _t(1, 8, CUR_R1, 2 * i + 1), _t(1, 8, CUR_BNZ, 2 * i + 1), _t(1, 8, CUR_R0, W_KEEP, 2 * i + 1), _t(1, 8, CUR_R0, W_ALU, d1)] + clr_slave
        rows[sr1_0] = [_t(1, 8, sr1_0, sr1_0), _t(0, 8, sr1_1), _t(1, 8, CUR_R0, 8 + 2 * i), _t(1, 8, CUR_BNZ, 8 + 2 * i), _t(1, 8, CUR_R1, W_KEEP, 8 + 2 * i), _t(1, 8, CUR_R1, W_ALU, d0)] + clr_slave
        rows[sr1_1] = [_t(1, 8, sr1_1, sr1_1), _t(0, 8, sr1_0), _t(1, 8, CUR_R0, 8 + 2 * i + 1), _t(1, 8, CUR_BNZ, 8 + 2 * i + 1), _t(1, 8, CUR_R1, W_KEEP, 8 + 2 * i + 1), _t(1, 8, CUR_R1, W_ALU, d1)] + clr_slave

    rows[129] = [_t(1, 8, 129, 129), _t(0, 8, 130), _t(1, 8, CUR_ADD, ALU_Z0), _t(1, 8, CUR_SUB_UNC, ALU_Z0), _t(1, 8, CUR_SUB_GT, ALU_Z0), _t(1, 8, CUR_BNZ, 16)] + clr_slave
    rows[130] = [_t(1, 8, 130, 130), _t(0, 8, 129), _t(1, 8, CUR_ADD, ALU_Z1), _t(1, 8, CUR_SUB_UNC, ALU_Z1), _t(1, 8, CUR_SUB_GT, ALU_Z1), _t(1, 8, CUR_BNZ, 17)] + clr_slave

    for s in range(4):
        npc_s = 131 + s
        others_npc = [_t(0, 8, 131 + k) for k in range(4) if k != s]
        rows[npc_s] = [_t(1, 8, npc_s, npc_s)] + others_npc + clr_slave
    for s in range(4):
        nxt = 131 + ((s + 1) % 4)
        for op_c in (CUR_ADD, CUR_SUB_UNC, CUR_SUB_GT):
            rows[nxt].append(_t(1, 8, G_EVAL, 18 + s, op_c))
        rows[131].append(_t(1, 8, CUR_BNZ, 18 + s, 16))
        rows[nxt].append(_t(1, 8, CUR_BNZ, 18 + s, 17))

    # 8. Completion Trees (143..165, 190..194)
    for i in range(4):
        rows[143 + i] = [_t(1, 4, 113 + 2 * i, 113 + 2 * i), _t(1, 4, 114 + 2 * i, 114 + 2 * i)]
        rows[147 + i] = [_t(1, 4, 121 + 2 * i, 121 + 2 * i), _t(1, 4, 122 + 2 * i, 122 + 2 * i)]
        rows[156 + i] = [_t(1, 4, 2 * i, 2 * i), _t(1, 4, 2 * i + 1, 2 * i + 1)]
        rows[160 + i] = [_t(1, 4, 8 + 2 * i, 8 + 2 * i), _t(1, 4, 9 + 2 * i, 9 + 2 * i)]
    rows[151] = [_t(1, 4, 129, 129), _t(1, 4, 130, 130)]
    rows[152] = [_t(1, 4, 131 + s, 131 + s) for s in range(4)]
    rows[153] = [_t(1, 8, 143, 144, 145)]
    rows[154] = [_t(1, 8, 146, 147, 148)]
    rows[155] = [_t(1, 8, 149, 150, 151)]
    VS_DATA_ALL = 190
    rows[VS_DATA_ALL] = [_t(1, 8, 153, 154, 155)]

    rows[164] = [_t(1, 4, 16, 16), _t(1, 4, 17, 17)]
    rows[165] = [_t(1, 4, 18 + s, 18 + s) for s in range(4)]
    rows[191] = [_t(1, 8, 156, 157, 158)]
    rows[192] = [_t(1, 8, 159, 160, 161)]
    rows[193] = [_t(1, 8, 162, 163, 164)]
    VM_DATA_ALL = 194
    rows[VM_DATA_ALL] = [_t(1, 8, 191, 192, 193)]

    # 9. Schmitt Return-to-Zero Spacer Detectors (166..179, 195)
    erase_m_groups = [
        [0, 1, 2, 3, 8, 9, 10, 11],
        [4, 5, 6, 7, 12, 13, 14, 15],
        [16, 17, 18, 19, 20, 21, PHI0, G_EVAL],
        list(range(58, 74)),
        list(range(74, 92)),
        list(range(92, 100)) + [109, 110, 111, 112] + list(range(180, 188)),
    ]
    for g_idx, grp_nodes in enumerate(erase_m_groups):
        nd = 166 + g_idx
        rows[nd] = [_t(1, 8, nd, nd), _t(1, 1, PHI1, PHI1), _t(0, 6, PHI2, PHI2)] + halt_sh + [_t(0, 8, mon) for mon in grp_nodes]
    rows[172] = [_t(1, 8, 166, 167, 168)]
    ZM_GRP_B = 195
    rows[ZM_GRP_B] = [_t(1, 8, 169, 170, 171)]

    reset_s_groups = [
        list(range(113, 121)),
        list(range(121, 129)),
        [129, 130, 131, 132, 133, 134, PHI2, G_COPY],
    ]
    for g_idx, grp_nodes in enumerate(reset_s_groups):
        nd = 173 + g_idx
        rows[nd] = [_t(1, 8, nd, nd), _t(1, 1, G_RESET, G_RESET), _t(0, 6, PHI0, PHI0)] + halt_sh + [_t(0, 8, mon) for mon in grp_nodes]

    # 10. 4-Phase QDI Handshake Controller (135..141)
    rows[G_EVAL] = [_t(1, 8, G_EVAL, G_EVAL), _t(1, 1, PHI0, PHI0), _t(0, 6, PHI1, PHI1), _t(0, 8, PHI3), _t(0, 8, G_RESET)] + halt_sh
    rows[G_COPY] = [_t(1, 8, G_COPY, G_COPY), _t(1, 1, PHI2, PHI2), _t(0, 8, PHI1), _t(0, 8, PHI1, PHI1), _t(0, 6, PHI3, PHI3)] + halt_sh
    rows[G_RESET] = [_t(1, 8, G_RESET, G_RESET), _t(1, 1, PHI3, PHI3), _t(0, 8, PHI2), _t(0, 8, PHI2, PHI2), _t(0, 8, G_COPY), _t(0, 8, G_COPY, G_COPY), _t(0, 6, PHI0, PHI0)] + halt_sh
    rows[PHI0] = [_t(1, 8, PHI0, PHI0), _t(1, 8, 173, 174, 175), _t(0, 6, PHI1, PHI1)] + halt_sh
    rows[PHI1] = [_t(1, 8, PHI1, PHI1), _t(1, 8, G_EVAL, VS_DATA_ALL, 152), _t(0, 6, PHI2, PHI2)] + halt_sh
    rows[PHI2] = [_t(1, 8, PHI2, PHI2), _t(1, 8, PHI1, 172, ZM_GRP_B), _t(0, 6, PHI3, PHI3)] + halt_sh
    rows[PHI3] = [_t(1, 8, PHI3, PHI3), _t(1, 8, G_COPY, VM_DATA_ALL, 165), _t(0, 6, PHI0, PHI0)] + halt_sh

    # Append 1 sensory power pin (`u_pwr=196`) + output-isolation-clean motor readout relays for R0, R1, HALT!
    u_pwr = len(rows)
    rows.append([])
    raw_mot = [1, 3, 5, 7, 9, 11, 13, 15, HALT]
    leg_rows, final_mot, leg_stats = legalize_nonnegative_rows(
        rows,
        sens_idx=[u_pwr],
        mot_idx=raw_mot,
        power_coord=u_pwr,
        max_deg_in=MAX_DEG_IN,
        max_mult=MAX_TUPLE_MULT,
        max_latch_fanout=64,
        wrap_isolated_output_relays=True,
    )
    csr = build_csr_from_incoming(
        len(leg_rows),
        [[(tm.sign, tm.mult, tm.factors) for tm in row] for row in leg_rows],
        sens_idx=[u_pwr],
        mot_idx=final_mot,
        name=name,
    )
    meta = {
        "n_core_coords": n_tot,
        "u_power": u_pwr,
        "PHI": (PHI0, PHI1, PHI2, PHI3),
        "HALT": HALT,
        "mot_r0": tuple(final_mot[0:4]),
        "mot_r1": tuple(final_mot[4:8]),
        "mot_halt": final_mot[8],
        "legalizer_stats": leg_stats,
    }
    return csr, meta


def compile_program_to_stored_cpu_csr(
    program_slots: Sequence[tuple[str, str, str]],
    *,
    r0_init: int,
    r1_init: int,
    name: str = "mode_b_stored_cpu_program",
) -> dict[str, Any]:
    """Mode-B Stored-Program ISA Backend: compiles 1..4 micro-ISA instructions (`ADD`, `SUB_UNC`,
    `SUB_GT`, `BNZ`, `HALT`) into an `IMEM` latch image `z(0)` atop the verified non-negative CPU `TheiaCircuit`.
    """
    theia_check(1 <= len(program_slots) <= 4, "MODEB-SLOTS", f"Expected 1..4 ISA slots, got {len(program_slots)}")
    theia_check(0 <= int(r0_init) < 16 and 0 <= int(r1_init) < 16, "MODEB-REGS", "Initial R0/R1 must be in 0..15")
    op_map = {"ADD": 0, "SUB_UNC": 1, "SUB_GT": 2, "BNZ": 3, "HALT": 4}
    dst_map = {"R0": 5, "R1": 6}
    srcb_map = {"REGB": 7, "IMM1": 8}

    csr, meta = build_stored_program_cpu_csr(name=name)
    z0 = np.zeros(csr.n_coords, dtype=F32)
    zp = F32(0.761116)
    for i in range(4):
        z0[2 * i + ((int(r0_init) >> i) & 1)] = zp
        z0[8 + 2 * i + ((int(r1_init) >> i) & 1)] = zp
    z0[16] = zp   # ZF0 = NonZero
    z0[18] = zp   # PC_0
    z0[135] = zp  # PHI0
    for s, (op_name, dst_name, srcb_name) in enumerate(program_slots):
        theia_check(op_name in op_map and dst_name in dst_map and srcb_name in srcb_map, "MODEB-OP", f"Invalid ISA slot {(op_name, dst_name, srcb_name)}")
        base = 22 + 9 * s
        z0[base + op_map[op_name]] = zp
        z0[base + dst_map[dst_name]] = zp
        z0[base + srcb_map[srcb_name]] = zp
    return {"csr": csr, "z0": z0, "meta": meta, "program_slots": list(program_slots)}


def run_stored_program_cpu_f32(
    compiled: Mapping[str, Any],
    *,
    max_ticks: int = 1600,
) -> dict[str, Any]:
    """Execute a Mode-B compiled verified Stored-Program CPU image via canonical `recon_step_f32`."""
    csr: TheiaCircuit = compiled["csr"]
    z = np.array(compiled["z0"], dtype=F32, copy=True)
    meta = compiled["meta"]
    u_pwr = np.array([3.0], dtype=F32)
    phi = meta["PHI"]
    halt_c = int(meta["HALT"])
    imem_before = z[22:58].copy()

    halted_at: int | None = None
    for t in range(int(max_ticks)):
        z = recon_step_f32(csr, z, u_pwr)["z_recon"]
        if float(z[halt_c]) > 0.74 and max(float(z[p]) for p in phi) == 0.0:
            halted_at = t + 1
            break
    theia_check(halted_at is not None, "MODEB-TIMEOUT", f"Stored-program CPU did not halt within {max_ticks} ticks")
    r0 = sum(((1 if float(z[2 * i + 1]) > float(z[2 * i]) else 0) << i) for i in range(4))
    r1 = sum(((1 if float(z[8 + 2 * i + 1]) > float(z[8 + 2 * i]) else 0) << i) for i in range(4))
    imem_max_drift = float(np.max(np.abs(z[22:58] - imem_before)))
    return {
        "halted": True,
        "ticks": halted_at,
        "r0": r0,
        "r1": r1,
        "mot_r0": sum(((1 if float(z[c]) >= LOGIC_HIGH_THR else 0) << i) for i, c in enumerate(meta["mot_r0"])),
        "mot_r1": sum(((1 if float(z[c]) >= LOGIC_HIGH_THR else 0) << i) for i, c in enumerate(meta["mot_r1"])),
        "imem_max_drift": imem_max_drift,
    }



def compile_program_hybrid_to_theia(
    source_or_path: str | pathlib.Path,
    *,
    name: str | None = None,
    offload_cost_threshold: int = 32,
    quotient_backend: str = "symbolic_bdd",
    verify_exact_fraction: bool = True,
    max_macro_classes_peel: int = 1024,
    max_reach_steps: int = 1024,
    max_bisim_horizon: int = 128,
    max_bdd_nodes: int = 200_000,
    out_npz_path: str | pathlib.Path | None = None,
) -> CompiledProgramBundle:
    """Delegate to `theia_silicon.coprocessor.compile_program_hybrid_to_theia`."""
    from .coprocessor import compile_program_hybrid_to_theia as _hybrid_compile

    return _hybrid_compile(
        source_or_path,
        name=name,
        offload_cost_threshold=offload_cost_threshold,
        quotient_backend=quotient_backend,
        verify_exact_fraction=verify_exact_fraction,
        max_macro_classes_peel=max_macro_classes_peel,
        max_reach_steps=max_reach_steps,
        max_bisim_horizon=max_bisim_horizon,
        max_bdd_nodes=max_bdd_nodes,
        out_npz_path=out_npz_path,
    )


__all__ = [
    "THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION",
    "REFUSAL_UNBOUNDED_TYPE",
    "REFUSAL_UNBOUNDED_CONTROL",
    "REFUSAL_INVALID_SCHEMA",
    "REFUSAL_TYPE_MISMATCH",
    "MAX_UINT_WIDTH",
    "MIN_INT_WIDTH",
    "MAX_INT_WIDTH",
    "MIN_ENUM_STATES",
    "MAX_ENUM_STATES",
    "MAX_ARRAY_LEN",
    "MAX_UNROLL_ITERS",
    "MAX_DEG_IN",
    "MAX_TUPLE_MULT",
    "MAX_ORDER",
    "LOGIC_HIGH_THR",
    "VarType",
    "VarDecl",
    "SSAStmt",
    "LoopKernelDescriptor",
    "TheiaProgramIR",
    "ProgramSymbolEntry",
    "IncompressibilityCertificate",
    "ProgramReductionLedger",
    "TheiaProgramSymbolMap",
    "compute_program_symbol_map_digest",
    "compute_outer_compile_decision_projection",
    "compute_outer_compile_decision_projection_sha256",
    "verify_program_symbol_map_consistency",
    "load_compiled_program_symbol_map",
    "CompiledProgramBundle",
    "bool_type",
    "uint_type",
    "int_type",
    "enum_type",
    "fixed_array_type",
    "parse_program_to_ir",
    "eval_program_ir_step",
    "legalize_nonnegative_rows",
    "lower_ir_to_mode_a_csr",
    "decode_compiled_outputs",
    "decode_compiled_state",
    "run_compiled_program_trace_f32",
    "run_compiled_program_trace_exact",
    "compile_program_to_theia",
    "compile_program_hybrid_to_theia",
    "save_compiled_program_bundle",
    "build_stored_program_cpu_csr",
    "compile_program_to_stored_cpu_csr",
    "run_stored_program_cpu_f32",
]
