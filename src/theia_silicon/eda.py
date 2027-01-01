"""theia_silicon.eda -- Standard-Cell EDA Datasheet Issuer & Scale-Free `O(1)` Macro-Sheet Blueprint Verifier.

Implements certified standard-cell & macro-sheet EDA design-rule checking backed by
`OneLawCausalEmergenceAndReadout`:
  - `certify_standard_cell_datasheet`: pre-certifies standalone `10-100`-coordinate non-negative
    standard cells (combinational gates, dual-rail adders, bistable memory latches, QDI relays) once
    at cell-design time -- checking origin `Order-1` DAG nilpotency / Schur-Jury stability,
    conjunctive dark-calcification ceilings (`m_order2_dark_capable < 18`), isolated dark-clear
    horizons, degree-mismatch polarity-inversion pockets, and exact `RATIONAL-CELL` rational port
    datasheets (`recovered-component-datasheet/v1`).
  - `verify_macro_sheet_netlist`: verifies declarative `Sheet + P1-P7` macro-blueprints in
    `O(|V_sheets| + |E_tracts|)` time (`< 50 ms`, independent of coordinate scale `64 .. 16,777,216`)
    using `theia_blockTriangular_macroSheet_order1Nilpotency`,
    `theia_additiveLayer_equivariance_composition`, `datasheet.compose`, and macro-DAG dark-waterfall DP.

Standalone THEIA Silicon Spoke module depending strictly on `theia.core` + Python stdlib + NumPy
(`-B -O`-safe, zero bare `assert`s).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import types
from typing import Any, Mapping, Sequence

import numpy as np

from .semantic_c14 import (
    DEFAULT_SILICON_THEOREMS,
    build_silicon_semantic_c14_v3_receipt,
)
from theia_dynamics import core as _theia_core
from theia_dynamics.core.schema import (
    GL_EXACT,
    G_EXACT,
    TheiaCircuit,
    TAU_EXACT,
    THEIA_SCHEMA_VERSION,
    coerce_circuit,
    format_exact_fraction,
    theia_check,
)


@dataclass(frozen=True)
class EDACertificateVerdict:
    """Exact-rational two-sided EDA design-rule verdict (zero float rounding)."""

    kind: str
    title: str
    holds: bool
    values: Mapping[str, Fraction]
    predicates: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        theia_check(isinstance(self.values, Mapping), "EDA-BAD-VALUES", "EDACertificateVerdict.values must be a mapping")
        priv = {str(k): (v if isinstance(v, Fraction) else Fraction(v)) for k, v in self.values.items()}
        object.__setattr__(self, "values", types.MappingProxyType(priv))
        preds_t = tuple(dict(p) for p in self.predicates)
        theia_check(len(preds_t) >= 1, "EDA-EMPTY-PREDS", "EDACertificateVerdict requires at least one predicate")
        object.__setattr__(self, "predicates", preds_t)
        theia_check(
            bool(self.holds) == all(bool(p.get("holds")) for p in preds_t),
            "EDA-INCONSISTENT-VERDICT",
            "EDACertificateVerdict.holds disagrees with predicate outcomes",
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "holds": bool(self.holds),
            "values": {k: format_exact_fraction(v) for k, v in self.values.items()},
            "predicates": list(self.predicates),
        }


def _decide_eda_exact(
    kind: str,
    title: str,
    values: Mapping[str, Fraction],
    predicates: Sequence[tuple[str, str, str, int | Fraction]],
) -> EDACertificateVerdict:
    """Evaluate exact rational predicates over emitted values (fail-closed if predicate list is empty)."""
    theia_check(len(predicates) > 0, "EDA-EMPTY-PREDS", f"EDA verdict '{title}' has no decisive predicates")
    records: list[dict[str, Any]] = []
    all_ok = True
    for desc, key, op, rhs_raw in predicates:
        theia_check(key in values, "EDA-MISSING-VAL", f"Predicate key '{key}' missing from values")
        lhs = values[key]
        rhs = rhs_raw if isinstance(rhs_raw, Fraction) else Fraction(int(rhs_raw), 1)
        if op == "==":
            ok = lhs == rhs
        elif op == "<=":
            ok = lhs <= rhs
        elif op == "<":
            ok = lhs < rhs
        elif op == ">=":
            ok = lhs >= rhs
        elif op == ">":
            ok = lhs > rhs
        else:
            theia_check(False, "EDA-BAD-OP", f"Unsupported exact predicate operator {op!r}")
            ok = False
        if not ok:
            all_ok = False
        records.append(
            {
                "description": desc,
                "key": key,
                "op": op,
                "lhs": format_exact_fraction(lhs),
                "rhs": format_exact_fraction(rhs),
                "holds": bool(ok),
            }
        )
    return EDACertificateVerdict(
        kind=kind,
        title=title,
        holds=all_ok,
        values=dict(values),
        predicates=tuple(records),
    )


def _tarjan_sccs_local(n: int, adj: Mapping[int, Sequence[int]]) -> list[list[int]]:
    """Deterministic iterative Tarjan SCC decomposition (returns components in reverse topological order)."""
    index_counter = 0
    indices: list[int] = [-1] * n
    lowlink: list[int] = [0] * n
    on_stack: list[bool] = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, pos = call_stack[-1]
            nbrs = adj.get(u, ())
            if pos < len(nbrs):
                call_stack[-1] = (u, pos + 1)
                v = int(nbrs[pos])
                if indices[v] == -1:
                    indices[v] = lowlink[v] = index_counter
                    index_counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    call_stack.append((v, 0))
                elif on_stack[v]:
                    if indices[v] < lowlink[u]:
                        lowlink[u] = indices[v]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    sccs.append(comp)
    return sccs


def _compute_max_m_order2_dark_capable(csr: TheiaCircuit) -> int:
    """Compute exact compile-time recurrent `Order-2` dark-capable self/SCC backing multiplicity."""
    if hasattr(_theia_core, "audit_bifurcation_and_sleep_margins"):
        bif = _theia_core.audit_bifurcation_and_sleep_margins(csr, np.zeros(csr.n_coords, dtype=np.float32))
        return int(bif["max_m_order2_dark_capable"])
    if hasattr(_theia_core, "audit_bifurcation_and_shunt_margins"):
        bif = _theia_core.audit_bifurcation_and_shunt_margins(csr, np.zeros(csr.n_coords, dtype=np.float32))
        return int(bif["max_m_order2_dark_capable"])

    # Exact fallback computed directly from the CSR signed interior SCC graph
    from theia_dynamics.core.schema import decode_edge_meta, edge_factors

    boundary = {int(x) for x in csr.sens_idx.tolist()} | {int(x) for x in csr.mot_idx.tolist()}
    roff, eds = csr.row_off, csr.edges
    signed_adj: dict[int, list[int]] = defaultdict(list)
    has_self = [False] * csr.n_coords
    for dst in range(csr.n_coords):
        if dst in boundary:
            continue
        for e in range(int(roff[dst]), int(roff[dst + 1])):
            sg, _mult = decode_edge_meta(int(eds["meta"][e]))
            if sg == 0:
                continue
            for f in edge_factors(eds, e):
                if f not in boundary:
                    signed_adj[f].append(dst)
                    if f == dst:
                        has_self[dst] = True

    sccs = _tarjan_sccs_local(csr.n_coords, signed_adj)
    recurrent: set[int] = set()
    for comp in sccs:
        if len(comp) >= 2 or (len(comp) == 1 and has_self[comp[0]]):
            recurrent.update(comp)

    max_m2 = 0
    for dst in range(csr.n_coords):
        if dst not in recurrent:
            continue
        m2 = 0
        for e in range(int(roff[dst]), int(roff[dst + 1])):
            sg, mult = decode_edge_meta(int(eds["meta"][e]))
            if sg == 0:
                continue
            facs = edge_factors(eds, e)
            if len(facs) >= 2 and all(f in recurrent for f in facs):
                m2 += int(mult)
        if m2 > max_m2:
            max_m2 = m2
    return max_m2


def _measure_isolated_dark_ticks(
    csr: TheiaCircuit,
    interior_and_out: Sequence[int],
    *,
    max_probe_steps: int,
) -> int:
    """Measure ticks until an isolated standard cell clears to exact 0.0 under dark drive (`u = 0`)."""
    if hasattr(_theia_core, "_measure_isolated_chart_dark_ticks"):
        return int(_theia_core._measure_isolated_chart_dark_ticks(csr, interior_and_out, max_probe_steps=max_probe_steps))
    from theia_dynamics.core.readout import recon_step_f32

    z = np.zeros(csr.n_coords, dtype=np.float32)
    for idx in interior_and_out:
        z[int(idx)] = np.float32(0.75)
    for step in range(1, int(max_probe_steps) + 1):
        z = recon_step_f32(csr, z, None)["z_recon"]
        if not np.any(z[list(interior_and_out)] != np.float32(0.0)):
            return step
    return int(max_probe_steps) + 1


def certify_standard_cell_datasheet(
    cell_name: str,
    cell_csr_like: Any,
    *,
    input_port_boxes: Mapping[int, tuple[Any, Any]],
    consumer_class: str = "downstream macro-sheet projection interface",
    target_output_coords: Sequence[int] | None = None,
    expected_order1_dag: bool = True,
    max_dark_capable_m2: int = 17,
    max_isolated_dark_ticks: int = 64,
    disallow_polarity_inversion: bool = True,
    provenance_date: str = "2026-12-27",
    g: Fraction = G_EXACT,
    g_l: Fraction = GL_EXACT,
    tau: Fraction = TAU_EXACT,
) -> dict[str, Any]:
    """Pre-certify a standalone Cost-and-Strain standard cell and issue a validated
    `recovered-component-datasheet/v1` bundle if and only if all cell-EDA design rules pass.
    """
    csr: TheiaCircuit = coerce_circuit(cell_csr_like)
    out_coords = (
        tuple(int(c) for c in target_output_coords)
        if target_output_coords is not None
        else tuple(int(c) for c in csr.mot_idx.tolist())
    )
    theia_check(len(out_coords) > 0, "EDA_CELL_OUT", f"Cell {cell_name} has no declared target_output_coords or mot_idx")

    jac = _theia_core.audit_origin_order1_jacobian_and_strong_loops(csr, g=g, g_l=g_l)
    max_m2_dark = _compute_max_m_order2_dark_capable(csr)
    enc = _theia_core.enclose_circuit_chart_rational(csr, out_coords, input_port_boxes, g=g, g_l=g_l, tau=tau)

    sens_set = {int(x) for x in csr.sens_idx.tolist()}
    interior_and_out = [i for i in range(csr.n_coords) if i not in sens_set]
    # Cells with intentional dark-bistable memory latches (`m_order2_dark_capable >= 6`) hold memory
    # in darkness by design; measure transient dark-clear ticks on non-memory combinational cells.
    is_memory_cell = max_m2_dark >= 6
    dark_ticks = (
        0
        if is_memory_cell
        else _measure_isolated_dark_ticks(csr, interior_and_out, max_probe_steps=int(max_isolated_dark_ticks) + 2)
    )

    order1_dag_flag = 1 if (not expected_order1_dag or jac["is_order1_dag"]) else 0
    contractive_flag = 1 if jac["origin_jacobian_contractive"] else 0
    dark_cap_flag = 1 if int(max_m2_dark) <= int(max_dark_capable_m2) else 0
    dark_ticks_flag = 1 if int(dark_ticks) <= int(max_isolated_dark_ticks) else 0
    polarity_flag = 1 if (not disallow_polarity_inversion or not enc["has_polarity_inversion_on_domain"]) else 0

    eda_verdict = _decide_eda_exact(
        "exact-identity",
        f"THEIA Standard-Cell EDA Rule Check ({cell_name})",
        {
            "order1_dag_ok": Fraction(order1_dag_flag),
            "origin_contractive_ok": Fraction(contractive_flag),
            "max_m_order2_dark_capable": Fraction(int(max_m2_dark)),
            "dark_horizon_ok": Fraction(dark_ticks_flag),
            "no_polarity_inversion_ok": Fraction(polarity_flag),
        },
        [
            ("cell Order-1 subgraph obeys DAG contract", "order1_dag_ok", "==", 1),
            ("cell origin Order-1 Jacobian is contractive", "origin_contractive_ok", "==", 1),
            ("cell conjunctive dark-capable Order-2 multiplicity within revisable ceiling", "max_m_order2_dark_capable", "<=", int(max_dark_capable_m2)),
            ("non-memory cell clears to exact 0.0 within dark budget", "dark_horizon_ok", "==", 1),
            ("cell free of degree-mismatch polarity-inversion pockets on domain", "no_polarity_inversion_ok", "==", 1),
        ],
    )

    faults: list[dict[str, Any]] = []
    if not order1_dag_flag or not contractive_flag:
        faults.append(
            {
                "code": "CELL_ORDER1_STRONG_LOOP",
                "cell_name": cell_name,
                "is_order1_dag": jac["is_order1_dag"],
                "unstable_sccs": jac["unstable_order1_sccs"],
            }
        )
    if not dark_cap_flag:
        faults.append(
            {
                "code": "CELL_DARK_CALCIFICATION_EXCEEDED",
                "cell_name": cell_name,
                "max_m_order2_dark_capable": int(max_m2_dark),
                "ceiling": int(max_dark_capable_m2),
            }
        )
    if not dark_ticks_flag:
        faults.append(
            {
                "code": "CELL_DARK_CLEAR_EXCEEDED",
                "cell_name": cell_name,
                "dark_ticks": int(dark_ticks),
                "budget": int(max_isolated_dark_ticks),
            }
        )
    if not polarity_flag:
        faults.append(
            {
                "code": "CELL_DEGREE_MISMATCH_POLARITY_INVERSION",
                "cell_name": cell_name,
                "polarity_inversions": enc["polarity_inversions"],
            }
        )

    c14_env = build_silicon_semantic_c14_v3_receipt(
        callable_name="certify_standard_cell_datasheet",
        theorem_fqn=DEFAULT_SILICON_THEOREMS["certify_standard_cell_datasheet"],
        interpretation_tier="structural_invariance_law",
        premise_discharge={
            "order1_dag_and_contractive": {
                "provenance": "verified",
                "discharged": bool(order1_dag_flag and contractive_flag),
                "detail": f"is_order1_dag={jac['is_order1_dag']}, contractive={jac['origin_jacobian_contractive']}",
            },
            "dark_calcification_and_clear_budget": {
                "provenance": "verified",
                "discharged": bool(dark_cap_flag and dark_ticks_flag),
                "detail": f"max_m2_dark={max_m2_dark}, dark_ticks={dark_ticks}",
            },
            "no_polarity_inversion": {
                "provenance": "verified",
                "discharged": bool(polarity_flag),
                "detail": f"has_polarity_inversion={enc['has_polarity_inversion_on_domain']}",
            },
        },
        summary={
            "cell_name": cell_name,
            "holds": bool(eda_verdict.holds),
            "max_m_order2_dark_capable": int(max_m2_dark),
            "isolated_dark_ticks": int(dark_ticks),
        },
        measurement_available=True,
        measured_conclusion_holds=bool(eda_verdict.holds),
    )

    if not eda_verdict.holds:
        return {
            "holds": False,
            "cell_name": cell_name,
            "eda_verdict": eda_verdict,
            "datasheet": None,
            "output_lo": enc["joint_output_lo"],
            "output_hi": enc["joint_output_hi"],
            "output_interval_exact": enc["joint_output_interval_exact"],
            "enclosure": enc,
            "origin_order1_jacobian": jac,
            "is_memory_cell": is_memory_cell,
            "isolated_dark_ticks": int(dark_ticks),
            "max_order1_internal_depth": int(jac["max_order1_dag_rank_depth"]),
            "faults": faults,
            "theorem_fqn": c14_env["theorem_fqn"],
            "interpretation_tier": c14_env["interpretation_tier"],
            "premises_verified": c14_env["premises_verified"],
            "theorem_applicability": c14_env["theorem_applicability"],
            "semantic_c14_v3": c14_env,
        }

    ds_bundle = _theia_core.issue_circuit_chart_datasheet(
        cell_name,
        csr,
        target_coords=out_coords,
        input_intervals=input_port_boxes,
        consumer_class=consumer_class,
        provenance_date=provenance_date,
        g=g,
        g_l=g_l,
        tau=tau,
    )
    return {
        "holds": True,
        "cell_name": cell_name,
        "eda_verdict": eda_verdict,
        "datasheet": ds_bundle["datasheet"],
        "output_lo": ds_bundle["output_lo"],
        "output_hi": ds_bundle["output_hi"],
        "output_interval_exact": ds_bundle["output_interval_exact"],
        "enclosure": ds_bundle["enclosure"],
        "origin_order1_jacobian": jac,
        "is_memory_cell": is_memory_cell,
        "isolated_dark_ticks": int(dark_ticks),
        "max_order1_internal_depth": int(
            jac["max_order1_internal_depth"]
            if "max_order1_internal_depth" in jac
            else jac["max_order1_dag_rank_depth"]
        ),
        "faults": [],
        "theorem_fqn": c14_env["theorem_fqn"],
        "interpretation_tier": c14_env["interpretation_tier"],
        "premises_verified": c14_env["premises_verified"],
        "theorem_applicability": c14_env["theorem_applicability"],
        "semantic_c14_v3": c14_env,
    }


def _check_involution_spec(lr_spec: Any, n_coords: int) -> tuple[bool, str]:
    """Verify sheet `lr_perm` specification in `O(1)` for symbolic bilateral specs or `O(k)` for explicit tuples."""
    if lr_spec in ("bilateral_pairs", "planar_mirror"):
        return (
            n_coords % 2 == 0,
            "symbolic_even_bilateral" if n_coords % 2 == 0 else f"odd n_coords={n_coords} cannot form free bilateral pairs",
        )
    if lr_spec in ("identity", "midline"):
        return (True, "symbolic_identity")
    if isinstance(lr_spec, Sequence):
        perm = [int(x) for x in lr_spec]
        if len(perm) != n_coords:
            return (False, f"len(lr_perm)={len(perm)} != n_coords={n_coords}")
        for idx, p_idx in enumerate(perm):
            if not (0 <= p_idx < n_coords) or perm[p_idx] != idx:
                return (False, f"lr_perm is not an involution at index {idx} -> {p_idx}")
        return (True, "explicit_involution")
    return (False, f"Unsupported lr_perm spec: {lr_spec!r}")


def verify_macro_sheet_netlist(
    sheets: Mapping[str, Mapping[str, Any]],
    tracts: Sequence[Mapping[str, Any]],
    *,
    cell_bundles: Mapping[str, Mapping[str, Any]] | None = None,
    max_dark_ticks_budget: int = 20,
) -> dict[str, Any]:
    """Verify a declarative `Sheet + P1-P7` macro-blueprint in `O(|V_sheets| + |E_tracts|)` time
    (independent of micro-coordinate count `N`, scaling effortlessly to `10^6 - 10^8` coordinates):
      1. Every stamped standard cell holds a valid `certify_standard_cell_datasheet` verdict,
      2. Macro `Order-1` (`sign_s != 0`, `order == 1`) sheet graph is a strict DAG, guaranteeing
         global `J_0 ^ R = 0` nilpotency (`theia_blockTriangular_macroSheet_order1Nilpotency`),
      3. Every sheet `lr_perm` is a valid involution and every `P1-P7` tract commutes with `LR`
         reflection (`theia_additiveLayer_equivariance_composition`),
      4. Declared inter-sheet datasheet boundaries pass `datasheet.compose` (`contract-license`),
      5. Macro-DAG dark-relaxation waterfall clears within `max_dark_ticks_budget`.
    """
    sheet_names = list(sheets.keys())
    sheet_idx = {name: i for i, name in enumerate(sheet_names)}
    cells_map = dict(cell_bundles) if cell_bundles is not None else {}
    faults: list[dict[str, Any]] = []

    total_virtual_coords = 0
    sheet_internal_order1_depth: dict[str, int] = {}
    sheet_dark_ticks: dict[str, int] = {}
    sheet_perms_explicit: dict[str, list[int] | None] = {}

    # 1. Validate sheets & referenced standard-cell datasheets
    for sname, sspec in sheets.items():
        n_c = int(sspec.get("n_coords", 1))
        theia_check(n_c >= 1, "EDA_SHEET_SIZE", f"Sheet {sname} must have n_coords >= 1")
        total_virtual_coords += n_c

        lr_spec = sspec.get("lr_perm", "identity")
        inv_ok, inv_note = _check_involution_spec(lr_spec, n_c)
        if not inv_ok:
            faults.append(
                {
                    "code": "MACRO_SHEET_LR_NOT_INVOLUTION",
                    "sheet": sname,
                    "detail": inv_note,
                }
            )
        sheet_perms_explicit[sname] = (
            [int(x) for x in lr_spec] if isinstance(lr_spec, Sequence) and not isinstance(lr_spec, str) else None
        )

        ctype = sspec.get("cell_type")
        if ctype is not None:
            if ctype not in cells_map or not bool(cells_map[ctype].get("holds")):
                faults.append(
                    {
                        "code": "MACRO_SHEET_UNCERTIFIED_CELL",
                        "sheet": sname,
                        "cell_type": str(ctype),
                    }
                )
                sheet_internal_order1_depth[sname] = 1
                sheet_dark_ticks[sname] = int(sspec.get("dark_clear_ticks", 1))
            else:
                cb = cells_map[ctype]
                sheet_internal_order1_depth[sname] = int(cb.get("max_order1_internal_depth", 0)) + 1
                default_dt = 0 if cb.get("is_memory_cell") else max(1, int(cb.get("isolated_dark_ticks", 1)))
                sheet_dark_ticks[sname] = (
                    int(sspec["dark_clear_ticks"])
                    if "dark_clear_ticks" in sspec and sspec["dark_clear_ticks"] is not None
                    else default_dt
                )
        else:
            sheet_internal_order1_depth[sname] = int(sspec.get("internal_order1_depth", 1))
            sheet_dark_ticks[sname] = int(sspec.get("dark_clear_ticks", 0 if sspec.get("sensory") else 1))

    # 2. Scan macro-tracts (`P1..P7`): build Order-1 graph, dark-waterfall graph, LR checks & datasheet compositions
    order1_adj: dict[int, set[int]] = defaultdict(set)
    order1_self_loop: set[int] = set()
    dark_adj: dict[int, set[int]] = defaultdict(set)
    compositions: list[dict[str, Any]] = []

    for t_i, tr in enumerate(tracts):
        tname = str(tr.get("name", f"tract_{t_i}"))
        tkind = str(tr.get("kind", "P1_topographic"))
        src = str(tr["src"])
        dst = str(tr["dst"])
        theia_check(src in sheet_idx and dst in sheet_idx, "EDA_TRACT_SHEET", f"Tract {tname} references unknown sheet: {src} -> {dst}")
        u_s, v_s = sheet_idx[src], sheet_idx[dst]

        default_order = 2 if tkind in ("P4_multiplicative_gate", "P6_bilinear_matrix") else 1
        default_sign = 0 if tkind in ("P3_divisive_lateral", "P7_global_shunt") else 1
        order = int(tr.get("order", default_order))
        sign_s = int(tr.get("sign_s", default_sign))

        if sign_s != 0 and order == 1:
            order1_adj[u_s].add(v_s)
            if u_s == v_s:
                order1_self_loop.add(u_s)

        is_dark_gated = bool(tr.get("dark_gated", False)) or bool(sheets[src].get("sensory", False))
        if sign_s != 0 and not is_dark_gated and u_s != v_s:
            dark_adj[u_s].add(v_s)

        if not bool(tr.get("lr_equivariant", True)):
            faults.append(
                {
                    "code": "MACRO_TRACT_LR_ASYMMETRY",
                    "tract": tname,
                    "src": src,
                    "dst": dst,
                    "detail": "Tract declared non-equivariant under bilateral reflection",
                }
            )
        wire_pairs = tr.get("wire_pairs")
        if wire_pairs is not None:
            ps = sheet_perms_explicit[src]
            pd = sheet_perms_explicit[dst]
            if ps is not None and pd is not None:
                wset = {(int(a), int(b), int(w)) for a, b, w in wire_pairs}
                for a, b, w in wset:
                    if (ps[a], pd[b], w) not in wset:
                        faults.append(
                            {
                                "code": "MACRO_TRACT_LR_ASYMMETRY",
                                "tract": tname,
                                "src": src,
                                "dst": dst,
                                "detail": f"Mirror wire ({ps[a]}, {pd[b]}, {w}) missing for ({a}, {b}, {w})",
                            }
                        )
                        break

        adm_iv = tr.get("consumer_admitted_interval")
        src_cell = sheets[src].get("cell_type")
        dst_cell = sheets[dst].get("cell_type")
        if adm_iv is not None and src_cell in cells_map and dst_cell in cells_map:
            pb = cells_map[src_cell]
            cb = cells_map[dst_cell]
            if pb.get("holds") and cb.get("holds"):
                comp_res = _theia_core.compose_circuit_chart_datasheets(
                    pb,
                    cb,
                    consumer_admitted_interval=adm_iv,
                    bridge_name=tname,
                )
                compositions.append(comp_res)
                if not comp_res["holds"]:
                    faults.append(
                        {
                            "code": "MACRO_TRACT_BASIN_COVERAGE_REFUSED",
                            "tract": tname,
                            "src": src,
                            "dst": dst,
                            "refusal_detail": comp_res["refusal_detail"],
                        }
                    )

    # 3. Check macro Order-1 DAG nilpotency & compute composite rank ceiling `R` (`J_0 ^ R = 0`)
    o1_sccs = _tarjan_sccs_local(len(sheet_names), {u: sorted(vs) for u, vs in order1_adj.items()})
    macro_order1_cycles: list[list[str]] = []
    for comp in o1_sccs:
        if len(comp) >= 2 or (len(comp) == 1 and comp[0] in order1_self_loop):
            macro_order1_cycles.append([sheet_names[u] for u in comp])

    if macro_order1_cycles:
        faults.append(
            {
                "code": "MACRO_ORDER1_STRONG_LOOP",
                "cycles": macro_order1_cycles,
            }
        )

    nilpotency_rank_bound = 0
    if not macro_order1_cycles and sheet_names:
        dp_rank = [sheet_internal_order1_depth[sname] for sname in sheet_names]
        for comp in reversed(o1_sccs):
            u = comp[0]
            for v in sorted(order1_adj.get(u, ())):
                cand = dp_rank[u] + sheet_internal_order1_depth[sheet_names[v]]
                if cand > dp_rank[v]:
                    dp_rank[v] = cand
        nilpotency_rank_bound = max(dp_rank, default=0)

    # 4. Macro dark-waterfall longest-path budget
    d_sccs = _tarjan_sccs_local(len(sheet_names), {u: sorted(vs) for u, vs in dark_adj.items()})
    d_comp_of = {u: cid for cid, comp in enumerate(d_sccs) for u in comp}
    d_weight = [sum(sheet_dark_ticks[sheet_names[u]] for u in comp) for comp in d_sccs]
    d_cadj: dict[int, set[int]] = defaultdict(set)
    for u, vs in dark_adj.items():
        for v in vs:
            if d_comp_of[u] != d_comp_of[v]:
                d_cadj[d_comp_of[u]].add(d_comp_of[v])

    dp_dark = list(d_weight)
    for cid in range(len(d_sccs) - 1, -1, -1):
        for nxt in sorted(d_cadj.get(cid, ())):
            if dp_dark[cid] + d_weight[nxt] > dp_dark[nxt]:
                dp_dark[nxt] = dp_dark[cid] + d_weight[nxt]
    worst_macro_dark_ticks = max(dp_dark, default=0)

    if worst_macro_dark_ticks > int(max_dark_ticks_budget):
        faults.append(
            {
                "code": "MACRO_DARK_WATERFALL_EXCEEDED",
                "worst_macro_dark_ticks": int(worst_macro_dark_ticks),
                "budget": int(max_dark_ticks_budget),
            }
        )

    c14_macro = build_silicon_semantic_c14_v3_receipt(
        callable_name="verify_macro_sheet_netlist",
        theorem_fqn=DEFAULT_SILICON_THEOREMS["verify_macro_sheet_netlist"],
        interpretation_tier="compositional_algebra_law",
        premise_discharge={
            "macro_order1_dag": {
                "provenance": "verified",
                "discharged": len(macro_order1_cycles) == 0,
                "detail": f"n_cycles={len(macro_order1_cycles)}",
            },
            "macro_dark_waterfall_within_budget": {
                "provenance": "verified",
                "discharged": worst_macro_dark_ticks <= int(max_dark_ticks_budget),
                "detail": f"worst_macro_dark_ticks={worst_macro_dark_ticks}, budget={int(max_dark_ticks_budget)}",
            },
            "zero_netlist_faults": {
                "provenance": "verified",
                "discharged": len(faults) == 0,
                "detail": f"n_faults={len(faults)}",
            },
        },
        summary={
            "n_sheets": len(sheet_names),
            "n_tracts": len(tracts),
            "all_green": len(faults) == 0,
            "worst_macro_dark_ticks": int(worst_macro_dark_ticks),
        },
        measurement_available=True,
        measured_conclusion_holds=len(faults) == 0,
    )

    return {
        "schema": THEIA_SCHEMA_VERSION,
        "n_sheets": len(sheet_names),
        "n_tracts": len(tracts),
        "total_virtual_coords": int(total_virtual_coords),
        "is_macro_order1_dag": len(macro_order1_cycles) == 0,
        "macro_order1_cycles": macro_order1_cycles,
        "global_jacobian_nilpotency_exponent_bound": int(nilpotency_rank_bound),
        "worst_macro_dark_ticks": int(worst_macro_dark_ticks),
        "max_dark_ticks_budget": int(max_dark_ticks_budget),
        "n_composed_tract_datasheets": len(compositions),
        "tract_compositions": compositions,
        "faults": faults,
        "all_green": len(faults) == 0,
        "certificate_status": "exact" if len(faults) == 0 else "refused",
        "arithmetic": "exact_fraction",
        "theorem_fqn": c14_macro["theorem_fqn"],
        "interpretation_tier": c14_macro["interpretation_tier"],
        "premises_verified": c14_macro["premises_verified"],
        "theorem_applicability": c14_macro["theorem_applicability"],
        "semantic_c14_v3": c14_macro,
        "lean_backing": [
            "OneLawCausalEmergenceAndReadout.theia_blockTriangular_macroSheet_order1Nilpotency",
            "OneLawCausalEmergenceAndReadout.theia_additiveLayer_equivariance_composition",
            "OneLawCausalEmergenceAndReadout.theia_ol1ChartChain_stageLicenseTransfer",
        ],
    }


__all__ = [
    "EDACertificateVerdict",
    "certify_standard_cell_datasheet",
    "verify_macro_sheet_netlist",
]
