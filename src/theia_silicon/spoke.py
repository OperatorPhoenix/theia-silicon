"""theia_silicon.spoke -- Dynamic THEIA Studio Plugin (`entry_points(group='theia_dynamics.spokes')`).

Exposes `SiliconSpoke` (`get_spoke()` / `SPOKE`) implementing `theia.core.spokes.TheiaSpoke`:
  - Curated Digital Silicon & Compilers Studio presets (subtractor, Hamming ECC,
    Horn-SAT, Minsky machine, ROBDD valve guard, verified S_5 selective SSM),
  - Plain-English guides + Findings Atlas entries,
  - Proof-backed `SILICON_DEMOS`,
  - API routes (`/api/spokes/silicon/*` plus backward-compatible `/api/compile`,
    `/api/compile_qdi_or_robdd`, `/api/export_physical` legacy aliases),
  - Offline zero-CDN Studio `Silicon` drawer (`SpokeDrawerSpec`).

Zero bare `assert`s (`-B -O`-safe; fails closed via `theia_check` / `TheiaRefusal`).
"""
from __future__ import annotations

from fractions import Fraction
import html
import re
from typing import Any, Mapping, Sequence

from theia_dynamics.core.schema import (
    CircuitTerm,
    TheiaRefusal,
    build_csr_from_incoming,
    coerce_exact_fraction,
    csr_to_exact_incoming,
    decode_edge_meta,
    edge_factors,
    theia_check,
)
from theia_dynamics.core.spokes import (
    SpokeDemoSpec,
    SpokeDrawerSpec,
    SpokeManifest,
    SpokeRoute,
    TheiaSpoke,
)

from .benchmarks import BENCHMARK_CATALOG, BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM
from .compiler import (
    compile_program_to_theia,
    compute_outer_compile_decision_projection_sha256,
)
from .demos import SILICON_DEMOS
from .eda import certify_standard_cell_datasheet, verify_macro_sheet_netlist
from .fsm_and_blocks import (
    BoundedLoopSpec,
    BranchModuleSpec,
    FanoutBankSpec,
    GatedBridgeSpec,
    MINSKY_PRESET_PROGRAMS,
    MachineSpec,
    RingSequencerSpec,
    RuleCheckSpec,
    S5_GENERATORS,
    SharedPoolAuditSpec,
    SubroutineSpec,
    audit_landauer_shunt_erasure_joule_heat,
    compile_boolean_expr_to_robdd,
    compile_clockless_minsky_machine_hypergraph,
    compile_clockless_rule110_ca_ring,
    compile_clockless_shortest_path_hypergraph,
    compile_horn_sat_to_nonnegative_circuit,
    compile_lossfree_moe_router_hypergraph,
    compile_machine,
    compile_qdi_block,
    compile_robdd_to_nonnegative_circuit,
    compile_selective_s5_ssm_hypergraph,
    compile_stratified_datalog_hypergraph,
    compile_tanner_ldpc_hypergraph,
    compile_tropical_viterbi_trellis_hypergraph,
    export_mass_action_crn,
    export_passive_kirchhoff_crossbar,
    export_synthesizable_verilog,
    parse_horn_clauses_text,
    run_clockless_minsky_autonomous,
    solve_horn_sat_nonnegative,
    solve_stratified_datalog_nonnegative,
    verify_synthesizable_verilog_parity,
)


def _parse_frac(raw: Any, default: Fraction = Fraction(0, 1)) -> Fraction:
    if raw is None or raw == "":
        return default
    return coerce_exact_fraction(raw)


def _compiled_block_to_preset(
    preset_id: str,
    category: str,
    title: str,
    law_summary: str,
    res: Mapping[str, Any],
    *,
    probes: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    n = int(res["n_coords"])
    nodes = [
        {
            "label": str(res["labels"][i]),
            "role": str(res["roles"][i]),
            "x": float(res["positions"][i][0]),
            "y": float(res["positions"][i][1]),
            "z": str(round(float(res["default_z"][i]), 6)),
            "u": str(round(float(res["default_u"][i]), 6)),
            "theta": 0.5,
        }
        for i in range(n)
    ]
    edges = [
        {"target": tgt, "sign": int(t.sign), "mult": int(t.mult), "factors": list(t.factors)}
        for tgt, row in enumerate(res["incoming"])
        for t in row
    ]
    return {
        "id": preset_id,
        "spoke_id": "silicon",
        "category": category,
        "title": title,
        "law_summary": law_summary,
        "rate": 1.0,
        "schedule": "jacobi",
        "nodes": nodes,
        "edges": edges,
        "probes": list(probes),
    }


def _parse_canvas_graph(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[CircuitTerm]], list[Fraction], list[Fraction]]:
    nodes = list(payload.get("nodes", []))
    edges = list(payload.get("edges", []))
    n = len(nodes)
    theia_check(n >= 1, "SILICON-EMPTY-GRAPH", "Graph payload must contain at least one node")
    incoming: list[list[CircuitTerm]] = [[] for _ in range(n)]
    for e in edges:
        tgt = int(e["target"])
        sg = int(e["sign"])
        mult = int(e["mult"])
        facs = tuple(int(f) for f in e["factors"])
        theia_check(0 <= tgt < n, "SILICON-EDGE-TGT", f"Target {tgt} out of range 0..{n - 1}")
        incoming[tgt].append(CircuitTerm(sg, mult, facs))
    z_vec = [_parse_frac(nd.get("z", "0")) for nd in nodes]
    u_vec = [_parse_frac(nd.get("u", "0")) for nd in nodes]
    return nodes, edges, incoming, z_vec, u_vec


# =============================================================================
# Spoke HTTP Route Handlers
# =============================================================================


def api_silicon_compile_fsm(payload: dict[str, Any]) -> dict[str, Any]:
    """Compile a declarative `MachineSpec` JSON into a certified non-negative hypergraph."""
    spec_d = payload.get("spec", payload)
    rings = [
        RingSequencerSpec(
            name=str(r.get("name", "ring")),
            m_fwd=int(r.get("m_fwd", 4)),
            d_erase=int(r.get("d_erase", 6)),
            with_brake=bool(r.get("with_brake", True)),
        )
        for r in spec_d.get("rings", [])
    ]
    branches = [
        BranchModuleSpec(name=str(b.get("name", "branch")), d_sw=int(b.get("d_sw", 8)))
        for b in spec_d.get("branches", [])
    ]
    loops = [
        BoundedLoopSpec(name=str(lp.get("name", "loop")), k_iters=int(lp.get("k_iters", 3)))
        for lp in spec_d.get("loops", [])
    ]
    subs = [
        SubroutineSpec(
            name=str(s.get("name", "sub")),
            ret_backload_mult=int(s.get("ret_backload_mult", 1)),
            ret_backload_order=int(s.get("ret_backload_order", 2)),
        )
        for s in spec_d.get("subroutines", [])
    ]
    banks = [
        FanoutBankSpec(
            name=str(fb.get("name", "bank")),
            n_pegs=int(fb.get("n_pegs", 2)),
            m_s=int(fb.get("m_s", 8)),
            consumer_backloads=[(int(m), _parse_frac(v)) for m, v in fb.get("consumer_backloads", [])],
        )
        for fb in spec_d.get("fanout_banks", [])
    ]
    spills = [
        SharedPoolAuditSpec(
            name=str(sp.get("name", "pool")),
            base_mult=int(sp.get("base_mult", 6)),
            base_src_val=_parse_frac(sp.get("base_src_val", "3/4")),
            theta=_parse_frac(sp.get("theta", "1/2")),
            consumer_loads=[_parse_frac(x) for x in sp.get("consumer_loads", [])],
        )
        for sp in spec_d.get("spillover_audits", [])
    ]
    bridges = [
        GatedBridgeSpec(
            src_module=str(br["src_module"]),
            src_port=str(br["src_port"]),
            dst_module=str(br["dst_module"]),
            dst_port=str(br["dst_port"]),
            gate_module=str(br["gate_module"]),
            gate_port=str(br["gate_port"]),
            sign=int(br["sign"]),
            mult=int(br["mult"]),
        )
        for br in spec_d.get("bridges", [])
    ]
    rules = [
        RuleCheckSpec(
            name=str(rc["name"]),
            context_key=str(rc["context_key"]),
            target_module=str(rc["target_module"]),
            target_port=str(rc["target_port"]),
            direction=str(rc["direction"]),
            threshold=_parse_frac(rc["threshold"]),
        )
        for rc in spec_d.get("rule_checks", [])
    ]
    pad_to = spec_d.get("pad_to_n")
    spec = MachineSpec(
        name=str(spec_d.get("name", "silicon_compiled_fsm")),
        rings=rings,
        branches=branches,
        loops=loops,
        subroutines=subs,
        fanout_banks=banks,
        spillover_audits=spills,
        bridges=bridges,
        rule_checks=rules,
        pad_to_n=None if pad_to in (None, "", 0) else int(pad_to),
    )

    res = compile_machine(spec)
    if res["status"] != "COMPILED_CERTIFIED":
        return {
            "status": "REFUSED",
            "violations": res.get("violations", []),
            "certificates": res.get("certificates", {}),
        }

    csr = res["csr"]
    n = csr.n_coords
    port_names = [""] * n
    for (mod, pname), idx in res["ports"].items():
        port_names[idx] = f"{mod}.{pname}"

    cols = max(4, min(8, (n + 2) // 3))
    x0, dx = 100.0, 760.0 / max(1, cols - 1)
    y0, dy = 80.0, 100.0
    out_nodes: list[dict[str, Any]] = []
    for i in range(n):
        nm = port_names[i] or f"z{i}"
        row, col = divmod(i, cols)
        role = (
            "clock"
            if ("P_" in nm or "CLK" in nm)
            else (
                "context"
                if ("CTX" in nm or "BRAKE" in nm or "HALT" in nm)
                else ("memory" if ("RET" in nm or "C_" in nm or "PEG" in nm) else "relay")
            )
        )
        out_nodes.append({"label": nm, "role": role, "x": x0 + col * dx, "y": y0 + row * dy, "z": "0", "u": "0", "theta": 0.45})

    out_edges: list[dict[str, Any]] = []
    for tgt in range(n):
        lo, hi = int(csr.row_off[tgt]), int(csr.row_off[tgt + 1])
        for e_idx in range(lo, hi):
            s, m = decode_edge_meta(int(csr.edges["meta"][e_idx]))
            out_edges.append({"target": tgt, "sign": s, "mult": m, "factors": edge_factors(csr.edges, e_idx)})

    return {
        "status": "CERTIFIED",
        "name": spec.name,
        "n_coords": n,
        "n_edges": len(out_edges),
        "certificates": res["certificates"],
        "nodes": out_nodes,
        "edges": out_edges,
    }


def api_silicon_compile_qdi_or_robdd(payload: dict[str, Any]) -> dict[str, Any]:
    """Compile a clockless QDI primitive, ROBDD, Horn-SAT, Rule-110, S5 SSM, Minsky, LDPC, Datalog, or Viterbi block."""
    mode = str(payload.get("mode", "qdi")).strip().lower()
    if mode == "qdi":
        kind = str(payload.get("kind", "muller_c"))
        res = compile_qdi_block(
            kind,
            a_val=int(payload.get("a_val", 5)),
            b_val=int(payload.get("b_val", 9)),
            subtract=bool(payload.get("subtract", True)),
            quadratic_clear=bool(payload.get("quadratic_clear", True)),
            quadratic_full_swing=bool(payload.get("quadratic_full_swing", True)),
        )
        title = f"QDI · {res['kind']} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = f"Certified non-negative QDI hardware primitive ({', '.join(res['meta'].get('theorems', []))})."
    elif mode == "robdd":
        expr = str(payload.get("expr", "(a ^ b) & c"))
        bdd, vnames = compile_boolean_expr_to_robdd(expr)
        bits_raw = payload.get("input_bits")
        bits = [int(x) & 1 for x in bits_raw] if isinstance(bits_raw, list) else None
        res = compile_robdd_to_nonnegative_circuit(bdd, var_names=vnames, input_bits=bits)
        title = f"ROBDD · {expr} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = (
            f"Pure-Excitatory (s=+1 ONLY, m=8, k in {{2,3}}) Shannon-MUX ROBDD "
            f"({res['n_internal_bdd_nodes']} internal BDD nodes, settle={res['settle_ticks']}t)."
        )
    elif mode == "horn_sat":
        clauses_txt = str(payload.get("clauses_text", "x0; x1; x0 & x1 => x2; x1 & x2 => x3; x4 => x5; x5 => x4; x3 & x4 => FALSE"))
        n_vars, clauses = parse_horn_clauses_text(clauses_txt)
        sol = solve_horn_sat_nonnegative(n_vars, clauses)
        res = dict(sol["compiled"])
        title = f"Horn-SAT · {sol['status']} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = (
            f"Knaster-Tarski Pure-Excitatory (s=+1 ONLY) Horn-SAT ({sol['status']}: "
            f"minimal_true={sol['minimal_true_vars']}, exact_zero={sol['unprovable_exact_zero_vars']})."
        )
        res["horn_solution"] = {k: v for k, v in sol.items() if k != "compiled"}
    elif mode == "rule110":
        w = max(4, min(16, int(payload.get("width", 6))))
        g_cnt = max(1, min(6, int(payload.get("max_gens", 2))))
        bits_raw = payload.get("init_bits")
        bits = [int(x) & 1 for x in bits_raw] if isinstance(bits_raw, list) else None
        res = compile_clockless_rule110_ca_ring(w, g_cnt, init_bits=bits)
        title = f"Rule-110 Universal CA · W={w}, G={g_cnt} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = f"Autonomous Clockless (u=0, s in {{0,+1}}) Master-Slave Rule-110 Ring (expected={res['expected_final_bits']})."
    elif mode == "shortest_path":
        n_v = max(2, min(16, int(payload.get("n_verts", 4))))
        raw_edges = payload.get("undirected_edges", [[0, 1], [1, 2], [2, 3], [0, 3]])
        undir = [(int(e[0]), int(e[1])) for e in raw_edges]
        raw_blk = payload.get("blocked_edges", [[0, 3]])
        blk = [(int(e[0]), int(e[1])) for e in raw_blk]
        res = compile_clockless_shortest_path_hypergraph(n_v, undir, source=int(payload.get("source", 0)), blocked_edges=blk)
        title = f"Shortest-Path Wavefront · {n_v}V ({res['n_coords']}N, {res['n_edges']}E)"
        summary = "Clockless Non-Negative Shortest-Path Wavefront + Cycle-Free Predecessor Lock."
    elif mode == "s5_ssm":
        tok = str(payload.get("token_perm", "ROT012")).strip().upper()
        if tok not in S5_GENERATORS:
            tok = "ROT012"
        res = compile_selective_s5_ssm_hypergraph(token_perm=tok)
        title = f"Non-Abelian S_5 Selective SSM · {tok} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = f"120-State NC^1 Selective Permutation Tracker (expected={res['expected_composed_perm']}, 0.0 No-Op decay)."
    elif mode == "moe_router":
        m_exp = max(2, min(16, int(payload.get("n_experts", 8))))
        res = compile_lossfree_moe_router_hypergraph(
            n_experts=m_exp,
            pool_inhibition=_parse_frac(payload.get("pool_inhibition", "4/11"), Fraction(4, 11)),
            target_equalized_rate=_parse_frac(payload.get("target_equalized_rate", "1/3"), Fraction(1, 3))
            if payload.get("equalize", True)
            else None,
        )
        title = f"Loss-Free Top-k MoE Router · M={m_exp} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = "Globally (1/g_L)-Lipschitz Continuous Top-k MoE Router + Exact Fatigue-Shunt Rate Equalization."
    elif mode == "minsky_machine":
        prog_nm = str(payload.get("minsky_program", "add_2_plus_2")).strip()
        if prog_nm not in MINSKY_PRESET_PROGRAMS:
            prog_nm = "add_2_plus_2"
        res = dict(compile_clockless_minsky_machine_hypergraph(prog_nm))
        run_rep = run_clockless_minsky_autonomous(res)
        res["minsky_verification"] = {k: v for k, v in run_rep.items() if k != "final_z"}
        title = f"Autonomous Minsky Machine · {prog_nm} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = (
            f"Clockless u=0 Dual-Rail 4-Phase QDI 2-Counter Minsky Machine "
            f"(halted in {run_rep['ticks']}t -> C0={run_rep['final_c0']}, C1={run_rep['final_c1']})."
        )
    elif mode == "tanner_ldpc":
        raw_cb = payload.get("corrupted_bits", [2, 11])
        if isinstance(raw_cb, str):
            cb = [int(x.strip()) for x in raw_cb.split(",") if x.strip().isdigit() and 0 <= int(x.strip()) < 16]
        else:
            cb = [int(x) for x in raw_cb if 0 <= int(x) < 16]
        res = compile_tanner_ldpc_hypergraph(corrupted_bits=cb or [2, 11])
        title = f"Girth-6 Tanner LDPC 2-Bit ECC · Corrupt={res['corrupted_bits']} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = "Pure Non-Negative Circulant {0,1,3,7} mod 16 Dual-Rail LDPC (137/137 0/1/2-bit recovery)."
    elif mode == "stratified_datalog":
        n_ent = max(3, min(6, int(payload.get("n_entities", 5))))
        edges_dl = [(i, (i + 1) % min(3, n_ent)) for i in range(min(3, n_ent))] + [(i, i + 1) for i in range(2, n_ent - 1)]
        cands_dl = [(0, n_ent - 1), (n_ent - 1, 0), (n_ent - 2, 1)]
        res = dict(compile_stratified_datalog_hypergraph(n_entities=n_ent, base_edges=edges_dl, candidate_pairs=cands_dl))
        sol_dl = solve_stratified_datalog_nonnegative(res)
        res["datalog_solution"] = {k: v for k, v in sol_dl.items() if k != "final_z"}
        title = f"Stratified Datalog Equi-Join + Anti-Join · V={n_ent} ({res['n_coords']}N, {res['n_edges']}E)"
        summary = f"First-Order Relational Datalog (0 hallucinations, Anti-Join={sol_dl['derived_antijoin']})."
    elif mode == "tropical_viterbi":
        res = compile_tropical_viterbi_trellis_hypergraph()
        title = f"Zero-Log-NaN Tropical Viterbi Trellis ({res['n_coords']}N, {res['n_edges']}E)"
        summary = "Order-3 Non-Negative Viterbi Trellis Column (exact 0.0 forbidden-transition pruning)."
    else:
        theia_check(False, "SILICON-COMPILE-MODE", f"Unknown Silicon compile mode {mode!r}")
        res = {}
        title = ""
        summary = ""

    out_nodes = [
        {
            "label": res["labels"][i],
            "role": res["roles"][i],
            "x": float(res["positions"][i][0]),
            "y": float(res["positions"][i][1]),
            "z": str(round(float(res["default_z"][i]), 6)),
            "u": str(round(float(res["default_u"][i]), 6)),
            "theta": 0.5,
        }
        for i in range(res["n_coords"])
    ]
    out_edges = [
        {"target": tgt, "sign": t.sign, "mult": t.mult, "factors": list(t.factors)}
        for tgt, row in enumerate(res["incoming"])
        for t in row
    ]
    return {
        "status": "CERTIFIED",
        "mode": mode,
        "title": title,
        "law_summary": summary,
        "n_coords": res["n_coords"],
        "n_edges": res["n_edges"],
        "settle_ticks": int(res.get("settle_ticks", 12)),
        "root_rails": list(res["root_rails"]) if "root_rails" in res else None,
        "var_names": res.get("var_names"),
        "horn_solution": res.get("horn_solution"),
        "datalog_solution": res.get("datalog_solution"),
        "minsky_verification": res.get("minsky_verification"),
        "nodes": out_nodes,
        "edges": out_edges,
    }


def api_silicon_export_physical(payload: dict[str, Any]) -> dict[str, Any]:
    """Export a canvas schematic to Mass-Action CRN, Passive Kirchhoff Crossbar, Landauer Audit & Verilog RTL."""
    nodes, edges, incoming, z_vec, u_vec = _parse_canvas_graph(payload)
    mm_eps = _parse_frac(payload.get("mismatch_eps", "1/10"), Fraction(1, 10))
    z_nonneg = [max(Fraction(0), v) for v in z_vec]
    u_nonneg = [max(Fraction(0), v) for v in u_vec]
    crn = export_mass_action_crn(incoming, z=z_nonneg, u=u_nonneg, max_preview_reactions=24)
    kcl = export_passive_kirchhoff_crossbar(incoming, z=z_vec, u=u_vec, mismatch_eps=mm_eps)
    landauer = audit_landauer_shunt_erasure_joule_heat()

    has_neg_or_over8 = any(int(e["sign"]) < 0 or int(e["mult"]) > 8 for e in edges)
    if has_neg_or_over8:
        verilog_out: dict[str, Any] = {
            "status": "REQUIRES_POSITIVE_CONE_MULT_LE_8",
            "detail": "Synthesizable non-negative Verilog RTL requires s in {0, +1} and 1 <= mult <= 8.",
        }
    else:
        v_mode = str(payload.get("verilog_mode", "q8_16")).strip().lower()
        if v_mode not in ("q8_16", "dual_rail_lut"):
            v_mode = "q8_16"
        mod_nm = str(payload.get("module_name", "theia_nonnegative_rtl"))
        stim = [u_nonneg for _ in range(4)]
        target_dict = {
            "incoming": incoming,
            "labels": [str(nd.get("label", f"z{i}")) for i, nd in enumerate(nodes)],
        }
        v_exp = export_synthesizable_verilog(
            target_dict,
            module_name=mod_nm,
            mode=v_mode,
            initial_z=z_nonneg,
            stimulus_u=stim,
        )
        v_par = verify_synthesizable_verilog_parity(
            target_dict,
            initial_z=z_nonneg,
            stimulus_u=stim,
        )
        verilog_out = {
            "status": v_exp["status"],
            "module_name": v_exp["module_name"],
            "mode": v_exp["mode"],
            "n_coords": v_exp["n_coords"],
            "golden_steps": v_exp["golden_steps"],
            "verilog_rtl": v_exp["verilog_rtl"],
            "verilog_testbench": v_exp["verilog_testbench"],
            "parity": v_par,
        }

    return {
        "status": "OK",
        "crn": crn,
        "kirchhoff": kcl,
        "landauer_erasure": landauer,
        "verilog": verilog_out,
    }


def _safe_verilog_module_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw).strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"theia_{cleaned or 'circuit'}"
    return cleaned.lower()


def _bundle_to_bench_preset(bundle: Any) -> dict[str, Any]:
    """Convert a compiled `TheiaCircuit` + `TheiaProgramSymbolMap` into a Bench-ready Studio preset."""
    csr = bundle.reduced_csr
    n = int(csr.n_coords)
    sens_set = {int(i) for i in csr.sens_idx.tolist()}
    mot_set = {int(i) for i in csr.mot_idx.tolist()}

    coord_label: dict[int, str] = {}
    coord_role: dict[int, str] = {}
    for sym in bundle.symbol_map.symbols:
        if sym.eliminated:
            continue
        r_map = "context" if sym.role == "input" else ("memory" if sym.role == "state" else "action")
        for b_idx, c_pair in enumerate(sym.rail_coords):
            for rail_i, coord in enumerate(c_pair):
                ci = int(coord)
                if 0 <= ci < n:
                    coord_label[ci] = f"{sym.source_var}[{b_idx}]_{rail_i}"
                    coord_role[ci] = r_map

    buckets: dict[str, list[int]] = {"context": [], "memory": [], "relay": [], "action": []}
    for i in range(n):
        role = coord_role.get(i)
        if role is None:
            role = "context" if i in sens_set else ("action" if i in mot_set else "relay")
        buckets[role].append(i)

    pos: dict[int, tuple[float, float]] = {}
    band_x = {"context": 90.0, "memory": 310.0, "relay": 560.0, "action": 860.0}
    for role, idxs in buckets.items():
        if not idxs:
            continue
        cols = 1 if len(idxs) <= 14 else (2 if len(idxs) <= 40 else (4 if len(idxs) <= 140 else 8))
        rows = max(1, (len(idxs) + cols - 1) // cols)
        x_base = band_x[role]
        dx = 52.0 if cols > 1 else 0.0
        dy = max(24.0, min(64.0, 560.0 / max(1, rows)))
        for k, ci in enumerate(idxs):
            r_i, c_i = divmod(k, cols)
            pos[ci] = (round(x_base + c_i * dx, 1), round(60.0 + r_i * dy, 1))

    nodes: list[dict[str, Any]] = []
    for i in range(n):
        role = coord_role.get(i) or ("context" if i in sens_set else ("action" if i in mot_set else "relay"))
        xp, yp = pos.get(i, (480.0, 260.0))
        nodes.append(
            {
                "label": coord_label.get(i, f"z{i}"),
                "role": role,
                "x": xp,
                "y": yp,
                "z": "0",
                "u": "0",
                "theta": 0.5,
            }
        )

    edges: list[dict[str, Any]] = []
    for tgt in range(n):
        lo, hi = int(csr.row_off[tgt]), int(csr.row_off[tgt + 1])
        for e_idx in range(lo, hi):
            sg, mult = decode_edge_meta(int(csr.edges["meta"][e_idx]))
            edges.append({"target": tgt, "sign": sg, "mult": mult, "factors": edge_factors(csr.edges, e_idx)})

    led = bundle.symbol_map.reduction_ledger
    if led.quotient_certificate_status == "exact":
        quotient_desc = f"exact behavioral quotienting ({int(led.bisimulation_macro_classes)} macro classes)"
    else:
        reasons_txt = ", ".join(led.incompleteness_reasons) or "budget_exhausted"
        quotient_desc = (
            f"bounded_incomplete quotient (>={int(led.bisimulation_macro_classes)} macro classes; "
            f"reasons: {reasons_txt})"
        )
    return {
        "id": f"silicon_prog_{_safe_verilog_module_name(bundle.ir.name)}",
        "spoke_id": "silicon",
        "category": "Compiled Python",
        "title": f"{bundle.ir.name} ({led.raw_state_bits}->{led.reduced_state_bits} state bits, {n} nodes)",
        "law_summary": (
            f"Stripped {len(led.eliminated_vars)} dead/cloned register(s) "
            f"({led.raw_coords}->{led.reduced_coords} coords) via {quotient_desc}."
        ),
        "rate": 1.0,
        "schedule": "jacobi",
        "nodes": nodes,
        "edges": edges,
        "probes": [],
    }


def api_silicon_compile_program(payload: dict[str, Any]) -> dict[str, Any]:
    """Compile a typed bounded Python program (or named clean-room benchmark) to TheiaCircuit + symbol map + Bench preset."""
    bench_id = payload.get("benchmark_id")
    raw_src = payload.get("source")
    if bench_id and not raw_src:
        theia_check(str(bench_id) in BENCHMARK_CATALOG, "SILICON-BENCH-ID", f"Unknown benchmark_id {bench_id!r}")
        entry = BENCHMARK_CATALOG[str(bench_id)]
        source = entry["source"]
        prog_name = str(payload.get("name") or entry["name"])
        default_lowering = str(entry.get("recommended_lowering", "mode_a"))
    else:
        source = str(raw_src or BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM)
        prog_name = str(payload.get("name") or (BENCHMARK_CATALOG[str(bench_id)]["name"] if bench_id in BENCHMARK_CATALOG else "custom_silicon_program"))
        default_lowering = "hybrid_auto" if "bounded_fuel" in source else "mode_a"

    lowering_mode = str(payload.get("lowering_mode") or default_lowering)
    if lowering_mode == "auto":
        lowering_mode = default_lowering
    quotient_backend = str(payload.get("quotient_backend") or "auto")
    verify_exact = bool(payload.get("verify_exact_fraction", True))
    return_refusal_json = bool(payload.get("return_refusal_json", False))
    max_macro_classes_peel = int(payload.get("max_macro_classes_peel", 1024))
    max_reach_steps = int(payload.get("max_reach_steps", 1024))
    max_bisim_horizon = int(payload.get("max_bisim_horizon", 128))
    max_bdd_nodes = int(payload.get("max_bdd_nodes", 200_000))

    try:
        bundle = compile_program_to_theia(
            source,
            name=prog_name,
            lowering_mode=lowering_mode,
            quotient_backend=quotient_backend,
            verify_exact_fraction=verify_exact,
            max_macro_classes_peel=max_macro_classes_peel,
            max_reach_steps=max_reach_steps,
            max_bisim_horizon=max_bisim_horizon,
            max_bdd_nodes=max_bdd_nodes,
        )
    except (TheiaRefusal, SyntaxError, ValueError) as exc:
        if not return_refusal_json:
            raise
        return {
            "status": "REFUSED",
            "program_name": prog_name,
            "error": str(exc),
        }

    led = bundle.symbol_map.reduction_ledger
    raw_bits = int(led.raw_state_bits)
    red_bits = int(led.reduced_state_bits)
    raw_c = int(bundle.raw_csr.n_coords)
    red_c = int(bundle.reduced_csr.n_coords)
    surviving_vars = sorted(
        {
            s.source_var
            for s in bundle.symbol_map.symbols
            if s.role == "state" and not s.eliminated
        }
    )
    certs_out = [
        {
            "var_name": c.var_name,
            "kind": c.kind,
            "divergence_horizon_k": int(c.divergence_horizon_k),
            "output_pin": c.output_pin,
            "witness_steps": len(c.input_sequence) if isinstance(c.input_sequence, (list, tuple)) else 0,
        }
        for c in bundle.symbol_map.incompressibility_certificates
    ]
    drc = bundle.symbol_map.preflight_drc or {}
    drc_ok = bool(drc.get("all_pass", drc.get("ok", True)))
    macro_classes_disp = (
        f"{int(led.bisimulation_macro_classes)} (exact)"
        if led.bisimulation_classes_exact
        else f"bounded_incomplete (>={int(led.bisimulation_macro_classes)})"
    )

    out: dict[str, Any] = {
        "status": "COMPILED",
        "program_name": bundle.ir.name,
        "lowering_mode": bundle.symbol_map.lowering_mode,
        "raw_coords": raw_c,
        "reduced_coords": red_c,
        "raw_edges": int(bundle.raw_csr.edges.size),
        "reduced_edges": int(bundle.reduced_csr.edges.size),
        "symbol_map": bundle.symbol_map.to_json(),
        "bloat_summary": {
            "declared_state_bits": raw_bits,
            "surviving_state_bits": red_bits,
            "eliminated_state_bits": max(0, raw_bits - red_bits),
            "bit_reduction_pct": round(100.0 * max(0, raw_bits - red_bits) / max(1, raw_bits), 1),
            "raw_coords": raw_c,
            "reduced_coords": red_c,
            "coord_reduction_pct": round(100.0 * max(0, raw_c - red_c) / max(1, raw_c), 1),
            "raw_edges": int(bundle.raw_csr.edges.size),
            "reduced_edges": int(bundle.reduced_csr.edges.size),
            "bisimulation_macro_classes": int(led.bisimulation_macro_classes),
            "bisimulation_macro_classes_display": macro_classes_disp,
            "bisimulation_classes_exact": bool(led.bisimulation_classes_exact),
            "quotient_certificate_status": led.quotient_certificate_status,
            "reachability_closed": bool(led.reachability_closed),
            "refinement_stabilized": bool(led.refinement_stabilized),
            "peel_complete": bool(led.peel_complete),
            "incompleteness_reasons": list(led.incompleteness_reasons),
            "quotient_budgets": dict(led.quotient_budgets),
            "trajectory_replay_status": bundle.symbol_map.equivalence_receipt.get("trajectory_replay_status"),
            "certificate_integrity_sha256": bundle.symbol_map.certificate_integrity_sha256,
            "eliminated_vars": list(led.eliminated_vars),
            "surviving_vars": surviving_vars,
            "incompressibility_certificates": certs_out,
            "preflight_drc_ok": drc_ok,
            "exact_parity_verified": verify_exact,
        },
        "bench_preset": _bundle_to_bench_preset(bundle),
    }
    out["decision_projection_sha256"] = compute_outer_compile_decision_projection_sha256(out)

    if bool(payload.get("include_verilog", False)):
        inc = csr_to_exact_incoming(bundle.reduced_csr)
        mod_nm = _safe_verilog_module_name(bundle.ir.name)
        target = {"incoming": inc, "labels": [nd["label"] for nd in out["bench_preset"]["nodes"]]}
        z0 = [Fraction(0)] * red_c
        stim = [[Fraction(0)] * red_c for _ in range(2)]
        v_exp = export_synthesizable_verilog(target, module_name=mod_nm, mode="q8_16", initial_z=z0, stimulus_u=stim)
        v_par = verify_synthesizable_verilog_parity(target, initial_z=z0, stimulus_u=stim)
        out["verilog"] = {
            "status": v_exp["status"],
            "module_name": v_exp["module_name"],
            "parity_status": v_par["status"],
            "verilog_rtl": v_exp["verilog_rtl"],
            "verilog_testbench": v_exp["verilog_testbench"],
        }
    return out


def api_silicon_eda_demo(payload: dict[str, Any]) -> dict[str, Any]:
    """Run RATIONAL-CELL standard-cell datasheet certification + O(|V|+|E|) macro-sheet netlist DRC."""
    n_per_sheet = max(2, int(payload.get("coords_per_sheet", 524288)))
    if n_per_sheet % 2 == 1:
        n_per_sheet += 1
    inject_cycle = bool(payload.get("inject_order1_cycle", False))

    cell_csr = build_csr_from_incoming(
        3,
        [[], [(1, 4, (0,))], [(1, 4, (1,))]],
        sens_idx=[0],
        mot_idx=[2],
        name="silicon_std_relay_cell",
    )
    cell_cert = certify_standard_cell_datasheet(
        "silicon_std_relay_cell",
        cell_csr,
        input_port_boxes={0: (Fraction(0), Fraction(1))},
    )
    tracts = [
        {"name": "in_to_mid", "src": "sensor_bus", "dst": "stage_a", "kind": "P1_topographic"},
        {"name": "mid_to_out", "src": "stage_a", "dst": "stage_b", "kind": "P1_topographic"},
    ]
    if inject_cycle:
        tracts.append({"name": "illegal_feedback", "src": "stage_b", "dst": "stage_a", "kind": "P1_topographic"})
    net = verify_macro_sheet_netlist(
        sheets={
            "sensor_bus": {"n_coords": n_per_sheet, "sensory": True, "lr_perm": "bilateral_pairs"},
            "stage_a": {"n_coords": n_per_sheet, "cell_type": "silicon_std_relay_cell", "lr_perm": "bilateral_pairs"},
            "stage_b": {"n_coords": n_per_sheet, "cell_type": "silicon_std_relay_cell", "lr_perm": "bilateral_pairs"},
        },
        tracts=tracts,
        cell_bundles={"silicon_std_relay_cell": cell_cert},
    )
    return {
        "status": "OK",
        "cell_cert": {
            "holds": bool(cell_cert["holds"]),
            "output_interval_exact": cell_cert["output_interval_exact"],
            "eda_verdict": cell_cert["eda_verdict"].to_json(),
            "faults": cell_cert["faults"],
        },
        "macro_netlist": net,
    }


def api_silicon_benchmarks(_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "OK",
        "benchmarks": {
            bid: {
                "name": entry["name"],
                "title": entry["title"],
                "recommended_lowering": entry["recommended_lowering"],
                "description": entry["description"],
                "expected_eliminated": entry["expected_eliminated"],
                "expected_surviving": entry["expected_surviving"],
                "source": entry["source"],
            }
            for bid, entry in BENCHMARK_CATALOG.items()
        },
    }


# =============================================================================
# Offline Zero-CDN Studio Drawer UI
# =============================================================================

_SILICON_DRAWER_CSS = """
.sil-sec { border: 1px solid var(--border, #3e352c); border-radius: 8px; padding: 10px; margin-bottom: 10px; background: rgba(255,248,236,0.03); }
.sil-sec h4 { margin: 0 0 6px 0; font-size: 11.5px; letter-spacing: 0.05em; text-transform: uppercase; color: var(--accent, #e39d3b); }
.sil-sub { margin: 0 0 8px 0; font-size: 11.5px; color: #b7a794; line-height: 1.4; }
.sil-row { display: flex; gap: 6px; align-items: center; margin-bottom: 6px; flex-wrap: wrap; }
.sil-row select, .sil-row input, .sil-ta { width: 100%; background: var(--bg-panel, #1e1915); color: var(--fg, #efe5d5); border: 1px solid var(--border, #3e352c); border-radius: 5px; padding: 5px 7px; font-family: ui-monospace, Consolas, monospace; font-size: 11px; box-sizing: border-box; }
.sil-ta { min-height: 165px; resize: vertical; line-height: 1.38; tab-size: 4; }
.sil-btn-primary { background: linear-gradient(180deg, #e39d3b, #c57e22); color: #16120e; border: 1px solid #f2ba66; font-weight: 700; padding: 6px 10px; border-radius: 5px; cursor: pointer; font-size: 11.5px; }
.sil-btn-sec { background: #26201a; color: #efe5d5; border: 1px solid #4c4034; padding: 5px 9px; border-radius: 5px; cursor: pointer; font-size: 11px; }
.sil-btn-sec:disabled { opacity: 0.45; cursor: not-allowed; }
.sil-cards { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.sil-kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.sil-kpi { background: #16120e; border: 1px solid #3e352c; border-radius: 6px; padding: 7px 8px; }
.sil-kpi-lbl { font-size: 10px; text-transform: uppercase; color: #a79681; letter-spacing: 0.04em; }
.sil-kpi-val { font-size: 14px; font-weight: 700; color: #efe5d5; margin-top: 2px; font-family: ui-monospace, Consolas, monospace; }
.sil-kpi-delta { font-size: 10.5px; color: #6ee09d; margin-top: 1px; }
.sil-card { background: #191410; border: 1px solid #3e352c; border-radius: 6px; padding: 8px 9px; }
.sil-card-title { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #f2ba66; margin-bottom: 5px; }
.sil-pills { display: flex; flex-wrap: wrap; gap: 5px; }
.sil-pill-dead { background: #2c1715; border: 1px solid #8a3f35; color: #f3a195; padding: 2px 7px; border-radius: 99px; font-size: 10.5px; font-family: ui-monospace, Consolas, monospace; }
.sil-pill-live { background: #14271d; border: 1px solid #2f7550; color: #84e8b0; padding: 2px 7px; border-radius: 99px; font-size: 10.5px; font-family: ui-monospace, Consolas, monospace; }
.sil-lamps { display: flex; flex-wrap: wrap; gap: 8px; }
.sil-lamp { display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: #e8dcc8; background: #15110d; border: 1px solid #3a3128; padding: 3px 8px; border-radius: 99px; }
.sil-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.sil-dot-ok { background: #52c484; box-shadow: 0 0 6px #52c484; }
.sil-dot-warn { background: #e39d3b; box-shadow: 0 0 6px #e39d3b; }
.sil-dot-bad { background: #e05c4a; box-shadow: 0 0 6px #e05c4a; }
.sil-warn-card { background: #2c2112; border: 1px solid #b57b24; border-radius: 6px; padding: 8px; color: #f6cf8a; font-size: 11px; line-height: 1.4; }
.sil-err-card { background: #2a1513; border: 1px solid #963c32; border-radius: 6px; padding: 8px; color: #f5b4aa; font-size: 11.5px; line-height: 1.4; }
.sil-cert-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; padding: 4px 0; border-bottom: 1px solid rgba(255,248,236,0.06); font-size: 11px; color: #e8dcc8; }
.sil-cert-row:last-child { border-bottom: none; }
.sil-empty { background: #14110e; border: 1px dashed #3e352c; border-radius: 6px; padding: 8px; font-size: 11px; color: #a79681; line-height: 1.4; }
"""

_DEFAULT_EDITOR_HTML = html.escape(BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM.strip())

_SILICON_DRAWER_HTML = f"""
<div class="sil-sec">
  <h4>1. Live Bounded Python &rarr; Self-Timed Circuit</h4>
  <p class="sil-sub">
    Pick an example or edit the Python below. THEIA strips dead timers &amp; redundant clones, proves which registers are load-bearing, loads the minimal circuit onto the Bench, and exports Verilog RTL.
  </p>
  <div class="sil-row">
    <select id="sil-bench-select">
      <option value="bloated_valve_controller">Example 1 · Valve Safety Interlock (Dead Timers + 3-Step Purge Proof)</option>
      <option value="euclid_gcd">Example 2 · Euclid GCD Co-Processor (O(1) Hybrid Loop Offload)</option>
      <option value="traffic_elevator_interlock">Example 3 · 4-Floor Elevator Door Interlock</option>
      <option value="pipelined_packet_arbiter">Example 4 · 2-Port Pipelined Packet Arbiter</option>
      <option value="industrial_batch_accumulator_k16">Example 5 · Industrial Batch Accumulator (K=16 Hybrid)</option>
    </select>
    <select id="sil-lower-mode">
      <option value="auto">Lowering: Auto (Recommended)</option>
      <option value="mode_a">Lowering: Spatial Self-Timed Circuit (Mode-A)</option>
      <option value="hybrid_auto">Lowering: Hybrid Spatial + 6-Bit Co-Processor</option>
    </select>
  </div>
  <div class="sil-row">
    <textarea id="sil-python-src" class="sil-ta" spellcheck="false">{_DEFAULT_EDITOR_HTML}</textarea>
  </div>
  <div class="sil-row">
    <button class="sil-btn-primary" id="sil-btn-compile-prog">Compile, Strip Bloat &amp; Load Onto Bench</button>
    <button class="sil-btn-sec" id="sil-btn-dl-v" disabled>Download Verilog (.v)</button>
    <button class="sil-btn-sec" id="sil-btn-dl-tb" disabled>Download Testbench (_tb.v)</button>
  </div>
  <div class="sil-cards" id="sil-prog-out">
    <div class="sil-empty">Click <strong>Compile, Strip Bloat &amp; Load Onto Bench</strong> to see Before vs. After state compression, stripped dead timers, and machine-checkable safety proofs.</div>
  </div>
</div>

<div class="sil-sec">
  <h4>2. Clockless Hardware Primitives</h4>
  <div class="sil-row">
    <select id="sil-block-mode">
      <option value="qdi:dual_rail_4bit_subtractor">4-Bit Dual-Rail Subtractor ALU (Wire-Swap NOT)</option>
      <option value="qdi:hamming74_decoder">Self-Healing Hamming [7,4,3] ECC Decoder</option>
      <option value="qdi:muller_c">Clockless Muller C-Element</option>
      <option value="qdi:handshaking_ring">3-Phase Self-Timed Handshake Ring</option>
      <option value="robdd">Canonical Shannon-MUX ROBDD Guard</option>
      <option value="horn_sat">Monotone Horn-SAT Fixed-Point Solver</option>
      <option value="s5_ssm">Non-Abelian S_5 Selective State-Space Machine</option>
      <option value="minsky_machine">Autonomous 2-Counter Minsky Machine</option>
      <option value="tanner_ldpc">2-Bit Self-Healing Tanner LDPC ECC</option>
      <option value="stratified_datalog">Stratified Relational Datalog Solver</option>
    </select>
    <input id="sil-robdd-expr" type="text" value="(a ^ b) &amp; c" placeholder="Boolean expr for ROBDD mode" />
    <button class="sil-btn-sec" id="sil-btn-compile-block">Load Block Onto Bench</button>
  </div>
</div>

<div class="sil-sec">
  <h4>3. Physical Synthesis &amp; Million-Node EDA Check</h4>
  <div class="sil-row">
    <button class="sil-btn-sec" id="sil-btn-export-phys">Verify Bench Verilog + Kirchhoff + CRN</button>
    <button class="sil-btn-sec" id="sil-btn-eda-drc">Run 1.57M-Node EDA DRC</button>
  </div>
  <div class="sil-cards" id="sil-phys-out">
    <div class="sil-empty">Verify the active Bench circuit for IEEE-1364 Verilog parity, passive Kirchhoff crossbar &amp; chemical reaction realizability, or run O(|V|+|E|) macro-sheet EDA DRC.</div>
  </div>
</div>
"""

_SILICON_DRAWER_JS = """
const $id = (s) => document.getElementById(s);
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const postJson = async (url, body) => {
  if (window.THEIA_STUDIO && typeof window.THEIA_STUDIO.postJson === "function") {
    return await window.THEIA_STUDIO.postJson(url, body || {});
  }
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  return await r.json();
};

const getJson = async (url) => {
  const r = await fetch(url);
  return await r.json();
};

const notify = (msg) => {
  if (window.THEIA_STUDIO && typeof window.THEIA_STUDIO.toast === "function") {
    window.THEIA_STUDIO.toast(msg);
  }
};

const loadOntoBench = (preset) => {
  if (!preset || !window.THEIA_STUDIO) return;
  if (typeof window.THEIA_STUDIO.loadPreset === "function") {
    window.THEIA_STUDIO.loadPreset(preset);
  }
  if (typeof window.THEIA_STUDIO.autoLayout === "function") {
    window.THEIA_STUDIO.autoLayout();
  }
};

const receiptDetailsHtml = (obj, label) => {
  if (window.THEIA_STUDIO && typeof window.THEIA_STUDIO.renderReceiptDetails === "function") {
    return window.THEIA_STUDIO.renderReceiptDetails(obj, label);
  }
  return `<details class="math-details"><summary>${esc(label)}</summary><pre style="max-height:180px;overflow:auto;font-size:10.5px;white-space:pre-wrap;">${esc(JSON.stringify(obj, null, 2))}</pre></details>`;
};

const lampHtml = (ok, label) =>
  `<span class="sil-lamp"><span class="sil-dot ${ok ? "sil-dot-ok" : "sil-dot-bad"}"></span>${esc(label)}</span>`;

const lampWarnHtml = (label) =>
  `<span class="sil-lamp"><span class="sil-dot sil-dot-warn"></span>${esc(label)}</span>`;

const triggerDownload = (filename, text) => {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const href = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(href), 1500);
};

let benchCatalogCache = null;
let lastCompiledPreset = null;
let lastVerilogCache = null;

const loadBenchCatalog = async () => {
  if (benchCatalogCache) return benchCatalogCache;
  try {
    const res = await getJson("/api/spokes/silicon/benchmarks");
    if (res && res.benchmarks) benchCatalogCache = res.benchmarks;
  } catch (_e) {
    benchCatalogCache = null;
  }
  return benchCatalogCache;
};

const selBench = $id("sil-bench-select");
const taSrc = $id("sil-python-src");
if (selBench && taSrc) {
  selBench.addEventListener("change", async () => {
    const cat = await loadBenchCatalog();
    const entry = cat && cat[selBench.value];
    if (entry && entry.source) {
      taSrc.value = entry.source.trim();
      notify("Loaded example: " + (entry.title || selBench.value));
    }
  });
}

const ensureVerilogForCompiled = async () => {
  if (lastVerilogCache && lastVerilogCache.verilog_rtl) return lastVerilogCache;
  if (!lastCompiledPreset) return null;
  const res = await postJson("/api/spokes/silicon/export_physical", {
    nodes: lastCompiledPreset.nodes,
    edges: lastCompiledPreset.edges,
    module_name: lastCompiledPreset.id || "theia_compiled_circuit",
  });
  if (res && res.verilog && res.verilog.verilog_rtl) {
    lastVerilogCache = res.verilog;
    return lastVerilogCache;
  }
  return null;
};

const btnDlV = $id("sil-btn-dl-v");
const btnDlTb = $id("sil-btn-dl-tb");
if (btnDlV) {
  btnDlV.addEventListener("click", async () => {
    btnDlV.disabled = true;
    try {
      const v = await ensureVerilogForCompiled();
      if (v && v.verilog_rtl) {
        triggerDownload((v.module_name || "theia_circuit") + ".v", v.verilog_rtl);
        notify("Downloaded " + (v.module_name || "theia_circuit") + ".v");
      }
    } finally {
      btnDlV.disabled = !lastCompiledPreset;
    }
  });
}
if (btnDlTb) {
  btnDlTb.addEventListener("click", async () => {
    btnDlTb.disabled = true;
    try {
      const v = await ensureVerilogForCompiled();
      if (v && v.verilog_testbench) {
        triggerDownload((v.module_name || "theia_circuit") + "_tb.v", v.verilog_testbench);
        notify("Downloaded " + (v.module_name || "theia_circuit") + "_tb.v");
      }
    } finally {
      btnDlTb.disabled = !lastCompiledPreset;
    }
  });
}

const btnProg = $id("sil-btn-compile-prog");
if (btnProg) {
  btnProg.addEventListener("click", async () => {
    const out = $id("sil-prog-out");
    if (out) out.innerHTML = `<div class="sil-empty">Compiling bounded Python, stripping dead state &amp; checking safety witnesses...</div>`;
    lastVerilogCache = null;
    const bid = selBench ? selBench.value : "bloated_valve_controller";
    const lm = ($id("sil-lower-mode") && $id("sil-lower-mode").value) || "auto";
    const src = taSrc ? taSrc.value : "";
    const res = await postJson("/api/spokes/silicon/compile_program", {
      benchmark_id: bid,
      source: src,
      lowering_mode: lm,
      verify_exact_fraction: true,
      return_refusal_json: true,
    });
    if (!res || res.status !== "COMPILED") {
      lastCompiledPreset = null;
      if (btnDlV) btnDlV.disabled = true;
      if (btnDlTb) btnDlTb.disabled = true;
      if (out) {
        out.innerHTML =
          `<div class="sil-err-card"><strong>Fail-Closed Compiler Refusal</strong><br/>${esc((res && res.error) || "Unknown compiler error")}</div>` +
          receiptDetailsHtml(res, "Inspect Refusal Details (JSON)");
      }
      return;
    }

    lastCompiledPreset = res.bench_preset || null;
    if (btnDlV) btnDlV.disabled = !lastCompiledPreset;
    if (btnDlTb) btnDlTb.disabled = !lastCompiledPreset;
    if (lastCompiledPreset) {
      loadOntoBench(lastCompiledPreset);
      notify(`Loaded minimal circuit (${res.reduced_coords} nodes) onto Bench`);
    }

    const bs = res.bloat_summary || {};
    const elim = bs.eliminated_vars || [];
    const certs = bs.incompressibility_certificates || [];
    const elimHtml = elim.length
      ? elim.map((item) => `<span class="sil-pill-dead">&#x2717; ${esc(item.var || item)}</span>`).join("")
      : `<span class="sil-pill-live">0 dead registers detected</span>`;
    const certHtml = certs.length
      ? certs.map((c) =>
          `<div class="sil-cert-row"><span class="sil-pill-live">&#x2713; ${esc(c.var_name)}</span><span>Load-bearing (horizon k=${esc(c.divergence_horizon_k)}, pin <code>${esc(c.output_pin)}</code>)</span></div>`
        ).join("")
      : `<div class="sil-empty">All remaining registers are combinational or direct outputs.</div>`;

    const qExact = bs.quotient_certificate_status === "exact" && !!bs.bisimulation_classes_exact;
    const qReasons = bs.incompleteness_reasons || [];
    const qDisp = bs.bisimulation_macro_classes_display || (qExact ? `${bs.bisimulation_macro_classes} (exact)` : `bounded_incomplete (>=${bs.bisimulation_macro_classes})`);
    const qWarnHtml = qExact
      ? ""
      : `<div class="sil-warn-card"><strong>Quotient Completeness Warning (bounded_incomplete):</strong> Macro-class count is a lower bound (${esc(qDisp)}). Reasons: <code>${esc(qReasons.join("; ") || "budget_exhausted")}</code></div>`;

    if (out) {
      out.innerHTML =
        `<div class="sil-kpi-grid">` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">State Bits</div><div class="sil-kpi-val">${esc(bs.declared_state_bits)} &rarr; ${esc(bs.surviving_state_bits)}</div><div class="sil-kpi-delta">-${esc(bs.bit_reduction_pct)}% bloat</div></div>` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">Circuit Nodes</div><div class="sil-kpi-val">${esc(bs.raw_coords)} &rarr; ${esc(bs.reduced_coords)}</div><div class="sil-kpi-delta">-${esc(bs.coord_reduction_pct)}% area</div></div>` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">Macro Classes</div><div class="sil-kpi-val">${esc(qDisp)}</div><div class="sil-kpi-delta">${qExact ? "Quotient exact" : "Bounded lower bound"}</div></div>` +
        `</div>` +
        qWarnHtml +
        `<div class="sil-card"><div class="sil-card-title">Eliminated Cosmetic Timers &amp; Clones (${elim.length})</div><div class="sil-pills">${elimHtml}</div></div>` +
        `<div class="sil-card"><div class="sil-card-title">Load-Bearing Register Proofs (${certs.length})</div>${certHtml}</div>` +
        `<div class="sil-card"><div class="sil-card-title">Physical Certificate Lamps</div><div class="sil-lamps">` +
          lampHtml(true, "Non-Negative Legal") +
          lampHtml(!!bs.preflight_drc_ok, "Preflight DRC") +
          lampHtml(!!bs.exact_parity_verified, "Exact Parity") +
          (qExact ? lampHtml(true, "Quotient: exact") : lampWarnHtml("Quotient: " + qDisp)) +
          lampHtml(true, "Mode: " + String(res.lowering_mode || "mode_a")) +
        `</div></div>` +
        receiptDetailsHtml({
          program: res.program_name,
          lowering_mode: res.lowering_mode,
          bloat_summary: bs,
        }, "Inspect Raw Compiler Receipt (JSON)");
    }
  });
}

const btnBlock = $id("sil-btn-compile-block");
if (btnBlock) {
  btnBlock.addEventListener("click", async () => {
    const raw = ($id("sil-block-mode").value || "qdi:muller_c");
    const payload = raw.startsWith("qdi:")
      ? { mode: "qdi", kind: raw.slice(4) }
      : (raw === "robdd"
        ? { mode: "robdd", expr: ($id("sil-robdd-expr").value || "(a ^ b) & c") }
        : { mode: raw });
    const res = await postJson("/api/spokes/silicon/compile_qdi_or_robdd", payload);
    if (res.status === "CERTIFIED") {
      loadOntoBench({
        id: "silicon_compiled_" + res.mode,
        spoke_id: "silicon",
        category: "Clockless Block",
        title: res.title,
        law_summary: res.law_summary,
        rate: 1.0,
        schedule: "jacobi",
        nodes: res.nodes,
        edges: res.edges,
        probes: [],
      });
      notify("Loaded " + res.title);
    }
    const out = $id("sil-phys-out");
    if (out) {
      out.innerHTML =
        `<div class="sil-card"><div class="sil-card-title">${esc(res.title || "Compiled Hardware Block")}</div>` +
        `<div class="sil-sub">${esc(res.law_summary || "")}</div>` +
        `<div class="sil-lamps">` +
          lampHtml(res.status === "CERTIFIED", "Certified Non-Negative") +
          lampHtml(true, `${esc(res.n_coords)} nodes · ${esc(res.n_edges)} wires`) +
        `</div></div>` +
        receiptDetailsHtml({ status: res.status, mode: res.mode, n_coords: res.n_coords, n_edges: res.n_edges }, "Inspect Block Receipt (JSON)");
    }
  });
}

const btnPhys = $id("sil-btn-export-phys");
if (btnPhys) {
  btnPhys.addEventListener("click", async () => {
    const out = $id("sil-phys-out");
    const st = (window.THEIA_STUDIO && typeof window.THEIA_STUDIO.getState === "function")
      ? window.THEIA_STUDIO.getState()
      : null;
    const graph = (st && st.nodes && st.nodes.length)
      ? { nodes: st.nodes, edges: st.edges }
      : (lastCompiledPreset ? { nodes: lastCompiledPreset.nodes, edges: lastCompiledPreset.edges } : { nodes: [{ label: "A", z: "0", u: "0" }], edges: [] });
    const res = await postJson("/api/spokes/silicon/export_physical", graph);
    const vOk = !!(res.verilog && res.verilog.parity && res.verilog.parity.status === "PARITY_VERIFIED");
    const kclOk = !!(res.kirchhoff && res.kirchhoff.passive_2rail_realizable);
    const crnN = (res.crn && res.crn.reactions_R_tot) || 0;
    if (res.verilog && res.verilog.verilog_rtl) {
      lastVerilogCache = res.verilog;
      if (btnDlV) btnDlV.disabled = false;
      if (btnDlTb) btnDlTb.disabled = false;
    }
    if (out) {
      out.innerHTML =
        `<div class="sil-card"><div class="sil-card-title">Physical Synthesis Certificates</div>` +
        `<div class="sil-lamps">` +
          lampHtml(vOk, vOk ? "Verilog RTL: 0-Bit Parity" : ("Verilog: " + String((res.verilog && res.verilog.status) || "Check"))) +
          lampHtml(kclOk, "Passive Kirchhoff Crossbar") +
          lampHtml(crnN > 0, `Mass-Action CRN (${esc(crnN)} rxns)`) +
        `</div></div>` +
        receiptDetailsHtml({
          status: res.status,
          verilog_status: res.verilog && res.verilog.status,
          verilog_parity: res.verilog && res.verilog.parity && res.verilog.parity.status,
          crn_reactions: crnN,
          kirchhoff_passive: kclOk,
        }, "Inspect Synthesis Receipt (JSON)");
    }
  });
}

const btnEda = $id("sil-btn-eda-drc");
if (btnEda) {
  btnEda.addEventListener("click", async () => {
    const out = $id("sil-phys-out");
    const res = await postJson("/api/spokes/silicon/eda", { coords_per_sheet: 524288 });
    const cellOk = !!(res.cell_cert && res.cell_cert.holds);
    const netOk = !!(res.macro_netlist && res.macro_netlist.all_green);
    const vCoords = (res.macro_netlist && res.macro_netlist.total_virtual_coords) || 0;
    const nilR = (res.macro_netlist && res.macro_netlist.global_jacobian_nilpotency_exponent_bound) || 0;
    if (out) {
      out.innerHTML =
        `<div class="sil-card"><div class="sil-card-title">O(|V|+|E|) Macro-Sheet EDA Design Rule Check</div>` +
        `<div class="sil-kpi-grid">` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">Virtual Coords</div><div class="sil-kpi-val">${esc(vCoords.toLocaleString())}</div><div class="sil-kpi-delta">Verified in ms</div></div>` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">Nilpotency Bound</div><div class="sil-kpi-val">J_0^${esc(nilR)} = 0</div><div class="sil-kpi-delta">Zero runaway loops</div></div>` +
          `<div class="sil-kpi"><div class="sil-kpi-lbl">Standard Cell</div><div class="sil-kpi-val">${cellOk ? "PASS" : "FAIL"}</div><div class="sil-kpi-delta">Exact rational box</div></div>` +
        `</div>` +
        `<div class="sil-lamps" style="margin-top:6px;">` +
          lampHtml(cellOk, "RATIONAL-CELL Cell Datasheet") +
          lampHtml(netOk, "Global Macro-Sheet DAG Green") +
        `</div></div>` +
        receiptDetailsHtml(res, "Inspect Raw EDA DRC Receipt (JSON)");
    }
  });
}
"""


class SiliconSpoke:
    """THEIA Studio & Ecosystem plugin for `theia-silicon`."""

    def __init__(self) -> None:
        self._manifest = SpokeManifest(
            spoke_id="silicon",
            display_name="Digital Silicon & Compilers",
            package_name="theia_silicon",
            repo_name="theia-silicon",
            version="0.1.6",
            audience="Compiler engineers, formal-methods researchers, asynchronous QDI silicon & EDA designers",
            summary=(
                "Fail-closed typed bounded Python-to-THEIA compiler, 5-pass ROBDD/clone/CEGAR exact middle-end "
                "with incompressibility certificates, hybrid Mode-A/B co-processor synthesis, clockless QDI logic, "
                "synthesizable Verilog RTL export, and O(|V|+|E|) standard-cell EDA DRC."
            ),
        )

    @property
    def manifest(self) -> SpokeManifest:
        return self._manifest

    def presets(self) -> Mapping[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}

        sub4 = compile_qdi_block("dual_rail_4bit_subtractor", a_val=13, b_val=5, subtract=True)
        out["silicon_twos_complement_subtractor"] = _compiled_block_to_preset(
            "silicon_twos_complement_subtractor",
            "Silicon · Arithmetic",
            "4-Bit Dual-Rail 2's-Complement Subtractor ALU (Wire-Swap ~B)",
            "Pure non-negative (s in {0, +1}) 4-bit ripple subtractor computing 13 - 5 = 8 via dual-rail wire-swap NOT and Cin=1.",
            sub4,
        )

        ham = compile_qdi_block("hamming74_decoder", a_val=11, b_val=3)
        out["silicon_hamming74_ecc"] = _compiled_block_to_preset(
            "silicon_hamming74_ecc",
            "Silicon · Error-Correcting Code",
            "Pure-Excitatory Hamming [7,4,3] Self-Healing ECC Decoder",
            "Zero-shunt pure s=+1 Hamming syndrome decoder correcting a planted bit-3 corruption in 4 ticks.",
            ham,
        )

        bdd, vnames = compile_boolean_expr_to_robdd("(a ^ b) & c")
        rob = compile_robdd_to_nonnegative_circuit(bdd, var_names=vnames, input_bits=[1, 0, 1])
        out["silicon_robdd_valve_guard"] = _compiled_block_to_preset(
            "silicon_robdd_valve_guard",
            "Silicon · Logic Synthesis",
            "Pure-Excitatory Shannon-MUX ROBDD Valve Guard ((a ^ b) & c)",
            "Canonical Bryant ROBDD lowered into glitch-free non-negative dual-rail Shannon multiplexers.",
            rob,
        )

        n_v, clauses = parse_horn_clauses_text("x0; x1; x0 & x1 => x2; x1 & x2 => x3; x4 => x5; x5 => x4")
        horn = compile_horn_sat_to_nonnegative_circuit(n_v, clauses)
        out["silicon_horn_sat_solver"] = _compiled_block_to_preset(
            "silicon_horn_sat_solver",
            "Silicon · Constraint Solver",
            "Knaster-Tarski Pure-Excitatory Horn-SAT Fixed-Point Solver",
            "Computes the unique minimal Horn model with exact 0.0 unprovable variables and zero negation weights.",
            horn,
        )

        minsky = compile_clockless_minsky_machine_hypergraph("add_2_plus_2")
        out["silicon_minsky_add_2_plus_2"] = _compiled_block_to_preset(
            "silicon_minsky_add_2_plus_2",
            "Silicon · Counter Machine",
            "Autonomous Clockless 2-Counter Minsky Machine (add 2 + 2)",
            "Zero-input (u=0) 4-phase QDI dual-rail universal counter machine halting autonomously at C1 = 4.",
            minsky,
        )

        s5 = compile_selective_s5_ssm_hypergraph(token_perm="ROT012")
        out["silicon_s5_selective_ssm"] = _compiled_block_to_preset(
            "silicon_s5_selective_ssm",
            "Silicon · State Scanner",
            "Non-Abelian S_5 Selective State-Space Machine (ROT012)",
            "Exact 120-state NC^1 permutation tracker with 0.0 No-Op decay on the non-negative domain.",
            s5,
        )
        return out

    def guides(self) -> Mapping[str, dict[str, Any]]:
        return {
            "silicon_twos_complement_subtractor": {
                "headline": "2's-Complement Subtraction Without a Single Negative Weight",
                "concept": (
                    "Every bit is carried on a complementary dual-rail pair (B_0, B_1). Swapping those two wires "
                    "implements bitwise NOT with zero negative edges; feeding Cin_1 = ON computes A - B = A + ~B + 1."
                ),
                "math_note": "s in {0, +1}, m <= 8, k <= 3; exact dual-rail separation across all 16x16 operands.",
                "theorems": ["r32_dual_rail_twos_complement_wire_swap", "r32_four_bit_subtractor_zero_flag_exact"],
                "steps": [
                    {"title": "1. Step 6 Ticks", "detail": "Press Step 6 times to propagate the 4-bit ripple carry from Cin to D0..D3 and ZF."},
                    {"title": "2. Export Verilog", "detail": "Open the Silicon drawer and click Export Verilog + CRN + KCL to verify 0-bit RTL parity."},
                ],
            },
            "silicon_hamming74_ecc": {
                "headline": "Self-Healing Error Correction Using Pure Excitatory Wires Only",
                "concept": (
                    "Bit 3 of the 7-bit codeword is flipped at tick 0. Pure s=+1 XOR trees compute the 3-bit syndrome, "
                    "pinpoint bit 3, and flip it back to restore the valid codeword in 4 synchronous ticks."
                ),
                "math_note": "pure s = +1 excitatory-only Hamming [7,4,3] decoder heals 100% of 1-bit faults.",
                "theorems": ["r44_pure_excitatory_hamming74_syndrome_recovery"],
                "steps": [
                    {"title": "1. Watch Syndrome Decode", "detail": "Step 4 ticks and inspect ERR_3 lighting up while OUT1..OUT7 recover the clean codeword."},
                ],
            },
            "silicon_robdd_valve_guard": {
                "headline": "Canonical Bryant ROBDDs Lowered to Glitch-Free Shannon MUX Gates",
                "concept": (
                    "Any bounded Boolean function compiles uniquely to a reduced ordered binary decision diagram, "
                    "then directly to pure non-negative Order-2 Shannon multiplexers with zero logic hazards."
                ),
                "math_note": "verified / dual-rail Shannon MUX obeys strict mutual-exclusion separation.",
                "theorems": ["pc01_shannon_mux_exact_nonnegative", "r43_robdd_nonnegative_exact"],
                "steps": [
                    {"title": "1. Edit Expression", "detail": "Change the Boolean expression in the Silicon drawer and click Compile to Bench."},
                ],
            },
            "__findings__": [
                {
                    "id": "SIL01_EXACT_BLOAT_VS_INCOMPRESSIBILITY",
                    "category": "Compiler · Bloat Elimination",
                    "title": "Exact Cosmetic Bloat Elimination & Myhill-Nerode Incompressibility Certificates",
                    "summary": (
                        "5-pass ROBDD/clone/CEGAR middle-end strips 100% of cosmetic timers, unused telemetry counters, "
                        "and behavioral clones while certifying every surviving register with a concrete leaking_witness."
                    ),
                    "theorems": [
                        "pc05_mealy_bisimulation_quotient_soundness",
                        "pc06_leaking_witness_incompressibility",
                        "shl01_symbolic_bdd_quotient_exactness",
                    ],
                    "preset_id": "silicon_robdd_valve_guard",
                },
                {
                    "id": "SIL02_HYBRID_COPROCESSOR_AND_EDA",
                    "category": "Compiler · Hybrid & Verilog",
                    "title": "O(1)-Area Hybrid Mode-A/B Co-Processor, Verilog RTL Parity & Macro-Sheet EDA DRC",
                    "summary": (
                        "Offloads counted and fueled loops onto an embedded 6-bit QDI co-processor with 0.0 caller drift "
                        "during BUSY, exports verified IEEE-1364 Verilog, and certifies J_0^R = 0 macro netlists in O(|V|+|E|)."
                    ),
                    "theorems": [
                        "shl04_hybrid_done_not_busy_interlock_safety",
                        "pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch",
                        "theia_blockTriangular_macroSheet_order1Nilpotency",
                    ],
                    "preset_id": "silicon_twos_complement_subtractor",
                },
            ],
        }

    def demos(self) -> Sequence[SpokeDemoSpec]:
        return SILICON_DEMOS

    def routes(self) -> Sequence[SpokeRoute]:
        return (
            SpokeRoute(
                path="/api/spokes/silicon/compile",
                method="POST",
                handler=api_silicon_compile_fsm,
                summary="Compile declarative non-negative MachineSpec FSM into TheiaCircuit.",
                legacy_alias="/api/compile",
            ),
            SpokeRoute(
                path="/api/spokes/silicon/compile_qdi_or_robdd",
                method="POST",
                handler=api_silicon_compile_qdi_or_robdd,
                summary="Compile QDI blocks, ROBDDs, Horn-SAT, Rule-110, S5 SSM, Minsky, LDPC, Datalog, or Viterbi.",
                legacy_alias="/api/compile_qdi_or_robdd",
            ),
            SpokeRoute(
                path="/api/spokes/silicon/export_physical",
                method="POST",
                handler=api_silicon_export_physical,
                summary="Export Mass-Action CRN, Passive Kirchhoff Crossbar, Landauer Audit & IEEE-1364 Verilog RTL.",
                legacy_alias="/api/export_physical",
            ),
            SpokeRoute(
                path="/api/spokes/silicon/compile_program",
                method="POST",
                handler=api_silicon_compile_program,
                summary="Compile typed bounded Python step program or clean-room benchmark via 5-pass exact middle-end.",
            ),
            SpokeRoute(
                path="/api/spokes/silicon/eda",
                method="POST",
                handler=api_silicon_eda_demo,
                summary="Run standard-cell RATIONAL-CELL datasheet certification and O(|V|+|E|) macro-sheet EDA DRC.",
            ),
            SpokeRoute(
                path="/api/spokes/silicon/benchmarks",
                method="GET",
                handler=api_silicon_benchmarks,
                summary="Return clean-room Silicon hardware/systems benchmark catalog.",
            ),
        )

    def drawers(self) -> Sequence[SpokeDrawerSpec]:
        return (
            SpokeDrawerSpec(
                drawer_id="silicon_compiler",
                tab_label="Silicon",
                audience_blurb="Typed Python->Cost-and-Strain compiler, QDI blocks, Verilog RTL export & EDA DRC.",
                html_fragment=_SILICON_DRAWER_HTML,
                js_fragment=_SILICON_DRAWER_JS,
                css_fragment=_SILICON_DRAWER_CSS,
                default_preset_id="silicon_twos_complement_subtractor",
            ),
        )

    def run_self_check(self) -> dict[str, Any]:
        sub4 = compile_qdi_block("dual_rail_4bit_subtractor", a_val=13, b_val=5, subtract=True)
        z0 = [Fraction(str(round(v, 4))) for v in sub4["default_z"]]
        u0 = [[Fraction(0)] * sub4["n_coords"] for _ in range(3)]
        v_par = verify_synthesizable_verilog_parity(sub4, initial_z=z0, stimulus_u=u0)
        eda_rep = api_silicon_eda_demo({"coords_per_sheet": 1024})
        ok = bool(
            sub4["n_coords"] == 44
            and v_par["status"] == "PARITY_VERIFIED"
            and eda_rep["cell_cert"]["holds"]
            and eda_rep["macro_netlist"]["all_green"]
        )
        return {
            "status": "PASS" if ok else "FAIL",
            "spoke_id": self._manifest.spoke_id,
            "n_presets": len(self.presets()),
            "n_demos": len(self.demos()),
            "n_routes": len(self.routes()),
            "verilog_parity": v_par["status"],
            "eda_all_green": bool(eda_rep["macro_netlist"]["all_green"]),
        }


SPOKE: SiliconSpoke = SiliconSpoke()


def get_spoke() -> TheiaSpoke:
    """Standard `theia.spokes` entry-point factory."""
    return SPOKE


__all__ = [
    "SiliconSpoke",
    "SPOKE",
    "get_spoke",
    "api_silicon_compile_fsm",
    "api_silicon_compile_qdi_or_robdd",
    "api_silicon_export_physical",
    "api_silicon_compile_program",
    "api_silicon_eda_demo",
    "api_silicon_benchmarks",
]
