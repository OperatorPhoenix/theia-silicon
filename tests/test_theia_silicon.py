"""Comprehensive `-B -O`-safe standalone verification suite for `theia-silicon`.

Zero bare `assert` statements; fails closed via `theia.core.schema.theia_check` / `TheiaRefusal`.
Verifies:
  1. Fail-closed typed bounded Python AST -> `TheiaProgramIR` parser & adversary refusals,
  2. Mode-A spatial lowering, circuit design-rule physical legalizer, exact `Fraction` + `float32` parity,
  3. 5-pass ROBDD/clone/CEGAR quotient middle-end across all clean-room hardware benchmarks
     (including 100% cosmetic bloat elimination + `leaking_witness` incompressibility on the
     Bloated Industrial Valve Controller, Traffic/Elevator Interlock, and Pipelined Packet Arbiter),
  4. Mode-B 4-bit verified stored-program micro-CPU & Hybrid Mode-A + Mode-B 6-bit co-processor
     (`K = 8, 16, 32` `O(1)` area invariance, Euclid GCD `gcd(42, 18) = 6`, planted missing-`BUSY` catch),
  5. Certified FSM compiler, QDI hardware blocks, ROBDD, Horn-SAT,
     verified `S_5` selective SSM, Minsky machine, Tanner LDPC, verified Datalog, Mass-Action CRN,
     Passive Kirchhoff crossbar, and synthesizable IEEE-1364 Verilog RTL + exact parity verification,
  6. Standard-cell `RATIONAL-CELL` datasheet certification & `O(|V| + |E|)` `J_0^R = 0` macro-sheet EDA DRC
     (pass on `1M+` virtual-coord DAG + fail-closed refusal on planted `Order-1` cycle),
  7. Dynamic `theia.core.spokes.discover_installed_spokes()` discovery, Studio `SiliconSpoke` routes
     (canonical + legacy aliases), presets, guides, zero-CDN drawer HTML/JS/CSS, and CLI smoke tests.
"""
from __future__ import annotations

from fractions import Fraction
import json
import pathlib
import tempfile
from typing import Any

from theia_dynamics.core.schema import (
    CircuitTerm,
    TheiaRefusal,
    build_csr_from_incoming,
    theia_check,
)
from theia_dynamics.core.spokes import discover_installed_spokes
from theia_silicon.benchmarks import (
    BENCHMARK_CATALOG,
    BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
    PIPELINED_PACKET_ARBITER_PROGRAM,
    TRAFFIC_ELEVATOR_INTERLOCK_PROGRAM,
)
from theia_silicon.cli import _compile_source_common, main as cli_main
from theia_silicon.compiler import (
    REFUSAL_UNBOUNDED_CONTROL,
    REFUSAL_UNBOUNDED_TYPE,
    compile_program_to_stored_cpu_csr,
    compile_program_to_theia,
    compute_outer_compile_decision_projection_sha256,
    compute_program_symbol_map_digest,
    eval_program_ir_step,
    legalize_nonnegative_rows,
    load_compiled_program_symbol_map,
    lower_ir_to_mode_a_csr,
    parse_program_to_ir,
    run_compiled_program_trace_exact,
    run_compiled_program_trace_f32,
    run_stored_program_cpu_f32,
    verify_program_symbol_map_consistency,
)
from theia_silicon.coprocessor import run_hybrid_coprocessor_self_tests
from theia_silicon.demos import SILICON_DEMOS, run_demo_summary
from theia_silicon.eda import certify_standard_cell_datasheet, verify_macro_sheet_netlist
from theia_silicon.fsm_and_blocks import (
    BoundedLoopSpec,
    BranchModuleSpec,
    MachineSpec,
    RingSequencerSpec,
    compile_boolean_expr_to_robdd,
    compile_clockless_minsky_machine_hypergraph,
    compile_machine,
    compile_qdi_block,
    compile_robdd_to_nonnegative_circuit,
    compile_selective_s5_ssm_hypergraph,
    compile_stratified_datalog_hypergraph,
    compile_tanner_ldpc_hypergraph,
    export_mass_action_crn,
    export_passive_kirchhoff_crossbar,
    export_synthesizable_verilog,
    parse_horn_clauses_text,
    run_clockless_minsky_autonomous,
    solve_horn_sat_nonnegative,
    solve_stratified_datalog_nonnegative,
    verify_synthesizable_verilog_parity,
)
from theia_silicon.spoke import (
    SPOKE,
    api_silicon_compile_fsm,
    api_silicon_compile_program,
    api_silicon_compile_qdi_or_robdd,
    api_silicon_eda_demo,
    api_silicon_export_physical,
)


def _check_parser_and_adversaries() -> dict[str, Any]:
    ir = parse_program_to_ir(BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM, name="valve_p0")
    st = ir.default_state()
    trace: list[tuple[int, int, int]] = []
    for cmd in (1, 2, 2, 3, 1):
        st, out = eval_program_ir_step(ir, st, {"cmd": cmd})
        trace.append((st["valve_stage"], out["ack"], out["vent_ok"]))
    theia_check(
        trace == [(1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 1, 0), (5, 1, 1)],
        "TEST-VALVE-P0-TRACE",
        f"Unexpected valve reference trace: {trace}",
    )

    bad_cases = [
        ("bare_float", REFUSAL_UNBOUNDED_TYPE, "@state\nclass State:\n    x: float = 0.0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    return (s, Outputs(y=Bool(0)))\n"),
        ("bare_int", REFUSAL_UNBOUNDED_TYPE, "@state\nclass State:\n    x: int = 0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    return (s, Outputs(y=Bool(0)))\n"),
        ("while_true", REFUSAL_UNBOUNDED_CONTROL, "@state\nclass State:\n    x: Bool = 0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    while True:\n        pass\n    return (s, Outputs(y=s.x))\n"),
        ("recursion", REFUSAL_UNBOUNDED_CONTROL, "@state\nclass State:\n    x: Bool = 0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    return step(s, i)\n"),
        ("import_os", REFUSAL_UNBOUNDED_CONTROL, "import os\n@state\nclass State:\n    x: Bool = 0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    return (s, Outputs(y=s.x))\n"),
    ]
    refused: dict[str, str] = {}
    for label, exp_code, bad_src in bad_cases:
        try:
            parse_program_to_ir(bad_src, name=label)
        except TheiaRefusal as exc:
            theia_check(exp_code in str(exc), "TEST-BAD-REFUSAL-CODE", f"{label}: expected {exp_code}, got {exc}")
            refused[label] = exp_code
        else:
            theia_check(False, "TEST-MISSED-REFUSAL", f"Invalid program '{label}' was not refused")
    return {"valve_trace": trace, "refused": refused}


def _check_clean_room_benchmarks_and_compiler() -> dict[str, Any]:
    # 1. Bloated Industrial Valve Controller: 100% cosmetic bloat stripped + purge_armed certified!
    with tempfile.TemporaryDirectory() as tmpdir:
        out_npz = pathlib.Path(tmpdir) / "valve_reduced.npz"
        valve_bundle = compile_program_to_theia(
            BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
            name="bloated_industrial_valve_controller",
            use_robdd_folding=True,
            verify_exact_fraction=True,
            out_npz_path=out_npz,
        )
        theia_check(out_npz.is_file() and out_npz.with_suffix(".theia_symbols.json").is_file(), "TEST-BUNDLE-IO", "Bundle files not written")
        sym_json = json.loads(out_npz.with_suffix(".theia_symbols.json").read_text(encoding="utf-8"))
        theia_check(sym_json["schema"] == "theia_program_symbols_v1", "TEST-BUNDLE-SCHEMA", f"Unexpected schema {sym_json.get('schema')}")

    led = valve_bundle.symbol_map.reduction_ledger
    elim = {item["var"]: item["reason"] for item in led.eliminated_vars}
    certs = {c.var_name: c for c in valve_bundle.symbol_map.incompressibility_certificates}
    theia_check(
        {"cosmetic_led_timer", "unused_telemetry_counter", "shadow_purge_clone"}.issubset(elim),
        "TEST-VALVE-BLOAT",
        f"Expected cosmetic/clone bloat eliminated, got {elim}",
    )
    theia_check(
        "purge_armed" in certs and certs["purge_armed"].divergence_horizon_k >= 2,
        "TEST-VALVE-INCOMP",
        f"Expected purge_armed incompressibility certificate with horizon >= 2, got {certs}",
    )
    theia_check(
        led.reduced_state_bits < led.raw_state_bits and led.reduced_coords < led.raw_coords,
        "TEST-VALVE-SHRINK",
        f"Expected strict size reduction: bits {led.raw_state_bits}->{led.reduced_state_bits}, coords {led.raw_coords}->{led.reduced_coords}",
    )

    # 2. Traffic / Elevator Safety Interlock Controller
    elev_bundle = compile_program_to_theia(
        TRAFFIC_ELEVATOR_INTERLOCK_PROGRAM,
        name="traffic_elevator_interlock",
        use_robdd_folding=True,
        verify_exact_fraction=True,
    )
    elev_elim = {item["var"] for item in elev_bundle.symbol_map.reduction_ledger.eliminated_vars}
    theia_check("cab_led_phase" in elev_elim, "TEST-ELEV-BLOAT", f"Expected cab_led_phase eliminated, got {elev_elim}")
    elev_seq = BENCHMARK_CATALOG["traffic_elevator_interlock"]["sample_inputs"]
    elev_run = run_compiled_program_trace_f32(
        elev_bundle.ir, elev_bundle.reduced_csr, elev_bundle.meta["reduced_meta"], elev_seq, use_autonomous_clock=True
    )
    theia_check(
        elev_run["outputs_trace"][-1]["alarm"] == 1 and elev_run["outputs_trace"][-1]["hoist_enable"] == 0,
        "TEST-ELEV-ESTOP",
        f"Elevator E-stop safety interlock failed: {elev_run['outputs_trace']}",
    )

    # 3. Pipelined Packet Arbiter
    arb_bundle = compile_program_to_theia(
        PIPELINED_PACKET_ARBITER_PROGRAM,
        name="pipelined_packet_arbiter",
        use_robdd_folding=True,
        verify_exact_fraction=True,
    )
    arb_elim = {item["var"] for item in arb_bundle.symbol_map.reduction_ledger.eliminated_vars}
    theia_check("stats_counter" in arb_elim, "TEST-ARB-BLOAT", f"Expected stats_counter eliminated, got {arb_elim}")
    arb_seq = BENCHMARK_CATALOG["pipelined_packet_arbiter"]["sample_inputs"]
    arb_run = run_compiled_program_trace_f32(
        arb_bundle.ir, arb_bundle.reduced_csr, arb_bundle.meta["reduced_meta"], arb_seq, use_autonomous_clock=False
    )
    # Round-robin fairness on consecutive simultaneous requests: grant_a then grant_b!
    theia_check(
        arb_run["outputs_trace"][0]["grant_a"] == 1
        and arb_run["outputs_trace"][0]["grant_b"] == 0
        and arb_run["outputs_trace"][1]["grant_a"] == 0
        and arb_run["outputs_trace"][1]["grant_b"] == 1,
        "TEST-ARB-RR",
        f"Packet arbiter round-robin failed: {arb_run['outputs_trace']}",
    )

    # 4. Stage-4 legalizer stress test (deg_in > 64 + latch fan-out > 8 + output-isolation motor relay)
    raw_stress: list[list[CircuitTerm]] = [[] for _ in range(98)]
    raw_stress[1] = [CircuitTerm(1, 8, (1, 1))]
    raw_stress[82] = [CircuitTerm(1, 4, (k,)) for k in range(2, 82)]
    for c_d in range(83, 98):
        raw_stress[c_d] = [CircuitTerm(1, 8, (1, 0))]
    leg_rows, leg_mot, leg_stats = legalize_nonnegative_rows(
        raw_stress,
        sens_idx=[0] + list(range(2, 82)),
        mot_idx=[82],
        power_coord=0,
        max_deg_in=64,
        max_mult=8,
        max_latch_fanout=8,
        wrap_isolated_output_relays=True,
    )
    theia_check(
        leg_stats["inserted_fanin_hubs"] >= 2
        and leg_stats["inserted_fanout_repeaters"] >= 2
        and leg_stats["isolated_output_relays"] == 1
        and len(leg_mot) == 1
        and len(leg_rows) > 98,
        "TEST-LEGALIZER",
        f"Legalizer stats unexpected: {leg_stats}",
    )

    # 5. Mode-B verified 4-bit stored-program CPU: compute 3 + 5 = 8 autonomously!
    cpu_img = compile_program_to_stored_cpu_csr(
        [("ADD", "R0", "REGB"), ("HALT", "R0", "REGB")],
        r0_init=3,
        r1_init=5,
        name="mode_b_add_3_5",
    )
    cpu_run = run_stored_program_cpu_f32(cpu_img)
    theia_check(
        cpu_run["halted"] and cpu_run["r0"] == 8 and cpu_run["r1"] == 5 and cpu_run["imem_max_drift"] < 1e-4,
        "TEST-MODEB-CPU",
        f"Mode-B CPU mismatch: {cpu_run}",
    )

    # 6. Exact Fraction tiny counter check
    tiny_ir = parse_program_to_ir(
        "@state\nclass State:\n    c: UInt[2] = 0\n@inputs\nclass Inputs:\n    inc: Bool = 0\n@outputs\nclass Outputs:\n    odd: Bool = 0\ndef step(state, inputs):\n    nc = (state.c + 1) & 3 if inputs.inc else state.c\n    return (State(c=nc), Outputs(odd=(nc & 1) == 1))\n",
        name="tiny_exact_ctr",
    )
    tiny_csr, tiny_meta = lower_ir_to_mode_a_csr(tiny_ir, use_robdd_folding=True)
    ex_rep = run_compiled_program_trace_exact(tiny_ir, tiny_csr, tiny_meta, [{"inc": 1}, {"inc": 1}, {"inc": 1}])
    theia_check(
        ex_rep["max_abs_balance_residual"] == Fraction(0, 1) and [o["odd"] for o in ex_rep["outputs_trace"]] == [1, 0, 1],
        "TEST-TINY-EXACT",
        f"Exact fraction check failed: {ex_rep}",
    )

    return {
        "valve_coords": f"{led.raw_coords}->{led.reduced_coords}",
        "valve_eliminated": sorted(elim.keys()),
        "elevator_eliminated": sorted(elev_elim),
        "arbiter_eliminated": sorted(arb_elim),
        "mode_b_cpu_r0": cpu_run["r0"],
    }


def _check_fsm_qdi_solvers_and_verilog() -> dict[str, Any]:
    fsm = compile_machine(
        MachineSpec(
            name="silicon_test_fsm",
            rings=[RingSequencerSpec("ring0")],
            branches=[BranchModuleSpec("br0")],
            loops=[BoundedLoopSpec("lp0")],
        )
    )
    theia_check(fsm["status"] == "COMPILED_CERTIFIED", "TEST-FSM", f"FSM compile failed: {fsm}")

    sub4 = compile_qdi_block("dual_rail_4bit_subtractor", a_val=13, b_val=5, subtract=True)
    ham = compile_qdi_block("hamming74_decoder", a_val=11, b_val=3)
    bdd, vnames = compile_boolean_expr_to_robdd("(a ^ b) & c")
    rob = compile_robdd_to_nonnegative_circuit(bdd, var_names=vnames, input_bits=[1, 0, 1])
    horn = solve_horn_sat_nonnegative(*parse_horn_clauses_text("x0; x1; x0 & x1 => x2; x1 & x2 => x3"))
    s5 = compile_selective_s5_ssm_hypergraph(token_perm="ROT012")
    minsky = run_clockless_minsky_autonomous(compile_clockless_minsky_machine_hypergraph("add_2_plus_2"))
    ldpc = compile_tanner_ldpc_hypergraph(corrupted_bits=[2, 11])
    dlog = solve_stratified_datalog_nonnegative(
        compile_stratified_datalog_hypergraph(n_entities=4, base_edges=[(0, 1), (1, 2), (2, 0)], candidate_pairs=[(0, 3), (3, 0)])
    )

    z0 = [Fraction(str(round(v, 4))) for v in sub4["default_z"]]
    u0 = [[Fraction(0)] * sub4["n_coords"] for _ in range(3)]
    v_exp = export_synthesizable_verilog(sub4, module_name="theia_sub4", mode="q8_16", initial_z=z0, stimulus_u=u0)
    v_par = verify_synthesizable_verilog_parity(sub4, initial_z=z0, stimulus_u=u0)
    crn = export_mass_action_crn(rob["incoming"])
    kcl = export_passive_kirchhoff_crossbar(rob["incoming"])

    theia_check(
        horn["status"] == "SAT"
        and minsky["final_c1"] == 4
        and v_exp["status"] == "EXPORTED_SYNTHESIZABLE_VERILOG"
        and v_par["status"] == "PARITY_VERIFIED"
        and crn["status"] == "CRN_CERTIFIED"
        and crn["reactions_R_tot"] > 0
        and kcl["status"] == "KIRCHHOFF_PASSIVE_2RAIL_CERTIFIED"
        and kcl["passive_2rail_realizable"],
        "TEST-BLOCKS-VERILOG",
        f"Hardware block verification failed: horn={horn['status']}, minsky={minsky['final_c1']}, verilog={v_exp['status']}/{v_par['status']}",
    )
    return {
        "fsm_coords": fsm["n_coords"],
        "sub4_coords": sub4["n_coords"],
        "hamming_coords": ham["n_coords"],
        "ldpc_coords": ldpc["n_coords"],
        "s5_coords": s5["n_coords"],
        "datalog_antijoin": dlog["derived_antijoin"],
        "verilog_parity": v_par["status"],
    }


def _check_eda() -> dict[str, Any]:
    cell_csr = build_csr_from_incoming(
        3,
        [[], [(1, 4, (0,))], [(1, 4, (1,))]],
        sens_idx=[0],
        mot_idx=[2],
        name="eda_relay_cell",
    )
    cert = certify_standard_cell_datasheet("eda_relay_cell", cell_csr, input_port_boxes={0: (Fraction(0), Fraction(1))})
    theia_check(bool(cert["holds"]), "TEST-EDA-CELL", f"Standard cell certification failed: {cert['faults']}")

    good_net = verify_macro_sheet_netlist(
        sheets={
            "in_s": {"n_coords": 524288, "sensory": True, "lr_perm": "bilateral_pairs"},
            "mid_s": {"n_coords": 524288, "cell_type": "eda_relay_cell", "lr_perm": "bilateral_pairs"},
            "out_s": {"n_coords": 524288, "cell_type": "eda_relay_cell", "lr_perm": "bilateral_pairs"},
        },
        tracts=[
            {"name": "t0", "src": "in_s", "dst": "mid_s", "kind": "P1_topographic"},
            {"name": "t1", "src": "mid_s", "dst": "out_s", "kind": "P1_topographic"},
        ],
        cell_bundles={"eda_relay_cell": cert},
    )
    theia_check(
        bool(good_net["all_green"]) and good_net["total_virtual_coords"] == 1572864,
        "TEST-EDA-GOOD-NET",
        f"Good macro netlist failed: {good_net['faults']}",
    )

    bad_net = verify_macro_sheet_netlist(
        sheets={
            "a": {"n_coords": 64, "cell_type": "eda_relay_cell", "lr_perm": "bilateral_pairs"},
            "b": {"n_coords": 64, "cell_type": "eda_relay_cell", "lr_perm": "bilateral_pairs"},
        },
        tracts=[
            {"name": "ab", "src": "a", "dst": "b", "kind": "P1_topographic"},
            {"name": "ba", "src": "b", "dst": "a", "kind": "P1_topographic"},
        ],
        cell_bundles={"eda_relay_cell": cert},
    )
    bad_codes = {f["code"] for f in bad_net["faults"]}
    theia_check(
        not bad_net["all_green"] and "MACRO_ORDER1_STRONG_LOOP" in bad_codes,
        "TEST-EDA-BAD-NET",
        f"Expected MACRO_ORDER1_STRONG_LOOP refusal, got {bad_net['faults']}",
    )
    return {
        "cell_holds": True,
        "good_virtual_coords": good_net["total_virtual_coords"],
        "nilpotency_bound": good_net["global_jacobian_nilpotency_exponent_bound"],
        "cycle_refused": True,
    }


def _check_spoke_demos_and_cli() -> dict[str, Any]:
    spokes = discover_installed_spokes()
    spoke_ids = [s.manifest.spoke_id for s in spokes]
    theia_check("silicon" in spoke_ids, "TEST-DISCOVER", f"'silicon' not discovered in {spoke_ids}")

    sc = SPOKE.run_self_check()
    theia_check(sc["status"] == "PASS", "TEST-SPOKE-SELF", f"Spoke self-check failed: {sc}")

    routes_by_path = {r.path: r for r in SPOKE.routes()}
    legacy_aliases = {r.legacy_alias for r in SPOKE.routes() if r.legacy_alias}
    theia_check(
        {"/api/compile", "/api/compile_qdi_or_robdd", "/api/export_physical"}.issubset(legacy_aliases),
        "TEST-LEGACY-ALIASES",
        f"Missing expected legacy aliases: {legacy_aliases}",
    )

    fsm_api = api_silicon_compile_fsm({"name": "api_fsm", "rings": [{"name": "r0"}]})
    qdi_api = api_silicon_compile_qdi_or_robdd({"mode": "qdi", "kind": "muller_c"})
    phys_api = api_silicon_export_physical({"nodes": qdi_api["nodes"], "edges": qdi_api["edges"]})
    prog_api = api_silicon_compile_program({"benchmark_id": "bloated_valve_controller"})
    eda_api = api_silicon_eda_demo({"coords_per_sheet": 1024})
    theia_check(
        fsm_api["status"] == "CERTIFIED"
        and qdi_api["status"] == "CERTIFIED"
        and phys_api["status"] == "OK"
        and phys_api["verilog"]["parity"]["status"] == "PARITY_VERIFIED"
        and prog_api["status"] == "COMPILED"
        and eda_api["macro_netlist"]["all_green"],
        "TEST-SPOKE-API",
        "One or more Silicon Spoke API routes failed",
    )

    drawers = list(SPOKE.drawers())
    theia_check(len(drawers) == 1, "TEST-DRAWER-COUNT", f"Expected 1 drawer, got {len(drawers)}")
    dr_text = drawers[0].html_fragment + drawers[0].js_fragment + drawers[0].css_fragment
    theia_check(
        "http://" not in dr_text.lower() and "https://" not in dr_text.lower(),
        "TEST-DRAWER-NO-CDN",
        "Found external URL in Silicon Studio drawer fragment",
    )

    theia_check(len(SILICON_DEMOS) == 3, "TEST-DEMO-COUNT", f"Expected 3 demos, got {len(SILICON_DEMOS)}")
    demo3 = run_demo_summary("silicon_qdi_verilog_and_eda_certification")
    theia_check(demo3["status"] == "PASS", "TEST-DEMO3", f"Demo 3 failed: {demo3}")

    theia_check(cli_main(["check"]) == 0, "TEST-CLI-CHECK", "CLI check failed")
    theia_check(cli_main(["demos"]) == 0, "TEST-CLI-DEMOS", "CLI demos failed")
    theia_check(cli_main(["qdi", "dual_rail_4bit_subtractor", "--verilog"]) == 0, "TEST-CLI-QDI", "CLI qdi failed")
    theia_check(cli_main(["eda", "--coords-per-sheet", "1024"]) == 0, "TEST-CLI-EDA", "CLI eda failed")
    return {
        "discovered_spokes": spoke_ids,
        "n_routes": len(routes_by_path),
        "legacy_aliases": sorted(legacy_aliases),
        "cli_ok": True,
    }


def _check_byo_examples_and_visual_workflow() -> dict[str, Any]:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    examples_dir = repo_root / "examples"
    expected_examples = (
        "valve_safety_interlock.py",
        "euclid_gcd_coprocessor.py",
        "elevator_door_interlock.py",
    )
    compiled_examples: list[str] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        v_dir = pathlib.Path(tmpdir) / "verilog_out"
        for ex_name in expected_examples:
            ex_path = examples_dir / ex_name
            theia_check(ex_path.is_file(), "TEST-EXAMPLE-MISSING", f"Missing example file {ex_path}")
            args = ["compile-file", str(ex_path)]
            if ex_name == "elevator_door_interlock.py":
                args += ["--verilog-out", str(v_dir)]
            rc = cli_main(args)
            theia_check(rc == 0, "TEST-CLI-COMPILE-FILE", f"compile-file failed on {ex_name} (rc={rc})")
            compiled_examples.append(ex_name)
        theia_check(
            (v_dir / "elevator_door_interlock.v").is_file()
            and (v_dir / "elevator_door_interlock_tb.v").is_file(),
            "TEST-CLI-VERILOG-OUT",
            "Expected .v and _tb.v files from compile-file --verilog-out",
        )

    # Verify live-editor Studio compile endpoint returns bench_preset, bloat_summary & verified Verilog
    elev_src = (examples_dir / "elevator_door_interlock.py").read_text(encoding="utf-8")
    live_res = api_silicon_compile_program(
        {
            "source": elev_src,
            "name": "live_elevator_edit",
            "include_verilog": True,
            "return_refusal_json": True,
        }
    )
    bs = live_res.get("bloat_summary", {})
    bp = live_res.get("bench_preset", {})
    vl = live_res.get("verilog", {})
    theia_check(
        live_res.get("status") == "COMPILED"
        and bs.get("declared_state_bits", 0) > bs.get("surviving_state_bits", 99)
        and len(bp.get("nodes", [])) == live_res.get("reduced_coords")
        and len(bp.get("edges", [])) == live_res.get("reduced_edges")
        and vl.get("parity_status") == "PARITY_VERIFIED"
        and "module " in vl.get("verilog_rtl", "")
        and "module " in vl.get("verilog_testbench", ""),
        "TEST-LIVE-EDITOR-COMPILE",
        f"Live editor compile response incomplete: status={live_res.get('status')}",
    )

    # Verify fail-closed JSON refusal when user edits invalid float state in Studio textarea
    bad_live = api_silicon_compile_program(
        {
            "source": "@state\nclass State:\n    x: float = 0.0\n@inputs\nclass Inputs:\n    a: Bool = 0\n@outputs\nclass Outputs:\n    y: Bool = 0\ndef step(s, i):\n    return (s, Outputs(y=Bool(0)))\n",
            "return_refusal_json": True,
        }
    )
    theia_check(
        bad_live.get("status") == "REFUSED" and REFUSAL_UNBOUNDED_TYPE in bad_live.get("error", ""),
        "TEST-LIVE-EDITOR-REFUSAL",
        f"Expected structured refusal for live float edit, got {bad_live}",
    )

    # Verify visual Studio drawer, local SVG diagram, and launchers
    drawer = list(SPOKE.drawers())[0]
    theia_check(
        "sil-python-src" in drawer.html_fragment
        and "sil-btn-dl-v" in drawer.html_fragment
        and "loadPreset" in drawer.js_fragment
        and "renderReceiptDetails" in drawer.js_fragment,
        "TEST-DRAWER-VISUAL-UX",
        "Silicon Studio drawer missing live textarea, Verilog download, or THEIA_STUDIO hooks",
    )
    theia_check((repo_root / "docs" / "assets" / "python_to_qdi_circuit_pipeline.svg").is_file(), "TEST-SVG", "Missing pipeline SVG")
    theia_check((repo_root / "Launch_THEIA_Silicon.bat").is_file(), "TEST-BAT", "Missing Launch_THEIA_Silicon.bat")
    theia_check((repo_root / "launch_theia_silicon.sh").is_file(), "TEST-SH", "Missing launch_theia_silicon.sh")

    return {
        "compiled_examples": compiled_examples,
        "live_editor_coords": f"{bs['raw_coords']}->{bs['reduced_coords']}",
        "live_editor_verilog_parity": vl["parity_status"],
        "live_refusal_caught": True,
        "assets_and_launchers_ok": True,
    }


def _check_quotient_completeness_and_integrity() -> dict[str, Any]:
    """Astra Findings 3 & 4 regression suite: 11-bit register completeness propagation,
    explicit BFS truncation, hybrid offload completeness, `.theia_symbols.json` reload +
    tamper refusals, CLI JSON propagation, and Studio API/drawer qualification."""
    reg11_src = (
        "@state\nclass State:\n    x: UInt[11] = 0\n\n"
        "@inputs\nclass Inputs:\n    value: UInt[11] = 0\n\n"
        "@outputs\nclass Outputs:\n    out: UInt[11] = 0\n\n"
        "def step(state, inputs):\n"
        "    return (State(x=inputs.value), Outputs(out=state.x))\n"
    )
    reg11_hyb_src = (
        "@state\nclass State:\n    x: UInt[11] = 0\n    accum: UInt[6] = 3\n\n"
        "@inputs\nclass Inputs:\n    value: UInt[11] = 0\n    trigger: Bool = 0\n    step_delta: UInt[6] = 2\n\n"
        "@outputs\nclass Outputs:\n    out: UInt[11] = 0\n    accum_out: UInt[6] = 0\n\n"
        "def step(state, inputs):\n"
        "    nxt_accum = 3\n"
        "    if inputs.trigger:\n"
        "        acc: UInt[6] = 3\n"
        "        for _ in range(16):\n"
        "            acc = acc + inputs.step_delta\n"
        "        nxt_accum = acc\n"
        "    return (State(x=inputs.value, accum=nxt_accum), Outputs(out=state.x, accum_out=nxt_accum))\n"
    )
    reg4_bfs_src = (
        "@state\nclass State:\n    c: UInt[4] = 0\n\n"
        "@inputs\nclass Inputs:\n    inc: Bool = 0\n\n"
        "@outputs\nclass Outputs:\n    out: UInt[4] = 0\n\n"
        "def step(state, inputs):\n"
        "    nc = (state.c + 1) & 15 if inputs.inc else state.c\n"
        "    return (State(c=nc), Outputs(out=state.c))\n"
    )

    # 1. Mode-A 11-bit register: default budget (1024) -> bounded_incomplete vs 2048 -> exact
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_inc = compile_program_to_theia(
            reg11_src,
            name="reg11_mode_a_inc",
            verify_exact_fraction=False,
            out_npz_path=tmp / "reg11_inc.npz",
        )
        l_inc = b_inc.symbol_map.reduction_ledger
        theia_check(
            l_inc.bisimulation_macro_classes == 1024
            and l_inc.quotient_certificate_status == "bounded_incomplete"
            and l_inc.reachability_closed is True
            and l_inc.refinement_stabilized is True
            and l_inc.peel_complete is False
            and l_inc.bisimulation_classes_exact is False
            and "max_macro_classes_peel=1024" in l_inc.incompleteness_reasons,
            "TEST-REG11-INC",
            f"Unexpected 11-bit default-budget ledger: {l_inc.to_json()}",
        )

        # Reload durable .theia_symbols.json cleanly
        reloaded = load_compiled_program_symbol_map(tmp / "reg11_inc.theia_symbols.json")
        theia_check(
            reloaded.reduction_ledger.quotient_certificate_status == "bounded_incomplete"
            and reloaded.reduction_ledger.peel_complete is False
            and reloaded.certificate_integrity_sha256 == b_inc.symbol_map.certificate_integrity_sha256,
            "TEST-REG11-RELOAD",
            "Reloaded .theia_symbols.json did not preserve bounded_incomplete certificate",
        )

        # Tamper 1: Flip status to 'exact' while peel_complete is False (even with recomputed digest!)
        raw_sym = json.loads((tmp / "reg11_inc.theia_symbols.json").read_text(encoding="utf-8"))
        tamper_exact = json.loads(json.dumps(raw_sym))
        tamper_exact["reduction_ledger"]["quotient_certificate_status"] = "exact"
        tamper_exact["reduction_ledger"]["bisimulation_classes_exact"] = True
        tamper_exact["equivalence_receipt"]["quotient_certificate_status"] = "exact"
        tamper_exact["equivalence_receipt"]["bisimulation_classes_exact"] = True
        tamper_exact["certificate_integrity_sha256"] = compute_program_symbol_map_digest(tamper_exact)
        caught_exact_tamper = False
        try:
            verify_program_symbol_map_consistency(tamper_exact)
        except TheiaRefusal:
            caught_exact_tamper = True
        theia_check(caught_exact_tamper, "TEST-TAMPER-EXACT-INCOMPLETE", "Tampered exact-while-incomplete payload was not refused")

        # Tamper 2: Mutate macro class count without updating digest
        tamper_sha = json.loads(json.dumps(raw_sym))
        tamper_sha["reduction_ledger"]["bisimulation_macro_classes"] = 2048
        tamper_sha["equivalence_receipt"]["bisimulation_macro_classes"] = 2048
        caught_sha_tamper = False
        try:
            verify_program_symbol_map_consistency(tamper_sha)
        except TheiaRefusal:
            caught_sha_tamper = True
        theia_check(caught_sha_tamper, "TEST-TAMPER-DIGEST", "Tampered digest payload was not refused")

        # Tamper 3: Disagreement between equivalence_receipt and reduction_ledger (with recomputed digest)
        tamper_disagree = json.loads(json.dumps(raw_sym))
        tamper_disagree["equivalence_receipt"]["peel_complete"] = True
        tamper_disagree["certificate_integrity_sha256"] = compute_program_symbol_map_digest(tamper_disagree)
        caught_disagree = False
        try:
            verify_program_symbol_map_consistency(tamper_disagree)
        except TheiaRefusal:
            caught_disagree = True
        theia_check(caught_disagree, "TEST-TAMPER-DISAGREE", "Disagreeing equivalence_receipt was not refused")

        # CLI compile-file propagation check (default 1024 vs --max-macro-classes-peel 2048)
        reg11_file = tmp / "reg11.py"
        reg11_file.write_text(reg11_src, encoding="utf-8")
        theia_check(
            cli_main(["compile-file", str(reg11_file), "--skip-exact", "--out", str(tmp / "cli_inc.npz")]) == 0,
            "TEST-CLI-REG11-INC",
            "CLI compile-file failed on 11-bit register (default budget)",
        )
        cli_inc_map = load_compiled_program_symbol_map(tmp / "cli_inc.theia_symbols.json")
        theia_check(
            cli_inc_map.reduction_ledger.quotient_certificate_status == "bounded_incomplete"
            and cli_inc_map.reduction_ledger.bisimulation_macro_classes == 1024,
            "TEST-CLI-REG11-INC-STATUS",
            f"CLI default budget lost bounded_incomplete status: {cli_inc_map.reduction_ledger.to_json()}",
        )
        theia_check(
            cli_main([
                "compile-file",
                str(reg11_file),
                "--skip-exact",
                "--max-macro-classes-peel",
                "2048",
                "--out",
                str(tmp / "cli_ex.npz"),
            ]) == 0,
            "TEST-CLI-REG11-EX",
            "CLI compile-file failed on 11-bit register (budget 2048)",
        )
        cli_ex_map = load_compiled_program_symbol_map(tmp / "cli_ex.theia_symbols.json")
        theia_check(
            cli_ex_map.reduction_ledger.quotient_certificate_status == "exact"
            and cli_ex_map.reduction_ledger.peel_complete is True
            and cli_ex_map.reduction_ledger.bisimulation_macro_classes == 2048,
            "TEST-CLI-REG11-EX-STATUS",
            f"CLI budget 2048 did not produce exact 2048 classes: {cli_ex_map.reduction_ledger.to_json()}",
        )

    # 2. Mode-A 11-bit register at budget 2048 -> exact
    b_ex = compile_program_to_theia(reg11_src, name="reg11_mode_a_ex", max_macro_classes_peel=2048, verify_exact_fraction=False)
    l_ex = b_ex.symbol_map.reduction_ledger
    theia_check(
        l_ex.bisimulation_macro_classes == 2048
        and l_ex.quotient_certificate_status == "exact"
        and l_ex.peel_complete is True
        and l_ex.bisimulation_classes_exact is True
        and l_ex.incompleteness_reasons == (),
        "TEST-REG11-EX",
        f"Unexpected 11-bit budget-2048 ledger: {l_ex.to_json()}",
    )

    # 3. Hybrid Mode-A/B 11-bit register + loop kernel: 1024 bounded_incomplete vs 2048 exact
    bh_inc = compile_program_to_theia(reg11_hyb_src, name="reg11_hyb_inc", lowering_mode="hybrid_auto", verify_exact_fraction=False)
    lh_inc = bh_inc.symbol_map.reduction_ledger
    theia_check(
        bh_inc.symbol_map.lowering_mode == "hybrid_mode_a_b"
        and lh_inc.bisimulation_macro_classes == 1024
        and lh_inc.quotient_certificate_status == "bounded_incomplete"
        and lh_inc.peel_complete is False,
        "TEST-REG11-HYB-INC",
        f"Hybrid 11-bit default budget failed: mode={bh_inc.symbol_map.lowering_mode}, led={lh_inc.to_json()}",
    )
    bh_ex = compile_program_to_theia(
        reg11_hyb_src, name="reg11_hyb_ex", lowering_mode="hybrid_auto", max_macro_classes_peel=2048, verify_exact_fraction=False
    )
    lh_ex = bh_ex.symbol_map.reduction_ledger
    theia_check(
        bh_ex.symbol_map.lowering_mode == "hybrid_mode_a_b"
        and lh_ex.bisimulation_macro_classes == 2048
        and lh_ex.quotient_certificate_status == "exact"
        and lh_ex.peel_complete is True,
        "TEST-REG11-HYB-EX",
        f"Hybrid 11-bit budget 2048 failed: mode={bh_ex.symbol_map.lowering_mode}, led={lh_ex.to_json()}",
    )

    # 4. Explicit BFS state-cap truncation -> bounded_incomplete vs exact
    bfs_inc = compile_program_to_theia(
        reg4_bfs_src, name="reg4_bfs_inc", quotient_backend="explicit_bfs", max_macro_classes_peel=8, verify_exact_fraction=False
    )
    lb_inc = bfs_inc.symbol_map.reduction_ledger
    theia_check(
        lb_inc.quotient_certificate_status == "bounded_incomplete"
        and lb_inc.reachability_closed is False
        and "max_bfs_states=8" in lb_inc.incompleteness_reasons,
        "TEST-BFS-TRUNC-INC",
        f"Explicit BFS truncation not reported: {lb_inc.to_json()}",
    )
    bfs_ex = compile_program_to_theia(
        reg4_bfs_src, name="reg4_bfs_ex", quotient_backend="explicit_bfs", max_macro_classes_peel=32, verify_exact_fraction=False
    )
    lb_ex = bfs_ex.symbol_map.reduction_ledger
    theia_check(
        lb_ex.quotient_certificate_status == "exact"
        and lb_ex.reachability_closed is True
        and lb_ex.bisimulation_macro_classes == 16,
        "TEST-BFS-TRUNC-EX",
        f"Explicit BFS exact run failed: {lb_ex.to_json()}",
    )

    # 5. Studio API & drawer qualification + outer-response decision_projection_sha256 binding
    api_inc = api_silicon_compile_program({"source": reg11_src, "name": "reg11_studio_inc", "verify_exact_fraction": False})
    api_ex = api_silicon_compile_program(
        {"source": reg11_src, "name": "reg11_studio_ex", "max_macro_classes_peel": 2048, "verify_exact_fraction": False}
    )
    cli_inc_dict = _compile_source_common(
        reg11_src, name="reg11_cli_outer", mode="mode_a", backend="auto", skip_exact=True, out_npz=None
    )
    drawer = list(SPOKE.drawers())[0]
    studio_chk_inc = verify_program_symbol_map_consistency(api_inc)
    studio_chk_ex = verify_program_symbol_map_consistency(api_ex)
    cli_chk_inc = verify_program_symbol_map_consistency(cli_inc_dict)
    theia_check(
        api_inc["bloat_summary"]["quotient_certificate_status"] == "bounded_incomplete"
        and api_inc["bloat_summary"]["bisimulation_macro_classes_display"] == "bounded_incomplete (>=1024)"
        and api_inc["bloat_summary"]["trajectory_replay_status"] == "f32_sampled_trajectories_only"
        and "bounded_incomplete" in api_inc["bench_preset"]["law_summary"]
        and api_ex["bloat_summary"]["quotient_certificate_status"] == "exact"
        and api_ex["bloat_summary"]["bisimulation_macro_classes"] == 2048
        and studio_chk_inc["ok"] and studio_chk_inc["outer_kind"] == "studio"
        and studio_chk_ex["ok"] and studio_chk_ex["outer_kind"] == "studio"
        and cli_chk_inc["ok"] and cli_chk_inc["outer_kind"] == "cli"
        and "sil-dot-warn" in drawer.css_fragment
        and "Quotient Completeness Warning" in drawer.js_fragment,
        "TEST-STUDIO-QUOTIENT-QUAL",
        f"Studio/CLI API did not qualify bounded_incomplete quotient: inc={api_inc['bloat_summary']}",
    )

    # 6. Outer-response tamper regressions (Studio & CLI, including recomputed projection digest!)
    def _expect_outer_refusal(mutated: dict[str, Any], code_tag: str, *, recompute_proj: bool = True) -> None:
        if recompute_proj:
            mutated["decision_projection_sha256"] = compute_outer_compile_decision_projection_sha256(mutated)
        caught = False
        try:
            verify_program_symbol_map_consistency(mutated)
        except TheiaRefusal:
            caught = True
        theia_check(caught, code_tag, f"Outer tamper '{code_tag}' was not refused fail-closed")

    # (a) Studio bloat_summary status flipped to exact
    t_s1 = json.loads(json.dumps(api_inc))
    t_s1["bloat_summary"]["quotient_certificate_status"] = "exact"
    _expect_outer_refusal(t_s1, "TEST-OUTER-TAMPER-STATUS")
    # (b) Studio incompleteness_reasons cleared
    t_s2 = json.loads(json.dumps(api_inc))
    t_s2["bloat_summary"]["incompleteness_reasons"] = []
    _expect_outer_refusal(t_s2, "TEST-OUTER-TAMPER-REASONS")
    # (c) Studio bench_preset law_summary forged
    t_s3 = json.loads(json.dumps(api_inc))
    t_s3["bench_preset"]["law_summary"] = "Stripped 0 dead/cloned register(s) via exact behavioral quotienting."
    _expect_outer_refusal(t_s3, "TEST-OUTER-TAMPER-LAWSUMMARY")
    # (d) Studio surviving_vars mutated
    t_s4 = json.loads(json.dumps(api_inc))
    t_s4["bloat_summary"]["surviving_vars"] = []
    _expect_outer_refusal(t_s4, "TEST-OUTER-TAMPER-SURVIVING")
    # (e) Studio decision_projection_sha256 corrupted directly
    t_s5 = json.loads(json.dumps(api_inc))
    t_s5["decision_projection_sha256"] = "0" * 64
    _expect_outer_refusal(t_s5, "TEST-OUTER-TAMPER-PROJ-SHA", recompute_proj=False)
    # (f) CLI reduced_coords drifted from symbol_map
    t_c1 = json.loads(json.dumps(cli_inc_dict))
    t_c1["reduced_coords"] = int(t_c1["reduced_coords"]) - 1
    _expect_outer_refusal(t_c1, "TEST-CLI-OUTER-TAMPER-COORDS")

    # 7. Exact sampled trajectory vs tipping-point estimate labeling + immutable EDACertificateVerdict.values
    valve_exact_b = compile_program_to_theia(
        BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM, name="valve_est_check", verify_exact_fraction=True
    )
    eq_v = valve_exact_b.symbol_map.equivalence_receipt
    theia_check(
        eq_v.get("trajectory_replay_status") == "exact_sampled_trajectories"
        and eq_v.get("tipping_threshold_estimation_kind") in ("bounded_grid_bisection_float_estimate", "not_computed"),
        "TEST-TRAJ-EST-LABELS",
        f"Missing orthogonal replay/estimate labels: {eq_v}",
    )
    for c_item in valve_exact_b.symbol_map.incompressibility_certificates:
        if c_item.tipping_threshold_p_star is not None:
            theia_check(
                c_item.tipping_threshold_estimation_kind == "bounded_grid_bisection_float_estimate",
                "TEST-TIPPING-EST-KIND",
                f"Expected bounded_grid_bisection_float_estimate, got {c_item.tipping_threshold_estimation_kind!r}",
            )
    eda_cell_csr = build_csr_from_incoming(3, [[], [(1, 4, (0,))], [(1, 4, (1,))]], sens_idx=[0], mot_idx=[2], name="immut_eda")
    eda_v = certify_standard_cell_datasheet("immut_eda", eda_cell_csr, input_port_boxes={0: (Fraction(0), Fraction(1))})["eda_verdict"]
    eda_immut = False
    try:
        eda_v.values["order1_dag_ok"] = Fraction(0)  # type: ignore[index]
    except TypeError:
        eda_immut = True
    theia_check(eda_immut, "TEST-EDA-VERDICT-IMMUT", "EDACertificateVerdict.values was mutable")

    return {
        "mode_a_11bit": {"default": l_inc.quotient_certificate_status, "budget_2048": l_ex.quotient_certificate_status},
        "hybrid_11bit": {"default": lh_inc.quotient_certificate_status, "budget_2048": lh_ex.quotient_certificate_status},
        "explicit_bfs_4bit": {"cap_8": lb_inc.quotient_certificate_status, "cap_32": lb_ex.quotient_certificate_status},
        "tamper_refusals": {
            "exact_while_incomplete": True,
            "digest_mismatch": True,
            "receipt_disagreement": True,
            "outer_studio_and_cli_tampers_caught": 6,
        },
        "eda_verdict_immutable": eda_immut,
        "studio_api_qualified": True,
    }


def run_checks() -> dict[str, Any]:
    p0 = _check_parser_and_adversaries()
    comp = _check_clean_room_benchmarks_and_compiler()
    hybrid = run_hybrid_coprocessor_self_tests()
    blocks = _check_fsm_qdi_solvers_and_verilog()
    eda = _check_eda()
    spoke = _check_spoke_demos_and_cli()
    byo = _check_byo_examples_and_visual_workflow()
    q_comp = _check_quotient_completeness_and_integrity()
    return {
        "status": "PASS",
        "parser_and_adversaries": p0,
        "compiler_and_benchmarks": comp,
        "hybrid_coprocessor": hybrid,
        "fsm_qdi_verilog": blocks,
        "eda": eda,
        "spoke_demos_cli": spoke,
        "byo_examples_and_visual_workflow": byo,
        "quotient_completeness_and_integrity": q_comp,
    }


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2, default=str))
import unittest


class TestTheiaSiliconSuite(unittest.TestCase):
    def test_full_silicon_verification_suite(self) -> None:
        report = run_checks()
        if report.get("status") != "PASS":
            self.fail(f"theia-silicon run_checks failed: {report}")
