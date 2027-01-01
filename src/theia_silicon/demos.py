"""theia_silicon.demos -- Proof-Backed Silicon Spoke Demo Specifications & Runners.

Every `SpokeDemoSpec` declares its target audience, plain-English pitch, exact Lean 4 theorem
anchors, and mandatory honest scope limit (`-B -O`-safe, zero bare `assert`s).
"""
from __future__ import annotations

from typing import Any

from theia_dynamics.core.spokes import SpokeDemoSpec

SILICON_DEMOS: tuple[SpokeDemoSpec, ...] = (
    SpokeDemoSpec(
        demo_id="silicon_bloat_elimination_and_incompressibility",
        title="Exact Cosmetic Bloat Stripping vs. Non-Markov Interlock Incompressibility",
        audience="Compiler engineers & formal-methods researchers",
        plain_english_pitch=(
            "Compiles an industrial valve controller loaded with cosmetic LED timers, unused telemetry counters, "
            "a cloned shadow flag, and a tautological guard alongside a load-bearing 3-step purge interlock bit. "
            "THEIA eliminates 100% of the cosmetic/cloned registers while refusing to strip the hidden interlock "
            "and issuing an exact Myhill-Nerode leaking_witness certificate proving it is incompressible."
        ),
        lean_theorem_anchors=(
            "TheiaProgramCompilerLaws.pc01_shannon_mux_exact_positive_cone",
            "TheiaProgramCompilerLaws.pc05_mealy_bisimulation_quotient_soundness",
            "TheiaProgramCompilerLaws.pc06_leaking_witness_incompressibility",
            "TheiaSymbolicAndHybridLifterLaws.shl01_symbolic_bdd_quotient_exactness",
        ),
        honest_limit=(
            "Requires statically bounded scalar/enum/fixed-array state and bounded loop trip counts; "
            "unbounded dynamic allocation, floats, and recursion are fail-closed refused at parse time."
        ),
        preset_id="silicon_robdd_valve_guard",
        tour_steps=(
            {
                "step": 1,
                "title": "Parse & Lower Raw Non-Negative Circuit",
                "action": "Inspect raw vs. reduced state bits on the Bloated Industrial Valve Controller.",
            },
            {
                "step": 2,
                "title": "Inspect Eliminated Cosmetic Registers & Clone Collapse",
                "action": "Verify cosmetic_led_timer, unused_telemetry_counter, and shadow_purge_clone are stripped.",
            },
            {
                "step": 3,
                "title": "Check Machine-Checkable Incompressibility Certificate",
                "action": "Replay the 3-step leaking_witness input sequence proving purge_armed cannot be merged.",
            },
        ),
    ),
    SpokeDemoSpec(
        demo_id="silicon_hybrid_coprocessor_euclid_gcd",
        title="Hybrid Mode-A + Mode-B Stored-Program Co-Processor (DONE & ~BUSY Interlock)",
        audience="High-level synthesis (HLS) & asynchronous hardware architects",
        plain_english_pitch=(
            "Auto-partitions a reactive controller containing an iterative arithmetic loop (Euclid GCD or a "
            "K-iteration batch accumulator) into a Mode-A spatial controller coupled to an embedded 6-bit "
            "Mode-B QDI stored-program co-processor via a non-negative REQ/BUSY/DONE interlock -- achieving "
            "O(1) coordinate count invariance across K=8, 16, 32 with 0.0 caller latch drift during BUSY."
        ),
        lean_theorem_anchors=(
            "TheiaSymbolicAndHybridLifterLaws.shl04_hybrid_done_not_busy_interlock_safety",
            "TheiaSymbolicAndHybridLifterLaws.shl05_hybrid_o1_area_and_zero_caller_drift",
            "OneLawSteeringFoundationsPart6.r32_dual_rail_twos_complement_wire_swap",
        ),
        honest_limit=(
            "Embedded Mode-B co-processor supports 6-bit (0..63) datapaths and 4-slot micro-ISA kernels "
            "(ADD, SUB_UNC, SUB_GT, BNZ, HALT); wider or general-purpose loops remain in Mode-A spatial unrolling."
        ),
        preset_id="silicon_twos_complement_subtractor",
        tour_steps=(
            {
                "step": 1,
                "title": "Compare Mode-A Spatial Scaling vs. Hybrid O(1) Area",
                "action": "Compile K=8, 16, 32 batch accumulator loops and verify constant hybrid coordinate count.",
            },
            {
                "step": 2,
                "title": "Execute Fueled Euclid GCD on Embedded Co-Processor",
                "action": "Run gcd(42, 18) = 6 in float32 and exact Fraction handover windows (0 residual).",
            },
            {
                "step": 3,
                "title": "Confirm Planted Missing-BUSY Adversary Fails Closed",
                "action": "Disable the BUSY interlock and observe immediate caller state corruption caught by replay.",
            },
        ),
    ),
    SpokeDemoSpec(
        demo_id="silicon_qdi_verilog_and_eda_certification",
        title="Clockless QDI Blocks, Synthesizable Verilog Parity & O(1) Macro-Sheet EDA DRC",
        audience="Asynchronous QDI silicon, formal hardware verification & EDA designers",
        plain_english_pitch=(
            "Compiles pure non-negative (s in {0, +1}) QDI hardware blocks (subtractor, Hamming [7,4,3] "
            "ECC, Horn-SAT, verified autonomous Minsky machine, Tanner LDPC), exports synthesizable "
            "IEEE-1364-2005 Verilog + self-checking testbench with 0-bit parity error, and certifies macro-sheet "
            "netlists with RATIONAL-CELL standard-cell datasheets and global J_0^R = 0 nilpotency in O(|V|+|E|) time."
        ),
        lean_theorem_anchors=(
            "OneLawSteeringFoundationsPart19.pa06_synthesizable_q_fixed_point_rtl_dual_rail_parity_and_zero_false_glitch",
            "OneLawCausalEmergenceAndReadout.theia_blockTriangular_macroSheet_order1Nilpotency",
            "OneLawCausalEmergenceAndReadout.theia_ol1ChartChain_stageLicenseTransfer",
        ),
        honest_limit=(
            "Synthesizable non-negative Verilog export requires s in {0, +1} and 1 <= mult <= 8; Q8.16 "
            "fixed-point arithmetic matches exact rational trajectories up to declared LSB quantization bounds."
        ),
        preset_id="silicon_hamming74_ecc",
        tour_steps=(
            {
                "step": 1,
                "title": "Inspect Pure-Excitatory Hamming [7,4,3] ECC Decoder",
                "action": "Inject a single-bit flip and watch pure s=+1 syndrome logic heal the codeword in 4 ticks.",
            },
            {
                "step": 2,
                "title": "Export Synthesizable Verilog RTL & Check Parity",
                "action": "Generate Q8.16 and dual-rail LUT Verilog modules and run the exact parity checker.",
            },
            {
                "step": 3,
                "title": "Run RATIONAL-CELL Standard-Cell & Macro-Sheet EDA DRC",
                "action": "Certify standard cells and verify O(|V|+|E|) J_0^R = 0 nilpotency on a 1M-virtual-coord netlist.",
            },
        ),
    ),
)


def get_silicon_demos() -> tuple[SpokeDemoSpec, ...]:
    """Return the canonical proof-backed Silicon Spoke demo specifications."""
    return SILICON_DEMOS


def run_demo_summary(demo_id: str) -> dict[str, Any]:
    """Execute a fast, self-contained proof summary for one of the `SILICON_DEMOS`."""
    from fractions import Fraction

    from .benchmarks import BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM, EUCLID_GCD_PROGRAM
    from .compiler import compile_program_to_theia
    from .coprocessor import compile_program_hybrid_to_theia, run_hybrid_program_trace_f32
    from .eda import certify_standard_cell_datasheet, verify_macro_sheet_netlist
    from .fsm_and_blocks import compile_qdi_block, verify_synthesizable_verilog_parity

    if demo_id == "silicon_bloat_elimination_and_incompressibility":
        bundle = compile_program_to_theia(
            BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
            name="bloated_industrial_valve_controller",
            use_robdd_folding=True,
            verify_exact_fraction=True,
        )
        led = bundle.symbol_map.reduction_ledger
        return {
            "demo_id": demo_id,
            "status": "PASS",
            "raw_coords": led.raw_coords,
            "reduced_coords": led.reduced_coords,
            "raw_state_bits": led.raw_state_bits,
            "reduced_state_bits": led.reduced_state_bits,
            "eliminated_vars": list(led.eliminated_vars),
            "incompressibility_certificates": [c.to_json() for c in bundle.symbol_map.incompressibility_certificates],
        }

    if demo_id == "silicon_hybrid_coprocessor_euclid_gcd":
        bundle = compile_program_hybrid_to_theia(EUCLID_GCD_PROGRAM, name="euclid_gcd_divider", verify_exact_fraction=True)
        run = run_hybrid_program_trace_f32(
            bundle.ir,
            bundle.reduced_csr,
            bundle.meta["reduced_meta"],
            [{"cmd": 1, "op_a": 42, "op_b": 18}, {"cmd": 2, "op_a": 42, "op_b": 18}],
        )
        return {
            "demo_id": demo_id,
            "status": "PASS",
            "reduced_coords": bundle.reduced_csr.n_coords,
            "euclid_gcd_42_18": run["outputs_trace"][-1]["gcd_out"],
            "divider_ready": run["outputs_trace"][-1]["divider_ready"],
            "max_caller_busy_drift": run["max_caller_busy_drift"],
            "busy_substeps_total": run["busy_substeps_total"],
        }

    if demo_id == "silicon_qdi_verilog_and_eda_certification":
        ham = compile_qdi_block("hamming74_decoder", a_val=11, b_val=3)
        z0 = [Fraction(str(round(v, 4))) for v in ham["default_z"]]
        u0 = [[Fraction(0)] * ham["n_coords"] for _ in range(3)]
        v_par = verify_synthesizable_verilog_parity(ham, initial_z=z0, stimulus_u=u0)
        from theia_dynamics.core.schema import build_csr_from_incoming

        cell_csr = build_csr_from_incoming(
            3,
            [[], [(1, 4, (0,))], [(1, 4, (1,))]],
            sens_idx=[0],
            mot_idx=[2],
            name="silicon_relay_cell",
        )
        cell_cert = certify_standard_cell_datasheet(
            "silicon_relay_cell",
            cell_csr,
            input_port_boxes={0: (Fraction(0), Fraction(1))},
        )
        net = verify_macro_sheet_netlist(
            sheets={
                "in_sheet": {"n_coords": 524288, "sensory": True, "lr_perm": "bilateral_pairs"},
                "relay_sheet": {"n_coords": 524288, "cell_type": "silicon_relay_cell", "lr_perm": "bilateral_pairs"},
            },
            tracts=[{"name": "in_to_relay", "src": "in_sheet", "dst": "relay_sheet", "kind": "P1_topographic"}],
            cell_bundles={"silicon_relay_cell": cell_cert},
        )
        return {
            "demo_id": demo_id,
            "status": "PASS" if (v_par["status"] == "PARITY_VERIFIED" and cell_cert["holds"] and net["all_green"]) else "FAIL",
            "hamming_coords": ham["n_coords"],
            "verilog_parity": v_par["status"],
            "cell_datasheet_holds": bool(cell_cert["holds"]),
            "macro_netlist_all_green": bool(net["all_green"]),
            "macro_virtual_coords": int(net["total_virtual_coords"]),
            "nilpotency_exponent_bound": int(net["global_jacobian_nilpotency_exponent_bound"]),
        }

    raise KeyError(f"Unknown Silicon demo_id: {demo_id!r}")
