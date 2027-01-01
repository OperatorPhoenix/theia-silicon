"""theia_silicon.cli -- Standalone Command-Line Interface for `theia-silicon`.

Subcommands:
  - `theia-silicon compile-file <path.py> [--mode mode_a|hybrid_auto|mode_b] [--verilog-out DIR] [--out out.npz]`
  - `theia-silicon compile <file.py | --benchmark ID> [--mode mode_a|hybrid_auto|mode_b] [--out out.npz]`
  - `theia-silicon qdi <kind> [--a 13] [--b 5] [--verilog]`
  - `theia-silicon eda [--coords-per-sheet 524288]`
  - `theia-silicon demos [--run DEMO_ID]`
  - `theia-silicon check`
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import pathlib
import re
import sys
from typing import Any, Sequence

from theia_dynamics.core.schema import csr_to_exact_incoming

from .benchmarks import BENCHMARK_CATALOG
from .compiler import (
    compile_program_to_theia,
    compute_outer_compile_decision_projection_sha256,
)
from .demos import SILICON_DEMOS, run_demo_summary
from .fsm_and_blocks import (
    QDI_BLOCK_KINDS,
    compile_qdi_block,
    export_synthesizable_verilog,
    verify_synthesizable_verilog_parity,
)
from .spoke import SPOKE, api_silicon_eda_demo


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _safe_verilog_module_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw).strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"theia_{cleaned or 'circuit'}"
    return cleaned.lower()


def _export_bundle_verilog_to_dir(bundle: Any, out_dir: pathlib.Path, *, verilog_mode: str = "q8_16") -> dict[str, Any]:
    csr = bundle.reduced_csr
    inc = csr_to_exact_incoming(csr)
    n = int(csr.n_coords)
    mod_name = _safe_verilog_module_name(bundle.ir.name)
    labels = [f"z{i}" for i in range(n)]
    target = {"incoming": inc, "labels": labels}
    z0 = [Fraction(0)] * n
    stim = [[Fraction(0)] * n for _ in range(2)]
    v_exp = export_synthesizable_verilog(
        target,
        module_name=mod_name,
        mode=verilog_mode,
        initial_z=z0,
        stimulus_u=stim,
    )
    v_par = verify_synthesizable_verilog_parity(target, initial_z=z0, stimulus_u=stim)
    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_path = out_dir / f"{mod_name}.v"
    tb_path = out_dir / f"{mod_name}_tb.v"
    rtl_path.write_text(v_exp["verilog_rtl"], encoding="utf-8")
    tb_path.write_text(v_exp["verilog_testbench"], encoding="utf-8")
    return {
        "module_name": mod_name,
        "rtl_path": str(rtl_path),
        "testbench_path": str(tb_path),
        "verilog_status": v_exp["status"],
        "parity_status": v_par["status"],
    }


def _compile_source_common(
    source_or_path: str | pathlib.Path,
    *,
    name: str,
    mode: str,
    backend: str,
    skip_exact: bool,
    out_npz: str | None,
    verilog_out: str | None = None,
    max_macro_classes_peel: int = 1024,
    max_reach_steps: int = 1024,
    max_bisim_horizon: int = 128,
    max_bdd_nodes: int = 200_000,
) -> dict[str, Any]:
    bundle = compile_program_to_theia(
        source_or_path,
        name=name,
        lowering_mode=mode,
        quotient_backend=backend,
        verify_exact_fraction=not skip_exact,
        max_macro_classes_peel=max_macro_classes_peel,
        max_reach_steps=max_reach_steps,
        max_bisim_horizon=max_bisim_horizon,
        max_bdd_nodes=max_bdd_nodes,
        out_npz_path=out_npz,
    )
    led = bundle.symbol_map.reduction_ledger
    surviving_vars = sorted(
        {
            s.source_var
            for s in bundle.symbol_map.symbols
            if s.role == "state" and not s.eliminated
        }
    )
    report: dict[str, Any] = {
        "status": "COMPILED",
        "program_name": bundle.ir.name,
        "lowering_mode": bundle.symbol_map.lowering_mode,
        "declared_state_bits": int(led.raw_state_bits),
        "surviving_state_bits": int(led.reduced_state_bits),
        "raw_coords": int(led.raw_coords),
        "reduced_coords": int(led.reduced_coords),
        "raw_state_bits": int(led.raw_state_bits),
        "reduced_state_bits": int(led.reduced_state_bits),
        "bisimulation_macro_classes": int(led.bisimulation_macro_classes),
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
        "n_incompressibility_certificates": len(bundle.symbol_map.incompressibility_certificates),
        "incompressibility_certificates": [
            {
                "var_name": c.var_name,
                "kind": c.kind,
                "divergence_horizon_k": int(c.divergence_horizon_k),
                "output_pin": c.output_pin,
            }
            for c in bundle.symbol_map.incompressibility_certificates
        ],
        "preflight_drc": bundle.symbol_map.preflight_drc,
        "symbol_map": bundle.symbol_map.to_json(),
        "out_npz": str(out_npz) if out_npz else None,
    }
    report["decision_projection_sha256"] = compute_outer_compile_decision_projection_sha256(report)
    if verilog_out:
        report["verilog_export"] = _export_bundle_verilog_to_dir(bundle, pathlib.Path(verilog_out))
    return report


def _cmd_compile_file(args: argparse.Namespace) -> int:
    src_path = pathlib.Path(args.path)
    if not src_path.is_file():
        print(f"Source file not found: {src_path}", file=sys.stderr)
        return 2
    name = args.name or src_path.stem
    mode = args.mode or ("hybrid_auto" if "bounded_fuel" in src_path.read_text(encoding="utf-8") else "mode_a")
    rep = _compile_source_common(
        src_path,
        name=name,
        mode=mode,
        backend=args.backend,
        skip_exact=args.skip_exact,
        out_npz=args.out,
        verilog_out=args.verilog_out,
        max_macro_classes_peel=args.max_macro_classes_peel,
        max_reach_steps=args.max_reach_steps,
        max_bisim_horizon=args.max_bisim_horizon,
        max_bdd_nodes=args.max_bdd_nodes,
    )
    _print_json(rep)
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    if args.benchmark:
        if args.benchmark not in BENCHMARK_CATALOG:
            print(f"Unknown benchmark {args.benchmark!r}; choices: {sorted(BENCHMARK_CATALOG)}", file=sys.stderr)
            return 2
        entry = BENCHMARK_CATALOG[args.benchmark]
        source_or_path: str | pathlib.Path = entry["source"]
        name = args.name or entry["name"]
        mode = args.mode or entry["recommended_lowering"]
    elif args.source_file:
        source_or_path = pathlib.Path(args.source_file)
        name = args.name or source_or_path.stem
        mode = args.mode or "mode_a"
    else:
        print("Provide either a source file path or --benchmark <id>.", file=sys.stderr)
        return 2

    rep = _compile_source_common(
        source_or_path,
        name=name,
        mode=mode,
        backend=args.backend,
        skip_exact=args.skip_exact,
        out_npz=args.out,
        verilog_out=args.verilog_out,
        max_macro_classes_peel=args.max_macro_classes_peel,
        max_reach_steps=args.max_reach_steps,
        max_bisim_horizon=args.max_bisim_horizon,
        max_bdd_nodes=args.max_bdd_nodes,
    )
    _print_json(rep)
    return 0


def _cmd_qdi(args: argparse.Namespace) -> int:
    res = compile_qdi_block(args.kind, a_val=args.a, b_val=args.b, subtract=not args.add)
    out: dict[str, Any] = {
        "status": "CERTIFIED",
        "kind": res["kind"],
        "n_coords": res["n_coords"],
        "n_edges": res["n_edges"],
        "meta": res["meta"],
    }
    if args.verilog:
        z0 = [Fraction(str(round(v, 4))) for v in res["default_z"]]
        u0 = [[Fraction(0)] * res["n_coords"] for _ in range(3)]
        v_exp = export_synthesizable_verilog(res, module_name=f"theia_{res['kind']}", mode="q8_16", initial_z=z0, stimulus_u=u0)
        v_par = verify_synthesizable_verilog_parity(res, initial_z=z0, stimulus_u=u0)
        out["verilog_status"] = v_exp["status"]
        out["verilog_parity"] = v_par["status"]
        out["verilog_lines"] = len(v_exp["verilog_rtl"].splitlines())
    _print_json(out)
    return 0


def _cmd_eda(args: argparse.Namespace) -> int:
    rep = api_silicon_eda_demo(
        {
            "coords_per_sheet": args.coords_per_sheet,
            "inject_order1_cycle": args.inject_cycle,
        }
    )
    _print_json(rep)
    return 0 if rep["macro_netlist"]["all_green"] or args.inject_cycle else 1


def _cmd_demos(args: argparse.Namespace) -> int:
    if args.run:
        _print_json(run_demo_summary(args.run))
        return 0
    _print_json(
        {
            "demos": [
                {
                    "demo_id": d.demo_id,
                    "title": d.title,
                    "audience": d.audience,
                    "lean_theorem_anchors": list(d.lean_theorem_anchors),
                    "honest_limit": d.honest_limit,
                }
                for d in SILICON_DEMOS
            ]
        }
    )
    return 0


def _cmd_check(_args: argparse.Namespace) -> int:
    rep = SPOKE.run_self_check()
    _print_json(rep)
    return 0 if rep.get("status") == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="theia-silicon", description="THEIA Digital Silicon, Compiler & EDA CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pcf = sub.add_parser("compile-file", help="Compile a standalone bounded Python file, strip bloat, and optionally export Verilog")
    pcf.add_argument("path", help="Path to a bounded Python step program (e.g. examples/valve_safety_interlock.py)")
    pcf.add_argument("--name", default=None, help="Override compiled program name")
    pcf.add_argument("--mode", choices=("mode_a", "hybrid_auto", "mode_b"), default=None, help="Lowering mode (auto-detects hybrid loops if omitted)")
    pcf.add_argument("--backend", choices=("auto", "symbolic_bdd", "explicit_bfs"), default="auto", help="Quotient backend")
    pcf.add_argument("--max-macro-classes-peel", type=int, default=1024, help="Max macro classes peeled before reporting bounded_incomplete")
    pcf.add_argument("--max-reach-steps", type=int, default=1024, help="Max symbolic reachability iterations")
    pcf.add_argument("--max-bisim-horizon", type=int, default=128, help="Max bisimulation refinement horizon")
    pcf.add_argument("--max-bdd-nodes", type=int, default=200_000, help="Max symbolic ROBDD node budget")
    pcf.add_argument("--skip-exact", action="store_true", help="Skip exact Fraction trajectory verification")
    pcf.add_argument("--out", default=None, help="Optional output .npz bundle path")
    pcf.add_argument("--verilog-out", default=None, help="Optional directory to write verified <name>.v and <name>_tb.v")
    pcf.set_defaults(func=_cmd_compile_file)

    pc = sub.add_parser("compile", help="Compile typed bounded Python program or clean-room benchmark")
    pc.add_argument("source_file", nargs="?", default=None, help="Path to bounded Python step program")
    pc.add_argument("--benchmark", choices=sorted(BENCHMARK_CATALOG.keys()), default=None, help="Named clean-room benchmark")
    pc.add_argument("--name", default=None, help="Override compiled program name")
    pc.add_argument("--mode", choices=("mode_a", "hybrid_auto", "mode_b"), default=None, help="Lowering mode")
    pc.add_argument("--backend", choices=("auto", "symbolic_bdd", "explicit_bfs"), default="auto", help="Quotient backend")
    pc.add_argument("--max-macro-classes-peel", type=int, default=1024, help="Max macro classes peeled before reporting bounded_incomplete")
    pc.add_argument("--max-reach-steps", type=int, default=1024, help="Max symbolic reachability iterations")
    pc.add_argument("--max-bisim-horizon", type=int, default=128, help="Max bisimulation refinement horizon")
    pc.add_argument("--max-bdd-nodes", type=int, default=200_000, help="Max symbolic ROBDD node budget")
    pc.add_argument("--skip-exact", action="store_true", help="Skip exact Fraction trajectory verification")
    pc.add_argument("--out", default=None, help="Optional output .npz bundle path")
    pc.add_argument("--verilog-out", default=None, help="Optional directory to write verified <name>.v and <name>_tb.v")
    pc.set_defaults(func=_cmd_compile)

    pq = sub.add_parser("qdi", help="Compile a certified non-negative QDI hardware primitive")
    pq.add_argument("kind", choices=QDI_BLOCK_KINDS, help="QDI hardware block kind")
    pq.add_argument("--a", type=int, default=13, help="Operand A (default: 13)")
    pq.add_argument("--b", type=int, default=5, help="Operand B (default: 5)")
    pq.add_argument("--add", action="store_true", help="Use addition instead of subtraction where applicable")
    pq.add_argument("--verilog", action="store_true", help="Also export IEEE-1364 Verilog RTL & verify parity")
    pq.set_defaults(func=_cmd_qdi)

    pe = sub.add_parser("eda", help="Run standard-cell RATIONAL-CELL & O(|V|+|E|) macro-sheet EDA DRC")
    pe.add_argument("--coords-per-sheet", type=int, default=524288, help="Virtual coordinates per sheet (even)")
    pe.add_argument("--inject-cycle", action="store_true", help="Inject an illegal Order-1 macro cycle to test refusal")
    pe.set_defaults(func=_cmd_eda)

    pd = sub.add_parser("demos", help="List or run proof-backed Silicon demos")
    pd.add_argument("--run", default=None, help="Demo ID to run")
    pd.set_defaults(func=_cmd_demos)

    pk = sub.add_parser("check", help="Run fast Silicon Spoke self-check")
    pk.set_defaults(func=_cmd_check)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
