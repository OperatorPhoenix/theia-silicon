"""Demo 1: Exact Cosmetic Bloat Elimination vs. Non-Markov 3-Step Interlock Incompressibility.

Compiles the clean-room `BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM` via THEIA's 5-pass exact
quotient middle-end, proving:
  1. 100% of cosmetic/redundant bloat (`cosmetic_led_timer`, `unused_telemetry_counter`,
     `shadow_purge_clone`, tautological guard) is eliminated with 0-residual equivalence.
  2. The hidden load-bearing 3-step `purge_armed` safety interlock survives and receives a
     machine-checkable Myhill-Nerode `leaking_witness` / `hodge_curl` incompressibility certificate.
"""
from __future__ import annotations

import json

from theia_dynamics.core.schema import theia_check
from theia_silicon.benchmarks import BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM
from theia_silicon.compiler import compile_program_to_theia


def main() -> int:
    bundle = compile_program_to_theia(
        BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
        name="bloated_industrial_valve_controller",
        use_robdd_folding=True,
        verify_exact_fraction=True,
    )
    sm = bundle.symbol_map
    led = sm.reduction_ledger
    eliminated = {item["var"]: item["reason"] for item in led.eliminated_vars}
    certs = {c.var_name: c for c in sm.incompressibility_certificates}

    theia_check(
        {"cosmetic_led_timer", "unused_telemetry_counter", "shadow_purge_clone"}.issubset(eliminated),
        "DEMO1-BLOAT",
        f"Expected all 3 cosmetic/clone registers eliminated, got {eliminated}",
    )
    theia_check(
        "purge_armed" in certs and certs["purge_armed"].divergence_horizon_k >= 2,
        "DEMO1-INTERLOCK",
        f"Expected non-Markov incompressibility certificate for purge_armed, got {certs}",
    )
    print(
        json.dumps(
            {
                "demo": "bloat_elimination_and_incompressibility",
                "status": "PASS",
                "raw_coords": led.raw_coords,
                "reduced_coords": led.reduced_coords,
                "raw_state_bits": led.raw_state_bits,
                "reduced_state_bits": led.reduced_state_bits,
                "eliminated_vars": eliminated,
                "incompressibility_certificates": [c.to_json() for c in sm.incompressibility_certificates],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
