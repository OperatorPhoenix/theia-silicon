"""Demo 3: Clockless QDI Hardware Blocks, Synthesizable Verilog RTL Parity & Macro-Sheet EDA DRC.

Demonstrates:
  1. Pure-excitatory (`s = +1` ONLY) Hamming `[7, 4, 3]` self-healing ECC decoder and verified 4-bit
     dual-rail 2's-complement subtractor ALU.
  2. Synthesizable IEEE-1364-2005 Verilog RTL + self-checking testbench export with `PARITY_VERIFIED`.
  3. Standard-cell `RATIONAL-CELL` rational datasheet certification and `O(|V| + |E|)` `J_0^R = 0`
     macro-sheet DRC over `1,048,576` virtual coordinates.
"""
from __future__ import annotations

import json

from theia_dynamics.core.schema import theia_check
from theia_silicon.demos import run_demo_summary


def main() -> int:
    rep = run_demo_summary("silicon_qdi_verilog_and_eda_certification")
    theia_check(rep["status"] == "PASS", "DEMO3-FAIL", f"QDI/Verilog/EDA demo failed: {rep}")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
