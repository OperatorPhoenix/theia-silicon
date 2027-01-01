"""Demo 2: Auto-Partitioned Hybrid Mode-A + Mode-B Stored-Program Co-Processor (Euclid GCD & K-Loop).

Demonstrates:
  1. Fueled `while bounded_fuel(...)` Euclid GCD offloaded onto an embedded 6-bit Mode-B QDI
     co-processor inside one unified `TheiaCircuit` (`gcd(42, 18) = 6`, `0` exact fan residual,
     `0.0` caller latch drift during `BUSY`).
  2. Exact `O(1)` hybrid coordinate count invariance across `K = 8, 16, 32` counted loops,
     strictly beating pure Mode-A spatial unrolling at `K >= 16`.
  3. Planted missing-`BUSY`-interlock adversary fails closed.
"""
from __future__ import annotations

import json

from theia_silicon.coprocessor import run_hybrid_coprocessor_self_tests


def main() -> int:
    rep = run_hybrid_coprocessor_self_tests()
    print(json.dumps({"demo": "hybrid_coprocessor_euclid_gcd", **rep}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
