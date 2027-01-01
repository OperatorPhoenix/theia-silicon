# theia-silicon

**Compile bounded Python controllers into clockless ratiometric circuits with verified register pruning and Verilog parity.**

Digital controllers often carry write-only telemetry counters, mirrored safety flags, and global clock trees. Informal state minimization can merge micro-states that agree today and diverge three cycles later. **theia-silicon** compiles bounded typed Python state machines (valve interlocks, Euclid GCD co-processors, Muller C-elements, dual-rail arithmetic blocks) into nonnegative two-rail ratiometric hypergraph circuits. It removes redundant state through exact symbolic bisimulation with concrete counterexample refusal, and exports synthesizable IEEE-1364 Verilog checked against exact rational rollouts.

> [REFERENCE.md](REFERENCE.md) documents compiler flags, certificate schemas, boundary rules, Lean 4 theorems, and full QDI/EDA scripts.

## Where Heuristic Minimizers and Fixed Comparators Fail

Heuristic RTL simplifiers, uncapped state-space approximations, and fixed-threshold comparators miss three engineering traps that `theia-silicon` handles fail-closed:

| Hardware / Compiler Challenge | What Standard Tooling Misses | What `theia-silicon` Proves and Produces |
| :--- | :--- | :--- |
| **Hidden multi-step interlocks** (Valve controller) | One-step or heuristic register pruning cannot tell a dead timer from a safety bit that stays quiet until Stage 3. | Strips 3 dead or cloned registers (`14 -> 5` state bits, `682 -> 345` coordinates, `-49.4%`). Refuses to drop `purge_armed` and outputs a 3-step witness where Stage 3 safety breaks. |
| **State-space budget exhaustion** (`11`-bit counter, `2,048` states) | Bounded symbolic minimizers can undercount classes without warning or emit unverified partitions when search caps hit. | Halts fail-closed when step, class, or decision-diagram node caps (`200,000` nodes) bind. Records the incomplete status inside the exported symbol map and rejects tampered relabeling even with a recomputed digest. |
| **Iterative loops & conductance shift** (Euclid GCD & two-rail dividers) | Global clocks add skew, fixed `2:1` comparators scrap past `33%` conductance drift, and naive co-processor handshakes can latch stale data. | Offloads bounded loops onto a clockless `REQ / BUSY / DONE` co-processor (`6,676 -> 715` coords, `0.0` caller latch drift during `BUSY`, safe zero quench on stall) using two-rail ratios where uniform conductance scaling cancels out. |

## Quickstart

```bash
pip install arche-dynamics theia-dynamics theia-silicon
```

```python
import theia_silicon

bundle = theia_silicon.compile_program_to_theia(
    theia_silicon.BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
    name="valve_safety_interlock",
    use_robdd_folding=True,
    verify_exact_fraction=True,
)
ledger = bundle.symbol_map.reduction_ledger
eliminated = sorted(item["var"] for item in ledger.eliminated_vars)
certs = sorted(c.var_name for c in bundle.symbol_map.incompressibility_certificates)
print(
    f"bits: {ledger.raw_state_bits}->{ledger.reduced_state_bits}, "
    f"coords: {ledger.raw_coords}->{ledger.reduced_coords}, "
    f"eliminated={eliminated}, certified={certs}"
)
```

```bash
theia-silicon check
theia-silicon compile-file examples/valve_safety_interlock.py
theia-silicon qdi dual_rail_4bit_subtractor --verilog
```

QDI synthesis, Verilog parity, Kirchhoff/CRN export, and linear-time macro-sheet EDA recipes are in [REFERENCE.md](REFERENCE.md).

## Hardware Boundaries and Proof Scope

Dual-rail Shannon multiplexers (zero bleed), quadratic fan-out repeaters (zero read disturb), sensory-gated relays, and clockless `REQ / BUSY / DONE` co-processor handovers are proved trace-preserving in Lean 4. The compiler accepts statically bounded integers, booleans, enums, fixed arrays, and bounded loops. Heap allocation, recursion, and floating-point types are refused fail-closed.

Every pruned register preserves all-time observable traces, and every surviving register carries a concrete counterexample trace that forbids merging. When a state space outgrows reachability, class, or decision-diagram node caps, compilation stops fail-closed as incomplete so no unverified merge slips through.

Passive two-rail zero-current standby holds only in the idealized zero-off-conductance mathematical model. Verilog verification (`Q8.16` error `7.687e-06` and `0` decision mismatches on the Muller C-element) is behavioral RTL parity alone. No post-layout SPICE transistor parasitics, CMOS subthreshold leakage, or fabricated silicon measurements are claimed. Even in the idealized model, erasing a stored latch through an active shunt dissipates positive Joule heat (`4059 / 4208` normalized at tick 1).

This release covers digital QDI lowering, behavioral Verilog synthesis, and linear-time macro-sheet EDA design-rule checks. Analog Pelgrom layout and cryogenic QEC synthesis remain future roadmap items, while their idealized nodal and exact-rational models live in `theia-algorithms`. Full boundary IDs and Lean 4 theorem anchors are collected in [REFERENCE.md](REFERENCE.md).

## Connections to Sibling Repositories

Two-rail positive-cone voltage division is one instance of a wider mathematical pattern shared across the library. In biochemistry (`theia-biophysics`), that same ratio compiles with zero quasi-steady-state residual into conserved nonnegative enzyme pools. In control and algorithm design (`theia-algorithms`), it yields closed-form safety shields without online quadratic programs. In multi-agent diagnostics (`theia`), it drives fail-closed behavioral state reduction.

- Companion paper: [Open Library, Paper P02](https://github.com/OperatorPhoenix/open-library) (*Positive-Cone Clockless Computation*)
- Upstream foundation: [arche-dynamics](https://github.com/OperatorPhoenix/arche-dynamics) · [theia](https://github.com/OperatorPhoenix/theia)
- Adjacent repositories: [theia-algorithms](https://github.com/OperatorPhoenix/theia-algorithms) · [theia-biophysics](https://github.com/OperatorPhoenix/theia-biophysics) · [exact-numerics](https://github.com/OperatorPhoenix/exact-numerics)
- Technical reference and license: [REFERENCE.md](REFERENCE.md) · `MITNC-1.1` (`LicenseRef-MITNC-1.1`; see `LICENSE` and `CITATION.cff`)
