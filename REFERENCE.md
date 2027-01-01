# `theia-silicon`: Technical Reference

> Package coordinates, compiler/QDI/Verilog/EDA API specifications, formal boundary registry (`TSIL-B01` to `TSIL-B03`), compiled Lean 4 theorem table (`TheiaSilicon.*`), and extended verification scripts for `OperatorPhoenix/theia-silicon`.

## 1. Package & Build Coordinates

| Field | Value |
| :--- | :--- |
| **GitHub Repository** | `https://github.com/OperatorPhoenix/theia-silicon` |
| **PyPI Distribution** | `theia-silicon` (`v0.1.6`) |
| **Python Module Import** | `import theia_silicon` |
| **Console Script** | `theia-silicon` (`theia_silicon.cli:main`) and `python -m theia_silicon` |
| **Spoke Plugin Entry Point** | `[project.entry-points."theia_dynamics.spokes"]` -> `silicon = "theia_silicon.spoke:get_spoke"` |
| **Python Runtime** | Python `>= 3.10`; `numpy >= 1.24`, `arche-dynamics >= 0.1.6, < 0.2`, `theia-dynamics >= 0.1.6, < 0.2`; zero `torch`, zero bare `assert`s; `-I -B -O` (Python 3.10) / `-I -P -B -O` (Python 3.11+) safe. |
| **Lean 4 Target & Toolchain** | `lake build TheiaSilicon --wfail` (`2` compiled modules, `12` primary `law` theorems, `0 sorry`, `0` warnings, standard axioms `[propext, Classical.choice, Quot.sound]`), built on `mathlib@v4.32.1`, `arche` (`Arche.Core`), and `theia` (`Theia`). |
| **License & Manifests** | `MITNC-1.1` (`LicenseRef-MITNC-1.1`; see `LICENSE`), `CITATION.cff`, `release_manifest.json`, `symbol_redirects.json`, `public_theorem_index.json`. |

### Governing Positive-Cone Two-Rail Equilibrium

Every compiled gate obeys the positive-cone constraint ($s \in \{0, +1\}$, integer multiplicity $1 \le m \le 8$, factor arity $1 \le k \le 3$). Its update matches a passive two-rail (`+1 V` / `0 V`) Kirchhoff resistive divider:

$$V_i^* = \frac{G_{\text{pos}}(i)}{G_{\text{pos}}(i) + G_{\text{gnd}}(i)}$$

## 2. Public CLI & Python API Reference

### Command-Line Interface (`theia-silicon`)

```bash
theia-silicon check
theia-silicon demos
theia-silicon compile-file examples/valve_safety_interlock.py
theia-silicon compile-file examples/euclid_gcd_coprocessor.py --mode hybrid_auto
theia-silicon qdi dual_rail_4bit_subtractor --verilog
theia-silicon eda --coords-per-sheet 524288
```

### Compiler, Symbolic Quotient & Benchmark API (`theia_silicon`)

- Compilation entry points: `compile_program_to_theia(program, name=..., mode=..., use_robdd_folding=True, verify_exact_fraction=True)`, `verify_program_symbol_map_consistency(...)`, `compute_outer_compile_decision_projection_sha256(...)`, `BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM`, `BENCHMARK_CATALOG`.
- Certificate and incomplete-quotient semantics: `quotient_certificate_status` emits `"exact"` only when reachability, refinement stabilization, and peeling all close. Exhausting step (`max_reach_steps = 1024`), class (`max_macro_classes_peel = 1024`), or ROBDD node (`max_nodes = 200000` -> `THEIA[BDD-NODE-BUDGET-EXCEEDED]`) budgets fails closed as `"bounded_incomplete"` with `incompleteness_reasons` stored in `.theia_symbols.json`. Tampering with the artifact to claim `"exact"` is rejected fail-closed even if the SHA-256 digest is recomputed.
- Shipped benchmarks: Industrial Valve Interlock (`examples/valve_safety_interlock.py`, `14 -> 5` state bits, `682 -> 345` coords, `-49.4%`, strips `cosmetic_led_timer`, `unused_telemetry_counter`, `shadow_purge_clone`, certifies `purge_armed` via 3-step CEGAR `leaking_witness`); Euclid GCD Co-Processor (`examples/euclid_gcd_coprocessor.py`, `24 -> 8` state bits, `6,676 -> 715` coords, `-89.3%`, `0.0` caller latch drift during `BUSY`).

### QDI Blocks, Behavioral Verilog RTL & EDA DRC

- QDI and Verilog exports: `compile_qdi_block(kind, ...)`, `QDI_BLOCK_KINDS` (`muller_c`, `dual_rail_4bit_subtractor`, ALU/CPU/ECC/Horn-SAT/Datalog blocks), `export_synthesizable_verilog(..., mode="q8_16")`, `verify_synthesizable_verilog_parity(...)` (`muller_c`: `status = "PARITY_VERIFIED"`, `max_q16_vs_exact_abs_err = 7.687e-06`, `decision_mismatches = 0`, `false_rail_glitches = 0`), `export_passive_kirchhoff_crossbar(...)`, `export_mass_action_crn(...)`, `audit_landauer_shunt_erasure_joule_heat()` (`4059 / 4208` normalized Joule heat at tick 1).
- Hierarchical EDA checks: `certify_standard_cell_datasheet(...)`, `verify_macro_sheet_netlist(...)` (`O(|V| + |E|)` verification across `524,288`-coord sheets).
- Standalone demos (`demos/`): `demos/demo_bloat_elimination_and_incompressibility.py`, `demos/demo_hybrid_coprocessor_euclid_gcd.py`, and `demos/demo_qdi_verilog_and_eda_certification.py`.

## 3. Formal Mathematical Boundaries (`TSIL-B01` to `TSIL-B03`) & 4-Level Hardware Scoping

| Boundary ID | Category | Exact Formal Scope / Impossibility Wall |
| :--- | :--- | :--- |
| **`TSIL-B01`** | `regime_condition` | **Bounded-Type & Bounded-Control Compilation Scope:** Mode-A spatial compilation and ROBDD quotienting accept statically bounded `Bool`, `UInt`, `Int`, `Enum`, and `FixedArray` registers and statically bounded control flow (`while bounded_fuel(..., max_steps=...)`). Unbounded heap, recursion, and floating-point constructs are refused fail-closed via `TheiaRefusal` (`PROG-UNBOUNDED-TYPE` / `PROG-UNBOUNDED-CONTROL`). |
| **`TSIL-B02`** | `sharp_wall` | **Incompressibility & Non-Markovian Interlock Lower Bound (`PC_06`):** Whenever a CEGAR `leaking_witness` exhibits two reachable states differing on a state bit with diverging future observable traces, merging those states is provably unsound (`PC_06`). Symbolic ROBDD quotients halt fail-closed as `"bounded_incomplete"` whenever reachability, refinement, or node budgets (`max_nodes = 200000`) do not close. |
| **`TSIL-B03`** | `regime_condition` | **Wave-1 Digital/QDI/Verilog Scope vs. Wave-2 Cryo-QEC & Pelgrom Analog Roadmap:** Wave-1 `theia-silicon` ships executable Python compilers for typed bounded software, ROBDD/CEGAR quotients, Mode-A/B hybrid co-processors, QDI/ALU/CPU/ECC/CRN/Kirchhoff blocks, behavioral IEEE-1364 Verilog RTL, and macro-sheet EDA DRC. Cryogenic QEC (`R68`/`R82`) and $\pm 50\%$ Pelgrom analog silicon compilers (`R80`) remain Wave-2 Python roadmap items (their Level-1/2 exact-rational models live in `theia-algorithms`). |

### Four-Level Hardware Claim Scoping

| Level | Scope | Status in `theia-silicon` |
| :---: | :--- | :--- |
| **1** | Idealized mathematical model ($G_{\text{off}} = 0, G_{\text{pos}} = 0$, normalized $V_{DD} = 1\text{ V}, G_0 = 1\text{ S}$); active shunt erasure dissipates positive Joule heat (`4059/4208` at tick 1) | Proved in Lean 4 |
| **2** | Exact `fractions.Fraction` and `float32` hypergraph simulation | Verified executable |
| **3** | Behavioral IEEE-1364 Verilog export, `Q8.16` parity, ROBDD/CEGAR quotients, and macro-sheet EDA DRC | Behavioral parity verified |
| **4** | Post-layout SPICE transistor parasitics, static timing sign-off, CMOS subthreshold leakage watts, or fabricated silicon | **None claimed** |

## 4. Compiled Lean 4 Theorem Anchors & Manuscript Crosswalk

Validated verbatim against `public_theorem_index.json` (`theia-silicon` `v0.1.6`): **`2` modules**, **`12` primary `law` theorems** (`12/12` `extent = "law"`), `0 sorry`, `0` warnings, standard axioms `[propext, Classical.choice, Quot.sound]`.

| Module | Compiled Theorem Anchor | Role |
| :--- | :--- | :--- |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_01_dual_rail_shannon_mux_selects_active_rail_with_zero_bleed` | Dual-rail positive-cone Shannon MUX lowering with zero bleed |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_02_quadratic_fanout_repeater_preserves_latch_and_propagates_without_read_disturb` | Read-disturb-free quadratic fan-out buffering |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_03_ol3_sensory_power_gated_motor_relay_zero_dark_and_powered_readout` | Level-1 zero-dark sensory-power-gated output relay |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_04_backward_active_cone_elimination_preserves_all_time_trajectory` | Exact backward inactive-cone pruning |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_05_forward_bisimulation_quotient_preserves_observable_trace` | Forward bisimulation trace equivalence |
| `TheiaSilicon.ProgramCompilerLaws` | `PC_06_cegar_leaking_witness_forbids_sound_quotient_merge` | CEGAR leaking-witness incompressibility lower bound |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_01_symbolic_bisimulation_inductive_fixed_point_implies_all_word_trace_equality` | Symbolic bisimulation inductive fixed point -> all-word equality |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_02_symbolic_unobservable_register_projection_soundness_across_arbitrary_width` | Arbitrary-width write-only/dead register projection |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_03_symbolic_clone_substitution_preserves_all_time_mealy_trace` | Duplicate shadow-register clone substitution |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_04_positive_cone_coprocessor_busy_interlock_holds_caller_latch_and_blocks_commit` | Co-processor `BUSY` pure-shunt interlock |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_05_positive_cone_coprocessor_done_handover_commits_result_vs_stuck_busy_quench` | `DONE and not BUSY` commit vs. stuck-`BUSY` deterministic quench |
| `TheiaSilicon.SymbolicAndHybridLifterLaws` | `SHL_06_isa_scratch_register_overwrite_induces_exact_mealy_bisimulation` | Generic ISA scratch-register overwrite bisimulation |

Companion manuscript: `P02` (*Positive-Cone Clockless Computation*, Wave 2 for external hardware venues pending post-synthesis SPICE benchmarks).

Phoenix directed the scientific questions, architecture, and falsification standards. Formal Lean 4 proofs and software were co-developed with AI research agents and checked independently by the Lean 4 kernel (`0 sorry`, standard axioms) and exact rational verification suites.

## 5. Extended Verification Recipes

### Recipe 1: Compile Valve Safety Interlock, Strip Bloat & Verify Incompressibility Certificates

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

### Recipe 2: Synthesize 4-Bit Dual-Rail QDI Subtractor, Verify Behavioral Verilog Parity & Physical Netlists

```python
from fractions import Fraction
import theia_silicon

sub4 = theia_silicon.compile_qdi_block("dual_rail_4bit_subtractor", a_val=13, b_val=5, subtract=True)
z0 = [Fraction(str(round(v, 4))) for v in sub4["default_z"]]
u0 = [[Fraction(0)] * sub4["n_coords"] for _ in range(3)]

verilog = theia_silicon.export_synthesizable_verilog(
    sub4, module_name="theia_sub4", mode="q8_16", initial_z=z0, stimulus_u=u0
)
parity = theia_silicon.verify_synthesizable_verilog_parity(sub4, initial_z=z0, stimulus_u=u0)
kcl = theia_silicon.export_passive_kirchhoff_crossbar(sub4["incoming"])
crn = theia_silicon.export_mass_action_crn(sub4["incoming"])
print(
    f"verilog={verilog['status']}, parity={parity['status']}, "
    f"kirchhoff_passive={kcl['passive_2rail_realizable']}, crn_rxns={crn['reactions_R_tot']}"
)
```

### Recipe 3: Dynamic THEIA Spoke Discovery & `O(|V| + |E|)` Macro-Sheet EDA DRC

```python
from fractions import Fraction
from theia_dynamics.core.schema import build_csr_from_incoming
from theia_dynamics.core.spokes import discover_installed_spokes
import theia_silicon

spoke_ids = [s.manifest.spoke_id for s in discover_installed_spokes()]
cell_csr = build_csr_from_incoming(3, [[], [(1, 4, (0,))], [(1, 4, (1,))]], sens_idx=[0], mot_idx=[2], name="relay")
cell_cert = theia_silicon.certify_standard_cell_datasheet("relay", cell_csr, input_port_boxes={0: (Fraction(0), Fraction(1))})
net = theia_silicon.verify_macro_sheet_netlist(
    sheets={
        "in_s": {"n_coords": 524288, "sensory": True, "lr_perm": "bilateral_pairs"},
        "mid_s": {"n_coords": 524288, "cell_type": "relay", "lr_perm": "bilateral_pairs"},
        "out_s": {"n_coords": 524288, "cell_type": "relay", "lr_perm": "bilateral_pairs"},
    },
    tracts=[
        {"name": "t0", "src": "in_s", "dst": "mid_s", "kind": "P1_topographic"},
        {"name": "t1", "src": "mid_s", "dst": "out_s", "kind": "P1_topographic"},
    ],
    cell_bundles={"relay": cell_cert},
)
print(
    f"spokes={spoke_ids}, cell_holds={cell_cert['holds']}, "
    f"macro_green={net['all_green']}, virtual_coords={net['total_virtual_coords']}"
)
```

### Recipe 4: Standalone Test Suite & Lean 4 Kernel Build

```bash
python -I -B -O -m unittest discover -s tests -v
lake build TheiaSilicon --wfail
```

---

---

---

### Citation and External Literature

Cite this repository via [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* sidebar) as `Phoenix (2027), theia-silicon, https://github.com/OperatorPhoenix/theia-silicon`. Primary external literature engaged across this package and companion manuscript P02 includes Sutherland (1989, DOI `10.1145/63526.63532`), Martin (1990), Bryant (1986, DOI `10.1109/TC.1986.1676819`), Clarke et al. (2000, DOI `10.1007/10722167_15`), and Landauer (1961, DOI `10.1147/rd.53.0183`). Full bibliographic records and BibTeX templates live in [`open-library/REFERENCES.md`](https://github.com/OperatorPhoenix/open-library/blob/main/REFERENCES.md).
