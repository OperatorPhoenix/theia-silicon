"""theia_silicon.benchmarks -- Clean-Room Hardware & Systems Benchmark Programs for THEIA Silicon.

Every benchmark is a pure, statically bounded Python step program (`@state`, `@inputs`, `@outputs`,
`def step(state, inputs)`) designed for compiler engineers, formal-methods researchers, and
asynchronous QDI silicon / EDA verification:
  1. `EUCLID_GCD_PROGRAM`: Fueled `while bounded_fuel(...)` Euclid GCD handshake unit with a
     16-bit cosmetic heartbeat counter (offloads Euclid GCD onto the embedded Mode-B 6-bit
     co-processor while stripping the 16-bit timer via Symbolic ROBDD Quotienting).
  2. `make_industrial_batch_accumulator_program(k_iters)`: Reactive multi-stage industrial batch
     controller + `K`-iteration counted accumulator loop (`for _ in range(K)`) + 16-bit cosmetic
     uptime counter, demonstrating exact `O(1)` Hybrid Mode-A/B area invariance across `K = 8, 16, 32`.
  3. `TRAFFIC_ELEVATOR_INTERLOCK_PROGRAM`: Safety-critical 4-floor elevator / hoist door interlock
     controller with emergency-stop latch, overload sensor, and mutual-exclusion safety outputs.
  4. `PIPELINED_PACKET_ARBITER_PROGRAM`: Two-port pipelined packet arbiter with round-robin
     priority flip-flop, credit buffer, and backpressure stall logic.
  5. `BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM`: Adversarial planted-bloat industrial purge
     valve controller mixing 100% cosmetic/redundant state bloat (`cosmetic_led_timer`,
     `unused_telemetry_counter`, cloned `shadow_purge_clone`, tautology-masked guard) with a
     load-bearing non-Markov 3-step `purge_armed` safety interlock bit (proving exact 100% bloat
     elimination AND machine-checkable `leaking_witness` / `hodge_curl` incompressibility).
"""
from __future__ import annotations

from typing import Any


EUCLID_GCD_PROGRAM: str = """
@state
class State:
    stage: Enum[4] = 0
    gcd_reg: UInt[6] = 0
    heartbeat_timer: UInt[16] = 0

@inputs
class Inputs:
    cmd: Enum[4] = 0
    op_a: UInt[6] = 12
    op_b: UInt[6] = 8

@outputs
class Outputs:
    divider_ready: Bool = 0
    gcd_out: UInt[6] = 0

def step(state, inputs):
    nxt_timer = state.heartbeat_timer + 7
    nxt_stage = state.stage
    nxt_gcd = state.gcd_reg

    if state.stage == 0:
        if inputs.cmd == 1:
            nxt_stage = 1
    elif state.stage == 1:
        if inputs.cmd == 2:
            a: UInt[6] = inputs.op_a
            b: UInt[6] = inputs.op_b
            while bounded_fuel((a != b) and (a > 0) and (b > 0), max_steps=24):
                if a > b:
                    a = a - b
                elif b > a:
                    b = b - a
            nxt_gcd = a
            nxt_stage = 2

    divider_ready = (nxt_stage == 2) and (nxt_gcd == 6)
    return (
        State(stage=nxt_stage, gcd_reg=nxt_gcd, heartbeat_timer=nxt_timer),
        Outputs(divider_ready=divider_ready, gcd_out=nxt_gcd),
    )
"""


def make_industrial_batch_accumulator_program(k_iters: int) -> str:
    """Mixed 4-stage reactive industrial controller + `K`-step counted batch accumulator + 16-bit timer."""
    kv = int(k_iters)
    return f"""
@state
class State:
    stage: Enum[4] = 0
    diag_panel: Bool = 0
    accum: UInt[6] = 3
    uptime_timer: UInt[16] = 0

@inputs
class Inputs:
    cmd: Enum[4] = 0
    step_delta: UInt[6] = 2

@outputs
class Outputs:
    panel_active: Bool = 0
    batch_done: Bool = 0
    accum_out: UInt[6] = 0

def step(state, inputs):
    nxt_timer = state.uptime_timer + 1
    nxt_stage = state.stage
    nxt_panel = state.diag_panel
    nxt_accum = state.accum

    if state.stage == 0:
        if inputs.cmd == 1:
            nxt_stage = 1
        elif inputs.cmd == 2:
            nxt_panel = not state.diag_panel
    elif state.stage == 1:
        if inputs.cmd == 1:
            nxt_stage = 2
        elif inputs.cmd == 0:
            nxt_stage = 0
    elif state.stage == 2:
        if inputs.cmd == 3:
            acc: UInt[6] = state.accum
            for _ in range({kv}):
                acc = acc + inputs.step_delta
            nxt_accum = acc
            nxt_stage = 3
        elif inputs.cmd == 0:
            nxt_stage = 1

    panel_active = (nxt_stage == 1) or (nxt_stage == 2) or nxt_panel
    batch_done = (nxt_stage == 3)
    return (
        State(stage=nxt_stage, diag_panel=nxt_panel, accum=nxt_accum, uptime_timer=nxt_timer),
        Outputs(panel_active=panel_active, batch_done=batch_done, accum_out=nxt_accum),
    )
"""


TRAFFIC_ELEVATOR_INTERLOCK_PROGRAM: str = """
@state
class State:
    floor: Enum[4] = 0
    door_open: Bool = 1
    estop_latched: Bool = 0
    cab_led_phase: UInt[3] = 0

@inputs
class Inputs:
    req: Enum[4] = 0
    estop: Bool = 0
    overload: Bool = 0

@outputs
class Outputs:
    hoist_enable: Bool = 0
    door_lock: Bool = 0
    alarm: Bool = 0
    at_top: Bool = 0

def step(state, inputs):
    # Cosmetic cab lighting phase counter (does not affect any safety interlock output)
    nxt_led = (state.cab_led_phase + 1) & 7
    nxt_floor = state.floor
    nxt_door = state.door_open
    nxt_estop = state.estop_latched or inputs.estop
    hoist_enable = Bool(0)

    if inputs.req == 3 and (not inputs.estop) and (not inputs.overload):
        nxt_estop = Bool(0)

    if nxt_estop or inputs.overload:
        nxt_door = Bool(1)
        hoist_enable = Bool(0)
    else:
        if inputs.req == 0:
            nxt_door = Bool(1)
        elif inputs.req == 1:
            if state.door_open:
                nxt_door = Bool(0)
            else:
                if state.floor < 3:
                    nxt_floor = state.floor + 1
                    hoist_enable = Bool(1)
        elif inputs.req == 2:
            if state.door_open:
                nxt_door = Bool(0)
            else:
                if state.floor > 0:
                    nxt_floor = state.floor - 1
                    hoist_enable = Bool(1)

    door_lock = not nxt_door
    alarm = nxt_estop or inputs.overload
    at_top = nxt_floor == 3
    return (
        State(floor=nxt_floor, door_open=nxt_door, estop_latched=nxt_estop, cab_led_phase=nxt_led),
        Outputs(hoist_enable=hoist_enable, door_lock=door_lock, alarm=alarm, at_top=at_top),
    )
"""


PIPELINED_PACKET_ARBITER_PROGRAM: str = """
@state
class State:
    rr_priority: Bool = 0
    credit: UInt[2] = 2
    pipe_valid: Bool = 0
    pipe_port: Bool = 0
    stats_counter: UInt[3] = 0

@inputs
class Inputs:
    req_a: Bool = 0
    req_b: Bool = 0
    downstream_stall: Bool = 0

@outputs
class Outputs:
    grant_a: Bool = 0
    grant_b: Bool = 0
    out_valid: Bool = 0
    out_port: Bool = 0

def step(state, inputs):
    # Cosmetic local statistics counter (stripped by quotient pass)
    nxt_stats = (state.stats_counter + 1) & 7
    nxt_rr = state.rr_priority
    nxt_credit = state.credit
    nxt_pvalid = state.pipe_valid
    nxt_pport = state.pipe_port
    grant_a = Bool(0)
    grant_b = Bool(0)

    if inputs.downstream_stall:
        if state.credit < 3:
            nxt_credit = state.credit + 1
    else:
        can_issue = state.credit > 0
        if can_issue and inputs.req_a and inputs.req_b:
            if state.rr_priority:
                grant_b = Bool(1)
                nxt_pport = Bool(1)
                nxt_rr = Bool(0)
            else:
                grant_a = Bool(1)
                nxt_pport = Bool(0)
                nxt_rr = Bool(1)
            nxt_pvalid = Bool(1)
            nxt_credit = state.credit - 1
        elif can_issue and inputs.req_a:
            grant_a = Bool(1)
            nxt_pport = Bool(0)
            nxt_pvalid = Bool(1)
            nxt_rr = Bool(1)
            nxt_credit = state.credit - 1
        elif can_issue and inputs.req_b:
            grant_b = Bool(1)
            nxt_pport = Bool(1)
            nxt_pvalid = Bool(1)
            nxt_rr = Bool(0)
            nxt_credit = state.credit - 1
        else:
            nxt_pvalid = Bool(0)
            if state.credit < 3:
                nxt_credit = state.credit + 1

    return (
        State(
            rr_priority=nxt_rr,
            credit=nxt_credit,
            pipe_valid=nxt_pvalid,
            pipe_port=nxt_pport,
            stats_counter=nxt_stats,
        ),
        Outputs(
            grant_a=grant_a,
            grant_b=grant_b,
            out_valid=nxt_pvalid,
            out_port=nxt_pport,
        ),
    )
"""


BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM: str = """
@state
class State:
    valve_stage: Enum[6] = 0
    diag_panel: Bool = 0
    purge_armed: Bool = 0
    cosmetic_led_timer: UInt[4] = 0
    unused_telemetry_counter: UInt[4] = 0
    shadow_purge_clone: Bool = 0

@inputs
class Inputs:
    cmd: Enum[4] = 0

@outputs
class Outputs:
    bus_a: Bool = 0
    bus_b: Bool = 0
    vent_ok: Bool = 0
    ack: Bool = 0
    fault: Bool = 0

def step(state, inputs):
    # Cosmetic bloat: 4-bit LED timer + 4-bit unused telemetry counter + cloned shadow flag + tautology
    next_led = (state.cosmetic_led_timer + 1) & 15
    next_telem = (state.unused_telemetry_counter + 5) & 15
    taut = (state.cosmetic_led_timer == state.cosmetic_led_timer) or (state.unused_telemetry_counter == 7)

    next_stage = state.valve_stage
    next_diag = state.diag_panel
    next_purge = state.purge_armed
    ack = Bool(0)
    fault = Bool(0)

    if state.valve_stage == 0:
        # Stage 0: cmd=1 arms hidden 3-step purge interlock & advances; cmd=2 skips arming & advances!
        # purge_armed is unobservable in Stage 1 and Stage 2 -- only Stage 3's valve interlock checks it!
        if inputs.cmd == 1 and taut:
            next_purge = Bool(1)
            next_stage = 1
            ack = Bool(1)
        elif inputs.cmd == 2:
            next_stage = 1
            ack = Bool(1)
        else:
            fault = Bool(1)
    elif state.valve_stage == 1:
        # Stage 1: pre-pressurize / diagnostic panel toggle
        if inputs.cmd == 1:
            next_diag = not state.diag_panel
            ack = Bool(1)
        elif inputs.cmd == 2:
            next_stage = 2
            ack = Bool(1)
        else:
            fault = Bool(1)
    elif state.valve_stage == 2:
        # Stage 2: seal-check corridor (advances to Stage 3 interlock regardless of purge_armed!)
        if inputs.cmd == 2:
            next_stage = 3
            ack = Bool(1)
        elif inputs.cmd == 0:
            next_stage = 1
        else:
            fault = Bool(1)
    elif state.valve_stage == 3:
        # Stage 3: main interlock -- reads BOTH purge_armed AND syntactically live shadow_purge_clone!
        if inputs.cmd == 3 and state.purge_armed and state.shadow_purge_clone:
            next_stage = 4
            ack = Bool(1)
        else:
            fault = Bool(1)
    elif state.valve_stage == 4:
        if inputs.cmd == 1:
            next_stage = 5
            ack = Bool(1)
        else:
            fault = Bool(1)
    else:
        next_stage = 5

    next_shadow = next_purge
    # Observable bus projections do NOT expose purge_armed directly!
    bus_a = (next_stage == 0) or (next_stage == 2) or (next_stage == 4) or next_diag
    bus_b = (next_stage == 1) or (next_stage == 2) or (next_stage == 3)
    vent_ok = (next_stage == 5)
    return (
        State(
            valve_stage=next_stage,
            diag_panel=next_diag,
            purge_armed=next_purge,
            cosmetic_led_timer=next_led,
            unused_telemetry_counter=next_telem,
            shadow_purge_clone=next_shadow,
        ),
        Outputs(bus_a=bus_a, bus_b=bus_b, vent_ok=vent_ok, ack=ack, fault=fault),
    )
"""


BENCHMARK_CATALOG: dict[str, dict[str, Any]] = {
    "bloated_valve_controller": {
        "name": "bloated_industrial_valve_controller",
        "title": "Bloated Industrial Valve Controller (3-Step Non-Markov Purge Interlock)",
        "source": BLOATED_INDUSTRIAL_VALVE_CONTROLLER_PROGRAM,
        "recommended_lowering": "mode_a",
        "sample_inputs": [{"cmd": 1}, {"cmd": 2}, {"cmd": 2}, {"cmd": 3}, {"cmd": 1}],
        "expected_eliminated": ["cosmetic_led_timer", "unused_telemetry_counter", "shadow_purge_clone"],
        "expected_surviving": ["valve_stage", "diag_panel", "purge_armed"],
        "description": (
            "Planted-bloat hardware controller mixing cosmetic 4-bit LED timer, unused 4-bit telemetry counter, "
            "cloned shadow flag, and tautological guard against a load-bearing 3-step purge interlock bit."
        ),
    },
    "euclid_gcd": {
        "name": "euclid_gcd_divider",
        "title": "Euclid GCD Clock-Divider Unit (Hybrid Mode-A + Mode-B Co-Processor)",
        "source": EUCLID_GCD_PROGRAM,
        "recommended_lowering": "hybrid_auto",
        "sample_inputs": [
            {"cmd": 1, "op_a": 42, "op_b": 18},
            {"cmd": 2, "op_a": 42, "op_b": 18},
        ],
        "expected_eliminated": ["heartbeat_timer"],
        "expected_surviving": ["stage", "gcd_reg"],
        "description": (
            "Fueled while-loop Euclid GCD unit with a 16-bit cosmetic heartbeat timer stripped via Symbolic ROBDD "
            "quotienting and iterative arithmetic offloaded onto the embedded 6-bit Mode-B QDI co-processor."
        ),
    },
    "traffic_elevator_interlock": {
        "name": "traffic_elevator_interlock",
        "title": "4-Floor Elevator / Hoist Safety Interlock Controller",
        "source": TRAFFIC_ELEVATOR_INTERLOCK_PROGRAM,
        "recommended_lowering": "mode_a",
        "sample_inputs": [
            {"req": 1, "estop": 0, "overload": 0},
            {"req": 1, "estop": 0, "overload": 0},
            {"req": 1, "estop": 0, "overload": 0},
            {"req": 0, "estop": 1, "overload": 0},
        ],
        "expected_eliminated": ["cab_led_phase"],
        "expected_surviving": ["floor", "door_open", "estop_latched"],
        "description": (
            "Safety-critical hoist interlock ensuring doors lock before vertical motion and emergency stop / overload "
            "immediately inhibit hoist enable."
        ),
    },
    "pipelined_packet_arbiter": {
        "name": "pipelined_packet_arbiter",
        "title": "2-Port Pipelined Round-Robin Packet Arbiter",
        "source": PIPELINED_PACKET_ARBITER_PROGRAM,
        "recommended_lowering": "mode_a",
        "sample_inputs": [
            {"req_a": 1, "req_b": 1, "downstream_stall": 0},
            {"req_a": 1, "req_b": 1, "downstream_stall": 0},
            {"req_a": 1, "req_b": 0, "downstream_stall": 1},
            {"req_a": 0, "req_b": 1, "downstream_stall": 0},
        ],
        "expected_eliminated": ["stats_counter"],
        "expected_surviving": ["rr_priority", "credit", "pipe_valid", "pipe_port"],
        "description": (
            "Two-port pipelined packet arbiter with round-robin fairness flip-flop, credit accounting, and "
            "downstream backpressure stall."
        ),
    },
    "industrial_batch_accumulator_k16": {
        "name": "industrial_batch_accumulator_k16",
        "title": "Industrial Batch Accumulator (K=16 Counted Loop Hybrid Offload)",
        "source": make_industrial_batch_accumulator_program(16),
        "recommended_lowering": "hybrid_auto",
        "sample_inputs": [
            {"cmd": 2, "step_delta": 2},
            {"cmd": 1, "step_delta": 2},
            {"cmd": 1, "step_delta": 2},
            {"cmd": 3, "step_delta": 3},
        ],
        "expected_eliminated": ["uptime_timer"],
        "expected_surviving": ["stage", "diag_panel", "accum"],
        "description": (
            "Reactive 4-stage industrial batch controller with a 16-iteration counted accumulator loop demonstrating "
            "O(1) Hybrid Mode-A/B co-processor area invariance."
        ),
    },
}
