"""Example 1: Industrial Valve Safety Interlock (Planted Bloat vs. Load-Bearing Memory).

Compile from the command line:
    theia-silicon compile-file examples/valve_safety_interlock.py

Or load directly in THEIA Studio -> Silicon drawer -> "Compile, Strip Bloat & Load Onto Bench".

What THEIA proves on this controller:
  - Strips 100% of dead/redundant state (`cosmetic_led_timer`, `unused_telemetry_counter`,
    `shadow_purge_clone`) and folds away the tautological guard (`14 -> 5` state bits,
    `682 -> 345` coordinates).
  - Refuses to strip `purge_armed` even though it is invisible in Stages 1 and 2, issuing
    a concrete 3-step witness sequence proving that dropping it breaks Stage 3 safety.
"""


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
    # Cosmetic bloat: 4-bit LED timer + 4-bit unused telemetry counter + cloned shadow flag
    next_led = (state.cosmetic_led_timer + 1) & 15
    next_telem = (state.unused_telemetry_counter + 5) & 15
    taut = (state.cosmetic_led_timer == state.cosmetic_led_timer) or (state.unused_telemetry_counter == 7)

    next_stage = state.valve_stage
    next_diag = state.diag_panel
    next_purge = state.purge_armed
    ack = Bool(0)
    fault = Bool(0)

    if state.valve_stage == 0:
        # cmd=1 arms the hidden 3-step purge interlock; cmd=2 skips arming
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
        if inputs.cmd == 1:
            next_diag = not state.diag_panel
            ack = Bool(1)
        elif inputs.cmd == 2:
            next_stage = 2
            ack = Bool(1)
        else:
            fault = Bool(1)
    elif state.valve_stage == 2:
        if inputs.cmd == 2:
            next_stage = 3
            ack = Bool(1)
        elif inputs.cmd == 0:
            next_stage = 1
        else:
            fault = Bool(1)
    elif state.valve_stage == 3:
        # Stage 3 interlock reads both purge_armed and its clone shadow_purge_clone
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
