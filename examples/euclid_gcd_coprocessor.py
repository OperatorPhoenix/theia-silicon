"""Example 2: Euclid GCD Clock-Divider Unit (Hybrid Spatial + Stored-Program Co-Processor).

Compile from the command line:
    theia-silicon compile-file examples/euclid_gcd_coprocessor.py --mode hybrid_auto

What THEIA proves on this unit:
  - Strips the 16-bit cosmetic `heartbeat_timer` (`24 -> 8` surviving state bits).
  - Auto-partitions the iterative `while bounded_fuel(...)` Euclid subtraction loop onto
    an embedded 6-bit self-timed co-processor coupled via a `REQ / BUSY / DONE` interlock
    (`6,676 -> 715` coordinates, `0.0` caller latch drift during `BUSY`).
"""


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
