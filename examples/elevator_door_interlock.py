"""Example 3: 4-Floor Elevator Door Safety Interlock Controller.

Compile from the command line:
    theia-silicon compile-file examples/elevator_door_interlock.py

What THEIA proves on this controller:
  - Eliminates the cosmetic 3-bit `cab_led_phase` counter (`7 -> 4` state bits).
  - Preserves and certifies `floor`, `door_open`, and `estop_latched` so hoist motion is
    strictly inhibited whenever doors are open, emergency-stop is latched, or cab is overloaded.
"""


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
