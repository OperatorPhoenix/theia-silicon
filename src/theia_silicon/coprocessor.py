"""theia_silicon.coprocessor -- Auto-Partitioned Hybrid Mode-A (Spatial) +
Mode-B (Re-Triggerable 6-Bit Stored-Program Co-Processor) Non-Negative Synthesizer.

Implements Stage S2 (verified in `TheiaSymbolicAndHybridLifterLaws`):
  - Analyzes `TheiaProgramIR.loop_kernels` unroll cost (`for _ in range(K)` and
    `while bounded_fuel(cond, max_steps=K)`).
  - Keeps 1-frame reactive state/control in a Mode-A Spatial Chart while offloading high-cost
    iterative arithmetic kernels onto an embedded 6-bit (`0..63`) Mode-B verified Stored-Program
    Non-Negative Co-Processor inside ONE unified `TheiaCircuit`.
  - Couples Mode-A and Mode-B via a pure non-negative (`s in {0, +1}`) `REQ / BUSY / DONE`
    interlock triad (`clk_pre -> [REQ/BUSY/DONE] -> clk_post`) guaranteeing `0.0` Mode-A caller
    latch drift during `BUSY`, `0.0` premature intermediate ALU bleed, and `O(1)` coordinate
    count across `K = 8 -> 32`.

Standalone THEIA Silicon Spoke module depending strictly on `theia.core` + Python stdlib + NumPy
(`-B -O`-safe; fails closed via `theia_check` / `TheiaRefusal`, zero bare `assert`s).
"""
from __future__ import annotations

from fractions import Fraction
import pathlib
from typing import Any, Mapping, Sequence

import numpy as np

from theia_dynamics import core as _theia_core
from theia_dynamics.core.readout import recon_step_exact, recon_step_f32
from theia_dynamics.core.schema import (
    F32,
    TheiaCircuit,
    CircuitTerm,
    THEIA_SCHEMA_VERSION,
    build_csr_from_incoming,
    csr_to_exact_incoming,
    theia_check,
)

DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD: int = 32  # e.g. K >= 6 on 6-bit adders or any fueled GCD loop


def _t(sign: int, mult: int, *factors: int) -> CircuitTerm:
    return CircuitTerm(int(sign), int(mult), tuple(sorted(int(f) for f in factors)))


# 1. Embedded 6-Bit (`0..63`) Re-Triggerable Non-Negative Mode-B Co-Processor
# =============================================================================


def emit_embedded_mode_b_coprocessor_6bit(
    b: Any,
    *,
    program_slots: Sequence[tuple[str, str, str]],
    u_init: int,
    req_pulse: int,
    start_pulse: int,
    post_tick_clr: int,
    arg0_rails: Sequence[tuple[int, int]],
    arg1_rails: Sequence[tuple[int, int]],
    arg2_rails: Sequence[tuple[int, int]],
    const0: tuple[int, int],
) -> dict[str, Any]:
    """Emit a pure non-negative 6-bit (`0..63`) re-triggerable verified QDI Stored-Program Co-Processor.

    Supports 4 `IMEM` slots with ops `{"ADD", "SUB_UNC", "SUB_GT", "BNZ", "HALT"}`,
    destinations `{"R0", "R1"}`, and `srcb` in `{"REGB", "IMM1", "ARG2"}`.
    Boots from `z(0) = 0` via `u_init` and re-triggers cleanly on every `req_pulse -> start_pulse`.
    """
    W = 6
    theia_check(1 <= len(program_slots) <= 4, "HYBRID-MODEB-SLOTS", f"Expected 1..4 slots, got {len(program_slots)}")
    op_map = {"ADD": 0, "SUB_UNC": 1, "SUB_GT": 2, "BNZ": 3, "HALT": 4}
    dst_map = {"R0": 5, "R1": 6}
    srcb_map = {"REGB": 7, "IMM1": 8, "ARG2": 9}
    SLOT_STRIDE = 10

    def _pad6(rails: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        cur = list(rails[:W])
        return cur + [const0] * (W - len(cur))

    a0_in = _pad6(arg0_rails)
    a1_in = _pad6(arg1_rails)
    a2_in = _pad6(arg2_rails)

    # Allocate core QDI & architectural latches
    r0_m = [tuple(b.alloc(2, depth=0, role="coproc_r0")) for _ in range(W)]
    r1_m = [tuple(b.alloc(2, depth=0, role="coproc_r1")) for _ in range(W)]
    zf_m = tuple(b.alloc(2, depth=0, role="coproc_zf"))  # (zf0_nonzero, zf1_zero)
    pc_m = b.alloc(4, depth=0, role="coproc_pc")
    imem = b.alloc(4 * SLOT_STRIDE, depth=0, role="coproc_imem")
    cur_dec = b.alloc(SLOT_STRIDE - 1, depth=0, role="coproc_dec")  # 9 non-HALT control bits
    (halt_done,) = b.alloc(1, depth=0, role="coproc_halt")

    (PHI0, PHI1, PHI2, PHI3, G_EVAL, G_COPY, G_RESET) = b.alloc(7, depth=0, role="coproc_qdi")

    req_clr = [_t(0, 8, req_pulse), _t(0, 8, req_pulse, req_pulse), _t(0, 8, u_init), _t(0, 8, u_init, u_init)]
    halt_sh = [_t(0, 6, halt_done, halt_done)]

    # 1. Immutable `IMEM` ROM latches initialized from `z(0) = 0` via `u_init`!
    active_imem_bits: set[int] = set()
    for s_idx, (op_nm, dst_nm, sb_nm) in enumerate(program_slots):
        theia_check(
            op_nm in op_map and dst_nm in dst_map and sb_nm in srcb_map,
            "HYBRID-MODEB-ISA",
            f"Invalid co-processor slot {(op_nm, dst_nm, sb_nm)}",
        )
        base_s = s_idx * SLOT_STRIDE
        active_imem_bits.add(base_s + op_map[op_nm])
        active_imem_bits.add(base_s + dst_map[dst_nm])
        active_imem_bits.add(base_s + srcb_map[sb_nm])
    # Pad unused trailing slots with HALT so PC never runs into blank decode
    for s_idx in range(len(program_slots), 4):
        base_s = s_idx * SLOT_STRIDE
        active_imem_bits.add(base_s + op_map["HALT"])
        active_imem_bits.add(base_s + dst_map["R0"])
        active_imem_bits.add(base_s + srcb_map["REGB"])

    for bit_i, im_c in enumerate(imem):
        if bit_i in active_imem_bits:
            b.set_row(im_c, [_t(1, 8, im_c, im_c), _t(1, 8, u_init)], depth=0)
        else:
            b.set_row(im_c, [], depth=0)

    # 2. Directional `req_pulse` load relays for R0 and R1 + slave snapshot allocate
    r0_s = [tuple(b.alloc(2, depth=0, role="coproc_sr0")) for _ in range(W)]
    r1_s = [tuple(b.alloc(2, depth=0, role="coproc_sr1")) for _ in range(W)]
    zf_s = tuple(b.alloc(2, depth=0, role="coproc_szf"))
    npc_s = b.alloc(4, depth=0, role="coproc_npc")

    for i in range(W):
        for (m0, m1), (s0, s1), (in0, in1) in ((r0_m[i], r0_s[i], a0_in[i]), (r1_m[i], r1_s[i], a1_in[i])):
            ld0, ld1 = b.alloc(2, depth=0, role="coproc_load")
            b.set_row(ld0, [_t(1, 8, req_pulse, in0), _t(0, 8, in1)], depth=0)
            b.set_row(ld1, [_t(1, 8, req_pulse, in1), _t(0, 8, in0)], depth=0)
            b.set_row(
                m0,
                [
                    _t(1, 8, m0, m0),
                    _t(0, 8, m1),
                    _t(0, 8, PHI1),
                    _t(1, 8, G_COPY, s0),
                    _t(1, 8, ld0),
                    _t(0, 8, ld1),
                    _t(0, 8, ld1, ld1),
                    _t(0, 8, u_init),
                ],
                depth=0,
            )
            b.set_row(
                m1,
                [
                    _t(1, 8, m1, m1),
                    _t(0, 8, m0),
                    _t(0, 8, PHI1),
                    _t(1, 8, G_COPY, s1),
                    _t(1, 8, ld1),
                    _t(0, 8, ld0),
                    _t(0, 8, ld0, ld0),
                    _t(0, 8, u_init),
                ],
                depth=0,
            )

    # ZF master: load ZF0 = NonZero on req_pulse
    b.set_row(
        zf_m[0],
        [_t(1, 8, zf_m[0], zf_m[0]), _t(0, 8, zf_m[1]), _t(0, 8, PHI1), _t(1, 8, G_COPY, zf_s[0]), _t(1, 8, req_pulse, req_pulse), _t(0, 8, u_init)],
        depth=0,
    )
    b.set_row(
        zf_m[1],
        [_t(1, 8, zf_m[1], zf_m[1]), _t(0, 8, zf_m[0]), _t(0, 8, PHI1), _t(1, 8, G_COPY, zf_s[1]), *req_clr],
        depth=0,
    )

    # PC master: load PC_0 on req_pulse
    for s_idx in range(4):
        pc_c = pc_m[s_idx]
        others = [_t(0, 8, pc_m[k]) for k in range(4) if k != s_idx]
        if s_idx == 0:
            b.set_row(
                pc_c,
                [_t(1, 8, pc_c, pc_c), _t(0, 8, PHI1), _t(1, 8, G_COPY, npc_s[0]), _t(1, 8, req_pulse, req_pulse), _t(0, 8, u_init), *others],
                depth=0,
            )
        else:
            b.set_row(
                pc_c,
                [_t(1, 8, pc_c, pc_c), _t(0, 8, PHI1), _t(1, 8, G_COPY, npc_s[s_idx]), *others, *req_clr],
                depth=0,
            )

    # 3. Instruction Decode & HALT_DONE
    clr_eval = [_t(0, 8, PHI1), _t(0, 8, PHI3), *halt_sh, *req_clr]
    dec_offsets = (0, 1, 2, 3, 5, 6, 7, 8, 9)  # ADD, SUB_UNC, SUB_GT, BNZ, R0, R1, REGB, IMM1, ARG2
    for c_i, off in enumerate(dec_offsets):
        nd = cur_dec[c_i]
        b.set_row(
            nd,
            [_t(1, 8, nd, nd), *clr_eval, *[_t(1, 8, G_EVAL, pc_m[s], imem[s * SLOT_STRIDE + off]) for s in range(4)]],
            depth=0,
        )
    b.set_row(
        halt_done,
        [
            _t(1, 8, halt_done, halt_done),
            *[_t(1, 8, G_EVAL, pc_m[s], imem[s * SLOT_STRIDE + 4]) for s in range(4)],
            _t(0, 8, post_tick_clr),
            _t(0, 8, post_tick_clr, post_tick_clr),
            *req_clr,
        ],
        depth=0,
    )

    CUR_ADD, CUR_SUB_UNC, CUR_SUB_GT, CUR_BNZ = cur_dec[0], cur_dec[1], cur_dec[2], cur_dec[3]
    CUR_R0, CUR_R1, CUR_REGB, CUR_IMM1, CUR_ARG2 = cur_dec[4], cur_dec[5], cur_dec[6], cur_dec[7], cur_dec[8]

    # 4. 6-Bit ALU Operand Routing + Wire-Swap `~B` + `Cin`
    alu_a: list[tuple[int, int]] = []
    alu_rb: list[tuple[int, int]] = []
    alu_b: list[tuple[int, int]] = []
    for i in range(W):
        a0, a1 = b.alloc(2, depth=0, role="coproc_alu_a")
        b.set_row(a0, [_t(1, 8, a0, a0), _t(0, 8, a1), _t(1, 8, CUR_R0, r0_m[i][0]), _t(1, 8, CUR_R1, r1_m[i][0]), *clr_eval], depth=0)
        b.set_row(a1, [_t(1, 8, a1, a1), _t(0, 8, a0), _t(1, 8, CUR_R0, r0_m[i][1]), _t(1, 8, CUR_R1, r1_m[i][1]), *clr_eval], depth=0)
        alu_a.append((a0, a1))

        rb0, rb1 = b.alloc(2, depth=0, role="coproc_alu_rb")
        rb0_t = [
            _t(1, 8, rb0, rb0),
            _t(0, 8, rb1),
            _t(1, 8, CUR_REGB, CUR_R0, r1_m[i][0]),
            _t(1, 8, CUR_REGB, CUR_R1, r0_m[i][0]),
            _t(1, 8, CUR_ARG2, a2_in[i][0]),
            *clr_eval,
        ]
        rb1_t = [
            _t(1, 8, rb1, rb1),
            _t(0, 8, rb0),
            _t(1, 8, CUR_REGB, CUR_R0, r1_m[i][1]),
            _t(1, 8, CUR_REGB, CUR_R1, r0_m[i][1]),
            _t(1, 8, CUR_ARG2, a2_in[i][1]),
            *clr_eval,
        ]
        if i == 0:
            rb1_t.append(_t(1, 8, CUR_IMM1, CUR_IMM1))
        else:
            rb0_t.append(_t(1, 8, CUR_IMM1, CUR_IMM1))
        b.set_row(rb0, rb0_t, depth=0)
        b.set_row(rb1, rb1_t, depth=0)
        alu_rb.append((rb0, rb1))

        b0, b1 = b.alloc(2, depth=0, role="coproc_alu_b")
        b.set_row(b0, [_t(1, 8, b0, b0), _t(0, 8, b1), _t(1, 8, CUR_ADD, rb0), _t(1, 8, CUR_SUB_UNC, rb1), _t(1, 8, CUR_SUB_GT, rb1), *clr_eval], depth=0)
        b.set_row(b1, [_t(1, 8, b1, b1), _t(0, 8, b0), _t(1, 8, CUR_ADD, rb1), _t(1, 8, CUR_SUB_UNC, rb0), _t(1, 8, CUR_SUB_GT, rb0), *clr_eval], depth=0)
        alu_b.append((b0, b1))

    cin0, cin1 = b.alloc(2, depth=0, role="coproc_cin")
    b.set_row(cin0, [_t(1, 8, cin0, cin0), _t(0, 8, cin1), _t(1, 8, CUR_ADD, CUR_ADD), *clr_eval], depth=0)
    b.set_row(cin1, [_t(1, 8, cin1, cin1), _t(0, 8, cin0), _t(1, 8, CUR_SUB_UNC, CUR_SUB_UNC), _t(1, 8, CUR_SUB_GT, CUR_SUB_GT), *clr_eval], depth=0)

    # 5. Shared 6-Bit Ripple-Carry Dual-Rail Adder
    alu_d: list[tuple[int, int]] = []
    alu_c: list[tuple[int, int]] = []
    for i in range(W):
        d0, d1, c0, c1 = b.alloc(4, depth=0, role="coproc_adder")
        d0_t = [_t(1, 8, d0, d0), _t(0, 8, d1), *clr_eval]
        d1_t = [_t(1, 8, d1, d1), _t(0, 8, d0), *clr_eval]
        c0_t = [_t(1, 8, c0, c0), _t(0, 8, c1), *clr_eval]
        c1_t = [_t(1, 8, c1, c1), _t(0, 8, c0), *clr_eval]
        a0, a1 = alu_a[i]
        b0, b1 = alu_b[i]
        ci0, ci1 = (cin0, cin1) if i == 0 else alu_c[i - 1]
        for ab in (0, 1):
            for bb in (0, 1):
                for cb in (0, 1):
                    sb = ab ^ bb ^ cb
                    cob = 1 if (ab + bb + cb) >= 2 else 0
                    tm = _t(1, 8, a1 if ab else a0, b1 if bb else b0, ci1 if cb else ci0)
                    (d1_t if sb else d0_t).append(tm)
                    (c1_t if cob else c0_t).append(tm)
        b.set_row(d0, d0_t, depth=0)
        b.set_row(d1, d1_t, depth=0)
        b.set_row(c0, c0_t, depth=0)
        b.set_row(c1, c1_t, depth=0)
        alu_d.append((d0, d1))
        alu_c.append((c0, c1))

    # 6. 6-Bit ALU Completion (`Order <= 3`) & Zero Flag + Write Commit
    d_done = b.alloc(W, depth=0, role="coproc_ddone")
    for i in range(W):
        b.set_row(d_done[i], [_t(1, 4, alu_d[i][0], alu_d[i][0]), _t(1, 4, alu_d[i][1], alu_d[i][1])], depth=0)
    (dd_lo, dd_hi, cout_done, ALL_ALU_DONE) = b.alloc(4, depth=0, role="coproc_aludone")
    b.set_row(dd_lo, [_t(1, 8, d_done[0], d_done[1], d_done[2])], depth=0)
    b.set_row(dd_hi, [_t(1, 8, d_done[3], d_done[4], d_done[5])], depth=0)
    cout0, cout1 = alu_c[W - 1]
    b.set_row(cout_done, [_t(1, 4, cout0, cout0), _t(1, 4, cout1, cout1)], depth=0)
    b.set_row(ALL_ALU_DONE, [_t(1, 8, dd_lo, dd_hi, cout_done)], depth=0)

    (z_lo, z_hi, ALU_Z0, ALU_Z1, ALU_Z_VALID) = b.alloc(5, depth=0, role="coproc_aluz")
    b.set_row(z_lo, [_t(1, 8, alu_d[0][0], alu_d[1][0], alu_d[2][0])], depth=0)
    b.set_row(z_hi, [_t(1, 8, alu_d[3][0], alu_d[4][0], alu_d[5][0])], depth=0)
    b.set_row(ALU_Z1, [_t(1, 8, ALU_Z1, ALU_Z1), _t(0, 8, ALU_Z0), _t(1, 8, z_lo, z_hi, cout_done), *clr_eval], depth=0)
    b.set_row(
        ALU_Z0,
        [_t(1, 8, ALU_Z0, ALU_Z0), _t(0, 8, ALU_Z1), *[_t(1, 8, ALL_ALU_DONE, alu_d[i][1]) for i in range(W)], *clr_eval],
        depth=0,
    )
    b.set_row(ALU_Z_VALID, [_t(1, 4, ALU_Z0, ALU_Z0), _t(1, 4, ALU_Z1, ALU_Z1)], depth=0)

    W_KEEP, W_ALU = b.alloc(2, depth=0, role="coproc_wctrl")
    b.set_row(
        W_ALU,
        [
            _t(1, 8, W_ALU, W_ALU),
            _t(0, 8, W_KEEP),
            _t(1, 8, CUR_ADD, ALL_ALU_DONE, ALU_Z_VALID),
            _t(1, 8, CUR_SUB_UNC, ALL_ALU_DONE, ALU_Z_VALID),
            _t(1, 8, CUR_SUB_GT, cout1, ALU_Z0),
            *clr_eval,
        ],
        depth=0,
    )
    b.set_row(
        W_KEEP,
        [
            _t(1, 8, W_KEEP, W_KEEP),
            _t(0, 8, W_ALU),
            _t(1, 8, CUR_BNZ, CUR_BNZ),
            _t(1, 8, CUR_SUB_GT, cout0, ALU_Z_VALID),
            _t(1, 8, CUR_SUB_GT, cout1, ALU_Z1),
            *clr_eval,
        ],
        depth=0,
    )

    # 7. Slave Snapshot Latches
    clr_slave = [_t(0, 8, PHI3), *halt_sh, *req_clr]
    for i in range(W):
        sr0_0, sr0_1 = r0_s[i]
        sr1_0, sr1_1 = r1_s[i]
        d0, d1 = alu_d[i]
        b.set_row(
            sr0_0,
            [_t(1, 8, sr0_0, sr0_0), _t(0, 8, sr0_1), _t(1, 8, CUR_R1, r0_m[i][0]), _t(1, 8, CUR_BNZ, r0_m[i][0]), _t(1, 8, CUR_R0, W_KEEP, r0_m[i][0]), _t(1, 8, CUR_R0, W_ALU, d0), *clr_slave],
            depth=0,
        )
        b.set_row(
            sr0_1,
            [_t(1, 8, sr0_1, sr0_1), _t(0, 8, sr0_0), _t(1, 8, CUR_R1, r0_m[i][1]), _t(1, 8, CUR_BNZ, r0_m[i][1]), _t(1, 8, CUR_R0, W_KEEP, r0_m[i][1]), _t(1, 8, CUR_R0, W_ALU, d1), *clr_slave],
            depth=0,
        )
        b.set_row(
            sr1_0,
            [_t(1, 8, sr1_0, sr1_0), _t(0, 8, sr1_1), _t(1, 8, CUR_R0, r1_m[i][0]), _t(1, 8, CUR_BNZ, r1_m[i][0]), _t(1, 8, CUR_R1, W_KEEP, r1_m[i][0]), _t(1, 8, CUR_R1, W_ALU, d0), *clr_slave],
            depth=0,
        )
        b.set_row(
            sr1_1,
            [_t(1, 8, sr1_1, sr1_1), _t(0, 8, sr1_0), _t(1, 8, CUR_R0, r1_m[i][1]), _t(1, 8, CUR_BNZ, r1_m[i][1]), _t(1, 8, CUR_R1, W_KEEP, r1_m[i][1]), _t(1, 8, CUR_R1, W_ALU, d1), *clr_slave],
            depth=0,
        )

    b.set_row(
        zf_s[0],
        [_t(1, 8, zf_s[0], zf_s[0]), _t(0, 8, zf_s[1]), _t(1, 8, CUR_ADD, ALU_Z0), _t(1, 8, CUR_SUB_UNC, ALU_Z0), _t(1, 8, CUR_SUB_GT, ALU_Z0), _t(1, 8, CUR_BNZ, zf_m[0]), *clr_slave],
        depth=0,
    )
    b.set_row(
        zf_s[1],
        [_t(1, 8, zf_s[1], zf_s[1]), _t(0, 8, zf_s[0]), _t(1, 8, CUR_ADD, ALU_Z1), _t(1, 8, CUR_SUB_UNC, ALU_Z1), _t(1, 8, CUR_SUB_GT, ALU_Z1), _t(1, 8, CUR_BNZ, zf_m[1]), *clr_slave],
        depth=0,
    )

    npc_terms: list[list[CircuitTerm]] = []
    for s_idx in range(4):
        others_n = [_t(0, 8, npc_s[k]) for k in range(4) if k != s_idx]
        npc_terms.append([_t(1, 8, npc_s[s_idx], npc_s[s_idx]), *others_n, *clr_slave])
    for s_idx in range(4):
        nxt_idx = (s_idx + 1) % 4
        for op_c in (CUR_ADD, CUR_SUB_UNC, CUR_SUB_GT):
            npc_terms[nxt_idx].append(_t(1, 8, G_EVAL, pc_m[s_idx], op_c))
        npc_terms[0].append(_t(1, 8, CUR_BNZ, pc_m[s_idx], zf_m[0]))
        npc_terms[nxt_idx].append(_t(1, 8, CUR_BNZ, pc_m[s_idx], zf_m[1]))
    for s_idx in range(4):
        b.set_row(npc_s[s_idx], npc_terms[s_idx], depth=0)

    # 8. Master & Slave Data-Valid Completion Trees (`Order <= 3`)
    def _emit_13_valid_tree(pairs_13: Sequence[tuple[int, int]], tag: str) -> int:
        bv = b.alloc(len(pairs_13), depth=0, role=f"coproc_bv_{tag}")
        for idx_p, (p0, p1) in enumerate(pairs_13):
            b.set_row(bv[idx_p], [_t(1, 4, p0, p0), _t(1, 4, p1, p1)], depth=0)
        # 13 = 3 + 3 + 3 + 2 + 2 -> 5 hubs -> 2 mid hubs -> 1 root
        h0, h1, h2, h3, h4, m0_h, m1_h, root_h = b.alloc(8, depth=0, role=f"coproc_vtree_{tag}")
        b.set_row(h0, [_t(1, 8, bv[0], bv[1], bv[2])], depth=0)
        b.set_row(h1, [_t(1, 8, bv[3], bv[4], bv[5])], depth=0)
        b.set_row(h2, [_t(1, 8, bv[6], bv[7], bv[8])], depth=0)
        b.set_row(h3, [_t(1, 8, bv[9], bv[10])], depth=0)
        b.set_row(h4, [_t(1, 8, bv[11], bv[12])], depth=0)
        b.set_row(m0_h, [_t(1, 8, h0, h1, h2)], depth=0)
        b.set_row(m1_h, [_t(1, 8, h3, h4)], depth=0)
        b.set_row(root_h, [_t(1, 8, m0_h, m1_h)], depth=0)
        return root_h

    VS_DATA_ALL = _emit_13_valid_tree([*r0_s, *r1_s, zf_s], "slave")
    VM_DATA_ALL = _emit_13_valid_tree([*r0_m, *r1_m, zf_m], "master")
    (vs_pc_valid, vm_pc_valid) = b.alloc(2, depth=0, role="coproc_pcv")
    b.set_row(vs_pc_valid, [_t(1, 4, npc_s[s], npc_s[s]) for s in range(4)], depth=0)
    b.set_row(vm_pc_valid, [_t(1, 4, pc_m[s], pc_m[s]) for s in range(4)], depth=0)

    # 9. Schmitt Return-to-Zero Spacer Detectors (6 master groups + 3 slave groups)
    r0_flat = [c for p in r0_m for c in p]
    r1_flat = [c for p in r1_m for c in p]
    alu_ab_flat = [c for p in (*alu_a, *alu_rb) for c in p]
    alu_b_cin_flat = [c for p in alu_b for c in p] + [cin0, cin1, *cur_dec]
    alu_dc_flat = [c for p in (*alu_d, *alu_c) for c in p] + [ALU_Z0, ALU_Z1, W_KEEP, W_ALU]
    erase_m_groups = [
        r0_flat,
        r1_flat,
        [zf_m[0], zf_m[1], *pc_m, PHI0, G_EVAL],
        alu_ab_flat,
        alu_b_cin_flat,
        alu_dc_flat,
    ]
    zm_nodes = b.alloc(6, depth=0, role="coproc_zm")
    for gi, grp in enumerate(erase_m_groups):
        nd = zm_nodes[gi]
        b.set_row(
            nd,
            [_t(1, 8, nd, nd), _t(1, 1, PHI1, PHI1), _t(0, 6, PHI2, PHI2), *halt_sh, *req_clr, *[_t(0, 8, mon) for mon in grp]],
            depth=0,
        )
    zm_lo, zm_hi = b.alloc(2, depth=0, role="coproc_zm_hub")
    b.set_row(zm_lo, [_t(1, 8, zm_nodes[0], zm_nodes[1], zm_nodes[2])], depth=0)
    b.set_row(zm_hi, [_t(1, 8, zm_nodes[3], zm_nodes[4], zm_nodes[5])], depth=0)

    reset_s_groups = [
        [c for p in r0_s for c in p],
        [c for p in r1_s for c in p],
        [zf_s[0], zf_s[1], *npc_s, PHI2, G_COPY],
    ]
    zs_nodes = b.alloc(3, depth=0, role="coproc_zs")
    for gi, grp in enumerate(reset_s_groups):
        nd = zs_nodes[gi]
        b.set_row(
            nd,
            [_t(1, 8, nd, nd), _t(1, 1, G_RESET, G_RESET), _t(0, 6, PHI0, PHI0), *halt_sh, *req_clr, *[_t(0, 8, mon) for mon in grp]],
            depth=0,
        )

    # 10. 4-Phase QDI Handshake Controller (re-ignited by `start_pulse` after `req_pulse`)
    b.set_row(G_EVAL, [_t(1, 8, G_EVAL, G_EVAL), _t(1, 1, PHI0, PHI0), _t(0, 6, PHI1, PHI1), _t(0, 8, PHI3), _t(0, 8, G_RESET), *halt_sh, *req_clr], depth=0)
    b.set_row(G_COPY, [_t(1, 8, G_COPY, G_COPY), _t(1, 1, PHI2, PHI2), _t(0, 8, PHI1), _t(0, 8, PHI1, PHI1), _t(0, 6, PHI3, PHI3), *halt_sh, *req_clr], depth=0)
    b.set_row(G_RESET, [_t(1, 8, G_RESET, G_RESET), _t(1, 1, PHI3, PHI3), _t(0, 8, PHI2), _t(0, 8, PHI2, PHI2), _t(0, 8, G_COPY), _t(0, 8, G_COPY, G_COPY), _t(0, 6, PHI0, PHI0), *halt_sh, *req_clr], depth=0)
    b.set_row(
        PHI0,
        [_t(1, 8, PHI0, PHI0), _t(1, 8, start_pulse, start_pulse), _t(1, 8, zs_nodes[0], zs_nodes[1], zs_nodes[2]), _t(0, 6, PHI1, PHI1), *halt_sh, *req_clr],
        depth=0,
    )
    b.set_row(PHI1, [_t(1, 8, PHI1, PHI1), _t(1, 8, G_EVAL, VS_DATA_ALL, vs_pc_valid), _t(0, 6, PHI2, PHI2), *halt_sh, *req_clr], depth=0)
    b.set_row(PHI2, [_t(1, 8, PHI2, PHI2), _t(1, 8, PHI1, zm_lo, zm_hi), _t(0, 6, PHI3, PHI3), *halt_sh, *req_clr], depth=0)
    b.set_row(PHI3, [_t(1, 8, PHI3, PHI3), _t(1, 8, G_COPY, VM_DATA_ALL, vm_pc_valid), _t(0, 6, PHI0, PHI0), *halt_sh, *req_clr], depth=0)

    return {
        "width": W,
        "r0_rails": tuple(r0_m),
        "r1_rails": tuple(r1_m),
        "imem_coords": tuple(imem),
        "halt_done": halt_done,
        "phi_coords": (PHI0, PHI1, PHI2, PHI3),
    }


# =============================================================================
# 2. Hybrid Mode-A + Mode-B Non-Negative Lowerer (`REQ / BUSY / DONE`)
# =============================================================================


def lower_ir_to_hybrid_mode_a_b_csr(
    ir: Any,
    *,
    active_state_vars: set[str] | None = None,
    clone_aliases: Mapping[str, str] | None = None,
    constant_overrides: Mapping[str, Any] | None = None,
    offload_cost_threshold: int = DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD,
    corrupt_missing_busy_interlock: bool = False,
    csr_name: str | None = None,
) -> tuple[TheiaCircuit, dict[str, Any]]:
    """Lower `TheiaProgramIR` into ONE unified Hybrid Mode-A + Mode-B Non-Negative `TheiaCircuit`."""
    from .compiler import (
        MAX_DEG_IN,
        MAX_TUPLE_MULT,
        REFUSAL_INVALID_SCHEMA,
        VarType,
        _NonNegativeBuilder,
        legalize_nonnegative_rows,
    )

    eligible = [k for k in getattr(ir, "loop_kernels", ()) if int(k.unroll_cost) >= int(offload_cost_threshold)]
    theia_check(len(eligible) >= 1, "HYBRID-NO-KERNEL", "No eligible iterative loop kernel meets offload_cost_threshold")
    kernel = max(eligible, key=lambda k: k.unroll_cost)

    b = _NonNegativeBuilder()
    (u_power, u_init, u_auto_clock, u_frame_strobe) = b.alloc(4, depth=0, role="sens_ctrl")
    sens_idx: list[int] = [u_power, u_init, u_auto_clock, u_frame_strobe]

    (c_hi, c_lo) = b.alloc(2, depth=1, role="const")
    b.set_row(c_hi, [_t(1, 8, u_power, u_power)], depth=1)
    b.set_row(c_lo, [], depth=0)
    const0 = (c_hi, c_lo)
    const1 = (c_lo, c_hi)

    input_sens_pins: dict[str, tuple[int, ...]] = {}
    input_rails: dict[str, list[tuple[int, int]]] = {}
    for d in ir.input_decls:
        nb = d.vtype.total_bits()
        pins = b.alloc(nb, depth=0, role=f"sens_in:{d.name}")
        sens_idx.extend(pins)
        input_sens_pins[d.name] = tuple(pins)
        rails: list[tuple[int, int]] = []
        for p_c in pins:
            in1_raw, in0_raw, in0_clean, in1_clean, in0_sharp, in1_sharp = b.alloc(6, role=f"enc_in:{d.name}")
            b.set_row(in1_raw, [_t(1, 8, p_c, u_power)], depth=1)
            b.set_row(in0_raw, [_t(1, 8, u_power, u_power), _t(0, 8, p_c), _t(0, 8, p_c, p_c), _t(0, 8, p_c, p_c, p_c)], depth=1)
            b.set_row(in1_clean, [_t(1, 8, in1_raw, in1_raw)], depth=2)
            b.set_row(in0_clean, [_t(1, 8, in0_raw, in0_raw, in0_raw), _t(0, 8, p_c), _t(0, 8, p_c, p_c), _t(0, 8, in1_raw), _t(0, 8, in1_raw, in1_raw)], depth=2)
            b.set_row(in0_sharp, [_t(1, 8, in0_clean, in0_clean, in0_clean)], depth=3)
            b.set_row(in1_sharp, [_t(1, 8, in1_clean, in1_clean)], depth=3)
            rails.append((in0_sharp, in1_sharp))
        input_rails[d.name] = rails

    aliases = dict(clone_aliases or {})
    const_ov = dict(constant_overrides or {})
    keep_set = {d.name for d in ir.state_decls} if active_state_vars is None else set(active_state_vars)
    state_rails: dict[str, list[tuple[int, int]]] = {}
    state_latch_coords: dict[str, list[tuple[int, int]]] = {}

    for d in ir.state_decls:
        if d.name in const_ov:
            state_rails[d.name] = [const1 if bt else const0 for bt in d.vtype.to_bits(const_ov[d.name])]
            continue
        if d.name in aliases:
            continue
        if d.name not in keep_set:
            state_rails[d.name] = [const1 if bt else const0 for bt in d.vtype.to_bits(d.init_value)]
            continue
        pairs = [tuple(b.alloc(2, depth=0, role=f"latch:{d.name}")) for _ in range(d.vtype.total_bits())]
        state_rails[d.name] = [(p[0], p[1]) for p in pairs]
        state_latch_coords[d.name] = [(p[0], p[1]) for p in pairs]

    for alias_nm, target_nm in aliases.items():
        if target_nm in state_rails:
            state_rails[alias_nm] = list(state_rails[target_nm])

    # Pre-allocate interlock & co-processor output placeholder dual-rail nodes so SSA DAG wires in one pass
    (req_pulse, req_d1, req_d2, req_d3, req_seen, busy_latch, start_p, start_d1, started_l) = b.alloc(9, depth=0, role="hybrid_interlock")
    (pt1, pt2, pt3, post_tick_clr) = b.alloc(4, depth=0, role="hybrid_post_tick_clr")
    coproc_muxed_rails: list[tuple[int, int]] = [tuple(b.alloc(2, depth=4, role="coproc_res_mux")) for _ in range(kernel.width)]

    env_bits: dict[str, list[tuple[int, int]]] = {}
    env_types: dict[str, VarType] = {}
    for d in ir.state_decls:
        env_bits[f"state.{d.name}"] = list(state_rails[d.name])
        env_types[f"state.{d.name}"] = d.vtype
    for d in ir.input_decls:
        env_bits[f"input.{d.name}"] = list(input_rails[d.name])
        env_types[f"input.{d.name}"] = d.vtype

    def _resize_bits(bits: Sequence[tuple[int, int]], src_t: VarType, dst_t: VarType) -> list[tuple[int, int]]:
        w_dst = dst_t.total_bits()
        cur = list(bits)
        if len(cur) >= w_dst:
            return cur[:w_dst]
        pad = cur[-1] if src_t.kind == "int" else const0
        return cur + [pad] * (w_dst - len(cur))

    # Backward live-SSA cone pruning (treating kernel args + trigger as roots, and skipping `unrolled_stmt_dsts`!)
    stmt_by_dst = {st.dst: st for st in ir.stmts}
    nxt_map = dict(ir.next_state_map)
    out_map = dict(ir.output_map)
    roots = (
        [nxt_map[d.name] for d in ir.state_decls if d.name in state_latch_coords]
        + [out_map[d.name] for d in ir.output_decls]
        + [kernel.trigger_ssa, kernel.arg0_ssa, kernel.arg1_ssa, kernel.arg2_ssa]
    )
    skip_dsts = set(kernel.unrolled_stmt_dsts)
    res_override_dsts = {kernel.result_ssa}
    if kernel.result_aux_ssa is not None:
        res_override_dsts.add(kernel.result_aux_ssa)

    live_dsts: set[str] = set()
    stk = list(roots)
    while stk:
        cur_nm = stk.pop()
        if not isinstance(cur_nm, str) or cur_nm in live_dsts or cur_nm not in stmt_by_dst:
            continue
        live_dsts.add(cur_nm)
        if cur_nm in res_override_dsts or cur_nm in skip_dsts:
            continue
        for ax in stmt_by_dst[cur_nm].args:
            if isinstance(ax, str):
                stk.append(ax)

    # Lower non-unrolled Mode-A SSA statements
    res_vtype = stmt_by_dst[kernel.result_ssa].vtype if kernel.result_ssa in stmt_by_dst else env_types[kernel.arg0_ssa]
    for st in ir.stmts:
        if st.dst in res_override_dsts:
            env_bits[st.dst] = [(p[0], p[1]) for p in coproc_muxed_rails[: st.vtype.total_bits()]]
            env_types[st.dst] = st.vtype
            continue
        if st.dst in skip_dsts or st.dst not in live_dsts:
            continue
        op = st.op
        args = st.args
        vt = st.vtype
        if op == "const":
            res_bits = [const1 if bt else const0 for bt in vt.to_bits(args[0])]
        elif op == "cast":
            res_bits = _resize_bits(env_bits[args[0]], env_types[args[0]], vt)
        elif op == "not":
            res_bits = [b.emit_not(env_bits[args[0]][0])]
        elif op == "bit_not":
            res_bits = [b.emit_not(r) for r in env_bits[args[0]]]
        elif op == "and":
            res_bits = [b.emit_and(env_bits[args[0]][0], env_bits[args[1]][0])]
        elif op == "or":
            res_bits = [b.emit_or(env_bits[args[0]][0], env_bits[args[1]][0])]
        elif op == "bit_and":
            res_bits = [b.emit_and(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "bit_or":
            res_bits = [b.emit_or(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "bit_xor":
            res_bits = [b.emit_xor(x, y) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
        elif op == "rshift_const":
            sh = int(args[1])
            src_b = env_bits[args[0]]
            pad = src_b[-1] if vt.kind == "int" else const0
            res_bits = list(src_b[sh:]) + [pad] * min(sh, len(src_b))
        elif op == "lshift_const":
            sh = int(args[1])
            src_b = env_bits[args[0]]
            res_bits = [const0] * min(sh, len(src_b)) + list(src_b[: max(0, len(src_b) - sh)])
        elif op == "add":
            res_bits, _ = b.emit_dual_rail_adder_subtractor(env_bits[args[0]], env_bits[args[1]], const0, const1, subtract=False)
        elif op == "sub":
            res_bits, _ = b.emit_dual_rail_adder_subtractor(env_bits[args[0]], env_bits[args[1]], const0, const1, subtract=True)
        elif op in ("eq", "ne"):
            eq_bits = [b.emit_not(b.emit_xor(x, y)) for x, y in zip(env_bits[args[0]], env_bits[args[1]])]
            eq_r = b.emit_and_tree(eq_bits, const1)
            res_bits = [eq_r if op == "eq" else b.emit_not(eq_r)]
        elif op in ("lt", "le", "gt", "ge"):
            lhs_nm, rhs_nm = (args[0], args[1]) if op in ("lt", "ge") else (args[1], args[0])
            a_b = env_bits[lhs_nm]
            b_b = env_bits[rhs_nm]
            op_t = env_types[lhs_nm]
            _, cout = b.emit_dual_rail_adder_subtractor(a_b, b_b, const0, const1, subtract=True)
            ult = b.emit_not(cout)
            if op_t.kind == "int":
                a_s, b_s = a_b[-1], b_b[-1]
                lt_r = b.emit_or(b.emit_and(a_s, b.emit_not(b_s)), b.emit_and(b.emit_not(b.emit_xor(a_s, b_s)), ult))
            else:
                lt_r = ult
            res_bits = [lt_r if op in ("lt", "gt") else b.emit_not(lt_r)]
        elif op == "select":
            cond_r = env_bits[args[0]][0]
            res_bits = [b.emit_mux(cond_r, tr, fr) for tr, fr in zip(env_bits[args[1]], env_bits[args[2]])]
        else:
            theia_check(False, REFUSAL_INVALID_SCHEMA, f"Unsupported SSA op '{op}' in hybrid Mode-A lowering")
            res_bits = []
        env_bits[st.dst] = res_bits
        env_types[st.dst] = vt

    # Emit the embedded 6-bit Mode-B Stored-Program Co-Processor!
    trig0, trig1 = env_bits[kernel.trigger_ssa][0]
    arg0_r = env_bits[kernel.arg0_ssa]
    arg1_r = env_bits[kernel.arg1_ssa]
    arg2_r = env_bits[kernel.arg2_ssa]

    coproc_info = emit_embedded_mode_b_coprocessor_6bit(
        b,
        program_slots=kernel.program_slots,
        u_init=u_init,
        req_pulse=req_pulse,
        start_pulse=start_p,
        post_tick_clr=post_tick_clr,
        arg0_rails=arg0_r,
        arg1_rails=arg1_r,
        arg2_rails=arg2_r,
        const0=const0,
    )
    halt_done = int(coproc_info["halt_done"])
    r0_coproc = coproc_info["r0_rails"]

    # Wire Result Commit Relays into `coproc_muxed_rails`
    for i in range(kernel.width):
        cm0_raw, cm1_raw, cm0, cm1 = b.alloc(4, role="coproc_commit_relay")
        b.set_row(cm0_raw, [_t(1, 8, halt_done, r0_coproc[i][0]), _t(0, 8, busy_latch)])
        b.set_row(cm1_raw, [_t(1, 8, halt_done, r0_coproc[i][1]), _t(0, 8, busy_latch)])
        b.set_row(cm0, [_t(1, 8, cm0_raw, cm0_raw)])
        b.set_row(cm1, [_t(1, 8, cm1_raw, cm1_raw)])
        # Mux `(cm0, cm1)` when `trig1` active vs bypass `arg0_r[i]` when `trig0` active
        mx0, mx1 = coproc_muxed_rails[i]
        bp0, bp1 = arg0_r[i] if i < len(arg0_r) else const0
        b.set_row(mx0, [_t(1, 8, trig0, bp0), _t(1, 8, trig1, cm0)])
        b.set_row(mx1, [_t(1, 8, trig0, bp1), _t(1, 8, trig1, cm1)])

    # Compute pre-loop and post-loop combinational depths for Two-Segment Interlocked Clock
    pre_depth = 4
    for pairs_pre in (env_bits[kernel.trigger_ssa], arg0_r, arg1_r, arg2_r):
        for r0_c, r1_c in pairs_pre:
            pre_depth = max(pre_depth, b.depths[r0_c], b.depths[r1_c])

    active_state_order = [d for d in ir.state_decls if d.name in state_latch_coords]
    nxt_state_bits = {d.name: list(env_bits[nxt_map[d.name]]) for d in active_state_order}
    out_bits_map = {d.name: list(env_bits[out_map[d.name]]) for d in ir.output_decls}

    post_depth = 6
    for pairs_post in list(nxt_state_bits.values()) + list(out_bits_map.values()):
        for r0_c, r1_c in pairs_post:
            post_depth = max(post_depth, b.depths[r0_c], b.depths[r1_c])

    L_pre = max(8, pre_depth + 4)
    L_post = max(8, min(16, post_depth + 4))
    clk_pre = b.alloc(L_pre, role="clk_pre")
    clk_post = b.alloc(L_post, role="clk_post")
    clk_keep = b.alloc(4, role="clk_keep")
    (clk_ref, clk_pulse, frame_tick) = b.alloc(3, role="clk_ctrl")

    clk_rst = [
        _t(0, 8, clk_ref),
        _t(0, 8, clk_ref, clk_ref),
        _t(0, 8, clk_ref, clk_ref, clk_ref),
        _t(0, 8, u_init),
        _t(0, 8, u_init, u_init),
    ]
    b.set_row(clk_pre[0], [_t(1, 2, u_auto_clock), *clk_rst], depth=1)
    for j in range(1, L_pre):
        b.set_row(clk_pre[j], [_t(1, 8, clk_pre[j - 1], clk_pre[j - 1]), *clk_rst], depth=j + 1)
    c_pre = clk_pre[-1]

    # Delayed post-tick clear (`pt1 -> pt2 -> pt3 -> post_tick_clr`, 4 substeps after `clk_ref` rises!)
    b.set_row(pt1, [_t(1, 8, clk_ref, clk_ref), _t(0, 8, u_init)])
    b.set_row(pt2, [_t(1, 8, pt1, pt1), _t(0, 8, u_init)])
    b.set_row(pt3, [_t(1, 8, pt2, pt2), _t(0, 8, u_init)])
    b.set_row(post_tick_clr, [_t(1, 8, pt3, pt3), _t(0, 8, frame_tick), _t(0, 8, u_init)])

    post_clr_terms = [_t(0, 8, post_tick_clr), _t(0, 8, post_tick_clr, post_tick_clr), _t(0, 8, u_init), _t(0, 8, u_init, u_init)]

    def _emit_sharp_complement(sig: int, tag: str) -> int:
        """Non-negative `tau`-deadzone complement: `0.93` when `sig == 0`, exact `0.0` when `sig >= 0.7`."""
        r_raw, r_mid, r_out = b.alloc(3, role=f"sharp_not:{tag}")
        b.set_row(r_raw, [_t(1, 8, u_power, u_power), _t(0, 8, sig), _t(0, 8, sig, sig), _t(0, 8, sig, sig, sig)])
        b.set_row(r_mid, [_t(1, 8, r_raw, r_raw, r_raw), _t(0, 8, sig), _t(0, 8, sig, sig)])
        b.set_row(r_out, [_t(1, 8, r_mid, r_mid, r_mid)])
        return r_out

    not_req_seen = _emit_sharp_complement(req_seen, "req_seen")
    not_started_l = _emit_sharp_complement(started_l, "started_l")

    # Wire `REQ / BUSY / DONE` Interlock Triad
    b.set_row(req_pulse, [_t(1, 8, c_pre, trig1, not_req_seen), _t(0, 8, req_seen), *clk_rst])
    b.set_row(req_d1, [_t(1, 8, req_pulse, req_pulse), *clk_rst])
    b.set_row(req_d2, [_t(1, 8, req_d1, req_d1), *clk_rst])
    b.set_row(req_d3, [_t(1, 8, req_d2, req_d2), *clk_rst])
    b.set_row(req_seen, [_t(1, 8, req_seen, req_seen), _t(1, 8, req_d3, req_d3), *post_clr_terms])

    b.set_row(
        busy_latch,
        [
            _t(1, 8, busy_latch, busy_latch),
            _t(1, 8, req_pulse, req_pulse),
            _t(0, 8, halt_done),
            _t(0, 8, halt_done, halt_done),
            *post_clr_terms,
        ],
    )
    b.set_row(start_p, [_t(1, 8, req_seen, busy_latch, not_started_l), _t(0, 8, req_pulse), _t(0, 8, started_l), *clk_rst])
    b.set_row(start_d1, [_t(1, 8, start_p, start_p), *clk_rst])
    b.set_row(started_l, [_t(1, 8, started_l, started_l), _t(1, 8, start_d1, start_d1), *post_clr_terms])

    if corrupt_missing_busy_interlock:
        # Planted-FAIL adversary: missing BUSY/DONE interlock lets clk_post advance immediately!
        b.set_row(clk_post[0], [_t(1, 8, c_pre, c_pre), *clk_rst])
    else:
        b.set_row(
            clk_post[0],
            [
                _t(1, 8, c_pre, trig0),
                _t(1, 8, c_pre, halt_done),
                _t(0, 8, busy_latch),
                _t(0, 8, busy_latch, busy_latch),
                _t(0, 8, req_pulse),
                _t(0, 8, req_pulse, req_pulse),
                *clk_rst,
            ],
        )
    for j in range(1, L_post):
        b.set_row(clk_post[j], [_t(1, 8, clk_post[j - 1], clk_post[j - 1]), *clk_rst])

    b.set_row(clk_keep[0], [_t(1, 8, clk_pre[0], clk_pre[0]), _t(0, 8, u_init)])
    for j in range(1, len(clk_keep)):
        b.set_row(clk_keep[j], [_t(1, 8, clk_keep[j - 1], clk_keep[j - 1]), _t(0, 8, u_init)])

    c_end = clk_post[-1]
    b.set_row(clk_pulse, [_t(1, 8, c_end, c_end), _t(0, 8, clk_ref), _t(0, 8, clk_ref, clk_ref), _t(0, 8, u_init)])
    b.set_row(clk_ref, [_t(1, 8, c_end, c_end), _t(1, 8, clk_ref, clk_ref, clk_keep[-1]), _t(0, 8, u_init)])
    if corrupt_missing_busy_interlock:
        b.set_row(frame_tick, [_t(1, 8, u_frame_strobe), _t(1, 8, clk_pulse, clk_pulse)])
    else:
        b.set_row(frame_tick, [_t(1, 8, u_frame_strobe), _t(1, 8, clk_pulse, clk_pulse), _t(0, 8, busy_latch), _t(0, 8, busy_latch, busy_latch)])

    # Wire Mode-A caller state latches `(q0, q1)` with 2-substep handover relays
    for d in active_state_order:
        init_bits = d.vtype.to_bits(d.init_value)
        for bi, ((q0, q1), (n0, n1)) in enumerate(zip(state_latch_coords[d.name], nxt_state_bits[d.name])):
            tr0_s0, tr0_s1, tr1_s0, tr1_s1 = b.alloc(4, role=f"handover:{d.name}:{bi}")
            b.set_row(tr0_s0, [_t(1, 8, n0, frame_tick), _t(0, 8, n1)])
            b.set_row(tr0_s1, [_t(1, 8, tr0_s0, tr0_s0)])
            b.set_row(tr1_s0, [_t(1, 8, n1, frame_tick), _t(0, 8, n0)])
            b.set_row(tr1_s1, [_t(1, 8, tr1_s0, tr1_s0)])

            init_is_one = bool(init_bits[bi])
            q0_t = [_t(1, 8, q0, q0), _t(1, 8, tr0_s0), _t(1, 8, tr0_s1), _t(0, 8, tr1_s0), _t(0, 8, tr1_s0, tr1_s0), _t(0, 8, tr1_s1), _t(0, 8, tr1_s1, tr1_s1)]
            q1_t = [_t(1, 8, q1, q1), _t(1, 8, tr1_s0), _t(1, 8, tr1_s1), _t(0, 8, tr0_s0), _t(0, 8, tr0_s0, tr0_s0), _t(0, 8, tr0_s1), _t(0, 8, tr0_s1, tr0_s1)]
            if init_is_one:
                q1_t.append(_t(1, 8, u_init))
                q0_t.extend([_t(0, 8, u_init), _t(0, 8, u_init, u_init)])
            else:
                q0_t.append(_t(1, 8, u_init))
                q1_t.extend([_t(0, 8, u_init), _t(0, 8, u_init, u_init)])
            b.set_row(q0, q0_t, depth=0)
            b.set_row(q1, q1_t, depth=0)

    raw_mot_coords: list[int] = []
    out_mot_slices: dict[str, tuple[int, int]] = {}
    for d in ir.output_decls:
        start_m = len(raw_mot_coords)
        for _r0, r1 in out_bits_map[d.name]:
            raw_mot_coords.append(int(r1))
        out_mot_slices[d.name] = (start_m, len(raw_mot_coords))

    # Legalize fan-in/weight cap fan-in <= 64, mult <= 8, and output-isolation sensory-power-gated motor relays!
    leg_rows, final_mot_idx, leg_stats = legalize_nonnegative_rows(
        b.rows,
        sens_idx,
        raw_mot_coords,
        power_coord=u_power,
        max_deg_in=MAX_DEG_IN,
        max_mult=MAX_TUPLE_MULT,
        max_latch_fanout=64,
        wrap_isolated_output_relays=True,
    )

    csr = build_csr_from_incoming(
        len(leg_rows),
        [[(tm.sign, tm.mult, tm.factors) for tm in row] for row in leg_rows],
        sens_idx=sens_idx,
        mot_idx=final_mot_idx,
        name=csr_name or f"{ir.name}_hybrid_one_law",
    )
    output_motor_coords = {nm: tuple(final_mot_idx[lo:hi]) for nm, (lo, hi) in out_mot_slices.items()}
    meta = {
        "lowering_mode": "hybrid_mode_a_b",
        "u_power": u_power,
        "u_init": u_init,
        "u_auto_clock": u_auto_clock,
        "u_frame_strobe": u_frame_strobe,
        "sens_pos": {int(c): i for i, c in enumerate(sens_idx)},
        "input_sens_pins": input_sens_pins,
        "input_rails": {k: tuple(v) for k, v in input_rails.items()},
        "state_latch_coords": {k: tuple(v) for k, v in state_latch_coords.items()},
        "output_motor_coords": output_motor_coords,
        "clock": {
            "clk_pre": tuple(clk_pre),
            "clk_post": tuple(clk_post),
            "clk_ref": clk_ref,
            "clk_pulse": clk_pulse,
            "frame_tick": frame_tick,
        },
        "interlock": {
            "req_pulse": req_pulse,
            "req_seen": req_seen,
            "busy_latch": busy_latch,
            "start_pulse": start_p,
            "halt_done": halt_done,
            "post_tick_clr": post_tick_clr,
        },
        "coprocessor": coproc_info,
        "offloaded_kernel": kernel.to_json(),
        "frame_period_substeps": L_pre + L_post + 6,
        "legalizer_stats": leg_stats,
    }
    return csr, meta


# =============================================================================
# 3. Autonomous `float32` & Windowed Exact `Fraction` Hybrid Trace Runners
# =============================================================================


def run_hybrid_program_trace_f32(
    ir: Any,
    csr: TheiaCircuit,
    meta: Mapping[str, Any],
    input_seq: Sequence[Mapping[str, Any]],
    *,
    max_substeps_per_frame: int = 6400,
) -> dict[str, Any]:
    """Execute a Hybrid Mode-A + Mode-B `TheiaCircuit` from `z(0) = 0` under autonomous non-negative clock."""
    from .compiler import (
        LOGIC_HIGH_THR,
        _build_program_u_sens_f32,
        decode_compiled_outputs,
        decode_compiled_state,
    )

    z = np.zeros(csr.n_coords, dtype=F32)
    u_init = _build_program_u_sens_f32(ir, meta, ir.default_inputs(), power=3.0, init_pulse=3.0)
    for _ in range(4):
        z = recon_step_f32(csr, z, u_init)["z_recon"]

    clk_pulse_c = int(meta["clock"]["clk_pulse"])
    busy_c = int(meta["interlock"]["busy_latch"])
    halt_c = int(meta["interlock"]["halt_done"])
    caller_latch_flat = [
        int(c)
        for pairs in meta["state_latch_coords"].values()
        for c in (p for pair in pairs for p in pair)
    ]

    outputs_trace: list[dict[str, Any]] = []
    states_trace: list[dict[str, Any]] = []
    frame_substeps: list[int] = []
    busy_substeps_total = 0
    max_caller_busy_drift = 0.0
    exact_windows: list[tuple[np.ndarray, np.ndarray]] = [(np.zeros(csr.n_coords, dtype=F32), u_init)]

    for inp in input_seq:
        u_auto = _build_program_u_sens_f32(ir, meta, inp, power=3.0, auto_clock=3.0, strobe=0.0)
        caller_snap_busy_start: np.ndarray | None = None
        tick_seen = False
        post_tick = 0
        out_snap: dict[str, Any] | None = None
        busy_seen_this_frame = False
        halt_window_logged = False
        sub_used = 0

        for sub_idx in range(int(max_substeps_per_frame)):
            z_prev = z
            z = recon_step_f32(csr, z_prev, u_auto)["z_recon"]
            sub_used = sub_idx + 1

            is_busy = float(z_prev[busy_c]) >= LOGIC_HIGH_THR and float(z[busy_c]) >= LOGIC_HIGH_THR
            if is_busy:
                if not busy_seen_this_frame:
                    exact_windows.append((z_prev.copy(), u_auto))
                    if caller_latch_flat:
                        caller_snap_busy_start = z[caller_latch_flat].copy()
                    busy_seen_this_frame = True
                busy_substeps_total += 1
                if caller_latch_flat and caller_snap_busy_start is not None:
                    drift = float(np.max(np.abs(z[caller_latch_flat] - caller_snap_busy_start)))
                    if drift > max_caller_busy_drift:
                        max_caller_busy_drift = drift

            if not halt_window_logged and float(z[halt_c]) >= LOGIC_HIGH_THR:
                exact_windows.append((z_prev.copy(), u_auto))
                halt_window_logged = True

            if not tick_seen and float(z[clk_pulse_c]) >= LOGIC_HIGH_THR:
                out_snap = decode_compiled_outputs(ir, meta, z)
                exact_windows.append((z_prev.copy(), u_auto))
                tick_seen = True
                post_tick = 0
            elif tick_seen:
                post_tick += 1
                if post_tick <= 3:
                    exact_windows.append((z_prev.copy(), u_auto))
                if post_tick >= 7:
                    break

        theia_check(
            tick_seen and out_snap is not None,
            "HYBRID-AUTOCLOCK-TIMEOUT",
            f"Hybrid Mode-A/B frame timed out after {max_substeps_per_frame} substeps",
        )
        outputs_trace.append(out_snap if out_snap is not None else decode_compiled_outputs(ir, meta, z))
        states_trace.append(decode_compiled_state(ir, meta, z))
        frame_substeps.append(sub_used)

    return {
        "outputs_trace": outputs_trace,
        "states_trace": states_trace,
        "frame_substeps": frame_substeps,
        "busy_substeps_total": busy_substeps_total,
        "max_caller_busy_drift": max_caller_busy_drift,
        "exact_windows": exact_windows,
        "z_final": z,
    }


def verify_hybrid_windows_exact(
    csr: TheiaCircuit,
    windows: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    max_windows: int = 16,
) -> dict[str, Any]:
    """Verify exact `Fraction` `recon_step_exact` force-balance (`0` residual) across sampled handover windows."""
    inc_exact = csr_to_exact_incoming(csr)
    sens_list = [int(c) for c in csr.sens_idx.tolist()]
    max_fan_res = Fraction(0, 1)
    max_f32_err = 0.0
    checked = 0

    for z_pre_f32, u_f32 in windows[: int(max_windows)]:
        z_ex = [Fraction.from_float(float(v)) for v in z_pre_f32.tolist()]
        u_full = [Fraction(0, 1)] * csr.n_coords
        for idx, sc in enumerate(sens_list):
            if float(u_f32[idx]) != 0.0:
                u_full[sc] = Fraction.from_float(float(u_f32[idx]))
        ex_step = recon_step_exact(inc_exact, z_ex, u_full)
        f32_step = recon_step_f32(csr, z_pre_f32, u_f32)["z_recon"]
        if ex_step["max_abs_balance_residual"] > max_fan_res:
            max_fan_res = ex_step["max_abs_balance_residual"]
        err = max(abs(float(ze) - float(zf)) for ze, zf in zip(ex_step["z_recon"], f32_step.tolist()))
        if err > max_f32_err:
            max_f32_err = err
        checked += 1

    return {
        "n_exact_steps": checked,
        "max_abs_balance_residual": max_fan_res,
        "max_f32_vs_exact_err": max_f32_err,
    }


# =============================================================================
# 4. End-to-End Cost-Guided Hybrid Compiler (`compile_program_hybrid_to_theia`)
# =============================================================================


def _abstract_ir_for_hybrid_quotient(ir: Any, kernel: Any) -> Any:
    """Replace an offloaded loop kernel's `O(K)` unrolled arithmetic body with an uninterpreted
    co-processor interface (`__coproc_res` input + `__coproc_arg_tap` output) so Symbolic BDD
    Quotienting runs in `< 5 ms` without bit-blasting division/GCD combinational multipliers,
    while preserving 100% soundness on every state variable feeding the kernel or outputs!
    """
    from .compiler import SSAStmt, TheiaProgramIR, VarDecl, uint_type

    res_w = int(kernel.width)
    coproc_in_nm = "__coproc_res"
    coproc_in_decl = VarDecl(name=coproc_in_nm, vtype=uint_type(res_w), role="input", init_value=0)
    new_inputs = (*ir.input_decls, coproc_in_decl)

    res_targets = {kernel.result_ssa}
    if kernel.result_aux_ssa is not None:
        res_targets.add(kernel.result_aux_ssa)

    new_stmts: list[Any] = []
    for st in ir.stmts:
        if st.dst in res_targets:
            new_stmts.append(SSAStmt(dst=st.dst, vtype=st.vtype, op="cast", args=(f"input.{coproc_in_nm}",)))
        elif st.dst in kernel.unrolled_stmt_dsts:
            continue
        else:
            new_stmts.append(st)

    # Expose `(trigger, arg0, arg1, arg2)` as auxiliary observable outputs so no state variable
    # influencing co-processor arguments can ever be falsely treated as unobservable!
    stmt_types = {s.dst: s.vtype for s in new_stmts}
    for d in ir.state_decls:
        stmt_types[f"state.{d.name}"] = d.vtype
    for d in new_inputs:
        stmt_types[f"input.{d.name}"] = d.vtype

    extra_out_decls: list[Any] = []
    extra_out_map: list[tuple[str, str]] = []
    for idx_a, arg_ssa in enumerate((kernel.trigger_ssa, kernel.arg0_ssa, kernel.arg1_ssa, kernel.arg2_ssa)):
        if arg_ssa in stmt_types:
            onm = f"__coproc_tap_{idx_a}"
            extra_out_decls.append(VarDecl(name=onm, vtype=stmt_types[arg_ssa], role="output", init_value=0))
            extra_out_map.append((onm, arg_ssa))

    return TheiaProgramIR(
        name=f"{ir.name}_hybrid_quotient_abs",
        source_sha256=ir.source_sha256,
        state_decls=ir.state_decls,
        input_decls=new_inputs,
        output_decls=(*ir.output_decls, *extra_out_decls),
        stmts=tuple(new_stmts),
        next_state_map=ir.next_state_map,
        output_map=(*ir.output_map, *extra_out_map),
        loop_kernels=(),
    )


def compile_program_hybrid_to_theia(
    source_or_path: str | pathlib.Path,
    *,
    name: str | None = None,
    offload_cost_threshold: int = DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD,
    quotient_backend: str = "symbolic_bdd",
    verify_exact_fraction: bool = True,
    max_macro_classes_peel: int = 1024,
    max_reach_steps: int = 1024,
    max_bisim_horizon: int = 128,
    max_bdd_nodes: int = 200_000,
    out_npz_path: str | pathlib.Path | None = None,
) -> Any:
    """Cost-Guided Hybrid Mode-A (Spatial) + Mode-B (Stored-Program Co-Processor) Compiler.

    Runs the Symbolic BDD Quotient first, then inspects `ir.loop_kernels`. If an active loop kernel's
    `unroll_cost >= offload_cost_threshold`, lowers into ONE unified Hybrid Mode-A + Mode-B `TheiaCircuit`
    with `REQ / BUSY / DONE` interlock (`lowering_mode="hybrid_mode_a_b"`); otherwise delegates to Mode-A.
    """
    from .compiler import (
        CompiledProgramBundle,
        IncompressibilityCertificate,
        LOGIC_HIGH_THR,
        ProgramReductionLedger,
        ProgramSymbolEntry,
        THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION,
        TheiaProgramSymbolMap,
        _build_program_u_sens_f32,
        _enumerate_input_domain,
        _out_key,
        _state_key,
        compile_program_to_theia,
        eval_program_ir_step,
        lower_ir_to_mode_a_csr,
        parse_program_to_ir,
        save_compiled_program_bundle,
    )
    run_symbolic_bdd_quotient = _theia_core.run_symbolic_bdd_quotient
    compute_horizon_quotient_tower = _theia_core.compute_horizon_quotient_tower

    ir = parse_program_to_ir(source_or_path, name=name)
    eligible = [k for k in ir.loop_kernels if int(k.unroll_cost) >= int(offload_cost_threshold)]
    if not eligible:
        return compile_program_to_theia(
            source_or_path,
            name=name,
            quotient_backend=quotient_backend,
            verify_exact_fraction=verify_exact_fraction,
            max_macro_classes_peel=max_macro_classes_peel,
            max_reach_steps=max_reach_steps,
            max_bisim_horizon=max_bisim_horizon,
            max_bdd_nodes=max_bdd_nodes,
            out_npz_path=out_npz_path,
        )

    # Full unrolled Mode-A raw CSR baseline (proves exact O(K) unrolled baseline size!)
    raw_csr, raw_meta = lower_ir_to_mode_a_csr(
        ir,
        active_state_vars=None,
        use_robdd_folding=False,
        csr_name=f"{ir.name}_mode_a_unrolled_raw",
    )

    chosen_kernel = max(eligible, key=lambda k: k.unroll_cost)
    abs_ir = _abstract_ir_for_hybrid_quotient(ir, chosen_kernel)
    sym_res = run_symbolic_bdd_quotient(
        abs_ir,
        max_reach_steps=max_reach_steps,
        max_bisim_horizon=max_bisim_horizon,
        max_bdd_nodes=max_bdd_nodes,
        max_macro_classes_peel=max_macro_classes_peel,
    )
    eliminated_vars = dict(sym_res["eliminated_vars"])
    constant_overrides = dict(sym_res["constant_overrides"])
    clone_aliases = dict(sym_res["clone_aliases"])
    merged_clones = list(sym_res["merged_clones"])
    n_bisim_classes = int(sym_res["n_bisim_classes"])
    bisim_raw_states = int(sym_res["symbolic_reachable_states"])
    reachability_closed = bool(sym_res.get("reachability_closed", False))
    refinement_stabilized = bool(sym_res.get("refinement_stabilized", False))
    peel_complete = bool(sym_res.get("peel_complete", False))
    raw_inc_reasons: list[str] = []
    ber = sym_res.get("budget_exhausted_reason")
    if ber:
        raw_inc_reasons.extend(part.strip() for part in str(ber).split(";") if part.strip())
    if not reachability_closed and not any("reach" in r for r in raw_inc_reasons):
        raw_inc_reasons.append(f"max_reach_steps={int(max_reach_steps)}")
    if not refinement_stabilized and not any("bisim" in r or "horizon" in r for r in raw_inc_reasons):
        raw_inc_reasons.append(f"max_bisim_horizon={int(max_bisim_horizon)}")
    if not peel_complete and not any("peel" in r for r in raw_inc_reasons):
        raw_inc_reasons.append(f"max_macro_classes_peel={int(max_macro_classes_peel)}")
    incompleteness_reasons = tuple(dict.fromkeys(raw_inc_reasons))
    bisimulation_classes_exact = bool(
        reachability_closed and refinement_stabilized and peel_complete and len(incompleteness_reasons) == 0
    )
    quotient_certificate_status = "exact" if bisimulation_classes_exact else "bounded_incomplete"
    quotient_budgets = {
        "max_macro_classes_peel": int(max_macro_classes_peel),
        "max_reach_steps": int(max_reach_steps),
        "max_bisim_horizon": int(max_bisim_horizon),
        "max_bdd_nodes": int(max_bdd_nodes),
    }
    var_witnesses = dict(sym_res["var_witnesses"])
    sym_reach = dict(sym_res["witness_reach_traces"])
    active_state_set = {d.name for d in ir.state_decls if d.name not in eliminated_vars}
    surviving_vars = [d for d in ir.state_decls if d.name in active_state_set]

    hybrid_csr, hybrid_meta = lower_ir_to_hybrid_mode_a_b_csr(
        ir,
        active_state_vars=active_state_set,
        clone_aliases=clone_aliases,
        constant_overrides=constant_overrides,
        offload_cost_threshold=offload_cost_threshold,
        csr_name=f"{ir.name}_hybrid_reduced",
    )

    # Verify equivalence across reaching + distinguishing trajectories!
    orig_in_names = {d.name for d in ir.input_decls}
    input_domain = _enumerate_input_domain(ir, max_inputs=32)
    replay_seqs: list[list[dict[str, Any]]] = []
    for d in surviving_vars[:2]:
        if d.name in var_witnesses:
            tr1, _ = sym_reach.get(d.name, ([], []))
            raw_seq_c = list(tr1) + list(var_witnesses[d.name][2])
            seq_c = [{k: v for k, v in step_in.items() if k in orig_in_names} for step_in in raw_seq_c]
            if seq_c and seq_c not in replay_seqs:
                replay_seqs.append(seq_c[:6])
    if not replay_seqs:
        replay_seqs.append([input_domain[i % len(input_domain)] for i in range(min(4, len(input_domain)))])

    total_frames = 0
    exact_steps = 0
    max_fan_res = Fraction(0, 1)
    max_f32_err = 0.0
    max_busy_drift = 0.0
    last_run: dict[str, Any] | None = None

    for seq_idx, seq in enumerate(replay_seqs):
        ref_outs: list[dict[str, Any]] = []
        ref_sts: list[dict[str, Any]] = []
        st_cur = ir.default_state()
        for inp in seq:
            st_cur, o_cur = eval_program_ir_step(ir, st_cur, inp)
            ref_outs.append(dict(o_cur))
            ref_sts.append({d.name: st_cur[d.name] for d in surviving_vars})

        hyb_run = run_hybrid_program_trace_f32(ir, hybrid_csr, hybrid_meta, seq)
        last_run = hyb_run
        got_sts = [{d.name: s[d.name] for d in surviving_vars} for s in hyb_run["states_trace"]]
        theia_check(
            hyb_run["outputs_trace"] == ref_outs and got_sts == ref_sts,
            "HYBRID-EQUIV-MISMATCH",
            f"Hybrid CSR diverged from Python IR on seq #{seq_idx}: got_out={hyb_run['outputs_trace']} vs {ref_outs}, got_st={got_sts} vs {ref_sts}",
        )
        if float(hyb_run["max_caller_busy_drift"]) > max_busy_drift:
            max_busy_drift = float(hyb_run["max_caller_busy_drift"])
        total_frames += len(seq)
        if verify_exact_fraction and seq_idx == 0:
            ex_rep = verify_hybrid_windows_exact(hybrid_csr, hyb_run["exact_windows"])
            theia_check(
                ex_rep["max_abs_balance_residual"] == Fraction(0, 1),
                "HYBRID-EXACT-RESIDUAL",
                f"Non-zero exact fan residual on hybrid CSR: {ex_rep}",
            )
            exact_steps += int(ex_rep["n_exact_steps"])
            max_fan_res = max(max_fan_res, ex_rep["max_abs_balance_residual"])
            max_f32_err = max(max_f32_err, float(ex_rep["max_f32_vs_exact_err"]))

    legalized_hyb = _theia_core.audit_circuit_design_rules(hybrid_csr)
    pc_hyb = _theia_core.audit_nonnegative_and_basin_motifs(hybrid_csr)
    theia_check(
        legalized_hyb["holds"] and legalized_hyb["n_dark_motor_leaks"] == 0 and pc_hyb["holds"],
        "HYBRID-DRC-FAIL",
        f"Hybrid CSR failed Design-Rule & Non-Negative DRC: drc={legalized_hyb}, pc={pc_hyb['holds']}",
    )

    # Shunt perturbation & cohort shift checks on final state
    z_fin = last_run["z_final"] if last_run is not None else np.zeros(hybrid_csr.n_coords, dtype=F32)
    u_idle_0 = _build_program_u_sens_f32(ir, hybrid_meta, ir.default_inputs(), power=3.0)
    sh_rep = _theia_core.compute_shunt_contracted_perturbation_bound(hybrid_csr, np.zeros_like(z_fin), z_fin, u_idle_0)
    theia_check(bool(sh_rep["bound_holds_everywhere"]), "HYBRID-SHUNT-BOUND", "Shunt perturbation bound failed")
    forces_h = recon_step_f32(hybrid_csr, z_fin, u_idle_0)
    mot0 = int(hybrid_csr.mot_idx[0])
    elo0, ehi0 = int(hybrid_csr.row_off[mot0]), int(hybrid_csr.row_off[mot0 + 1])
    cohort_rep = _theia_core.exact_cohort_removal_shift(hybrid_csr, forces_h, mot0, list(range(elo0, ehi0))) if ehi0 > elo0 else {"shift_y": 0.0}

    macro_reps = list(sym_res["macro_representatives"]) or [ir.default_state()]
    sk_list = [_state_key(ir, s) for s in macro_reps]
    sb_key = {k: s for k, s in zip(sk_list, macro_reps)}
    rep_inp = input_domain[min(1, len(input_domain) - 1)]
    cegar_sum = _theia_core.cegar_split_macro_partition(
        sk_list,
        lambda sk: _state_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[0])
        if _state_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[0]) in sb_key
        else sk,
        lambda sk: _out_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[1]),
    )
    horiz_t = compute_horizon_quotient_tower(
        sk_list,
        lambda sk: _state_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[0])
        if _state_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[0]) in sb_key
        else sk,
        lambda sk: _out_key(ir, eval_program_ir_step(ir, sb_key[sk], rep_inp)[1]),
        max_horizon=8,
    )

    incomp_certs: list[IncompressibilityCertificate] = []
    for d in surviving_vars:
        if d.name not in var_witnesses:
            continue
        s1, s2, in_seq_w, horiz_k, out_pin, o1_v, o2_v = var_witnesses[d.name]
        incomp_certs.append(
            IncompressibilityCertificate(
                var_name=d.name,
                kind="cegar_leaking_witness",
                state_1={k: (list(v) if isinstance(v, tuple) else v) for k, v in s1.items()},
                state_2={k: (list(v) if isinstance(v, tuple) else v) for k, v in s2.items()},
                input_sequence=tuple(in_seq_w),
                divergence_horizon_k=int(horiz_k),
                output_pin=out_pin,
                output_1=list(o1_v) if isinstance(o1_v, tuple) else o1_v,
                output_2=list(o2_v) if isinstance(o2_v, tuple) else o2_v,
                tipping_threshold_p_star=None,
                hodge_harmonic_l2_floor=None,
            )
        )

    sym_entries: list[ProgramSymbolEntry] = []
    for d in ir.state_decls:
        if d.name in eliminated_vars:
            sym_entries.append(
                ProgramSymbolEntry(
                    source_var=d.name,
                    role="state",
                    vtype=d.vtype.to_json(),
                    encoding="eliminated",
                    rail_coords=(),
                    clock_phase="none",
                    eliminated=True,
                    elimination_reason=eliminated_vars[d.name],
                )
            )
        else:
            sym_entries.append(
                ProgramSymbolEntry(
                    source_var=d.name,
                    role="state",
                    vtype=d.vtype.to_json(),
                    encoding="dual_rail",
                    rail_coords=tuple(hybrid_meta["state_latch_coords"][d.name]),
                    clock_phase="interlocked_frame_tick_handover",
                    eliminated=False,
                    elimination_reason=None,
                )
            )
    for d in ir.input_decls:
        sym_entries.append(
            ProgramSymbolEntry(
                source_var=d.name,
                role="input",
                vtype=d.vtype.to_json(),
                encoding="dual_rail",
                rail_coords=tuple((int(p),) for p in hybrid_meta["input_sens_pins"][d.name]),
                clock_phase="sensory",
                eliminated=False,
                elimination_reason=None,
            )
        )
    for d in ir.output_decls:
        sym_entries.append(
            ProgramSymbolEntry(
                source_var=d.name,
                role="output",
                vtype=d.vtype.to_json(),
                encoding="single_rail_motor",
                rail_coords=tuple((int(c),) for c in hybrid_meta["output_motor_coords"][d.name]),
                clock_phase="ol3_power_gated_readout",
                eliminated=False,
                elimination_reason=None,
            )
        )

    peg_raw = _theia_core.detect_holding_peg_groups(raw_csr, min_holding_mult=6)
    peg_hyb = _theia_core.detect_holding_peg_groups(hybrid_csr, min_holding_mult=6)
    leg_s = hybrid_meta["legalizer_stats"]
    ledger = ProgramReductionLedger(
        raw_coords=raw_csr.n_coords,
        reduced_coords=hybrid_csr.n_coords,
        raw_edges=int(raw_csr.edges.size),
        reduced_edges=int(hybrid_csr.edges.size),
        raw_state_bits=sum(d.vtype.total_bits() for d in ir.state_decls),
        reduced_state_bits=sum(d.vtype.total_bits() for d in surviving_vars),
        raw_latches=int(len(peg_raw.get("peg_coords", ()))),
        reduced_latches=int(len(peg_hyb.get("peg_coords", ()))),
        eliminated_vars=tuple({"var": k, "reason": v} for k, v in sorted(eliminated_vars.items())),
        merged_clone_vars=tuple(merged_clones),
        bisimulation_macro_classes=n_bisim_classes,
        bisimulation_raw_states=bisim_raw_states,
        inserted_fanin_hubs=int(leg_s["inserted_fanin_hubs"]),
        inserted_fanout_repeaters=int(leg_s["inserted_fanout_repeaters"]),
        isolated_output_relays=int(leg_s["isolated_output_relays"]),
        quotient_certificate_status=quotient_certificate_status,
        reachability_closed=reachability_closed,
        refinement_stabilized=refinement_stabilized,
        peel_complete=peel_complete,
        bisimulation_classes_exact=bisimulation_classes_exact,
        incompleteness_reasons=incompleteness_reasons,
        quotient_budgets=quotient_budgets,
    )

    sym_map = TheiaProgramSymbolMap(
        schema=THEIA_PROGRAM_SYMBOLS_SCHEMA_VERSION,
        csr_schema=THEIA_SCHEMA_VERSION,
        program_name=ir.name,
        source_sha256=ir.source_sha256,
        lowering_mode="hybrid_mode_a_b",
        frame_period_substeps=int(hybrid_meta["frame_period_substeps"]),
        symbols=tuple(sym_entries),
        reduction_ledger=ledger,
        incompressibility_certificates=tuple(incomp_certs),
        preflight_drc={
            "ol2_holds": bool(legalized_hyb["holds"]),
            "max_deg_in": int(legalized_hyb["observed_max_deg_in"]),
            "max_coalesced_mult": int(legalized_hyb["observed_max_coalesced_mult"]),
            "n_smuggling_violations": int(legalized_hyb["n_smuggling_violations"]),
            "n_degree_violations": int(legalized_hyb["n_degree_violations"]),
            "n_dark_motor_leaks": int(legalized_hyb["n_dark_motor_leaks"]),
            "nonnegative_holds": bool(pc_hyb["holds"]),
            "is_order1_dag": False,  # Mode-B QDI co-processor contains active feedback latches
            "rho_j0": 0.0,
        },
        equivalence_receipt={
            "trajectories_verified": len(replay_seqs),
            "frames_verified": total_frames,
            "exact_fraction_steps_verified": exact_steps,
            "trajectory_replay_status": (
                "exact_sampled_trajectories" if exact_steps > 0 else "f32_sampled_trajectories_only"
            ),
            "exact_max_abs_balance_residual": str(max_fan_res),
            "max_f32_vs_exact_err": max_f32_err,
            "tipping_threshold_estimation_kind": "not_computed",
            "max_caller_busy_drift": max_busy_drift,
            "quotient_backend": "symbolic_bdd",
            "quotient_certificate_status": quotient_certificate_status,
            "reachability_closed": reachability_closed,
            "refinement_stabilized": refinement_stabilized,
            "peel_complete": peel_complete,
            "bisimulation_classes_exact": bisimulation_classes_exact,
            "bisimulation_macro_classes": int(n_bisim_classes),
            "incompleteness_reasons": list(incompleteness_reasons),
            "quotient_budgets": dict(quotient_budgets),
            "bdd_total_nodes": int(sym_res["bdd_total_nodes"]),
            "offloaded_kernel": hybrid_meta["offloaded_kernel"],
            "cegar_step1_classes": int(cegar_sum["n_cegar_step1_classes"]),
            "cegar_horizon_depth": int(horiz_t.get("stabilized_horizon", 0)),
            "motor0_cohort_shift_y": float(cohort_rep.get("shift_y", 0.0)),
        },
    )

    bundle = CompiledProgramBundle(
        ir=ir,
        raw_csr=raw_csr,
        reduced_csr=hybrid_csr,
        symbol_map=sym_map,
        meta={"raw_meta": raw_meta, "reduced_meta": hybrid_meta},
    )
    if out_npz_path is not None:
        save_compiled_program_bundle(bundle, out_npz_path)
    return bundle



def run_hybrid_coprocessor_self_tests() -> dict[str, Any]:
    """Clean-room Hybrid Mode-A + Mode-B Co-Processor Verification Suite:
    (a) Industrial batch accumulator (`K = 8, 16, 32` counted loop) and Euclid GCD (`while bounded_fuel`)
        match Python IR bit-for-bit in `float32` + exact `Fraction` windows with `0` output-isolation leaks
        and `0.0`-drift stationary caller latch holding during `BUSY`.
    (b) Hybrid `TheiaCircuit` coordinate count stays `O(1)` identically constant across `K = 8 -> 16 -> 32`
        and strictly beats pure Mode-A spatial unrolling at `K >= 16`.
    (c) Planted-FAIL missing-`BUSY`-interlock adversary corrupts caller state and is caught.
    """
    from .benchmarks import EUCLID_GCD_PROGRAM, make_industrial_batch_accumulator_program
    from .compiler import eval_program_ir_step, lower_ir_to_mode_a_csr, parse_program_to_ir

    hybrid_coords_by_k: dict[int, int] = {}
    mode_a_coords_by_k: dict[int, int] = {}
    max_busy_drift_seen = 0.0

    in_seq_batch = [
        {"cmd": 2, "step_delta": 2},
        {"cmd": 1, "step_delta": 2},
        {"cmd": 1, "step_delta": 2},
        {"cmd": 3, "step_delta": 3},
    ]

    for k_it in (8, 16, 32):
        src_k = make_industrial_batch_accumulator_program(k_it)
        bundle_k = compile_program_hybrid_to_theia(src_k, name=f"batch_accum_k{k_it}", verify_exact_fraction=(k_it == 16))
        ir_k = bundle_k.ir

        active_k = {s.source_var for s in bundle_k.symbol_map.symbols if s.role == "state" and not s.eliminated}
        mode_a_csr_k, _ = lower_ir_to_mode_a_csr(
            ir_k,
            active_state_vars=active_k,
            use_robdd_folding=False,
            csr_name=f"batch_mode_a_k{k_it}",
        )
        hybrid_coords_by_k[k_it] = bundle_k.reduced_csr.n_coords
        mode_a_coords_by_k[k_it] = mode_a_csr_k.n_coords

        ref_outs: list[dict[str, Any]] = []
        ref_accums: list[int] = []
        st_c = ir_k.default_state()
        for inp in in_seq_batch:
            st_c, o_c = eval_program_ir_step(ir_k, st_c, inp)
            ref_outs.append(dict(o_c))
            ref_accums.append(int(st_c["accum"]))

        run_k = run_hybrid_program_trace_f32(ir_k, bundle_k.reduced_csr, bundle_k.meta["reduced_meta"], in_seq_batch)
        got_accums = [int(s["accum"]) for s in run_k["states_trace"]]
        exp_final_accum = (3 + 3 * k_it) & 63
        theia_check(
            run_k["outputs_trace"] == ref_outs
            and got_accums == ref_accums
            and got_accums[-1] == exp_final_accum
            and run_k["busy_substeps_total"] > 40
            and run_k["max_caller_busy_drift"] < 1e-4,
            "HYBRID-BATCH-TRACE-MISMATCH",
            f"K={k_it} hybrid trace mismatch: got_out={run_k['outputs_trace']} vs {ref_outs}, accums={got_accums} vs {ref_accums}, drift={run_k['max_caller_busy_drift']}",
        )
        if float(run_k["max_caller_busy_drift"]) > max_busy_drift_seen:
            max_busy_drift_seen = float(run_k["max_caller_busy_drift"])

    theia_check(
        hybrid_coords_by_k[8] == hybrid_coords_by_k[16] == hybrid_coords_by_k[32],
        "HYBRID-NOT-O1-AREA",
        f"Hybrid co-processor coords were not O(1) invariant across K=8,16,32: {hybrid_coords_by_k}",
    )
    theia_check(
        hybrid_coords_by_k[16] < mode_a_coords_by_k[16] and hybrid_coords_by_k[32] < mode_a_coords_by_k[32],
        "HYBRID-AREA-ADVANTAGE",
        f"Expected hybrid < mode_a at K>=16: hybrid={hybrid_coords_by_k}, mode_a={mode_a_coords_by_k}",
    )

    # Euclid GCD fueled-while co-processor test (gcd(42, 18) = 6!)
    gcd_bundle = compile_program_hybrid_to_theia(EUCLID_GCD_PROGRAM, name="euclid_gcd_divider", verify_exact_fraction=True)
    gcd_seq = [
        {"cmd": 1, "op_a": 42, "op_b": 18},
        {"cmd": 2, "op_a": 42, "op_b": 18},
    ]
    gcd_run = run_hybrid_program_trace_f32(gcd_bundle.ir, gcd_bundle.reduced_csr, gcd_bundle.meta["reduced_meta"], gcd_seq)
    theia_check(
        gcd_run["outputs_trace"][-1]["gcd_out"] == 6 and gcd_run["outputs_trace"][-1]["divider_ready"] == 1,
        "HYBRID-GCD-MISMATCH",
        f"Expected gcd(42, 18) == 6 & divider_ready == 1, got {gcd_run['outputs_trace']}",
    )

    # Planted-FAIL missing-BUSY-interlock adversary must diverge from reference!
    ir_adv = parse_program_to_ir(make_industrial_batch_accumulator_program(16), name="batch_k16_adv")
    corrupt_csr, corrupt_meta = lower_ir_to_hybrid_mode_a_b_csr(
        ir_adv,
        active_state_vars={"stage", "diag_panel", "accum"},
        corrupt_missing_busy_interlock=True,
    )
    ref_adv_outs: list[dict[str, Any]] = []
    st_adv = ir_adv.default_state()
    for inp in in_seq_batch:
        st_adv, o_adv = eval_program_ir_step(ir_adv, st_adv, inp)
        ref_adv_outs.append(dict(o_adv))
    corrupt_run = run_hybrid_program_trace_f32(ir_adv, corrupt_csr, corrupt_meta, in_seq_batch)
    adversary_caught = corrupt_run["outputs_trace"] != ref_adv_outs
    theia_check(adversary_caught, "HYBRID-ADV-MISSED", "Planted missing-BUSY-interlock adversary was not caught")

    return {
        "status": "PASS",
        "hybrid_coords_by_k": hybrid_coords_by_k,
        "mode_a_coords_by_k": mode_a_coords_by_k,
        "max_caller_busy_drift": max_busy_drift_seen,
        "euclid_gcd_42_18": gcd_run["outputs_trace"][-1]["gcd_out"],
        "planted_missing_busy_interlock_caught": adversary_caught,
    }


__all__ = [
    "DEFAULT_HYBRID_OFFLOAD_COST_THRESHOLD",
    "emit_embedded_mode_b_coprocessor_6bit",
    "lower_ir_to_hybrid_mode_a_b_csr",
    "run_hybrid_program_trace_f32",
    "verify_hybrid_windows_exact",
    "compile_program_hybrid_to_theia",
    "run_hybrid_coprocessor_self_tests",
]
