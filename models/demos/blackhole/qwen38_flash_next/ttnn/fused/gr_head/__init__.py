# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_head``: the GR read as ONE program with ONE cross-chip round, built from per-role phases for the fused
layer-half programs.

Roles (B = 1): four leads (residual branch c and partial column tiles 3c .. 3c + 2), twelve down helpers (one
column tile of the 384-wide partial row, the four branches kept apart), one exchange core, twenty gate helpers.
The leads compute their branch's stats and u = x * gamma/4 and multicast u; the down helpers run the K = 2560 matmul
per branch without the rsqrt and ship row 0 of their four fp32 partial tiles to the exchange core, which all-gathers
the stats and partial rows of the four chips in one in-kernel round (``kernels/gr_xchg.cpp``, the sequence-flag
protocol of ``gdn_in``'s exchange). The leads then form recip_b, P = sum_b recip_b sum_rank P_b (the rsqrt applied after
the gather, so one round carries stats and partials; tier 2), silu, 2 sigmoid on the injection tile and normalized = u x
recip; the gate helpers stream their up columns only after normalized lands (the late load: at program start the stream
competed with the critical-path reads, +0.53 ms/token) and form the block row. HiFi2 matmuls, weights in
their storage dtype (BF8 by default). Opt-in: ``QWEN38_FUSED=gr_head``; rows > 1 keep ``gr_recip_last``.
"""

from __future__ import annotations

import ttnn

from .. import gr_read, gr_recip_last, halfprog
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gr_head"
TP_SIZE = 4
B = gr_read.BRANCHES  # 4
HT = gr_read.HIDDEN_TILES  # 20
FT = gr_read.FLAT_TILES  # 80
PT = gr_read.PARTIAL_TILES  # 12
COLUMNS = PT // B  # partial column tiles per lead: 3
INJECT_LEAD, INJECT_LOCAL = divmod(gr_read.INJECT_TILE, COLUMNS)
PIECE = 128  # one row-0 piece (row_pieces.h): 2 x 64 B for fp32, 2 x 32 B used for bf16
PARTIALS_OFFSET = B * PIECE
SLOT = PARTIALS_OFFSET + PT * B * PIECE  # 6656 B per device
PACKETS = 2
STAGED_COUNT = B + PT  # the leads' stats pieces and the down helpers' partial pieces
WEIGHT_BATCH = 8
# CB indices (per core role; the shared ones are declared on every role that addresses them)
L_RES, L_STATS, L_AVG, L_EPS, L_GAMMA, L_VAR, L_RECIP, L_UKEEP = 0, 1, 2, 3, 4, 5, 6, 7
L_U, L_NOUT, L_SSCALER, L_X2, L_SOUT = 16, 18, 20, 21, 22
L_PARTIALS, L_ZERO, L_S, L_Q, L_STAGED, L_LR, L_INJ = 24, 25, 26, 27, 28, 29, 30
S_U_IN0, S_GATHERED, S_GATE_NORM, S_STAGING, S_GATE_LR = 8, 15, 19, 23, 31
D_W, D_INTERM = 9, 10
G_W, G_ZERO, G_UP, G_GATE, G_GATED, G_INTERM, G_OUT = 9, 11, 12, 13, 14, 15, 18
# semaphore ids (per role)
X_STAGED, X_PACKED, X_READY = 0, 1, 2
L_GATHERED = 0
D_U_LANDED = 0
G_LR_LANDED, G_NORM_LANDED = 0, 1
EXCHANGE_CORE = (6, 0)
GATE_ROW = 3
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("gr_xchg", "lead_reader", "lead_compute", "lead_writer", "lead_writer_rows", "piece_writer")
}
_RESOURCES: dict[int, "Resources"] = {}


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


class Resources:
    """Per mesh: the TP group and the round's persistent landing buffer and arrival counter on the exchange core
    (halfprog.RoundBuffers; created before any capture)."""

    def __init__(self, mesh) -> None:
        self.group = halfprog.Group(mesh)
        self.round = halfprog.RoundBuffers(mesh, EXCHANGE_CORE, TP_SIZE * SLOT)


def resources(mesh) -> Resources:
    key = id(mesh)
    if key not in _RESOURCES:
        _RESOURCES[key] = Resources(mesh)
    return _RESOURCES[key]


def layout(mesh):
    """``(down helpers, leads, down rect, gate helpers, gate rect, lead rect)`` in logical coordinates / NoC rects."""

    down, leads, down_rect = gr_read._rectangle(mesh, 6, 2, rows_above=B)
    gates, _, gate_rect = gr_read._rectangle(mesh, 5, 4, rows_above=B, y0=GATE_ROW)
    noc = gr_read.noc_map(mesh)
    lead_noc = [noc[(c.x, c.y)] for c in leads]
    lead_rect = (lead_noc[0][0], lead_noc[0][1], lead_noc[-1][0], lead_noc[-1][1])
    if lead_noc != [(x, lead_rect[1]) for x in range(lead_rect[0], lead_rect[2] + 1)]:
        raise RuntimeError(f"the GR head's leads are not one NoC row: {lead_noc}")
    taken = {(c.x, c.y) for c in down + leads + gates}
    if EXCHANGE_CORE in taken:
        raise RuntimeError(f"the exchange core {EXCHANGE_CORE} overlaps the GR head's roles")
    return down, leads, down_rect, gates, gate_rect, lead_rect


def program(residual, gamma_rows, down_inject, up, block, injection, res: Resources):
    """The mesh program of one GR read (rows == 1)."""

    mesh = residual.device()
    noc = gr_read.noc_map(mesh)
    down, leads, down_rect, gates, gate_rect, lead_rect = layout(mesh)
    xx, xy = noc[EXCHANGE_CORE]
    l_set, d_set, g_set, x_set = (
        gr_read._core_set(leads),
        gr_read._core_set(down),
        gr_read._core_set(gates),
        _crs([EXCHANGE_CORE]),
    )
    ld_set = gr_read._core_set(leads + down)
    lg_set = gr_read._core_set(leads + gates)
    lx_set = gr_read._core_set(leads + [ttnn.CoreCoord(*EXCHANGE_CORE)])
    ldx_set = gr_read._core_set(leads + down + [ttnn.CoreCoord(*EXCHANGE_CORE)])
    BF16, FP32, T16, T32 = gr_read.BF16, gr_read.FP32, gr_read.TILE_BF16, gr_read.TILE_FP32
    cb = fp.cb_descriptor
    cbs = [
        cb(L_RES, BF16, T16, HT, l_set),
        cb(L_GAMMA, FP32, T32, HT, l_set),
        cb(L_SSCALER, FP32, T32, 1, l_set),
        cb(L_X2, FP32, T32, HT, l_set),
        cb(L_SOUT, BF16, T16, 1, l_set),
        cb(L_U, BF16, T16, HT, l_set),
        cb(L_UKEEP, BF16, T16, HT, l_set),
        cb(L_STATS, BF16, T16, B * TP_SIZE, l_set),
        cb(L_AVG, BF16, T16, 1, l_set),
        cb(L_EPS, BF16, T16, 1, l_set),
        cb(L_VAR, FP32, T32, 1, l_set),
        cb(L_RECIP, FP32, T32, B, l_set),
        cb(L_PARTIALS, FP32, T32, COLUMNS * B * TP_SIZE, l_set),
        cb(L_ZERO, FP32, T32, 1, l_set),
        cb(L_S, FP32, T32, B, l_set),
        cb(L_Q, FP32, T32, B, l_set),
        cb(L_STAGED, BF16, T16, COLUMNS, l_set),
        cb(L_LR, BF16, T16, COLUMNS, l_set),
        cb(L_INJ, BF16, T16, 1, l_set),
        cb(L_NOUT, BF16, T16, HT, l_set),
        cb(S_U_IN0, BF16, T16, FT, ld_set),  # the u row lands here (one address on leads and down helpers)
        cb(S_STAGING, BF16, SLOT, 1, ldx_set),  # the exchange core's staging slot
        cb(S_GATHERED, BF16, TP_SIZE * SLOT, 1, lx_set),  # the gathered slots on the leads
        cb(S_GATE_LR, BF16, T16, PT, lg_set),  # the low-rank row lands here on the gate helpers
        cb(S_GATE_NORM, BF16, T16, B, lg_set),  # the normalized tiles land here on the gate helpers
        gr_read._weight_cb(D_W, down_inject, FT, d_set),
        cb(D_INTERM, FP32, T32, B, d_set),
        gr_read._weight_cb(G_W, up, B * PT, g_set),
        cb(G_ZERO, BF16, T16, 1, g_set),
        cb(G_UP, BF16, T16, B, g_set),
        cb(G_GATE, BF16, T16, B, g_set),
        cb(G_GATED, BF16, T16, B, g_set),
        cb(G_INTERM, FP32, T32, B, g_set),
        cb(G_OUT, BF16, T16, 1, g_set),
    ]
    semaphores = [
        fp.semaphore_descriptor(L_GATHERED, l_set),
        fp.semaphore_descriptor(D_U_LANDED, d_set),
        fp.semaphore_descriptor(G_LR_LANDED, g_set),
        fp.semaphore_descriptor(G_NORM_LANDED, g_set),
        fp.semaphore_descriptor(X_STAGED, x_set),
        fp.semaphore_descriptor(X_PACKED, x_set),
        fp.semaphore_descriptor(X_READY, x_set),
    ]
    # ---- leads ----
    lead_reader = fp.reader_kernel(
        KERNELS["lead_reader"],
        l_set,
        [L_RES, L_GAMMA, L_STATS, L_PARTIALS, L_SSCALER, L_AVG, L_EPS, L_ZERO, S_GATHERED, X_READY, L_GATHERED]
        + [HT, TP_SIZE, B, COLUMNS, SLOT, PIECE, PARTIALS_OFFSET]
        + fp.accessor_args(residual)
        + fp.accessor_args(gamma_rows),
        [
            (
                core,
                [residual.buffer_address(), gamma_rows.buffer_address(), c * HT, xx, xy, c]
                + [gr_read.AVG_SCALER_BITS, gr_read._bits(gr_read.EPS), 0],
            )
            for c, core in enumerate(leads)
        ],
        named={"gathered_value": 1, "gathered_at_arg": 0},
    )
    lead_compute = [
        fp.compute_kernel(
            KERNELS["lead_compute"],
            gr_read._core_set([core]),
            [HT, TP_SIZE, B, COLUMNS, INJECT_LOCAL if c == INJECT_LEAD else COLUMNS]
            + [L_RES, L_GAMMA, L_SSCALER, L_X2, L_SOUT, L_U, L_UKEEP, L_STATS, L_AVG, L_EPS, L_VAR, L_RECIP]
            + [L_PARTIALS, L_ZERO, L_S, L_Q, L_STAGED, L_LR, L_INJ, L_NOUT],
            [(core, [c])],
            fp32_dest=True,
        )
        for c, core in enumerate(leads)
    ]
    gate_noc = [v for g in gates for v in noc[(g.x, g.y)]]

    def lead_writer(c, core):
        inject = c == INJECT_LEAD
        u_phase = [c * HT, *down_rect, 0, 0, 0, 0, 0, 0, 1, 1]
        lr_phase = [c * COLUMNS, *gate_rect, 0, 0, 0, injection.buffer_address(), 1 if inject else 0, 0, 1, 1]
        return fp.writer_kernel(
            KERNELS["lead_writer"],
            gr_read._core_set([core]),
            [L_SOUT, S_STAGING, X_STAGED, L_U, S_U_IN0, HT, D_U_LANDED, L_LR, S_GATE_LR, COLUMNS]
            + [L_INJ if inject else gr_read.NONE_CB, G_LR_LANDED, L_NOUT, S_GATE_NORM, G_NORM_LANDED, PIECE]
            + fp.accessor_args(injection)
            + fp.accessor_args(injection),
            [(core, [xx, xy, c] + u_phase + lr_phase + gate_noc)],
        )

    lead_writers = [lead_writer(c, core) for c, core in enumerate(leads)]
    # ---- down helpers ----
    n_tiles = gr_read._tiles_wide(down_inject)
    down_reader = gr_read._mcast_reader(
        d_set,
        [(down_inject, D_W)],
        [(core, [gr_read._stream(down_inject, 1, FT, w, n_tiles, 0, WEIGHT_BATCH)]) for w, core in enumerate(down)],
        recv_cb=S_U_IN0,
        recv_tiles=FT,
        senders=B,
        sem=D_U_LANDED,
    )
    down_compute = fp.compute_kernel(
        gr_recip_last.DOWN_STREAMS,
        d_set,
        [FT, WEIGHT_BATCH, HT, S_U_IN0, D_W, D_INTERM, D_INTERM, D_INTERM, D_INTERM, D_INTERM, B, 1],
        fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest=True,
    )
    down_writer = fp.writer_kernel(
        KERNELS["piece_writer"],
        d_set,
        [D_INTERM, B, 64, 1024, S_STAGING, X_STAGED],
        [(core, [xx, xy, PARTIALS_OFFSET + w * B * PIECE, PIECE]) for w, core in enumerate(down)],
    )
    # ---- gate helpers ----
    up_tiles = gr_read._tiles_wide(up)
    gate_reader = gr_recip_last._mcast_reader2(
        g_set,
        [(up, G_W)],
        [(core, [gr_read._stream(up, B, PT, j, up_tiles, HT, PT)]) for j, core in enumerate(gates)],
        recv=(S_GATE_LR, PT, B, G_LR_LANDED),
        recv2=(S_GATE_NORM, B, B, G_NORM_LANDED),
        zero_cb=G_ZERO,
        streams_after_recv2=True,
    )
    gate_compute = fp.compute_kernel(
        gr_read.GATE,
        g_set,
        [PT, B, S_GATE_LR, G_W, S_GATE_NORM, G_ZERO, G_UP, G_GATE, G_GATED, G_OUT, PT, G_INTERM],
        fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest=True,
        unpack_to_dest_fp32=(S_GATE_NORM, G_UP, G_GATE),
    )
    gate_writer = gr_read._writer(g_set, [(block, G_OUT)], [(core, [(1, j, 1, 1)]) for j, core in enumerate(gates)])
    fixed = [lead_reader, *lead_compute, *lead_writers, down_reader, down_compute, down_writer]
    fixed += [gate_reader, gate_compute, gate_writer]
    # ---- the exchange core, per rank (halfprog.mesh_program opens its fabric connections) ----
    group = res.group
    xchg_ct = [group.devices, group.code, SLOT, PACKETS, X_STAGED, STAGED_COUNT, X_PACKED, X_READY, B, L_GATHERED]
    xchg_ct += [S_STAGING, S_GATHERED]
    core = ttnn.CoreCoord(*EXCHANGE_CORE)

    def xchg(rank, backward, forward):
        base = [rank, *res.round.args(), *lead_rect, B]
        return [
            fp.reader_kernel(
                KERNELS["gr_xchg"], x_set, xchg_ct, [(core, base + list(backward))], defines=group.defines()
            ),
            fp.writer_kernel(
                KERNELS["gr_xchg"], x_set, xchg_ct, [(core, base + list(forward))], defines=group.defines()
            ),
        ]

    return halfprog.mesh_program(
        group, fixed, cbs, semaphores, exchange_core=EXCHANGE_CORE, exchange_kernels=xchg, link=0
    )


# ---------------------------------------------------------------- the GR read inside gdn_core (QWEN38_GDN_CORE_GR=1)
# The exchange core's staging (halfprog.CoreBuffer): the GR slot, then the u row, the low-rank + normalized rows and
# the block row pieces; the GR cast region on every core (halfprog.CastBuffer): the u row, the gathered slots, the
# low-rank + normalized rows (gdn_in/kernels/xchg.cpp's gr_on sequence).
ROW = 64  # a bf16 row piece (row_pieces.h)
STG_U = SLOT
STG_LN = STG_U + B * HT * ROW
STG_BLOCK = STG_LN + PT * ROW + B * HT * ROW
STG_BYTES = STG_BLOCK + HT * ROW
CAST_U = 0
CAST_GATHERED = B * HT * ROW
CAST_LN = CAST_GATHERED + TP_SIZE * SLOT
CAST_BYTES = CAST_LN + PT * ROW + B * HT * ROW
DOWN_WORKERS, GATE_WORKERS = PT, HT
# the GR phase's CBs on gdn_core's weight workers (beside its own 0-3, 7, 9, 16, 18)
W_IN0, W_W, W_OUT, W_NORM, W_ZERO, W_UP, W_GATE, W_GATED, W_INTERM = 20, 21, 22, 23, 24, 25, 26, 27, 28
WORKER_OFF = {
    "reader": {
        "gr_role": 0,
        "gr_cb": W_W,
        "gr_outer": 1,
        "gr_inner": 1,
        "gr_inner_stride": 0,
        "gr_outer_stride": 0,
        "gr_batch": 1,
    },
    "compute": {
        "gr_role": 0,
        "gr_in0": W_IN0,
        "gr_w": W_W,
        "gr_out": W_OUT,
        "gr_k": FT,
        "gr_kb": WEIGHT_BATCH,
        "gr_branch_k": HT,
        "gr_norm": W_NORM,
        "gr_zero": W_ZERO,
        "gr_up": W_UP,
        "gr_gate": W_GATE,
        "gr_gated": W_GATED,
        "gr_interm": W_INTERM,
    },
    "writer": {
        "gr_role": 0,
        "gr_ln_offset": CAST_LN,
        "gr_in0": W_IN0,
        "gr_out": W_OUT,
        "gr_out_tiles": 1,
        "gr_half": 32,
        "gr_face": 512,
        "gr_flag": 0xFF,
        "gr_flag_value": 0,
        "gr_k": FT,
        "gr_norm": W_NORM,
        "gr_zero": W_ZERO,
        "gr_staged": 0xFF,
    },
}


def xchg_named(staged_sem: int, flag_sem: int) -> dict:
    """gdn_in/kernels/xchg.cpp's named args with the GR head's exchanges on."""

    return {
        "gr_on": 1,
        "gr_staged_sem": staged_sem,
        "gr_flag_sem": flag_sem,
        "gr_slot_bytes": SLOT,
        "gr_packets": PACKETS,
        "gr_u_bytes": B * HT * ROW,
        "gr_ln_bytes": PT * ROW + B * HT * ROW,
        "gr_cast_gathered": CAST_GATHERED,
        "gr_cast_ln": CAST_LN,
        "gr_stg_u": STG_U,
        "gr_stg_ln": STG_LN,
        "gr_stg_block": STG_BLOCK,
    }


def worker_named(role: str, *, flag_sem: int, staged_sem: int) -> dict:
    """The weight workers' named GR args per kernel (role "down", "gate" or "off")."""

    named = {kind: dict(values) for kind, values in WORKER_OFF.items()}
    if role == "down":
        named["reader"].update(gr_role=1, gr_outer=1, gr_inner=FT, gr_inner_stride=PT, gr_batch=WEIGHT_BATCH)
        named["compute"].update(gr_role=1)
        named["writer"].update(
            gr_role=1, gr_out_tiles=B, gr_half=64, gr_face=1024, gr_flag=flag_sem, gr_flag_value=1, gr_staged=staged_sem
        )
    elif role == "gate":
        named["reader"].update(gr_role=2, gr_outer=B, gr_inner=PT, gr_inner_stride=FT, gr_outer_stride=HT, gr_batch=PT)
        named["compute"].update(gr_role=2, gr_k=PT)
        named["writer"].update(gr_role=2, gr_out_tiles=1, gr_flag=flag_sem, gr_flag_value=3, gr_staged=staged_sem)
    elif role != "off":
        raise ValueError(f"unknown GR worker role {role!r}")
    return named


def worker_cbs(down_set, gate_set, down_inject, up) -> list:
    """The GR phase's CBs on the down and gate workers."""

    BF16, FP32, T16, T32 = gr_read.BF16, gr_read.FP32, gr_read.TILE_BF16, gr_read.TILE_FP32
    cb = fp.cb_descriptor
    return [
        cb(W_IN0, BF16, T16, FT, down_set),
        gr_read._weight_cb(W_W, down_inject, FT, down_set),
        cb(W_OUT, FP32, T32, B, down_set),
        cb(W_IN0, BF16, T16, PT, gate_set),
        gr_read._weight_cb(W_W, up, B * PT, gate_set),
        cb(W_OUT, BF16, T16, 1, gate_set),
        cb(W_NORM, BF16, T16, B, gate_set),
        cb(W_ZERO, BF16, T16, 1, gate_set),
        cb(W_UP, BF16, T16, B, gate_set),
        cb(W_GATE, BF16, T16, B, gate_set),
        cb(W_GATED, BF16, T16, B, gate_set),
        cb(W_INTERM, FP32, T32, B, gate_set),
    ]


def worker_runtime(role: str, index: int, weight, staging_addr: int, cast_addr: int) -> tuple[list, list]:
    """(reader extra words 8-9, writer extra words 12-15) of one weight worker."""

    if role == "down":
        return [weight.buffer_address(), index], [cast_addr, staging_addr, PARTIALS_OFFSET + index * B * PIECE, index]
    if role == "gate":
        return [weight.buffer_address(), index], [cast_addr, staging_addr, STG_BLOCK + index * ROW, index]
    return [0, 0], [0, 0, 0, 0]


def leads_parts(
    leads, xchg_noc, residual, gamma_rows, injection, *, staging_addr, cast_addr, ready_sem, flag_sem, staged_sem
):
    """The four leads' kernels and CBs inside gdn_core: ``(kernels, cbs)``."""

    BF16, FP32, T16, T32 = gr_read.BF16, gr_read.FP32, gr_read.TILE_BF16, gr_read.TILE_FP32
    cb = fp.cb_descriptor
    l_set = gr_read._core_set([ttnn.CoreCoord(*c) for c in leads])
    cbs = [
        cb(L_RES, BF16, T16, HT, l_set),
        cb(L_GAMMA, FP32, T32, HT, l_set),
        cb(L_SSCALER, FP32, T32, 1, l_set),
        cb(L_X2, FP32, T32, HT, l_set),
        cb(L_SOUT, BF16, T16, 1, l_set),
        cb(L_U, BF16, T16, HT, l_set),
        cb(L_UKEEP, BF16, T16, HT, l_set),
        cb(L_STATS, BF16, T16, B * TP_SIZE, l_set),
        cb(L_AVG, BF16, T16, 1, l_set),
        cb(L_EPS, BF16, T16, 1, l_set),
        cb(L_VAR, FP32, T32, 1, l_set),
        cb(L_RECIP, FP32, T32, B, l_set),
        cb(L_PARTIALS, FP32, T32, COLUMNS * B * TP_SIZE, l_set),
        cb(L_ZERO, FP32, T32, 1, l_set),
        cb(L_S, FP32, T32, B, l_set),
        cb(L_Q, FP32, T32, B, l_set),
        cb(L_STAGED, BF16, T16, COLUMNS, l_set),
        cb(L_LR, BF16, T16, COLUMNS, l_set),
        cb(L_INJ, BF16, T16, 1, l_set),
        cb(L_NOUT, BF16, T16, HT, l_set),
    ]
    xx, xy = xchg_noc
    reader = fp.reader_kernel(
        KERNELS["lead_reader"],
        l_set,
        [L_RES, L_GAMMA, L_STATS, L_PARTIALS, L_SSCALER, L_AVG, L_EPS, L_ZERO, L_RES, ready_sem, flag_sem]
        + [HT, TP_SIZE, B, COLUMNS, SLOT, PIECE, PARTIALS_OFFSET]
        + fp.accessor_args(residual)
        + fp.accessor_args(gamma_rows),
        [
            (
                ttnn.CoreCoord(*core),
                [residual.buffer_address(), gamma_rows.buffer_address(), c * HT, xx, xy, c]
                + [gr_read.AVG_SCALER_BITS, gr_read._bits(gr_read.EPS), cast_addr + CAST_GATHERED],
            )
            for c, core in enumerate(leads)
        ],
        named={"gathered_value": 2, "gathered_at_arg": 1},
    )
    kernels = [reader]
    for c, core in enumerate(leads):
        one = gr_read._core_set([ttnn.CoreCoord(*core)])
        inject = c == INJECT_LEAD
        kernels.append(
            fp.compute_kernel(
                KERNELS["lead_compute"],
                one,
                [HT, TP_SIZE, B, COLUMNS, INJECT_LOCAL if inject else COLUMNS]
                + [L_RES, L_GAMMA, L_SSCALER, L_X2, L_SOUT, L_U, L_UKEEP, L_STATS, L_AVG, L_EPS, L_VAR, L_RECIP]
                + [L_PARTIALS, L_ZERO, L_S, L_Q, L_STAGED, L_LR, L_INJ, L_NOUT],
                [(ttnn.CoreCoord(*core), [c])],
                fp32_dest=True,
            )
        )
        kernels.append(
            fp.writer_kernel(
                KERNELS["lead_writer_rows"],
                one,
                [L_SOUT, L_U, L_LR, L_INJ if inject else gr_read.NONE_CB, L_NOUT, HT, COLUMNS, staged_sem, PIECE]
                + [STG_U, STG_LN, PT]
                + fp.accessor_args(injection),
                [(ttnn.CoreCoord(*core), [xx, xy, c, staging_addr, injection.buffer_address()])],
            )
        )
    return kernels, cbs


def read_head(residual, gamma_rows, down_inject, up):
    """One GR read (rows == 1) -> ``(block [1,1,1,640], injection [1,1,1,4])``."""

    gr_read._expect(residual, (1, B, 1, gr_read.LOCAL_HIDDEN), gr_read.BF16, "GR residual (the head takes one row)")
    gr_read._expect(gamma_rows, (1, B, fp.TILE, gr_read.LOCAL_HIDDEN), gr_read.FP32, "GR norm_scale rows")
    gr_read._expect_weight(down_inject, (1, 1, gr_read.FLAT_WIDTH, gr_read.PARTIAL_WIDTH), "GR down_inject")
    gr_read._expect_weight(up, (1, 1, gr_read.PARTIAL_WIDTH, gr_read.FLAT_WIDTH), "GR up")
    mesh = residual.device()
    res = resources(mesh)
    block = fp.allocate((1, 1, 1, gr_read.LOCAL_HIDDEN), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    injection = fp.allocate((1, 1, 1, B), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    meta = fp.program_meta(NAME, "read", outputs=((block, 3), (injection, None)))
    io = [residual, gamma_rows, down_inject, up, res.round.land, block, injection]
    fp.run_program(io, program(residual, gamma_rows, down_inject, up, block, injection, res), meta=meta)
    return block, injection


def gr_head(module, residual, prefetch=None):
    """The module-level read: the head for one row, ``gr_recip_last``'s read otherwise (lanes, verify rows)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState

    if gr_read.residual_rows(residual) != 1:
        return gr_recip_last.gr_read_recip_last(module, residual)
    module.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gamma_rows = module.weights.norm_scale_rows
    if gamma_rows is None:
        raise RuntimeError("the GR head needs weights.norm_scale_rows (gamma/4 repeated over the tile rows)")
    block, injection = read_head(residual, gamma_rows, module.weights.down_inject, module.weights.up)
    module.mesh_contract.validate_tensor(block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    module.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
    return block, Qwen38TTNNGatedResidualState(residual=residual, injection=injection)


register(
    FusedKernel(
        name=NAME,
        replaces="gr_recip_last's two programs per read and their two gr_fold rounds as ONE program with ONE in-kernel "
        "round (the rsqrt applied after the gather), the gate helpers' up stream started late; rows == 1, "
        "opt-in, tier 2",
        tolerance=COMPONENT,
        fused=gr_head,
        composed=gr_recip_last.gr_read_recip_last,
        gate=None,
    )
)
