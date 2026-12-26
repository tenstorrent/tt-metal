# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step``: one GDN decode step from the fused projection to the gated output, one program per layer.

Covers the conv ring slot write, the z/a/b slices, conv + SiLU, the head split, the decay and write gates, both l2
norms, the fp32 delta-rule state update, the read-out, the gated RMSNorm and the sigmoid gate. One core per (lane,
value head, column block) item: with ``SPLIT`` blocks a core owns 32 value columns of the head's state (4 of its 16
fp32 tiles), which update without exchange; the head's cores swap their o tiles for the gated RMSNorm and each writes
its own output columns. The state stays fp32 in DRAM and is updated in place. The 1-row body runs it at rows = 1 and the
batched-lanes body (``_forward_decode_lanes_fused`` in ttnn/gdn.py) at rows = B, lane u = state slot u and ring row u.
Rounding follows tt/gdn.py (the oracle), not the chain, so the tolerance class is COMPONENT; ``reference_step`` is the
kernel's arithmetic in torch.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

import ttnn

from ...contracts import TP_SIZE
from .. import gr_read, halfprog, started
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gdn_step"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")
# the slice forms (one row) run the conv's SiLU on tile rows 0..3 and sigmoid(z) on its lane-order vector only ("0":
# the whole tiles)
ROW_SFPU_ENV = "QWEN38_GDN_STEP_ROW_SFPU"

VALUE_HEADS, QK_HEADS_TOTAL = 48, 16
HEADS = VALUE_HEADS // TP_SIZE  # value heads per device
QK_HEADS = QK_HEADS_TOTAL // TP_SIZE  # key heads per device
QK_REPEAT = HEADS // QK_HEADS
HEAD_DIM = 128
QK_WIDTH = QK_HEADS * HEAD_DIM
VALUE_WIDTH = HEADS * HEAD_DIM
QKV_WIDTH = 2 * QK_WIDTH + VALUE_WIDTH
A_COLUMN = QKV_WIDTH + VALUE_WIDTH
B_COLUMN = A_COLUMN + fp.TILE
PROJECTION_WIDTH = B_COLUMN + fp.TILE
# tile ids of one head's inputs in the [q|k|v|z|a|b] projection tile row
K_TILE0 = QK_WIDTH // fp.TILE
V_TILE0 = 2 * QK_WIDTH // fp.TILE
Z_TILE0 = QKV_WIDTH // fp.TILE
A_TILE = A_COLUMN // fp.TILE
B_TILE = B_COLUMN // fp.TILE
STATE_TILES = 16
EPS = 1.0e-6

# State column blocks per value head: 4 = one 32-column block per core (B x 48 items), 1 = the whole head per core.
SPLIT = 4

BF16, FP32 = ttnn.bfloat16, ttnn.float32
CB_SNEW, CB_OUTS, CB_OROWS, CB_OBF = 24, 25, 29, 31
CB_QK, CB_V, CB_QKOWN = 11, 28, 30
CB_GS, CB_QS, CB_RS = 18, 19, 27
CB_SCALER, CB_PART, CB_OPART, CB_RECV = 9, 13, 15, 16
# slice-order state (SFPU recurrence): per layer and lane 192 pages of 1024 fp32; CB_VP / CB_OP reuse the FPU form's
# SDEC / SDECC (v and o in SFPU lane order)
SLICE_ROWS, SLICE_WORDS = 192, 1024
CB_VP, CB_OP = 20, 21
CB_ZW, CB_ZSIG = 17, 23  # the slice form's row tail: z / w in lane order (reader -> compute), sigmoid(z)
NO_QK_TILE = 8
CB_STAMP = 40  # unit stage stamps (kernels/unit_stamps.h), only with parts(stamps=...)
# program semaphores of the standalone program: the o exchange, the q/k exchange (a fused program passes its own ids)
SEM_O, SEM_QK, SEM_READY = 0, 1, 2
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22)


def cb_table(vbt: int, share_qk: bool = False) -> tuple[tuple[int, object, int], ...]:
    """The plain CBs (index, dtype, pages) for ``vbt`` state column tiles per item; indices match the three kernels.
    ``share_qk``: the item convolves at most one q/k tile and the writer assembles the key head's eight."""

    nt = (1 if share_qk else 2 * (HEAD_DIM // fp.TILE)) + vbt  # conv tiles per item: own q/k (or all 8), v tiles
    st = (HEAD_DIM // fp.TILE) * vbt  # state tiles per item
    return (
        (0, BF16, nt),  # P: the projection's q|k|v tiles
        (1, BF16, 3 * nt),  # S: the three older slots per tile
        (2, BF16, 4 * nt),  # T: the four taps per tile (row 0)
        (3, BF16, vbt),  # Z: the item's columns
        (4, BF16, 2),  # AB: the a and b tiles (reader only: the gates are computed there)
        (5, FP32, 2),  # DTNA: dt_bias / neg_exp_A tiles (reader only)
        (6, BF16, 4),  # W: the norm weight
        (7, FP32, st),  # STATE
        (8, BF16, 1),  # MASK
        (CB_SCALER, FP32, 1),  # SCALER: 1.0 for the per-row sums of squares (writer-built)
        (10, BF16, 4),  # CONVSUM
        (CB_QK, BF16, 8),  # QK: the key head's raw q and k tiles after conv + SiLU (writer -> compute)
        (12, BF16, 4),  # SQ / NRMW
        (
            CB_PART,
            FP32,
            1 if share_qk else 8,
        ),  # PART: per-row sums of squares of the item's q/k tiles (compute -> writer)
        (14, BF16, 4),  # NRM
        (CB_OPART, FP32, vbt),  # OPART: per-row sums of squares of the item's o tiles (compute -> writer)
        (CB_RECV, FP32, 1),  # RECV: the q/k and o partial sums landing from the peers (16 B slots)
        (17, FP32, 4),  # KCOL
        (CB_GS, FP32, 1),  # GS: beta, decay (reader -> compute)
        (CB_QS, FP32, 1),  # QS: rk, rq / sqrt(128) (writer -> compute)
        (20, FP32, st),  # SDEC
        (21, FP32, st),  # SDECC
        (22, FP32, 4),  # VREAD / SIG
        (23, FP32, 4),  # DELTAB
        (26, BF16, vbt),  # OUTG: the item's gated columns
        (CB_RS, FP32, 1),  # RS: the gated norm's reciprocal RMS (writer -> compute)
        (CB_V, BF16, vbt),  # V: the item's v tiles after conv + SiLU
        (29, BF16, 4),  # OROWS: the head's four o tiles (writer -> compute)
        (CB_QKOWN, BF16, 1 if share_qk else 8),  # QKOWN: the item's convolved q/k tiles (compute -> writer)
        (31, BF16, vbt),  # OBF: the item's o tiles (compute -> writer)
    )


def row_tail(recurrent, rows: int = 1) -> bool:
    """Whether ``parts`` runs the row tail (slice-order state, one DST section) for this state."""

    slice_state = (
        tuple(recurrent.shape) == (rows, 1, SLICE_ROWS, SLICE_WORDS) and recurrent.layout == ttnn.ROW_MAJOR_LAYOUT
    )
    return slice_state and os.environ.get("QWEN38_GDN_SLICE_SECTIONS") != "3"


def split_for(rows: int, cores: int) -> int:
    """``SPLIT`` blocks per head when every (lane, head, block) item gets its own core, else the whole head."""

    return SPLIT if rows * HEADS * SPLIT <= cores else 1


def items_of(rows: int, split: int) -> list[tuple[int, int, int]]:
    """(lane, head, block) items, a head's blocks adjacent."""

    return [(lane, head, block) for lane in range(rows) for head in range(HEADS) for block in range(split)]


def state_pages(lane: int, head: int, block: int, vbt: int) -> list[int]:
    """The item's state tile pages of ``[rows, 12, 128, 128]`` fp32, key-row tile major (CB position kt * vbt + c)."""

    base = (lane * HEADS + head) * STATE_TILES
    return [base + kt * 4 + block * vbt + c for kt in range(4) for c in range(vbt)]


def own_qk_tile(head: int, block: int, split: int) -> int:
    """With the four-block split the key head's eight q/k tiles are convolved once each: q tile c by (head % 3 == 0,
    block c), k tile c by (head % 3 == 1, block c); position 0..7 of the head's q|k tiles, NO_QK_TILE for the rest."""

    if split == 1:
        return NO_QK_TILE
    t = (head % (HEADS // QK_HEADS)) * 4 + block
    return t if t < 8 else NO_QK_TILE


def conv_pages(head: int, block: int, vbt: int, share_qk: bool = False) -> list[int]:
    """The item's q|k|v tile columns of the projection and ring slots it convolves: the key head's q and k (all eight,
    or with ``share_qk`` only its own tile), then its v block."""

    qk_head = head // (HEADS // QK_HEADS)
    q = [qk_head * 4 + c for c in range(4)]
    k = [QK_HEADS * 4 + qk_head * 4 + c for c in range(4)]
    v = [2 * QK_HEADS * 4 + head * 4 + block * vbt + c for c in range(vbt)]
    if share_qk:
        own = own_qk_tile(head, block, SPLIT)
        return ([] if own == NO_QK_TILE else [(q + k)[own]]) + v
    return q + k + v


def writes_newest(lane: int, head: int, block: int, vbt: int, position: int, share_qk: bool = False) -> bool:
    """Whether the item writes conv tile ``position`` (of ``conv_pages``) to the newest ring slot (whole tiles, so
    lane 0's items only): q tile c by the key head's first value head, k tile c by its second, each by the block
    holding column tile c; v by its owner. With ``share_qk`` every tile an item convolves is one it owns."""

    group = HEADS // QK_HEADS
    if lane != 0:
        return False
    if share_qk or position >= 8:
        return True
    return head % group == position // 4 and (position % 4) // vbt == block


def run(projected, older, newest, taps, constants, norm, recurrent, out, *, split: int | None = None):
    """The program on explicit tensors (see ``parts``); lane rows, and every row count of a mesh other than 4 chips, run
    one core per value head (``head_items``) unless ``split`` is given."""

    if TP_SIZE != 4 or (split is None and fp.rows_of(projected) > 1):
        from . import head_items

        return head_items.run(projected, older, newest, taps, constants, norm, recurrent, out)
    kernels, cbs, semaphores, io = parts(projected, older, newest, taps, constants, norm, recurrent, out, split=split)
    fp.run_program([*io, out], fp.program_descriptor(kernels, cbs, semaphores=semaphores))


def parts(
    projected,
    older,
    newest,
    taps,
    constants,
    norm,
    recurrent,
    out,
    *,
    split: int | None = None,
    cores: list | None = None,
    in_ready_semaphore: int | None = None,
    post: tuple[int, int, int] | None = None,
    ready: tuple[int, int, int] | None = None,
    semaphores: tuple[int, int, int] = (SEM_O, SEM_QK, SEM_READY),
    stamps: tuple[int, object] | None = None,
    gated_box: int = 0,
):
    """The program on explicit tensors (local shapes, one tile row): ``projected`` [1,1,rows,4160] bf16;
    ``older`` the three older ring slots and ``newest`` the slot this token lands in, [1,1,rows,2560] bf16;
    ``taps`` 4 x [1,1,1,2560] bf16; ``constants`` from ``constant_tiles``; ``norm`` [1,1,1,128] bf16;
    ``recurrent`` [rows,12,128,128] fp32 (updated in place); ``out`` [1,1,rows,1536] bf16 (any memory layout the
    TensorAccessor addresses). ``split`` overrides ``split_for``.

    Returns (kernels, cbs, semaphores, io tensors) so a fused half program can embed the step as its units phase:
    ``cores`` = the (x, y) cores of the items (one item per core, in item order; cores past the items get none;
    default: the grid's first cores),
    ``in_ready_semaphore`` = a program semaphore the reader waits to reach 1 before its first projection read,
    ``post`` = (semaphore id, noc x, noc y): the writer adds 1 there after its last output write; ``ready`` = (id, x,
    y): the reader adds 1 there at start (the half program's multicast handshake); ``semaphores`` = the program
    semaphore ids of the o exchange, the q/k exchange and the peers-started handshake on the item cores; ``stamps`` =
    (address of a halfprog.Stamps tensor, core -> its row): the item cores write their stage stamps there;
    ``gated_box`` = an L1 address on the ``post`` core: the row tail writes the gated row there, packed 64 B per tile,
    instead of to ``out`` (one row; see ``row_tail``)."""

    rows = fp.rows_of(projected)
    if fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"gdn_step projection width must be {PROJECTION_WIDTH}, got {projected.shape[-1]}")
    # the SFPU slice-order state ([rows, 1, 192, 1024] fp32 row major, gdn_sfpu_rows.to_sfpu_layout): the recurrence
    # runs on the SFPU with the state in DST (column blocks only)
    slice_state = (
        tuple(recurrent.shape) == (rows, 1, SLICE_ROWS, SLICE_WORDS) and recurrent.layout == ttnn.ROW_MAJOR_LAYOUT
    )
    # one DST section (full-sync DST) for the slice form's step: QWEN38_GDN_SLICE_SECTIONS=3 keeps the three sections
    slice_mode = (1 if os.environ.get("QWEN38_GDN_SLICE_SECTIONS") == "3" else 2) if slice_state else 0
    soft_gates = int(os.environ.get("QWEN38_GDN_SOFT_GATES", "0")) if slice_mode == 2 else 0  # debug probes
    row_sfpu = slice_mode != 0 and rows == 1 and os.environ.get(ROW_SFPU_ENV, "1") != "0"
    if slice_state and recurrent.dtype != FP32:
        raise ValueError(f"gdn_step slice-order state must be fp32, got {recurrent.dtype}")
    got = tuple(recurrent.shape)  # the lane axis may exceed rows: lane u is addressed from u alone
    if not slice_state and (
        len(got) != 4 or got[0] < rows or got[1:] != (HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32
    ):
        raise ValueError(
            f"gdn_step state must be [>= {rows}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}"
        )
    if len(older) != 3 or len(taps) != 4:
        raise ValueError("gdn_step takes three older ring slots and four taps")
    mesh = projected.device()
    grid = mesh.compute_with_storage_grid_size()
    split = split_for(rows, grid.x * grid.y) if split is None else int(split)
    if split not in (1, SPLIT):
        raise ValueError(f"gdn_step split is 1 or {SPLIT}, got {split}")
    if slice_state and split != SPLIT:
        raise ValueError(f"gdn_step's slice-order state needs split {SPLIT}, got {split}")
    vbt = 4 // split
    items = items_of(rows, split)
    if cores is None:
        work = fp.split_work(len(items), mesh)
        cores = fp.core_rectangle(work, mesh)
    else:
        if len(cores) < len(items):
            raise ValueError(f"gdn_step places one item per core: {len(items)} items, {len(cores)} cores")
        # cores past the items run the kernels with no item (they still raise `ready` and post on completion)
        work = [
            fp.CoreWork(ttnn.CoreCoord(*c), min(i, len(items)), 1 if i < len(items) else 0) for i, c in enumerate(cores)
        ]
        cores = halfprog.core_set(cores)  # merged into rectangles: program setup is paid per rectangle
    share_qk = split > 1
    peers_of, group_of = {}, {}
    if split > 1:
        # the o exchange needs one item per core; the peers' NoC coordinates come from the mesh (not linear)
        if sum(w.count for w in work) != len(items) or any(w.count > 1 for w in work):
            raise RuntimeError(f"gdn_step split {split} places one item per core; {len(items)} items got {len(work)}")
        noc = gr_read.noc_map(mesh)
        core_of = {item: w.core for item, w in zip(items, [w for w in work if w.count])}
        for lane, head, block in items:
            peers_of[(lane, head, block)] = [
                value
                for other in range(split)
                if other != block
                for value in noc[(core_of[(lane, head, other)].x, core_of[(lane, head, other)].y)]
            ]
            # the q/k exchange: the other eleven items of the lane's key head
            group = HEADS // QK_HEADS
            group_of[(lane, head, block)] = [
                value
                for other_head in range(head // group * group, head // group * group + group)
                for other in range(split)
                if (other_head, other) != (head, block)
                for value in noc[(core_of[(lane, other_head, other)].x, core_of[(lane, other_head, other)].y)]
            ]

    def quads(w):
        return [
            value
            for lane, head, block in items[w.start : w.start + w.count]
            for value in (lane, head, block, own_qk_tile(head, block, split))
        ]

    def writer_args(w):
        return [
            value
            for item in items[w.start : w.start + w.count]
            for value in (
                *item,
                own_qk_tile(item[1], item[2], split),
                *peers_of.get(item, ()),
                *group_of.get(item, ()),
            )
        ]

    def block_owns(w):
        return [
            value
            for _, head, block in items[w.start : w.start + w.count]
            for value in (block, own_qk_tile(head, block, split))
        ]

    reader_cta = [rows, vbt, int(share_qk)]
    for tensor in (projected, *older, *taps, constants, norm, recurrent, newest):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        *(t.buffer_address() for t in older),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
        newest.buffer_address(),
    ]
    writer_cta = [rows, vbt, int(share_qk), *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    # the peers-started handshake (kernels/started.h): one key per program and core set, 11 raisers per waiter
    started_addr, calls_addr = (
        started.started_globals(mesh, ("gdn_step", tuple((w.core.x, w.core.y) for w in work)), cores)
        if share_qk
        else (0, 0)
    )
    writer_addrs = [recurrent.buffer_address(), out.buffer_address(), started_addr, calls_addr]
    defines = [("INP_FLOAT32", "1")]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in cb_table(vbt, share_qk)
    ]
    # the new state is read back by the compute (CB_SNEW) and drained by the writer (CB_OUTS): one allocation
    cbs.append(
        ttnn.CBDescriptor(
            total_size=4 * vbt * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEW, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )

    if gated_box and not (slice_mode == 2 and rows == 1 and post is not None):
        raise ValueError("gdn_step's packed gated row needs the row tail, one row and a post core")
    no_semaphore = 0xFF
    stamp_cb = no_semaphore
    stamp_args = {}
    if stamps is not None:
        stamp_cb = CB_STAMP
        cbs.append(fp.cb_descriptor(CB_STAMP, BF16, 64, 2, cores))
        stamp_args = {(w.core.x, w.core.y): [stamps[0], stamps[1]((w.core.x, w.core.y))] for w in work}
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, w.count, *quads(w)]) for w in work],
        named={
            "slice_state": slice_mode,
            "soft_gates": soft_gates,
            "stamp_cb": stamp_cb,
            "in_ready_semaphore": no_semaphore if in_ready_semaphore is None else in_ready_semaphore,
            **dict(zip(("ready_semaphore", "ready_x", "ready_y"), ready or (no_semaphore, 0, 0))),
        },
    )
    post_semaphore, post_x, post_y = (no_semaphore, 0, 0) if post is None else post
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *writer_args(w), *stamp_args.get((w.core.x, w.core.y), [])]) for w in work],
        defines=defines,
        named={
            "slice_state": slice_mode,
            "stamp_cb": stamp_cb,
            "post_semaphore": post_semaphore,
            "post_x": post_x,
            "post_y": post_y,
            "gated_box": gated_box,
            "o_semaphore": semaphores[0],
            "qk_semaphore": semaphores[1],
        },
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [vbt, int(share_qk)],
        [(w.core, [w.count, *block_owns(w)]) for w in work],
        defines=defines,
        named={
            "slice_state": slice_mode,
            "soft_gates": soft_gates,
            "silu_iterations": 2 if row_sfpu else 0,
            "zsig_row": int(row_sfpu and slice_mode == 2),
        },
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        dst_full_sync=slice_mode == 2,
        # the slice form also copies z / w, v and sigmoid(z) in lane order exactly (no TF32 truncation through srcA)
        unpack_to_dest_fp32=FP32_COPY_CBS + ((CB_ZW, CB_VP, CB_ZSIG) if slice_mode else ()),
    )
    io = [projected, *older, *taps, constants, norm, recurrent, newest]
    return [reader, writer, compute], cbs, [fp.semaphore_descriptor(i, cores) for i in semaphores], io


def constant_tiles(mesh, dt_bias, neg_exp_A):
    """Per device ``[1, 2*HEADS, 32, 32]`` fp32: tiles 0..HEADS-1 = dt_bias[h], HEADS..2*HEADS-1 = neg_exp_A[h], each
    filling a tile.

    Full tiles keep the fp32 constants exact on the SFPU path (a broadcast through the source registers would
    truncate them to 19 bits)."""

    def per_device(tensor):
        return [ttnn.to_torch(local).float().reshape(-1)[:HEADS] for local in ttnn.get_device_tensors(tensor)]

    host = torch.stack(
        [
            torch.cat(
                [
                    dt.view(HEADS, 1, 1).expand(HEADS, fp.TILE, fp.TILE),
                    na.view(HEADS, 1, 1).expand(HEADS, fp.TILE, fp.TILE),
                ]
            )
            for dt, na in zip(per_device(dt_bias), per_device(neg_exp_A))
        ]
    ).contiguous()
    return ttnn.from_torch(
        host,
        dtype=FP32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
    )


def _constants(gdn):
    tiles = getattr(gdn, "_fused_gdn_step_constants", None)
    if tiles is None:
        tiles = constant_tiles(gdn.mesh_device, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
        gdn._fused_gdn_step_constants = tiles
    return tiles


def gdn_step(gdn, projected, window, state):
    """The fused step at the chain site: ``projected`` from ``_project`` (one row) or ``_project_lanes_unsplit`` (B
    lane rows), ``window`` the conv ring (oldest first, the last slot receives this token), ``state`` the layer's GDN
    state at the same rows; returns the gated output in the out-projection's activation layout and updates
    ``state.recurrent`` and the newest slot in place."""

    rows = fp.rows_of(projected)
    out = fp.allocate(
        (1, 1, rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, gdn.out_proj_act_memory_config
    )
    run(
        projected, window[:3], window[3], gdn.weights.conv_taps, _constants(gdn), gdn.weights.norm, state.recurrent, out
    )
    if not fp.is_pinned(projected):
        ttnn.deallocate(projected)
    return out


def admits(gdn, projected, window, state) -> bool:
    """The fused step's input contract for one call, as ``run`` asserts it: ``projected`` one row tile of the
    projection width, four ring slots, and the fp32 recurrent state with one lane per row. Host fakes whose padded
    shape is their logical shape fail it and take the composed chain (``registry.resolve_admitted``)."""

    if not (fp.is_row_tile(projected) and fp.is_tile_width(projected, PROJECTION_WIDTH)):
        return False
    try:
        slots = len(window)
    except TypeError:
        return False
    recurrent = getattr(state, "recurrent", None)
    return (
        slots == 4
        and recurrent is not None
        and len(recurrent.shape) == 4
        and (
            (recurrent.shape[0] >= projected.shape[-2] and tuple(recurrent.shape)[1:] == (HEADS, HEAD_DIM, HEAD_DIM))
            or (projected.shape[-2] == 1 and tuple(recurrent.shape) == (1, 1, SLICE_ROWS, SLICE_WORDS))
        )
        and recurrent.dtype == FP32
    )


def gdn_step_composed(gdn, projected, window, state):
    """The chain from the projection to the gated output (ttnn/gdn.py)."""

    z, a, b = gdn._split_projection(projected, window[3])
    conv = gdn._causal_conv_decode(window)
    q, k, v, beta, log_decay, producers = gdn._make_recurrent_inputs(conv, a, b)
    return gdn._gate(gdn._recurrent_decode(q, k, v, beta, log_decay, producers, state), z)


def reference_step(projected, older, taps, dt_bias, neg_exp_A, norm, state):
    """tt/gdn.py's arithmetic per lane on host tensors: ``projected`` [rows, PROJECTION_WIDTH] bf16, ``older`` 3 x
    [rows, QKV_WIDTH] bf16 (oldest first), ``taps`` 4 x [QKV_WIDTH] bf16, ``dt_bias`` / ``neg_exp_A`` [HEADS] fp32,
    ``norm`` [128] bf16, ``state`` [rows, HEADS, 128, 128] fp32.  Returns (new_state fp32, gated [rows, VALUE_WIDTH]
    bf16, conv [rows, QKV_WIDTH] bf16, o [rows, HEADS, 128] bf16, beta [rows, HEADS] bf16, decay [rows, HEADS]
    fp32)."""

    from models.demos.blackhole.qwen38_flash_next.reference import gated_delta_recurrent

    rows = projected.shape[0]
    window = [*older, projected[:, :QKV_WIDTH]]
    conv = sum(w.float() * t.float() for w, t in zip(window, taps)).to(torch.bfloat16)
    conv = F.silu(conv)
    q = conv[:, :QK_WIDTH].reshape(rows, 1, QK_HEADS, HEAD_DIM).repeat_interleave(QK_REPEAT, dim=2)
    k = conv[:, QK_WIDTH : 2 * QK_WIDTH].reshape(rows, 1, QK_HEADS, HEAD_DIM).repeat_interleave(QK_REPEAT, dim=2)
    v = conv[:, 2 * QK_WIDTH :].reshape(rows, 1, HEADS, HEAD_DIM)
    z = projected[:, QKV_WIDTH:A_COLUMN].reshape(rows, 1, HEADS, HEAD_DIM)
    a = projected[:, A_COLUMN : A_COLUMN + HEADS].reshape(rows, 1, HEADS)
    b = projected[:, B_COLUMN : B_COLUMN + HEADS].reshape(rows, 1, HEADS)
    beta = b.sigmoid()
    log_decay = neg_exp_A.float() * F.softplus(a.float() + dt_bias.float())
    output, new_state = gated_delta_recurrent(q, k, v, log_decay, beta, state, l2_normalize_qk=True)
    normalized = output.float() * torch.rsqrt(output.float().square().mean(dim=-1, keepdim=True) + EPS)
    normalized = norm * normalized.to(output.dtype)
    gated = (normalized * torch.sigmoid(z.float())).to(output.dtype)
    return (
        new_state,
        gated.reshape(rows, VALUE_WIDTH),
        conv,
        output.reshape(rows, HEADS, HEAD_DIM),
        beta[:, 0],
        log_decay[:, 0].exp(),
    )


register(
    FusedKernel(
        name=NAME,
        replaces="GDN decode programs 4-52: ring-slot slice, z/a/b slices, conv + SiLU, head split, gates, l2 norms, "
        "fp32 delta-rule update, read-out, gated RMSNorm, sigmoid gate (49 programs per layer); the same programs of "
        "the batched-lanes body on B rows (one item per (lane, value head, column block))",
        tolerance=COMPONENT,
        fused=gdn_step,
        composed=gdn_step_composed,
        admits=admits,
        component_proof="the fused step's state and gated output against the CPU oracle on real inputs",
        # the audit capture holds no GDN recurrent state; checked by the real-input step probe against the oracle
        gate=None,
    )
)
