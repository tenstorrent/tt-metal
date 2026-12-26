# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step`` with one core per (lane, value head) item: the whole head's state on one core, in tile order.

The 8-chip step (with its conv, block and lane splits) and the batched-lane rows of every mesh; the one-row step of the
4-chip mesh is the column-block program of the package (``gdn_step.parts``). Lane u is addressed from u alone, so the
state may hold more lanes than ``projected`` has rows."""

from __future__ import annotations

import sys

import ttnn

from .. import program as fp
from . import (
    A_TILE,
    B_TILE,
    BF16,
    FP32,
    HEAD_DIM,
    HEADS,
    K_TILE0,
    NAME,
    PROJECTION_WIDTH,
    STATE_TILES,
    V_TILE0,
    Z_TILE0,
)

READER = fp.kernel_source(NAME, "reader_head.cpp")
WRITER = fp.kernel_source(NAME, "writer_head.cpp")
COMPUTE = fp.kernel_source(NAME, "compute_head.cpp")

# (index, dtype, pages); indices must match the three kernels
CBS = (
    (0, BF16, 12),
    (1, BF16, 36),
    (2, BF16, 48),
    (3, BF16, 4),
    (4, BF16, 2),
    (5, FP32, 2),
    (6, BF16, 4),
    (7, FP32, 16),
    (8, BF16, 1),
    (9, FP32, 2),
    (10, BF16, 4),
    (11, BF16, 12),
    (12, BF16, 4),
    (13, BF16, 2),
    (14, BF16, 4),
    (15, FP32, 4),
    (16, FP32, 4),
    (17, FP32, 4),
    (18, FP32, 1),
    (19, FP32, 1),
    (20, FP32, 16),
    (21, FP32, 16),
    (22, FP32, 4),
    (23, FP32, 4),
    (26, BF16, 4),
    (27, FP32, 1),
)
CB_SNEW, CB_OUTS = 24, 25
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22)


def run(projected, older, newest, taps, constants, norm, recurrent, out):
    """The program on explicit tensors (local shapes, one tile row): ``projected`` [1,1,rows,PROJECTION_WIDTH] bf16;
    ``older`` the three older ring slots and ``newest`` the slot this token lands in, [1,1,rows,QKV_WIDTH] bf16;
    ``taps`` 4 x [1,1,1,QKV_WIDTH] bf16; ``constants`` from ``constant_tiles``; ``norm`` [1,1,1,128] bf16;
    ``recurrent`` [rows,HEADS,128,128] fp32 (updated in place); ``out`` [1,1,rows,VALUE_WIDTH] bf16 (any memory
    layout the TensorAccessor addresses)."""

    rows = fp.rows_of(projected)
    if fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"gdn_step projection width must be {PROJECTION_WIDTH}, got {projected.shape[-1]}")
    got = tuple(recurrent.shape)  # the lane axis may exceed rows: lane u is addressed from u alone
    if len(got) != 4 or got[0] < rows or got[1:] != (HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(
            f"gdn_step state must be [>= {rows}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}"
        )
    if len(older) != 3 or len(taps) != 4:
        raise ValueError("gdn_step takes three older ring slots and four taps")
    mesh = projected.device()
    # split 4 at rows=1, split 2 for other rows (conv_split); the lane split where it admits. Their core rectangles are
    # laid out for the TP=8 head counts; at TP=4 (twice the heads per device) they overlap, so the one-group program runs
    from . import conv_split, conv_split_v

    split_heads = HEADS == conv_split_v.HEAD_COLUMNS
    if split_heads and conv_split.admits(rows, mesh):
        return conv_split.run_cs(sys.modules[__name__], projected, older, newest, taps, constants, norm, recurrent, out)
    from . import lane_split

    if split_heads and lane_split.admits(rows, mesh):
        return lane_split.run_lane_split(
            sys.modules[__name__], projected, older, newest, taps, constants, norm, recurrent, out
        )
    items = [(lane, head) for lane in range(rows) for head in range(HEADS)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_set(work)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    reader_cta = [rows, HEADS, K_TILE0, V_TILE0, Z_TILE0, A_TILE, B_TILE]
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
    writer_cta = [rows, HEADS, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    writer_addrs = [recurrent.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in CBS]
    # the new state is read back by the compute (CB_SNEW) and drained by the writer (CB_OUTS): one allocation
    cbs.append(
        ttnn.CBDescriptor(
            total_size=STATE_TILES * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEW, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )

    reader = fp.reader_kernel(READER, cores, reader_cta, [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work])
    writer = fp.writer_kernel(
        WRITER, cores, writer_cta, [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work], defines=defines
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        defines=defines,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, *older, *taps, constants, norm, recurrent, newest]
    fp.run_program([*io, out], fp.program_descriptor([reader, writer, compute], cbs))
    return out
