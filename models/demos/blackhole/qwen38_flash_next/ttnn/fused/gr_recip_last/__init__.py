# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_recip_last``: the GR read's front with the rsqrt applied last, as one program on ``gr_fold``'s line transports.

The norm cores multicast u_b = bf16(x_b * gamma_b/4) right after the stats, so the workers' down matmul (one dest tile
per residual stream) runs while the stats exchange is in flight; they then multicast recip_b = rsqrt(mean_b + eps)
(bitwise the chain's) and the workers form P = sum_b P_b * recip_b. The matmul has no spill and the gate's operand
bf16(u_b * recip_b) one bf16 rounding where the chain has two (``docs/NUMERICS.md``), and both matmuls (down here,
up in ``low_rank_gate``) run at HiFi2 on 4 chips, without the chain's mid-K spill, hence COMPONENT class. Needs
``gr_read``; ``QWEN38_FUSED_OFF=gr_recip_last`` restores ``gr_read_fused``.
"""

from __future__ import annotations

import os

import ttnn

from ...contracts import TP_SIZE, decode_packet_bytes
from .. import gr_fold, gr_read, gr_stamps
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gr_recip_last"
STATS_U_RECIP = fp.kernel_source(NAME, "stats_u_recip_compute.cpp")
DOWN_STREAMS = fp.kernel_source(NAME, "down_streams_compute.cpp")
MCAST_READER2 = fp.kernel_source(NAME, "mcast_reader2.cpp")
MCAST_WRITER3 = fp.kernel_source(NAME, "mcast_writer3.cpp")
KERNELS = {
    "stats_u_recip_compute": STATS_U_RECIP,
    "down_streams_compute": DOWN_STREAMS,
    "mcast_reader2": MCAST_READER2,
    "mcast_writer3": MCAST_WRITER3,
}
RECIP_READY = 6  # program-local semaphore on the workers: the four recip tiles landed
# the norm cores' CBs: gr_read.normalize_down's 0-7 (0 residual, 1 gathered stats, 2 scaler, 3 eps, 4 gamma, 5 var,
# 6 recip, 7 the kept u) plus these
CB_U = 16  # u row, the multicast source (bf16, 20)
CB_NOUT = 18  # normalized' for the gate (bf16, 20)
CB_RECIP_OUT = 19  # the recip tile for the workers (fp32, 1)
CB_SSCALER, CB_X2, CB_SOUT, CB_SSCRATCH = gr_fold.FRONT_STATS_CBS  # 20-23: the stats phase's
# the workers' CBs: gr_read.normalize_down's 8 (u row landing), 9 (weight column), 10 (interm), 17 (out) plus these
CB_IN0, CB_W, CB_INTERM, CB_OUT = 8, 9, 10, 17
CB_RECIP_W = 12  # the four recip tiles landing (fp32)
CB_PROD = 13  # the four scaled partials (fp32)
CB_PACK_STATS, CB_PACK_PARTIALS = 24, 25  # the transport cores' packed-row landing/staging buffers (row mode 3)
CB_ZERO = 14  # the fold's zero tile (fp32)
WEIGHT_BATCH = 8  # weight tiles per push, as gr_read.normalize_down
# with QWEN38_GR_ROW0 (one-row reads): the norm cores pack row 0 of their u tiles (2 x 32 B per tile) into CB_U_STAGE
# and multicast that 1,280 B row once; the receivers scatter it into row 0 of their u tiles
U_ROW0_ENV = "QWEN38_GR_U_ROW0"
CB_U_STAGE = 25
# QWEN38_GR_SPLIT=1 (one-row reads; measured no faster): the down matmul split by branch. Norm core b multicasts u_b only to its own 6 x 2
# rectangle of branch workers (one per partial column w: K = 20 tiles, P_b = step 1 of down_streams_compute with one
# branch), which send P_b to combine core w; the 12 combine cores run steps 2-3 (recip scale, branch sum) on the four
# P_b and hand the partial to the transports as the workers do unsplit. Same tiles, same order: bitwise.
SPLIT_ENV = "QWEN38_GR_SPLIT"
STATS_UNICAST_ENV = "QWEN38_GR_STATS_UNICAST"  # 1 (default): the norm cores' stats hand-off as a unicast write
L1_PARTIALS_ENV = "QWEN38_GR_L1_PARTIALS"  # 1 (default, merged read): packed partials land in transport L1
HANDOFF_UNICAST_ENV = "QWEN38_GR_HANDOFF_UNICAST"  # 1 (default): the packed partial hand-off as two unicast writes
MERGE_ENV = "QWEN38_GR_MERGE_AB"  # 1 (default): low_rank_gate inside the front's program (one program per read)
U_HALF_ENV = "QWEN38_GR_U_HALF"  # 1 (default): the u row as 16 x 32 tiles (faces 0-1, rows 0-15): half the bytes
RECIP_ROWS_ENV = "QWEN38_GR_RECIP_ROWS"  # 4 (default): the norm cores' rsqrt on the valid rows of faces 0-1; 32: all
PACK_PARTIALS_ENV = "QWEN38_GR_PACK_PARTIALS"  # 1 (default): row 0 of the partials packed, one fabric packet per link
NORMS_ENV = "QWEN38_GR_NORMS"  # unsplit: "east" the norm cores at (6 + b, 1), "south" at (b, 2)
NORMS_DEFAULT = "east" if TP_SIZE == 4 else "south"
# the down and up matmuls' fidelity
MATMUL_FIDELITY = ttnn.MathFidelity.HiFi2 if TP_SIZE == 4 else ttnn.MathFidelity.HiFi4
CB_PB = 24  # the four P_b tiles on a combine core (fp32), declared on the branch workers too (the senders' address)
PB_READY = 7  # program-local semaphore on the combine cores: the P_b tiles landed
HT_BATCH = gr_read.HIDDEN_TILES  # QWEN38_GR_READ_BATCH: a branch's residual / gamma rows under one barrier
SPLIT_BATCH = 20  # branch workers' weight tiles per read barrier (the whole K = 20 column)
W_BATCH_ENV = "QWEN38_GR_W_BATCH"  # the down workers' weight tiles per read barrier (default WEIGHT_BATCH)
U_BLOCK = gr_read.ROW_BATCH  # tiles per fp32 dest block on the norm cores
# QWEN38_GR_MERGE_AB: low_rank_gate's cores on rows 2-6 of this program; the transports release its low-rank cores once
# the partials landed, the norm cores release its gate cores once normalized' is written
LR_READY = 9
NORM_READY = 10
LR_MCAST = 11  # the low-rank row multicast's semaphore (low_rank_gate's own program uses 0)
MERGE_Y0 = 2


def _rect(noc, width: int, height: int, y0: int):
    """The logical cores [0, width) x [y0, y0 + height), x-major, and their NoC rectangle (x0, y0, x1, y1)."""

    cores = [ttnn.CoreCoord(x, y) for x in range(width) for y in range(y0, y0 + height)]
    xs = sorted({noc[(c.x, c.y)][0] for c in cores})
    ys = sorted({noc[(c.x, c.y)][1] for c in cores})
    if xs != list(range(xs[0], xs[0] + width)) or ys != list(range(ys[0], ys[0] + height)):
        raise RuntimeError(f"cores are not a contiguous NoC rectangle: x {xs} y {ys}")
    return cores, (xs[0], ys[0], xs[-1], ys[-1])


def merged_cells(mesh) -> set:
    """The logical cores of the merged one-row read: the front's workers, norm cores and transports, low_rank_gate's."""

    workers, _ = _rect(gr_read.noc_map(mesh), 6, 2, 0)
    producers = [ttnn.CoreCoord(6 + b, 1) for b in range(gr_read.BRANCHES)]
    gates, lowrank, _ = gr_read._rectangle(mesh, 5, 4, rows_above=gr_read.LOW_RANK_CORES, y0=MERGE_Y0)
    return {(c.x, c.y) for c in workers + producers + list(gr_fold.TRANSPORT["partials"]) + gates + lowrank}


def _mcast_reader2(
    cores, streams, runtime, *, recv, recv2, zero_cb=gr_read.NONE_CB, streams_after_recv2=False, accessor_tensor=None
):
    """``recv`` / ``recv2`` = (cb, tiles, senders, semaphore id); streams: [(tensor, cb)] (<= 2); runtime: per core ->
    stream arg lists. ``streams_after_recv2``: the streams start once recv2 has landed instead of at kernel start."""

    compile_args = [*recv, *recv2, len(streams), *[cb for _, cb in streams], *[0] * (2 - len(streams)), zero_cb]
    compile_args.append(1 if streams_after_recv2 else 0)
    for slot in range(2):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0] if streams else accessor_tensor)
    return fp.reader_kernel(
        MCAST_READER2,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args]) for core, stream_args in runtime],
    )


def stats_recip_down_gather(
    residual, norm_scale, down_inject, *, links: int | None = None, up=None, prefetch=None, valid_rows=None
):
    """The front as one program on normalize_down's cores and gr_fold's transports. ``valid_rows``: the rows that
    carry data (default all); the outputs' other rows are zero in the row forms.

    Returns ``(gathered_stats, normalized', gathered_partials)`` in the chain's gathered shapes and pages; with ``up``
    (QWEN38_GR_MERGE_AB) the program also runs low_rank_gate and returns ``(block, injection)``. ``prefetch`` (merged
    read only): the next program's weight prefetch (``gdn_core.Prefetch``) on cores of its own."""

    rows = gr_read.residual_rows(residual)
    gr_read._expect(
        norm_scale, (1, gr_read.BRANCHES, fp.TILE, gr_read.LOCAL_HIDDEN), gr_read.FP32, "GR norm_scale rows"
    )
    gr_read._expect_weight(down_inject, (1, 1, gr_read.FLAT_WIDTH, gr_read.PARTIAL_WIDTH), "GR down_inject")
    mesh = residual.device()
    transports = gr_fold.TRANSPORT["partials"]
    links = min(len(transports), gr_fold.line(mesh).links) if links is None else links
    transports = transports[:links]
    gathered_stats = fp.allocate((1, gr_read.BRANCHES, rows, fp.TILE * TP_SIZE), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    normalized = fp.allocate((1, 1, rows, gr_read.FLAT_WIDTH), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    valid = rows if valid_rows is None else valid_rows
    if not 1 <= valid <= rows:
        raise ValueError(f"GR valid rows must be 1..{rows}, got {valid}")
    row_forms = gr_read.row_forms_on(rows, valid_rows)
    row0 = valid_rows is None and gr_read.row0_on(rows, front=True)
    packed = not row0 and row_forms and os.environ.get(PACK_PARTIALS_ENV, "1") == "1"
    if packed:
        # row r = rank * links + link holds that link's carried partial tiles' valid rows (2 x 64 B each per row) in
        # carry order
        if gr_read.PARTIAL_TILES % links:
            raise RuntimeError(
                f"{PACK_PARTIALS_ENV}=1 needs the {gr_read.PARTIAL_TILES} partial tiles to split over {links} links"
            )
        packed_row = gr_read.PARTIAL_TILES // links * fp.TILE * valid
        gathered = fp.allocate((1, 1, TP_SIZE * links, packed_row), gr_read.FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    else:
        gathered = fp.allocate((TP_SIZE, 1, rows, gr_read.PARTIAL_WIDTH), gr_read.FP32, ttnn.TILE_LAYOUT, mesh)
    merge = up is not None
    l1_partials = merge and packed and os.environ.get(L1_PARTIALS_ENV, "1") == "1"
    u_row0 = row0 and os.environ.get(U_ROW0_ENV, "") == "1"
    u_stage = [("GR_U_STAGE_CB", str(CB_U_STAGE))] if u_row0 else []
    w_batch = int(os.environ.get(W_BATCH_ENV, "") or WEIGHT_BATCH)
    front_batch = HT_BATCH if TP_SIZE == 4 and gr_read.read_batch_on() else gr_read.ROW_BATCH
    n_tiles = gr_read._tiles_wide(down_inject)
    noc = gr_read.noc_map(mesh)
    split = rows == 1 and os.environ.get(SPLIT_ENV, "") == "1"
    u_half = (
        not split
        and not u_row0
        and TP_SIZE == 4
        and valid <= fp.TILE // 2
        and (valid_rows is None or row_forms)  # rows 16-31 are left unwritten: the row forms zero them on the way out
        and os.environ.get(U_HALF_ENV, "1") == "1"
    )
    bworkers, brects = [], []
    if split:
        # branch b's workers on logical rows 2b, 2b + 1; the combine cores ("workers" below) on rows 8-9; the norm
        # cores in column 6 under the transports
        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 8 or grid.y < 10:
            raise RuntimeError(f"the GR branch split needs an 8 x 10 compute grid, got {grid.x} x {grid.y}")
        for b in range(gr_read.BRANCHES):
            cores, r = _rect(noc, 6, 2, 2 * b)
            bworkers.append(cores)
            brects.append(r)
        workers, rect = _rect(noc, 6, 2, 8)
        producers = [ttnn.CoreCoord(6, 1 + b) for b in range(gr_read.BRANCHES)]
    elif os.environ.get(NORMS_ENV, NORMS_DEFAULT) == "east":
        # the norm cores east of the workers on their bottom row: the writer's NoC-1 multicast (north / west) reaches
        # the rectangle's far corner by a few westward hops instead of wrapping around the row
        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 10:
            raise RuntimeError(f"{NORMS_ENV}=east needs a 10-wide compute grid, got {grid.x}")
        workers, rect = _rect(noc, 6, 2, 0)
        producers = [ttnn.CoreCoord(6 + b, 1) for b in range(gr_read.BRANCHES)]
    else:
        workers, producers, rect = gr_read._rectangle(mesh, 6, 2, rows_above=gr_read.BRANCHES)
    flat_bworkers = [c for cores in bworkers for c in cores]
    if merge:
        if split or os.environ.get(NORMS_ENV, NORMS_DEFAULT) != "east" or not packed:
            raise RuntimeError(f"{MERGE_ENV}=1 needs the unsplit front with east norm cores and packed partials")
        block = fp.allocate((1, 1, rows, gr_read.LOCAL_HIDDEN), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
        injection = fp.allocate((1, 1, rows, gr_read.BRANCHES), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
        b_kernels, b_cbs, b_set, b_lowrank, b_gates = gr_read.low_rank_gate_parts(
            gathered,
            normalized,
            up,
            block,
            injection,
            fast=True,
            y0=MERGE_Y0,
            partials_gate=(LR_READY, links),
            normalized_gate=(NORM_READY, gr_read.BRANCHES),
            mcast_sem=LR_MCAST,
            valid_rows=valid,
        )
        if any(c in workers + producers + list(transports) for c in b_lowrank + b_gates):
            raise RuntimeError("low_rank_gate's cores overlap the front's cores")
        if l1_partials:
            # the low-rank cores read the rows from the transports' scratch (declared on them too, for its address)
            xy = [noc[(t.x, t.y)] for t in transports] * 2
            b_kernels[0].defines = list(b_kernels[0].defines) + [
                ("GR_PACKED_L1_CB", str(gr_fold.PARTIALS_SCRATCH_CB)),
                ("GR_PACKED_L1_X0", str(xy[0][0])),
                ("GR_PACKED_L1_Y0", str(xy[0][1])),
                ("GR_PACKED_L1_X1", str(xy[1][0])),
                ("GR_PACKED_L1_Y1", str(xy[1][1])),
            ]
    else:
        b_kernels, b_cbs, b_lowrank, b_gates = [], [], [], []
    prefetch = prefetch if merge else None
    if prefetch is not None:
        mine = {(c.x, c.y) for c in workers + producers + list(transports) + b_lowrank + b_gates}
        if mine & prefetch.cells:
            raise RuntimeError(f"the prefetch's cores overlap the GR read's: {sorted(mine & prefetch.cells)}")
    if any(c in transports for c in workers + producers + flat_bworkers):
        raise RuntimeError(f"the transport cores {transports} overlap the front's cores")
    w_set, p_set = gr_read._core_set(workers), gr_read._core_set(producers)
    pw_set = gr_read._core_set(workers + producers)
    bw_set = gr_read._core_set(flat_bworkers) if split else None
    in0_set = gr_read._core_set(flat_bworkers + producers) if split else pw_set
    ps_set = gr_read._core_set(producers + list(transports))
    wt_set = gr_read._core_set(workers + list(transports))
    T_BF16, T_FP32, HT, ST, FT, PT = (
        gr_read.TILE_BF16,
        gr_read.TILE_FP32,
        gr_read.HIDDEN_TILES,
        gr_read.STATS_TILES,
        gr_read.FLAT_TILES,
        gr_read.PARTIAL_TILES,
    )
    B = gr_read.BRANCHES
    cbs = [
        fp.cb_descriptor(0, gr_read.BF16, T_BF16, HT, p_set),
        fp.cb_descriptor(1, gr_read.BF16, T_BF16, ST, p_set),
        fp.cb_descriptor(2, gr_read.BF16, T_BF16, 1, p_set),
        fp.cb_descriptor(3, gr_read.BF16, T_BF16, 1, p_set),
        fp.cb_descriptor(4, gr_read.FP32, T_FP32, HT, p_set),
        fp.cb_descriptor(5, gr_read.FP32, T_FP32, 1, p_set),
        fp.cb_descriptor(6, gr_read.FP32, T_FP32, 1, p_set),
        fp.cb_descriptor(7, gr_read.BF16, T_BF16, HT, p_set),
        # u_half: 32 x 32 tiles packed into 1 KB pages, each tile's faces 2-3 overwritten by the next tile's faces
        # 0-1, so the pages hold 16 x 32 tiles (one spare page takes the last tile's faces 2-3)
        fp.cb_descriptor(CB_U, gr_read.BF16, T_BF16 // 2, HT + 1, p_set)
        if u_half
        else fp.cb_descriptor(CB_U, gr_read.BF16, T_BF16, HT, p_set),
        fp.cb_descriptor(CB_NOUT, gr_read.BF16, T_BF16, HT, p_set),
        fp.cb_descriptor(CB_RECIP_OUT, gr_read.FP32, T_FP32, 1, p_set),
        fp.cb_descriptor(CB_SSCALER, gr_read.FP32, T_FP32, 1, p_set),
        fp.cb_descriptor(CB_X2, gr_read.FP32, T_FP32, HT, p_set),
        fp.cb_descriptor(CB_SOUT, gr_read.BF16, T_BF16, 1, p_set),
        fp.cb_descriptor(CB_SSCRATCH, gr_read.BF16, T_BF16, B, ps_set),
        # the u row lands here (one address on every core)
        fp.cb_descriptor(CB_IN0, gr_read.BF16, T_BF16 // 2, FT, in0_set, tile=(fp.TILE // 2, fp.TILE))
        if u_half
        else fp.cb_descriptor(CB_IN0, gr_read.BF16, T_BF16, HT if split else FT, in0_set),
        fp.cb_descriptor(CB_RECIP_W, gr_read.FP32, T_FP32, B, pw_set),  # the recip tiles land here
        fp.cb_descriptor(CB_PROD, gr_read.FP32, T_FP32, B, w_set),
        fp.cb_descriptor(CB_ZERO, gr_read.FP32, T_FP32, 1, w_set),
        fp.cb_descriptor(CB_OUT, gr_read.FP32, T_FP32, 1, w_set),
        fp.cb_descriptor(
            gr_fold.PARTIALS_SCRATCH_CB,
            gr_read.FP32,
            T_FP32,
            PT,
            gr_read._core_set(workers + list(transports) + b_lowrank) if l1_partials else wt_set,
        ),
    ]
    if u_row0:
        cbs.append(fp.cb_descriptor(CB_U_STAGE, gr_read.BF16, gr_read.TILE_BF16 // 32 * HT, B, in0_set))
    if split:
        cbs += [
            gr_read._weight_cb(CB_W, down_inject, HT, bw_set),
            fp.cb_descriptor(CB_INTERM, gr_read.FP32, T_FP32, 1, bw_set),
            fp.cb_descriptor(CB_PB, gr_read.FP32, T_FP32, B, gr_read._core_set(flat_bworkers + workers)),
        ]
    else:
        cbs += [
            gr_read._weight_cb(CB_W, down_inject, FT, w_set),
            fp.cb_descriptor(CB_INTERM, gr_read.FP32, T_FP32, B, w_set),
        ]
    cbs += b_cbs
    if prefetch is not None:
        # first, so its CBs take the cores' lowest addresses as in the program it prefetches for
        cbs = prefetch.cbs + cbs
    # the norm core's reader: the residual once (the stats and u phases share it), gamma, then the gathered stats once
    # the stats transport and the core's own writer signalled (the gate: links + 1)
    reader = gr_read._reader(
        p_set,
        [(residual, 0), (norm_scale, 4), (gathered_stats, 1)],
        [(gr_read.CONST_SCALER, CB_SSCALER), (gr_read.CONST_SCALER, 2), (gr_read.CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        gr_read._stream(residual, 1, HT, b * HT, 1, 0, front_batch),
                        gr_read._stream(norm_scale, 1, HT, b * HT, 1, 0, front_batch),
                        gr_read._stream(gathered_stats, 1, ST, b * ST, 1, 0, ST),
                    ],
                    [gr_read._bits(1.0), gr_read.AVG_SCALER_BITS, gr_read._bits(gr_read.EPS)],
                ),
            )
            for b, core in enumerate(producers)
        ],
        gate=(2, gr_fold.FRONT_STATS_READY, links + 1),
    )
    if row0:
        reader.defines = list(reader.defines) + [("GR_ROW0_STREAMS", "7"), ("GR_CONSTS_BEFORE_STREAM", "2")]
    compute = fp.compute_kernel(
        STATS_U_RECIP,
        p_set,
        [HT, ST, U_BLOCK, CB_U, CB_SSCALER, CB_X2, CB_SOUT, CB_RECIP_OUT, CB_NOUT],
        fp32_dest=True,
    )
    if row_forms and os.environ.get(RECIP_ROWS_ENV, "4") == "4":
        compute.defines = list(compute.defines) + [("QWEN38_FRONT_ROWTRIM_ITERS", str(2 * -(-valid // 4)))]
    branch_kernels = []
    if split:
        receiver = _mcast_reader2(
            w_set,
            [],
            [(core, []) for core in workers],
            recv=(CB_PB, B, B, PB_READY),
            recv2=(CB_RECIP_W, B, B, RECIP_READY),
            zero_cb=CB_ZERO,
            accessor_tensor=down_inject,
        )
        down = fp.compute_kernel(
            DOWN_STREAMS,
            w_set,
            [FT, WEIGHT_BATCH, HT, CB_IN0, CB_W, CB_PB, CB_RECIP_W, CB_PROD, CB_ZERO, CB_OUT, B, 2],
            fidelity=MATMUL_FIDELITY,
            fp32_dest=True,
        )
        # branch worker (b, w): u_b, the K tiles b * HT .. of weight column w, P_b into combine core w's slot b
        branch_kernels.append(
            gr_read._mcast_reader(
                bw_set,
                [(down_inject, CB_W)],
                [
                    (core, [gr_read._stream(down_inject, 1, HT, b * HT * n_tiles + w, n_tiles, 0, SPLIT_BATCH)])
                    for b, cores in enumerate(bworkers)
                    for w, core in enumerate(cores)
                ],
                recv_cb=CB_IN0,
                recv_tiles=HT,
                senders=1,
            )
        )
        branch_kernels[-1].defines = list(branch_kernels[-1].defines) + u_stage
        branch_kernels.append(
            fp.compute_kernel(
                DOWN_STREAMS,
                bw_set,
                [HT, 4, HT, CB_IN0, CB_W, CB_INTERM, CB_RECIP_W, CB_PROD, CB_ZERO, CB_OUT, 1, 1],
                fidelity=MATMUL_FIDELITY,
                fp32_dest=True,
            )
        )
        pb_runtime = []
        for b, cores in enumerate(bworkers):
            for w, core in enumerate(cores):
                x, y = noc[(workers[w].x, workers[w].y)]
                pb_runtime.append((core, (b, (x, y, x, y), (0, 1), (0, 0, 1, 1))))
        branch_kernels.append(
            gr_read._mcast_writer(
                bw_set,
                pb_runtime,
                src_cb=CB_INTERM,
                dst_cb=CB_PB,
                tiles=1,
                extra=(down_inject, gr_read.NONE_CB),  # no extra stream: the tensor only fills the accessor slots
                sem=PB_READY,
            )
        )
    else:
        receiver = _mcast_reader2(
            w_set,
            [(down_inject, CB_W)],
            [(core, [gr_read._stream(down_inject, 1, FT, w, n_tiles, 0, w_batch)]) for w, core in enumerate(workers)],
            recv=(CB_IN0, FT, B, 0),
            recv2=(CB_RECIP_W, B, B, RECIP_READY),
            zero_cb=CB_ZERO,
        )
        receiver.defines = list(receiver.defines) + u_stage
        down = fp.compute_kernel(
            DOWN_STREAMS,
            w_set,
            [FT, WEIGHT_BATCH, HT, CB_IN0, CB_W, CB_INTERM, CB_RECIP_W, CB_PROD, CB_ZERO, CB_OUT, B, 0],
            fidelity=MATMUL_FIDELITY,
            fp32_dest=True,
        )
    p_go, p_scratch, p_done = gr_fold.PARTIALS_SEMAPHORES
    s_scratch = gr_fold.FRONT_STATS_SCRATCH_SEM
    accessors = (
        fp.accessor_args(gathered_stats)
        + fp.accessor_args(gathered_stats)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
    )

    def kernels(rank):
        # the norm cores' three-phase writer: A = the stats tile into transport core (b % links)'s scratch slot
        # b // links and the device's own page TP_SIZE * b + rank, then the core's own gate signal; B = the u row into the
        # workers' CB at tile offset b * HT; C = the recip tile into the workers' recip CB at offset b, and the
        # normalized' row written to the normalized tensor (pages b * HT ..) as the phase's extra stream
        runtime = []
        for b, core in enumerate(producers):
            x, y = noc[(transports[b % links].x, transports[b % links].y)]
            phase_a = [b // links, x, y, x, y, gathered_stats.buffer_address(), b * TP_SIZE + rank, 1, 0, 0, 0, 1, 1]
            phase_b = [0, *brects[b], 0, 0, 0, 0, 0, 0, 1, 1] if split else [b * HT, *rect, 0, 0, 0, 0, 0, 0, 1, 1]
            phase_c = [b, *rect, 0, 0, 0, normalized.buffer_address(), HT, b * HT, 1, gr_read.ROW_BATCH]
            # with the merge: the gate cores to release once normalized' is written
            notify = [len(b_gates)] + [v for c in b_gates for v in noc[(c.x, c.y)]] if merge else []
            runtime.append((core, phase_a + phase_b + phase_c + list(noc[(core.x, core.y)]) + notify))
        writer3 = fp.writer_kernel(
            MCAST_WRITER3,
            p_set,
            [CB_SOUT, CB_SSCRATCH, 1, 1, gr_read.NONE_CB, s_scratch]
            + [CB_U, CB_IN0, HT, 0, gr_read.NONE_CB, 0]
            + [CB_RECIP_OUT, CB_RECIP_W, 1, 0, CB_NOUT, RECIP_READY]
            + [gr_fold.FRONT_STATS_READY]
            + accessors,
            runtime,
            defines=(
                [("GR_U_ROW0", "1"), *u_stage]
                if u_row0
                else ([("GR_MCAST_DST_TILE", "1")] if u_half else [])
                + ([("GR_NOTIFY_SEM", str(NORM_READY))] if merge else [])
                + ([("GR_SINGLE_UNICAST", "1")] if os.environ.get(STATS_UNICAST_ENV, "1") == "1" else [])
            ),
        )
        # the workers' writer: the partial tile into transport core (w % links)'s partials scratch slot w // links and
        # the device's own page PARTIAL_TILES * rank + w
        runtime = []
        for w, core in enumerate(workers):
            x, y = noc[(transports[w % links].x, transports[w % links].y)]
            # L1 partials: this rank's row of the transport's scratch (one row of PT / links pieces per rank)
            slot = rank * (PT // links) + w // links if l1_partials else w // links
            runtime.append((core, (slot, (x, y, x, y), (PT * rank + w, 1), (0, 0, 1, 1))))
        # packed: the transports write the device's own rows (transport_phase.h), so no tiles tensor here
        writer = gr_read._mcast_writer(
            w_set,
            runtime,
            src_cb=CB_OUT,
            dst_cb=gr_fold.PARTIALS_SCRATCH_CB,
            tiles=1,
            tiles_tensor=None if packed else gathered,
            extra=(gathered, gr_read.NONE_CB) if packed else None,
            sem=p_scratch,
        )
        if packed:
            writer.defines = list(writer.defines) + [("GR_PACKED_DST", "1")] + gr_read.rows_defines(valid)
            if os.environ.get(HANDOFF_UNICAST_ENV, "1") == "1":
                writer.defines = list(writer.defines) + [("GR_PACKED_UNICAST", "1")]
        return [reader, compute, writer3, receiver, down, writer, *branch_kernels, *b_kernels] + (
            prefetch.kernels() if prefetch is not None else []
        )

    semaphores = (
        [fp.semaphore_descriptor(0, in0_set)]
        + ([fp.semaphore_descriptor(PB_READY, gr_read._core_set(flat_bworkers + workers))] if split else [])
        + [fp.semaphore_descriptor(sem, wt_set) for sem in gr_fold.PARTIALS_SEMAPHORES]
        + [
            fp.semaphore_descriptor(s_scratch, ps_set),
            fp.semaphore_descriptor(gr_fold.FRONT_STATS_READY, p_set),
            fp.semaphore_descriptor(RECIP_READY, pw_set),
        ]
        + (
            [
                fp.semaphore_descriptor(LR_MCAST, b_set),
                fp.semaphore_descriptor(LR_READY, gr_read._core_set(b_lowrank)),
                fp.semaphore_descriptor(NORM_READY, gr_read._core_set(b_gates)),
            ]
            if merge
            else []
        )
    )
    trim_rows = 0 if TP_SIZE == 4 else rows  # the 4-chip forms trim at the producers (row0, packed)
    phases = [
        gr_fold.Transport(
            gathered_stats,
            gathered_stats,
            CB_SSCRATCH,
            B,
            gr_fold.SOURCE_PRODUCERS,
            "stats",
            transports,
            semaphore_ids=(p_go, s_scratch, p_done),
            consumers=tuple(noc[(c.x, c.y)] for c in producers),
            consumer_sem=gr_fold.FRONT_STATS_READY,
            rows=trim_rows,
            pack_cb=CB_PACK_STATS,
        ),
        gr_fold.Transport(
            gathered,
            gathered,
            gr_fold.PARTIALS_SCRATCH_CB,
            PT,
            gr_fold.SOURCE_PRODUCERS,
            "partials",
            transports,
            semaphore_ids=gr_fold.PARTIALS_SEMAPHORES,
            page_strides=(1, PT),
            rows=trim_rows,
            pack_cb=CB_PACK_PARTIALS,
            consumers=tuple(noc[(c.x, c.y)] for c in b_lowrank),
            consumer_sem=LR_READY if merge else 0,
        ),
    ]
    meta = fp.program_meta(
        NAME,
        "stats_recip_down_gather",
        outputs=((gathered_stats, None), (normalized, 3), (gathered, None))
        + (((block, 3), (injection, None)) if merge else ()),
    )
    fp.run_program(
        [residual, norm_scale, down_inject, *([up] if merge else []), *(prefetch.tensors if prefetch else [])]
        + [gathered_stats, normalized, gathered]
        + ([block, injection] if merge else []),
        gr_fold.transport_mesh_program(
            mesh,
            phases,
            semaphores=semaphores,
            cbs=cbs,
            kernels=kernels,
            links=links,
            stamp_cores=gr_read._core_set(workers + producers + list(transports) + flat_bworkers + b_lowrank + b_gates),
            transport_defines=(
                [("GR_ROW0_FABRIC", "1")]
                if row0
                else [("GR_PACKED_PARTIALS", "1")]
                + ([("GR_PACKED_L1", "1")] if l1_partials else [])
                + [("GR_PACKET_BYTES", str(decode_packet_bytes() // 64 * 64))]
                + gr_read.rows_defines(valid)
                if packed
                else ()
            ),
        ),
        meta=meta,
    )
    if prefetch is not None:
        prefetch.enqueued()
    if merge:
        ttnn.deallocate(gathered_stats)
        ttnn.deallocate(normalized)
        ttnn.deallocate(gathered)
        return block, injection
    return gathered_stats, normalized, gathered


def read_merged(module, residual, prefetch=None, valid_rows=None):
    """The whole row-form read as one program (QWEN38_GR_MERGE_AB): gr_read_fused's checks around the merged
    front."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState

    module.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gamma_rows = module.weights.norm_scale_rows
    if gamma_rows is None:
        raise RuntimeError("the fused GR read needs weights.norm_scale_rows (gamma/4 repeated over the tile rows)")
    block, injection = stats_recip_down_gather(
        residual, gamma_rows, module.weights.down_inject, up=module.weights.up, prefetch=prefetch, valid_rows=valid_rows
    )
    module.mesh_contract.validate_tensor(block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    module.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
    return block, Qwen38TTNNGatedResidualState(residual=residual, injection=injection)


def read_default_front(residual, gamma_rows, down_inject):
    """``gr_read_fused``'s ``read_front`` hook on the front above; the gathered stats stay internal."""

    gathered_stats, normalized, gathered_partials = stats_recip_down_gather(residual, gamma_rows, down_inject)
    ttnn.deallocate(gathered_stats)
    return normalized, gathered_partials


def prepare_front(mesh) -> None:
    """Create the persistent landing buffers of the selected front (v3) at model construction, before any warm
    pass; the default front has none."""

    from . import front3

    front3.prepare(mesh)


def read_front(residual, gamma_rows, down_inject, live_rows=None):
    """``gr_read_fused``'s ``read_front`` hook on front v3; the gathered stats stay internal."""

    from . import front3

    # front3.py: front v2 with the reader reordered and per-source token unpack; rows above its limits take the default front
    gathered_stats, normalized, gathered_partials = front3.stats_recip_down_gather(
        residual, gamma_rows, down_inject, live_rows=live_rows
    )
    ttnn.deallocate(gathered_stats)
    return normalized, gathered_partials


def _read_line4(module, residual, prefetch, valid_rows):
    """The 4-chip read: one merged program where the row forms serve, else the default front and ``low_rank_gate``."""

    if (
        os.environ.get(MERGE_ENV, "1") == "1"
        and gr_read.row_forms_on(gr_read.residual_rows(residual), valid_rows)
        and not gr_read.row0_on(1, front=True)
        and os.environ.get(PACK_PARTIALS_ENV, "1") == "1"
        and os.environ.get(NORMS_ENV, NORMS_DEFAULT) == "east"
        and os.environ.get(SPLIT_ENV, "") != "1"
    ):
        return read_merged(module, residual, prefetch, valid_rows=valid_rows)
    return gr_read.gr_read_fused(module, residual, read_front=read_default_front, fast=True)


def gr_read_recip_last(module, residual, prefetch=None, valid_rows=None, live_rows=None):
    """``gr_read``'s read with this front: one program (``read_merged``) or two (the front and ``low_rank_gate``).

    On the 4-chip line one-row and whole-tile reads take ``_read_line4``. ``prefetch``: see stats_recip_down_gather (the
    merged read carries it; the other forms ignore it). ``valid_rows``: the rows of the residual that carry data; the
    merged read's row forms take them, the other forms read every row. Every other read, and ``live_rows`` (the
    verify's live rows of its 32-row tile), runs front v3 and gate v3."""

    gr_stamps.block = getattr(module.weights, "block", "attn")
    if TP_SIZE == 4 and live_rows is None and gr_read.residual_rows(residual) in (1, fp.TILE):
        return _read_line4(module, residual, prefetch, valid_rows)
    if live_rows is not None:  # front v3 and gate v3 only, else the 32-row read as before
        from . import front3

        if not front3.fits(live_rows):
            live_rows = None
    return gr_read.gr_read_fused(module, residual, read_front=read_front, live_rows=live_rows)


gr_read_recip_last.supports_live_rows = True


register(
    FusedKernel(
        name=NAME,
        replaces="gr_read's stats, all_gather, normalize_down and all_gather_async as ONE program on the line "
        "transports with the rsqrt applied after the down projection, so the u multicast and the matmul run under the "
        "stats round trip; COMPONENT class, on by default, resolved by the GR module when gr_read is on",
        tolerance=COMPONENT,
        fused=gr_read_recip_last,
        composed=gr_read.gr_read_fused,
        gate=None,  # needs the TP_SIZE line; checked by the mesh replica against the oracle
        component_proof="the mesh replica's block input against the CPU oracle on captured residual rows",
    )
)
