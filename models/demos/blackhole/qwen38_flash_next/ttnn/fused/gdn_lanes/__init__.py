# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_lanes``: the GDN rows of the MTP lanes pass (B lanes x R rows, lane-major in one tile) without a row loop.

``gdn_rows_scan``'s lanes form steps every lane's recurrence row by row and stores the state after every row, 12.6 MB
per layer and pass, for the commit to pick from. Here a lane's rows are solved together from the state before them
(kernels/solve.h states the equations), and all that is kept per row is what its state update was made of: k, delta
and the decay. The next pass applies the rows it finds committed (:func:`commit_counts`) to the state before it uses
it, so the commit costs no pass over the states, and a parked lane (count 0) keeps its state and history.

Two programs: ``convolve`` (one core per q|k|v column tile, shared by all lanes and by the value heads of a key head)
and ``solve`` (one core per value head and lane)."""

from __future__ import annotations

import os

import ttnn

from .. import program as fp
from .. import gdn_step, row_linear
from ..halfprog import core_set
from ..gdn_step import A_COLUMN, B_COLUMN, HEAD_DIM, HEADS, QK_WIDTH, QKV_WIDTH, VALUE_WIDTH

NAME = "gdn_lanes"
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
TILE = fp.TILE
HT = HEAD_DIM // TILE
QKV_TILES = QKV_WIDTH // TILE
MAX_ROWS = 8
ENV = "QWEN38_GDN_LANES"  # 0: the lanes run gdn_rows_scan's lanes form


def _source(file: str) -> str:
    return fp.kernel_source(NAME, file)


def admits(gdn, lanes: int, rows: int) -> bool:
    """Whether B lanes x R rows run on these programs: four devices, one core per column tile and per (head, lane),
    and no lane width views (an eight-lane state has them: its lane prefixes alias ``gdn_rows_scan``'s buffers)."""

    from ...contracts import TP_SIZE

    grid_size = getattr(gdn.mesh_device, "compute_with_storage_grid_size", None)
    if grid_size is None:
        return False
    grid = grid_size()
    cores = int(grid.x) * int(grid.y)
    return (
        TP_SIZE == 4
        and os.environ.get(ENV, "1") != "0"
        and 1 <= rows <= MAX_ROWS
        and lanes * rows <= TILE
        and lanes < 8
        and cores >= max(QKV_TILES, HEADS * lanes)
    )


class Buffers:
    """What a layer keeps of the last pass's rows, per (value head, lane) item ``lane * 12 + head``: ``k`` transposed
    [1, items, 128, 32] bf16, ``delta`` [1, items, 32, 128] fp32, ``decays`` [1, 1, items, 16] fp32 bits; ``constants``
    are shared with the decode step, not owned here; ``counts`` is the pass's committed-rows tensor, set by the owner.
    """

    __slots__ = ("k", "delta", "decays", "constants", "lanes", "rows", "counts")

    def __init__(self, gdn, lanes: int, rows: int):
        mesh, items = gdn.mesh_device, lanes * HEADS
        self.lanes, self.rows, self.counts = lanes, rows, None
        self.constants = gdn_step._constants(gdn)
        zeros = lambda shape, dtype, layout: ttnn.zeros(  # noqa: E731  finite before the first pass writes them
            shape, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.k = zeros((1, items, HEAD_DIM, TILE), BF16, ttnn.TILE_LAYOUT)
        self.delta = zeros((1, items, TILE, HEAD_DIM), FP32, ttnn.TILE_LAYOUT)
        self.decays = zeros((1, 1, items, 16), U32, ttnn.ROW_MAJOR_LAYOUT)

    def deallocate(self) -> None:
        for tensor in (self.k, self.delta, self.decays):
            if tensor.is_allocated():
                ttnn.deallocate(tensor)


def settled_lane(state, history, qkv, buffers: Buffers, lane: int):
    """Lane ``lane``'s recurrent state [1, 12, 128, 128] and three history rows [1, 1, 3, 2560] per device on the
    host, with the last pass's counted rows applied as the next pass would apply them (a lane's image between
    passes)."""

    import torch

    shards = lambda tensor: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]  # noqa: E731
    items, row0 = slice(lane * HEADS, (lane + 1) * HEADS), lane * buffers.rows
    states, histories = [], []
    for s, h, x, k, delta, decays, counts in zip(
        *map(shards, (state, history, qkv, buffers.k, buffers.delta, buffers.decays, buffers.counts))
    ):
        count = int(counts.reshape(-1)[lane])
        value = s[lane].to(torch.float32).clone()
        d = decays[0, 0, items].contiguous().to(torch.int64).to(torch.int32).view(torch.float32)
        for r in range(count):
            k_r, delta_r = k[0, items, :, row0 + r].float(), delta[0, items, row0 + r]
            value = value * d[:, r].view(-1, 1, 1) + k_r.unsqueeze(2) * delta_r.unsqueeze(1)
        states.append(value.unsqueeze(0))
        window = torch.cat([h[0, lane, :3], x[0, 0, row0 : row0 + buffers.rows]])
        histories.append(window[count : count + 3].reshape(1, 1, 3, -1))
    return states, histories


def commit_counts(accepted_row, commit_lanes, counts=None, *, lanes: int, rows: int):
    """``counts[u] = (accepted[u] + 1) * commit[u]`` into the uint32 ROW_MAJOR [1, 1, 1, 32] row ``counts`` (a new one
    without it), returned, from the pass's fp32 accept counts (ROW_MAJOR [1, 1, 1, 32]) and the lanes' commit flags
    (fp32 TILE [1, lanes, 1, 1])."""

    mesh = accepted_row.device()
    if counts is None:
        counts = fp.allocate((1, 1, 1, 32), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    core = ttnn.CoreCoord(0, 0)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    acc = fp.accessor_args
    kernel = fp.reader_kernel(
        _source("counts.cpp"),
        core_set,
        [lanes, rows, *acc(accepted_row), *acc(commit_lanes), *acc(counts)],
        [(core, [accepted_row.buffer_address(), commit_lanes.buffer_address(), counts.buffer_address()])],
    )
    cbs = [fp.cb_descriptor(0, U32, 256 + 64 * lanes, 1, core_set)]
    fp.run_program([accepted_row, commit_lanes, counts], fp.program_descriptor([kernel], cbs))
    return counts


def convolve(projected, last_qkv, history, taps, counts, *, lanes: int, rows: int):
    """silu(causal convolution) of the lanes' q|k|v rows, [1, 1, 32, 2560] bf16 TILE in L1.  ``projected`` this pass's
    projection (any layout, column tiles 0..79 q|k|v); ``last_qkv`` [1, 1, 32, 2560] the last pass's q|k|v tiles,
    replaced by this pass's; ``history`` [1, lanes, 32, 2560] every lane's three history rows, moved on by
    ``counts``."""

    mesh = projected.device()
    out = fp.allocate((1, 1, TILE, QKV_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    work = fp.split_work(QKV_TILES, mesh)
    if len(work) != QKV_TILES:
        raise RuntimeError(f"{NAME} convolves one column tile per core: {QKV_TILES} tiles got {len(work)} cores")
    cores = fp.core_rectangle(work, mesh)
    tile = fp.TILE_BYTES[BF16]
    inputs = [projected, last_qkv, history, *taps, counts]
    addresses = [t.buffer_address() for t in inputs]
    cbs = [
        fp.cb_descriptor(index, BF16, tile, pages, cores)
        for index, pages in ((0, 1), (1, 3), (2, 4), (3, lanes), (4, 1), (6, 1), (16, 1), (17, 1))
    ] + [fp.cb_descriptor(5, U32, 128, 1, cores)]
    kernels = [
        fp.reader_kernel(
            _source("conv_reader.cpp"),
            cores,
            [lanes, rows, QKV_TILES] + [a for t in inputs for a in fp.accessor_args(t)],
            [(w.core, [*addresses, w.start]) for w in work],
        ),
        fp.compute_kernel(_source("conv_compute.cpp"), cores, [], fp32_dest=True),
        fp.writer_kernel(
            _source("conv_writer.cpp"),
            cores,
            fp.accessor_args(out),
            [(w.core, [out.buffer_address(), w.start]) for w in work],
        ),
    ]
    meta = fp.program_meta(NAME, "convolve", outputs=((out, 3),))
    fp.run_program([*inputs, out], fp.program_descriptor(kernels, cbs), meta=meta)
    return out


def solve(convolved, projected, constants, norm, state, buffers: Buffers, memory_config):
    """The lanes' gated GDN rows [1, 1, 32, 1536] bf16 (rows past the lanes exact zeros) in ``memory_config``; brings
    ``state`` [lanes, 12, 128, 128] fp32 up to date by the counted rows of the last pass and keeps this pass's in
    ``buffers``."""

    mesh, lanes, rows = projected.device(), buffers.lanes, buffers.rows
    out = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    items = [(head, lane) for lane in range(lanes) for head in range(HEADS)]
    # one core per item, spread over the whole grid: side by side their reads would share the same few NoC links
    placed = list(zip(fp.spread_rows(mesh, len(items)), items))
    cores = core_set([(int(core.x), int(core.y)) for core, _ in placed])
    cb = lambda index, dtype, pages: fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)  # noqa: E731
    cbs = [
        cb(0, BF16, 2 * HT),
        cb(1, BF16, HT),
        cb(3, BF16, HT),
        cb(4, BF16, 2),
        cb(5, FP32, 2),
        cb(6, BF16, HT),
        cb(7, FP32, HT * HT),
        cb(8, BF16, HT),
        cb(9, FP32, 2),
        cb(10, BF16, 2),
        cb(12, BF16, HT),
        cb(13, FP32, 2),
        cb(14, BF16, HT),
        cb(15, BF16, HT),
        cb(16, BF16, HT),
        cb(17, BF16, HT),
        cb(18, FP32, HT),
        cb(19, FP32, 1),
        cb(20, FP32, HT),
        cb(23, FP32, HT),
        cb(24, FP32, HT),
        cb(25, FP32, 3),
        cb(26, FP32, 2),
        cb(27, FP32, 2),
        cb(28, FP32, HT),
        cb(29, FP32, 2 * HT),
        cb(30, FP32, HT),
        cb(31, BF16, HT),
        cb(32, BF16, HT),
        cb(33, FP32, 1),
        cb(34, BF16, HT),
        fp.cb_descriptor(35, U32, 64, 1, cores),
        fp.cb_descriptor(36, U32, 384, 1, cores),
        ttnn.CBDescriptor(  # the state brought up to date: the products' operand and the writer's, one allocation
            total_size=HT * HT * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=FP32, page_size=fp.TILE_BYTES[FP32])
                for index in (21, 22)
            ],
        ),
    ]
    acc = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]  # noqa: E731
    at = lambda tensors: [t.buffer_address() for t in tensors]  # noqa: E731
    reads = [convolved, projected, constants, norm, state, buffers.k, buffers.delta, buffers.decays, buffers.counts]
    writes = [state, buffers.k, buffers.delta, buffers.decays, buffers.counts, out]
    first = [QK_WIDTH // TILE, 2 * QK_WIDTH // TILE, QKV_TILES, A_COLUMN // TILE, B_COLUMN // TILE]
    kernels = [
        fp.reader_kernel(
            _source("solve_reader.cpp"),
            cores,
            [rows, HEADS, *first, *acc(reads)],
            [(core, [*at(reads), head, lane]) for core, (head, lane) in placed],
        ),
        fp.compute_kernel(
            _source("solve_compute.cpp"),
            cores,
            [rows, lanes * rows],
            defines=[("INP_FLOAT32", "1")],
            fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest=True,
            unpack_to_dest_fp32=(5, 7, 26, 28),
        ),
        fp.writer_kernel(
            _source("solve_writer.cpp"),
            cores,
            [rows, HEADS, lanes, *acc(writes)],
            [(core, [*at(writes), head, lane]) for core, (head, lane) in placed],
        ),
    ]
    meta = fp.program_meta(NAME, "solve", outputs=((out, 3),))
    io = [convolved, projected, constants, norm, state, buffers.k, buffers.delta, buffers.decays, buffers.counts, out]
    semaphores = [fp.semaphore_descriptor(0, cores)]
    fp.run_program(io, fp.program_descriptor(kernels, cbs, semaphores=semaphores), meta=meta)
    return out


def rows_body(gdn, full_hidden, rows_state, state):
    """The lanes' rows body between the gather and the result (``gdn_rows_scan.rows_body_scan_lanes``' contract)."""

    buffers: Buffers = rows_state.lane_buffers
    if buffers.counts is None:
        raise RuntimeError(f"{NAME} needs the pass's committed-rows tensor on its buffers")
    valid = buffers.lanes * buffers.rows
    # the interleaved gather (forward_rows_lanes): both projections stream their weights on fused.row_linear
    streamed = full_hidden.memory_config() == ttnn.L1_MEMORY_CONFIG
    fidelity = gdn.projection_compute_config.math_fidelity
    if streamed:
        projected = row_linear.linear(full_hidden, gdn.weights.qkvzab, valid, fidelity=fidelity)
    else:
        projected = ttnn.linear(
            full_hidden,
            gdn.weights.qkvzab,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=gdn.in_proj_program_config,
            compute_kernel_config=gdn.projection_compute_config,
        )
    convolved = convolve(
        projected,
        rows_state.qkv,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.counts,
        lanes=buffers.lanes,
        rows=buffers.rows,
    )
    gated = solve(
        convolved,
        projected,
        buffers.constants,
        gdn.weights.norm,
        state.recurrent,
        buffers,
        ttnn.L1_MEMORY_CONFIG if streamed else gdn.out_proj_act_memory_config,
    )
    ttnn.deallocate(projected)
    ttnn.deallocate(convolved)
    if streamed:
        partial = row_linear.linear(gated, gdn.weights.out, valid, fidelity=fidelity)
        ttnn.deallocate(gated)
        output = gdn._reduce_scatter_tile(partial, full_hidden, valid_rows=valid)  # consumes the partial
    else:
        output = gdn._out_proj_tile(gated, full_hidden)  # consumes the gated tile
    ttnn.deallocate(full_hidden)
    return output, None
