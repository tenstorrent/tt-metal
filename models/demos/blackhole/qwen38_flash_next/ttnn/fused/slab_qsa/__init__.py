# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""QSA of a prefill slab: the block selection's two row programs and the attention.

Selection.  Each device scores a quarter of the slab's rows with all four index heads (the all-gathered index queries), so no
score crosses the fabric: ``hide_future`` cuts the scores causally in place, the top-k ranks them, ``block_bits`` turns the
ids into one bit per compressed block, and only those bits are all-gathered.

Attention (``attend``).  The rows of a query tile select largely the same blocks, and a slab has 64 query tiles that share
one set of keys and values, so the program streams every cache row once: feeder cores read the ROW_MAJOR ``[v | k]`` rows,
tilize them and multicast each 256-row chunk to all attention cores.  An attention core holds a few (query tile, head) units
and, per chunk, forms ``exp(q k^T)`` over the key tiles in which one of its rows selected a block, 0 for the keys a row did
not select, and accumulates ``p V`` and ``sum p`` in fp32.  It takes q and its gate in place from the fused projection and
returns the gated token-major rows of the output projection.
"""

from __future__ import annotations

import struct

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp

NAME = "slab_qsa"
HEADS = 6
DIM_TILES = 8
CHUNK_TILES = 8
KV_TILES = 2 * CHUNK_TILES * DIM_TILES
KV_SLOTS = 2
PART_ROWS = 4096  # query rows of one attention program: their state is resident in the attention cores
UNITS_MAX = 7  # units (query tile, head) whose state fits an attention core's L1 beside the model's resident buffers
HIDE_TILES, FIXED_TILES = 2, 8  # attn_common.h
FEEDERS = 6  # cores of the last grid column that feed the keys and values; the rest of the grid attends
BITS_WINDOW = 16  # chunks of selection bits an attention core reads at a time
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
SEM_CREDIT, SEM_TURN, SEM_SLOT = 0, 1, 2


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _split(units: int, cores: list) -> list:
    n = min(units, len(cores))
    base, extra = divmod(units, n)
    out, first = [], 0
    for i in range(n):
        count = base + (i < extra)
        out.append((cores[i], first, count))
        first += count
    return out


def _all_cores(mesh) -> list:
    grid = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]


def _set(cores) -> ttnn.CoreRangeSet:
    return fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores])


def _accessors(*tensors) -> list:
    return [a for t in tensors for a in fp.accessor_args(t)]


def hide_future(scores, position_scalar, *, slab_rows: int) -> None:
    """``scores`` ``[1, 1, slab_rows / TP, blocks]`` ROW_MAJOR bf16, in place: device d's rows are the slab's rows from
    ``d * slab_rows / TP``; the columns at or past a row's complete blocks become -inf."""

    mesh, local = scores.device(), int(scores.shape[-2])
    work = _split(local, _all_cores(mesh))
    cores = _set([c for c, _f, _n in work])
    program = ttnn.MeshProgramDescriptor()
    for rank in range(TP_SIZE):
        coordinate = ttnn.MeshCoordinate(0, rank)
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(
            [
                fp.writer_kernel(
                    fp.kernel_source(NAME, "hide_future.cpp"), cores, _accessors(position_scalar, scores),
                    [(c, [position_scalar.buffer_address(), scores.buffer_address(), rank * local, f, n]) for c, f, n in work],
                    named=dict(rows=slab_rows),
                )
            ],
            [fp.cb_descriptor(0, U32, 4 * 64 + slab_rows // 2 + 64, 1, cores)],
        )  # fmt: skip
    ttnn.generic_op([position_scalar, scores], program)


def block_bits(ids, blocks: int):
    """``[1, 1, rows, blocks / 32]`` UINT32 ROW_MAJOR from the top-k ids: bit b of a row = block b is selected."""

    mesh, rows, top_k = ids.device(), int(ids.shape[-2]), int(ids.shape[-1])
    words = -(-blocks // 32)
    out = fp.allocate((1, 1, rows, words), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    work = _split(rows, _all_cores(mesh))
    cores = _set([c for c, _f, _n in work])
    program = fp.program_descriptor(
        [
            fp.writer_kernel(
                fp.kernel_source(NAME, "block_bits.cpp"), cores, _accessors(ids, out),
                [(c, [ids.buffer_address(), out.buffer_address(), f, n]) for c, f, n in work],
                named=dict(top_k=top_k, words=words),
            )
        ],
        [fp.cb_descriptor(0, U32, top_k * 4 + words * 4 + 192, 1, cores)],
    )  # fmt: skip
    ttnn.generic_op([ids, out], program)
    return fp.stamp_topology(out, ids, 2)


def _rectangles(mesh, grid) -> list:
    """The attention cores as NoC rectangles (x0, y0, x1, y1, cores) that hold no other core."""

    columns, rows = grid.x - 1, grid.y
    xs = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(columns)]
    ys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(rows)]
    if ys != list(range(ys[0], ys[0] + rows)):
        raise RuntimeError(f"the worker rows are not contiguous on the NoC: {ys}")
    out, start = [], 0
    for i in range(1, columns + 1):
        if i == columns or xs[i] != xs[i - 1] + 1:
            out.append((xs[start], ys[0], xs[i - 1], ys[-1], (i - start) * rows))
            start = i
    if rows > FEEDERS:  # the last column's below the feeders
        last = mesh.worker_core_from_logical_core(ttnn.CoreCoord(columns, 0)).x
        out.append((last, ys[FEEDERS], last, ys[-1], rows - FEEDERS))
    return out


def _part_rows(grid) -> int:
    """The query rows of one attention program: ``PART_ROWS``, or a query tile per attention core on a grid too small for them."""

    cores = grid.x * grid.y - FEEDERS
    return PART_ROWS if PART_ROWS // 32 * HEADS <= UNITS_MAX * cores else 32 * cores


def attend(projection, qg_first: int, kv_cache, bits, position_scalar, cos, sin, q_norm_weight, *, epsilon: float,
           memory_config=ttnn.DRAM_MEMORY_CONFIG):  # fmt: skip
    """``[1, 1, rows, 1536]`` bf16: the gated sparse attention rows, heads side by side.

    ``projection``: the fused projection's rows, whose tile columns from ``qg_first`` are ``[q_h | gate_h]`` per local head;
    ``kv_cache`` ``[1, 1, context, 512]`` ROW_MAJOR ``[v | k]`` with this slab's rows written; ``bits`` from
    :func:`block_bits` over every row of the slab; ``cos`` / ``sin`` the rows' rotary tiles."""

    mesh, all_rows = projection.device(), int(projection.shape[-2])
    out = fp.allocate((1, 1, all_rows, HEADS * DIM_TILES * 32), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    part_rows = _part_rows(mesh.compute_with_storage_grid_size())
    for first in range(0, all_rows, part_rows):
        rows = min(part_rows, all_rows - first)
        _attend_rows(
            projection, qg_first, kv_cache, bits, position_scalar, cos, sin, q_norm_weight, out, first, rows, epsilon
        )
    return fp.stamp_topology(out, projection, 3)


def _attend_rows(
    projection, qg_first, kv_cache, bits, position_scalar, cos, sin, q_norm_weight, out, first_row, rows, epsilon
):
    """:func:`attend` for the slab's rows ``[first_row, first_row + rows)``, over the keys up to their end."""

    mesh = projection.device()
    grid = mesh.compute_with_storage_grid_size()
    feeders = [ttnn.CoreCoord(grid.x - 1, y) for y in range(FEEDERS)]
    taken = {(c.x, c.y) for c in feeders}
    attention = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    units = rows // 32 * HEADS
    rects = _rectangles(mesh, grid)
    if units <= rects[0][4]:  # few units fit in the first rectangle: each chunk is then sent once
        rects = rects[:1]
        attention = [c for c in attention if c.x < rects[0][4] // grid.y]
    first_unit = first_row // 32 * HEADS
    all_set = _set(attention + feeders)
    # A slab with fewer units than cores leaves the last ones idle: they hold the buffers the chunks land in and give no credit.
    work = [(c, first_unit + f, n) for c, f, n in _split(units, attention)]
    attention = attention[: len(work)]
    units_max = max(n for _c, _f, n in work)
    query_tiles_max = max((f + n - 1) // HEADS - f // HEADS + 1 for _c, f, n in work)
    attention_set, feeder_set = _set(attention), _set(feeders)
    noc = lambda core: (lambda v: (int(v.x), int(v.y)))(mesh.worker_core_from_logical_core(core))
    feeder_xy = [noc(c) for c in feeders]
    named = dict(
        rows=first_row + rows, feeders=len(feeders), attention_cores=len(attention), projection_tiles=int(projection.shape[-1]) // 32,
        qg_first=qg_first, units_max=units_max, query_tiles_max=query_tiles_max, bits_window=BITS_WINDOW,
        sem_credit=SEM_CREDIT, sem_turn=SEM_TURN, sem_slot=SEM_SLOT, eps=_bits(epsilon),
    )  # fmt: skip
    tile = fp.TILE_BYTES
    cb = lambda index, dtype, pages, cores: fp.cb_descriptor(index, dtype, tile[dtype], pages, cores)
    raw = lambda index, page, pages, cores: fp.cb_descriptor(index, U32, page, pages, cores)

    def pair(index: int, later: int, pages: int):
        """Two buffers of an attention core in one allocation: ``later`` is used once ``index`` no longer is."""

        both = cb(index, BF16, pages, attention_set)
        both.format_descriptors = [*both.format_descriptors, *cb(later, BF16, pages, attention_set).format_descriptors]
        return both

    cbs = [
        cb(0, BF16, KV_SLOTS * KV_TILES, all_set),  # first: one address on every core
        raw(6, 64, 1, all_set),
        raw(19, 64, 1, all_set),
        pair(1, 2, DIM_TILES),  # the raw queries at the start | the gates at the end
        cb(3, BF16, 2 * 4, attention_set),
        cb(4, BF16, DIM_TILES, attention_set),
        cb(5, BF16, 1, attention_set),
        cb(7, BF16, 2 * query_tiles_max * HIDE_TILES, attention_set),
        raw(8, 64, 2, attention_set),
        cb(9, BF16, units_max * DIM_TILES, attention_set),
        pair(10, 16, 2 * CHUNK_TILES),  # the probabilities | the output
        cb(15, BF16, FIXED_TILES, attention_set),
        cb(11, FP32, units_max * (DIM_TILES + 1), attention_set),
        cb(12, FP32, 2, attention_set),
        pair(14, 13, DIM_TILES),  # the normalized queries | the gates' sigmoids
        raw(20, 128 + query_tiles_max * 32 * BITS_WINDOW * CHUNK_TILES, 1, attention_set),
        cb(17, BF16, KV_TILES, feeder_set),
        cb(18, BF16, KV_TILES, feeder_set),
        raw(20, 64, 1, feeder_set),
    ]
    source = lambda file: fp.kernel_source(NAME, file)
    at = lambda *tensors: [t.buffer_address() for t in tensors]
    flat_xy = [v for xy in feeder_xy for v in xy]
    turn = lambda i: feeder_xy[(i + 1) % len(feeders)]
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                source("feeder_reader.cpp"), feeder_set, _accessors(position_scalar, kv_cache),
                [(c, [*at(position_scalar, kv_cache), i]) for i, c in enumerate(feeders)], named=named,
            ),
            fp.compute_kernel(source("feeder_compute.cpp"), feeder_set, [], [], named=named, fidelity=ttnn.MathFidelity.LoFi),
            fp.writer_kernel(
                source("feeder_writer.cpp"), feeder_set, _accessors(position_scalar),
                [(c, [*at(position_scalar), i, *turn(i), len(rects), *[v for r in rects for v in r]]) for i, c in enumerate(feeders)],
                named=named,
            ),
            fp.reader_kernel(
                source("attn_reader.cpp"), attention_set, _accessors(position_scalar, projection, cos, sin, q_norm_weight),
                [(c, [*at(position_scalar, projection, cos, sin, q_norm_weight), f, n, *flat_xy]) for c, f, n in work], named=named,
            ),
            fp.writer_kernel(
                source("attn_masks.cpp"), attention_set, _accessors(position_scalar, bits, out),
                [(c, [*at(position_scalar, bits, out), f, n]) for c, f, n in work], named=named,
            ),
            fp.compute_kernel(
                source("attn_compute.cpp"), attention_set, [], [(c, [n, f % HEADS]) for c, f, n in work], named=named,
                fidelity=ttnn.MathFidelity.HiFi3, fp32_dest=True,
            ),
        ],
        cbs,
        [fp.semaphore_descriptor(i, all_set) for i in range(SEM_SLOT + KV_SLOTS)],
    )  # fmt: skip
    ttnn.generic_op([position_scalar, projection, kv_cache, bits, cos, sin, q_norm_weight, out], program)
