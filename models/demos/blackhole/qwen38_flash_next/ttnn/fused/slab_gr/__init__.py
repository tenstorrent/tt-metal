# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The gated residual of a prefill slab: its elementwise work as five programs over all cores.

``read`` (``GR.read_rows`` for a slab) is ``load`` -> all-gather -> ``down`` -> all-gather -> ``up`` over sliced cores, or on a grid
too small for them ``stats`` -> all-gather -> ``norm`` -> down projection -> all-gather -> ``low_rank`` -> up projection -> ``gate``; ``write`` adds the block output into the residual.  Each program does in one pass
over its tiles, accumulating in the 32-bit DEST, what the composed chain does as five to eight ops with a DRAM round trip
between each two; the projections and the two all-gathers stay ttnn ops.  Work is split by tile runs over the whole grid.

Layouts (interleaved tiles, T = row tiles, H = 20 local hidden tiles, B = 4 branches): the residual and the statistics are
branch-major (page ``(b * T + t) * width + c``), the rows of the projections flat (page ``t * B * H + b * H + c``).
"""

from __future__ import annotations

import struct

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp

NAME = "slab_gr"
BRANCHES = 4
HIDDEN = 20  # local hidden tiles
HIDDEN_WIDTH = 2560
RANK_TILES = 10
PARTIAL_TILES = 12  # the projections' low-rank row: ten rank tiles, the injection tile, a zero tile
BLOCK = 4  # tiles of one DEST window
BF16, FP32 = ttnn.bfloat16, ttnn.float32
MOVED = (
    ttnn.bfloat8_b
)  # what the devices send each other: a gather of a slab's rows takes the links' time for its bytes
L1 = ttnn.L1_MEMORY_CONFIG
FIDELITY = ttnn.MathFidelity.HiFi4  # as the composed chain; the programs wait on the NoC, so it costs nothing


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _grid(mesh):
    grid = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]


def _split(units: int, cores: list) -> list:
    """(core, first unit, units) as evenly as possible, cores with work only."""

    n = min(units, len(cores))
    base, extra = divmod(units, n)
    out, first = [], 0
    for i in range(n):
        count = base + (i < extra)
        out.append((cores[i], first, count))
        first += count
    return out


def _run(mesh, units, kernels, cbs, reader_tensors, writer_tensors, named, *, fp32_cbs=()):
    """One program: ``kernels`` = (reader, compute, writer) files; the dataflow kernels get their tensors' addresses, then
    (first unit, units); the compute kernel the unit count."""

    work = _split(units, _grid(mesh))
    cores = fp.core_rectangle([fp.CoreWork(c, f, n) for c, f, n in work])
    source = lambda file: fp.kernel_source(NAME, file)
    addresses = lambda tensors: [t.buffer_address() for t in tensors]
    accessors = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]
    reader, compute, writer = kernels
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                source(reader), cores, accessors(reader_tensors),
                [(c, [*addresses(reader_tensors), f, n]) for c, f, n in work], named=named,
            ),
            fp.writer_kernel(
                source(writer), cores, accessors(writer_tensors),
                [(c, [*addresses(writer_tensors), f, n]) for c, f, n in work], named=named,
            ),
            fp.compute_kernel(
                source(compute), cores, [], [(c, [n, f]) for c, f, n in work], named=named,
                fidelity=FIDELITY, fp32_dest=True, unpack_to_dest_fp32=fp32_cbs,
            ),
        ],
        [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in cbs],
    )  # fmt: skip
    ttnn.generic_op([*reader_tensors, *writer_tensors], program)


def _rows_tiles(tensor) -> int:
    return int(tensor.shape[2]) // fp.TILE


def stats(residual):
    """``[1, 1, T, 32]`` fp32 L1: column 4 b = branch b's local sum of squares of each row."""

    tile_rows = _rows_tiles(residual)
    out = fp.allocate((1, 1, tile_rows * 32, 32), FP32, ttnn.TILE_LAYOUT, residual.device(), L1)
    _run(
        residual.device(), BRANCHES * tile_rows, ("stats_reader.cpp", "stats_compute.cpp", "stats_writer.cpp"),
        [(0, BF16, 2 * HIDDEN), (1, BF16, 1), (2, FP32, 1), (16, FP32, 2)],
        [residual], [out], dict(hidden=HIDDEN, tile_rows=tile_rows),
    )  # fmt: skip
    return fp.stamp_topology(out, residual, 3)


def norm(residual, gathered_stats, gamma_rows, *, epsilon: float, memory_config=L1):
    """``[1, 1, T, 2560]`` bf16 flat rows: every branch's RMS-normalized local hidden times gamma (``norm_scale_rows``)."""

    tile_rows = _rows_tiles(residual)
    out = fp.allocate(
        (1, 1, tile_rows * 32, BRANCHES * HIDDEN * 32), BF16, ttnn.TILE_LAYOUT, residual.device(), memory_config
    )
    _run(
        residual.device(), BRANCHES * tile_rows * HIDDEN // BLOCK, ("norm_reader.cpp", "norm_compute.cpp", "norm_writer.cpp"),
        [(0, BF16, 8 * BLOCK), (1, FP32, 2 * TP_SIZE), (2, FP32, 2 * HIDDEN), (3, FP32, 1), (4, BF16, BRANCHES), (16, BF16, 4 * BLOCK)],
        [residual, gathered_stats, gamma_rows], [out],
        dict(hidden=HIDDEN, block=BLOCK, tile_rows=tile_rows, devices=TP_SIZE, branches=BRANCHES,
             inv_width=_bits(1.0 / HIDDEN_WIDTH), eps=_bits(epsilon)),
    )  # fmt: skip
    return fp.stamp_topology(out, residual, 3)


def low_rank(gathered_partials, *, memory_config=L1):
    """The devices' ``[4, 1, T, 384]`` partials summed: ``silu`` of the rank columns (zero past them) as the up projection's
    ``[1, 1, T, 384]`` input, and the branches' injection coefficients ``2 sigmoid(x)`` as ``[1, 4, T, 1]``."""

    mesh, tile_rows = gathered_partials.device(), _rows_tiles(gathered_partials)
    rank = fp.allocate((1, 1, tile_rows * 32, PARTIAL_TILES * 32), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    inject = fp.allocate(
        (1, BRANCHES, tile_rows * 32, 32), BF16, ttnn.TILE_LAYOUT, mesh
    )  # outlives the pass: not in L1's middle
    used = RANK_TILES + 1
    dtype = gathered_partials.dtype
    _run(
        mesh, tile_rows * used, ("lowrank_reader.cpp", "lowrank_compute.cpp", "lowrank_writer.cpp"),
        [(0, dtype, 4 * TP_SIZE), (1, BF16, BRANCHES + 1), (16, BF16, 4), (17, BF16, 2)],
        [gathered_partials], [rank, inject],
        dict(width=PARTIAL_TILES, used=used, tile_rows=tile_rows, devices=TP_SIZE, branches=BRANCHES),
        fp32_cbs=(0,) if dtype == FP32 else (),
    )  # fmt: skip
    fp.stamp_topology(rank, gathered_partials)
    return rank, fp.stamp_topology(inject, gathered_partials)


def gate(up, normalized, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``[1, 1, T, 640]`` bf16: the sum over the branches of ``normalized x sigmoid(up)``."""

    tile_rows = _rows_tiles(up)
    out = fp.allocate((1, 1, tile_rows * 32, HIDDEN * 32), BF16, ttnn.TILE_LAYOUT, up.device(), memory_config)
    group = BLOCK * BRANCHES
    _run(
        up.device(), tile_rows * HIDDEN // BLOCK, ("gate_reader.cpp", "gate_compute.cpp", "run_writer.cpp"),
        [(0, BF16, 2 * group), (1, BF16, 2 * group), (2, BF16, group), (16, BF16, 2 * BLOCK)],
        [up, normalized], [out], dict(hidden=HIDDEN, block=BLOCK, branches=BRANCHES),
    )  # fmt: skip
    return fp.stamp_topology(out, normalized, 3)


def write(residual, block_rows, coefficients, *, memory_config=L1):
    """``[1, 4, T, 640]`` bf16: ``residual + block_rows x coefficient[branch]``."""

    tile_rows = _rows_tiles(residual)
    out = fp.allocate(
        (1, BRANCHES, tile_rows * 32, HIDDEN * 32), BF16, ttnn.TILE_LAYOUT, residual.device(), memory_config
    )
    _run(
        residual.device(), BRANCHES * tile_rows * HIDDEN // BLOCK,
        ("write_reader.cpp", "write_compute.cpp", "run_writer.cpp"),
        [(0, BF16, 8 * BLOCK), (1, block_rows.dtype, 8 * BLOCK), (2, BF16, 8), (16, BF16, 4 * BLOCK)],
        [residual, block_rows, coefficients], [out], dict(hidden=HIDDEN, block=BLOCK, tile_rows=tile_rows),
    )  # fmt: skip
    return fp.stamp_topology(out, residual, 3)


# ---------------------------------------------------------------- the read as three programs over sliced cores
#
# ``load`` (the residual into L1 and its statistics), ``down`` (normalize and project) and ``up`` (low rank, project back, gate) keep one core layout: a slice is a branch's half (10 hidden
# tiles), served by one core of each group; a group holds a share of the row tiles, and a grid has as many as it has cores for (13 of
# 110).  So a core needs one 10-tile-wide block of each weight, its residual tiles and then the normalized ones stay in its L1 between the programs, and
# only partial sums move, inside a group of eight (four) cores.
SLICE, SLICES = 10, 8
GROUPS_MIN = 13  # fewer would hold more normalized rows each than fit beside the decode programs' persistent buffers


def _groups(mesh) -> int:
    grid = mesh.compute_with_storage_grid_size()
    return int(grid.x) * int(grid.y) // SLICES


def supports_slices(mesh) -> bool:
    return _groups(mesh) >= GROUPS_MIN


def _member(mesh, s: int, group: int):
    """The slices' cores follow one another in row-major order."""

    y, x = divmod(s * _groups(mesh) + group, int(mesh.compute_with_storage_grid_size().x))
    return ttnn.CoreCoord(x, y)


def _slice_cores(mesh):
    """Every slice's cores: whole grid rows, then the start of the next."""

    grid = mesh.compute_with_storage_grid_size()
    rows, rest = divmod(SLICES * _groups(mesh), int(grid.x))
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, rows - 1))]
    if rest:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows), ttnn.CoreCoord(rest - 1, rows)))
    return ttnn.CoreRangeSet(ranges)


def _slice_layout(mesh, tile_rows: int) -> list:
    """(core, slice, group, first row tile, row tiles) of every core."""

    groups = _groups(mesh)
    base, extra = divmod(tile_rows, groups)
    share = [(g * base + min(g, extra), base + (g < extra)) for g in range(groups)]
    return [(_member(mesh, s, g), s, g, *share[g]) for s in range(SLICES) for g in range(groups)]


def _slice_shares(mesh) -> dict:
    """Per (slice, group) the runtime arguments of slices.h ``WeightBlock``."""

    out, groups = {}, _groups(mesh)
    for s in range(SLICES):
        cores = [mesh.worker_core_from_logical_core(_member(mesh, s, g)) for g in range(groups)]
        places = [int(c.x) | int(c.y) << 16 for c in cores]
        out.update({(s, g): [g, *places] for g in range(groups)})
    return out


def _slice_xy(mesh, slices, group: int) -> list:
    cores = [mesh.worker_core_from_logical_core(_member(mesh, s, group)) for s in slices]
    return [v for c in cores for v in (int(c.x), int(c.y))]


def _slice_program(mesh, kernels, reader, writer, compute, reader_tensors, writer_tensors, cbs, named, semaphores: int, *,
                   hidden=(HIDDEN, HIDDEN, HIDDEN), fidelity=ttnn.MathFidelity.HiFi3):  # fmt: skip
    """``hidden``: what the reader, the writer and the compute kernel take for the residual's width."""

    cores, named = _slice_cores(mesh), dict(named, groups=_groups(mesh))
    source = lambda file: fp.kernel_source(NAME, file)
    accessors = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]
    descriptors = []
    for index, dtype, pages in cbs:
        if isinstance(dtype, ttnn.Tensor):
            descriptors.append(ttnn.cb_descriptor_from_sharded_tensor(index, dtype))
        else:
            descriptors.append(fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores))
    program = fp.program_descriptor(
        [
            fp.reader_kernel(source(kernels[0]), cores, accessors(reader_tensors), reader, named=dict(named, hidden=hidden[0])),
            fp.writer_kernel(source(kernels[1]), cores, accessors(writer_tensors), writer, named=dict(named, hidden=hidden[1])),
            fp.compute_kernel(source(kernels[2]), cores, [], compute, named=dict(named, hidden=hidden[2]), fidelity=fidelity, fp32_dest=True,
                              bfp8_pack_precise=True),
        ],
        descriptors,
        [fp.semaphore_descriptor(i, cores) for i in range(semaphores)],
    )  # fmt: skip
    resident = list({t.buffer_address(): t for _i, t, _p in cbs if isinstance(t, ttnn.Tensor)}.values())
    ttnn.generic_op([*reader_tensors, *writer_tensors[1:], *resident, writer_tensors[0]], program)


def load(residual):
    """``(statistics, resident)``: ``[1, 1, T, 32]`` fp32 L1, column 4 s = the sum of squares of each row over slice s, and the residual
    tiles, each in the L1 of the core that serves it, for :func:`down`."""

    mesh, tile_rows = residual.device(), _rows_tiles(residual)
    layout, most = _slice_layout(mesh, tile_rows), -(-tile_rows // _groups(mesh))
    resident = fp.allocate(
        (1, 1, len(layout) * most * 32, SLICE * 32), BF16, ttnn.TILE_LAYOUT, mesh,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(_slice_cores(mesh), (most * 32, SLICE * 32), ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )  # fmt: skip
    out = fp.allocate((1, 1, tile_rows * 32, 32), FP32, ttnn.TILE_LAYOUT, mesh, L1)
    _slice_program(
        mesh, ("load_reader.cpp", "load_writer.cpp", "stats_compute.cpp"),
        [(c, [residual.buffer_address(), f, n, s // 2, s % 2 * SLICE]) for c, s, g, f, n in layout],
        [(c, [out.buffer_address(), f, n, s]) for c, s, g, f, n in layout],
        [(c, [n]) for c, s, g, f, n in layout],
        [residual], [out], [(0, resident, 0), (1, BF16, 1), (2, FP32, 1), (16, FP32, 2)],
        dict(tile_rows=tile_rows, slice=SLICE), 0, hidden=(HIDDEN, SLICE, SLICE), fidelity=FIDELITY,
    )  # fmt: skip
    return fp.stamp_topology(out, residual, 3), resident


def down(resident, gathered_stats, gamma_rows, weight, reference, *, epsilon: float, memory_config=L1):
    """``(partial, normalized)``: this device's part of the low rank, ``[1, 1, T, 352]`` bfp8 (ten rank tiles, the injection tile), and the
    normalized rows the ``up`` program takes, in the place of :func:`load`'s ``resident``.  ``reference``: the residual.
    """

    mesh, tile_rows, normalized = resident.device(), _rows_tiles(reference), resident
    columns, layout, most = RANK_TILES + 1, _slice_layout(mesh, tile_rows), -(-tile_rows // _groups(mesh))
    out = fp.allocate((1, 1, tile_rows * 32, columns * 32), MOVED, ttnn.TILE_LAYOUT, mesh, memory_config)
    shares, inputs, outputs = _slice_shares(mesh), [gathered_stats], [out, gamma_rows, weight]
    # rows of partials between compute and writer: a long slab's normalized tiles leave room for one beside the MTP decode's buffers
    parts = 2 if most <= 5 else 1
    at = lambda tensors: [t.buffer_address() for t in tensors]
    _slice_program(
        mesh, ("down_reader.cpp", "down_writer.cpp", "down_compute.cpp"),
        [(c, [*at(inputs), f, n, s // 2]) for c, s, g, f, n in layout],
        [(c, [*at(outputs), f, n, s, s * SLICE, *_slice_xy(mesh, range(SLICES), g), *shares[s, g]]) for c, s, g, f, n in layout],
        [(c, [n, s]) for c, s, g, f, n in layout],
        inputs, outputs,
        [(0, normalized, 0), (1, FP32, 2 * TP_SIZE), (2, FP32, SLICE), (3, FP32, 1), (4, BF16, 1), (5, weight.dtype, SLICE * columns),
         (6, normalized, 0), (7, FP32, parts * columns), (8, FP32, SLICES * columns), (16, MOVED, columns)],
        dict(slice=SLICE, tile_rows=tile_rows, devices=TP_SIZE, columns=columns, stride=PARTIAL_TILES, ahead=2,
             members=SLICES, inv_width=_bits(1.0 / HIDDEN_WIDTH), eps=_bits(epsilon)),
        3 + SLICES,
    )  # fmt: skip
    return fp.stamp_topology(out, reference, 3), normalized


def up(gathered_partials, normalized, weight, reference, *, dtype=BF16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``(block rows, coefficients)``: ``[1, 1, T, 640]`` in ``dtype``, the sum over the branches of ``normalized x sigmoid(silu(partials' sum) @
    weight)``, and the branches' injection coefficients ``2 sigmoid(x)`` as ``[1, 4, T, 1]``.  ``reference``: the residual.
    """

    mesh, tile_rows = gathered_partials.device(), _rows_tiles(gathered_partials)
    layout = _slice_layout(mesh, tile_rows)
    out = fp.allocate((1, 1, tile_rows * 32, HIDDEN * 32), dtype, ttnn.TILE_LAYOUT, mesh, memory_config)
    inject = fp.allocate(
        (1, BRANCHES, tile_rows * 32, 32), BF16, ttnn.TILE_LAYOUT, mesh
    )  # outlives the pass: not in L1's middle
    shares, outputs = _slice_shares(mesh), [out, inject, weight]
    addresses = [t.buffer_address() for t in outputs]
    _slice_program(
        mesh, ("up_reader.cpp", "up_writer.cpp", "up_compute.cpp"),
        [(c, [gathered_partials.buffer_address(), f, n, s]) for c, s, g, f, n in layout],
        [(c, [*addresses, f, n, s, s // 2, s % 2 * SLICE, *_slice_xy(mesh, range(SLICES), g),
              *_slice_xy(mesh, range(s % 2, SLICES, 2), g), *shares[s, g]]) for c, s, g, f, n in layout],
        [(c, [n, s, s // 2]) for c, s, g, f, n in layout],
        [gathered_partials], outputs,
        [(0, gathered_partials.dtype, TP_SIZE * (RANK_TILES + 1)), (1, BF16, RANK_TILES), (2, BF16, 1), (3, BF16, SLICES * RANK_TILES),
         (4, BF16, BRANCHES), (5, weight.dtype, RANK_TILES * SLICE), (6, normalized, 0), (7, FP32, 2 * SLICE), (8, FP32, BRANCHES * SLICE),
         (9, BF16, SLICE), (16, dtype, SLICE)],
        dict(slice=SLICE, tile_rows=tile_rows, devices=TP_SIZE, rank=RANK_TILES, stride=BRANCHES * HIDDEN, members=SLICES,
             branches=BRANCHES),
        4 + BRANCHES,
    )  # fmt: skip
    fp.stamp_topology(inject, gathered_partials)
    return fp.stamp_topology(out, reference, 3), inject
