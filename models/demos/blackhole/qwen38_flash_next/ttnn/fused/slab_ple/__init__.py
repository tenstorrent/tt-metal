# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab's PLE injection on branch-major rows ``[1, 4, T, 640]`` (ple.py keeps token-major tiles of four real rows).

Per (branch b, token t) the PLE needs global sums over the 2560 hidden columns: of key^2 and query^2 (the RMS norms), of
key x query x both norm scales (the gate) and of value^2 (the norm of value x gate).  ``statistics`` puts the device's shares
in one tile, one gather makes them global, and ``gated_rows`` and ``convolved_rows`` do the rest on each device."""

from __future__ import annotations

import struct

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp

NAME = "slab_ple"
BRANCHES, HIDDEN, HIDDEN_WIDTH, TAPS = 4, 20, 2560, 4
BF16, FP32 = ttnn.bfloat16, ttnn.float32


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _run(files, reader_tensors, writer_tensors, cbs, *, tile_rows: int, named=(), fp32_cbs=()):
    """One program over the (branch, tile row) units, in branch order."""

    mesh, units = writer_tensors[0].device(), BRANCHES * tile_rows
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:units]
    work = [(c, i * units // len(cores), (i + 1) * units // len(cores)) for i, c in enumerate(cores)]
    core_set = fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores])
    named = dict(hidden=HIDDEN, tile_rows=tile_rows, devices=TP_SIZE, branches=BRANCHES, taps=TAPS, **dict(named))
    source = lambda file: fp.kernel_source(NAME, file)
    at = lambda tensors: [t.buffer_address() for t in tensors]
    accessors = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]
    reader, compute, writer = files
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                source(reader), core_set, accessors(reader_tensors), [(c, [*at(reader_tensors), a, b]) for c, a, b in work],
                named=named,
            ),
            fp.writer_kernel(
                source(writer), core_set, accessors(writer_tensors), [(c, [*at(writer_tensors), a, b]) for c, a, b in work],
                named=named,
            ),
            fp.compute_kernel(
                source(compute), core_set, [], [(c, [a, b]) for c, a, b in work], named=named,
                fp32_dest=True, unpack_to_dest_fp32=fp32_cbs,
            ),
        ],
        [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, core_set) for index, dtype, pages in cbs],
    )  # fmt: skip
    ttnn.generic_op([*reader_tensors, *writer_tensors], program)


def _allocate(like, width: int, dtype, memory_config):
    return fp.allocate((1, BRANCHES, int(like.shape[-2]), width), dtype, ttnn.TILE_LAYOUT, like.device(), memory_config)


def statistics(key, query, value, dot_scale):
    """``[1, 4, T, 32]`` fp32: columns 0..3 = this device's sums of key^2, query^2, key query dot_scale and value^2.  ``key``:
    ``[1, 1, T, 4 x 640]`` branch by branch; ``query`` ``[1, 4, T, 640]``; ``value`` ``[1, 1, T, 640]``; ``dot_scale``
    ``[1, 4, 32, 640]``, one row repeated."""

    out = _allocate(query, 32, FP32, ttnn.L1_MEMORY_CONFIG)
    _run(
        ("statistics_reader.cpp", "statistics_compute.cpp", "tiles_writer.cpp"), [key, query, value, dot_scale], [out],
        [(0, BF16, 2 * HIDDEN), (1, BF16, 2 * HIDDEN), (2, BF16, 2 * HIDDEN), (3, BF16, 2 * HIDDEN), (4, BF16, 4),
         (5, BF16, HIDDEN), (6, FP32, 4), (16, FP32, 2)],
        tile_rows=int(query.shape[-2]) // 32, named=dict(run=1),
    )  # fmt: skip
    return fp.stamp_topology(out, query, 3)


def gated_rows(gathered, value, conv_scale, *, epsilon: float, memory_config=ttnn.L1_MEMORY_CONFIG):
    """``(gated, normalized)``, each ``[1, 4, T, 640]`` bf16: ``value x c`` with ``c = sigmoid(sign(g) sqrt(max(|g|, 1e-6)))`` of
    the gate ``g``, and its RMS norm times ``conv_scale``.  ``gathered``: the devices' :func:`statistics` side by side.
    """

    gated, normalized = (_allocate(gathered, HIDDEN * 32, BF16, memory_config) for _ in range(2))
    _run(
        ("gated_reader.cpp", "gated_compute.cpp", "gated_writer.cpp"), [gathered, value, conv_scale], [gated, normalized],
        [(0, FP32, 2 * TP_SIZE), (1, BF16, 2 * HIDDEN), (2, BF16, 2 * HIDDEN), (3, BF16, 4), (4, FP32, 1), (5, FP32, 1),
         (6, FP32, 1), (16, BF16, 8), (17, BF16, 8)],
        tile_rows=int(gathered.shape[-2]) // 32,
        named=dict(inv_width=_bits(1 / HIDDEN_WIDTH), eps=_bits(epsilon), scale=_bits(HIDDEN_WIDTH**-0.5), floor=_bits(1e-6)),
    )  # fmt: skip
    return fp.stamp_topology(gated, value, 3), fp.stamp_topology(normalized, value, 3)


def convolved_rows(residual, gated, normalized, tail, taps, *, memory_config=ttnn.L1_MEMORY_CONFIG):
    """``residual + gated + silu(conv)``: row t of the convolution sums ``taps[k] x normalized[t - 9 + 3 k]``; ``tail``
    ``[1, 4, 32, 640]`` holds the nine rows before the slab in rows 23..31.  ``taps``: ``[1, 16, 32, 640]``, tap by branch.
    """

    out = _allocate(residual, HIDDEN * 32, BF16, memory_config)
    # CB 4 holds one branch's taps: the compute pops them before it waits for the next branch's, and only a core whose run
    # crosses a branch refills (two of 110 cores at 2048 rows, none of 120).  Four whole-slab tensors are live in L1 here.
    _run(
        ("convolved_reader.cpp", "convolved_compute.cpp", "tiles_writer.cpp"), [residual, gated, normalized, tail, taps], [out],
        [(0, BF16, 2 * HIDDEN), (1, BF16, 2 * HIDDEN), (2, BF16, 2 * HIDDEN), (3, BF16, 2 * HIDDEN), (4, BF16, TAPS * HIDDEN),
         (5, BF16, 2 * (TAPS - 1)), (6, FP32, 4), (16, BF16, 8)],
        tile_rows=int(residual.shape[-2]) // 32, named=dict(run=HIDDEN), fp32_cbs=(6,),
    )  # fmt: skip
    return fp.stamp_topology(out, residual, 3)
