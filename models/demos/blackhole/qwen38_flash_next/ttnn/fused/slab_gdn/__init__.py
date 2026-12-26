# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab GDN body's small tensors: the FIR history rows into and out of the pass and the per-head decay and write gates."""

from __future__ import annotations

import ttnn

from .. import program as fp

NAME = "slab_gdn"
HISTORY_ROWS = 3
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32


def history_rows(history):
    """``[1, 3, W]`` bf16 ROW_MAJOR L1: rows 0..2 of the ``[1, 1, 32, W]`` TILE history (the convolution op's layout)."""

    mesh, tiles = history.device(), int(history.shape[-1]) // 32
    out = fp.allocate((1, HISTORY_ROWS, tiles * 32), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    work = fp.split_work(tiles, mesh, cores=20)
    cores = fp.core_rectangle(work)
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                fp.kernel_source(NAME, "history_rows.cpp"), cores, [*fp.accessor_args(history), *fp.accessor_args(out)],
                [(w.core, [history.buffer_address(), out.buffer_address(), w.start, w.count]) for w in work],
                named=dict(history_rows=HISTORY_ROWS),
            )
        ],
        [fp.cb_descriptor(0, BF16, fp.TILE_BYTES[BF16], max(w.count for w in work) + 1, cores)],
    )  # fmt: skip
    ttnn.generic_op([history, out], program)
    return fp.stamp_topology(out, history, 2)


def gates_and_history(projected, history, row_mask, dt_bias, neg_exp_a, *, a_column: int, b_column: int, heads: int):
    """``(beta, log decay)``, each ``[1, 1, T, heads]`` fp32: ``sigmoid(b)`` and ``neg_exp_a * softplus(a + dt_bias)`` of the
    projection's ``a`` / ``b`` columns, zero on the rows ``row_mask`` pads; and into ``history`` in place the last three real
    rows of the projection's first columns."""

    mesh, rows, width = projected.device(), int(projected.shape[-2]), int(projected.shape[-1]) // 32
    tiles, columns = rows // 32, int(history.shape[-1]) // 32
    beta = fp.allocate((1, 1, rows, heads), FP32, ttnn.TILE_LAYOUT, mesh)
    decay = fp.allocate((1, 1, rows, heads), FP32, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    gate_cores = cores[: min(tiles, 5 * grid.x)]
    rest = cores[(len(gate_cores) + grid.x - 1) // grid.x * grid.x :][:40]
    split = lambda n, cs: [(c, i * n // len(cs), (i + 1) * n // len(cs)) for i, c in enumerate(cs)]
    gate_work, history_work = split(tiles, gate_cores), split(columns, rest)
    ranges = lambda cs: fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cs])
    gate_set, history_set = ranges(gate_cores), ranges(rest)
    at = lambda *tensors: [t.buffer_address() for t in tensors]
    accessors = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]
    source = lambda file: fp.kernel_source(NAME, file)
    tile = lambda index, dtype, pages, cs: fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cs)
    named = dict(
        width=width,
        a_tile=a_column // 32,
        b_tile=b_column // 32,
        heads=heads,
        tile_rows=tiles,
        history_rows=HISTORY_ROWS,
    )
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                source("gates_reader.cpp"), gate_set, accessors(projected, dt_bias, neg_exp_a),
                [(c, [*at(projected, dt_bias, neg_exp_a), a, b]) for c, a, b in gate_work], named=named,
            ),
            fp.compute_kernel(
                source("gates_compute.cpp"), gate_set, [], [(c, [b - a]) for c, a, b in gate_work],
                fp32_dest=True, unpack_to_dest_fp32=(1, 2),
            ),
            fp.writer_kernel(
                source("gates_writer.cpp"), gate_set, accessors(row_mask, beta, decay),
                [(c, [*at(row_mask, beta, decay), a, b]) for c, a, b in gate_work], named=named,
            ),
            fp.reader_kernel(
                source("history_pick.cpp"), history_set, accessors(projected, row_mask, history),
                [(c, [*at(projected, row_mask, history), a, b]) for c, a, b in history_work], named=named,
            ),
        ],
        [
            tile(0, BF16, 4, gate_set), tile(1, FP32, 1, gate_set), tile(2, FP32, 1, gate_set), tile(3, FP32, 1, gate_set),
            tile(16, FP32, 1, gate_set), tile(17, FP32, 1, gate_set), tile(3, FP32, 1, history_set), tile(4, BF16, 3, history_set),
        ],
    )  # fmt: skip
    ttnn.generic_op([projected, history, row_mask, dt_bias, neg_exp_a, beta, decay], program)
    return fp.stamp_topology(beta, projected, 3), fp.stamp_topology(decay, projected, 3)
