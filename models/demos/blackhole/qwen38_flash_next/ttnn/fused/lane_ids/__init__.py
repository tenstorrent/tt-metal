# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lane_ids``: the integer bookkeeping of a lanes pass, one data-movement program per step of it.

``rope_rows`` before the layers, ``accept`` after the backbone's argmaxes, ``tail`` after the alignment's, ``assemble``
after the drafts: exact, with the results in the same tensors as the op chains of ``mtp_lanes`` they stand for.
"""

from __future__ import annotations

from typing import Sequence

import ttnn

from .. import program as fp

NAME = "lane_ids"
F32, U32 = ttnn.float32, ttnn.uint32
RM = ttnn.ROW_MAJOR_LAYOUT
SCRATCH_BYTES = 1024
PICK_CORES = 10


def serves(lanes: int, rows: int) -> bool:
    return lanes % 2 == 0 and lanes * rows <= 16 and rows >= 2


def _run(file: str, tensors: Sequence, compile_args: Sequence[int], outputs: Sequence) -> None:
    """One reader kernel on core (0, 0): the tensors' accessor arguments after ``compile_args``, their addresses as
    runtime arguments. ``outputs``: the new tensors among them, replicated."""

    mesh = tensors[0].device()
    core = ttnn.CoreCoord(0, 0)
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    layouts = [a for t in tensors for a in fp.accessor_args(t)]
    addresses = [t.buffer_address() for t in tensors]
    kernel = fp.reader_kernel(fp.kernel_source(NAME, file), one, [*compile_args, *layouts], [(core, addresses)])
    meta = fp.program_meta(NAME, file.split(".")[0], outputs=tuple((t, None) for t in outputs))
    fp.run_program(
        list(tensors), fp.program_descriptor([kernel], [fp.cb_descriptor(0, U32, SCRATCH_BYTES, 1, one)]), meta=meta
    )


def rope_rows(positions, shifts, *, lanes: int, rows: int, step: int = 0):
    """``(position row, index rows, block rows)``, new uint32 ROW_MAJOR [1, 1, 1, 32] rows: the lanes' positions moved
    on by ``step``, and the rotary table rows of their R rows and of their two pooled blocks
    (kernels/rope_rows.cpp)."""

    mesh = positions.device()
    out = [fp.allocate((1, 1, 1, fp.TILE), U32, RM, mesh) for _ in range(3)]
    given = positions if shifts is None else shifts
    _run("rope_rows.cpp", [positions, given, *out], [lanes, rows, step, int(shifts is not None)], out)
    return tuple(out)


ROPE_DIM = 64


def rope(positions, shifts, cos_table, sin_table, *, lanes: int, rows: int, step: int = 0):
    """:func:`rope_rows` and the lookups of its index rows in one program: ``(position row, cos, sin, block cos, block sin)``,
    the last four bf16 TILE [1, 1, 32, 64], bitwise the tables' rows (kernels/rope_lookup.cpp)."""

    mesh = positions.device()
    for table in (cos_table, sin_table):
        if table.dtype != ttnn.bfloat16 or table.layout != RM or int(table.shape[-1]) != ROPE_DIM:
            raise ValueError(f"{NAME}.rope takes bf16 ROW_MAJOR tables of {ROPE_DIM} columns, got {table.shape}")
    moved = fp.allocate((1, 1, 1, fp.TILE), U32, RM, mesh)
    out = [fp.allocate((1, 1, fp.TILE, ROPE_DIM), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh) for _ in range(4)]
    given = positions if shifts is None else shifts
    cores = [ttnn.CoreCoord(0, i) for i in range(4)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    if fp.accessor_args(cos_table) != fp.accessor_args(sin_table):
        raise ValueError(f"{NAME}.rope reads both tables through one accessor layout")
    runtime = [
        (
            core,
            [t.buffer_address() for t in (positions, given, (cos_table, sin_table)[i % 2], out[i], moved)]
            + [i // 2, i == 0],
        )
        for i, core in enumerate(cores)
    ]
    typed = (positions, given, cos_table, out[0], moved)
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "rope_lookup.cpp"),
        grid,
        [lanes, rows, step, int(shifts is not None), *(a for t in typed for a in fp.accessor_args(t))],
        runtime,
    )
    scratch = 3 * 4 * fp.TILE + fp.TILE * 2 * ROPE_DIM + 2 * fp.TILE_BYTES[ttnn.bfloat16]
    meta = fp.program_meta(NAME, "rope", outputs=tuple((t, None) for t in (moved, *out)))
    io = [positions, *([] if shifts is None else [shifts]), cos_table, sin_table, moved, *out]
    fp.run_program(io, fp.program_descriptor([kernel], [fp.cb_descriptor(0, U32, scratch, 1, grid)]), meta=meta)
    return (moved, *out)


EMBED_CORES = 4


def embed(ids, table, *, rows: int, copies: int = 1):
    """The embedding rows ``[1, copies, 32, W]`` bf16 TILE in DRAM of the first ``rows`` <= 16 ids of ``ids`` (fp32 [1, 1, 1, 32],
    ROW_MAJOR or TILE; the output's other rows are zero) from ``table``, this device's ``W`` columns of the embedding
    (bf16 ROW_MAJOR, a page a token) (kernels/embed.cpp)."""

    mesh, width = ids.device(), int(table.shape[-1])
    tiles = width // fp.TILE // EMBED_CORES
    if not 1 <= rows <= 16 or tiles * EMBED_CORES * fp.TILE != width:
        raise ValueError(f"{NAME}.embed takes 1..16 rows and whole tiles on {EMBED_CORES} cores, got {rows}, {width}")
    out = fp.allocate((1, copies, fp.TILE, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, EMBED_CORES - 1))])
    tensors = [ids, table, out]
    at = [t.buffer_address() for t in tensors]
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "embed.cpp"),
        cores,
        [
            rows,
            int(ids.layout == ttnn.TILE_LAYOUT),
            tiles,
            copies,
            width // fp.TILE,
            *(a for t in tensors for a in fp.accessor_args(t)),
        ],
        [(ttnn.CoreCoord(0, i), [*at, i * tiles]) for i in range(EMBED_CORES)],
    )
    scratch = 4 * fp.TILE + rows * tiles * 64 + tiles * fp.TILE_BYTES[ttnn.bfloat16]
    meta = fp.program_meta(NAME, "embed", outputs=((out, 3),))
    fp.run_program(tensors, fp.program_descriptor([kernel], [fp.cb_descriptor(0, U32, scratch, 1, cores)]), meta=meta)
    return out


def accept(argmax_row, draft_lanes, mask_row, accepted_row, accepted_lanes, *, lanes: int, rows: int):
    """The fp32 ROW_MAJOR row [1, 1, 1, 2 * lanes] of the accept counts and next tokens; the counts also land in the
    persistent ``accepted_row`` and ``accepted_lanes`` (kernels/accept.cpp)."""

    out = fp.allocate((1, 1, 1, 2 * lanes), F32, RM, argmax_row.device())
    _run("accept.cpp", [argmax_row, draft_lanes, mask_row, accepted_row, accepted_lanes, out], [lanes, rows], [out])
    return out


def tail(accepts, argmax_row, alignment_row, residual, active_row, positions, selected, *, lanes: int, rows: int):
    """The pass's fp32 ROW_MAJOR readback row [1, 1, 1, 3 * lanes + 64]; ``selected`` takes the lanes' residual rows and
    ``positions`` moves on by the committed rows (kernels/tail.cpp, pick.cpp)."""

    mesh = accepts.device()
    out = fp.allocate((1, 1, 1, 3 * lanes + 2 * fp.TILE), F32, RM, mesh)
    tiles = int(residual.shape[1]) * int(residual.shape[3]) // fp.TILE
    core, *others = [work.core for work in fp.split_work(1 + PICK_CORES, mesh)]
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    pickers = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in others])
    share = -(-tiles // PICK_CORES)
    runs = [(c, i * share, min(share, tiles - i * share)) for i, c in enumerate(others)]
    acc = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]  # noqa: E731
    at = lambda tensors: [t.buffer_address() for t in tensors]  # noqa: E731
    integers = [accepts, argmax_row, alignment_row, active_row, positions, out]
    picked = [accepts, residual, selected]
    kernels = [
        fp.reader_kernel(
            fp.kernel_source(NAME, "tail.cpp"), one, [lanes, rows, *acc(integers)], [(core, at(integers))]
        ),
        fp.reader_kernel(
            fp.kernel_source(NAME, "pick.cpp"),
            pickers,
            [lanes, rows, *acc(picked)],
            [(c, [*at(picked), first, count]) for c, first, count in runs],
        ),
    ]
    scratch = fp.TILE * 4 + share * fp.TILE_BYTES[ttnn.bfloat16]
    cbs = [fp.cb_descriptor(0, U32, SCRATCH_BYTES, 1, one), fp.cb_descriptor(1, U32, scratch, 1, pickers)]
    meta = fp.program_meta(NAME, "tail", outputs=((out, None),))
    fp.run_program([*integers, residual, selected], fp.program_descriptor(kernels, cbs), meta=meta)
    return out


def assemble(readback, step_rows: Sequence, pass_row, token_tile, draft_lanes, *, lanes: int, rows: int) -> None:
    """The next pass's token tile and draft lanes and the row the host reads, from the readback and the draft steps'
    rows (kernels/assemble.cpp)."""

    words, steps = int(readback.shape[3]), len(step_rows)
    core = ttnn.CoreCoord(0, 0)
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    typed = [readback, step_rows[0], pass_row, token_tile, draft_lanes]
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "assemble.cpp"),
        one,
        [lanes, rows, words, steps, *(a for t in typed for a in fp.accessor_args(t))],
        [(core, [t.buffer_address() for t in (readback, pass_row, token_tile, draft_lanes, *step_rows)])],
    )
    cbs = [fp.cb_descriptor(0, U32, 2 * SCRATCH_BYTES, 1, one)]
    fp.run_program([readback, *step_rows, pass_row, token_tile, draft_lanes], fp.program_descriptor([kernel], cbs))
