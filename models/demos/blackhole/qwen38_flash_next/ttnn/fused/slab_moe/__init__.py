# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The prefill slab's routing rows and its weighted reduce, for any slab row count.

``routing_rows``: the scores, the expert ids and every local expert's token mask from the top-k logits. ``reduce``: per output
tile row the 32 tokens' expert rows (slab_experts) are gathered and tilized, and the weighted sum over the ten experts is one
matmul with the sparse ``32 x R`` score matrix."""

from __future__ import annotations

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp

NAME = "slab_moe"
TOP_K = 10
HIDDEN_TILES = 80
WIDTH = 16  # output tiles of one unit: 5 units per tile row
CB_SCORES, CB_RM, CB_CTL, CB_SCRATCH, CB_ROWS, CB_SHARED, CB_OUT = 0, 1, 2, 3, 4, 5, 16
ALIGN = 64  # Blackhole DRAM alignment


def reduce(rows, indices, scores, shared, shared_gate, *, experts_per_device: int, split: bool = False):
    """``[1, 1, T, 2560]`` bf16 TILE DRAM: per token the score-weighted sum of its local experts' rows (``rows`` page
    ``token * 10 + k``, slab_experts.expert_rows).  ``indices`` /
    ``scores`` are the ROW_MAJOR ``[1, 1, T, 10]`` routing in DRAM; device ``d`` owns the experts from
    ``d * experts_per_device``; with ``split`` every device holds its part of all of them.  ``shared``, the shared
    expert's ungated partial, is added times ``shared_gate`` (column 0 of
    its tiles)."""

    mesh = rows.device()
    tokens = int(indices.shape[-2])
    grid = mesh.compute_with_storage_grid_size()
    count = grid.x * grid.y
    columns = HIDDEN_TILES // WIDTH
    units = [(row, column * WIDTH) for row in range(tokens // 32) for column in range(columns)]
    cores = [ttnn.CoreCoord(i // grid.y, i % grid.y) for i in range(min(count, len(units)))]
    work = [[] for _ in cores]
    for i, unit in enumerate(units):  # column-major deal: a core's units share the tile row where possible
        work[i * len(cores) // len(units)].append(unit)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    if len(cores) != count:
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    out = fp.allocate((1, 1, tokens, HIDDEN_TILES * 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    named = dict(
        cb_scores=CB_SCORES, cb_rm=CB_RM, cb_ctl=CB_CTL, cb_scratch=CB_SCRATCH, cb_rows=CB_ROWS, cb_shared=CB_SHARED, cb_out=CB_OUT,
        width=WIDTH, top_k=TOP_K, local_experts=experts_per_device, out_tiles=HIDDEN_TILES,
        tokens=tokens,  # the units per core, and so the runtime arguments' count, follow the rows: a program per row count
    )  # fmt: skip
    bf16 = ttnn.bfloat16
    tile = fp.TILE_BYTES[bf16]
    cbs = [
        fp.cb_descriptor(CB_SCORES, bf16, tile, 2 * (TOP_K + 1), core_set),
        fp.cb_descriptor(CB_SHARED, bf16, tile, 2 * WIDTH, core_set),
        fp.cb_descriptor(CB_RM, bf16, tile, TOP_K * WIDTH, core_set),
        fp.cb_descriptor(CB_CTL, ttnn.uint32, 64, 4, core_set),
        fp.cb_descriptor(CB_SCRATCH, ttnn.uint32, 64 * ALIGN + tile + 2 * ALIGN, 1, core_set),
        fp.cb_descriptor(CB_ROWS, bf16, tile, TOP_K * WIDTH, core_set),
        fp.cb_descriptor(CB_OUT, bf16, tile, 2 * WIDTH, core_set),
    ]
    accessors = [a for t in (rows, indices, scores, shared, shared_gate) for a in fp.accessor_args(t)]
    flat = [[v for unit in w for v in unit] for w in work]
    program = ttnn.MeshProgramDescriptor()
    for rank in range(TP_SIZE):
        reader_args = [
            (c, [rows.buffer_address(), indices.buffer_address(), scores.buffer_address(),
                 0 if split else rank * experts_per_device, shared.buffer_address(), shared_gate.buffer_address(), len(w), *f])
            for c, w, f in zip(cores, work, flat)
        ]  # fmt: skip
        descriptor = fp.program_descriptor(
            [
                fp.reader_kernel(fp.kernel_source(NAME, "reduce_reader.cpp"), core_set, accessors, reader_args, named=named),
                fp.writer_kernel(
                    fp.kernel_source(NAME, "reduce_writer.cpp"), core_set, fp.accessor_args(out),
                    [(c, [out.buffer_address(), len(w), *f]) for c, w, f in zip(cores, work, flat)], named=named,
                ),
                fp.compute_kernel(
                    fp.kernel_source(NAME, "reduce_compute.cpp"), core_set, [],
                    [(c, [len(w)]) for c, w in zip(cores, work)], named=named,
                    fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
                ),
            ],
            cbs,
        )  # fmt: skip
        coordinate = ttnn.MeshCoordinate(0, rank)
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = descriptor
    ttnn.generic_op([rows, indices, scores, shared, shared_gate, out], program)
    return out


def routing_rows(values, ids, *, experts_per_device: int, split: bool = False, real_rows=None):
    """The top-k logits and expert ids (TILE ``[1, 1, T, 10]``, sorted) as the ROW_MAJOR routing the experts read: bf16
    scores (the softmax over all experts renormalized over the ten = the softmax of the ten), uint16 ids, and per local
    expert the mask of its tokens (page e = ``T`` bits; ``split``: every device's local experts are all of them).

    ``real_rows`` (UINT32 ROW_MAJOR ``[1, 1, T, 1]``, 0 for a pad row): a pad row gets zero scores and is in no mask, so it
    makes the experts read no weights and :func:`reduce` leaves its routed sum zero."""

    mesh, tokens = values.device(), int(values.shape[-2])
    grid = mesh.compute_with_storage_grid_size()
    tiles = tokens // 32
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(min(tiles, grid.x * grid.y))]
    work = [(c, i * tiles // len(cores), (i + 1) * tiles // len(cores)) for i, c in enumerate(cores)]
    core_set = fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores])
    scores_rm = fp.allocate((1, 1, tokens, TOP_K), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ids_rm = fp.allocate((1, 1, tokens, TOP_K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    masks = fp.allocate((1, 1, experts_per_device, tokens // 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    bf16, fp32 = ttnn.bfloat16, ttnn.float32
    id_bytes = fp.ELEMENT_BYTES[ids.dtype]
    pads = [] if real_rows is None else [real_rows]
    accessors = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]
    program = ttnn.MeshProgramDescriptor()
    for rank in range(TP_SIZE):
        descriptor = fp.program_descriptor(
            [
                fp.reader_kernel(
                    fp.kernel_source(NAME, "scores_reader.cpp"), core_set, accessors(values),
                    [(c, [values.buffer_address(), a, b - a]) for c, a, b in work], named=dict(top_k=TOP_K),
                ),
                fp.writer_kernel(
                    fp.kernel_source(NAME, "scores_writer.cpp"), core_set, accessors(ids, scores_rm, ids_rm, masks, *(pads or [masks])),
                    [(c, [ids.buffer_address(), scores_rm.buffer_address(), ids_rm.buffer_address(), a, b - a,
                          masks.buffer_address(), 0 if split else rank * experts_per_device,
                          pads[0].buffer_address() if pads else 0]) for c, a, b in work],
                    named=dict(top_k=TOP_K, id_bytes=id_bytes, local_experts=experts_per_device, pad_rows=len(pads)),
                ),
                fp.compute_kernel(
                    fp.kernel_source(NAME, "scores_compute.cpp"), core_set, [], [(c, [b - a]) for c, a, b in work],
                    fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
                ),
            ],
            [
                fp.cb_descriptor(0, bf16, fp.TILE_BYTES[bf16], 2, core_set),
                fp.cb_descriptor(1, bf16, fp.TILE_BYTES[bf16], 1, core_set),
                fp.cb_descriptor(2, fp32, fp.TILE_BYTES[fp32], 1, core_set),
                fp.cb_descriptor(3, fp32, fp.TILE_BYTES[fp32], 1, core_set),
                fp.cb_descriptor(4, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set),
                fp.cb_descriptor(5, ttnn.uint32, 64 * experts_per_device + 64, 1, core_set),
                fp.cb_descriptor(16, bf16, fp.TILE_BYTES[bf16], 1, core_set),
            ],
        )  # fmt: skip
        coordinate = ttnn.MeshCoordinate(0, rank)
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = descriptor
    ttnn.generic_op([values, ids, *pads, scores_rm, ids_rm, masks], program)
    return fp.stamp_topology(scores_rm, values), fp.stamp_topology(ids_rm, values), masks


def shared_intermediate(gate_up_scalar):
    """From the shared expert's ``[gate | up | scalar]`` columns: ``silu(gate) * up`` bf16 (L1), and ``sigmoid(scalar)`` as the
    ``[1, 1, T, 1]`` bf16 column :func:`reduce` takes."""

    mesh, tile_rows, half = (
        gate_up_scalar.device(),
        int(gate_up_scalar.shape[-2]) // 32,
        int(gate_up_scalar.shape[-1]) // 64,
    )
    out = fp.allocate((1, 1, tile_rows * 32, half * 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    scalar_gate = fp.allocate((1, 1, tile_rows * 32, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    units = tile_rows * (half + 1)  # a row's products, then its scalar gate
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:units]
    work = [(c, i * units // len(cores), (i + 1) * units // len(cores)) for i, c in enumerate(cores)]
    core_set = fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores])
    named, tile = dict(half=half), fp.TILE_BYTES[ttnn.bfloat16]
    kernel = lambda file: fp.kernel_source(NAME, file)
    program = fp.program_descriptor(
        [
            fp.reader_kernel(
                kernel("shared_reader.cpp"), core_set, fp.accessor_args(gate_up_scalar),
                [(c, [gate_up_scalar.buffer_address(), a, b]) for c, a, b in work], named=named,
            ),
            fp.writer_kernel(
                kernel("shared_writer.cpp"), core_set, [*fp.accessor_args(out), *fp.accessor_args(scalar_gate)],
                [(c, [out.buffer_address(), scalar_gate.buffer_address(), a, b]) for c, a, b in work], named=named,
            ),
            fp.compute_kernel(
                kernel("shared_compute.cpp"), core_set, [], [(c, [a, b]) for c, a, b in work], named=named,
                fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
            ),
        ],
        [fp.cb_descriptor(0, ttnn.bfloat16, tile, 4, core_set), fp.cb_descriptor(16, ttnn.bfloat16, tile, 2, core_set)],
    )  # fmt: skip
    ttnn.generic_op([gate_up_scalar, out, scalar_gate], program)
    return fp.stamp_topology(out, gate_up_scalar, 3), scalar_gate
