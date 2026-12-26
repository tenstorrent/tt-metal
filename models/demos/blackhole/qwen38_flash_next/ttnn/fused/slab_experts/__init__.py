# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab's routed experts: every (token, expert) row of a slab, unweighted.

One core computes whole jobs (up to ``JOB_TILES`` x 32 rows of one expert): it streams the expert's BFP4 weights once and holds
the job's rows in L1.  The jobs of an expert with more rows sit on neighbouring cores that pass the weights along, so an expert
is read from DRAM once.  Which rows an expert has comes from ``slab_moe.routing_rows``'s masks; the root core deals the jobs.

``expert_rows`` reads ``moe_compute``'s ring layout (128 whole experts per device), ``split_expert_rows`` the bank-blocked
split layout ``fused.split_routed`` decodes from (a quarter of all 512 experts' intermediate columns per device), so one copy
of the weights serves both."""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..slab_moe import TOP_K

NAME = "slab_experts"
HIDDEN_TILES, INTERMEDIATE_TILES, UNIT_TILES, PART_TILES = 80, 20, 80, 20
# Row tiles of one job, by the slab's rows: fewer keep the job's rows small in L1, more keep a long slab's jobs few enough that
# every expert's chain finds idle cores (a job outside a chain reads the weights again).
JOB_TILES = {2048: 2, 4096: 3, 8192: 3}
WEIGHT_UNITS = 4  # weight units a core holds
EXPERTS_PER_DEVICE = 128
SPLIT_EXPERTS = 512
SPLIT_INTERMEDIATE_TILES = 5
BANKS = 8
L1_ALIGN = 64


def _align(value: int) -> int:
    return -(-value // L1_ALIGN) * L1_ALIGN


def supports(w0_w1, w2) -> bool:
    """The prepared weight layout the kernels read: 8 bank shards of 400 (W0/W1) and 200 (W2) BFP4 tiles per expert."""

    tiles = lambda t: tuple(int(v) for v in t.memory_config().shard_spec.shape)
    want = lambda n: EXPERTS_PER_DEVICE * n * 32 * 32
    volume = lambda t: tiles(t)[0] * tiles(t)[1]
    return (
        w0_w1.dtype == w2.dtype == ttnn.bfloat4_b
        and volume(w0_w1) == want(400)
        and volume(w2) == want(200)
        and w0_w1.memory_config().shard_spec.grid.num_cores() == BANKS
    )


def split_supports(w0_w1, w2) -> bool:
    """The split layout the kernels read (``bf4.split_bank_memory_config`` over 8 banks): per bank and expert 5 runs of 20
    W0/W1 tiles and 10 of 5 W2 tiles."""

    shard = lambda t: tuple(int(v) for v in t.memory_config().shard_spec.shape)
    return (
        w0_w1.dtype == w2.dtype == ttnn.bfloat4_b
        and shard(w0_w1) == (SPLIT_EXPERTS * 5 * 32, 20 * 32)
        and shard(w2) == (SPLIT_EXPERTS * 10 * 32, SPLIT_INTERMEDIATE_TILES * 32)
        and w0_w1.memory_config().shard_spec.grid.num_cores() == BANKS
    )


def expert_rows(hidden_rows, indices, masks, w0_w1, w2):
    """``[1, 1, T * 10, 2560]`` bf16 ROW_MAJOR DRAM: page ``t * 10 + k`` = the output of token ``t``'s ``k``-th expert if this
    device owns it (undefined otherwise).  ``hidden_rows`` / ``indices``: ROW_MAJOR rows of the ``T`` tokens; ``masks``: page e
    = the bits of the tokens routed to local expert e."""

    return _run(hidden_rows, indices, masks, w0_w1, w2, split=False)


def split_expert_rows(hidden_rows, indices, masks, w0_w1, w2):
    """:func:`expert_rows` on the split layout: every page is written, with this device's quarter of the expert's sum (the
    reduce-scatter over the devices adds the quarters); ``masks`` cover all 512 experts."""

    if not split_supports(w0_w1, w2):
        raise ValueError(f"{NAME} reads the split BF4 layout over {BANKS} DRAM banks, got {w0_w1.shape} and {w2.shape}")
    return _run(hidden_rows, indices, masks, w0_w1, w2, split=True)


def _run(hidden_rows, indices, masks, w0_w1, w2, *, split: bool):
    experts = SPLIT_EXPERTS if split else EXPERTS_PER_DEVICE
    intermediate = SPLIT_INTERMEDIATE_TILES if split else INTERMEDIATE_TILES
    mesh = hidden_rows.device()
    tokens = int(indices.shape[-2])
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    count = len(cores)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    job_tiles = next(tiles for rows, tiles in JOB_TILES.items() if tokens <= rows)
    job_rows = job_tiles * 32
    most_jobs = experts + tokens * TOP_K // job_rows
    jobs_max = 2 * -(-most_jobs // count) + 2  # a row of chains may end half full
    out = fp.allocate((1, 1, tokens * TOP_K, HIDDEN_TILES * 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    mask_bytes = tokens // 8
    assign_off = _align(experts * 16)
    next_off = assign_off + _align(count * jobs_max * 4)
    named = dict(
        job_tiles=job_tiles, jobs_max=jobs_max, cores=count, local_experts=experts, mask_words=tokens // 32,
        assign_off=assign_off, next_off=next_off, split=int(split), sem_counts=0, sem_jobs=1, sem_credit=2, sem_arrived=3,
        grid_x=grid.x, grid_y=grid.y, top_k=TOP_K, scratch_off=_align(mask_bytes), ids_off=_align(mask_bytes),
    )  # fmt: skip
    bf16, tile = ttnn.bfloat16, fp.TILE_BYTES[ttnn.bfloat16]
    cb = lambda i, dtype, pages: fp.cb_descriptor(i, dtype, fp.TILE_BYTES[dtype], pages, core_set)
    raw = lambda i, size: fp.cb_descriptor(i, ttnn.uint32, _align(size), 1, core_set)
    cbs = [
        cb(0, bf16, job_tiles * HIDDEN_TILES),
        cb(1, bf16, 2 * PART_TILES),
        cb(2, ttnn.bfloat4_b, WEIGHT_UNITS * UNIT_TILES),
        cb(3, bf16, 1 if split else 8 * -(-job_tiles // 2)),  # the split program keeps no partials
        cb(4, bf16, job_tiles * intermediate),
        raw(5, 4 * (jobs_max + 1)),
        raw(6, next_off + experts * 2),
        raw(7, 2 * _align(mask_bytes) + job_rows * 64),
        cb(16, bf16, 2 * PART_TILES),
    ]
    virtual = lambda c: mesh.worker_core_from_logical_core(c)
    root, end = virtual(cores[0]), virtual(cores[-1])
    columns = [virtual(ttnn.CoreCoord(x, 0)).x for x in range(grid.x)]
    lines = [virtual(ttnn.CoreCoord(0, y)).y for y in range(grid.y)]
    banks = [int(c.x) for c in ttnn.corerange_to_cores(w0_w1.memory_config().shard_spec.grid, row_wise=True)]
    accessors = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]

    def data_kernel(file, compile_args, runtime_args, processor, noc):
        return ttnn.KernelDescriptor(
            kernel_source=fp.kernel_source(NAME, file),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=compile_args,
            named_compile_time_args=list(named.items()),
            runtime_args=runtime_args,
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
        )

    program = ttnn.MeshProgramDescriptor()
    for rank in range(mesh.shape[1]):
        weights = data_kernel(
            "weights_reader.cpp", accessors(masks),
            [(c, [masks.buffer_address(), w0_w1.buffer_address(), w2.buffer_address(), i]) for i, c in enumerate(cores)],
            ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0,
        )  # fmt: skip
        weights.common_runtime_args = [root.x, root.y, end.x, end.y, *banks, *columns, *lines]
        rows = data_kernel(
            "rows_writer.cpp", accessors(masks, indices, hidden_rows, out),
            [(c, [masks.buffer_address(), indices.buffer_address(), hidden_rows.buffer_address(), out.buffer_address(),
                  0 if split else rank * EXPERTS_PER_DEVICE, i]) for i, c in enumerate(cores)],
            ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1,
        )  # fmt: skip
        descriptor = fp.program_descriptor(
            [
                weights,
                rows,
                fp.compute_kernel(
                    fp.kernel_source(NAME, "experts_compute.cpp"), core_set, [], [],
                    named=named, fidelity=ttnn.MathFidelity.LoFi, fp32_dest=False, approx=True,
                ),
            ],
            cbs,
            [fp.semaphore_descriptor(i, core_set) for i in range(4)],
        )  # fmt: skip
        coordinate = ttnn.MeshCoordinate(0, rank)
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = descriptor
    ttnn.generic_op([hidden_rows, indices, masks, w0_w1, w2, out], program)
    return out
