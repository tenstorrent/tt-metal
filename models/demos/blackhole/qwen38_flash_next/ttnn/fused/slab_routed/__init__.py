# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The routed experts of a prefill slab on the split placement, with their weighted reduce and the gated shared partial, as one
program over every core.

Each device holds a quarter of every expert's intermediate columns, so each has an output row for all ten (token, expert) pairs of
every token: written out, they are ten times the slab's hidden rows.  Here they never leave L1.  Every core first computes the
weighted intermediates of its jobs (up to 32 routed rows of one expert; the jobs of a large expert pass its weights along a chain
of cores): they are a sixteenth of an output row, so they move to the cores that go on with them, an expert's together.  The input rows, each taken by ten experts, are read from DRAM
once, and untilized into the cores' L1.  Then, for 16 output tile columns at a time, it multiplies them
by W2 and sends each row's 1 KB segment to the core that owns the token's row tile, which sums the segments in fp32.

The compute kernel of phase two takes its orders from the weights kernel, one step at a time and only steps that cannot wait
(kernels/routed_weights.cpp), so a core always takes in what the others send it."""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..slab_experts import BANKS, SPLIT_EXPERTS, split_supports
from ..slab_moe import TOP_K

NAME = "slab_routed"
HIDDEN_TILES, INTERMEDIATE_TILES = 80, 5
PASS_COLUMNS, CMD_PAGES = 16, 8  # routed_common.h
SEGMENT, MESSAGE = 1024, 1088
PART_TILES = 5  # of an input row that a job reads and tilizes at a time
SEM_COUNTS, SEM_LOADED, SEM_JOBS, SEM_LIST, SEM_READ, SEM_PHASE, SEM_TOKENS, SEM_TAKEN, SEM_ROWS, SEM_LANDED = range(
    10
)  # SEM_LANDED: one per slot of weights
STREAM_TILES = 40  # of W0 and W1 that travel together
WEIGHT_TILES = 160  # a core holds
STREAM_SLOTS = WEIGHT_TILES // STREAM_TILES
SEMAPHORES = SEM_LANDED + STREAM_SLOTS
# Bytes of a core's circular buffers that fit beside the decode's persistent L1 buffers: a slab that needs more goes in parts
CB_BYTES_MAX = 1_055_000
BF16, FP32, BFP8, BFP4, U32 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32
OUT = BFP8  # the devices' sums go straight into a reduce-scatter, whose time is that of its bytes on the links
OUT_PAGE = (
    2 * INTERMEDIATE_TILES * 2048 // PASS_COLUMNS
)  # its tiles' pitch in L1, to fill phase one's buffer of intermediates


def _up(value: int, step: int) -> int:
    return -(-value // step) * step


def _shared_cb(cores, size: int, *formats) -> ttnn.CBDescriptor:
    """One allocation of ``size`` bytes behind several circular buffers: (index, dtype, page bytes, tile or None) each."""

    describe = lambda index, dtype, page, tile: ttnn.CBFormatDescriptor(
        buffer_index=index,
        data_format=dtype,
        page_size=page,
        **({} if tile is None else {"tile": ttnn.TileDescriptor(*tile)}),
    )
    return ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[describe(*f) for f in formats])


def routed_sum(
    hidden_rows, indices, scores, masks, w0_w1, w2, shared, shared_gate, *, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """``[1, 1, T, 2560]`` bfp8 TILE: per token the score-weighted sum of this device's quarter of its ten experts plus
    ``shared`` (the ungated shared partial) times ``shared_gate`` (``[1, 1, T, 1]``).

    ``hidden_rows`` ``[1, 1, T, 2560]`` bf16 TILE, ``indices`` and ``scores`` ``[1, 1, T, 10]`` ROW_MAJOR; ``masks``: page e = the bits of the
    tokens routed to expert e (``slab_moe.routing_rows``)."""

    if not split_supports(w0_w1, w2):
        raise ValueError(f"{NAME} reads the split BF4 layout over {BANKS} DRAM banks, got {w0_w1.shape} and {w2.shape}")
    mesh, tokens = hidden_rows.device(), int(indices.shape[-2])
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    count = len(cores)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    out = fp.allocate((1, 1, tokens, HIDDEN_TILES * 32), OUT, ttnn.TILE_LAYOUT, mesh, memory_config)
    tensors = (hidden_rows, indices, scores, masks, w0_w1, w2, shared, shared_gate, out)
    part = tokens
    while part > 1024 and _cb_bytes(_layout(part, count, core_set)[0]) > CB_BYTES_MAX:
        part //= 2
    for first in range(0, tokens, part):
        _run(tensors, first, part, cores, grid, core_set)
    return out


def _cb_bytes(cbs) -> int:
    return sum(cb.total_size for cb in cbs)


def _layout(tokens: int, count: int, core_set):
    """The circular buffers of a call over ``tokens`` tokens on ``count`` cores, and the sizes the kernels take."""

    tile = fp.TILE_BYTES
    blocks_max = (-(-(tokens // 16) // count) + 1) // 2
    rows_max = (
        -(-(tokens // 16) // count) * 16
    )  # input rows a core keeps: every token's with the 15 others of its tiles' faces
    jobs_max = -(
        -(tokens * TOP_K // 32 + SPLIT_EXPERTS) // count
    )  # one job more than full ones per expert at most, dealt evenly
    h_rows = jobs_max  # phase two's pieces are cut where a core is full
    # cb_x's allocation: two jobs' input tiles and most of the core's share of the input rows, then the sums, the landing slots and
    # half a block of tilized sums; a multiple of its buffers' page sizes.  The other rows lie in cb_rows, the last in cb_last.
    row_bytes, more_bytes = HIDDEN_TILES * 64, 60 * tile[BF16]
    phase2 = (
        _up(_up(blocks_max * 32 * 2 * SEGMENT, MESSAGE) + count * MESSAGE, tile[FP32]) + PASS_COLUMNS // 2 * tile[FP32]
    )
    input_bytes = 2 * HIDDEN_TILES * tile[BFP8]
    arena = _up(max(input_bytes + rows_max * row_bytes - more_bytes - 64 * MESSAGE + 1, phase2), 64 * MESSAGE)
    last_rows = max(0, rows_max - (arena - input_bytes) // row_bytes - more_bytes // row_bytes)
    mask_bytes = _up(tokens // 8, 64)
    half = (16, 32)
    cb = lambda i, dtype, pages: fp.cb_descriptor(i, dtype, tile[dtype], pages, core_set)
    raw = lambda i, size, pages=1: fp.cb_descriptor(i, U32, size, pages, core_set)
    cbs = [
        _shared_cb(
            core_set, arena,
            (0, BFP8, tile[BFP8], None), (1, FP32, 2 * SEGMENT, half), (2, BF16, MESSAGE, half), (3, FP32, tile[FP32], None),
            (18, FP32, tile[FP32], None), (21, BF16, tile[BF16] // 2, half),
        ),
        cb(5, BF16, more_bytes // tile[BF16]),
        cb(4, BF16, 2 * PART_TILES),
        cb(6, BFP4, WEIGHT_TILES),
        _shared_cb(core_set, PASS_COLUMNS * OUT_PAGE, (7, BF16, tile[BF16], None), (16, OUT, OUT_PAGE, None)),
        cb(8, BF16, 2),
        _shared_cb(
            core_set, max(h_rows * INTERMEDIATE_TILES * tile[BF16], 16 * HIDDEN_TILES * 64),
            (9, BF16, tile[BF16], None), (22, BF16, tile[BF16] // 2, half),
        ),
        raw(10, 64),
        raw(11, 64, CMD_PAGES),
        _shared_cb(core_set, 8 * tile[BF16], (12, BF16, tile[BF16], None), (13, U32, 8 * tile[BF16], None)),
        cb(14, BF16, blocks_max),
        raw(15, _up(STREAM_SLOTS * jobs_max * 4, 64) + (2 + _up(STREAM_SLOTS, 4) // 4) * 64),
        raw(17, 2 * mask_bytes + 2 * 32 * 64 + 2048 + (4 + h_rows) * 64),
        raw(19, 64),
        raw(20, max(64, last_rows * row_bytes)),
        raw(23, 64, 2),
        raw(24, 64),
    ]  # fmt: skip
    return cbs, dict(
        jobs_max=jobs_max,
        h_rows=h_rows,
        x_pages=arena // tile[BFP8],
        part_tiles=PART_TILES,
        stream_tiles=STREAM_TILES,
        weight_tiles=WEIGHT_TILES,
    )


def _run(tensors, first: int, tokens: int, cores, grid, core_set) -> None:
    """The program over tokens ``first`` .. ``first + tokens - 1``."""

    hidden_rows, indices, scores, masks, w0_w1, w2, shared, shared_gate, out = tensors
    mesh, count = hidden_rows.device(), len(cores)
    cbs, sizes = _layout(tokens, count, core_set)
    named = dict(
        **sizes, cores=count, tokens=tokens, first_token=first, experts=SPLIT_EXPERTS, top_k=TOP_K,
        grid_x=grid.x, sem_counts=SEM_COUNTS, sem_loaded=SEM_LOADED, sem_jobs=SEM_JOBS, sem_list=SEM_LIST,
        sem_read=SEM_READ, sem_phase=SEM_PHASE, sem_tokens=SEM_TOKENS, sem_taken=SEM_TAKEN, sem_landed=SEM_LANDED,
        sem_rows=SEM_ROWS,
    )  # fmt: skip
    virtual = lambda c: mesh.worker_core_from_logical_core(c)
    root, end = virtual(cores[0]), virtual(cores[-1])
    columns = [virtual(ttnn.CoreCoord(x, 0)).x for x in range(grid.x)]
    lines = [virtual(ttnn.CoreCoord(0, y)).y for y in range(grid.y)]
    banks = [int(c.x) for c in ttnn.corerange_to_cores(w0_w1.memory_config().shard_spec.grid, row_wise=True)]
    at = lambda *tensors: [t.buffer_address() for t in tensors]
    accessors = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]

    def data_kernel(file, tensors, arguments, common, processor, noc):
        kernel = ttnn.KernelDescriptor(
            kernel_source=fp.kernel_source(NAME, file),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=accessors(*tensors),
            named_compile_time_args=list(named.items()),
            runtime_args=[(c, [*arguments, i]) for i, c in enumerate(cores)],
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
        )
        kernel.common_runtime_args = common
        return kernel

    halves_of = lambda i: tokens // 16 // count + (i < tokens // 16 % count)
    blocks_of = lambda i: (halves_of(i) + 1) // 2
    program = fp.program_descriptor(
        [
            data_kernel(
                "routed_weights.cpp", (masks, shared, out, indices, scores), at(masks, w0_w1, shared, out, indices, scores),
                [root.x, root.y, end.x, end.y, *banks, *columns, *lines], ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0,
            ),
            data_kernel(
                "routed_rows.cpp", (hidden_rows, shared_gate),
                at(hidden_rows, shared_gate, w2), [*columns, *lines, *banks, end.x, end.y, root.x, root.y],
                ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1,
            ),
            fp.compute_kernel(
                fp.kernel_source(NAME, "routed_compute.cpp"), core_set, [], [(c, [blocks_of(i), halves_of(i)]) for i, c in enumerate(cores)],
                named=named, fidelity=ttnn.MathFidelity.LoFi, fp32_dest=True, approx=True, bfp8_pack_precise=True,
            ),
        ],
        cbs,
        [fp.semaphore_descriptor(i, core_set) for i in range(SEMAPHORES)],
    )  # fmt: skip
    ttnn.generic_op(list(tensors), program)
