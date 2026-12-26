# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_rows_attend``: the verify rows' sparse attention, output gate and out-projection as one program.
(The MTP draft's single row runs it too: the same layouts with one valid row of the four.)

Every row attends the 512 best of its complete four-row blocks and the tokens past them with six local query heads. The
*part* cores first form the union of the rows' blocks, because the rows select many of them in common and the cache rows'
reads are the longest stage (kernels/part_reader.cpp; one row takes its blocks as they are); each part then holds an equal run of it, up to four chunks of 32
cache rows, with a mask of the rows that select each cache row. The queries of all rows form one tile (attend.h), so a
part's products for its chunks add up to one set of eight value tiles:

    S = Q K^T + mask,  P = exp((S - peak) / 16),  O_j = P V_j,  L = the row sums of P

``peak`` is the largest score of each query over all parts: the *hub* folds the parts' maxima and multicasts the result.
Eight *merge* cores (one per 32 output columns) sum the parts' tiles, divide by the hub's sum of L, and gate. The gated
rows go through the hub's one multicast to the out-projection workers, which are gdn_rows_solve's; their output is
row_ccl's packed partial.
"""

from __future__ import annotations

import ttnn

from ...contracts import TP_SIZE
from .. import gdn_in, gdn_rows_scan, gdn_rows_solve, gr_read, halfprog, row_ccl, started
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "qsa_rows_attend"
ROWS, HEADS, DIM_TILES, CHUNKS, TILE = 4, 6, 8, 4, fp.TILE
TOPK, BLOCK, PARTS, OWNERS = 512, 4, 65, 64  # 65 x CHUNKS x 8 blocks hold four disjoint selections and the tails
OUT_TILES, KV_TILES = HEADS * DIM_TILES, 2 * DIM_TILES
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
T16, T32 = 2048, 4096
FOLD_TILES, LAND_TILES = (PARTS + TILE - 1) // TILE, PARTS + PARTS % 2
OUT_DELAY_US = 5  # the weight stream starts behind the cache rows' reads
# kernels/attend.h: index -> (dtype, page bytes, pages); the tables' order in `run` fixes the addresses that cores write on
# each other
GRID_CBS = {  # the hub's multicasts: one address on every core
    12: (BF16, T16, DIM_TILES),
    13: (FP32, T32, 1),
    14: (FP32, T32, 1),
    28: (U32, 64 * -(-(ROWS * TOPK + 2) // 16), 1),
    29: (U32, 320, 1),
}
PART_CBS = {
    1: (BF16, T16, CHUNKS),
    2: (BF16, T16, 1),
    3: (BF16, T16, 1),
    9: (U32, 8192, 1),
    10: (U32, 64, 1),
    11: (U32, 64, 1),
    16: (BF16, T16, CHUNKS * KV_TILES),
    17: (FP32, T32, CHUNKS),
    18: (U32, 64, 1),
    19: (BF16, T16, CHUNKS),
    20: (BF16, T16, DIM_TILES),
    21: (FP32, T32, 1),
    27: (U32, 256, 1),
}
HUB_CBS = {4: (BF16, T16, DIM_TILES), 23: (BF16, T16, DIM_TILES), 24: (FP32, T32, 1), 27: (U32, 2 * T32, 1)}
FOLD_CBS = {5: (FP32, T32, FOLD_TILES), 6: (FP32, T32, FOLD_TILES)}
MERGE_CBS = {8: (BF16, T16, 1), 26: (BF16, T16, 1)}
CB_TABLE = 15
CB_KVROWS, CB_LAND = 0, 7  # one allocation: the parts' cache rows, and on the merges what the parts write
SEMAPHORES = 9
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for role in ("part", "hub", "merge")
    for name in (f"{role}_reader", f"{role}_writer", f"{role}_compute")
}


def serves(mesh, rows: int) -> bool:
    return (
        rows in (1, ROWS)
        and TP_SIZE == 4
        and enabled(NAME)
        and enabled("gdn_in_rows")
        and row_ccl.packed_input()
        and isinstance(mesh, ttnn.MeshDevice)
        and int(mesh.dram_grid_size().x) == 8
    )


class Resources:
    """The cores and counters of one mesh (created before any trace capture)."""

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self.stage = gdn_in.rows_resources(mesh, ROWS).stage  # at least OUT_TILES short tiles on every core
        grid = mesh.compute_with_storage_grid_size()
        self.grid = [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
        # contiguous roles: the dispatcher sends a kernel's binaries once per rectangle of its cores
        self.parts, self.hub = self.grid[:PARTS], self.grid[PARTS]
        self.merges = self.grid[PARTS + 1 : PARTS + 1 + DIM_TILES]
        # 11 x 10 cores leave 36 of the 40: some workers then take two of a bank's five column pairs
        self.out_workers = gdn_rows_scan._out_workers(mesh, self.grid[: PARTS + 1 + DIM_TILES], fewer=True)
        cores = halfprog.core_set(self.grid)
        self.running = started.started_globals(mesh, (NAME, "running"), cores)
        self.landed = started.started_globals(mesh, (NAME, "landed"), cores)

    def noc(self, core) -> tuple[int, int]:
        return gr_read.noc_map(self.mesh)[core]


_RESOURCES: dict[int, Resources] = {}


def resources(mesh) -> Resources:
    if id(mesh) not in _RESOURCES:
        _RESOURCES[id(mesh)] = Resources(mesh)
    return _RESOURCES[id(mesh)]


def run(sparse_query, block_ids, position, cache, projection, gate_first: int, out_weight, packed, *, rows: int = ROWS):
    """The first ``rows`` rows of ``sparse_query`` ([1, 32, 32, 512] row major, the query in the second half), row r at
    ``position`` + r, over the blocks ``block_ids`` ([1, 1, rows, 512] uint32, best first, those past the row's complete
    blocks ignored) of ``cache`` ([.., 512] row major, [value | key]) and the tokens past the complete blocks, gated by the
    ``projection`` shard's tiles from ``gate_first`` (head h's at + 16 h) and projected by ``out_weight`` into row_ccl's
    ``packed`` partial (always :data:`ROWS` rows; those past ``rows`` are not valid)."""

    if tuple(block_ids.shape) != (1, 1, rows, TOPK) or tuple(sparse_query.shape) != (1, TILE, TILE, KV_TILES * TILE):
        raise ValueError(f"{NAME}: block ids {tuple(block_ids.shape)}, query {tuple(sparse_query.shape)}")
    table_bytes = 64 * -(-int(cache.shape[2]) // (BLOCK * OWNERS * 16))
    res = resources(cache.device())
    core = lambda c: ttnn.CoreCoord(*c)
    everywhere, parts = halfprog.core_set(res.grid), halfprog.core_set(res.parts)
    hub, merges = halfprog.core_set([res.hub]), halfprog.core_set(res.merges)
    hub_noc, corners = res.noc(res.hub), (*res.noc(res.grid[0]), *res.noc(res.grid[-1]))
    owner_nocs = [v for c in res.parts[:OWNERS] for v in res.noc(c)]
    selection = [block_ids, position, cache]
    merge_nocs = [v for c in res.merges for v in res.noc(c)]
    raisers = PARTS + DIM_TILES
    compute = dict(fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True)
    kernels = [
        fp.data_kernel(
            KERNELS["part_reader"],
            parts,
            [rows, PARTS, table_bytes, *(a for t in selection for a in fp.accessor_args(t))],
            [
                (core(c), [*(t.buffer_address() for t in selection), i, *hub_noc, *owner_nocs])
                for i, c in enumerate(res.parts)
            ],
            processor=1,
            noc=0,
        ),
        fp.data_kernel(
            KERNELS["part_writer"],
            parts,
            [table_bytes],
            [(core(c), [i, *hub_noc, res.running[0], *merge_nocs]) for i, c in enumerate(res.parts)],
            processor=0,
            noc=1,
        ),
        fp.compute_kernel(KERNELS["part_compute"], parts, [], unpack_to_dest_fp32=(13, 17), **compute),
        fp.reader_kernel(
            KERNELS["hub_reader"],
            hub,
            [rows, PARTS, TILE, *fp.accessor_args(sparse_query)],
            [(core(res.hub), [sparse_query.buffer_address()])],
        ),
        fp.writer_kernel(
            KERNELS["hub_writer"],
            hub,
            [rows, PARTS],
            [(core(res.hub), [*res.running, raisers, res.stage.address(), *res.landed, *corners, len(res.grid) - 1])],
        ),
        fp.compute_kernel(KERNELS["hub_compute"], hub, [PARTS], unpack_to_dest_fp32=(5, 6), **compute),
        fp.reader_kernel(
            KERNELS["merge_reader"],
            merges,
            [PARTS, LAND_TILES, *fp.accessor_args(projection)],
            [(core(c), [projection.buffer_address(), gate_first + j, KV_TILES]) for j, c in enumerate(res.merges)],
        ),
        fp.writer_kernel(
            KERNELS["merge_writer"],
            merges,
            [],
            [(core(c), [j, *hub_noc, res.running[0], res.stage.address()]) for j, c in enumerate(res.merges)],
        ),
        fp.compute_kernel(KERNELS["merge_compute"], merges, [LAND_TILES], unpack_to_dest_fp32=(14,), **compute),
    ]
    out_kernels, out_cbs = gdn_rows_solve.out_stage(
        res.out_workers, res.stage, OUT_TILES, res.landed, out_weight, packed, OUT_DELAY_US
    )
    table = lambda specs, cores: [fp.cb_descriptor(i, *spec, cores) for i, spec in specs.items()]
    landing = fp.cb_descriptor(CB_LAND, BF16, T16, LAND_TILES, halfprog.core_set([*res.parts, *res.merges]))
    landing.format_descriptors = [
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=T16) for i in (CB_KVROWS, CB_LAND)
    ]
    cbs = [
        *table(GRID_CBS, everywhere),
        landing,
        *table(FOLD_CBS, halfprog.core_set([*res.parts, res.hub])),
        *table(PART_CBS, parts),
        fp.cb_descriptor(CB_TABLE, U32, table_bytes, 1, parts),
        *table(HUB_CBS, hub),
        *table(MERGE_CBS, merges),
    ]
    descriptor = fp.program_descriptor(
        kernels + out_kernels,
        cbs + out_cbs,
        semaphores=[fp.semaphore_descriptor(i, everywhere) for i in range(SEMAPHORES)],
    )
    fp.run_program([sparse_query, *selection, projection, out_weight, packed], descriptor)


register(
    FusedKernel(
        name=NAME,
        replaces="the selection rows, sparse_sdpa, qsa_rows_post_attention and the out-projection linear for the verify's four rows and the draft's one",
        tolerance=COMPONENT,
        fused=run,
        composed=None,
        component_proof="tests/test_qsa_rows_attend_device.py: the partial against exact attention, beside the chain's error",
    )
)
