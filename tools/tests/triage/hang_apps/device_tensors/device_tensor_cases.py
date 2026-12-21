# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The tensors device_tensors.py plants. test_triage.py reads this too, so both agree on names and values."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import ceil, prod

READY_LINE = "Device tensors are ready."
# The app prints "TENSOR <name> <tensor id>" for each tensor it plants, so the test can find it by its id.
TENSOR_LINE = "TENSOR"


@dataclass(frozen=True)
class Case:
    name: str
    data_type: str  # as triage prints it
    layout: str  # ROW_MAJOR or TILE
    shape: tuple[int, ...]
    buffer: str = "DRAM"  # DRAM or L1
    sharding: str | None = None  # HEIGHT_SHARDED, WIDTH_SHARDED, BLOCK_SHARDED or ND_SHARDED; None is interleaved
    shard_shape: tuple[int, int] | None = None  # in the last two dimensions
    shard_grid: tuple[int, int] = (1, 1)  # cores (DRAM banks for DRAM) in x and y, starting at (0, 0)
    per_core: bool = False
    tile: tuple[int, int] | None = None  # None is the default 32x32 tile
    transpose_tile: bool = False
    single_device: bool = False  # only on the first device of the mesh


INTERLEAVED = [
    Case("dram_bfloat16_tiles", "BFLOAT16", "TILE", (1, 1, 40, 70)),  # padded in both dimensions
    Case("dram_uint32_batched_tiles", "UINT32", "TILE", (2, 3, 33, 65)),  # more pages than DRAM banks
    Case("dram_uint32_vector_tiles", "UINT32", "TILE", (40,)),  # padded to a higher rank
    # Several pages per bank, each shorter than its alignment.
    Case("dram_float32_rows", "FLOAT32", "ROW_MAJOR", (1, 2, 13, 7)),
    Case("dram_uint8_rows", "UINT8", "ROW_MAJOR", (3, 101)),  # pages of an odd number of bytes
    Case("dram_int8_rows", "INT8", "ROW_MAJOR", (3, 100)),
    Case("dram_uint32_short_rows", "UINT32", "ROW_MAJOR", (1, 5)),  # fewer values than Values shows: no "..."
    Case("l1_int32_rows", "INT32", "ROW_MAJOR", (300, 5), "L1"),
    Case("l1_uint16_tiles", "UINT16", "TILE", (20, 40), "L1"),
    # A square tile is stored as its transpose; a 32x16 tile keeps its face order and transposes each face.
    Case("dram_uint32_transposed_tiles", "UINT32", "TILE", (1, 1, 40, 70), tile=(32, 32), transpose_tile=True),
    Case("l1_uint32_transposed_32x16_tiles", "UINT32", "TILE", (40, 40), "L1", tile=(32, 16), transpose_tile=True),
]

L1_PER_CORE = Case(
    "l1_per_core", "UINT32", "ROW_MAJOR", (4, 24), "L1", "HEIGHT_SHARDED", (1, 24), (4, 1), per_core=True
)
SHARDED = [
    # The layout models keep per-core metadata in.
    Case("l1_height_sharded", "UINT32", "ROW_MAJOR", (4, 96), "L1", "HEIGHT_SHARDED", (1, 96), (4, 1)),
    Case("l1_width_sharded", "UINT32", "ROW_MAJOR", (4, 64), "L1", "WIDTH_SHARDED", (4, 16), (4, 1)),
    L1_PER_CORE,
    # Only on one device of the mesh, the way blaze uploads per-core weights.
    replace(L1_PER_CORE, name="l1_single_device", single_device=True),
    # The layout models keep big weights in.
    Case("dram_width_sharded_tiles", "UINT32", "TILE", (64, 128), "DRAM", "WIDTH_SHARDED", (64, 32), (4, 1)),
    # Five shards dealt out to two banks in turn, so a bank holds several.
    Case("dram_nd_sharded_tiles", "UINT32", "TILE", (1, 1, 160, 32), "DRAM", "ND_SHARDED", (32, 32), (2, 1)),
    # Block sharding, with shards cut off at the right and bottom edges: 64x64, 64x32, 32x64 and 32x32.
    Case("l1_block_sharded_edge_tiles", "UINT32", "TILE", (96, 96), "L1", "BLOCK_SHARDED", (64, 64), (2, 2)),
    # Wide shards, cut off, and a core that holds a full shard and a cut-off one.
    Case("l1_nd_wide_edge_tiles", "UINT32", "TILE", (1, 1, 96, 96), "L1", "ND_SHARDED", (64, 64), (3, 1)),
    # Each batch is sharded on its own: two shards per batch, the second cut off.
    Case("l1_nd_batched_tiles", "UINT32", "TILE", (2, 1, 96, 32), "L1", "ND_SHARDED", (64, 32), (2, 2)),
]

# Lifetime cases, each a SMALL tensor or a view of one. Only a tensor whose memory is allocated is dumped.
SMALL = Case("small", "UINT32", "ROW_MAJOR", (2, 8))
FREED = "freed"  # ttnn.deallocate, while the app still holds it
DELETED = "deleted"  # its last reference dropped
COPIED = "copied"  # new values written into its buffer after it was made, as blaze writes weights: dumped
RENAMED = "renamed"  # given a new id from Python, as ttnn's logging mode does: dumped by the id it was made with
RENAMED_NEW_ID = "renamed_new_id"  # that new id, which does not find it
NEW_ID = 10**12  # far above the ids ttnn hands out
# Views: one of a tensor that lives is dumped, one of a freed tensor is not.
VIEW = "view"
VIEW_OF_FREED = "view_of_freed"
WRITTEN_VIEW = "written_view"  # new values written through a view after it was made: dumped
VIEW_SHAPE = (1, 2, 8)
# The out= tensor of ttnn.cumsum, whose storage the op replaces with its result's.
ACCUMULATED = "accumulated"
ACCUMULATED_SHAPE = (2, 32)
# A per-core view of the first rows of PER_CORE_VIEW_OWNER, on its grid of four cores: one core holds no data.
PER_CORE_VIEW = "per_core_view"
PER_CORE_VIEW_OWNER = L1_PER_CORE
PER_CORE_VIEW_ROWS = 3
FREED_PER_CORE_VIEW = "freed_per_core_view"  # another such view, freed while the app still holds it
# Made under graph capture without dispatch: no device memory. "captured_<k>" names each id it may have.
CAPTURED = "captured"
CLOSED_SUBMESH = "closed_submesh"  # on a submesh that is then closed, which frees its memory
# The op left running, and its tensors.
ADDED = "added"  # made by ttnn.add, then given a new id from Python, which the op that uses it does not see
# A reshape of an op's result, as ttnn.softmax returns its result: a view of a tensor that is gone right away.
RESHAPED = "reshaped"
RESHAPED_SHAPE = (1, 32, 64)
# Its sum has more values than --max-tensor-values' default, so a dump reads only the sum's first tile.
RUNNING_INPUT = Case("running_input", "BFLOAT16", "TILE", (32, 64))
RUNNING_NAN = Case("running_nan", "FLOAT32", "ROW_MAJOR", (2, 8))
RUNNING_OUTPUT = Case("running_output", "UINT32", "ROW_MAJOR", (2, 8))
RUNNING_CORE = (5, 5)
# name of the compile-time arg -> the tensor whose address it holds. A plain named arg and a blaze-style one (ns.field).
NAMED_ARG = ("cache_addr", Case("named_by_arg", "UINT32", "ROW_MAJOR", (4, 8), "L1"))
BLAZE_NAMED_ARG = ("cache.metadata_addr", Case("named_by_blaze_arg", "UINT32", "ROW_MAJOR", (4, 8)))


# An op launched twice and done when the app is ready, its kernel getting tensors' addresses as named args: those
# NAMED_ARGS name as of the last launch, and NAMED_REPLACED gets no name.
NAMED_PREFIX = "done"
NAMED_BY_COMPILE_ARG = "by_compile_arg"
NAMED_BY_COMMON_ARG = "by_common_arg"  # made between the launches, and given at the second
NAMED_BY_CORE_ARG = "by_core_arg"
NAMED_ARGS = {
    NAMED_BY_COMPILE_ARG: f"{NAMED_PREFIX}.weights_addr",
    NAMED_BY_COMMON_ARG: f"{NAMED_PREFIX}.table_addr",
    NAMED_BY_CORE_ARG: f"{NAMED_PREFIX}.base",
}
NAMED_REPLACED = "common_arg_of_the_first_launch"  # a runtime arg means its value at the last launch


def values(case: Case) -> list:
    """The planted values, row-major: exact in their type, and different wherever a page could be misplaced."""
    count = prod(case.shape)
    if case.data_type == "UINT8":
        return [i % 251 for i in range(count)]
    if case.data_type == "INT8":
        return [i % 251 - 125 for i in range(count)]
    # The unsigned values have the top bit set and the signed ones cross zero, so a wrong sign shows.
    if case.data_type == "UINT16":
        return [0xF000 + i for i in range(count)]
    if case.data_type == "UINT32":
        return [0xF0000000 + i for i in range(count)]
    if case.data_type == "INT32":
        return [i - count // 2 for i in range(count)]
    if case.data_type == "FLOAT32":
        return [(i - count // 2) * 0.5 for i in range(count)]
    return [(i % 251 - 125) * 0.5 for i in range(count)]  # a bfloat16 holds 8 significant bits


def running_nan_values() -> list:
    """RUNNING_NAN's values: the first a NaN, as memory left behind by a hang often holds."""
    return [float("nan"), *values(RUNNING_NAN)[1:]]


def accumulated_input() -> list:
    """What the app sums: small whole numbers, which a float32 sum keeps exact."""
    return [float(i % 50) for i in range(prod(ACCUMULATED_SHAPE))]


def accumulated_values() -> list:
    """The running sum down the rows (dim 0) of accumulated_input(), row-major."""
    rows, width = ACCUMULATED_SHAPE
    data = accumulated_input()
    return [sum(data[column : (row + 1) * width : width]) for row in range(rows) for column in range(width)]


def copied_values() -> list:
    """What the app writes into the COPIED tensor, unlike what it was created with."""
    return [value + 0x100 for value in values(SMALL)]


def shards(case: Case) -> dict[tuple[str, int], tuple[list[int], list]]:
    """
    (core "x,y", shard number on that core) -> (shape, values) of the shard, as triage shows it.

    Shards are numbered row-major over the tensor; dimensions before the shard's first one fold into it. A shard cut
    off at the tensor's edge holds only the part inside the tensor. BLOCK_SHARDED puts shard (row, column) on core
    (column, row); the others deal the shards out to the cores in turn, row-major over the core grid.
    """
    assert case.shard_shape is not None
    shard = list(case.shard_shape)
    if case.sharding == "ND_SHARDED":
        shard = [1] * (len(case.shape) - 2) + shard  # as device_tensors.py builds the shard spec
    leading = len(case.shape) - len(shard) + 1
    tensor = [prod(case.shape[:leading]), *case.shape[leading:]]
    strides = [prod(tensor[dim + 1 :]) for dim in range(len(tensor))]
    cores = [f"{i % case.shard_grid[0]},{i // case.shard_grid[0]}" for i in range(prod(case.shard_grid))]
    all_values = values(case)
    result: dict[tuple[str, int], tuple[list[int], list]] = {}
    grid = [ceil(extent / shard_extent) for extent, shard_extent in zip(tensor, shard)]
    for number, index in enumerate(product(*(range(extent) for extent in grid))):
        if case.sharding == "BLOCK_SHARDED":
            core, on_core = f"{index[1]},{index[0]}", 0
        else:
            core, on_core = cores[number % len(cores)], number // len(cores)
        ranges = [range(i * s, min((i + 1) * s, t)) for i, s, t in zip(index, shard, tensor)]
        held = [all_values[sum(e * stride for e, stride in zip(element, strides))] for element in product(*ranges)]
        result[(core, on_core)] = ([prod(len(r) for r in ranges[:-1]), len(ranges[-1])], held)
    return result
