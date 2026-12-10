# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two choices of the host for tensors in L1 (add_program_artifacts.py).

1. Bank-affine split (BANK_AFFINE_L1): with a, b and out interleaved in L1 and enough tiles per cluster, the
   cluster of L1 bank k adds the pages k, k + NB, ... (all local). Where it is taken, and that it is right at
   every plan into a sentinel (each reader, NEO and writer sizes its loop from the plan, so a missing thread
   leaves sentinel tiles), for bfloat16 and float32; the contiguous fallback where a bank's cluster is not in the
   core set; one device session with softmax before and a tt-metal untilize after.
2. One block per shard (IN_PLACE_ONE_BLOCK): the handshake quantum of an all-borrowed shard group is the NEO's
   whole share; a group with a streamed tensor keeps SYNC_TILES. (test_add_sharded.py runs every plan of the
   in-place path into a sentinel with this default.)
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    L1_THREAD_PLAN,
    MIN_TILES_PER_NEO,
    SYNC_TILES,
    bank_affine_split,
    core_set_for,
    in_place_sync_tiles,
    l1_bank_cores,
    shard_group,
    sharded_thread_plan,
    tile_pages,
)

MIN_TILES = MIN_TILES_PER_NEO * L1_THREAD_PLAN[1]
DTYPES = {"bfloat16": (ttnn.bfloat16, torch.bfloat16), "float32": (ttnn.float32, torch.float32)}


def _put(t, device, dtype, memory_config=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(device, shape, dtype_name, seed=0, memory_config=ttnn.L1_MEMORY_CONFIG):
    dtype, torch_dtype = DTYPES[dtype_name]
    torch.manual_seed(seed)
    ta, tb = (torch.randn(shape, dtype=torch_dtype) for _ in range(2))
    return ta, tb, _put(ta, device, dtype, memory_config), _put(tb, device, dtype, memory_config)


def _expected(ta, tb):
    return (ta.double() + tb.double()).to(ta.dtype).double()


def _check(got, ta, tb):
    got, expected = got.double(), _expected(ta, tb)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if ta.dtype == torch.float32:  # the add on the vector unit: exact
        assert torch.equal(got, expected), (got - expected).abs().max()
    else:  # one rounding at pack: within one bfloat16 ULP
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


@pytest.mark.parametrize(
    "shape,affine",
    [((1, 2, 33600), True), ((1, 1, 2048, 256), True), ((1, 1, 1600, 128), False), ((1, 2, 400), False)],
    ids=["33-per-cluster", "16", "7", "1"],
)
def test_bank_affine_split_taken(device, shape, affine):
    """Taken from MIN_TILES tiles on the busiest cluster; then every page is dealt once, to the cluster of its bank."""
    _, _, a, b = _inputs(device, shape, "bfloat16")
    num_tiles = tile_pages(shape)
    split = bank_affine_split((a, b, a), core_set_for(device), num_tiles, MIN_TILES)
    assert (split is not None) == affine
    if split is None:
        return
    engaged, counts, starts, stride = split
    cores = l1_bank_cores(a)
    assert stride == len(cores) and engaged.num_cores() == len(counts)
    pages = sorted(starts[c] + i * stride for c in counts for i in range(counts[c]))
    assert pages == list(range(num_tiles))
    assert all(starts[core] == k for k, core in enumerate(cores))
    # not where a bank's cluster is outside the core set, nor with a tensor outside L1
    one = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))})
    assert bank_affine_split((a, b, a), one, num_tiles, MIN_TILES) is None
    _, _, d, _ = _inputs(device, shape, "bfloat16", memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert bank_affine_split((a, b, d), core_set_for(device), num_tiles, MIN_TILES) is None


@pytest.mark.parametrize("threads", [None, (1, 1, 1), (1, 2, 1), (2, 4, 2), (4, 4, 2)], ids=str)
@pytest.mark.parametrize("dtype_name", list(DTYPES))
def test_every_thread_ran_bank_affine(device, dtype_name, threads):
    """[1,1,1600,384] (600 tiles, 18 or 19 per bank: a ragged last round) into a sentinel, bank-affine."""
    shape = (1, 1, 1600, 384)
    ta, tb, a, b = _inputs(device, shape, dtype_name)
    assert bank_affine_split((a, b, a), core_set_for(device), tile_pages(shape), MIN_TILES) is not None
    out = _put(torch.full(shape, SENTINEL, dtype=ta.dtype), device, DTYPES[dtype_name][0])
    # the stream's split (L1-interleaved calls run in place by default, so the regime is pinned)
    knobs = {"regime": "interleaved_stream", **({} if threads is None else {"threads": threads})}
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _check(ttnn.to_torch(out), ta, tb)


def test_bank_affine_off_and_sub_core_grids(device):
    """bank_affine=False and a core set without every bank's cluster run the contiguous split, also right."""
    shape = (1, 1, 1600, 384)
    ta, tb, a, b = _inputs(device, shape, "float32")
    out = _put(torch.full(shape, SENTINEL), device, ttnn.float32)
    _dispatch(
        a, b, out, default_compute_kernel_config(), core_set_for(device), bank_affine=False, regime="interleaved_stream"
    )
    _check(ttnn.to_torch(out), ta, tb)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))})
    _check(ttnn.to_torch(add(a, b, sub_core_grids=cores)), ta, tb)


@pytest.mark.parametrize("dtype_name", list(DTYPES))
def test_device_session_bank_affine(device, dtype_name):
    """The bank-affine path after an implicit-sync tt-metal program (softmax) and before an untagged one (the
    untilize of to_layout), in one device session; then a DRAM add after the untilize."""
    ts, _, s, _ = _inputs(device, (1, 1, 64, 128), "bfloat16", seed=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.experimental.quasar.softmax(s, dim=-1)
    ta, tb, a, b = _inputs(device, (1, 2, 33600), dtype_name)
    out = add(a, b)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
    _check(row_major, ta, tb)
    tc, td, c, d = _inputs(device, (1, 1, 96, 96), dtype_name, seed=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _check(ttnn.to_torch(add(c, d)), tc, td)


@pytest.mark.parametrize(
    "shape,sharding,result,expected",
    [
        ((1, 1, 2048, 256), "height", "height", 4),  # 16 tiles per shard, C = 4: one block of 4 per NEO
        ((1, 1, 2048, 256), "width", "width", 16),  # 64 per shard
        ((1, 1, 32, 256), "width", "width", 1),  # 1 per shard, C = 1
        ((1, 1, 2048, 256), "height", "DRAM", SYNC_TILES),  # result streamed: the default quantum
    ],
    ids=["height", "width", "qwen-width", "height-into-dram"],
)
def test_in_place_one_block(device, shape, sharding, result, expected):
    a, b = (put(torch.randn(shape), device, ttnn.float32, sharding) for _ in range(2))
    out = put(torch.zeros(shape), device, ttnn.float32, result)
    group = shard_group(a, b, out)
    assert group is not None
    _, C, _ = sharded_thread_plan(group.tiles)
    assert in_place_sync_tiles(group, C) == expected
