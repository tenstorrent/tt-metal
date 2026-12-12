# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Row-major ops whose writer pages a whole row at a time give wrong values (and overrun shard ends) when
# the output is width/block/ND sharded, because such a page is only a sub-row. Each op reshards through an
# interleaved output; these tests pin the result to torch for every sharded layout and the controls.

import pytest
import torch
import ttnn

TML = ttnn.TensorMemoryLayout


def l1_sharded(layout, last_x, last_y, shard):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last_x, last_y))})
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


def nd_l1_sharded(shard, ranges, orientation):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*lo), ttnn.CoreCoord(*hi)) for lo, hi in ranges})
    spec = ttnn.NdShardSpec(ttnn.Shape(shard), grid, orientation, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D)
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


def embedding_mem(name):
    return {
        "width": l1_sharded(TML.WIDTH_SHARDED, 1, 0, [32, 32]),
        "block": l1_sharded(TML.BLOCK_SHARDED, 1, 0, [32, 32]),
        "height": l1_sharded(TML.HEIGHT_SHARDED, 0, 0, [32, 64]),
        "dram": ttnn.DRAM_MEMORY_CONFIG,
    }[name]


@pytest.mark.parametrize("mem", ["width", "block", "height", "dram"])
@pytest.mark.parametrize("index_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_embedding_sharded_output(device, mem, index_layout):
    table = ((torch.arange(8 * 64) % 255 - 127) / 8).reshape(8, 64)
    weights = ttnn.from_torch(table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ids = (torch.arange(32, dtype=torch.int32) * 3 % 8).reshape(1, 32)
    idx = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=index_layout, device=device)
    want = torch.nn.functional.embedding(ttnn.to_torch(idx).long(), ttnn.to_torch(weights))
    got = ttnn.to_torch(ttnn.embedding(idx, weights, layout=ttnn.TILE_LAYOUT, memory_config=embedding_mem(mem)))
    assert torch.equal(got, want)


def test_embedding_preallocated_sharded_output(device):
    table = ((torch.arange(8 * 64) % 255 - 127) / 8).reshape(8, 64)
    weights = ttnn.from_torch(table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ids = (torch.arange(32, dtype=torch.int32) * 3 % 8).reshape(1, 32)
    idx = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    want = torch.nn.functional.embedding(ttnn.to_torch(idx).long(), ttnn.to_torch(weights))
    out = ttnn.from_torch(
        torch.zeros(1, 32, 64),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=embedding_mem("width"),
    )
    got = ttnn.embedding(idx, weights, layout=ttnn.TILE_LAYOUT, output_tensor=out)
    assert got.buffer_address() == out.buffer_address()
    assert torch.equal(ttnn.to_torch(got), want)


@pytest.mark.parametrize(
    "mem",
    [
        l1_sharded(TML.WIDTH_SHARDED, 1, 0, [32, 32]),
        l1_sharded(TML.BLOCK_SHARDED, 1, 1, [16, 32]),
        l1_sharded(TML.HEIGHT_SHARDED, 0, 0, [32, 64]),
        ttnn.DRAM_MEMORY_CONFIG,
    ],
    ids=["width", "block", "height", "dram"],
)
@pytest.mark.parametrize("op", [ttnn.scatter, ttnn.scatter_add], ids=["scatter", "scatter_add"])
def test_scatter_sharded_output(device, mem, op):
    rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    x = ttnn.from_torch(((torch.arange(2048) % 255 - 127) / 8).reshape(1, 1, 32, 64), dtype=ttnn.bfloat16, **rm)
    cols = (torch.arange(32).reshape(32, 1) + 4 * torch.arange(16)) % 64
    index = ttnn.from_torch(cols.reshape(1, 1, 32, 16).int(), dtype=ttnn.uint32, **rm)
    src = ttnn.from_torch(((torch.arange(512) % 64 + 1) / 8).reshape(1, 1, 32, 16), dtype=ttnn.bfloat16, **rm)
    xt, it, st = ttnn.to_torch(x).float(), ttnn.to_torch(index).long(), ttnn.to_torch(src).float()
    want = xt.scatter(-1, it, st) if op is ttnn.scatter else xt.scatter_add(-1, it, st)
    got = ttnn.to_torch(op(x, -1, index, src, memory_config=mem)).float()
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "mem",
    [
        nd_l1_sharded([1, 2, 2, 1, 16], [((0, 0), (6, 0)), ((0, 1), (0, 1))], ttnn.ShardOrientation.COL_MAJOR),
        nd_l1_sharded([1, 2, 2, 1, 16], [((0, 0), (5, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        nd_l1_sharded([1, 2, 2, 1, 32], [((0, 0), (2, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.L1_MEMORY_CONFIG,
    ],
    ids=["nd16_col", "nd16_row", "nd32_row", "dram", "l1"],
)
def test_conv3d_sharded_output(device, mem):
    g = torch.Generator().manual_seed(0)
    x_host = torch.randint(-1, 2, (1, 2, 2, 4, 32), generator=g).bfloat16()
    w_host = torch.randint(-1, 2, (32, 32, 1, 1, 2), generator=g).bfloat16()
    x = ttnn.from_torch(
        x_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    w = ttnn.from_torch(
        w_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    want = torch.nn.functional.conv3d(ttnn.to_torch(x).double().permute(0, 4, 1, 2, 3), ttnn.to_torch(w).double())
    want = want.permute(0, 2, 3, 4, 1)
    got = ttnn.to_torch(
        ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=ttnn.from_device(w),
            device=device,
            dtype=ttnn.bfloat16,
            output_channels=32,
            kernel_size=[1, 1, 2],
            memory_config=mem,
        )
    ).double()
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "mem",
    [
        l1_sharded(TML.WIDTH_SHARDED, 1, 0, [2048, 16]),
        l1_sharded(TML.BLOCK_SHARDED, 1, 1, [1024, 16]),
        l1_sharded(TML.HEIGHT_SHARDED, 1, 0, [1024, 32]),
        ttnn.DRAM_MEMORY_CONFIG,
    ],
    ids=["width", "block", "height", "dram"],
)
def test_moreh_getitem_sharded_output(device, mem):
    rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x = ttnn.from_torch(torch.arange(2 * 2 * 32 * 32, dtype=torch.int32).reshape(2, 2, 32, 32), dtype=ttnn.int32, **rm)
    idx = ttnn.from_torch(torch.arange(32, dtype=torch.int32) * 7 % 3 % 2, dtype=ttnn.int32, **rm)
    want = ttnn.to_torch(x)[ttnn.to_torch(idx).long()]
    got = ttnn.to_torch(ttnn.moreh_getitem(x, [idx], [0], memory_config=mem))
    assert torch.equal(got, want)


def moe_width_sharded(cores, shard_width):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    spec = ttnn.ShardSpec(grid, [1, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(TML.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


@pytest.mark.parametrize(
    "n, mem",
    [
        (32, moe_width_sharded(2, 16)),
        (64, moe_width_sharded(4, 16)),
        (32, moe_width_sharded(1, 32)),
        (32, ttnn.DRAM_MEMORY_CONFIG),
    ],
    ids=["w2x16", "w4x16", "w1x32", "dram"],
)
def test_moe_routing_remap_sharded_output(device, n, mem):
    host = ((torch.arange(n) % 31 + 1) / 8).reshape(1, n)
    x = ttnn.from_torch(
        host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    want = ttnn.to_torch(x)
    got = ttnn.to_torch(ttnn.moe_routing_remap(x, n, 1, 0, memory_config=mem))
    assert torch.equal(got, want)


def test_moe_routing_remap_preallocated_sharded_output(device):
    host = ((torch.arange(32) % 31 + 1) / 8).reshape(1, 32)
    x = ttnn.from_torch(
        host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    want = ttnn.to_torch(x)
    out = ttnn.from_torch(
        torch.zeros(1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=moe_width_sharded(2, 16),
    )
    got = ttnn.moe_routing_remap(x, 32, 1, 0, optional_output_tensor=out)
    assert got.buffer_address() == out.buffer_address()
    assert torch.equal(ttnn.to_torch(got), want)
