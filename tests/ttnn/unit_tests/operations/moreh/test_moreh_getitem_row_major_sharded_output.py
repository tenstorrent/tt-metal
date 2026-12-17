# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# moreh_getitem's writer pages a whole row at a time, which is wrong for a width/block-sharded output (a
# page is only a sub-row). The wrapper reshards through an interleaved output; a sharded input is moved to
# interleaved first because the reader shares the same assumption. Pin every layout and control to torch.

import pytest
import torch
import ttnn

TML = ttnn.TensorMemoryLayout


def l1_sharded(layout, last_x, last_y, shard):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last_x, last_y))})
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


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


def test_moreh_getitem_sharded_input_default_memory_config(device):
    # No memory_config and no output: the prim defaults the output to the input's (width-sharded) config, so
    # the wrapper must detour on a width-sharded input and interleave it first. idx keeps the output shape.
    x_host = torch.arange(2 * 2 * 32 * 32, dtype=torch.int32).reshape(2, 2, 32, 32)
    idx_host = torch.tensor([1, 0], dtype=torch.int32)
    want = x_host[idx_host.long()]
    x = ttnn.from_torch(
        x_host,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=l1_sharded(TML.WIDTH_SHARDED, 1, 0, [128, 16]),
    )
    idx = ttnn.from_torch(
        idx_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(ttnn.moreh_getitem(x, [idx], [0]))
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "out_mem",
    [ttnn.DRAM_MEMORY_CONFIG, l1_sharded(TML.HEIGHT_SHARDED, 0, 0, [128, 32])],
    ids=["dram_out", "height_out"],
)
def test_moreh_getitem_sharded_input_non_detoured_output(device, out_mem):
    # A width-sharded input with a non-detoured output (DRAM or height-sharded) still skips the reshard, so
    # the input must be interleaved regardless: the prim reader pages whole rows and reads a sub-row shard wrong.
    x_host = torch.arange(2 * 2 * 32 * 32, dtype=torch.int32).reshape(2, 2, 32, 32)
    idx_host = torch.tensor([1, 0], dtype=torch.int32)
    want = x_host[idx_host.long()]
    x = ttnn.from_torch(
        x_host,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=l1_sharded(TML.WIDTH_SHARDED, 1, 0, [128, 16]),
    )
    idx = ttnn.from_torch(
        idx_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(ttnn.moreh_getitem(x, [idx], [0], memory_config=out_mem))
    assert torch.equal(got, want)
