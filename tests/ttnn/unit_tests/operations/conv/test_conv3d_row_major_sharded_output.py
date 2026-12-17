# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# conv3d's writer pages one output position's channels at a time, which is wrong for a sharded output whose
# shard is narrower than the channels (a page is a sub-row). The wrapper reshards through an interleaved
# output; pin every ND-sharded case and the controls to torch.

import pytest
import torch
import ttnn


def nd_l1_sharded(shard, ranges, orientation):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*lo), ttnn.CoreCoord(*hi)) for lo, hi in ranges})
    spec = ttnn.NdShardSpec(ttnn.Shape(shard), grid, orientation, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D)
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


def block_l1_sharded(shard, last_x, last_y):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last_x, last_y))})
    spec = ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


@pytest.mark.parametrize(
    "mem",
    [
        nd_l1_sharded([1, 2, 2, 1, 16], [((0, 0), (6, 0)), ((0, 1), (0, 1))], ttnn.ShardOrientation.COL_MAJOR),
        nd_l1_sharded([1, 2, 2, 1, 16], [((0, 0), (5, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        nd_l1_sharded([1, 2, 2, 1, 32], [((0, 0), (2, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        # Classic 2D BLOCK_SHARDED, shards narrower than the 32 channels: hits the shard_spec()->shape[1] branch.
        block_l1_sharded([4, 16], 1, 2),
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.L1_MEMORY_CONFIG,
    ],
    ids=["nd16_col", "nd16_row", "nd32_row", "block16", "dram", "l1"],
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
