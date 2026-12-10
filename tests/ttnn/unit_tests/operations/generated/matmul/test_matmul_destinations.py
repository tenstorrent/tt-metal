# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of where matmul puts its result: every destination `memory_config` can name.

- a sharded L1 config without a shard spec: the op makes the spec for the result's shape, whole tiles to a shard;
- under a 1D program config and a sharded config without a shard spec, the shards are the config's
  `[per_core_M * 32, per_core_N * 32]`, one core per shard;
- every destination, then a program of tt-metal's own (`to_layout` to row-major) on the result, in one session.
"""

import pytest

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    program_config,
    random_operands,
    read,
    read_untilized,
    reference,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul

_AUTO = {
    "height": "L1_HEIGHT_SHARDED_MEMORY_CONFIG",
    "width": "L1_WIDTH_SHARDED_MEMORY_CONFIG",
    "block": "L1_BLOCK_SHARDED_MEMORY_CONFIG",
}

# The config the op gives a 256 x 256 result (8 x 8 tiles) on Quasar's 8 x 4 grid: the result's rows (height),
# columns (width) or both (block) dealt evenly, in whole tiles, to the largest number of cores of the grid that
# divides them. (strategy, shard shape, cores)
_SIZED = {
    "height": (ttnn.ShardStrategy.HEIGHT, (32, 256), 8),  # 8 tile rows over 8 cores
    "width": (ttnn.ShardStrategy.WIDTH, (256, 32), 8),  # 8 tile columns over 8 cores
    "block": (ttnn.ShardStrategy.BLOCK, (64, 32), (8, 4)),  # 8 cores across, 4 down
}


@pytest.mark.parametrize("how", ["height", "width", "block"])
def test_auto_shard_spec_then_untilize(device, how):
    """A sharded config without a shard spec: the result carries the spec the op makes for its shape (whole tiles),
    the right values, and tt-metal's own untilize runs on it in the same session."""
    ta, tb, a, b = random_operands(device, (1, 1, 256, 128), (1, 1, 128, 256))
    out = matmul(a, b, memory_config=getattr(ttnn, _AUTO[how]))
    want = sharded_memory_config(*_SIZED[how])
    assert out.memory_config() == want
    shard = tuple(out.memory_config().shard_spec.shape)
    assert shard[0] % 32 == 0 and shard[1] % 32 == 0
    assert_with_pcc(reference(ta, tb), read_untilized(out), 0.99)


def test_l1_interleaved_then_untilize(device):
    ta, tb, a, b = random_operands(device, (1, 1, 64, 128), (1, 1, 128, 96), seed=1)
    out = matmul(a, b, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config() == ttnn.L1_MEMORY_CONFIG
    assert_with_pcc(reference(ta, tb), read_untilized(out), 0.99)


@pytest.mark.parametrize(
    "how, a_shape, b_shape, cores",
    [
        ("width", (1, 1, 32, 1024), (1, 1, 1024, 512), 4),  # N = 512 = 4 shards of per_core_N = 4 tiles
        ("height", (1, 1, 128, 1024), (1, 1, 1024, 128), 4),  # M = 128 = 4 shards of per_core_M = 1 tile
    ],
)
def test_auto_shards_from_1d_config(device, how, a_shape, b_shape, cores):
    ta, tb, a, b = random_operands(device, a_shape, b_shape, seed=2)
    config = program_config(
        "1d",
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=2,
        per_core_M=1,
        per_core_N=4,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=how == "width",
    )
    out = matmul(a, b, memory_config=getattr(ttnn, _AUTO[how]), program_config=config)
    spec = out.memory_config().shard_spec
    assert tuple(spec.shape) == (32, 128)
    assert spec.grid.num_cores() == cores
    assert_with_pcc(reference(ta, tb), read(out), 0.99)
