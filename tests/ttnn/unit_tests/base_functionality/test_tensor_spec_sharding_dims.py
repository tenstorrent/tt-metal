# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn


def _two_core_grid():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})


def _rank2_spec():
    return ttnn.TensorSpec([64, 64], ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("method", ["sharded_across_dims", "sharded_across_dims_except"])
def test_sharding_dims_reject_out_of_range_negative_dim(method, expect_error):
    # Negative indexing on a rank-2 shape reaches -4 through the internal padding, so dim -3 used to
    # write the padding and leave the dimension untouched instead of raising.
    spec = _rank2_spec()

    with expect_error(RuntimeError, "Index -3 is out of range for a shape of rank 2"):
        getattr(spec, method)([-3], _two_core_grid())


@pytest.mark.parametrize(
    "method, shard_shape",
    [("sharded_across_dims", ttnn.Shape([32, 64])), ("sharded_across_dims_except", ttnn.Shape([64, 32]))],
)
def test_sharding_dims_valid_negative_dim_control(method, shard_shape):
    spec = _rank2_spec()

    sharded = getattr(spec, method)([-2], _two_core_grid())

    assert sharded.memory_config.is_sharded()
    assert sharded.memory_config.nd_shard_spec.shard_shape == shard_shape
    assert sharded.shape == spec.shape
