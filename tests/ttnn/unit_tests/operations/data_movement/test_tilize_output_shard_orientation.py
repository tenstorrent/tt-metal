# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tilize keeps the requested output shard mapping when the zero-copy factory cannot."""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal

HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WIDTH = ttnn.TensorMemoryLayout.WIDTH_SHARDED
BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED
ROW_MAJOR = ttnn.ShardOrientation.ROW_MAJOR
COL_MAJOR = ttnn.ShardOrientation.COL_MAJOR


def _config(layout, orientation, grid_end=(1, 1), shard_shape=(64, 64)):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))])
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, orientation))


@pytest.mark.parametrize(
    "shape,input_config,output_config,single_core",
    [
        ((256, 64), _config(HEIGHT, ROW_MAJOR), _config(HEIGHT, COL_MAJOR), False),
        ((256, 64), _config(HEIGHT, COL_MAJOR), _config(HEIGHT, ROW_MAJOR), False),
        ((64, 256), _config(WIDTH, ROW_MAJOR), _config(WIDTH, COL_MAJOR), False),
        ((128, 128), _config(BLOCK, ROW_MAJOR), _config(BLOCK, COL_MAJOR), False),
        ((256, 64), _config(HEIGHT, ROW_MAJOR), _config(HEIGHT, COL_MAJOR), True),
        ((256, 64), _config(HEIGHT, ROW_MAJOR), _config(HEIGHT, ROW_MAJOR, (3, 0)), False),
        ((256, 64), _config(HEIGHT, ROW_MAJOR), _config(HEIGHT, ROW_MAJOR, (1, 0), (128, 64)), False),
        ((256, 64), _config(HEIGHT, ROW_MAJOR), _config(HEIGHT, ROW_MAJOR), False),
    ],
    ids=["height-flip", "height-reverse-flip", "width-flip", "block-flip", "single-core", "grid", "shape", "matching"],
)
def test_tilize_honors_requested_shard_spec(device, shape, input_config, output_config, single_core):
    torch_input = torch.randn((1, 1, *shape), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_config)
    sub_core_grids = (
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))]) if single_core else None
    )
    output = ttnn.tilize(tt_input, memory_config=output_config, sub_core_grids=sub_core_grids)
    assert output.memory_config() == output_config
    assert_equal(ttnn.to_torch(output), torch_input)
