# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers for the convolution tests that follow an op's docstring."""

import ttnn


def docstring_sharded_input_config(memory_layout, buffer_type, rows, channels):
    """A two- or four-core shard spec over the flattened [1, 1, rows, channels] input."""
    if memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        end, shard_shape = (1, 0), (rows // 2, channels)
    elif memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        end, shard_shape = (1, 0), (rows, channels // 2)
    else:
        end, shard_shape = (1, 1), (rows // 2, channels // 2)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))})
    return ttnn.MemoryConfig(
        memory_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
