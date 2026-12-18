# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers for the convolution tests that follow an op's docstring."""

import pytest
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


def check_docstring_says(op, sentence):
    """Fail the test unless the op's docstring contains `sentence`, wherever its lines wrap.

    A test case that checks a rule from the docstring names the sentence that states it, so the case fails once that
    sentence changes, and the case gets updated together with the rule.
    """
    if sentence not in " ".join(op.__doc__.split()):
        pytest.fail(f"the docstring no longer says: {sentence!r}")


def placement(tensor):
    """Where a device tensor is, in the docstrings' words: "L1 sharded", "DRAM interleaved", and so on."""
    memory_config = tensor.memory_config()
    buffer_type = "L1" if memory_config.buffer_type == ttnn.BufferType.L1 else "DRAM"
    return f"{buffer_type} {'sharded' if memory_config.is_sharded() else 'interleaved'}"
