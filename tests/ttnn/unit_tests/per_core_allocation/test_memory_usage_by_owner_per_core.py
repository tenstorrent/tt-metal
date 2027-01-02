# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental_get_memory_usage_by_owner with per-core L1 buffers, which each chip's own allocator holds.

The local conftest.py sets TT_METAL_ALLOCATOR_MODE_HYBRID=1 and creates the device.
"""

import torch
import ttnn
from conftest import requires_hybrid_allocator


def _single_core_tensor(device, core, shard_bytes, per_core):
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), [1, shard_bytes], ttnn.ShardOrientation.ROW_MAJOR
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    if per_core:
        mem_config.experimental_set_per_core_allocation(True)
    data = torch.zeros(1, shard_bytes, dtype=torch.uint8)
    return ttnn.from_torch(
        data, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
    )


def _usage(device, owner, buffer_type):
    for entry in ttnn.experimental_get_memory_usage_by_owner(device):
        if entry.owner == owner and entry.buffer_type == buffer_type:
            return entry
    return None


@requires_hybrid_allocator
def test_memory_usage_by_owner_counts_per_core_buffers(device):
    shard_bytes = 1024
    with ttnn.experimental_memory_owner("model_a"):
        # Two per-core buffers on different cores, and one lockstep buffer.
        per_core = [_single_core_tensor(device, ttnn.CoreCoord(x, 0), shard_bytes, per_core=True) for x in range(2)]
        lockstep = _single_core_tensor(device, ttnn.CoreCoord(0, 0), shard_bytes, per_core=False)

    entry = _usage(device, "model_a", ttnn.BufferType.L1)
    assert entry is not None
    assert (entry.num_buffers, entry.total_bytes) == (3, 3 * shard_bytes)
    # Every bank holds the lockstep buffer; the busiest core also holds one per-core buffer.
    assert entry.bytes_per_bank == 2 * shard_bytes

    for tensor in per_core:
        tensor.deallocate()
    entry = _usage(device, "model_a", ttnn.BufferType.L1)
    assert (entry.num_buffers, entry.total_bytes, entry.bytes_per_bank) == (1, shard_bytes, shard_bytes)
    lockstep.deallocate()
    assert _usage(device, "model_a", ttnn.BufferType.L1) is None
