# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-52: experimental persistent-buffer TP all-reduce for Flash-Next decode.

Initial scope: BF16, one decode token per mesh row, Blackhole Galaxy 8x4.
The synchronous path remains the default. Do not use for FP32 GDN yet.
"""

import torch

import ttnn
from models.tt_transformers.tt.ccl import get_num_links


class TPAsyncReducer:
    def __init__(self, mesh, hidden, tp_axis=1, enabled=False):
        self.mesh = mesh
        self.hidden = hidden
        self.tp_axis = tp_axis
        self.enabled = enabled
        self._next_sem = 0
        self._semaphores = []
        self._buffer = None
        self._input_memcfg = None
        if not enabled:
            return
        if tuple(mesh.shape) != (8, 4) or tp_axis != 1:
            raise ValueError("TEN-52 async decode currently supports only Galaxy 8x4, TP axis 1")
        self._num_links = min(2, get_num_links(mesh, tp_axis))
        if self._num_links < 1:
            raise ValueError("TEN-52: no TP Ethernet links available")
        if hidden % 32:
            raise ValueError("TEN-52 hidden width must be tile aligned")

        grid = mesh.compute_with_storage_grid_size()
        num_tiles = hidden // 32
        max_cores = min(8, grid.x, num_tiles)
        if max_cores < 1:
            raise ValueError("No compute cores available")

        # Select the largest core count that divides the tile count exactly.
        # This avoids padded shards and guarantees tile-aligned widths.
        cores = next(c for c in range(max_cores, 0, -1) if num_tiles % c == 0)
        shard_width = hidden // cores

        assert shard_width % 32 == 0
        assert shard_width * cores == hidden
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
        self._input_memcfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [32, shard_width], ttnn.ShardOrientation.ROW_MAJOR),
        )
        buffer_memcfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [32, shard_width * 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self._buffer = ttnn.from_torch(
            torch.zeros((1, 1, 32, shard_width * cores * 4), dtype=torch.bfloat16),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=buffer_memcfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._semaphores = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]

    def reduce(self, partial, *, decode=False):
        """Return output without consuming partial; caller owns/deallocates it."""
        if not self.enabled or not decode:
            return ttnn.all_reduce(partial, cluster_axis=self.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if tuple(partial.shape) != (1, 1, 1, self.hidden):
            raise ValueError(f"TEN-52 expected [1,1,1,{self.hidden}], got {tuple(partial.shape)}")
        if partial.dtype != ttnn.bfloat16:
            raise ValueError("TEN-52 requires BF16 input")
        if partial.layout != ttnn.TILE_LAYOUT:
            raise ValueError("TEN-52 requires TILE_LAYOUT")
        # The collective requires L1 sharded input, unlike the DRAM baseline.
        sharded = ttnn.to_memory_config(partial, self._input_memcfg)
        try:
            # The all_reduce_async device kernel manages semaphore reuse:
            # reduction_receiver.cpp waits for the expected value and resets
            # the global semaphore to 0 using noc_semaphore_set().
            # Avoid a host-side reset, which could race with device execution.
            out = ttnn.experimental.all_reduce_async(
                sharded,
                self._buffer,
                cluster_axis=self.tp_axis,
                mesh_device=self.mesh,
                multi_device_global_semaphore=self._semaphores[self._next_sem],
                num_links=self._num_links,
                memory_config=self._input_memcfg,
                dtype=ttnn.bfloat16,
                topology=ttnn.Topology.Ring,
            )
            self._next_sem = (self._next_sem + 1) % len(self._semaphores)
            # Preserve the existing MoE output contract: DRAM interleaved.
            dram_out = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(out)
            return dram_out
        finally:
            ttnn.deallocate(sharded)
