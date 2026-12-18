"""Model-lifetime L1 tensors shared by every block program of one batch size (allocate once per mesh, before any
program and before trace capture).

L1 buffers are allocated in lockstep: a buffer's address range is reserved on every core of the grid, whatever its
shard grid. So a landing written by one multicast over the whole grid is a tensor sharded over the whole grid (one
shard per core): every core owns that address range, and the cores that consume it put a tensor-backed CB on it.
CB-backed landings (one CB over a bounding box) would need a free CB id on every core of the box, which stage roles
that use all 32 ids (GDP, MQA) do not have.
"""
from __future__ import annotations

import ttnn

from .hub import rows_for
from .program import tile_bytes


def grid_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


class Landings:
    """Named [R,32]-tile landings, RT row tiles x `tiles` tiles each, one shard per grid core."""

    def __init__(self, mesh, B):
        self.mesh, self.B = mesh, B
        self.R, self.RT = rows_for(B)
        self.cores = grid_cores(mesh)
        self.t = {}

    def get(self, name, tiles, dtype=ttnn.bfloat16):
        """Landing `name` of RT x `tiles` [R,32] tiles (created on first use; same tensor afterwards)."""
        if name in self.t:
            t, n, dt = self.t[name]
            assert (n, dt) == (tiles, dtype), f"landing {name} redefined"
            return t
        from .program import crs

        nbytes = self.RT * tiles * tile_bytes(dtype, self.R)
        width = 32 if dtype == ttnn.float32 else 64  # one shard row of 128 B
        rows = nbytes // 128
        shard = ttnn.ShardSpec(crs(self.cores), [rows, width], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(self.cores), width]), dtype,
                                           ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc)
        self.t[name] = (t, tiles, dtype)
        return t

    def addr(self, name):
        return self.t[name][0].buffer_address()
