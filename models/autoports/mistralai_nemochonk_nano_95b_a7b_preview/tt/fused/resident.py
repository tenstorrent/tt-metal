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

import os

LANDING_MODE = os.environ.get("NCF_LANDINGS", "cb")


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

    # ---- per-program landings (L1 contract): NCF_LANDINGS=cb (default) puts a landing in the program's own static
    # CBs (FusedProgram.landing: CB base + prefix, no resident); =resident keeps the grid-wide tensor above
    def cb(self, prog, name, tiles, consumers, dtype=ttnn.bfloat16, cb_name=None):
        """Landing `name` read as a CB by `consumers` -> (cb_id, address, tensor or None for io)."""
        cb_name = cb_name or name
        if LANDING_MODE == "cb":
            cid, addr = prog.landing(cb_name, dtype, self.RT * tiles, tile=(self.R, 32), consumers=consumers)
            return cid, addr, None
        t = self.get(name, tiles, dtype)
        cid = prog.cb(cb_name, consumers, dtype, self.RT * tiles, tile=(self.R, 32), tensor=t)
        return cid, t.buffer_address(), t

    def raw(self, prog, name, tiles, dtype=ttnn.bfloat16):
        """Landing `name` addressed directly (not a CB) -> (address, tensor or None for io)."""
        if LANDING_MODE == "cb":
            return prog.landing(name, dtype, self.RT * tiles, tile=(self.R, 32))[1], None
        t = self.get(name, tiles, dtype)
        return t.buffer_address(), t


class Rings:
    """Two resident weight rings on the streamer cores (cross-program prefetch: a program streams from one and fills
    the next program's first blocks into the other). `nbytes` per core: the largest ring of the programs using them."""

    def __init__(self, mesh, cores, nbytes):
        import torch

        from .program import crs

        self.cores = list(cores)
        self.nbytes = (nbytes + 31) // 32 * 32
        shard = ttnn.ShardSpec(crs(self.cores), [1, self.nbytes // 2], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.t = [ttnn.from_torch(torch.zeros(len(self.cores), self.nbytes // 2), dtype=ttnn.bfloat16,
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)) for _ in range(2)]

    def __getitem__(self, i):
        return self.t[i % 2]
