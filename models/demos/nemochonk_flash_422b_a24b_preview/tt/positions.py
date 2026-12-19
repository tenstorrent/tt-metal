# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Row positions of a chunk on the [SP, TP] = [8, 4] mesh, as load-time tables sliced at call time.

SP row r holds the chunk's row block (r - m) % SP, m = (start / blk) % SP (tt/layout.py), so its local row l sits at
offset ((r - m) % SP) blk + l from the chunk start. ``RowOffsets.valid(start, n)`` marks the rows of positions
< start + n (the server's actual_end): pad rows past it must not enter a recurrent state or a KV record.
"""

from __future__ import annotations

import torch

import ttnn


class RowOffsets:
    def __init__(self, mesh, chunk: int, sp_axis: int = 0):
        assert sp_axis == 0, "mesh [SP, TP]"
        self.mesh = mesh
        self.sp = tuple(mesh.shape)[sp_axis]
        self.chunk, self.blk = chunk, chunk // self.sp
        assert self.blk * self.sp == chunk
        self.off = []
        for m in range(self.sp):
            t = torch.empty(self.sp, 1, self.blk, 1)
            for r in range(self.sp):
                t[r, 0, :, 0] = ((r - m) % self.sp) * self.blk + torch.arange(self.blk)
            self.off.append(
                ttnn.from_torch(
                    t,
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, None)),
                )
            )

    def valid(self, start: int, n: int, dtype=ttnn.float32):
        """[1, 1, blk, 1] ``dtype``: 1 on the rows of positions < start + n, 0 on the pad rows past them; None when
        the whole chunk is valid (n >= chunk)."""
        if n >= self.chunk:
            return None
        assert start % self.blk == 0, f"chunk start {start} not a multiple of the SP row length {self.blk}"
        off = self.off[(start // self.blk) % self.sp]
        return ttnn.lt(off, float(n), dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
