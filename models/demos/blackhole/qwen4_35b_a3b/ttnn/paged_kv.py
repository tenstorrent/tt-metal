# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device side of paged KV for the QSA decode (P1 of LONG_CONTEXT_PLAN.md 4.3): the persistent block map and the per-layer id remap.

The indexer scores the lane-local logical blocks (the index cache stays a per-lane slab in P1), so ``topk_large_indices`` returns LOGICAL block ids.  The KV rows live in pages: the physical compressed block of logical block
``b`` of lane ``u`` is ``table[u][b >> 5] * 32 + (b & 31)`` and ``physical block * 4 + t`` is the physical KV row of its token t.  ``BlockMapTable.remap`` turns the ids into physical blocks with ONE ``ttnn.gather`` on a
persistent FLOAT32 ROW_MAJOR table (fp32 holds every id below 2^24 exactly; the page ids of a pair stay below 2^15 x 32) followed by a typecast to UINT32 (``ttnn.embedding`` takes bf16 weights only; gather on UINT32
needs TILE tensors for both operands, fp32 / bf16 values support ROW_MAJOR, the index may be UINT32 ROW_MAJOR as ``topk_large_indices`` returns it); the selection chain then adds the base-0 offsets (``kv_rows``).

One table per pair, shared by every QSA layer: all layers use the same page ids.  Row ``row0 + k`` (tile row of pool lane k) holds the block map of user ``k // rpu`` (its ``rpu`` rows share it); every other row is the
scratch page's blocks (their selections are masked / dead).  The table is a persistent device tensor (constant address, trace safe); the host rewrites it only when ``PairPool.take_dirty()`` (a page was allocated or released,
every 128 tokens per lane at most).
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn

TILE = 32


class BlockMapTable:
    def __init__(self, dev, pool, row0: int, rpu: int, width: int, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """``pool`` = the pair's ``PairPool``; ``width`` = the index row width the top-k ranges over (``QsaShape.block_rows``); must hold every logical block of the table."""
        if row0 + pool.lanes * rpu > TILE:
            raise ValueError(f"{pool.lanes} lanes x {rpu} rows from row {row0} do not fit one tile of {TILE} rows")
        if width < pool.max_pages * 32:
            raise ValueError(f"width {width} < {pool.max_pages * 32} logical blocks")
        self.dev, self.pool, self.row0, self.rpu, self.width, self.mc = dev, pool, row0, rpu, width, memory_config
        self.table = ttnn.from_torch(
            self.host_table(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=memory_config
        )
        pool.take_dirty()  # the table was just built from the current state
        self.uploads = 1

    def host_table(self) -> torch.Tensor:
        """float32 [1, 1, 32, width]: the rows described in the module docstring."""
        t = np.tile((np.arange(self.width) % 32).astype(np.float32), (TILE, 1))  # scratch page 0: blocks 0..31
        for k in range(self.pool.lanes * self.rpu):
            t[self.row0 + k] = self.pool.block_map(k // self.rpu, self.width)
        return torch.from_numpy(t).reshape(1, 1, TILE, self.width)

    def refresh(self, force: bool = False) -> bool:
        """Rewrite the device table if a page was allocated / released since the last call (host copy into the existing tensor, no allocation); True if it did."""
        if not (self.pool.take_dirty() or force):
            return False
        h = ttnn.from_torch(self.host_table(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h, self.table)
        self.uploads += 1
        return True

    def remap(self, ids):
        """ids UINT32 ROW_MAJOR [1, 1, 32, n] (logical blocks) -> UINT32 ROW_MAJOR [1, 1, 32, n] (physical blocks); ``ids`` is NOT freed."""
        g = ttnn.gather(self.table, 3, ids, memory_config=self.mc)
        out = ttnn.typecast(g, ttnn.uint32, memory_config=self.mc)
        ttnn.deallocate(g)
        return out
