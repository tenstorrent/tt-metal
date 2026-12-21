# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Materialize packed Engram tables and bind both model layers to the TTNN lookup."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import ttnn

from .engram_cache import engram_artifact
from .input import FlashInput

ROW = 272  # packed bfloat8_b table row
ROWS_PER_PAGE = 64
PAGE = ROW * ROWS_PER_PAGE  # 17408 B
PAGE_WORDS = PAGE // 4
BLOCK_ROWS = 1 << 19  # upload block a chip
TMAP_PAGE = 16  # token map entries a 64 B page


def chips(mesh) -> int:
    return int(mesh.shape[0]) * int(mesh.shape[1])


# ==================================================================================================== tables
class DeviceTable:
    """One engram layer's packed bfp8 table on the mesh: chip q holds rows [q nc, (q + 1) nc) as int32 pages of 64
    rows ([pages, 4352] int32 ROW_MAJOR DRAM interleaved, a page = 17408 B), uploaded once (``load``)."""

    def __init__(self, mesh, num_rows: int, layer: int):
        self.mesh, self.layer, self.num_rows = mesh, int(layer), int(num_rows)
        n = chips(mesh)
        self.nc = -(-self.num_rows // n)
        self.pages = -(-self.nc // ROWS_PER_PAGE)
        self.tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.pages, PAGE_WORDS]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.load_s = None

    @classmethod
    def from_cache(cls, mesh, cache: Path, layer: int, num_rows: int, checkpoint):
        """Load one prepared table, with no numerical conversion inside the device lock."""
        path = engram_artifact(checkpoint, cache, layer).verify()
        if path.stat().st_size != num_rows * ROW:
            raise ValueError(f"Incorrect packed table size for {path}")
        packed = np.memmap(path, mode="r", dtype=np.uint8, shape=(num_rows, ROW))
        table = cls(mesh, num_rows, layer)

        def fill(lo, hi, out):
            np.copyto(out, packed[lo:hi])

        table.load(fill)
        return table

    def rows_of(self, q: int) -> tuple[int, int]:
        lo = q * self.nc
        return lo, min(lo + self.nc, self.num_rows)

    def load(self, source) -> float:
        """Every chip's rows from ``source(lo, hi, out)`` (packed rows [hi - lo, 272] uint8 written into ``out``),
        uploaded a block of BLOCK_ROWS rows a chip at a time -> seconds."""
        t0 = time.time()
        n = chips(self.mesh)
        block_pages = BLOCK_ROWS // ROWS_PER_PAGE
        host = torch.zeros(n, min(self.pages, block_pages) * PAGE, dtype=torch.uint8)
        for b in range(-(-self.nc // BLOCK_ROWS)):
            pages = min(block_pages, self.pages - b * block_pages)
            shards = []
            for q in range(n):
                lo, hi = self.rows_of(q)
                a0 = lo + b * BLOCK_ROWS
                a1 = min(a0 + pages * ROWS_PER_PAGE, hi)
                buf = host[q, : pages * PAGE]
                if a1 > a0:
                    source(a0, a1, buf[: (a1 - a0) * ROW].view(a1 - a0, ROW).numpy())
                if a1 - a0 < pages * ROWS_PER_PAGE:
                    buf[max(0, a1 - a0) * ROW :].zero_()
                shards.append(ttnn.from_torch(buf.view(torch.int32).view(1, 1, pages, PAGE_WORDS), dtype=ttnn.int32))
            tmp = ttnn.to_device(ttnn.from_host_shards(shards, self.mesh.shape), self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.experimental.deepseek_prefill.upload_engram_table(tmp, self.tensor, b * block_pages)
            ttnn.deallocate(tmp)
            # Each host shard borrows storage that the next block will overwrite.
            ttnn.synchronize_device(self.mesh)
        # Upload is complete when the last block fence returns.
        self.load_s = time.time() - t0
        return self.load_s


class EngramLookup:
    """Gather both layers into persistent local [1, 1, 160, 6144] BFP8 tiles.

    Bind a single FlashInput and reuse its stable buffers across replay.
    Invoke the input stage first, then the lookup on the same command queue.
    """

    @classmethod
    def from_cache(cls, stage: FlashInput, hasher, cache: Path, checkpoint):
        tables = {}
        for i, layer in enumerate(hasher.layer_ids):
            tables[layer] = DeviceTable.from_cache(stage.mesh, cache, layer, int(hasher.primes[i].sum()), checkpoint)
        return cls(stage, hasher, tables)

    def __init__(self, stage: FlashInput, hasher, tables: dict):
        mesh = stage.mesh
        self.layers = tuple(hasher.layer_ids)
        if (
            len(self.layers) != 2
            or set(self.layers) != set(tables)
            or hasher.n_heads != 8
            or hasher.max_ngram_size != 4
        ):
            raise ValueError("Expected two layers, eight heads and 2/3/4-grams")
        counts = hasher.primes.reshape(2, 24)
        if not torch.equal(hasher.offsets, counts.cumsum(1) - counts):
            raise ValueError("Engram hash buckets must be contiguous")
        for layer, count in zip(self.layers, counts.sum(1).tolist()):
            if count != tables[layer].num_rows:
                raise ValueError(f"Engram table size does not match hash buckets for layer {layer}")
        self.tables = tables
        self.tokens, self.preceding = stage.tokens, stage.preceding
        self.primes = counts.flatten().tolist()
        self.multipliers = hasher.multipliers.flatten().tolist()
        self.pad_id = int(hasher.pad_id)
        self.vocab = hasher.token_map.numel()
        tm = hasher.token_map.to(torch.int32)
        pad = (-self.vocab) % TMAP_PAGE
        tm = torch.cat([tm, torch.zeros(pad, dtype=torch.int32)]).view(1, 1, -1, TMAP_PAGE)
        self.tmap = ttnn.from_torch(tm, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        self.out = {
            layer: ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 160, 6144]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            for layer in self.layers
        }

    def __call__(self):
        ttnn.experimental.deepseek_prefill.engram_lookup(
            self.tokens,
            self.preceding,
            self.tmap,
            *(self.tables[layer].tensor for layer in self.layers),
            *self.out.values(),
            self.vocab,
            self.pad_id,
            self.primes,
            self.multipliers,
        )
        return self.out
