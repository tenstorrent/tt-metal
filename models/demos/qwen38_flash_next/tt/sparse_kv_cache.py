# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KV cache and token-gather attention of the Flash-Next QSA layers, on ttnn.transformer.sparse_sdpa.

sparse_sdpa (DeepSeek DSA) gathers one ROW_MAJOR cache row per selected token and takes V as the leading v_dim columns
of the same row. With separate K and V heads, each row stores [V | K] (2 x head_dim): with q laid out as [0 | q] the
score q . row is q . K, and the leading head_dim columns are V. One KV head per device; the query heads that share it
are padded to a multiple of 32 (zeros). Both costs (twice the QK width, padded heads) are specific to this op and go
away with a GQA kernel; the cache class is the only place that knows the row layout.

Rows are written with ttnn.experimental.slice_write at host positions (one sequence on every device: prefill the
prompt's rows, decode one row), or with update_padded_kv_cache(direct_offset=True) at a position each device reads
from its own copy of a mesh-sharded tensor (one user per chip, tt/slots.py: every chip at its own position, SKIP
leaves a chip's cache unchanged).

dtype: bf16, or fp8_e4m3 (half the memory; sparse_sdpa's FP8_E4M3 format, converted to bfp8 tiles in the kernel).
The cache is allocated on device (no host upload: at 1M positions a cache is ~1 GiB per chip).
"""

import ttnn
from models.demos.qwen38_flash_next.tt.qsa_indexer import INDEX_CHUNK

HEAD_ALIGN = ttnn.TILE_SIZE  # sparse_sdpa: query heads in multiples of the tile height
KV_FORMATS = {ttnn.bfloat16: "BF16", ttnn.fp8_e4m3: "FP8_E4M3"}


class SparseKVCache:
    def __init__(self, mesh, max_seq_len, head_dim, dtype=ttnn.bfloat16, headroom=0):
        """Zeroed cache of max_seq_len rows [V | K] on every device (one KV head), plus headroom rows past them that no
        query reads: a fixed-width write of rows p .. p + N - 1 (a verify pass, whose inputs past a user's last real
        one write stale rows) stays inside the buffer when p is near max_seq_len (write_at)."""
        assert dtype in KV_FORMATS, f"KV cache dtype {dtype}: one of {list(KV_FORMATS)}"
        self.mesh = mesh
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.capacity = max_seq_len + headroom  # rows in the buffer
        self.dtype = dtype
        rows = ttnn.zeros(
            (1, 1, self.capacity, 2 * head_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.rows = rows if dtype == ttnn.bfloat16 else self._typecast(rows)
        self._slot = None  # zero slot index of update_padded_kv_cache (one slot, one layer per cache)

    def _typecast(self, rows):
        out = ttnn.typecast(rows, self.dtype)
        ttnn.deallocate(rows)
        return out

    def _rows(self, k, v):
        """k, v [1, 1, N, head_dim] TILE -> ROW_MAJOR rows [V | K] in the cache dtype."""
        assert k.shape[1] == 1 and v.shape[1] == 1, f"one KV head per cache, got k {tuple(k.shape)}"
        row = ttnn.concat([v, k], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rm = ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(row)
        return rm if self.dtype == ttnn.bfloat16 else self._typecast(rm)

    def write(self, k, v, start):
        """k, v [1, 1, N, head_dim] (positions start .. start + N - 1 on every device) -> cache rows."""
        n = k.shape[-2]
        assert 0 <= start and start + n <= self.max_seq_len, f"rows {start}..{start + n} outside {self.max_seq_len}"
        rm = self._rows(k, v)
        width = 2 * self.head_dim
        ttnn.experimental.slice_write(rm, self.rows, [0, 0, start, 0], [1, 1, start + n, width], [1, 1, 1, 1])
        ttnn.deallocate(rm)

    def write_prefill_at(self, k, v, positions):
        """Write prefill rows using device-provided cache positions.

        positions is a device uint32 tensor with shape [1, 1, 1, 1]
        per chip. The caller must ensure the chunk fits in the cache.

        Experimental path: multi-token update and trace replay
        semantics must be validated before production use.
        """
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError("K and V shapes must match")
        if k.shape[-2] <= 0:
            raise ValueError("prefill chunk must contain tokens")
        if positions is None:
            raise ValueError("runtime positions tensor is required")

        self.write_at(k, v, positions)

    def prepare_trace_write(self):
        # Allocate the persistent KV slot outside trace capture.
        if self._slot is None:
            self._slot = ttnn.zeros(
                (1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

    def write_at(self, k, v, positions):
        """k, v [1, 1, N, head_dim] -> cache rows from each chip's own position: positions is uint32 [1, 1, 1, 1] per
        chip (tt/slots.py per_chip_positions; SKIP leaves that chip's cache unchanged). The caller keeps the rows
        inside the buffer (positions + N <= capacity; the device does not check) and the rows a query reads below
        max_seq_len."""
        self.prepare_trace_write()
        rm = self._rows(k, v)

        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.rows, rm, self._slot, positions, 0, 1, 0, direct_offset=True
        )
        ttnn.deallocate(rm)

    def attend(self, q, indices, scale):
        """Attention of q [1, NH, S, head_dim] TILE (NH heads sharing this KV head) over the cache rows in indices
        (uint32 ROW_MAJOR [1, 1, S, width], QSA index rows) -> [1, NH, S, head_dim] TILE."""
        NH, S, hd = q.shape[1], q.shape[2], self.head_dim
        H = -(-NH // HEAD_ALIGN) * HEAD_ALIGN
        zeros = ttnn.zeros_like(q)
        q_row = ttnn.concat([zeros, q], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [0 | q]
        ttnn.deallocate(zeros)
        if H != NH:  # zero query heads up to H
            # Kept per shape (_pad: a traced step may not upload them); in serving, the shapes a prefill makes after
            # start-up are freed after it (pin_pads / free_unpinned_pads, TEN-162).
            pad = self._pad((1, H - NH, S, 2 * hd))
            padded = ttnn.concat([q_row, pad], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(q_row)
            q_row = padded
        q_rm = ttnn.to_layout(q_row, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(q_row)
        out = ttnn.transformer.sparse_sdpa(
            q_rm,
            self.rows,
            indices,
            v_dim=hd,
            kv_format=getattr(ttnn.transformer.SparseKVFormat, KV_FORMATS[self.dtype]),
            scale=scale,
            k_chunk_size=INDEX_CHUNK,
        )  # [1, H, S, head_dim] ROW_MAJOR
        ttnn.deallocate(q_rm)
        tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        if H == NH:
            return tiled
        heads = ttnn.slice(tiled, (0, 0, 0, 0), (1, NH, S, hd), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tiled)
        return heads

    def _pad(self, shape):
        """Zero query heads of this shape, uploaded once and kept: a host write is not allowed while a decode trace
        is captured, and the first (untraced) step of every shape creates it."""
        pads = self.__dict__.setdefault("_pads", {})
        if shape not in pads:
            pads[shape] = self._zeros(shape)
        return pads[shape]

    def pin_pads(self):
        """The zero heads made so far stay for good (serving start-up, every trace captured: a trace may read them);
        free_unpinned_pads frees those made after. Until called, every shape is kept (tests, the bench: a trace
        captured on first use may read any of them)."""
        self._pads_pinned = set(self.__dict__.get("_pads", {}))

    def free_unpinned_pads(self):
        """Free the zero heads made since pin_pads (a served prefill's query shapes: a 64K row split's took 880 MiB
        per chip in all, and kept they starved the next prefill, TEN-162) -> how many were freed (0 before pin_pads).
        No trace reads them: serving captures none after start-up."""
        pinned = getattr(self, "_pads_pinned", None)
        if pinned is None:
            return 0
        pads = self.__dict__.get("_pads", {})
        stale = [shape for shape in pads if shape not in pinned]
        for shape in stale:
            ttnn.deallocate(pads.pop(shape))
        return len(stale)

    def _zeros(self, shape):
        return ttnn.zeros(
            shape,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def keys_values(self, n):
        """K, V of the first n positions as TILE [1, 1, n, head_dim] (simulator path, short sequences)."""
        hd = self.head_dim
        rows = ttnn.slice(self.rows, (0, 0, 0, 0), (1, 1, n, 2 * hd))
        if self.dtype != ttnn.bfloat16:  # fp8 has no TILE layout
            rows = ttnn.typecast(rows, ttnn.bfloat16)
        rows = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
        v = ttnn.slice(rows, (0, 0, 0, 0), (1, 1, n, hd))
        k = ttnn.slice(rows, (0, 0, 0, hd), (1, 1, n, 2 * hd))
        ttnn.deallocate(rows)
        return k, v
