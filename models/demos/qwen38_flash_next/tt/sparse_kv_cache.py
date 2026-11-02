# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KV cache and token-gather attention of the Flash-Next QSA layers, on ttnn.transformer.sparse_sdpa.

sparse_sdpa (DeepSeek DSA) gathers one ROW_MAJOR cache row per selected token and takes V as the leading v_dim columns
of the same row. With separate K and V heads, each row stores [V | K] (2 x head_dim): with q laid out as [0 | q] the
score q . row is q . K, and the leading head_dim columns are V. One KV head per device; the query heads that share it
are padded to a multiple of 32 (zeros). Both costs (twice the QK width, padded heads) are specific to this op and go
away with a GQA kernel; the cache class is the only place that knows the row layout.

Rows are written with ttnn.experimental.slice_write at host positions (prefill: the prompt's rows, decode: one row).
"""
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.qsa_indexer import INDEX_CHUNK

HEAD_ALIGN = ttnn.TILE_SIZE  # sparse_sdpa: query heads in multiples of the tile height


class SparseKVCache:
    def __init__(self, mesh, max_seq_len, head_dim):
        """Zeroed cache of max_seq_len rows [V | K], replicated (one KV head per device)."""
        self.mesh = mesh
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.rows = ttnn.from_torch(
            torch.zeros(1, 1, max_seq_len, 2 * head_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def write(self, k, v, start):
        """k, v [1, 1, N, head_dim] (one KV head, positions start .. start + N - 1) -> cache rows."""
        n = k.shape[-2]
        assert k.shape[1] == 1 and v.shape[1] == 1, f"one KV head per device, got k {tuple(k.shape)}"
        assert 0 <= start and start + n <= self.max_seq_len, f"rows {start}..{start + n} outside {self.max_seq_len}"
        row = ttnn.concat([v, k], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rm = ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(row)
        width = 2 * self.head_dim
        ttnn.experimental.slice_write(rm, self.rows, [0, 0, start, 0], [1, 1, start + n, width], [1, 1, 1, 1])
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
            pad = self._zeros((1, H - NH, S, 2 * hd))
            padded = ttnn.concat([q_row, pad], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(pad)
            ttnn.deallocate(q_row)
            q_row = padded
        q_rm = ttnn.to_layout(q_row, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(q_row)
        out = ttnn.transformer.sparse_sdpa(
            q_rm,
            self.rows,
            indices,
            v_dim=hd,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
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
        rows = ttnn.to_layout(ttnn.slice(self.rows, (0, 0, 0, 0), (1, 1, n, 2 * hd)), ttnn.TILE_LAYOUT)
        v = ttnn.slice(rows, (0, 0, 0, 0), (1, 1, n, hd))
        k = ttnn.slice(rows, (0, 0, 0, hd), (1, 1, n, 2 * hd))
        ttnn.deallocate(rows)
        return k, v
