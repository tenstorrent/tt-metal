# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.model_config import KV_PAGE_ROWS


class TtLayerKVCache:
    """One layer's keys and values ``[1, kv_heads, max_len, head_dim]`` in DRAM, by cache index,
    preallocated so the decode trace always writes the same buffers. ``TtLanguageModel`` keeps one
    per layer. bf16: the trajectory expert attends over these keys and values too.

    The chunked prefill SDPA only reads a paged cache. ``paged_keys`` and ``paged_values`` are the
    same buffers seen as pages of ``KV_PAGE_ROWS`` rows of one KV head, ``[kv_heads * max_len /
    KV_PAGE_ROWS, 1, KV_PAGE_ROWS, head_dim]``, and ``page_table`` gives KV head h its own pages
    in order, so the SDPA's batch is the KV heads.
    """

    def __init__(self, device, config, max_len: int):
        assert max_len % KV_PAGE_ROWS == 0, f"a {max_len}-row cache does not split into {KV_PAGE_ROWS}-row pages"
        kv_heads, head_dim = config.num_key_value_heads, config.head_dim
        shape = (1, kv_heads, max_len, head_dim)

        def zeros():
            return ttnn.from_torch(
                torch.zeros(shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.keys = zeros()
        self.values = zeros()
        pages_per_head = max_len // KV_PAGE_ROWS
        paged_shape = (kv_heads * pages_per_head, 1, KV_PAGE_ROWS, head_dim)
        self.paged_keys = ttnn.reshape(self.keys, paged_shape)
        self.paged_values = ttnn.reshape(self.values, paged_shape)
        self.page_table = ttnn.from_torch(
            torch.arange(kv_heads * pages_per_head, dtype=torch.int32).reshape(kv_heads, pages_per_head),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )

    @staticmethod
    def host_index(index: int) -> ttnn.Tensor:
        """A cache index as the cache update and decode attention ops read it, on host."""
        return ttnn.from_torch(torch.tensor([index], dtype=torch.int32), dtype=ttnn.int32)
