# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.tt.text.model_config import KV_PAGE_ROWS


class TtLayerKVCache:
    """One layer's keys and values ``[1, kv_heads, max_len, head_dim]`` in DRAM, by cache index, each key head
    in pair order (``tt/text/rope.py``), preallocated so the prefill, decode and action expert's flow traces always write the same buffers.
    ``TtLanguageModel`` keeps one per layer, in ``dtype``; the action expert attends over
    these keys and values too, and writes its own at the last rows.
    """

    def __init__(self, device, config: TextConfig, max_len: int, dtype: ttnn.DataType):
        assert max_len % KV_PAGE_ROWS == 0, f"a {max_len}-row cache does not split into {KV_PAGE_ROWS}-row pages"
        self.num_kv_heads = config.kv_heads
        self.head_dim = config.head_dim
        shape = (1, self.num_kv_heads, max_len, self.head_dim)

        def zeros():
            return ttnn.from_torch(
                torch.zeros(shape),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.keys = zeros()
        self.values = zeros()
        # The chunked SDPA only reads a paged cache. These views of the same buffers are its pages of
        # KV_PAGE_ROWS rows of one KV head, and the page table gives KV head h its own pages in order,
        # so the SDPA's batch is the KV heads.
        pages_per_head = max_len // KV_PAGE_ROWS
        paged_shape = (self.num_kv_heads * pages_per_head, 1, KV_PAGE_ROWS, self.head_dim)
        self._paged_keys = ttnn.reshape(self.keys, paged_shape)
        self._paged_values = ttnn.reshape(self.values, paged_shape)
        for view, cache in ((self._paged_keys, self.keys), (self._paged_values, self.values)):
            assert view.buffer_address() == cache.buffer_address(), "the paged view must alias the cache, not copy it"
        self._page_table = ttnn.from_torch(
            torch.arange(self.num_kv_heads * pages_per_head, dtype=torch.int32).reshape(self.num_kv_heads, -1),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )

    def as_cache_dtype(self, keys, values) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``keys`` and ``values`` in the cache's dtype: each input itself when it already is, else a converted
        copy (``deallocate_copies``)."""
        return tuple(
            rows if rows.dtype == cache.dtype else ttnn.typecast(rows, cache.dtype)
            for rows, cache in ((keys, self.keys), (values, self.values))
        )

    def fill(self, keys, values, start: int):
        """Writes ``[1, kv_heads, rows, head_dim]`` keys and values at cache index ``start``. ``fill_cache``
        requires the rows in the cache's dtype, so others are converted first. Does not consume ``keys`` or
        ``values``."""
        converted = self.as_cache_dtype(keys, values)
        for rows, cache in zip(converted, (self.keys, self.values)):
            ttnn.fill_cache(cache, rows, 0, update_idx=start)
        deallocate_copies(converted, (keys, values))

    @staticmethod
    def host_index(index: int) -> ttnn.Tensor:
        """A cache index as the cache update and decode attention ops read it, on host."""
        return ttnn.from_torch(torch.tensor([index], dtype=torch.int32), dtype=ttnn.int32)

    def chunked_attention(self, q, start: int, **sdpa_kwargs) -> ttnn.Tensor:
        """Causal attention of a prefill chunk's queries ``q`` ``[1, heads, rows, head_dim]`` at cache index
        ``start`` over every cache row up to the chunk's end; ``[1, heads, rows, head_dim]``. The
        query heads sharing a KV head are consecutive, so grouping them makes the batch the KV heads."""
        heads, rows = q.shape[1], q.shape[2]
        grouped = ttnn.reshape(q, (self.num_kv_heads, heads // self.num_kv_heads, rows, self.head_dim))
        out = ttnn.transformer.chunked_scaled_dot_product_attention(
            grouped, self._paged_keys, self._paged_values, self._page_table, start, **sdpa_kwargs
        )
        return ttnn.reshape(out, (1, heads, rows, self.head_dim))


def deallocate_copies(tensors, originals):
    """Deallocates each of ``tensors`` that is not its counterpart in ``originals``."""
    for tensor, original in zip(tensors, originals):
        if tensor is not original:
            ttnn.deallocate(tensor)
