# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


class TtLayerKVCache:
    """One layer's keys and values ``[1, kv_heads, max_len, head_dim]`` in DRAM, by cache index,
    preallocated so the decode trace always writes the same buffers. ``TtLanguageModel`` keeps one
    per layer. bf16: the trajectory expert attends over these keys and values too.
    """

    def __init__(self, device, config, max_len: int):
        shape = (1, config.num_key_value_heads, max_len, config.head_dim)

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

    @staticmethod
    def host_index(index: int) -> ttnn.Tensor:
        """A cache index as the cache update and decode attention ops read it, on host."""
        return ttnn.from_torch(torch.tensor([index], dtype=torch.int32), dtype=ttnn.int32)
