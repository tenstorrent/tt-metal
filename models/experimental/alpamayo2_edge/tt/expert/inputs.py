# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's per-prompt inputs: the action tokens' rotary tables and their attention mask over the cache.

The expert writes its action tokens' keys and values at the last ``n_waypoints`` rows of each layer's cache, the same
rows for every prompt so its trace is prompt-independent; the chain of thought ends at a prompt-dependent row, so the
mask, not the program, hides the rows between the two. ``TtExpertInputs`` builds both on device from where the decode
left off.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope


def expert_cache_start(cache_len: int, n_waypoints: int) -> int:
    """The first cache row of the action tokens' keys and values; the prompt and its chain of thought must end at or
    before it."""
    return cache_len - n_waypoints


# Exact in bf4, and far enough below any score that its softmax weight is zero.
MASKED_SCORE = -8192.0


class TtExpertInputs:
    """The action tokens' rotary ``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]`` at
    ``TtDecodePositions.expert_positions``, and their additive mask ``[1, 1, query_group * n_waypoints, cache_len]``
    bf4, one row per query row of a KV head's decode user (``TtExpertAttention``): zero on the cache rows before
    ``TtDecodePositions.cache_index``, the prompt and its chain of thought, and on their own rows, ``MASKED_SCORE``
    between. Built on device once the anchor is decoded, so the flow's trace reads where the chain of thought ended
    without the host.
    """

    def __init__(self, device, rope: TtDecodeRope, cache_len: int, n_waypoints: int, query_group: int):
        # The prefix ends by the action rows and the rope delta is at most 0, so a table of cache_len positions
        # holds every action token's position.
        assert rope.max_position >= cache_len, f"a {rope.max_position}-position table does not cover the cache"
        self.rope = rope
        start = expert_cache_start(cache_len, n_waypoints)
        rows = query_group * n_waypoints
        # Finite, unlike -inf: the mask multiplies it by zero on the rows it shows.
        gap_value = torch.zeros(rows, cache_len)
        gap_value[:, :start] = MASKED_SCORE

        def upload(t):
            return ttnn.from_torch(
                t[None, None],
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # fp32, which holds every cache index exactly. Every query row sees the same columns, so one row is
        # compared and broadcast over the rows.
        self.columns = upload(torch.arange(cache_len, dtype=torch.float32)[None])
        self.gap_value = upload(gap_value)

    def __call__(self, positions: TtDecodePositions) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Device-only, so a trace can take it."""
        cos, sin = self.rope.rows(positions.expert_positions)
        prefix_len = ttnn.typecast(
            ttnn.to_layout(ttnn.reshape(positions.cache_index, (1, 1, 1, 1)), ttnn.TILE_LAYOUT), ttnn.float32
        )
        past_prefix = ttnn.ge(self.columns, prefix_len)
        ttnn.deallocate(prefix_len)
        # In L1: each of the flow's attention calls reads the whole mask once per KV head.
        mask = ttnn.multiply(self.gap_value, past_prefix, dtype=ttnn.bfloat4_b, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(past_prefix)
        return cos, sin, mask
