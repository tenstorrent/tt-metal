# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's per-prompt inputs: the action tokens' rotary tables and their attention mask over the cache.

The expert writes its action tokens' keys and values at the last ``n_waypoints`` rows of each layer's cache, the same
rows for every prompt so its trace is prompt-independent; the chain of thought ends at a prompt-dependent row, so the
mask, not the program, hides the rows between the two. ``TtExpertInputs`` builds both on device from where the decode
left off; ``expert_cache_mask`` and ``expert_positions`` are their host definitions.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import expert_position_ids
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.tt.text.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope


def expert_cache_start(cache_len: int, n_waypoints: int) -> int:
    """The first cache row of the action tokens' keys and values; the prompt and its chain of thought must end at or
    before it."""
    return cache_len - n_waypoints


def expert_cache_mask(prefix_len: int, cache_len: int, n_waypoints: int) -> torch.Tensor:
    """``[n_waypoints, cache_len]`` additive mask, bf16's lowest value where masked: the action tokens see the first
    ``prefix_len`` cache rows, the prompt and its chain of thought, and their own rows, nothing between."""
    start = expert_cache_start(cache_len, n_waypoints)
    if prefix_len > start:
        raise ValueError(f"a {prefix_len}-row prefix reaches the expert's cache rows at {start}")
    mask = torch.full((n_waypoints, cache_len), torch.finfo(torch.bfloat16).min)
    mask[:, :prefix_len] = 0
    mask[:, start:] = 0
    return mask


def expert_positions(prefix_len: int, rope_delta: int, n_waypoints: int) -> torch.Tensor:
    """The action tokens' M-RoPE positions ``[3, n_waypoints]``, equal on the three axes: they continue the text right
    after the ``prefix_len``-row prefix."""
    positions = expert_position_ids(torch.tensor([prefix_len]), torch.tensor([[rope_delta]]), n_waypoints)
    return positions.expand(3, n_waypoints)


class TtExpertInputs:
    """``expert_positions``' rotary ``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]`` and ``expert_cache_mask``
    ``[1, 1, n_waypoints, cache_len]`` bf16, built on device from ``TtDecodePositions`` once the anchor is decoded,
    so the flow's trace reads where the chain of thought ended without the host."""

    def __init__(self, device, config: TextConfig, cache_len: int, n_waypoints: int):
        # Expert positions stay below cache_len: the prefix ends by the action rows and the rope delta is at most 0.
        self.rope = TtDecodeRope(device, config, cache_len)
        start = expert_cache_start(cache_len, n_waypoints)
        blocked = torch.zeros(n_waypoints, cache_len)
        blocked[:, :start] = torch.finfo(torch.bfloat16).min

        def upload(t):
            return ttnn.from_torch(
                t[None, None],
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # fp32, which holds every cache index exactly.
        self.columns = upload(torch.arange(cache_len, dtype=torch.float32).expand(n_waypoints, -1))
        self.blocked = upload(blocked)

    def __call__(self, positions: TtDecodePositions) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Device-only, so a trace can take it."""
        cos, sin = self.rope.rows(positions.expert_positions)
        prefix_len = ttnn.typecast(
            ttnn.to_layout(ttnn.reshape(positions.cache_index, (1, 1, 1, 1)), ttnn.TILE_LAYOUT), ttnn.float32
        )
        past_prefix = ttnn.ge(self.columns, prefix_len)
        ttnn.deallocate(prefix_len)
        blocked = ttnn.multiply(past_prefix, self.blocked)
        ttnn.deallocate(past_prefix)
        mask = ttnn.typecast(blocked, ttnn.bfloat16)
        ttnn.deallocate(blocked)
        return cos, sin, mask
