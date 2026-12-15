# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's per-prompt inputs as host tensors, for the flow to copy to the device once the chain of thought
is in the cache: the action tokens' rotary tables and their attention mask over the cache.

The expert writes its action tokens' keys and values at the last ``n_waypoints`` rows of each layer's cache, the same
rows for every prompt so its trace is prompt-independent; the chain of thought ends at a prompt-dependent row, so the
mask, not the program, hides the rows between the two.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import expert_position_ids
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.common.rope import mrope_cos_sin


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


def _tiles(t) -> ttnn.Tensor:
    return ttnn.from_torch(t[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def host_expert_mask(prefix_len: int, cache_len: int, n_waypoints: int) -> ttnn.Tensor:
    """``[1, 1, n_waypoints, cache_len]`` bf16 ``expert_cache_mask``, on host."""
    return _tiles(expert_cache_mask(prefix_len, cache_len, n_waypoints))


def host_expert_rotary(
    config: TextConfig, prefix_len: int, rope_delta: int, n_waypoints: int
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]`` of the action tokens at ``expert_positions``, on host."""
    cos, sin = mrope_cos_sin(config, expert_positions(prefix_len, rope_delta, n_waypoints))
    return _tiles(cos), _tiles(sin)
