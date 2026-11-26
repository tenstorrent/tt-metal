# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's per-prompt inputs, built on the host once the chain of thought is in the cache.

The expert writes its action tokens' keys and values at the last ``n_waypoints`` rows of each layer's
cache, the same rows for every prompt so the expert's trace is prompt-independent; the chain of thought
ends at a prompt-dependent row, so the mask, not the program, hides the rows between the two.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.expert import expert_positions


def expert_cache_start(cache_len: int, n_waypoints: int) -> int:
    """The first cache row of the action tokens' keys and values."""
    return cache_len - n_waypoints


def host_expert_mask(prefix_len: int, cache_len: int, n_waypoints: int) -> ttnn.Tensor:
    """``[1, 1, n_waypoints, cache_len]`` bf16 additive mask, on host: the action tokens see the chain of
    thought's ``prefix_len`` cache rows and their own rows, nothing between."""
    start = expert_cache_start(cache_len, n_waypoints)
    assert prefix_len <= start, f"a {prefix_len}-row chain of thought reaches the expert's rows at {start}"
    mask = torch.full((n_waypoints, cache_len), torch.finfo(torch.bfloat16).min)
    mask[:, :prefix_len] = 0
    mask[:, start:] = 0
    return ttnn.from_torch(mask[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def host_expert_rotary(config, prefix_len: int, rope_delta: int, n_waypoints: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]`` of the action tokens, on host: they take the
    positions the next tokens after the chain of thought would."""
    cos, sin = mrope_cos_sin(config, expert_positions(prefix_len, rope_delta, n_waypoints))

    def tiles(t):
        return ttnn.from_torch(t[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    return tiles(cos), tiles(sin)
