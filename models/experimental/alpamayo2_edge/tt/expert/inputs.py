# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's per-prompt inputs as host tensors, for the flow to copy to the device once the chain
of thought is in the cache (``host/expert_inputs.py``)."""

import ttnn
from models.experimental.alpamayo2_edge.host.expert_inputs import expert_mask, expert_positions
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin


def _tiles(t) -> ttnn.Tensor:
    return ttnn.from_torch(t[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def host_expert_mask(prefix_len: int, cache_len: int, n_waypoints: int) -> ttnn.Tensor:
    """``[1, 1, n_waypoints, cache_len]`` bf16 ``expert_mask``, on host."""
    return _tiles(expert_mask(prefix_len, cache_len, n_waypoints))


def host_expert_rotary(config, prefix_len: int, rope_delta: int, n_waypoints: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]`` of the action tokens, on host: they take the
    positions the next tokens after the chain of thought would."""
    cos, sin = mrope_cos_sin(config, expert_positions(prefix_len, rope_delta, n_waypoints))
    return _tiles(cos), _tiles(sin)
