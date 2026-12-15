# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.trace import copy_to_device


class TtDecodePositions:
    """Where the chain of thought stands, on device, for the decode and for the expert after it.

    ``cache_index`` (int32 ``[1]``) is the next decoded token's cache row, and ``rope_position``
    (``TtDecodeRope.host_position``) that row plus the prompt's rope delta. ``expert_positions`` (uint32
    ``[1, n_waypoints]``) are the rotary positions the action tokens would take if the chain of thought
    ended right before that row. ``anchor_position`` (``TtDecodeRope.host_position``) is the rotary position
    of the step that draws the anchor in place of a sampled token, which caps the chain of thought.

    The host writes them once per prompt and every decode step adds one to the first three inside its
    trace, so after the step that decodes the anchor, ``cache_index`` is the prefix length the expert
    attends over and ``expert_positions`` are its action tokens' positions.
    """

    def __init__(self, device, n_waypoints: int):
        self.n_waypoints = n_waypoints
        self.cache_index, self.rope_position, self.expert_positions, self.anchor_position = (
            ttnn.to_device(t, device) for t in self._host(0, 0, 0)
        )

    def _host(self, cache_index: int, rope_delta: int, anchor_index: int) -> list[ttnn.Tensor]:
        position = cache_index + rope_delta
        expert = torch.arange(position, position + self.n_waypoints, dtype=torch.int32)[None]
        return [
            TtLayerKVCache.host_index(cache_index),
            TtDecodeRope.host_position(position),
            ttnn.from_torch(expert, dtype=ttnn.uint32),
            TtDecodeRope.host_position(anchor_index + rope_delta),
        ]

    def write(self, cache_index: int, rope_delta: int, anchor_index: int | None = None):
        """Makes the next decode step decode at ``cache_index`` of a prompt with ``rope_delta``, and the step
        at ``anchor_index`` draw the anchor; without it, no step does."""
        if anchor_index is None:
            # A row the positions have passed, which they never reach again.
            anchor_index = cache_index - 1
        copy_to_device(
            self._host(cache_index, rope_delta, anchor_index),
            [self.cache_index, self.rope_position, self.expert_positions, self.anchor_position],
        )

    def advance(self):
        """Device-only, so a trace can take it."""
        for t in (self.cache_index, self.rope_position, self.expert_positions):
            ttnn.plus_one(t)
