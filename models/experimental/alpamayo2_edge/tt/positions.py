# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_ROWS
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.trace import add_in_place, copy_to_device

# An anchor position past every rotary table, so no step reaches it.
NO_ANCHOR = 2**31 - 1


class TtDecodePositions:
    """Where the chain of thought stands, on device, for the decode and for the expert after it.

    ``cache_index`` (int32 ``[1]``) is the next decoded token's cache row, and ``rope_position``
    (``TtDecodeRope.host_position``) that row plus the prompt's rope delta. ``expert_positions`` (uint32
    ``[1, n_waypoints]``) are the rotary positions the action tokens would take if the chain of thought
    ended right before that row. ``anchor_position`` marks the step that draws the anchor in place of a
    sampled token, which caps the chain of thought: it holds that step's rotary position, in
    ``rope_position``'s layout, so ``at_anchor`` compares the two directly.

    The host writes them once per prompt. Inside their traces, a drafted prefill adds the count of draft tokens it
    keeps (``advance_by``) and every decode step adds one to the first three, so after the step that decodes the
    anchor, ``cache_index`` is the prefix length the expert
    attends over and ``expert_positions`` are its action tokens' positions. Until the first ``write``, no
    step draws the anchor.
    """

    def __init__(self, device, n_waypoints: int):
        self.n_waypoints = n_waypoints
        self.cache_index, self.rope_position, self.expert_positions, self.anchor_position = (
            ttnn.to_device(t, device) for t in self._host(0, 0, None)
        )

    def _host(self, cache_index: int, rope_delta: int, anchor_row: int | None) -> list[ttnn.Tensor]:
        position = cache_index + rope_delta
        expert = torch.arange(position, position + self.n_waypoints, dtype=torch.int32)[None]
        return [
            TtLayerKVCache.host_index(cache_index),
            TtDecodeRope.host_position(position),
            ttnn.from_torch(expert, dtype=ttnn.uint32),
            TtDecodeRope.host_position(NO_ANCHOR if anchor_row is None else anchor_row + rope_delta),
        ]

    def write(self, cache_index: int, rope_delta: int, anchor_row: int | None = None):
        """Makes the next decode step decode cache row ``cache_index`` of a prompt with ``rope_delta``, and the
        step that decodes cache row ``anchor_row`` draw the anchor; without it, no step does."""
        copy_to_device(
            self._host(cache_index, rope_delta, anchor_row),
            [self.cache_index, self.rope_position, self.expert_positions, self.anchor_position],
        )

    def at_anchor(self) -> ttnn.Tensor:
        """Device-only: uint32 ``[1, 1, 1, DECODE_ROWS]`` tiles, one where the current step draws the anchor,
        else zero."""

        def tiles(position):
            return ttnn.to_layout(ttnn.reshape(position, (1, 1, 1, DECODE_ROWS)), ttnn.TILE_LAYOUT)

        position, anchor = tiles(self.rope_position), tiles(self.anchor_position)
        mask = ttnn.eq(position, anchor)
        ttnn.deallocate(position)
        ttnn.deallocate(anchor)
        return mask

    def advance(self):
        """Device-only, so a trace can take it."""
        for t in (self.cache_index, self.rope_position, self.expert_positions):
            ttnn.plus_one(t)

    def advance_by(self, steps: ttnn.Tensor):
        """``advance`` ``steps`` times, ``steps`` a uint32 ``[1, 1, 1, 1]`` tile on device. Device-only."""
        # The cache index is int32, as the cache updates read it.
        index_steps = ttnn.typecast(steps, ttnn.int32)
        add_in_place(self.cache_index, index_steps)
        ttnn.deallocate(index_steps)
        for t in (self.rope_position, self.expert_positions):
            add_in_place(t, steps)
