# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope


class TtDecodePositions:
    """Where the next decode step puts its token, on device: ``cache_index`` (int32 ``[1]``), its cache row;
    ``rope_position`` (``TtDecodeRope.host_position``), that row plus the prompt's rope delta; and
    ``expert_positions`` (uint32 ``[1, n_waypoints]``), the action tokens' positions if the chain of thought
    ended before that row.

    The host writes them once per prompt and every decode step adds one to each inside its trace, so after
    the step that decodes the anchor, ``cache_index`` is the prefix length the expert attends over and
    ``expert_positions`` are its action tokens' positions.
    """

    def __init__(self, device, n_waypoints: int):
        self.n_waypoints = n_waypoints
        self.cache_index, self.rope_position, self.expert_positions = (
            ttnn.to_device(t, device) for t in self._host(0, 0)
        )

    def _host(self, cache_index: int, rope_delta: int) -> list[ttnn.Tensor]:
        position = cache_index + rope_delta
        expert = torch.arange(position, position + self.n_waypoints, dtype=torch.int32)[None]
        return [
            TtLayerKVCache.host_index(cache_index),
            TtDecodeRope.host_position(position),
            ttnn.from_torch(expert, dtype=ttnn.uint32),
        ]

    def tensors(self) -> list[ttnn.Tensor]:
        return [self.cache_index, self.rope_position, self.expert_positions]

    def write(self, cache_index: int, rope_delta: int):
        for host, device_tensor in zip(self._host(cache_index, rope_delta), self.tensors(), strict=True):
            ttnn.copy_host_to_device_tensor(host, device_tensor)

    def advance(self):
        """Device-only, so a trace can take it."""
        for t in self.tensors():
            ttnn.plus_one(t)
