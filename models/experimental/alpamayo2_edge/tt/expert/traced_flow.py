# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import flow_times
from models.experimental.alpamayo2_edge.common.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.tt.expert.inputs import TtExpertInputs
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE, EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.trace import TtTrace


class TtTracedFlow:
    """The expert's whole flow, ``action_config.steps`` Euler steps from noise to actions, replayed from one
    trace (``TtTrace``) over the language model's caches.

    The flow attends over the chain of thought that ends where ``positions`` stand, which the decode leaves
    there on device, so the only input the host writes is the starting noise (``set_noise``).
    """

    def __init__(
        self,
        device,
        expert: TtActionExpert,
        expert_config: TextConfig,
        action_config: ActionConfig,
        caches: list[TtLayerKVCache],
        positions: TtDecodePositions,
    ):
        self.expert = expert
        self.caches = caches
        self.positions = positions
        n = action_config.n_waypoints
        self.expert_inputs = TtExpertInputs(device, expert_config, caches[0].keys.shape[2], n)
        times = flow_times(action_config.steps)
        # fp32 step sizes, as upstream's: not exactly 1 / steps.
        self.step_sizes = [float(dt) for dt in times[1:] - times[:-1]]
        self.noise = ttnn.to_device(
            self._host_noise(torch.zeros(n, action_config.action_dim)), device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.trace = TtTrace(device, self._flow, lambda actions: ttnn.to_torch(actions)[0, 0].float())

    @staticmethod
    def _host_noise(noise: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(noise[None, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT)

    def set_noise(self, noise: torch.Tensor):
        """The next flow's start ``[n_waypoints, action_dim]``."""
        ttnn.copy_host_to_device_tensor(self._host_noise(noise), self.noise)

    def _flow(self):
        cos, sin, mask = self.expert_inputs(self.positions)
        x = ttnn.to_memory_config(self.noise, EXPERT_MEMORY_CONFIG)
        for step, dt in enumerate(self.step_sizes):
            v = self.expert.velocity(x, step, cos, sin, mask, self.caches)
            ttnn.multiply_(v, dt)
            ttnn.add_(x, v)
            ttnn.deallocate(v)
        for t in (cos, sin, mask):
            ttnn.deallocate(t)
        return x

    def __call__(self) -> torch.Tensor:
        """Actions ``[n_waypoints, action_dim]`` from the set noise, over the cache rows before
        ``positions.cache_index`` and at ``positions.expert_positions``."""
        return self.trace()

    def release(self):
        self.trace.release()
