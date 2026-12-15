# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import flow_times
from models.experimental.alpamayo2_edge.common.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.tt.expert.inputs import host_expert_mask, host_expert_rotary
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE, EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.trace import TtTrace, copy_to_device


@dataclass
class ExpertInputs:
    """The flow's per-prompt inputs: the starting ``noise`` ``[1, 1, n_waypoints, action_dim]`` fp32, the
    action tokens' rotary ``cos`` and ``sin``, and the attention ``mask``. Their shapes do not depend on the
    prompt, so one set of device tensors serves every prompt."""

    noise: ttnn.Tensor
    cos: ttnn.Tensor
    sin: ttnn.Tensor
    mask: ttnn.Tensor

    def tensors(self) -> list[ttnn.Tensor]:
        return [self.noise, self.cos, self.sin, self.mask]


class TtTracedFlow:
    """The expert's whole flow, ``action_config.steps`` Euler steps from noise to actions, replayed from one
    trace (``TtTrace``) over the language model's caches."""

    def __init__(
        self,
        device,
        expert: TtActionExpert,
        expert_config: TextConfig,
        action_config: ActionConfig,
        caches: list[TtLayerKVCache],
    ):
        self.expert = expert
        self.expert_config = expert_config
        self.action_config = action_config
        self.caches = caches
        self.cache_len = caches[0].keys.shape[2]
        times = flow_times(action_config.steps)
        # fp32 step sizes, as upstream's: not exactly 1 / steps.
        self.step_sizes = [float(dt) for dt in times[1:] - times[:-1]]
        noise = torch.zeros(action_config.n_waypoints, action_config.action_dim)
        self.inputs = ExpertInputs(
            *(ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in self.host_inputs(noise, 0, 0))
        )
        self.trace = TtTrace(device, self._flow, lambda actions: ttnn.to_torch(actions)[0, 0].float())

    def host_inputs(self, noise: torch.Tensor, prefix_len: int, rope_delta: int) -> list[ttnn.Tensor]:
        """``ExpertInputs`` fields on host for a chain of thought ending at cache row ``prefix_len``."""
        n = self.action_config.n_waypoints
        host_noise = ttnn.from_torch(noise[None, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT)
        cos, sin = host_expert_rotary(self.expert_config, prefix_len, rope_delta, n)
        return [host_noise, cos, sin, host_expert_mask(prefix_len, self.cache_len, n)]

    def _flow(self):
        inputs = self.inputs
        x = ttnn.to_memory_config(inputs.noise, EXPERT_MEMORY_CONFIG)
        for step, dt in enumerate(self.step_sizes):
            v = self.expert.velocity(x, step, inputs.cos, inputs.sin, inputs.mask, self.caches)
            ttnn.multiply_(v, dt)
            ttnn.add_(x, v)
            ttnn.deallocate(v)
        return x

    def __call__(self, noise: torch.Tensor, prefix_len: int, rope_delta: int) -> torch.Tensor:
        """Actions ``[n_waypoints, action_dim]`` from ``noise`` for the chain of thought in the caches' first
        ``prefix_len`` rows, at the prompt's ``rope_delta``."""
        copy_to_device(self.host_inputs(noise, prefix_len, rope_delta), self.inputs.tensors())
        return self.trace()

    def release(self):
        self.trace.release()
