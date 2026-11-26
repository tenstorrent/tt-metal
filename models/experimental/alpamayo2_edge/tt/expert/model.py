# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.tt.expert.action_in_proj import TtActionInProj
from models.experimental.alpamayo2_edge.tt.expert.decoder_layer import TtExpertDecoderLayer
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE, EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.weights import as_bias, as_weight, linear_weight


class TtActionExpert(LightweightModule):
    """``reference/expert.ActionExpert``: action input projection, one decoder layer per language model
    layer over that layer's cache, final RMSNorm and action output projection."""

    def __init__(
        self,
        device,
        config: TextConfig,
        action_config: ActionConfig,
        decoder_state_dict: dict,
        in_proj_state_dict: dict,
        out_proj_state_dict: dict,
    ):
        super().__init__()
        self.action_in_proj = TtActionInProj(device, action_config, config.hidden_size, in_proj_state_dict)
        self.layers = [
            TtExpertDecoderLayer(device, config, decoder_state_dict, f"layers.{i}.")
            for i in range(config.num_hidden_layers)
        ]
        self.norm = TtTextRMSNorm(device, config, decoder_state_dict, "norm.")
        self.action_out_proj = as_weight(linear_weight(out_proj_state_dict, ""), device)
        self.action_out_bias = as_bias(out_proj_state_dict["bias"], device)
        self.compute_config = matmul_compute_config(device)

    def velocity(self, x, step: int, cos, sin, mask, caches: list[TtLayerKVCache]):
        """The flow's velocity ``[1, 1, n_waypoints, action_dim]`` fp32 at actions ``x`` (fp32) and Euler step
        ``step``; ``cos``, ``sin`` and ``mask`` from ``tt/expert/inputs.py``. Does not consume ``x``."""
        h = self.action_in_proj(x, step)
        for layer, cache in zip(self.layers, caches, strict=True):
            h = layer(h, cos, sin, mask, cache)
        normed = self.norm(h, EXPERT_MEMORY_CONFIG)
        ttnn.deallocate(h)
        v = ttnn.linear(
            normed,
            self.action_out_proj,
            bias=self.action_out_bias,
            memory_config=EXPERT_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(normed)
        out = ttnn.typecast(v, ACTION_DTYPE, memory_config=EXPERT_MEMORY_CONFIG)
        ttnn.deallocate(v)
        return out
