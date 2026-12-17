# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.config import ActionConfig, Alpamayo2EdgeConfig, TextConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.expert.action_in_proj import TtActionInProj
from models.experimental.alpamayo2_edge.tt.expert.decoder_layer import TtExpertDecoderLayer
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    ACTION_DTYPE,
    EXPERT_MEMORY_CONFIG,
    expert_residual_memory_config,
)
from models.experimental.alpamayo2_edge.tt.expert.rmsnorm import TtExpertRMSNorm
from models.experimental.alpamayo2_edge.tt.model_config import Precision, matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.weights import as_bias, as_weight, linear_weight


class TtActionExpert(LightweightModule):
    """The action expert: action input projection, one decoder layer per language model layer over that
    layer's cache, final RMSNorm and action output projection."""

    def __init__(
        self,
        device,
        config: TextConfig,
        action_config: ActionConfig,
        precision: Precision,
        decoder_state_dict: dict,
        in_proj_state_dict: dict,
        out_proj_state_dict: dict,
    ):
        super().__init__()
        self.action_in_proj = TtActionInProj(device, action_config, in_proj_state_dict)
        self.layers = [
            TtExpertDecoderLayer(device, config, precision, decoder_state_dict, f"layers.{i}.")
            for i in range(config.layers)
        ]
        self.norm = TtExpertRMSNorm(device, config, decoder_state_dict, "norm.")
        self.action_out_proj = as_weight(linear_weight(out_proj_state_dict, ""), device)
        self.action_out_bias = as_bias(out_proj_state_dict["bias"], device)
        # The action projections keep bf8 weights and HiFi2 with fp32 accumulation; ``precision`` sets the layers'.
        self.compute_config = matmul_compute_config(device)

    @classmethod
    def from_checkpoint(cls, device, cfg: Alpamayo2EdgeConfig, precision: Precision) -> "TtActionExpert":
        """The expert on ``cfg.model_dir``'s weights, down to ``cfg.expert.layers`` layers."""
        return cls(
            device,
            cfg.expert,
            cfg.action,
            precision,
            load_weights(cfg.model_dir, "expert.expert.", num_layers=cfg.expert.layers),
            load_weights(cfg.model_dir, "expert.action_in_proj."),
            load_weights(cfg.model_dir, "expert.action_out_proj."),
        )

    def velocity(self, x, step: int, cos, sin, mask, caches: list[TtLayerKVCache]):
        """The flow's velocity ``[1, 1, n_waypoints, action_dim]`` fp32 at actions ``x`` (fp32) and Euler step
        ``step``; ``cos``, ``sin`` and ``mask`` from ``tt/expert/inputs.py``. Does not consume ``x``."""
        projected = self.action_in_proj(x, step)
        h = ttnn.to_memory_config(projected, expert_residual_memory_config(projected.shape[-2], projected.shape[-1]))
        ttnn.deallocate(projected)
        for layer, cache in zip(self.layers, caches, strict=True):
            h = layer(h, cos, sin, mask, cache)
        normed = self.norm(h)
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
