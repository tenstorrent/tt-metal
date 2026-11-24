# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch merger: per-patch LayerNorm, merge of each spatial group of patches, MLP into the language
model's width."""

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.linear import TtVisionLinear
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION,
    ACTIVATION_MEMORY_CONFIG,
    PROJECTOR_FC1_MATMUL,
    PROJECTOR_FC2_MATMUL,
    residual_grid,
)
from models.experimental.alpamayo2_edge.tt.weights import linear_bias, linear_weight


class TtPatchMerger(LightweightModule):
    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.merged_hidden_size = config.hidden_size * config.patches_per_token
        residual = residual_grid(device, config.hidden_size)
        self.norm = TtVisionLayerNorm(device, config, state_dict, f"{prefix}norm.", eps=config.projector_layer_norm_eps)
        fc1, fc2 = f"{prefix}linear_fc1", f"{prefix}linear_fc2"
        self.linear_fc1 = TtVisionLinear(
            device,
            linear_weight(state_dict, fc1),
            linear_bias(state_dict, fc1),
            PROJECTOR_FC1_MATMUL,
            residual,
            activation=ACTIVATION,
        )
        self.linear_fc2 = TtVisionLinear(
            device, linear_weight(state_dict, fc2), linear_bias(state_dict, fc2), PROJECTOR_FC2_MATMUL, residual
        )

    def forward(self, x):
        """``[1, 1, S, hidden]`` -> ``[1, 1, S / patches_per_token, text_hidden]``. Consumes ``x``."""
        normed = self.norm(x)
        ttnn.deallocate(x)
        # Block-major packing puts each merge group's patches in consecutive rows, so the merge is a
        # reshape. Row-major, because several tile rows fold into one and a tiled reshape would have
        # to regroup them.
        rows = ttnn.to_layout(normed, ttnn.ROW_MAJOR_LAYOUT, memory_config=ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        merged = ttnn.to_layout(
            ttnn.reshape(rows, (1, 1, -1, self.merged_hidden_size)),
            ttnn.TILE_LAYOUT,
            memory_config=ACTIVATION_MEMORY_CONFIG,
        )
        ttnn.deallocate(rows)
        h = self.linear_fc1(merged)
        ttnn.deallocate(merged)
        out = self.linear_fc2(h)
        ttnn.deallocate(h)
        return out
