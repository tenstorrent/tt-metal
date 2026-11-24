# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch merger: per-patch LayerNorm, 2x2 merge, MLP into the language model's width."""

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    PROJECTOR_FC1_MATMUL,
    PROJECTOR_FC2_MATMUL,
    residual_grid,
)
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtVisionMLP


class TtPatchMerger(LightweightModule):
    def __init__(self, device, config, state_dict):
        super().__init__()
        self.merged_hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = TtVisionLayerNorm(device, state_dict, "norm.", eps=config.projector_layer_norm_eps)
        self.mlp = TtVisionMLP(
            device,
            state_dict,
            fc1="linear_fc1",
            fc2="linear_fc2",
            hidden_features=config.projector_hidden_size,
            fc1_config=PROJECTOR_FC1_MATMUL,
            fc2_config=PROJECTOR_FC2_MATMUL,
            residual=residual_grid(device, config.hidden_size),
        )

    def forward(self, x):
        """``[1, 1, S, hidden]`` -> ``[1, 1, S / 4, text_hidden]``. Consumes ``x``."""
        normed = self.norm(x)
        ttnn.deallocate(x)
        # Block-major packing puts each 2x2 group in four consecutive rows, so the merge is a reshape.
        # Row-major, because four tile rows fold into one and a tiled reshape would have to regroup them.
        rows = ttnn.to_layout(normed, ttnn.ROW_MAJOR_LAYOUT, memory_config=ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        merged = ttnn.to_layout(
            ttnn.reshape(rows, (1, 1, -1, self.merged_hidden_size)),
            ttnn.TILE_LAYOUT,
            memory_config=ACTIVATION_MEMORY_CONFIG,
        )
        ttnn.deallocate(rows)
        return self.mlp(merged)
