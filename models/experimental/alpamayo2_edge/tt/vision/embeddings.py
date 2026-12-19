# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch embedding plus learned position embeddings resized to each frame's grid.

The position embeddings depend only on the frames' patch grids, which are fixed per
camera, so they are resized on host once per grid layout and kept on device.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.vision import vision_position_embeddings
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    PATCH_EMBED_MATMUL,
    residual_grid,
)
from models.experimental.alpamayo2_edge.tt.vision.frames import pack_group
from models.experimental.alpamayo2_edge.tt.weights import linear_bias, linear_weight
from models.experimental.alpamayo2_edge.tt.vision.linear import TtVisionLinear


class TtVisionEmbeddings(LightweightModule):
    def __init__(self, device, config: VisionConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.device = device
        self.spatial_merge_size = config.merge
        self.patch_embedding = TtVisionLinear(
            device,
            linear_weight(state_dict, f"{prefix}patch_embedding"),
            linear_bias(state_dict, f"{prefix}patch_embedding"),
            PATCH_EMBED_MATMUL,
            residual_grid(device, config.hidden),
            precision,
        )
        self.position_table = state_dict[f"{prefix}position_embedding.weight"]
        self._position_cache = {}

    def position_embeddings(self, grid_thw: torch.Tensor):
        """Position embeddings for the frames in ``grid_thw``, packed like their patches; padded rows are zero."""
        key = tuple(map(tuple, grid_thw.tolist()))
        if key not in self._position_cache:
            positions = vision_position_embeddings(self.position_table, grid_thw, self.spatial_merge_size)
            self._position_cache[key] = ttnn.as_tensor(
                pack_group(positions, grid_thw),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._position_cache[key]

    def forward(self, patches, position_embeddings):
        """``patches`` ``[1, 1, S, patch_dim]`` -> ``[1, 1, S, hidden]``; neither input is consumed."""
        x = self.patch_embedding(patches)
        out = ttnn.add(x, position_embeddings, memory_config=ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(x)
        return out
