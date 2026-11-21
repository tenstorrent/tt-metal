# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch embedding plus learned position embeddings resized to each frame's grid.

The position embeddings depend only on the frames' patch grids, which are fixed per
camera, so they are resized on host once per grid layout and kept on device.
"""

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.reference.vision import resize_position_embeddings
from models.experimental.alpamayo2_edge.tt.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    as_weight,
    matmul_compute_config,
)
from models.experimental.alpamayo2_edge.tt.vision.mlp import linear_bias, linear_weight


class TtPatchEmbed(LightweightModule):
    def __init__(self, device, config, state_dict):
        super().__init__()
        self.device = device
        self.spatial_merge_size = config.spatial_merge_size
        self.weight = as_weight(linear_weight(state_dict, "embeddings.patch_embedding"), device)
        self.bias = as_weight(linear_bias(state_dict, "embeddings.patch_embedding"), device)
        self.position_table = state_dict["embeddings.position_embedding.weight"]
        self.compute_config = matmul_compute_config(device)
        self._position_cache = {}

    def position_embeddings(self, grid_thw: torch.Tensor, seq_len: int):
        """``[1, 1, seq_len, hidden]`` for the packed frames of ``grid_thw``; padded rows are zero."""
        key = (tuple(map(tuple, grid_thw.tolist())), seq_len)
        if key not in self._position_cache:
            positions = resize_position_embeddings(self.position_table, grid_thw, self.spatial_merge_size)
            positions = torch.nn.functional.pad(positions, (0, 0, 0, seq_len - positions.shape[0]))
            self._position_cache[key] = ttnn.as_tensor(
                positions.reshape(1, 1, seq_len, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._position_cache[key]

    def forward(self, patches, position_embeddings):
        """``patches`` ``[1, 1, S, patch_dim]`` -> ``[1, 1, S, hidden]``."""
        x = ttnn.linear(
            patches,
            self.weight,
            bias=self.bias,
            dtype=ttnn.bfloat16,
            memory_config=ACTIVATION_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        out = ttnn.add(x, position_embeddings, memory_config=ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(x)
        return out
