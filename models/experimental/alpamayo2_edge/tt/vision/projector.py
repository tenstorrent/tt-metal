# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch merger: per-patch LayerNorm, 2x2 merge, MLP into the language model's width."""

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import ACTIVATION_MEMORY_CONFIG, PROJECTOR_MATMUL_ROWS
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtMLP


class TtProjector(LightweightModule):
    def __init__(self, device, config, state_dict):
        super().__init__()
        self.merged_hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = TtLayerNorm(device, state_dict, "norm.", eps=1e-6)
        self.mlp = TtMLP(
            device,
            state_dict,
            fc1="linear_fc1",
            fc2="linear_fc2",
            hidden_features=config.projector_hidden_size,
            # The 11520-wide hidden layer needs small row chunks for its output block to fit in L1.
            max_rows=PROJECTOR_MATMUL_ROWS,
        )

    def forward(self, x):
        """``[1, 1, S, hidden]`` -> ``[1, 1, S / 4, text_hidden]``."""
        h = self.norm(x)
        # Block-major packing puts each 2x2 group in four consecutive rows, so the merge is a reshape.
        # Row-major, because four tile rows fold into one and a tiled reshape would have to regroup them.
        h = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=ACTIVATION_MEMORY_CONFIG)
        h = ttnn.reshape(h, (1, 1, -1, self.merged_hidden_size))
        h = ttnn.to_layout(h, ttnn.TILE_LAYOUT, memory_config=ACTIVATION_MEMORY_CONFIG)
        return self.mlp(h)
