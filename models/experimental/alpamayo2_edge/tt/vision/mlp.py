# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision, round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.linear import TtVisionLinear
from models.experimental.alpamayo2_edge.tt.vision.model_config import ACTIVATION, residual_grid, vision_matmuls
from models.experimental.alpamayo2_edge.tt.weights import linear_bias, linear_weight


class TtVisionMLP(LightweightModule):
    """fc1 -> GELU -> fc2. A hidden size that is not whole tiles is zero-padded; fc2's zero weight rows
    for the pad drop whatever the activation makes of it.

    Consumes its input: it is freed once fc1 has read it, to make room in L1 for fc2.
    """

    def __init__(self, device, config: VisionConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        hidden = round_up_to_tile(config.mlp)
        residual = residual_grid(device, config.hidden)
        matmuls = vision_matmuls(precision)
        fc1, fc2 = f"{prefix}fc1", f"{prefix}fc2"
        self.fc1 = TtVisionLinear(
            device,
            linear_weight(state_dict, fc1, out_features=hidden),
            linear_bias(state_dict, fc1, out_features=hidden),
            matmuls.fc1,
            residual,
            precision,
            activation=ACTIVATION,
        )
        self.fc2 = TtVisionLinear(
            device,
            linear_weight(state_dict, fc2, in_features=hidden),
            linear_bias(state_dict, fc2),
            matmuls.fc2,
            residual,
            precision,
        )

    def forward(self, x):
        h = self.fc1(x)
        ttnn.deallocate(x)
        out = self.fc2(h)
        ttnn.deallocate(h)
        return out
