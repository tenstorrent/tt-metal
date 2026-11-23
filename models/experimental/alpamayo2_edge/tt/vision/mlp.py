# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.vision.model_config import ACTIVATION, MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import linear_bias, linear_weight
from models.experimental.alpamayo2_edge.tt.vision.linear import TtVisionLinear


class TtVisionMLP(LightweightModule):
    """fc1 -> GELU -> fc2. A hidden size that is not whole tiles is zero-padded; fc2's zero weight rows
    for the pad drop whatever the activation makes of it.

    Consumes its input: it is freed once fc1 has read it, to make room in L1 for fc2.
    """

    def __init__(
        self,
        device,
        state_dict,
        fc1,
        fc2,
        hidden_features,
        fc1_config: MatmulConfig,
        fc2_config: MatmulConfig,
        residual: ttnn.CoreGrid,
    ):
        super().__init__()
        self.fc1 = TtVisionLinear(
            device,
            linear_weight(state_dict, fc1, out_features=hidden_features),
            linear_bias(state_dict, fc1, out_features=hidden_features),
            fc1_config,
            residual,
            activation=ACTIVATION,
        )
        self.fc2 = TtVisionLinear(
            device,
            linear_weight(state_dict, fc2, in_features=hidden_features),
            linear_bias(state_dict, fc2),
            fc2_config,
            residual,
        )

    def forward(self, x):
        h = self.fc1(x)
        ttnn.deallocate(x)
        out = self.fc2(h)
        ttnn.deallocate(h)
        return out
