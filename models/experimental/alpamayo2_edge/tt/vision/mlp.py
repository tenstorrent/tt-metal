# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import ACTIVATION, WEIGHT_DTYPE, MatmulConfig
from models.experimental.alpamayo2_edge.tt.vision.linear import TtLinear, linear_bias, linear_weight


class TtMLP(LightweightModule):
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
        activation=ACTIVATION,
        weight_dtype=WEIGHT_DTYPE,
    ):
        super().__init__()
        self.fc1 = TtLinear(
            device,
            linear_weight(state_dict, fc1, out_features=hidden_features),
            linear_bias(state_dict, fc1, out_features=hidden_features),
            fc1_config,
            activation=activation,
            weight_dtype=weight_dtype,
        )
        self.fc2 = TtLinear(
            device,
            linear_weight(state_dict, fc2, in_features=hidden_features),
            linear_bias(state_dict, fc2),
            fc2_config,
            weight_dtype=weight_dtype,
        )

    def forward(self, x):
        h = self.fc1(x)
        ttnn.deallocate(x)
        out = self.fc2(h)
        ttnn.deallocate(h)
        return out
