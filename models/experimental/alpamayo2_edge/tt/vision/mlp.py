# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import ACTIVATION, MATMUL_ROWS, WEIGHT_DTYPE
from models.experimental.alpamayo2_edge.tt.vision.linear import TtLinear, linear_bias, linear_weight


class TtMLP(LightweightModule):
    """fc1 -> GELU -> fc2. A hidden size that is not whole tiles is zero-padded; GELU(0) = 0 keeps the pad inert.

    Consumes its input: it is freed once fc1 has read it, to make room in L1 for fc2.
    """

    def __init__(
        self,
        device,
        state_dict,
        fc1,
        fc2,
        hidden_features,
        activation=ACTIVATION,
        weight_dtype=WEIGHT_DTYPE,
        max_rows=MATMUL_ROWS,
        fc1_sharded=None,
        fc2_sharded=None,
    ):
        """``fc1_sharded`` / ``fc2_sharded`` give the block sizes of a layer that writes sharded output."""
        super().__init__()
        self.fc1 = TtLinear(
            device,
            linear_weight(state_dict, fc1, out_features=hidden_features),
            linear_bias(state_dict, fc1, out_features=hidden_features),
            activation=activation,
            max_rows=max_rows,
            weight_dtype=weight_dtype,
            sharded=fc1_sharded,
        )
        self.fc2 = TtLinear(
            device,
            linear_weight(state_dict, fc2, in_features=hidden_features),
            linear_bias(state_dict, fc2),
            max_rows=max_rows,
            weight_dtype=weight_dtype,
            sharded=fc2_sharded,
        )

    def forward(self, x):
        h = self.fc1(x)
        ttnn.deallocate(x)
        out = self.fc2(h)
        ttnn.deallocate(h)
        return out
