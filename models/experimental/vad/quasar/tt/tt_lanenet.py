# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.experimental.vad.quasar.tt.tt_host_fallback import index, qttnn
from models.experimental.vad.quasar.tt.tt_mlp import TtMLP


class TtLaneNet:
    def __init__(self, params, device, in_channels, hidden_unit, num_subgraph_layers):
        super(TtLaneNet, self).__init__()
        self.params = params
        self.device = device
        self.num_subgraph_layers = num_subgraph_layers
        self.layer_seq = []
        self.layer_seq = []
        for i in range(num_subgraph_layers):
            layer_name = f"lmlp_{i}"
            self.layer_seq.append(TtMLP(params[layer_name], device, in_channels, hidden_unit))
            in_channels = hidden_unit * 2  # Update if output is concatenated like in LaneNet

    def __call__(self, pts_lane_feats):
        x = pts_lane_feats
        for layer in self.layer_seq:
            if isinstance(layer, TtMLP):
                x = layer(x)
                x_max = index(qttnn.max(x, -2))[0]
                x_max = qttnn.unsqueeze(x_max, 0)
                x_max = qttnn.unsqueeze(x_max, 2)
                x_max = qttnn.repeat(x_max, (1, 1, x.shape[2], 1))
                x = qttnn.concat([x, x_max], dim=-1)

        x_max = index(qttnn.max(x, -2))[0]

        return x_max
