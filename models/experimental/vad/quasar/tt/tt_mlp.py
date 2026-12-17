# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.experimental.vad.quasar.tt.tt_host_fallback import qttnn
from models.experimental.vad.quasar.tt.common import activation_memory_config


class TtMLP:
    def __init__(self, params, device, in_channels, hidden_unit, verbose=False):
        super(TtMLP, self).__init__()
        self.params = params
        self.device = device

    def __call__(self, x):
        x = qttnn.linear(
            x,
            self.params.linear.weight,
            bias=self.params.linear.bias,
            memory_config=activation_memory_config(self.device, x, self.params.linear.weight.shape[-1]),
        )
        x = qttnn.layer_norm(
            x,
            weight=self.params.norm.weight,
            bias=self.params.norm.bias,
            memory_config=activation_memory_config(self.device, x),
        )
        x = qttnn.relu(x)
        return x
