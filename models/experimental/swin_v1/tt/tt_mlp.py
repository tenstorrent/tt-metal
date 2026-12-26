# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn

from models.experimental.swin_v1.tt.common import linear

# Input channels of the first and second linear that run height-sharded (stages 1-2 and stages 1-3); the
# others leave the program config to ttnn.
HEIGHT_SHARDED_FC1_CHANNELS = {96, 192}
HEIGHT_SHARDED_FC2_CHANNELS = {384, 768, 1536}


class TtMLP:
    def __init__(
        self,
        hidden_channels,
        device,
        parameters,
        inplace=None,
        activation_layer="gelu",
        norm_layer=None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    ):
        self.params = {} if inplace is None else {"inplace": inplace}
        self.device = device
        self.parameters = parameters
        self.norm_layer = norm_layer
        self.hidden_channels = hidden_channels
        self.activation_layer = activation_layer
        self.memory_config = memory_config

    def __call__(self, input_tensor):
        for hidden_dim in self.hidden_channels[:-1]:
            output_tensor = linear(
                self.device,
                input_tensor,
                self.parameters.fc1.weight,
                self.parameters.fc1.bias,
                activation=self.activation_layer,
                height_sharded=input_tensor.shape[-1] in HEIGHT_SHARDED_FC1_CHANNELS,
                memory_config=self.memory_config,
            )
            output_tensor = ttnn.to_memory_config(output_tensor, self.memory_config, dtype=ttnn.bfloat16)

        output_tensor = linear(
            self.device,
            output_tensor,
            self.parameters.fc2.weight,
            self.parameters.fc2.bias,
            height_sharded=output_tensor.shape[-1] in HEIGHT_SHARDED_FC2_CHANNELS,
            memory_config=self.memory_config,
        )
        output_tensor = ttnn.to_memory_config(output_tensor, self.memory_config, dtype=ttnn.bfloat16)
        return output_tensor
