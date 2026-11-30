# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_conv_block import ConvBlock
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_vae_configs import (
    GROUPNORM_EPSILON,
    GROUPNORM_GROUPS,
)
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_vae_utils import prepare_group_norm


class ResnetBlock:
    def __init__(
        self,
        torch_resnet,
        device,
        in_channels,
        input_height,
        input_width,
        out_channels,
    ):
        self.device = device
        self.in_channels = in_channels
        self.input_height = input_height
        self.input_width = input_width

        # groupnorm 1
        (
            self.norm1_weights,
            self.norm1_bias,
        ) = prepare_group_norm(
            self.device,
            torch_resnet.norm1.weight,
            torch_resnet.norm1.bias,
        )

        # conv 1
        self.conv1 = ConvBlock(
            torch_resnet.conv1,
            device,
            in_channels,
            input_height,
            input_width,
            out_channels,
        )

        # groupnorm 2
        (
            self.norm2_weights,
            self.norm2_bias,
        ) = prepare_group_norm(
            self.device,
            torch_resnet.norm2.weight,
            torch_resnet.norm2.bias,
        )

        # conv 2
        self.conv2 = ConvBlock(
            torch_resnet.conv2,
            device,
            out_channels,
            input_height,
            input_width,
            out_channels,
        )

        # conv shortcut
        self.has_conv_shortcut = False
        if torch_resnet.conv_shortcut:
            self.conv_shortcut = ConvBlock(
                torch_resnet.conv_shortcut,
                device,
                in_channels,
                input_height,
                input_width,
                out_channels,
                kernel_size=1,
                padding=0,
            )
            self.has_conv_shortcut = True

    def __call__(self, input_tensor):
        hidden_states = input_tensor

        # prepare groupnorm 1
        if hidden_states.shape[1] != 1:
            hidden_states = ttnn.reshape(hidden_states, [1, 1, self.input_height * self.input_width, self.in_channels])
        if hidden_states.dtype != ttnn.bfloat16:
            hidden_states = ttnn.typecast(hidden_states, ttnn.bfloat16)

        hidden_states = ttnn.group_norm(
            hidden_states,
            num_groups=GROUPNORM_GROUPS,
            weight=self.norm1_weights,
            bias=self.norm1_bias,
            epsilon=GROUPNORM_EPSILON,
            inplace=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        hidden_states = ttnn.silu(hidden_states, output_tensor=hidden_states)

        hidden_states = self.conv1(hidden_states)

        hidden_states = ttnn.group_norm(
            hidden_states,
            num_groups=GROUPNORM_GROUPS,
            weight=self.norm2_weights,
            bias=self.norm2_bias,
            epsilon=GROUPNORM_EPSILON,
            inplace=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        hidden_states = ttnn.silu(hidden_states)

        hidden_states = self.conv2(hidden_states)

        if self.has_conv_shortcut:
            input_tensor = self.conv_shortcut(input_tensor)

        if hidden_states.shape != input_tensor.shape:
            hidden_states = ttnn.reshape(hidden_states, input_tensor.shape)

        hidden_states = ttnn.add(hidden_states, input_tensor, output_tensor=hidden_states)
        input_tensor.deallocate(True)

        return hidden_states
