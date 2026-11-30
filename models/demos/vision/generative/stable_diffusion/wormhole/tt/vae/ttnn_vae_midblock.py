# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_vae_attention import Attention
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_vae_resnet import ResnetBlock


class MidBlock:
    def __init__(
        self,
        torch_midblock,
        device,
        in_channels,
        input_height,
        input_width,
    ):
        self.device = device
        self.resnets = []
        self.resnets.append(
            ResnetBlock(
                torch_midblock.resnets[0],
                device,
                in_channels,
                input_height,
                input_width,
                in_channels,
            )
        )
        self.attention = Attention(
            torch_midblock.attentions[0],
            device,
            in_channels,
        )

        self.resnets.append(
            ResnetBlock(
                torch_midblock.resnets[1],
                device,
                in_channels,
                input_height,
                input_width,
                in_channels,
            )
        )

    def __call__(self, hidden_states):
        hidden_states = self.resnets[0](hidden_states)
        ttnn.ReadDeviceProfiler(self.device)
        hidden_states = self.attention(hidden_states)
        ttnn.ReadDeviceProfiler(self.device)
        hidden_states = self.resnets[1](hidden_states)
        return hidden_states
