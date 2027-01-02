# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.stable_diffusion_xl_base.tt.sdxl_utility import prepare_conv_params
from models.demos.stable_diffusion_xl_base.vae.tt.vae_utility import get_DRAM_conv_slice_config


class TtUpsample2D(LightweightModule):
    def __init__(
        self,
        device,
        state_dict,
        module_path,
        model_config,
        stride,
        padding,
        dilation,
        groups,
        debug_mode=False,
    ):
        super().__init__()

        self.device = device

        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.scale_factor = 2  # fixed number for now
        self.debug_mode = debug_mode

        weights = state_dict[f"{module_path}.conv.weight"]
        bias = state_dict[f"{module_path}.conv.bias"].unsqueeze(0).unsqueeze(0).unsqueeze(0)

        self.compute_config = model_config.get_conv_compute_config(module_path=module_path)
        self.conv_config = model_config.get_conv_config(conv_path=module_path)
        self.tt_weights, self.tt_bias, self.conv_params = prepare_conv_params(
            weights,
            bias,
            self.conv_config.weights_dtype,
        )
        self.conv_slice_config = get_DRAM_conv_slice_config(module_path)
        self.conv_output_dtype = model_config.get_conv_output_dtype()

    def interpolate(self, hidden_states):
        hidden_states = ttnn.upsample(hidden_states, scale_factor=(self.scale_factor, self.scale_factor))
        B, H, W, C = list(hidden_states.shape)
        return hidden_states, [B, C, H, W]

    def forward(self, input_tensor):
        hidden_state_l1, input_shape = self.interpolate(input_tensor)
        B, C, H, W = input_shape

        ttnn.deallocate(input_tensor)
        if hidden_state_l1.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            hidden_states = ttnn.to_memory_config(hidden_state_l1, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(hidden_state_l1)
        else:
            hidden_states = hidden_state_l1

        [hidden_states, [H, W], [tt_weights, tt_bias]] = ttnn.conv2d(
            input_tensor=hidden_states,
            weight_tensor=self.tt_weights,
            in_channels=self.conv_params["input_channels"],
            out_channels=self.conv_params["output_channels"],
            device=self.device,
            bias_tensor=self.tt_bias,
            kernel_size=self.conv_params["kernel_size"],
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch_size=B,
            input_height=H,
            input_width=W,
            conv_config=self.conv_config,
            compute_config=self.compute_config,
            groups=self.groups,
            memory_config=None,
            slice_config=self.conv_slice_config,
            return_output_dim=True,
            return_weights_and_bias=True,
            dtype=self.conv_output_dtype,
        )
        C = self.conv_params["output_channels"]
        if not self.debug_mode:
            self.tt_weights = tt_weights
            self.tt_bias = tt_bias

        return hidden_states, [C, H, W]
