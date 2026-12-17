# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from torch import nn
from models.experimental.swin_s.tt.tt_swin_transformer_block import TtSwinTransformerBlock
from models.experimental.swin_s.tt.tt_patchmerging import TtPatchMerging
import ttnn
from models.experimental.swin_s.tt.common import Conv, activation_memory_config, largest_divisor_at_most
import math


class TtSwinTransformer:
    def __init__(
        self,
        device,
        parameters,
        patch_size,
        embed_dim,
        depths,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        num_classes=1000,
        block=None,
        norm_layer=None,
        attn_mask_tuple=None,
    ):
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.device = device
        self.parameters = parameters
        self.depths = depths
        self.embed_dim = embed_dim
        self.blocks = block
        self.norm_layer = norm_layer
        # The first stage's attention mask is (1, windows, 1, tokens per window, tokens per window).
        stage_1_tokens = attn_mask_tuple[0].shape[1] * window_size[0] * window_size[1]
        self.memory_config = activation_memory_config(device, stage_1_tokens, embed_dim)

        self.conv2d = Conv([4, 4, 0, 0], parameters=parameters["features"][0][0], reshard=True)
        if block is None:
            self.block = TtSwinTransformerBlock

        self.downsample_layer = TtPatchMerging
        self.layers = []
        index = 0
        for i_stage in range(1, 8, 2):
            stage = []
            dim = embed_dim * 2**i_stage
            for i_layer in range(depths[index]):
                stage.append(
                    self.block(
                        device,
                        parameters["features"][i_stage][i_layer],
                        dim,
                        num_heads[index],
                        window_size=window_size,
                        shift_size=[0 if i_layer % 2 == 0 else w // 2 for w in window_size],
                        mlp_ratio=mlp_ratio,
                        attn_mask=attn_mask_tuple[index],
                        memory_config=self.memory_config,
                    )
                )
            self.layers.append(stage)

            if i_stage != 7:
                self.layers.append(
                    self.downsample_layer(
                        device, parameters["features"][i_stage + 1], dim, memory_config=self.memory_config
                    )
                )
            index += 1

        self.flatten = nn.Flatten(1)

    def __call__(self, input_tensor):
        N, C, H, W = input_tensor.shape
        min_channels = 16
        if C < min_channels:
            channel_padding_needed = min_channels - C
            nchw = ttnn.pad(input_tensor, ((0, 0), (0, channel_padding_needed), (0, 0), (0, 0)), value=0.0)
        else:
            nchw = input_tensor
        nhwc = ttnn.permute(nchw, (0, 2, 3, 1))  # , memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(nchw)
        ttnn.deallocate(input_tensor)
        nhwc = ttnn.reallocate(nhwc)
        # In L1 the patch embedding's output tiles are split evenly over the cores the conv shards them on;
        # from DRAM the conv slices the image itself and picks its own cores.
        if self.memory_config.buffer_type == ttnn.BufferType.L1:
            grid = self.device.compute_with_storage_grid_size()
            output_tiles = N * (H // self.patch_size[0]) * (W // self.patch_size[1]) // ttnn.TILE_SIZE
            self.conv2d.core_count = largest_divisor_at_most(output_tiles, grid.x * grid.y)
        output_tensor = self.conv2d(self.device, nhwc)
        output_tensor = ttnn.to_memory_config(output_tensor, self.memory_config)

        if self.norm_layer is None:
            output_tensor = ttnn.layer_norm(
                output_tensor,
                weight=self.parameters.features[0][2].weight,
                bias=self.parameters.features[0][2].bias,
                memory_config=self.memory_config,
            )
        else:
            pass

        for i_stage in range(len(self.layers)):
            if i_stage % 2 == 0:
                for j in range(len(self.layers[i_stage])):
                    output_tensor = self.layers[i_stage][j](output_tensor)
                ttnn.ReadDeviceProfiler(self.device)
            else:
                output_tensor = self.layers[i_stage](output_tensor)

        ttnn.ReadDeviceProfiler(self.device)
        if self.norm_layer is None:
            output_tensor = ttnn.layer_norm(
                output_tensor,
                weight=self.parameters.norm.weight,
                bias=self.parameters.norm.bias,
                memory_config=self.memory_config,
            )
        else:
            pass

        output_tensor = ttnn.reshape(
            output_tensor,
            (1, 1, output_tensor.shape[0] * output_tensor.shape[1] * output_tensor.shape[2], output_tensor.shape[3]),
        )

        input_h = int(math.sqrt(output_tensor.shape[-2]))
        input_w = int(math.sqrt(output_tensor.shape[-2]))

        output_tensor = ttnn.adaptive_avg_pool2d(
            input_tensor=output_tensor,
            batch_size=output_tensor.shape[0],
            input_h=input_h,
            input_w=input_w,
            channels=output_tensor.shape[3],
            output_size=[1, 1],
        )

        output_tensor = ttnn.reshape(
            output_tensor, (output_tensor.shape[0], output_tensor.shape[3])
        )  # Replace for flatten, self.flatten(output_tensor)

        output_tensor = ttnn.to_memory_config(output_tensor, self.memory_config)
        output_tensor = ttnn.to_layout(output_tensor, layout=ttnn.TILE_LAYOUT, memory_config=self.memory_config)
        output_tensor = ttnn.linear(
            output_tensor,
            self.parameters.head.weight,
            bias=self.parameters.head.bias,
            compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi,
            ),
            memory_config=self.memory_config,
        )
        return output_tensor
