# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import ttnn
from models.demos.vision.segmentation.vanilla_unet.tt.common import NUM_LEVELS, num_levels_from_env
from models.tt_cnn.tt.builder import (
    AutoShardedStrategyConfiguration,
    Conv2dConfiguration,
    HeightShardedStrategyConfiguration,
    HeightSliceStrategyConfiguration,
    L1FullSliceStrategyConfiguration,
    MaxPool2dConfiguration,
    ShardingStrategy,
)

# The L1 plan (L1 input shards, L1 activations, unsliced convs) runs on an 8x8 core range at the
# grid's origin; a grid that does not hold it runs from DRAM instead.
L1_PLAN_GRID_SIZE = 8


def reduced_grid(device) -> bool:
    """Whether ``device``'s grid does not hold the L1 plan's 8x8 core range."""
    if device is None:
        raise ValueError("A device is required to choose the UNet memory plan")
    grid = device.compute_with_storage_grid_size()
    return grid.x < L1_PLAN_GRID_SIZE or grid.y < L1_PLAN_GRID_SIZE


@dataclass
class UpconvConfiguration:
    input_height: int
    input_width: int
    in_channels: int
    out_channels: int
    batch_size: int
    kernel_size: Tuple[int, int] = (2, 2)
    stride: Tuple[int, int] = (2, 2)
    padding: Tuple[int, int] = (0, 0)
    weight: ttnn.Tensor = None
    bias: ttnn.Tensor = None


@dataclass
class TtUNetLayerConfigs:
    l1_input_memory_config: ttnn.MemoryConfig

    encoder1_conv1: Conv2dConfiguration
    encoder1_conv2: Conv2dConfiguration
    encoder1_pool: MaxPool2dConfiguration

    encoder2_conv1: Conv2dConfiguration
    encoder2_conv2: Conv2dConfiguration
    encoder2_pool: MaxPool2dConfiguration

    encoder3_conv1: Conv2dConfiguration
    encoder3_conv2: Conv2dConfiguration
    encoder3_pool: MaxPool2dConfiguration

    encoder4_conv1: Conv2dConfiguration
    encoder4_conv2: Conv2dConfiguration
    encoder4_pool: MaxPool2dConfiguration

    bottleneck_conv1: Conv2dConfiguration
    bottleneck_conv2: Conv2dConfiguration

    decoder4_conv1: Conv2dConfiguration
    decoder4_conv2: Conv2dConfiguration
    upconv4: UpconvConfiguration

    decoder3_conv1: Conv2dConfiguration
    decoder3_conv2: Conv2dConfiguration
    upconv3: UpconvConfiguration

    decoder2_conv1: Conv2dConfiguration
    decoder2_conv2: Conv2dConfiguration
    upconv2: UpconvConfiguration

    decoder1_conv1: Conv2dConfiguration
    decoder1_conv2: Conv2dConfiguration
    upconv1: UpconvConfiguration

    final_conv: Conv2dConfiguration


class TtUNetConfigBuilder:
    def __init__(
        self,
        parameters: Dict,
        in_channels: int = 3,
        out_channels: int = 1,
        input_height: int = 480,
        input_width: int = 640,
        batch_size: int = 1,
        init_features: int = 32,
        device=None,
    ):
        self.parameters = parameters
        self.reduced_grid = reduced_grid(device)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_height = input_height
        self.input_width = input_width
        self.batch_size = batch_size
        self.features = init_features
        # Below the full depth the untrained decoder amplifies the LoFi error of encoders 1-3 until
        # the output misses the reference, so those encoders run at HiFi2 there.
        self.encoder_math_fidelity = (
            ttnn.MathFidelity.HiFi2 if num_levels_from_env() < NUM_LEVELS else ttnn.MathFidelity.LoFi
        )

        l1_input_core_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(L1_PLAN_GRID_SIZE - 1, L1_PLAN_GRID_SIZE - 1)),
            }
        )
        l1_input_shard_shape = (in_channels, input_height * input_width // l1_input_core_grid.num_cores())
        self.l1_input_shard_spec = ttnn.ShardSpec(
            l1_input_core_grid, l1_input_shard_shape, ttnn.ShardOrientation.ROW_MAJOR
        )

    def build_configs(self) -> TtUNetLayerConfigs:
        return TtUNetLayerConfigs(
            # Input memory configurations
            l1_input_memory_config=(
                ttnn.DRAM_MEMORY_CONFIG
                if self.reduced_grid
                else ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, self.l1_input_shard_spec
                )
            ),
            # Encoder 1
            encoder1_conv1=self._create_conv_config_from_params(
                self.input_height,
                self.input_width,
                self.in_channels,
                self.features,
                self.parameters["encoder1"][0],
                math_fidelity=self.encoder_math_fidelity,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=15 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder1_conv2=self._create_conv_config_from_params(
                self.input_height,
                self.input_width,
                self.features,
                self.features,
                self.parameters["encoder1"][1],
                math_fidelity=self.encoder_math_fidelity,
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=6 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder1_pool=self._create_pool_config(self.input_height, self.input_width, self.features),
            # Encoder 2
            encoder2_conv1=self._create_conv_config_from_params(
                self.input_height // 2,
                self.input_width // 2,
                self.features,
                self.features * 2,
                self.parameters["encoder2"][0],
                math_fidelity=self.encoder_math_fidelity,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder2_conv2=self._create_conv_config_from_params(
                self.input_height // 2,
                self.input_width // 2,
                self.features * 2,
                self.features * 2,
                self.parameters["encoder2"][1],
                math_fidelity=self.encoder_math_fidelity,
                deallocate_activation=False,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder2_pool=self._create_pool_config(self.input_height // 2, self.input_width // 2, self.features * 2),
            # Encoder 3
            encoder3_conv1=self._create_conv_config_from_params(
                self.input_height // 4,
                self.input_width // 4,
                self.features * 2,
                self.features * 4,
                self.parameters["encoder3"][0],
                math_fidelity=self.encoder_math_fidelity,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder3_conv2=self._create_conv_config_from_params(
                self.input_height // 4,
                self.input_width // 4,
                self.features * 4,
                self.features * 4,
                self.parameters["encoder3"][1],
                math_fidelity=self.encoder_math_fidelity,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder3_pool=self._create_pool_config(self.input_height // 4, self.input_width // 4, self.features * 4),
            # Encoder 4
            encoder4_conv1=self._create_conv_config_from_params(
                self.input_height // 8,
                self.input_width // 8,
                self.features * 4,
                self.features * 8,
                self.parameters["encoder4"][0],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=3 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder4_conv2=self._create_conv_config_from_params(
                self.input_height // 8,
                self.input_width // 8,
                self.features * 8,
                self.features * 8,
                self.parameters["encoder4"][1],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=3 * 32),
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
            ),
            encoder4_pool=self._create_pool_config(self.input_height // 8, self.input_width // 8, self.features * 8),
            # Bottleneck
            bottleneck_conv1=self._create_conv_config_from_params(
                self.input_height // 16,
                self.input_width // 16,
                self.features * 8,
                self.features * 16,
                self.parameters["bottleneck"][0],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=32),
            ),
            bottleneck_conv2=self._create_conv_config_from_params(
                self.input_height // 16,
                self.input_width // 16,
                self.features * 16,
                self.features * 16,
                self.parameters["bottleneck"][1],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=32),
            ),
            # Decoder 4
            decoder4_conv1=self._create_conv_config_from_params(
                self.input_height // 8,
                self.input_width // 8,
                self.features * 16,
                self.features * 8,  # After concat: features*8 + features*8
                self.parameters["decoder4"][0],
                sharding_strategy=AutoShardedStrategyConfiguration(),
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
            ),
            decoder4_conv2=self._create_conv_config_from_params(
                self.input_height // 8,
                self.input_width // 8,
                self.features * 8,
                self.features * 8,
                self.parameters["decoder4"][1],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=3 * 32),
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
            ),
            # Decoder 3
            decoder3_conv1=self._create_conv_config_from_params(
                self.input_height // 4,
                self.input_width // 4,
                self.features * 8,
                self.features * 4,  # After concat: features*4 + features*4
                self.parameters["decoder3"][0],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=3 * 32),
            ),
            decoder3_conv2=self._create_conv_config_from_params(
                self.input_height // 4,
                self.input_width // 4,
                self.features * 4,
                self.features * 4,
                self.parameters["decoder3"][1],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=5 * 32),
            ),
            # Decoder 2
            decoder2_conv1=self._create_conv_config_from_params(
                self.input_height // 2,
                self.input_width // 2,
                self.features * 4,
                self.features * 2,  # After concat: features*2 + features*2
                self.parameters["decoder2"][0],
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
            ),
            decoder2_conv2=self._create_conv_config_from_params(
                self.input_height // 2,
                self.input_width // 2,
                self.features * 2,
                self.features * 2,
                self.parameters["decoder2"][1],
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
            ),
            # Decoder 1
            decoder1_conv1=self._create_conv_config_from_params(
                self.input_height,
                self.input_width,
                self.features * 2,
                self.features,  # After concat: features + features
                self.parameters["decoder1"][0],
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
                fp32_dest_acc_en=False,
                packer_l1_acc=False,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=10 * 32),
            ),
            decoder1_conv2=self._create_conv_config_from_params(
                self.input_height,
                self.input_width,
                self.features,
                self.features,
                self.parameters["decoder1"][1],
                activation_dtype=ttnn.bfloat8_b,
                output_dtype=ttnn.bfloat8_b,
                fp32_dest_acc_en=False,
                packer_l1_acc=False,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=10 * 32),
            ),
            # Final convolution
            final_conv=self._create_conv_config_from_params(
                self.input_height,
                self.input_width,
                self.features,
                self.out_channels,
                self.parameters["conv"],
                kernel_size=(1, 1),
                padding=(0, 0),
                weights_dtype=ttnn.bfloat16,
                math_fidelity=ttnn.MathFidelity.HiFi2,
                activation=None,  # No activation for final layer
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=6 * 32),
            ),
            # Transpose convolution configurations from preprocessed parameters
            upconv4=self._create_upconv_config(
                self.input_height // 16,
                self.input_width // 16,
                self.features * 16,
                self.features * 8,
                self.parameters["upconv4"]["weight"],
                self.parameters["upconv4"]["bias"],
            ),
            upconv3=self._create_upconv_config(
                self.input_height // 8,
                self.input_width // 8,
                self.features * 8,
                self.features * 4,
                self.parameters["upconv3"]["weight"],
                self.parameters["upconv3"]["bias"],
            ),
            upconv2=self._create_upconv_config(
                self.input_height // 4,
                self.input_width // 4,
                self.features * 4,
                self.features * 2,
                self.parameters["upconv2"]["weight"],
                self.parameters["upconv2"]["bias"],
            ),
            upconv1=self._create_upconv_config(
                self.input_height // 2,
                self.input_width // 2,
                self.features * 2,
                self.features,
                self.parameters["upconv1"]["weight"],
                self.parameters["upconv1"]["bias"],
            ),
        )

    def _create_conv_config_from_params(
        self,
        input_height: int,
        input_width: int,
        in_channels: int,
        out_channels: int,
        parameters: Dict,
        kernel_size: Tuple[int, int] = (3, 3),
        padding: Tuple[int, int] = (1, 1),
        activation: Optional[ttnn.UnaryWithParam] = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
        deallocate_activation: bool = True,
        sharding_strategy: ShardingStrategy = HeightShardedStrategyConfiguration(act_block_h_override=32),
        activation_dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        output_dtype=ttnn.bfloat16,
        math_fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
        enable_weights_double_buffer=False,
        enable_act_double_buffer=False,
    ) -> Conv2dConfiguration:
        """Create a Conv2dConfiguration from preprocessed parameters dict containing weight and bias"""
        slice_strategy = L1FullSliceStrategyConfiguration()
        config_tensors_in_dram = False
        if self.reduced_grid:
            # A reduced grid's L1 holds no whole activation: the conv reads and writes DRAM in the
            # height slices conv2d chooses, with conv2d's own block height, and its config tensors
            # go to DRAM since L1_SMALL holds only a few banks there.
            sharding_strategy = HeightShardedStrategyConfiguration()
            slice_strategy = HeightSliceStrategyConfiguration()
            config_tensors_in_dram = True
            enable_weights_double_buffer = False
            enable_act_double_buffer = False
        return Conv2dConfiguration(
            input_height=input_height,
            input_width=input_width,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=self.batch_size,
            kernel_size=kernel_size,
            padding=padding,
            weight=parameters["weight"],
            bias=parameters["bias"],
            activation=activation,
            deallocate_activation=deallocate_activation,
            sharding_strategy=sharding_strategy,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            weights_dtype=weights_dtype,
            enable_weights_double_buffer=enable_weights_double_buffer,
            enable_act_double_buffer=enable_act_double_buffer,
            math_fidelity=math_fidelity,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=packer_l1_acc,
            slice_strategy=slice_strategy,
            config_tensors_in_dram=config_tensors_in_dram,
            output_layout=ttnn.TILE_LAYOUT,
        )

    def _create_pool_config(self, input_height: int, input_width: int, channels: int) -> MaxPool2dConfiguration:
        return MaxPool2dConfiguration(
            input_height=input_height,
            input_width=input_width,
            channels=channels,
            batch_size=self.batch_size,
            kernel_size=(2, 2),
            stride=(2, 2),
        )

    def _create_upconv_config(
        self,
        input_height: int,
        input_width: int,
        in_channels: int,
        out_channels: int,
        weight: ttnn.Tensor,
        bias: ttnn.Tensor,
    ) -> UpconvConfiguration:
        """Create an UpconvConfiguration from parameters"""
        return UpconvConfiguration(
            input_height=input_height,
            input_width=input_width,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=self.batch_size,
            weight=weight,
            bias=bias,
            kernel_size=(2, 2),
            stride=(2, 2),
            padding=(0, 0),
        )


def create_unet_configs_from_parameters(
    parameters: Dict,
    in_channels: int = 3,
    out_channels: int = 1,
    init_features: int = 32,
    input_height: int = 480,
    input_width: int = 640,
    batch_size: int = 1,
    device=None,
) -> TtUNetLayerConfigs:
    """
    Create Vanilla UNet configuration object given weights and input tensor dimensions
    """
    builder = TtUNetConfigBuilder(
        parameters=parameters,
        in_channels=in_channels,
        out_channels=out_channels,
        init_features=init_features,
        input_height=input_height,
        input_width=input_width,
        batch_size=batch_size,
        device=device,
    )

    return builder.build_configs()
