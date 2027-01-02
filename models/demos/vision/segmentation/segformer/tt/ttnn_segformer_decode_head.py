# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import (
    FULL_PLAN_MIN_CORES,
    TILE_SIZE,
    Conv,
    activation_memory_config,
    fits_in_l1,
    largest_divisor_at_most,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_mlp import TtSegformerMLP
from tt_py_test_utils_common.ttnn_utility_functions import get_shard_grid_from_num_cores

# Bilinear upsample takes its channels in multiples of a tile's width.
CHANNEL_ALIGNMENT = 32


def torch_to_ttnn(input, device, layout=ttnn.TILE_LAYOUT):
    input = ttnn.from_torch(input, ttnn.bfloat8_b)
    input = ttnn.to_layout(input, layout)
    input = ttnn.to_device(input, device)
    return input


def ttnn_to_torch(input):
    input = ttnn.to_layout(input, ttnn.ROW_MAJOR_LAYOUT)
    input = ttnn.from_device(input)
    input = ttnn.to_torch(input)
    return input


class TtSegformerDecodeHead:
    def __init__(self, config, parameters, *, dram_plan):
        super().__init__()
        self.dram_plan = dram_plan
        # linear layers which will unify the channel dimension of each of the encoder blocks to the same config.decoder_hidden_size
        mlps = []
        for i in range(config.num_encoder_blocks):
            mlp = TtSegformerMLP(dram_plan=dram_plan)
            mlps.append(mlp)
        self.linear_c = mlps

        self.linear_fuse = Conv(
            [1, 1, 0, 0],
            parameters=parameters["linear_fuse"],
            dram_plan=dram_plan,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            deallocate=False,
        )

        self.classifier = Conv(
            [1, 1, 0, 0],
            parameters=parameters["classifier"],
            dram_plan=dram_plan,
        )

        self.config = config

    @staticmethod
    def _upsample_from_dram(device, encoder_hidden_state, scale, out_size):
        """The row-major map in DRAM upsampled by scale, as DRAM pieces of its channels.

        Bilinear upsample writes its output sharded in L1, so each piece holds as many channels as fit there.
        """
        if scale == 1:
            return [encoder_hidden_state]
        grid = device.compute_with_storage_grid_size()
        batch_size, height, width, channels = encoder_hidden_state.shape
        piece = CHANNEL_ALIGNMENT
        for candidate in range(channels, CHANNEL_ALIGNMENT - 1, -CHANNEL_ALIGNMENT):
            if channels % candidate == 0 and fits_in_l1(
                device, batch_size * out_size * out_size * candidate * 2 // (grid.x * grid.y)
            ):
                piece = candidate
                break
        pieces = []
        for start in range(0, channels, piece):
            channel_slice = ttnn.slice(
                encoder_hidden_state, [0, 0, 0, start], [batch_size, height, width, start + piece]
            )
            pieces.append(
                ttnn.upsample(
                    channel_slice,
                    scale_factor=(scale, scale),
                    mode="bilinear",
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            ttnn.deallocate(channel_slice)
        ttnn.deallocate(encoder_hidden_state)
        return pieces

    def __call__(self, device, encoder_hidden_states: ttnn.bfloat8_b, parameters) -> ttnn.Tensor:
        batch_size = encoder_hidden_states[-1].shape[0]
        # Every stage's map is upsampled to the first stage's size.
        out_size = int(math.sqrt(encoder_hidden_states[0].shape[-2]))
        memory_config = activation_memory_config(self.dram_plan)

        stage_maps = []
        for index, (encoder_hidden_state, mlp) in enumerate(zip(encoder_hidden_states, self.linear_c)):
            height = width = int(math.sqrt(encoder_hidden_state.shape[-2]))
            encoder_hidden_state = mlp(device, encoder_hidden_state, parameters=parameters["linear_c"][index])
            # A tiled tensor reshapes to rows of width tokens only when they fill whole tiles.
            if width % TILE_SIZE:
                encoder_hidden_state = ttnn.to_layout(encoder_hidden_state, layout=ttnn.ROW_MAJOR_LAYOUT)
            encoder_hidden_state = ttnn.reshape(encoder_hidden_state, (batch_size, height, width, -1))
            encoder_hidden_state = ttnn.to_layout(encoder_hidden_state, layout=ttnn.ROW_MAJOR_LAYOUT)
            scale = out_size // width
            if self.dram_plan:
                stage_maps.append(self._upsample_from_dram(device, encoder_hidden_state, scale, out_size))
                continue

            rows = batch_size * height * width
            ncores = largest_divisor_at_most(rows, FULL_PLAN_MIN_CORES)
            shard_spec = ttnn.ShardSpec(
                get_shard_grid_from_num_cores(ncores, device),
                (rows // ncores, encoder_hidden_state.shape[3]),
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            input_memory_config = ttnn.MemoryConfig(
                ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
            )
            encoder_hidden_state = ttnn.to_memory_config(encoder_hidden_state, memory_config=input_memory_config)

            encoder_hidden_state = ttnn.upsample(encoder_hidden_state, scale_factor=(scale, scale), mode="bilinear")

            encoder_hidden_state_to_concat = ttnn.to_memory_config(
                encoder_hidden_state, memory_config, dtype=ttnn.bfloat16
            )
            ttnn.deallocate(encoder_hidden_state)
            stage_maps.append([encoder_hidden_state_to_concat])

        maps = [stage_map for stage in stage_maps[::-1] for stage_map in stage]
        concated_tensor = ttnn.concat(maps, dim=3, memory_config=memory_config)
        for stage_map in maps:
            ttnn.deallocate(stage_map)

        concated_tensor_tile = ttnn.to_layout(
            concated_tensor, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(concated_tensor)

        hidden_states, __, __ = self.linear_fuse(device, concated_tensor_tile)
        logits, __, __ = self.classifier(device, hidden_states)

        return logits
