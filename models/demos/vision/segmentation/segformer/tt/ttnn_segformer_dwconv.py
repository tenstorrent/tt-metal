# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import TILE_SIZE, Conv, replica_to_torch

# Depthwise convs with at least this many channels are block-sharded; narrower ones are height-sharded.
BLOCK_SHARD_MIN_CHANNELS = 512
# Block-sharded depthwise convs with at least this many channels take 32-row activation blocks, to fit in L1.
SMALL_ACT_BLOCK_MIN_CHANNELS = 1024
# In the DRAM plan a depthwise conv runs on pieces of at most this many channels: on a reduced grid its weights for
# all of its channels would not fit on the few cores, and B5's 160x160 map at 640x640 needs pieces of 128 there. On
# the full grid pieces of 128 are faster than pieces of 256 too.
REDUCED_GRID_MAX_CHANNELS = 128


class TtSegformerDWConv:
    def __init__(self, parameters, dim, *, dram_plan, activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU)):
        super().__init__()
        self.parameters = parameters["dwconv"]
        self.activation = activation
        self.dram_plan = dram_plan
        self.dwconv = Conv(
            [1, 1, 1, 1],
            parameters=self.parameters,
            dram_plan=dram_plan,
            groups=dim,
            height_sharding=dim < BLOCK_SHARD_MIN_CHANNELS,
            act_block_h=32 if dim >= SMALL_ACT_BLOCK_MIN_CHANNELS else None,
            dtype=ttnn.bfloat8_b,
            activation=activation,
            reshard=True,
        )
        self.dim = dim
        self.piece_convs = None

    def _make_piece_convs(self):
        """Height-sharded depthwise convs on the widest equal pieces of the channels, of whole tiles, that are at
        most REDUCED_GRID_MAX_CHANNELS wide. Each channel of a depthwise conv depends on its own input channel only."""
        piece = next(
            width
            for width in range(min(self.dim, REDUCED_GRID_MAX_CHANNELS), TILE_SIZE - 1, -TILE_SIZE)
            if self.dim % width == 0
        )
        weight = replica_to_torch(self.parameters["weight"])
        bias = replica_to_torch(self.parameters["bias"])
        return [
            (
                start,
                start + piece,
                Conv(
                    [1, 1, 1, 1],
                    parameters={
                        "weight": ttnn.from_torch(weight[start : start + piece], dtype=ttnn.bfloat16),
                        "bias": ttnn.from_torch(bias[..., start : start + piece], dtype=ttnn.bfloat16),
                    },
                    dram_plan=self.dram_plan,
                    groups=piece,
                    dtype=ttnn.bfloat8_b,
                    activation=self.activation,
                    reshard=True,
                ),
            )
            for start in range(0, self.dim, piece)
        ]

    def __call__(
        self,
        device,
        hidden_states: ttnn.Tensor,
        height: int,
        width: int,
    ):
        batch_size, num_channels = hidden_states.shape[0], hidden_states.shape[-1]
        # A tiled tensor reshapes to rows of width tokens only when they fill whole tiles.
        if width % TILE_SIZE:
            hidden_states = ttnn.to_layout(hidden_states, ttnn.ROW_MAJOR_LAYOUT)
        hidden_states = ttnn.reshape(hidden_states, (batch_size, height, width, num_channels))

        if not self.dram_plan or num_channels <= REDUCED_GRID_MAX_CHANNELS:
            return self.dwconv(device, hidden_states)

        if self.piece_convs is None:
            self.piece_convs = self._make_piece_convs()
        outputs = []
        for start, end, conv in self.piece_convs:
            piece = ttnn.slice(hidden_states, [0, 0, 0, start], [batch_size, height, width, end])
            output, out_height, out_width = conv(device, piece)
            outputs.append(output)
        ttnn.deallocate(hidden_states)
        hidden_states = ttnn.concat(outputs, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for output in outputs:
            ttnn.deallocate(output)
        return hidden_states, out_height, out_width
