# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import torch

import ttnn


def largest_divisor_at_most(n, limit):
    """Largest divisor of n that is at most limit."""
    for d in range(min(n, limit), 0, -1):
        if n % d == 0:
            return d
    return 1


TILE_SIZE = 32
# The sharded plan (each activation's L1 shards, the decoder's one-shot L1 upsample and unsliced convs) is sized for
# a full Wormhole or Blackhole grid. On a grid with fewer cores the model keeps its activations interleaved in DRAM.
FULL_PLAN_MIN_CORES = 64
# The sharded plan spreads an activation over at most 8 rows and 8 columns of cores, the grid it was tuned on: a
# larger grid keeps its shard shapes, a smaller one takes fewer cores.
PLAN_GRID_SIDE = 8
# Attention inputs with at least this many channels are block-sharded; narrower ones are height-sharded.
ATTENTION_BLOCK_SHARD_MIN_CHANNELS = 128
# The sharded plan is sized for B0's channels: a wider encoder stage or decoder keeps its activations in DRAM.
L1_PLAN_MAX_CHANNELS = 256


def replica_to_torch(tensor):
    """tensor as a torch tensor; a tensor replicated over a mesh gives its first copy."""
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def reduced_grid(device):
    """Whether device's grid has fewer cores than the sharded plan is sized for."""
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y < FULL_PLAN_MIN_CORES


def uses_dram_plan(device, config):
    """Whether the model of config keeps its activations interleaved in DRAM on device rather than in the sharded L1
    plan: on a reduced grid, or when its channels are wider than the plan is sized for. The model takes it as its
    dram_plan."""
    widest = max(*config.hidden_sizes, config.decoder_hidden_size)
    return reduced_grid(device) or widest > L1_PLAN_MAX_CHANNELS


def fits_in_l1(device, shard_bytes):
    """Whether a core's shard takes at most a quarter of its L1, leaving room for the op's other buffers."""
    return shard_bytes <= ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank // 4


def activation_memory_config(dram_plan):
    """Where interleaved activations live: L1 in the sharded plan, DRAM in the DRAM plan."""
    return ttnn.DRAM_MEMORY_CONFIG if dram_plan else ttnn.L1_MEMORY_CONFIG


def row_and_column_tiles(shape):
    """Tile rows (all dimensions but the last) and tile columns (the last) of a tensor of shape."""
    rows = 1
    for dim in list(shape)[:-1]:
        rows *= dim
    return rows // TILE_SIZE, shape[-1] // TILE_SIZE


def activation_core_grid(device, shape, block, max_x=PLAN_GRID_SIDE):
    """CoreGrid of an activation of shape sharded HEIGHT or, with block, BLOCK.

    Up to 8 rows of cores take an equal number of its tile rows. With block, up to max_x columns of cores take an
    equal number of its tile columns; without, up to max_x columns split each core row's tile rows again. In the
    DRAM plan it is the grid an interleaved matmul runs on.
    """
    grid = device.compute_with_storage_grid_size()
    row_tiles, column_tiles = row_and_column_tiles(shape)
    y = largest_divisor_at_most(row_tiles, min(PLAN_GRID_SIDE, grid.y))
    x = largest_divisor_at_most(column_tiles if block else row_tiles // y, min(max_x, grid.x))
    return ttnn.CoreGrid(y=y, x=x)


def rectangle_core_grid(device, tiles, max_cores):
    """CoreGrid of the most cores, at most max_cores, that take an equal number of tiles each, with as many rows of
    the device's grid as divide them."""
    grid = device.compute_with_storage_grid_size()
    for cores in range(min(tiles, max_cores, grid.x * grid.y), 0, -1):
        if tiles % cores:
            continue
        for y in range(min(cores, grid.y), 0, -1):
            if cores % y == 0 and cores // y <= grid.x:
                return ttnn.CoreGrid(y=y, x=cores // y)
    return ttnn.CoreGrid(y=1, x=1)


def shard_strategy(block):
    return ttnn.ShardStrategy.BLOCK if block else ttnn.ShardStrategy.HEIGHT


def to_sharded(tensor, core_grid, block, dram_plan, dtype=None):
    """tensor sharded over core_grid, BLOCK or HEIGHT; in the DRAM plan, interleaved in DRAM instead."""
    if dram_plan:
        return ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG, dtype=dtype)
    memory_config = ttnn.create_sharded_memory_config(
        tensor.shape, core_grid=core_grid, strategy=shard_strategy(block), orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    return ttnn.to_memory_config(tensor, memory_config=memory_config, dtype=dtype)


def sharded_output_memory_config(block, dram_plan):
    """Memory config of a matmul's output on to_sharded's input: sharded like it, or in DRAM in the DRAM plan."""
    if dram_plan:
        return ttnn.DRAM_MEMORY_CONFIG
    return ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG if block else ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG


def plan_core_grid(device):
    """The device's grid, at most 8 by 8 cores: the grid of the plan's interleaved matmuls."""
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreGrid(y=min(PLAN_GRID_SIDE, grid.y), x=min(PLAN_GRID_SIDE, grid.x))


def interleaved_linear_compute_config(device):
    """Compute config of the decoder's interleaved linears. Without packer L1 accumulation a matmul whose inner
    dimension takes more than one block rounds its partial sums through its block-float output; with it they add up
    in bfloat16."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, packer_l1_acc=True
    )


def conv_slice_config(dram_plan):
    """Unsliced in L1 in the sharded plan; in the DRAM plan, from DRAM in the height slices conv2d chooses."""
    if dram_plan:
        return ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=0)
    return ttnn.Conv2dL1FullSliceConfig


class Conv:
    def __init__(
        self,
        conv_params,
        parameters,
        *,
        dram_plan,
        act_block_h=None,
        reshard=False,
        deallocate=True,
        height_sharding=True,
        activation=None,
        groups=1,
        dtype=ttnn.bfloat8_b,
        output_layout=ttnn.TILE_LAYOUT,
    ) -> None:
        self.weights = parameters["weight"]
        self.bias = parameters["bias"]

        self.kernel_size = (self.weights.shape[2], self.weights.shape[3])
        self.conv_params = conv_params
        self.out_channels = self.weights.shape[0]
        self.act_block_h = act_block_h
        self.reshard = reshard
        self.deallocate = deallocate
        self.activation = activation
        self.groups = groups
        self.dtype = dtype
        self.dram_plan = dram_plan
        self.shard_layout = (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED if height_sharding else ttnn.TensorMemoryLayout.BLOCK_SHARDED
        )
        self.output_layout = output_layout
        # The 1x1 conv's weights as a linear's, made on the DRAM plan's first call.
        self.linear_weight = None
        self.linear_bias = None
        # The convs on pieces of the output channels, made on the DRAM plan's first call when the weights do not fit.
        self.piece_convs = None
        # Bytes of the bfloat16 weights, of shape (out, in / groups, kernel height, kernel width).
        self.weight_bytes = math.prod(self.weights.shape) * 2

    def _shard_layout(self):
        """The configured sharding; in the DRAM plan a block-sharded conv shards its DRAM slices by width, as each
        of a reduced grid's few cores could not hold all of their channels."""
        if self.dram_plan and self.shard_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
            return ttnn.TensorMemoryLayout.WIDTH_SHARDED
        return self.shard_layout

    def _make_piece_convs(self, device):
        """Height-sharded convs on the widest equal pieces of the output channels, of whole tiles, whose weights fit
        in a core's L1. Each output channel depends on its own weights only."""
        piece = next(
            (
                width
                for width in range(self.out_channels - TILE_SIZE, TILE_SIZE - 1, -TILE_SIZE)
                if self.out_channels % width == 0 and fits_in_l1(device, width * self.weight_bytes // self.out_channels)
            ),
            TILE_SIZE,
        )
        weight = replica_to_torch(self.weights)
        bias = replica_to_torch(self.bias)
        return [
            Conv(
                self.conv_params,
                {
                    "weight": ttnn.from_torch(weight[start : start + piece], dtype=ttnn.bfloat16),
                    "bias": ttnn.from_torch(bias[..., start : start + piece], dtype=ttnn.bfloat16),
                },
                dram_plan=True,
                act_block_h=self.act_block_h,
                deallocate=False,
                activation=self.activation,
                dtype=self.dtype,
                output_layout=self.output_layout,
            )
            for start in range(0, self.out_channels, piece)
        ]

    def _in_pieces(self, device, input_tensor):
        """The conv as convs on pieces of its output channels, concatenated in DRAM."""
        if self.piece_convs is None:
            self.piece_convs = self._make_piece_convs(device)
        outputs = []
        for conv in self.piece_convs:
            output, out_height, out_width = conv(device, input_tensor)
            outputs.append(output)
        if self.deallocate:
            ttnn.deallocate(input_tensor)
        output_tensor = ttnn.concat(outputs, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for output in outputs:
            ttnn.deallocate(output)
        return output_tensor, out_height, out_width

    def _is_pointwise(self):
        return self.kernel_size == (1, 1) and self.conv_params == [1, 1, 0, 0] and self.groups == 1

    def _pointwise_from_dram(self, device, input_tensor):
        """The 1x1 conv as a linear on the DRAM input. conv2d runs a 1x1 conv as a matmul on its whole input in L1,
        which does not fit in the DRAM plan."""
        if self.linear_weight is None:
            weight = replica_to_torch(self.weights).reshape(self.out_channels, -1)
            self.linear_weight = ttnn.from_torch(
                weight.T.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            self.linear_bias = ttnn.from_torch(
                replica_to_torch(self.bias).reshape(1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
        batch_size, height, width = input_tensor.shape[0], input_tensor.shape[1], input_tensor.shape[2]
        tiled_input = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT)
        output_tensor = ttnn.linear(
            tiled_input,
            self.linear_weight,
            bias=self.linear_bias,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            core_grid=plan_core_grid(device),
            dtype=self.dtype,
            activation=self.activation,
            compute_kernel_config=interleaved_linear_compute_config(device),
        )
        if self.deallocate:
            ttnn.deallocate(tiled_input)
            if input_tensor.layout != ttnn.TILE_LAYOUT:
                ttnn.deallocate(input_tensor)
        output_tensor = ttnn.reshape(output_tensor, (1, 1, batch_size * height * width, self.out_channels))
        return output_tensor, height, width

    def __call__(self, device, input_tensor):
        if self.dram_plan and self._is_pointwise():
            return self._pointwise_from_dram(device, input_tensor)
        # DRAM slicing reads its input from DRAM.
        if self.dram_plan and input_tensor.memory_config().buffer_type != ttnn.BufferType.DRAM:
            dram_input = ttnn.to_memory_config(input_tensor, ttnn.DRAM_MEMORY_CONFIG)
            if self.deallocate:
                ttnn.deallocate(input_tensor)
            input_tensor = dram_input
        # A height-sharded conv holds all of its weights on every core: a conv of more than a tile of output channels
        # whose weights do not fit runs in pieces.
        if (
            self.dram_plan
            and self.groups == 1
            and self.out_channels > TILE_SIZE
            and not fits_in_l1(device, self.weight_bytes)
        ):
            return self._in_pieces(device, input_tensor)
        conv_config = ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            activation=self.activation,
            shard_layout=self._shard_layout(),
            reshard_if_not_optimal=self.reshard,
            deallocate_activation=self.deallocate,
            reallocate_halo_output=True,
            enable_act_double_buffer=True,
            enable_weights_double_buffer=True,
            output_layout=self.output_layout,
            # conv2d folds a conv whose stride is its kernel into a matmul on its whole input in L1, which does not
            # fit in the DRAM plan; unfolded, it slices its input.
            enable_kernel_stride_folding=False if self.dram_plan else None,
        )
        compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        if self.act_block_h is not None:
            conv_config.act_block_h_override = self.act_block_h

        conv_kwargs = {
            "in_channels": input_tensor.shape[3],
            "out_channels": self.out_channels,
            "batch_size": input_tensor.shape[0],
            "input_height": input_tensor.shape[1],
            "input_width": input_tensor.shape[2],
            "kernel_size": self.kernel_size,
            "stride": (self.conv_params[0], self.conv_params[1]),
            "padding": (self.conv_params[2], self.conv_params[3]),
            "dilation": (1, 1),
            "groups": self.groups,
            "device": device,
            "conv_config": conv_config,
            "slice_config": conv_slice_config(self.dram_plan),
        }

        if not ttnn.is_tensor_storage_on_device(self.weights):
            self.weights = ttnn.prepare_conv_weights(
                weight_tensor=self.weights,
                weights_format="OIHW",
                input_memory_config=input_tensor.memory_config(),
                input_layout=input_tensor.get_layout(),
                has_bias=True,
                **conv_kwargs,
                input_dtype=self.dtype,
            )
            self.bias = ttnn.prepare_conv_bias(
                bias_tensor=self.bias,
                input_memory_config=input_tensor.memory_config(),
                input_layout=input_tensor.get_layout(),
                **conv_kwargs,
                input_dtype=self.dtype,
            )
            self.weights = ttnn.to_device(self.weights, device)
            self.bias = ttnn.to_device(self.bias, device)

        [output_tensor, [_out_height, _out_width]] = ttnn.conv2d(
            input_tensor=input_tensor,
            weight_tensor=self.weights,
            bias_tensor=self.bias,
            **conv_kwargs,
            compute_config=compute_config,
            return_output_dim=True,
            return_weights_and_bias=False,
            dtype=self.dtype,
        )

        return output_tensor, _out_height, _out_width


def preprocess_layernorm_parameter(parameter, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    parameter = parameter.reshape((1, -1))
    parameter = ttnn.from_torch(parameter, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return parameter


def preprocess_linear_weight(weight, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    weight = weight.T.contiguous()
    weight = ttnn.from_torch(weight, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return weight


def preprocess_linear_bias(bias, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    bias = bias.reshape((1, -1))
    bias = ttnn.from_torch(bias, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return bias


def fold_batch_norm2d_into_conv2d(conv, bn):
    if not bn.track_running_stats:
        raise RuntimeError("BatchNorm2d must have track_running_stats=True to be folded into Conv2d")
    weight = conv.weight.data
    running_mean = bn.running_mean
    running_var = bn.running_var.data
    eps = bn.eps
    scale = bn.weight.data
    shift = bn.bias.data
    weight = weight * (scale / torch.sqrt(running_var + eps))[:, None, None, None]
    bias = shift - running_mean * (scale / torch.sqrt(running_var + eps))
    bias = torch.reshape(bias, (1, 1, 1, -1))
    return weight, bias


def input_memory_config(device, shape):
    """Memory config of an NCHW row-major input: its N * C * H rows height-sharded in L1 over the largest number of
    the device's cores that divides them, W values per row; or DRAM when a core's shard does not fit in L1."""
    n, c, h, w = shape
    grid = device.compute_with_storage_grid_size()
    rows = n * c * h
    num_cores = largest_divisor_at_most(rows, grid.x * grid.y)
    if not fits_in_l1(device, rows // num_cores * w * 2):
        return ttnn.DRAM_MEMORY_CONFIG
    return ttnn.create_sharded_memory_config(
        (rows // num_cores, w),
        core_grid=ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
