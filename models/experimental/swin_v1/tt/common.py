# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import torch
import ttnn
from tt_py_test_utils_common.ttnn_utility_functions import get_shard_grid_from_num_cores
from models.experimental.swin_v1.common import SWIN_MATH_FIDELITY


class Conv:
    def __init__(
        self,
        conv_params,
        parameters,
        *,
        act_block_h=None,
        reshard=False,
        deallocate=True,
        height_sharding=True,
        activation=None,
        groups=1,
        dtype=ttnn.bfloat16,
        use_shallow_conv_variant=False,
        core_count=None,
        override_sharding_config=False,
    ) -> None:
        self.weights = parameters["weight"]
        self.bias = parameters["bias"]
        self.weights = ttnn.from_device(self.weights)
        self.bias = ttnn.from_device(self.bias)
        self.core_count = core_count
        self.override_sharding_config = override_sharding_config

        self.kernel_size = (self.weights.shape[2], self.weights.shape[3])
        self.conv_params = conv_params
        self.out_channels = self.weights.shape[0]
        self.act_block_h = act_block_h
        self.reshard = reshard
        self.deallocate = deallocate
        self.activation = activation
        self.groups = groups
        self.dtype = dtype
        self.shard_layout = (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED if height_sharding else ttnn.TensorMemoryLayout.BLOCK_SHARDED
        )
        self.use_shallow_conv_variant = (use_shallow_conv_variant,)

    def __call__(self, device, input_tensor):
        conv_config = ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            activation=self.activation,
            shard_layout=self.shard_layout,
            deallocate_activation=self.deallocate,
            enable_act_double_buffer=True,
            enable_weights_double_buffer=True,
        )

        compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=SWIN_MATH_FIDELITY,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
            math_approx_mode=True,
        )

        if self.core_count is not None:
            shard_grid = get_shard_grid_from_num_cores(self.core_count, device)

            conv_config.core_grid = shard_grid
            conv_config.override_sharding_config = True

        if self.override_sharding_config:
            self.override_sharding_config = True

        if self.act_block_h is not None:
            conv_config.act_block_h_override = self.act_block_h

        # Enabling kernel stride folding lands in to matmul where it fails because of
        # dimensionality mismatch. Disabling it to avoid the issue. Once #31313 is fixed, this can be re-enabled.
        conv_config.enable_kernel_stride_folding = False
        [output_tensor, [_out_height, _out_width], [self.weights, self.bias]] = ttnn.conv2d(
            input_tensor=input_tensor,
            weight_tensor=self.weights,
            bias_tensor=self.bias,
            in_channels=input_tensor.shape[3],
            out_channels=self.out_channels,
            device=device,
            kernel_size=self.kernel_size,
            stride=(self.conv_params[0], self.conv_params[1]),
            padding=(self.conv_params[2], self.conv_params[3]),
            batch_size=input_tensor.shape[0],
            input_height=input_tensor.shape[1],
            input_width=input_tensor.shape[2],
            conv_config=conv_config,
            compute_config=compute_config,
            groups=self.groups,
            return_output_dim=True,
            return_weights_and_bias=True,
            dtype=self.dtype,
        )

        output_tensor = ttnn.reshape(
            output_tensor, (input_tensor.shape[0], _out_height, _out_width, output_tensor.shape[3])
        )
        del _out_height, _out_width

        return output_tensor


def preprocess_attn_mask(input_shape, patch_size, window_size, shift_size, device, weights_mesh_mapper=None):
    """The attention masks of the shifted windows of each of the four stages, for an NCHW input of input_shape.

    A stage's mask is (1, windows, 1, tokens per window, tokens per window): 0 between tokens that came from the same
    part of the feature map before the shift, -100 between tokens that the shift brought together.
    """
    h, w = input_shape[2], input_shape[3]
    attention_h = ((h - (patch_size[0] - 1) - 1) // patch_size[0]) + 1
    attention_w = ((w - (patch_size[1] - 1) - 1) // patch_size[1]) + 1
    attn_mask_tuple = ()
    for _ in range(4):
        pad_r = (window_size[1] - attention_w % window_size[1]) % window_size[1]
        pad_b = (window_size[0] - attention_h % window_size[0]) % window_size[0]
        pad_H = attention_h + pad_b
        pad_W = attention_w + pad_r
        num_windows = (pad_H // window_size[0]) * (pad_W // window_size[1])

        attn_mask = torch.zeros((pad_H, pad_W))
        h_slices = (
            (0, -window_size[0]),
            (-window_size[0], -shift_size[0]),
            (-shift_size[0], None),
        )
        w_slices = (
            (0, -window_size[1]),
            (-window_size[1], -shift_size[1]),
            (-shift_size[1], None),
        )
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                attn_mask[h_slice[0] : h_slice[1], w_slice[0] : w_slice[1]] = count
                count += 1
        attn_mask = attn_mask.view(pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1])
        attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        attn_mask = attn_mask.unsqueeze(1).unsqueeze(0)
        attn_mask = ttnn.from_torch(attn_mask, device=device, layout=ttnn.TILE_LAYOUT, mesh_mapper=weights_mesh_mapper)
        attention_h = attention_h // 2
        attention_w = attention_w // 2

        attn_mask_tuple += (attn_mask,)

    return attn_mask_tuple


def matmul_compute_config():
    """Compute config of the model's matmuls, at SWIN_MATH_FIDELITY."""
    return ttnn.WormholeComputeKernelConfig(math_fidelity=SWIN_MATH_FIDELITY)


def largest_divisor_at_most(n, limit):
    """Largest divisor of ``n`` that is at most ``limit``."""
    for d in range(min(n, limit), 0, -1):
        if n % d == 0:
            return d
    return 1


def fits_in_l1(device, shard_bytes):
    """Whether a core's shard takes at most a quarter of its L1, leaving room for the op's other buffers."""
    return shard_bytes <= ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank // 4


def activation_memory_config(device, tokens, channels):
    """Memory config of the model's interleaved activations: L1 when the largest one fits, DRAM otherwise.

    The largest activation is the first stage's MLP hidden layer: ``tokens`` rows of 4 * ``channels`` bfloat16
    values, with the tokens counted over the padded windows. (The qkv output is 3 * ``channels`` wide with each
    49-token window padded to 64 rows, so it stays below that.) Interleaved, it spreads over every core's L1.
    """
    grid = device.compute_with_storage_grid_size()
    largest_activation_bytes = tokens * 4 * channels * 2
    if fits_in_l1(device, largest_activation_bytes // (grid.x * grid.y)):
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def model_memory_config(device, config, resolution):
    """The memory config TtSwinTransformer gives the activations of every stage at resolution: the first stage's
    activation_memory_config, with its tokens counted over the padded windows."""
    window = config.window_size
    rows = math.ceil(resolution[0] / config.patch_size / window) * window
    cols = math.ceil(resolution[1] / config.patch_size / window) * window
    return activation_memory_config(device, rows * cols, config.embed_dim)


def input_memory_config(device, shape):
    """Memory config of the NCHW row-major input image.

    The N * C * H rows are height-sharded over the largest number of cores that divides them, or the image goes to
    DRAM when a core's shard does not fit in L1.
    """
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


# Output tiles a matmul subblock may hold: the destination registers' bfloat16 capacity without fp32 accumulation.
MAX_SUBBLOCK_TILES = 8


def linear(
    device,
    input_tensor,
    weight,
    bias=None,
    *,
    activation=None,
    height_sharded=False,
    memory_config=ttnn.L1_MEMORY_CONFIG,
):
    """``ttnn.linear`` on the device's compute grid, with the result interleaved in ``memory_config``.

    With ``height_sharded`` the rows are split in whole tiles over the largest number of cores that divides them,
    and the matmul runs with a 1D program config, as long as a core's input and output rows fit in its L1.
    Otherwise ttnn picks the program config for the whole grid. ``activation`` is None or
    "gelu".
    """
    assert activation in (None, "gelu"), f"unsupported activation {activation}"
    grid = device.compute_with_storage_grid_size()
    compute_kernel_config = matmul_compute_config()

    channels = input_tensor.shape[-1]
    rows = input_tensor.volume() // channels
    # Tile layout pads the second-to-last dim to whole tiles, so only then are the logical rows the stored ones.
    if height_sharded and input_tensor.shape[-2] % ttnn.TILE_SIZE == 0:
        m_tiles = rows // ttnn.TILE_SIZE
        k_tiles = channels // ttnn.TILE_SIZE
        n_tiles = weight.shape[-1] // ttnn.TILE_SIZE
        num_cores = largest_divisor_at_most(m_tiles, grid.x * grid.y)
        per_core_m = m_tiles // num_cores
        if fits_in_l1(device, per_core_m * (k_tiles + n_tiles) * ttnn.tile_size(ttnn.bfloat16)):
            cores = ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)
            input_tensor = ttnn.to_memory_config(
                input_tensor,
                memory_config=ttnn.create_sharded_memory_config(
                    (per_core_m * ttnn.TILE_SIZE, channels),
                    core_grid=cores,
                    strategy=ttnn.ShardStrategy.HEIGHT,
                    orientation=ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                ),
                dtype=ttnn.bfloat16,
            )
            program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                in0_block_w=1,
                out_subblock_h=1,
                out_subblock_w=largest_divisor_at_most(n_tiles, MAX_SUBBLOCK_TILES),
                per_core_M=per_core_m,
                per_core_N=n_tiles,
                fuse_batch=True,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU) if activation == "gelu" else None,
                mcast_in0=False,
            )
            output_tensor = ttnn.linear(
                input_tensor,
                weight,
                bias=bias,
                memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=compute_kernel_config,
                program_config=program_config,
            )
            return ttnn.to_memory_config(output_tensor, memory_config)

    return ttnn.linear(
        input_tensor,
        weight,
        bias=bias,
        activation=activation,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
        core_grid=ttnn.CoreGrid(y=grid.y, x=grid.x),
    )


def preprocess_linear_weight(weight, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    weight = weight.T.contiguous()
    weight = ttnn.from_torch(weight, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return weight


def preprocess_linear_bias(bias, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    bias = bias.reshape((1, -1))
    bias = ttnn.from_torch(bias, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return bias


def preprocess_layernorm_parameter(parameter, *, dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=None):
    parameter = parameter.reshape((1, -1))
    parameter = ttnn.from_torch(parameter, dtype=dtype, layout=layout, mesh_mapper=mesh_mapper)
    return parameter
