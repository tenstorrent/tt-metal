# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger

from typing import Tuple, Union, Dict, Optional
import warnings
import math
import ttnn
from ttnn.operations.activations import get_golden_function_for_activation
from ttnn.operations.golden_common import golden_to_output_dtype

SlidingWindowParallelConfig = ttnn._ttnn.operations.sliding_window.ParallelConfig
Conv2dConfig = ttnn._ttnn.operations.conv.Conv2dConfig
PaddingMode = ttnn._ttnn.operations.conv.PaddingMode

# TODO: Remove Conv2dSliceConfig and update all relevant models & tests
Conv2dSliceConfig = ttnn._ttnn.operations.sliding_window.Op2DSliceConfig
Conv2dDRAMSliceHeight = Conv2dSliceConfig.SliceTypeEnum.DRAMSliceHeight
Conv2dDRAMSliceWidth = Conv2dSliceConfig.SliceTypeEnum.DRAMSliceWidth
Conv2dL1Full = Conv2dSliceConfig.SliceTypeEnum.L1Full
Conv2dL1FullSliceConfig = Conv2dSliceConfig(slice_type=Conv2dL1Full)

Op2DSliceConfig = ttnn._ttnn.operations.sliding_window.Op2DSliceConfig
Op2DDRAMSliceHeight = Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight
Op2DDRAMSliceWidth = Op2DSliceConfig.SliceTypeEnum.DRAMSliceWidth
Op2DL1Full = Op2DSliceConfig.SliceTypeEnum.L1Full
Op2DL1FullSliceConfig = Op2DSliceConfig(slice_type=Op2DL1Full)


def get_conv_output_dim(input, window, stride=1, pad=0, dilation=1):
    """
    Returns the output dimension of a convolution operation.
    """
    return (input + (2 * pad) - dilation * (window - 1) - 1) // stride + 1


# TODO: remove this function after #21040 is fixed
def prepare_conv_transpose2d_weights(
    *,
    weight_tensor,
    input_memory_config,
    input_layout,
    weights_format,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    output_padding=(0, 0),
    dilation,
    has_bias,
    groups,
    device,
    input_dtype,
    output_dtype=None,
    conv_config=None,
    compute_config=None,
    dram_slice_config=None,
    mirror_kernel=True,
):
    """
    Prepares ``ttnn.conv_transpose2d`` weights on the device, in the layout the convolution uses for one set of its
    arguments.

    Prepare the weights once and pass the result as `weight_tensor` to each ``ttnn.conv_transpose2d`` call with the
    same arguments: the same input memory configuration, layout and data type, the same sizes, and the same
    `conv_config`, `compute_config`, `dram_slice_config` and `mirror_kernel`. With a bias, set `conv_config.weights_dtype`,
    and pass a bias prepared by ``ttnn.prepare_conv_transpose2d_bias`` with the same arguments, including `conv_config`.

    Keyword Args:
        weight_tensor (ttnn.Tensor): the weights, in [in_channels, out_channels // groups, kernel_height, kernel_width] format on the host in ROW_MAJOR layout.
        input_memory_config (ttnn.MemoryConfig): the memory configuration of the convolution's input.
        input_layout (ttnn.Layout): the layout of the convolution's input.
        weights_format (str): the order of the weights' dimensions: ``"IOHW"``.
        in_channels (int): the number of input channels.
        out_channels (int): the number of output channels.
        batch_size (int): the batch size.
        input_height (int): the input height.
        input_width (int): the input width.
        kernel_size (tuple[int, int]): the kernel height and width.
        stride (tuple[int, int]): the stride along the height and width.
        padding (tuple[int, int] or tuple[int, int, int, int]): [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right].
        output_padding (tuple[int, int], optional): the size added to the bottom and the right of the output. Defaults to `(0, 0)`.
        dilation (tuple[int, int]): the spacing between kernel elements along the height and width.
        has_bias (bool): whether the convolution has a bias.
        groups (int): the number of groups the input and output channels are split into.
        device (ttnn.MeshDevice): the device to prepare the weights on.
        input_dtype (ttnn.DataType): the data type of the convolution's input.
        output_dtype (ttnn.DataType, optional): the data type of the convolution's output. Defaults to `None`, which uses `input_dtype`.
        conv_config (ttnn.Conv2dConfig, optional): the convolution's config. Its `weights_dtype` sets the data type of the prepared weights. Defaults to `None`.
        compute_config (ttnn.DeviceComputeKernelConfig, optional): the convolution's compute kernel configuration. Defaults to `None`.
        dram_slice_config (ttnn.Conv2dSliceConfig, optional): the convolution's DRAM slice config. Defaults to `None`.
        mirror_kernel (bool, optional): whether to flip the kernel along its height and width, as a transposed convolution of `weight_tensor` needs. Pass `False` for weights that are already flipped. Defaults to `True`.

    Returns:
        ttnn.Tensor: the prepared weights, on the device in TILE layout, in `conv_config.weights_dtype`, or in the data type of `weight_tensor` when it isn't set.

    Note:
        Supported weight dtypes and layouts, on the host:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32
             - ROW_MAJOR

        Supported prepared weight dtypes and layouts, in `conv_config.weights_dtype`:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32, BFLOAT8_B
             - TILE

        Without `conv_config.weights_dtype`, the weights keep the data type of `weight_tensor`.
    """
    return ttnn._ttnn.operations.conv.prepare_conv_transpose2d_weights(
        weight_tensor=weight_tensor,
        input_memory_config=input_memory_config,
        input_layout=input_layout,
        weights_format=weights_format,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        has_bias=has_bias,
        groups=groups,
        device=device,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        conv_config=conv_config,
        compute_config=compute_config,
        dram_slice_config=dram_slice_config,
        mirror_kernel=mirror_kernel,
    )


# TODO: remove this function after #21040 is fixed
def prepare_conv_transpose2d_bias(
    *,
    bias_tensor,
    input_memory_config,
    input_layout,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    output_padding=(0, 0),
    dilation,
    groups,
    device,
    input_dtype,
    output_dtype=None,
    conv_config,
    compute_config=None,
    dram_slice_config=None,
):
    """
    Prepares a ``ttnn.conv_transpose2d`` bias on the device, in the layout the convolution uses for one set of its
    arguments.

    Pass the result as `bias_tensor`, with weights prepared by ``ttnn.prepare_conv_transpose2d_weights``, to each
    ``ttnn.conv_transpose2d`` call with the same arguments.

    Keyword Args:
        bias_tensor (ttnn.Tensor): the bias, in [1, 1, 1, out_channels] format on the host in ROW_MAJOR layout.
        input_memory_config (ttnn.MemoryConfig): the memory configuration of the convolution's input.
        input_layout (ttnn.Layout): the layout of the convolution's input.
        in_channels (int): the number of input channels.
        out_channels (int): the number of output channels.
        batch_size (int): the batch size.
        input_height (int): the input height.
        input_width (int): the input width.
        kernel_size (tuple[int, int]): the kernel height and width.
        stride (tuple[int, int]): the stride along the height and width.
        padding (tuple[int, int] or tuple[int, int, int, int]): [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right].
        output_padding (tuple[int, int], optional): the size added to the bottom and the right of the output. It has to match the convolution's, which decides its sharding. Defaults to `(0, 0)`.
        dilation (tuple[int, int]): the spacing between kernel elements along the height and width.
        groups (int): the number of groups the input and output channels are split into.
        device (ttnn.MeshDevice): the device to prepare the bias on.
        input_dtype (ttnn.DataType): the data type of the convolution's input.
        output_dtype (ttnn.DataType, optional): the data type of the convolution's output. Defaults to `None`, which uses `input_dtype`.
        conv_config (ttnn.Conv2dConfig): the convolution's config, with `weights_dtype` set to the data type of the prepared weights.
        compute_config (ttnn.DeviceComputeKernelConfig, optional): the convolution's compute kernel configuration. Defaults to `None`.
        dram_slice_config (ttnn.Conv2dSliceConfig, optional): the convolution's DRAM slice config, accepted for symmetry with ``ttnn.prepare_conv_transpose2d_weights``; the prepared bias is the same for every slice config. Defaults to `None`.

    Returns:
        ttnn.Tensor: the prepared bias, on the device in TILE layout, in `conv_config.weights_dtype`.

    Note:
        Supported bias dtypes and layouts, on the host:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32
             - ROW_MAJOR

        Supported prepared bias dtypes and layouts, in `conv_config.weights_dtype`:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32, BFLOAT8_B
             - TILE
    """
    return ttnn._ttnn.operations.conv.prepare_conv_transpose2d_bias(
        bias_tensor=bias_tensor,
        input_memory_config=input_memory_config,
        input_layout=input_layout,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=groups,
        device=device,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        conv_config=conv_config,
        compute_config=compute_config,
        dram_slice_config=dram_slice_config,
    )


# TODO: remove this function after #21040 is fixed
def prepare_conv_weights(
    *,
    weight_tensor,
    input_memory_config,
    input_layout,
    weights_format,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    dilation,
    has_bias,
    groups,
    device,
    input_dtype,
    output_dtype=None,
    conv_config=None,
    compute_config=None,
    slice_config=None,
):
    """
    Prepares ``ttnn.conv2d`` weights on the device, in the layout the convolution uses for one set of its arguments.

    Prepare the weights once and pass the result as `weight_tensor` to each ``ttnn.conv2d`` call with the same
    arguments: the same input memory configuration, layout and data type, the same sizes, and the same `conv_config`,
    `compute_config` and `slice_config`. When the convolution has a bias, set `conv_config.weights_dtype`, and pass the
    same `conv_config` to ``ttnn.prepare_conv_bias``.

    Keyword Args:
        weight_tensor (ttnn.Tensor): the weights, in [out_channels, in_channels // groups, kernel_height, kernel_width] format on the host in ROW_MAJOR layout.
        input_memory_config (ttnn.MemoryConfig): the memory configuration of the convolution's input.
        input_layout (ttnn.Layout): the layout of the convolution's input.
        weights_format (str): the order of the weights' dimensions: ``"OIHW"``.
        in_channels (int): the number of input channels.
        out_channels (int): the number of output channels.
        batch_size (int): the batch size.
        input_height (int): the input height.
        input_width (int): the input width.
        kernel_size (tuple[int, int]): the kernel height and width.
        stride (tuple[int, int]): the stride along the height and width.
        padding (tuple[int, int] or tuple[int, int, int, int]): [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right].
        dilation (tuple[int, int]): the spacing between kernel elements along the height and width.
        has_bias (bool): whether the convolution has a bias.
        groups (int): the number of groups the input and output channels are split into.
        device (ttnn.MeshDevice): the device to prepare the weights on.
        input_dtype (ttnn.DataType): the data type of the convolution's input.
        output_dtype (ttnn.DataType, optional): the data type of the convolution's output. Defaults to `None`, which uses `input_dtype`.
        conv_config (ttnn.Conv2dConfig, optional): the convolution's config. Its `weights_dtype` sets the data type of the prepared weights. Defaults to `None`.
        compute_config (ttnn.DeviceComputeKernelConfig, optional): the convolution's compute kernel configuration. Defaults to `None`.
        slice_config (ttnn.Conv2dSliceConfig, optional): the convolution's slice config. Defaults to `None`.

    Returns:
        ttnn.Tensor: the prepared weights, on the device in TILE layout, in `conv_config.weights_dtype`, or in the data type of `weight_tensor` when it isn't set.

    Note:
        Supported weight dtypes and layouts, on the host:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32
             - ROW_MAJOR

        Supported prepared weight dtypes and layouts, in `conv_config.weights_dtype`:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32, BFLOAT8_B
             - TILE

        Without `conv_config.weights_dtype`, the weights keep the data type of `weight_tensor`.
    """
    return ttnn._ttnn.operations.conv.prepare_conv_weights(
        weight_tensor=weight_tensor,
        input_memory_config=input_memory_config,
        input_layout=input_layout,
        weights_format=weights_format,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        has_bias=has_bias,
        groups=groups,
        device=device,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        conv_config=conv_config,
        compute_config=compute_config,
        slice_config=slice_config,
    )


# TODO: remove this function after #21040 is fixed
def prepare_conv_bias(
    *,
    bias_tensor,
    input_memory_config,
    input_layout,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    dilation,
    groups,
    device,
    input_dtype,
    output_dtype=None,
    conv_config,
    compute_config=None,
    slice_config=None,
):
    """
    Prepares a ``ttnn.conv2d`` bias on the device, in the layout the convolution uses for one set of its arguments.

    Pass the result as `bias_tensor` to each ``ttnn.conv2d`` call with the same arguments, together with weights
    prepared by ``ttnn.prepare_conv_weights`` in the same data type.

    Keyword Args:
        bias_tensor (ttnn.Tensor): the bias, in [1, 1, 1, out_channels] format on the host in ROW_MAJOR layout.
        input_memory_config (ttnn.MemoryConfig): the memory configuration of the convolution's input.
        input_layout (ttnn.Layout): the layout of the convolution's input.
        in_channels (int): the number of input channels.
        out_channels (int): the number of output channels.
        batch_size (int): the batch size.
        input_height (int): the input height.
        input_width (int): the input width.
        kernel_size (tuple[int, int]): the kernel height and width.
        stride (tuple[int, int]): the stride along the height and width.
        padding (tuple[int, int] or tuple[int, int, int, int]): [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right].
        dilation (tuple[int, int]): the spacing between kernel elements along the height and width.
        groups (int): the number of groups the input and output channels are split into.
        device (ttnn.MeshDevice): the device to prepare the bias on.
        input_dtype (ttnn.DataType): the data type of the convolution's input.
        output_dtype (ttnn.DataType, optional): the data type of the convolution's output. Defaults to `None`, which uses `input_dtype`.
        conv_config (ttnn.Conv2dConfig): the convolution's config, with `weights_dtype` set to the data type of the prepared weights.
        compute_config (ttnn.DeviceComputeKernelConfig, optional): the convolution's compute kernel configuration. Defaults to `None`.
        slice_config (ttnn.Conv2dSliceConfig, optional): the convolution's slice config, accepted for symmetry with ``ttnn.prepare_conv_weights``; the prepared bias is the same for every slice config. Defaults to `None`.

    Returns:
        ttnn.Tensor: the prepared bias, on the device in TILE layout, in `conv_config.weights_dtype`.

    Note:
        Supported bias dtypes and layouts, on the host:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32
             - ROW_MAJOR

        Supported prepared bias dtypes and layouts, in `conv_config.weights_dtype`:

        .. list-table::
           :header-rows: 1

           * - Dtypes
             - Layouts
           * - BFLOAT16, FLOAT32, BFLOAT8_B
             - TILE
    """
    return ttnn._ttnn.operations.conv.prepare_conv_bias(
        bias_tensor=bias_tensor,
        input_memory_config=input_memory_config,
        input_layout=input_layout,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        device=device,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        conv_config=conv_config,
        compute_config=compute_config,
        slice_config=slice_config,
    )


def _golden_function(
    input_tensor,
    weight_tensor,
    in_channels: int,
    out_channels: int,
    batch_size: int,
    input_height: int,
    input_width: int,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = (1, 1),
    padding: Union[int, Tuple[int, int], Tuple[int, int, int, int]] = (0, 0),
    dilation: Union[int, Tuple[int, int]] = (1, 1),
    groups: int = 1,
    bias_tensor=None,
    conv_config: Conv2dConfig = None,
    return_output_dim=False,
    return_weights_and_bias=False,
    dtype=None,
    **_,
):
    import torch

    input_tensor = input_tensor.reshape(batch_size, input_height, input_width, -1)[:, :, :, :in_channels].permute(
        0, 3, 1, 2
    )  # 1, 1, NHW, C -> N, C, H, W

    if bias_tensor is not None:
        bias_tensor = bias_tensor.reshape(-1).float()  # torch expected 1D bias

    if hasattr(padding, "__len__"):
        if len(padding) == 2:
            pad_top = padding[0]
            pad_bottom = padding[0]
            pad_left = padding[1]
            pad_right = padding[1]
        elif len(padding) == 4:
            pad_top = padding[0]
            pad_bottom = padding[1]
            pad_left = padding[2]
            pad_right = padding[3]
        else:
            raise ValueError("Padding should be a scalar or a list of 2 or 4 elements")
    else:
        pad_top = padding
        pad_bottom = padding
        pad_left = padding
        pad_right = padding

    # this is done because torch doesn't support different padding for height and width (e.g. padding = (1, 2, 3, 4))
    padding_mode = getattr(conv_config, "padding_mode", None) if conv_config is not None else None
    if padding_mode == PaddingMode.Replicate:
        torch_padded_input = torch.nn.functional.pad(
            input_tensor.float(),
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="replicate",
        )
    else:
        torch_padded_input = torch.nn.functional.pad(
            input_tensor.float(),
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0,
        )

    # padding is (0, 0) because the padding is already applied to the input tensor above
    output_tensor = torch.nn.functional.conv2d(
        torch_padded_input,
        weight_tensor.float(),
        bias=bias_tensor,
        stride=stride,
        padding=(0, 0),
        dilation=dilation,
        groups=groups,
    )

    # Get activation from conv_config
    activation = None
    if conv_config is not None:
        activation = conv_config.activation

    act_func = get_golden_function_for_activation(activation)
    output_tensor = act_func(output_tensor) if act_func is not None else output_tensor

    N, C, H, W = output_tensor.shape
    output_tensor = output_tensor.permute(0, 2, 3, 1).reshape(1, 1, N * H * W, C)  # N, C, H, W -> 1, 1, NHW, C
    output_tensor = golden_to_output_dtype(output_tensor, dtype)

    if return_output_dim or return_weights_and_bias:
        return [output_tensor]

    return output_tensor


ttnn.attach_golden_function(
    ttnn.conv2d,
    golden_function=_golden_function,
)

__all__ = []
