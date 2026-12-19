// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv_transpose2d_nanobind.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "conv_transpose2d.hpp"
#include "prepare_conv_transpose2d_weights.hpp"
#include "ttnn-nanobind/decorators.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::conv::conv_transpose2d {

void bind_conv_transpose2d(nb::module_& mod) {
    const auto* doc = R"doc(
        Applies a 2D transposed convolution over an input made of several input planes, with the input in [N, H, W, C]
        order. It is also known as a fractionally-strided convolution or a deconvolution.

        The output height and width are:

        - output_height = (input_height - 1) * stride[0] - (pad_top + pad_bottom) + dilation[0] * (kernel_size[0] - 1) + output_padding[0] + 1
        - output_width = (input_width - 1) * stride[1] - (pad_left + pad_right) + dilation[1] * (kernel_size[1] - 1) + output_padding[1] + 1

        With `dram_slice_config` ``ttnn.Conv2dL1FullSliceConfig`` or a DRAM slice config with `num_slices` 1, or with no
        `dram_slice_config` and an input in L1, the convolution runs in L1. A DRAM slice config with `num_slices` 0
        chooses the count, and runs in L1 when one slice is enough. Otherwise, with a DRAM slice config, or with no
        `dram_slice_config` and an input on the host or in DRAM, it slices the input and the output through DRAM, which
        needs an input on the host or in DRAM. A 1x1 transposed convolution with stride 1, no padding and dilation 1
        runs as a matmul instead, whatever the slice config, unless `conv_config.shard_layout` is WIDTH_SHARDED.

        Keyword Args:
            input_tensor (ttnn.Tensor): the input, in [N, H, W, C] or [1, 1, N * H * W, C] format, on the host or on the device.
            weight_tensor (ttnn.Tensor): the weights, in [in_channels, out_channels // groups, kernel_height, kernel_width] format on the host in ROW_MAJOR layout; or weights already prepared on the device by ``ttnn.prepare_conv_transpose2d_weights``, or returned by an earlier call with `return_weights_and_bias`.
            device (ttnn.MeshDevice): the device that runs the convolution.
            in_channels (int): the number of input channels.
            out_channels (int): the number of output channels.
            batch_size (int): the batch size N.
            input_height (int): the input height H.
            input_width (int): the input width W.
            kernel_size (tuple[int, int]): the kernel height and width.
            stride (tuple[int, int], optional): the stride along the height and width. Defaults to `(1, 1)`.
            padding (tuple[int, int] or tuple[int, int, int, int], optional): [pad_height, pad_width], taken off both sides, or [pad_top, pad_bottom, pad_left, pad_right]. Defaults to `(0, 0)`.
            output_padding (tuple[int, int], optional): the size added to the bottom and the right of the output. Defaults to `(0, 0)`.
            dilation (tuple[int, int], optional): the spacing between kernel elements along the height and width. Defaults to `(1, 1)`.
            groups (int, optional): the number of groups the input and output channels are split into. Defaults to `1`.
            dtype (ttnn.DataType, optional): the data type of the output. Defaults to `None`, which uses the input's data type.
            bias_tensor (ttnn.Tensor, optional): the bias, in [1, 1, 1, out_channels] format on the host in ROW_MAJOR layout, or a bias already prepared on the device by ``ttnn.prepare_conv_transpose2d_bias``. Defaults to `None`.
            conv_config (ttnn.Conv2dConfig, optional): the sharding, blocking, weights data type and output layout of the convolution. Defaults to `None`, which uses ``ttnn.Conv2dConfig()``.
            compute_config (ttnn.DeviceComputeKernelConfig, optional): the compute kernel configuration. Defaults to `None`, which picks one from the device and the input and weights data types.
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output when the convolution runs in L1 or as a matmul. Defaults to `None`, which keeps the output where the convolution puts it.
            dram_slice_config (ttnn.Conv2dSliceConfig, optional): where the convolution runs: ``ttnn.Conv2dL1FullSliceConfig`` runs it in L1, and ``ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=n)`` or ``ttnn.Conv2dDRAMSliceWidth`` slices it through DRAM in `n` slices. With `n` 1 it runs in L1, and with `n` 0 it chooses the count, which needs `conv_config.weights_dtype`, and runs in L1 when one slice is enough. Defaults to `None`, which runs in L1 for an input in L1, and otherwise slices through DRAM with an automatically chosen slice type and count.
            mirror_kernel (bool, optional): whether the op flips the kernel along its height and width, as a transposed convolution of `weight_tensor` needs. Pass `False` for host weights that are already flipped. Defaults to `True`.
            return_output_dim (bool, optional): whether to also return the output height and width. Defaults to `False`.
            return_weights_and_bias (bool, optional): whether to also return the weights and bias as prepared on the device, to pass to later calls with the same arguments. Defaults to `False`.

        Returns:
            ttnn.Tensor or tuple: the output tensor, in [1, 1, N * output_height * output_width, out_channels] format, followed by the output height and width with `return_output_dim`, and by the prepared weights and bias with `return_weights_and_bias`:

            - ``ttnn.Tensor``: neither option.
            - ``tuple[ttnn.Tensor, tuple[int, int]]``: `return_output_dim` only.
            - ``tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor | None]]``: `return_weights_and_bias` only. The bias is ``None`` without `bias_tensor`.
            - ``tuple[ttnn.Tensor, tuple[int, int], tuple[ttnn.Tensor, ttnn.Tensor | None]]``: both options.

        Note:
            Supported input dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32
                 - ROW_MAJOR, TILE
               * - BFLOAT8_B
                 - TILE

            Supported output dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32
                 - ROW_MAJOR, TILE
               * - BFLOAT8_B
                 - TILE

            The output layout is `conv_config.output_layout`, TILE by default. A ROW_MAJOR output needs the convolution
            not to run as a matmul, and to run in L1 or in two or more DRAM slices.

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

            Without `conv_config.weights_dtype`, the weights keep the data type of `weight_tensor`. A host bias takes
            the same dtypes as the host weights and is prepared in the weights' data type.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1
            - Output: L1 sharded when the convolution runs in L1, and DRAM interleaved when it slices through DRAM. As a matmul, L1 sharded when the input is sharded or `conv_config.shard_layout` is set, and DRAM interleaved otherwise. `memory_config` sets it when the convolution runs in L1 or as a matmul
        )doc";

    ttnn::bind_function<"conv_transpose2d">(
        mod,
        doc,
        &ttnn::conv_transpose2d,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("output_padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("mirror_kernel") = true,
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false);

    mod.def(
        "prepare_conv_transpose2d_weights",
        prepare_conv_transpose2d_weights,
        nb::kw_only(),
        nb::arg("weight_tensor"),
        nb::arg("input_memory_config"),
        nb::arg("input_layout"),
        nb::arg("weights_format"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("output_padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation"),
        nb::arg("has_bias"),
        nb::arg("groups"),
        nb::arg("device"),
        nb::arg("input_dtype"),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("mirror_kernel") = true);

    mod.def(
        "prepare_conv_transpose2d_bias",
        prepare_conv_transpose2d_bias,
        nb::kw_only(),
        nb::arg("bias_tensor"),
        nb::arg("input_memory_config"),
        nb::arg("input_layout"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("dilation"),
        nb::arg("groups"),
        nb::arg("device"),
        nb::arg("input_dtype"),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none());
}

}  // namespace ttnn::operations::conv::conv_transpose2d
