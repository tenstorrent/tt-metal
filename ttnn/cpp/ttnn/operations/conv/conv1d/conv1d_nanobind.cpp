// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv1d_nanobind.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn-nanobind/decorators.hpp"
#include "ttnn-nanobind/bind_function.hpp"

#include "conv1d.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::conv::conv1d {

void bind_conv1d(nb::module_& mod) {
    const auto* doc = R"doc(
        Applies a 1D convolution over an input made of several input planes, as ``torch.nn.functional.conv1d`` does,
        with the input in [N, L, C] order. It runs as a 2D convolution with an input height of 1 and an input width of
        `input_length`.

        The convolution runs in L1 when the input is in L1, or when `slice_config` is ``L1Full``. Otherwise, for an
        input on the host or in DRAM, it slices the input and the output through DRAM along the length.

        Keyword Args:
            input_tensor (ttnn.Tensor): the input, in [N, L, C] or [N, 1, L, C] format, on the host or on the device.
            weight_tensor (ttnn.Tensor): the weights, in [out_channels, in_channels // groups, kernel_size] format on the host in ROW_MAJOR layout, as in ``torch.nn.Conv1d``, or in [out_channels, in_channels // groups, 1, kernel_size] format; or weights already prepared on the device, returned by an earlier call with `return_weights_and_bias`.
            device (ttnn.MeshDevice): the device that runs the convolution.
            in_channels (int): the number of input channels.
            out_channels (int): the number of output channels.
            batch_size (int): the batch size N.
            input_length (int): the input length L.
            kernel_size (int): the kernel size.
            stride (int, optional): the stride. Defaults to `1`.
            padding (int or tuple[int, int], optional): the padding added on both sides, or [pad_left, pad_right]. Defaults to `0`.
            dilation (int, optional): the spacing between kernel elements. Defaults to `1`.
            groups (int, optional): the number of groups the input and output channels are split into. Defaults to `1`.
            dtype (ttnn.DataType, optional): the data type of the output. Defaults to `None`, which uses the input's data type.
            bias_tensor (ttnn.Tensor, optional): the bias, in [1, 1, 1, out_channels] format on the host in ROW_MAJOR layout, or a bias already prepared on the device. Defaults to `None`.
            conv_config (ttnn.Conv1dConfig, optional): the sharding, blocking, weights data type and output layout of the convolution. ``ttnn.Conv1dConfig`` is ``ttnn.Conv2dConfig``. Defaults to `None`, which uses ``ttnn.Conv1dConfig()``.
            compute_config (ttnn.DeviceComputeKernelConfig, optional): the compute kernel configuration. Defaults to `None`, which picks one from the device and the input and weights data types.
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output when the convolution runs in L1. Defaults to `None`, which keeps the convolution's L1 sharded output.
            slice_config (ttnn.Conv2dSliceConfig, optional): how the input and the output are sliced through DRAM: ``Conv2dDRAMSliceWidth`` slices along the length, with `num_slices` 0 to choose the count automatically; ``L1Full`` runs the whole convolution in L1. ``Conv2dDRAMSliceHeight`` is not supported, since the height is 1. Defaults to `None`, which runs in L1 for an input in L1, and otherwise slices through DRAM along the length with an automatically chosen count.
            return_output_dim (bool, optional): whether to also return the output length. Defaults to `False`.
            return_weights_and_bias (bool, optional): whether to also return the weights and bias as prepared on the device, to pass to later calls with the same arguments. Defaults to `False`.

        Returns:
            ttnn.Tensor or tuple: the output tensor, in [1, 1, N * output_length, out_channels] format, followed by the output length with `return_output_dim`, and by the prepared weights and bias with `return_weights_and_bias`:

            - ``ttnn.Tensor``: neither option.
            - ``tuple[ttnn.Tensor, int]``: `return_output_dim` only.
            - ``tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor | None]]``: `return_weights_and_bias` only. The bias is ``None`` without `bias_tensor`.
            - ``tuple[ttnn.Tensor, int, tuple[ttnn.Tensor, ttnn.Tensor | None]]``: both options.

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
            to run in L1.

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
            - Output: L1 sharded, or `memory_config`, when the convolution runs in L1; DRAM interleaved when it slices through DRAM
        )doc";

    ttnn::bind_function<"conv1d">(
        mod,
        doc,
        &ttnn::conv1d,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_length"),
        nb::arg("kernel_size"),
        nb::arg("stride") = 1,
        nb::arg("padding") = 0,
        nb::arg("dilation") = 1,
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false);
}
}  // namespace ttnn::operations::conv::conv1d
