// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/pool/generic/generic_pools_nanobind.hpp"
#include "ttnn/operations/pool/generic/generic_pools.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::pool {

// Helper function for max_pool2d nanobind that handles the return type conversion.
// Returns a std::variant whose nanobind caster does the Python conversion at the
// wrapper boundary (GIL held); the body runs with the GIL released (call_guard
// applied by bind_function) and returns only C++ values.
static std::variant<ttnn::Tensor, std::vector<ttnn::Tensor>> max_pool2d_nanobind_wrapper(
    const ttnn::Tensor& input_tensor,
    uint32_t batch_size,
    uint32_t input_h,
    uint32_t input_w,
    uint32_t channels,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    bool ceil_mode,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<Op2DSliceConfig>& dram_slice_config,
    const std::optional<const tt::tt_metal::TensorMemoryLayout> applied_shard_scheme,
    bool deallocate_input,
    bool reallocate_halo_output,
    bool return_indices,
    const DataType dtype,
    const Layout output_layout,
    bool config_tensor_in_dram) {
    auto result = ttnn::max_pool2d(
        input_tensor,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        memory_config,
        dram_slice_config,
        applied_shard_scheme,
        deallocate_input,
        reallocate_halo_output,
        return_indices,
        dtype,
        output_layout,
        config_tensor_in_dram);

    if (result.size() == 1) {
        return std::move(result[0]);
    }
    return std::move(result);
}

void bind_max_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"max_pool2d">(
        mod,
        R"doc(
        Applies max pooling to the input tensor. Each output element contains the maximum value within a
        sliding kernel window per channel. The input tensor is expected to be in [NHW, C] or [N, H, W, C]
        format and should be on the device. Height, width and block sharding schemes are supported.

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            batch_size (int): the number of batches (N).
            input_h (int): the height of the input tensor (H).
            input_w (int): the width of the input tensor (W).
            channels (int): the number of channels (C).
            kernel_size (List of [int]): the (h, w) size of the kernel window.
            stride (List of [int]): the (h, w) stride of the kernel window.
            padding (List of [int]): the (h, w) or (top, bottom, left, right) padding.
            dilation (List of [int]): the (h, w) dilation of the kernel window.
            ceil_mode (bool): whether to use ceil mode for the output shape. Defaults to `False`.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration for the output tensor. Defaults to `None`.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): the sharding scheme to apply to a non-pre-sharded input tensor. Defaults to `None`, which should be used with pre-sharded input tensors.
            deallocate_input (bool, optional): whether to deallocate the input tensor after the operation. Defaults to `False`.
            reallocate_halo_output (bool, optional): whether to reallocate the halo output tensor after the operation, ideally used with deallocate_activation = true. Defaults to `True`.
            return_indices (bool, optional): whether to return both values and indices. When True, returns a tuple (values, indices). Defaults to `False`.
            dtype (ttnn.DataType, optional): the data format for the output tensor. Defaults to `ttnn.bfloat16`.
            output_layout (ttnn.Layout, optional): the layout for the output tensor. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.

        Returns:
            ttnn.Tensor or tuple[ttnn.Tensor, ttnn.Tensor]: the output tensor, or a tuple of (values, indices) if return_indices is True.
        )doc",
        &max_pool2d_nanobind_wrapper,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("dilation"),
        nb::arg("ceil_mode") = false,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_halo_output") = true,
        nb::arg("return_indices") = false,
        nb::arg("dtype") = nb::cast(DataType::BFLOAT16),
        nb::arg("output_layout") = nb::cast(Layout::ROW_MAJOR),
        nb::arg("config_tensor_in_dram") = false);
}

void bind_avg_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"avg_pool2d">(
        mod,
        R"doc(
        Applies 2D average pooling over an input in [N, H, W, C] order: each output element is the average of its kernel
        window, for each channel.

        The input is on the device, in [N, H, W, C] or [1, 1, N * H * W, C] format; an input in [H, W, C] format needs a
        `batch_size` of 1, and one in [H, W] format a `batch_size` and `channels` of 1. A TILE input is in
        [1, 1, N * H * W, C] format, and a sharded input has ROW_MAJOR shard orientation.

        An input in L1 is pooled in L1: the output is in [1, 1, N * output_height * output_width, C] format, sharded in
        L1. An input in DRAM is pooled in slices through DRAM: with more than one slice, the output is in
        [N, output_height, output_width, C] format, interleaved in DRAM; when one slice fits, the input is pooled in L1
        as above.

        A kernel of (input_h, input_w) with no padding and no `applied_shard_scheme` averages the input in one step
        instead, as long as the input's padded rows split evenly into the N images and a BFLOAT8_B or BFLOAT4_B input
        has input_h * input_w a multiple of 32: the output is in [1, 1, N, C] format and in `output_layout`, interleaved in
        the input's buffer type, or in `memory_config`'s. That needs a BFLOAT16 or BFLOAT8_B input, a `dtype` equal to
        the input's data type and an interleaved `memory_config`.

        output_height is (input_h + pad_top + pad_bottom - kernel_h) / stride_h + 1, rounded down, or rounded up with
        `ceil_mode`, which drops a last window that would start in the bottom padding. output_width follows the same
        rule.

        Args:
            input_tensor (ttnn.Tensor): the input.
            batch_size (int): the batch size N.
            input_h (int): the input height H.
            input_w (int): the input width W.
            channels (int): the number of channels C.
            kernel_size (tuple[int, int]): the kernel height and width.
            stride (tuple[int, int]): the stride along the height and width.
            padding (tuple[int, int] or tuple[int, int, int, int]): [pad_height, pad_width], added on both sides, or [pad_top, pad_bottom, pad_left, pad_right]. Each must be at most half the kernel size along its dimension, rounded down. Padded positions hold zero.
            ceil_mode (bool, optional): whether to round the output size up. The positions `ceil_mode` adds beyond the padding never count toward a window's divisor. Defaults to `False`.
            count_include_pad (bool, optional): whether a window's padded positions count toward its divisor. Defaults to `True`.
            divisor_override (int, optional): the divisor for every window, instead of its size. Defaults to `None`.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output when the input is pooled in L1. Defaults to `None`, which keeps the output sharded in L1.
            dram_slice_config (ttnn.Op2DSliceConfig, optional): how an input in DRAM is sliced: `slice_type` ``ttnn.Op2DDRAMSliceHeight`` or ``ttnn.Op2DDRAMSliceWidth`` with `num_slices` slices, or `num_slices` 0 for the fewest slices that fit in L1. `slice_type` ``ttnn.Op2DL1Full``, or `num_slices` 1, pools the input in L1. Defaults to `None`, which picks the slices.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): how an interleaved input is sharded in L1: HEIGHT_SHARDED, WIDTH_SHARDED or BLOCK_SHARDED. Must be `None` for a sharded input. Defaults to `None`, which picks one.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): the compute kernel configuration. Defaults to `None`, which picks one from the device and the pooling.
            deallocate_input (bool, optional): whether to free a sharded input once it is read, when the input is pooled in L1. Defaults to `False`.
            reallocate_halo_output (bool, optional): whether to move the intermediate tensor the pooling reads, to reduce L1 fragmentation. Defaults to `True`.
            dtype (ttnn.DataType, optional): the data type of the output. Defaults to `ttnn.bfloat16`.
            output_layout (ttnn.Layout, optional): the layout of the output. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.
            config_tensor_in_dram (bool, optional): whether to keep the pooling's configuration tensors in DRAM. Defaults to `False`, which keeps them in L1_SMALL, so the device needs an ``l1_small_size``.

        Returns:
            ttnn.Tensor: the output.

        Note:
            Supported input dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - ROW_MAJOR, TILE
               * - BFLOAT8_B, BFLOAT4_B
                 - TILE

            Supported output dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - ROW_MAJOR, TILE
               * - BFLOAT8_B, BFLOAT4_B
                 - TILE

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1
            - Output: L1 sharded when the input is pooled in L1, or `memory_config`; DRAM interleaved when it is pooled in more than one slice; interleaved when a whole-input kernel averages it in one step
        )doc",
        &ttnn::avg_pool2d,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("ceil_mode") = false,
        nb::arg("count_include_pad") = true,
        nb::arg("divisor_override") = nb::none(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_halo_output") = true,
        nb::arg("dtype") = nb::cast(DataType::BFLOAT16),
        nb::arg("output_layout") = nb::cast(Layout::ROW_MAJOR),
        nb::arg("config_tensor_in_dram") = false);
}

void py_module(nb::module_& mod) {
    bind_max_pool2d_operation(mod);
    bind_avg_pool2d_operation(mod);
}

}  // namespace ttnn::operations::pool
